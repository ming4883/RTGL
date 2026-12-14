// Copyright (c) 2020-2021 Sultim Tsyrendashiev
// MIT License
//
// Host-side Vulkan translation layer for vendored NRD v4.18 (Stage 2).

#include "NRDIntegration.h"

#include <NRDSettings.h>

#include <cstring>

using namespace RTGL1;

namespace
{

// NRD's SPIR-V splits bindings across two register spaces = two descriptor sets.
constexpr uint32_t NRD_FRAME_PASSES = 2;

bool VkOk( VkResult r )
{
    // RTGL's VK_CHECKERROR is assert-only; keep the same contract but return a bool so
    // creation failures can unwind cleanly instead of returning half-built objects.
    assert( r == VK_SUCCESS );
    return r == VK_SUCCESS;
}

VkImageView MakeView( VkDevice device, VkImage image, VkFormat format )
{
    VkImageViewCreateInfo vwi = {
        .sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image    = image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format   = format,
        .subresourceRange = {
            .aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel   = 0,
            .levelCount     = 1,
            .baseArrayLayer = 0,
            .layerCount     = 1,
        },
    };
    VkImageView view = VK_NULL_HANDLE;
    VkOk( vkCreateImageView( device, &vwi, nullptr, &view ));
    return view;
}

} // namespace

VkFormat NRDIntegration::FormatToVk( nrd::Format f )
{
    // Table-ordered exactly like nrd::Format in NRDDescs.h
    static const VkFormat table[] = {
        VK_FORMAT_R8_UNORM, VK_FORMAT_R8_SNORM, VK_FORMAT_R8_UINT, VK_FORMAT_R8_SINT,
        VK_FORMAT_R8G8_UNORM, VK_FORMAT_R8G8_SNORM, VK_FORMAT_R8G8_UINT, VK_FORMAT_R8G8_SINT,
        VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SNORM, VK_FORMAT_R8G8B8A8_UINT,
        VK_FORMAT_R8G8B8A8_SINT, VK_FORMAT_R8G8B8A8_SRGB,
        VK_FORMAT_R16_UNORM, VK_FORMAT_R16_SNORM, VK_FORMAT_R16_UINT, VK_FORMAT_R16_SINT,
        VK_FORMAT_R16_SFLOAT,
        VK_FORMAT_R16G16_UNORM, VK_FORMAT_R16G16_SNORM, VK_FORMAT_R16G16_UINT,
        VK_FORMAT_R16G16_SINT, VK_FORMAT_R16G16_SFLOAT,
        VK_FORMAT_R16G16B16A16_UNORM, VK_FORMAT_R16G16B16A16_SNORM,
        VK_FORMAT_R16G16B16A16_UINT, VK_FORMAT_R16G16B16A16_SINT,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_FORMAT_R32_UINT, VK_FORMAT_R32_SINT, VK_FORMAT_R32_SFLOAT,
        VK_FORMAT_R32G32_UINT, VK_FORMAT_R32G32_SINT, VK_FORMAT_R32G32_SFLOAT,
        VK_FORMAT_R32G32B32_UINT, VK_FORMAT_R32G32B32_SINT, VK_FORMAT_R32G32B32_SFLOAT,
        VK_FORMAT_R32G32B32A32_UINT, VK_FORMAT_R32G32B32A32_SINT,
        VK_FORMAT_R32G32B32A32_SFLOAT,
        VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_A2B10G10R10_UINT_PACK32,
        VK_FORMAT_B10G11R11_UFLOAT_PACK32, VK_FORMAT_E5B9G9R9_UFLOAT_PACK32,
    };
    const uint32_t i = uint32_t( f );
    return i < std::size( table ) ? table[ i ] : VK_FORMAT_UNDEFINED;
}

NRDIntegration::NRDIntegration( VkDevice                           _device,
                                std::shared_ptr< MemoryAllocator > _allocator,
                                std::shared_ptr< PhysicalDevice >  _physDevice,
                                bool _supportsComputeShaderDerivatives )
    : device( _device ),
      allocator( std::move( _allocator ) ),
      physDevice( std::move( _physDevice ) ),
      supportsComputeShaderDerivatives( _supportsComputeShaderDerivatives )
{
}

NRDIntegration::~NRDIntegration()
{
    Destroy( true );
}

bool NRDIntegration::CreateInstance()
{
    // One combined diffuse+specular denoiser: maps onto RTGL's disjoint two-lobe
    // diffuse/indirect and specular channels (Stage 3 recombines them into radiance).
    nrd::DenoiserDesc denoisers[] = {
        { 0, nrd::Denoiser::REBLUR_DIFFUSE_SPECULAR },
    };

    nrd::InstanceCreationDesc icd = {};
    icd.denoisers    = denoisers;
    icd.denoisersNum = uint32_t( std::size( denoisers ) );

    if( nrd::CreateInstance( icd, instance ) != nrd::Result::SUCCESS )
    {
        instance = nullptr;
        return false;
    }
    return true;
}

bool NRDIntegration::CreateSamplers( const nrd::LibraryDesc& lib, const nrd::InstanceDesc& inst )
{
    samplerCount = inst.samplersNum;
    if( samplerCount > samplers.size() )
    {
        return false;
    }
    for( uint32_t i = 0; i < samplerCount; i++ )
    {
        const bool linear = inst.samplers[ i ] == nrd::Sampler::LINEAR_CLAMP;
        VkSamplerCreateInfo si = {
            .sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            .magFilter    = linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
            .minFilter    = linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
            .mipmapMode   = VK_SAMPLER_MIPMAP_MODE_NEAREST,
            .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        };
        if( !VkOk( vkCreateSampler( device, &si, nullptr, &samplers[ i ] )) )
        {
            return false;
        }
    }

    // Shared CB + immutable-samplers set layout (its own register space / set).
    std::vector< VkDescriptorSetLayoutBinding > bindings;
    bindings.push_back( {
        .binding         = lib.spirvBindingOffsets.constantBufferOffset +
                           inst.constantBufferRegisterIndex,
        .descriptorType  = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        .descriptorCount = 1,
        .stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT,
    } );
    for( uint32_t i = 0; i < samplerCount; i++ )
    {
        bindings.push_back( {
            .binding            = lib.spirvBindingOffsets.samplerOffset +
                                  inst.samplersBaseRegisterIndex + i,
            .descriptorType     = VK_DESCRIPTOR_TYPE_SAMPLER,
            .descriptorCount    = 1,
            .stageFlags         = VK_SHADER_STAGE_COMPUTE_BIT,
            .pImmutableSamplers = &samplers[ i ],
        } );
    }
    VkDescriptorSetLayoutCreateInfo li = {
        .sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = uint32_t( bindings.size() ),
        .pBindings    = bindings.data(),
    };
    return VkOk( vkCreateDescriptorSetLayout( device, &li, nullptr, &cbSetLayout ));
}

bool NRDIntegration::CreatePipelines( const nrd::LibraryDesc&   lib,
                                      const nrd::InstanceDesc&  inst,
                                      uint32_t                  cbSpace,
                                      uint32_t                  resSpace )
{
    pipes.resize( inst.pipelinesNum );
    for( uint32_t p = 0; p < inst.pipelinesNum; p++ )
    {
        const nrd::PipelineDesc& pd = inst.pipelines[ p ];
        NrdPipe&                 pipe = pipes[ p ];
        pipe.hasConstantData = pd.hasConstantData;

        // Tight resources set layout for this pipeline: each range restarts at its own
        // (t / u) register offset.
        std::vector< VkDescriptorSetLayoutBinding > bindings;
        for( uint32_t r = 0; r < pd.resourceRangesNum; r++ )
        {
            const nrd::ResourceRangeDesc& range = pd.resourceRanges[ r ];
            const bool storage = range.descriptorType == nrd::DescriptorType::STORAGE_TEXTURE;
            const uint32_t base = ( storage
                                        ? lib.spirvBindingOffsets.storageTextureAndBufferOffset
                                        : lib.spirvBindingOffsets.textureOffset ) +
                                  inst.resourcesBaseRegisterIndex;
            for( uint32_t k = 0; k < range.descriptorsNum; k++ )
            {
                bindings.push_back( {
                    .binding         = base + k,
                    .descriptorType  = storage ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                               : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                    .descriptorCount = 1,
                    .stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT,
                } );
            }
        }
        VkDescriptorSetLayoutCreateInfo li = {
            .sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = uint32_t( bindings.size() ),
            .pBindings    = bindings.data(),
        };
        if( !VkOk( vkCreateDescriptorSetLayout( device, &li, nullptr, &pipe.setLayout )) )
        {
            return false;
        }

        VkDescriptorSetLayout setLayouts[ 2 ];
        setLayouts[ resSpace ] = pipe.setLayout;
        setLayouts[ cbSpace ]  = cbSetLayout;
        VkPipelineLayoutCreateInfo pli = {
            .sType          = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 2,
            .pSetLayouts    = setLayouts,
        };
        if( !VkOk( vkCreatePipelineLayout( device, &pli, nullptr, &pipe.layout )) )
        {
            return false;
        }

        // NRD already resolved the ShaderMake permutation: bytecode is raw SPIR-V.
        VkShaderModuleCreateInfo smci = {
            .sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = size_t( pd.computeShaderSPIRV.size ),
            .pCode    = static_cast< const uint32_t* >( pd.computeShaderSPIRV.bytecode ),
        };
        VkShaderModule module = VK_NULL_HANDLE;
        if( !VkOk( vkCreateShaderModule( device, &smci, nullptr, &module )) )
        {
            return false;
        }
        VkComputePipelineCreateInfo cpci = {
            .sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage  = {
                .sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage  = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = module,
                .pName  = inst.shaderEntryPoint,
            },
            .layout = pipe.layout,
        };
        const bool ok = VkOk( vkCreateComputePipelines(
                                  device, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe.pipeline ));
        vkDestroyShaderModule( device, module, nullptr );
        if( !ok )
        {
            return false;
        }
    }
    return true;
}

bool NRDIntegration::AllocImage( NrdTexture& out,
                                 VkFormat    format,
                                 uint32_t    w,
                                 uint32_t    h,
                                 const char* debugName )
{
    out.format = format;
    out.w      = uint16_t( w );
    out.h      = uint16_t( h );

    VkImageCreateInfo ici = {
        .sType       = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType   = VK_IMAGE_TYPE_2D,
        .format      = format,
        .extent      = { w, h, 1 },
        .mipLevels   = 1,
        .arrayLayers = 1,
        .samples     = VK_SAMPLE_COUNT_1_BIT,
        .tiling      = VK_IMAGE_TILING_OPTIMAL,
        .usage       = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    if( !VkOk( vkCreateImage( device, &ici, nullptr, &out.image )) )
    {
        return false;
    }

    VkMemoryRequirements memReqs = {};
    vkGetImageMemoryRequirements( device, out.image, &memReqs );
    out.memory = allocator->AllocDedicated( memReqs,
                                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                            MemoryAllocator::AllocType::DEFAULT,
                                            debugName );
    if( out.memory == VK_NULL_HANDLE )
    {
        return false;
    }
    if( !VkOk( vkBindImageMemory( device, out.image, out.memory, 0 )) )
    {
        return false;
    }

    out.view = MakeView( device, out.image, format );
    if( out.view == VK_NULL_HANDLE )
    {
        return false;
    }
    SET_DEBUG_NAME( device, out.image, VK_OBJECT_TYPE_IMAGE, debugName );
    return true;
}

void NRDIntegration::FreeImage( NrdTexture& t )
{
    if( t.view )
    {
        vkDestroyImageView( device, t.view, nullptr );
        t.view = VK_NULL_HANDLE;
    }
    if( t.image )
    {
        vkDestroyImage( device, t.image, nullptr );
        t.image = VK_NULL_HANDLE;
    }
    if( t.memory )
    {
        MemoryAllocator::FreeDedicated( device, t.memory );
        t.memory = VK_NULL_HANDLE;
    }
}

bool NRDIntegration::CreateTexturePools( const nrd::InstanceDesc& inst, uint32_t w, uint32_t h )
{
    auto createPool = [ & ]( const nrd::TextureDesc* descs,
                             uint32_t                count,
                             std::vector< NrdTexture >& out,
                             const char*               what ) -> bool {
        out.resize( count );
        for( uint32_t i = 0; i < count; i++ )
        {
            const uint16_t div = descs[ i ].downsampleFactor > 0
                                     ? descs[ i ].downsampleFactor
                                     : 1;
            const uint32_t pw = ( w + div - 1 ) / div;
            const uint32_t ph = ( h + div - 1 ) / div;
            const VkFormat fmt = FormatToVk( descs[ i ].format );
            if( fmt == VK_FORMAT_UNDEFINED )
            {
                return false;
            }
            std::string name = std::string( "NRD " ) + what + " pool " + std::to_string( i );
            if( !AllocImage( out[ i ], fmt, pw, ph, name.c_str() ) )
            {
                return false;
            }
        }
        return true;
    };
    if( !createPool( inst.permanentPool, inst.permanentPoolSize, permTex, "permanent" ) ||
        !createPool( inst.transientPool, inst.transientPoolSize, transTex, "transient" ) )
    {
        return false;
    }
    return true;
}

bool NRDIntegration::CreateConstantRing( const nrd::InstanceDesc& inst )
{
    // One UBO-aligned slice per descriptor set, per frame slot; a recorded frame's
    // constants must survive until its fence is waited.
    cbSets = ( inst.descriptorPoolDesc.setsMaxNum > 0
                   ? inst.descriptorPoolDesc.setsMaxNum
                   : 64 ) *
             NRD_FRAME_PASSES;

    VkPhysicalDeviceProperties props = {};
    vkGetPhysicalDeviceProperties( physDevice->Get(), &props );
    const VkDeviceSize uboAlign = props.limits.minUniformBufferOffsetAlignment > 0
                                      ? props.limits.minUniformBufferOffsetAlignment
                                      : 256;
    cbStride = uint32_t( ( inst.constantBufferMaxDataSize + uboAlign - 1 ) &
                         ~( uboAlign - 1 ) );
    if( cbStride == 0 )
    {
        return true;
    }

    VkBufferCreateInfo bci = {
        .sType      = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size       = VkDeviceSize( cbStride ) * cbSets * MAX_FRAMES_IN_FLIGHT,
        .usage      = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    if( !VkOk( vkCreateBuffer( device, &bci, nullptr, &cb )) )
    {
        return false;
    }
    VkMemoryRequirements memReq = {};
    vkGetBufferMemoryRequirements( device, cb, &memReq );
    cbMemory = allocator->AllocDedicated( memReq,
                                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                          MemoryAllocator::AllocType::DEFAULT,
                                          "NRD constant ring" );
    if( cbMemory == VK_NULL_HANDLE )
    {
        return false;
    }
    if( !VkOk( vkBindBufferMemory( device, cb, cbMemory, 0 )) )
    {
        return false;
    }
    return VkOk( vkMapMemory( device, cbMemory, 0, VK_WHOLE_SIZE, 0, &cbMapped ));
}

bool NRDIntegration::CreateDescriptorPools( const nrd::InstanceDesc& inst )
{
    for( uint32_t f = 0; f < MAX_FRAMES_IN_FLIGHT; f++ )
    {
        VkDescriptorPoolSize sizes[ 4 ];
        uint32_t sizeCount = 0;
        sizes[ sizeCount++ ] = { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, cbSets };
        sizes[ sizeCount++ ] = { VK_DESCRIPTOR_TYPE_SAMPLER,
                                 cbSets * ( samplerCount > 0 ? samplerCount : 1 ) };
        sizes[ sizeCount++ ] = { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                                 ( inst.descriptorPoolDesc.totalTexturesNum > 0
                                       ? inst.descriptorPoolDesc.totalTexturesNum
                                       : 1 ) *
                                     NRD_FRAME_PASSES };
        sizes[ sizeCount++ ] = { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                 ( inst.descriptorPoolDesc.totalStorageTexturesNum > 0
                                       ? inst.descriptorPoolDesc.totalStorageTexturesNum
                                       : 1 ) *
                                     NRD_FRAME_PASSES };
        VkDescriptorPoolCreateInfo dpci = {
            .sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .maxSets       = cbSets * 2, // each dispatch: one resources set + one CB/samplers set
            .poolSizeCount = sizeCount,
            .pPoolSizes    = sizes,
        };
        if( !VkOk( vkCreateDescriptorPool( device, &dpci, nullptr, &descPools[ f ] )) )
        {
            return false;
        }
    }
    return true;
}

bool NRDIntegration::Create( uint32_t renderWidth, uint32_t renderHeight )
{
    if( instance != nullptr && width == renderWidth && height == renderHeight )
    {
        return true;
    }
    Destroy( false );

    // Stage 0 gate: the vendored SPIR-V uses quad derivatives in compute shaders.
    if( !supportsComputeShaderDerivatives )
    {
        return false;
    }
    if( !CreateInstance() )
    {
        return false;
    }

    // The vendored SPIR-V was compiled with these register shifts + encodings; the nrd
    // CMake target's defines must agree or InstanceDesc would lie to us.
    const nrd::LibraryDesc& lib = *nrd::GetLibraryDesc();
    if( lib.spirvBindingOffsets.samplerOffset != 0 ||
        lib.spirvBindingOffsets.textureOffset != 20 ||
        lib.spirvBindingOffsets.constantBufferOffset != 2 ||
        lib.spirvBindingOffsets.storageTextureAndBufferOffset != 3 ||
        lib.normalEncoding != nrd::NormalEncoding::R10_G10_B10_A2_UNORM )
    {
        Destroy( false );
        return false;
    }

    const nrd::InstanceDesc& inst = *nrd::GetInstanceDesc( *instance );
    const uint32_t cbSpace  = inst.constantBufferAndSamplersSpaceIndex;
    const uint32_t resSpace = inst.resourcesSpaceIndex;
    if( cbSpace > 1 || resSpace > 1 || cbSpace == resSpace )
    {
        Destroy( false );
        return false;
    }

    if( !CreateSamplers( lib, inst ) || !CreatePipelines( lib, inst, cbSpace, resSpace ) ||
        !CreateTexturePools( inst, renderWidth, renderHeight ) || !CreateConstantRing( inst ) ||
        !CreateDescriptorPools( inst ) )
    {
        Destroy( false );
        return false;
    }

    width  = renderWidth;
    height = renderHeight;
    poolsReady = false; // fresh images: first record transitions them to GENERAL
    userViews.fill( VK_NULL_HANDLE );
    return true;
}

void NRDIntegration::Destroy( bool deviceIdle )
{
    if( instance == nullptr && pipes.empty() && permTex.empty() && transTex.empty() )
    {
        return;
    }
    if( !deviceIdle && device != VK_NULL_HANDLE )
    {
        vkDeviceWaitIdle( device );
    }
    for( NrdPipe& p : pipes )
    {
        if( p.pipeline )  { vkDestroyPipeline( device, p.pipeline, nullptr ); }
        if( p.layout )    { vkDestroyPipelineLayout( device, p.layout, nullptr ); }
        if( p.setLayout ) { vkDestroyDescriptorSetLayout( device, p.setLayout, nullptr ); }
    }
    pipes.clear();
    for( NrdTexture& t : permTex ) { FreeImage( t ); }
    for( NrdTexture& t : transTex ) { FreeImage( t ); }
    permTex.clear();
    transTex.clear();
    if( cbSetLayout )
    {
        vkDestroyDescriptorSetLayout( device, cbSetLayout, nullptr );
        cbSetLayout = VK_NULL_HANDLE;
    }
    for( uint32_t i = 0; i < samplerCount; i++ )
    {
        if( samplers[ i ] )
        {
            vkDestroySampler( device, samplers[ i ], nullptr );
            samplers[ i ] = VK_NULL_HANDLE;
        }
    }
    samplerCount = 0;
    for( uint32_t f = 0; f < MAX_FRAMES_IN_FLIGHT; f++ )
    {
        if( descPools[ f ] )
        {
            vkDestroyDescriptorPool( device, descPools[ f ], nullptr );
            descPools[ f ] = VK_NULL_HANDLE;
        }
    }
    if( cbMapped ) { vkUnmapMemory( device, cbMemory ); cbMapped = nullptr; }
    if( cb )       { vkDestroyBuffer( device, cb, nullptr ); cb = VK_NULL_HANDLE; }
    if( cbMemory ) { MemoryAllocator::FreeDedicated( device, cbMemory ); cbMemory = VK_NULL_HANDLE; }
    cbStride = cbSets = 0;
    if( instance )
    {
        nrd::DestroyInstance( *instance );
        instance = nullptr;
    }
    width = height = 0;
    poolsReady = false;
    userViews.fill( VK_NULL_HANDLE );
}

void NRDIntegration::SetUserView( nrd::ResourceType type, VkImageView view )
{
    const uint32_t i = uint32_t( type );
    if( i < userViews.size() )
    {
        userViews[ i ] = view;
    }
}

bool NRDIntegration::UpdateSettings( const FrameSettings& s )
{
    if( instance == nullptr )
    {
        return false;
    }

    // CommonSettings: NRD expects column-major, column-vector matrices with
    // non-jittered projection. RTGL stores its matrices as float[16] in the same
    // (column-major) convention used by GLSL mat4, so a direct memcpy is correct.
    nrd::CommonSettings cs = {};
    if( s.viewToClip )     { std::memcpy( cs.viewToClipMatrix, s.viewToClip, sizeof( cs.viewToClipMatrix ) ); }
    if( s.viewToClipPrev ) { std::memcpy( cs.viewToClipMatrixPrev, s.viewToClipPrev, sizeof( cs.viewToClipMatrixPrev ) ); }
    if( s.worldToView )    { std::memcpy( cs.worldToViewMatrix, s.worldToView, sizeof( cs.worldToViewMatrix ) ); }
    if( s.worldToViewPrev ){ std::memcpy( cs.worldToViewMatrixPrev, s.worldToViewPrev, sizeof( cs.worldToViewMatrixPrev ) ); }
    cs.motionVectorScale[ 0 ] = s.motionVectorScale[ 0 ];
    cs.motionVectorScale[ 1 ] = s.motionVectorScale[ 1 ];
    cs.motionVectorScale[ 2 ] = s.motionVectorScale[ 2 ];
    cs.cameraJitter[ 0 ]     = s.cameraJitter[ 0 ];
    cs.cameraJitter[ 1 ]     = s.cameraJitter[ 1 ];
    cs.cameraJitterPrev[ 0 ] = s.cameraJitterPrev[ 0 ];
    cs.cameraJitterPrev[ 1 ] = s.cameraJitterPrev[ 1 ];
    cs.resourceSize[ 0 ] = cs.resourceSizePrev[ 0 ] = cs.rectSize[ 0 ] = cs.rectSizePrev[ 0 ] = s.width;
    cs.resourceSize[ 1 ] = cs.resourceSizePrev[ 1 ] = cs.rectSize[ 1 ] = cs.rectSizePrev[ 1 ] = s.height;
    cs.viewZScale       = s.viewZScale;
    cs.denoisingRange   = s.denoisingRange;
    cs.timeDeltaBetweenFrames = s.timeDelta;
    cs.frameIndex       = s.frameIndex;
    cs.accumulationMode = s.resetHistory ? nrd::AccumulationMode::CLEAR_AND_RESTART
                                          : nrd::AccumulationMode::CONTINUE;
    cs.isMotionVectorInWorldSpace = false;
    cs.enableValidation = s.enableValidation;

    if( nrd::SetCommonSettings( *instance, cs ) != nrd::Result::SUCCESS )
    {
        return false;
    }

    // ReblurSettings for the single REBLUR_DIFFUSE_SPECULAR denoiser (identifier 0).
    nrd::ReblurSettings rs = {};
    if( s.maxAccumulatedFrameNum > 0 )
    {
        rs.maxAccumulatedFrameNum = std::min( s.maxAccumulatedFrameNum,
                                              nrd::REBLUR_MAX_HISTORY_FRAME_NUM );
    }
    // The hit-distance normalization is unit-dependent (Doom units vs NRD's
    // meter-based defaults). A/B/C are scaled together by the host cvar.
    const float k = s.hitDistanceScale;
    rs.hitDistanceParameters.A *= k;
    rs.hitDistanceParameters.B *= k;
    rs.hitDistanceParameters.C *= k;

    if( nrd::SetDenoiserSettings( *instance, 0, &rs ) != nrd::Result::SUCCESS )
    {
        return false;
    }
    return true;
}

bool NRDIntegration::RecordDispatches( VkCommandBuffer        cmd,
                                       uint32_t               frameIndex,
                                       const nrd::Identifier* ids,
                                       uint32_t               idCount )
{
    if( instance == nullptr || frameIndex >= MAX_FRAMES_IN_FLIGHT )
    {
        return false;
    }
    const nrd::InstanceDesc& inst = *nrd::GetInstanceDesc( *instance );
    const nrd::LibraryDesc&  lib  = *nrd::GetLibraryDesc();
    const uint32_t cbSpace  = inst.constantBufferAndSamplersSpaceIndex;
    const uint32_t resSpace = inst.resourcesSpaceIndex;

    const nrd::DispatchDesc* dispatches  = nullptr;
    uint32_t                 dispatchCount = 0;
    if( nrd::GetComputeDispatches( *instance, ids, idCount, dispatches, dispatchCount ) !=
        nrd::Result::SUCCESS )
    {
        return false;
    }
    if( dispatchCount == 0 )
    {
        return true;
    }

    // First record after a (re)create: move every pool image to GENERAL for good.
    if( !poolsReady )
    {
        std::vector< VkImageMemoryBarrier > barriers;
        auto add = [ & ]( std::vector< NrdTexture >& pool ) {
            for( const NrdTexture& t : pool )
            {
                barriers.push_back( {
                    .sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                    .srcAccessMask       = 0,
                    .dstAccessMask       = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                    .oldLayout           = VK_IMAGE_LAYOUT_UNDEFINED,
                    .newLayout           = VK_IMAGE_LAYOUT_GENERAL,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .image               = t.image,
                    .subresourceRange    = {
                        .aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
                        .baseMipLevel   = 0,
                        .levelCount     = 1,
                        .baseArrayLayer = 0,
                        .layerCount     = 1,
                    },
                } );
            }
        };
        add( permTex );
        add( transTex );
        if( !barriers.empty() )
        {
            vkCmdPipelineBarrier( cmd,
                                  VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                  0,
                                  0, nullptr,
                                  0, nullptr,
                                  uint32_t( barriers.size() ), barriers.data() );
        }
        poolsReady = true;
    }

    // Descriptor pool reset per recorded frame (single-consumer model: one denoiser
    // lineup per frame, as in dude's H2b). The slot's fence was waited in RTGL's
    // BeginFrame, so the previous frame's sets/constants are free. Revisit with a
    // per-frame generation if a denoiser ever records twice per frame.
    VkDescriptorPool descPool = descPools[ frameIndex ];
    vkResetDescriptorPool( device, descPool, 0 );
    const uint32_t cbBase = frameIndex * cbSets * cbStride;
    if( dispatchCount > cbSets )
    {
        return false;
    }

    uint32_t cbCursor = 0;
    for( uint32_t d = 0; d < dispatchCount; d++ )
    {
        const nrd::DispatchDesc& dd   = dispatches[ d ];
        const NrdPipe&           pipe = pipes[ dd.pipelineIndex ];

        // Constants into this dispatch's ring slice.
        uint32_t cbOffset = 0;
        if( dd.constantBufferDataSize > 0 && cbMapped != nullptr )
        {
            cbOffset = cbBase + cbCursor * cbStride;
            std::memcpy( static_cast< uint8_t* >( cbMapped ) + cbOffset,
                         dd.constantBufferData,
                         dd.constantBufferDataSize );
            cbCursor++;
        }

        // The two sets for this dispatch (resources / CB+samplers).
        VkDescriptorSetLayout layouts[ 2 ] = { pipe.setLayout, cbSetLayout };
        VkDescriptorSet       sets[ 2 ]    = { VK_NULL_HANDLE, VK_NULL_HANDLE };
        VkDescriptorSetAllocateInfo ai = {
            .sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool     = descPool,
            .descriptorSetCount = 2,
            .pSetLayouts        = layouts,
        };
        if( !VkOk( vkAllocateDescriptorSets( device, &ai, sets )) )
        {
            return false;
        }

        std::vector< VkWriteDescriptorSet >&  writes      = writeScratch;
        std::vector< VkDescriptorImageInfo >& imageInfos  = imageInfoScratch;
        writes.clear();
        imageInfos.clear();
        imageInfos.reserve( dd.resourcesNum );
        writes.reserve( dd.resourcesNum + 1 );
        uint32_t texIdx = 0, storIdx = 0;
        for( uint32_t r = 0; r < dd.resourcesNum; r++ )
        {
            const nrd::ResourceDesc& res = dd.resources[ r ];
            VkImageView view = VK_NULL_HANDLE;
            if( res.type == nrd::ResourceType::PERMANENT_POOL )
            {
                view = permTex[ res.indexInPool ].view;
            }
            else if( res.type == nrd::ResourceType::TRANSIENT_POOL )
            {
                view = transTex[ res.indexInPool ].view;
            }
            else
            {
                view = userViews[ uint32_t( res.type ) ];
            }
            if( view == VK_NULL_HANDLE )
            {
                return false; // missing guide buffer: caller must SetUserView first
            }
            const bool storage = res.descriptorType == nrd::DescriptorType::STORAGE_TEXTURE;
            imageInfos.push_back( { .imageView   = view,
                                    .imageLayout = VK_IMAGE_LAYOUT_GENERAL } );
            VkWriteDescriptorSet wr = {
                .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet          = sets[ 0 ],
                .dstBinding      = ( storage
                                         ? lib.spirvBindingOffsets.storageTextureAndBufferOffset +
                                               storIdx++
                                         : lib.spirvBindingOffsets.textureOffset + texIdx++ ) +
                                   inst.resourcesBaseRegisterIndex,
                .descriptorCount = 1,
                .descriptorType  = storage ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                           : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                .pImageInfo      = &imageInfos.back(),
            };
            writes.push_back( wr );
        }
        VkDescriptorBufferInfo bi = {};
        if( pipe.hasConstantData && cb != VK_NULL_HANDLE )
        {
            bi = { .buffer = cb, .offset = cbOffset, .range = cbStride };
            writes.push_back( {
                .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet          = sets[ 1 ],
                .dstBinding      = lib.spirvBindingOffsets.constantBufferOffset +
                                   inst.constantBufferRegisterIndex,
                .descriptorCount = 1,
                .descriptorType  = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                .pBufferInfo     = &bi,
            } );
        }
        vkUpdateDescriptorSets( device, uint32_t( writes.size() ), writes.data(), 0, nullptr );

        VkDescriptorSet bound[ 2 ];
        bound[ resSpace ] = sets[ 0 ];
        bound[ cbSpace ]  = sets[ 1 ];
        vkCmdBindPipeline( cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline );
        vkCmdBindDescriptorSets( cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 2, bound,
                                 0, nullptr );
        vkCmdDispatch( cmd, dd.gridWidth, dd.gridHeight, 1 );

        // The next dispatch reads what this one wrote.
        VkMemoryBarrier mb = {
            .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        };
        vkCmdPipelineBarrier( cmd,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              0,
                              1, &mb,
                              0, nullptr,
                              0, nullptr );
    }
    return true;
}
