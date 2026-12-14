// Copyright (c) 2021 Sultim Tsyrendashiev
// MIT License
//
// Stage 4: frame re-plumbing for the vendored NRD denoiser (implementation).

#include "NRDDenoiser.h"

#include "CmdLabel.h"
#include "Framebuffers.h"
#include "GlobalUniform.h"
#include "NRDGuideBuffers.h"
#include "ShaderManager.h"

#include "Generated/ShaderCommonC.h"
#include "Generated/ShaderCommonCFramebuf.h"

#include <NRDSettings.h>

#include <cstring>

namespace RTGL1
{

namespace
{
constexpr VkFormat OUT_RADIANCE_FORMAT = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr uint32_t COMPOSITE_GROUP     = 16;

bool VkOk( VkResult r )
{
    assert( r == VK_SUCCESS );
    return r == VK_SUCCESS;
}

// nrd::CommonSettings matrices are column-major float[16]; RTGL's GlobalUniform
// stores view/projection in the same layout (GLSL mat4), so memcpy is valid.
void CopyMatrix( float* dst, const float* src )
{
    std::memcpy( dst, src, 16 * sizeof( float ) );
}
} // namespace

NRDDenoiser::NRDDenoiser( VkDevice                            _device,
                          std::shared_ptr< MemoryAllocator >  _allocator,
                          std::shared_ptr< Framebuffers >     _framebuffers,
                          std::shared_ptr< GlobalUniform >    _uniform,
                          std::shared_ptr< NRDIntegration >   _nrdIntegration,
                          std::shared_ptr< NRDGuideBuffers >  _guideBuffers,
                          const ShaderManager&                shaderManager )
    : device( _device ),
      allocator( std::move( _allocator ) ),
      framebuffers( std::move( _framebuffers ) ),
      uniform( std::move( _uniform ) ),
      nrdIntegration( std::move( _nrdIntegration ) ),
      guideBuffers( std::move( _guideBuffers ) )
{
    CreateCompositeDescriptors();
    CreateCompositePipeline( &shaderManager );
}

NRDDenoiser::~NRDDenoiser()
{
    DestroyCompositePipeline();
    DestroyCompositeDescriptors();
    DestroyOutImages();
}

bool NRDDenoiser::AllocOut( OutImage& out, uint32_t w, uint32_t h, const char* name )
{
    VkImageCreateInfo ici = {
        .sType       = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType   = VK_IMAGE_TYPE_2D,
        .format      = OUT_RADIANCE_FORMAT,
        .extent      = { w, h, 1 },
        .mipLevels   = 1,
        .arrayLayers = 1,
        .samples     = VK_SAMPLE_COUNT_1_BIT,
        .tiling      = VK_IMAGE_TILING_OPTIMAL,
        // NRD writes (STORAGE_IMAGE via its descriptor set); composite reads (SAMPLED).
        .usage       = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    if( !VkOk( vkCreateImage( device, &ici, nullptr, &out.image ) ) )
    {
        return false;
    }
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements( device, out.image, &req );
    out.memory = allocator->AllocDedicated( req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                            MemoryAllocator::AllocType::DEFAULT, name );
    if( out.memory == VK_NULL_HANDLE ||
        !VkOk( vkBindImageMemory( device, out.image, out.memory, 0 ) ) )
    {
        return false;
    }
    VkImageViewCreateInfo vwi = {
        .sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image    = out.image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format   = OUT_RADIANCE_FORMAT,
        .subresourceRange = {
            .aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel   = 0,
            .levelCount     = 1,
            .baseArrayLayer = 0,
            .layerCount     = 1,
        },
    };
    if( !VkOk( vkCreateImageView( device, &vwi, nullptr, &out.view ) ) )
    {
        return false;
    }
    SET_DEBUG_NAME( device, out.image, VK_OBJECT_TYPE_IMAGE, name );
    return true;
}

void NRDDenoiser::FreeOut( OutImage& t )
{
    if( t.view )   { vkDestroyImageView( device, t.view, nullptr ); t.view = VK_NULL_HANDLE; }
    if( t.image )  { vkDestroyImage( device, t.image, nullptr ); t.image = VK_NULL_HANDLE; }
    if( t.memory ) { MemoryAllocator::FreeDedicated( device, t.memory ); t.memory = VK_NULL_HANDLE; }
}

bool NRDDenoiser::CreateOutImages( uint32_t w, uint32_t h )
{
    static const char* names[ OUT_COUNT ] = {
        "NRD OUT_DIFF_RADIANCE_HITDIST", "NRD OUT_SPEC_RADIANCE_HITDIST", "NRD OUT_VALIDATION",
    };
    for( uint32_t i = 0; i < OUT_COUNT; i++ )
    {
        if( !AllocOut( outImages[ i ], w, h, names[ i ] ) )
        {
            return false;
        }
    }
    return true;
}

void NRDDenoiser::DestroyOutImages()
{
    for( OutImage& t : outImages )
    {
        FreeOut( t );
    }
}

void NRDDenoiser::CreateCompositeDescriptors()
{
    VkDescriptorSetLayoutBinding bindings[ 3 ] = {
        { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
          .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
        { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
          .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
        { .binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
          .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
    };
    VkDescriptorSetLayoutCreateInfo li = {
        .sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 3,
        .pBindings    = bindings,
    };
    VkOk( vkCreateDescriptorSetLayout( device, &li, nullptr, &compositeSetLayout ) );

    VkDescriptorPoolSize size = { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 3 };
    VkDescriptorPoolCreateInfo dpci = {
        .sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .flags         = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
        .maxSets       = 1,
        .poolSizeCount = 1,
        .pPoolSizes    = &size,
    };
    VkOk( vkCreateDescriptorPool( device, &dpci, nullptr, &compositePool ) );
}

void NRDDenoiser::DestroyCompositeDescriptors()
{
    if( compositePool )      { vkDestroyDescriptorPool( device, compositePool, nullptr ); compositePool = VK_NULL_HANDLE; }
    if( compositeSetLayout ) { vkDestroyDescriptorSetLayout( device, compositeSetLayout, nullptr ); compositeSetLayout = VK_NULL_HANDLE; }
    compositeSet = VK_NULL_HANDLE;
}

void NRDDenoiser::CreateCompositePipeline( const ShaderManager* shaderManager )
{
    VkDescriptorSetLayout setLayouts[] = {
        framebuffers->GetDescSetLayout(),
        uniform->GetDescSetLayout(),
        compositeSetLayout,
    };
    VkPipelineLayoutCreateInfo pli = {
        .sType          = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = uint32_t( std::size( setLayouts ) ),
        .pSetLayouts    = setLayouts,
    };
    VkOk( vkCreatePipelineLayout( device, &pli, nullptr, &compositeLayout ) );

    VkComputePipelineCreateInfo cpci = {
        .sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage  = shaderManager->GetStageInfo( "CNRDComposite" ),
        .layout = compositeLayout,
    };
    VkOk( vkCreateComputePipelines( device, VK_NULL_HANDLE, 1, &cpci, nullptr,
                                    &compositePipeline ) );
}

void NRDDenoiser::DestroyCompositePipeline()
{
    if( compositePipeline ) { vkDestroyPipeline( device, compositePipeline, nullptr ); compositePipeline = VK_NULL_HANDLE; }
    if( compositeLayout )   { vkDestroyPipelineLayout( device, compositeLayout, nullptr ); compositeLayout = VK_NULL_HANDLE; }
}

void NRDDenoiser::OnShaderReload( const ShaderManager* shaderManager )
{
    DestroyCompositePipeline();
    CreateCompositePipeline( shaderManager );
}

bool NRDDenoiser::PrepareForSize( uint32_t renderWidth, uint32_t renderHeight )
{
    if( ready && width == renderWidth && height == renderHeight &&
        nrdIntegration->IsReady() )
    {
        return true;
    }
    ready = false;

    if( compositeSet != VK_NULL_HANDLE )
    {
        vkDeviceWaitIdle( device );
        DestroyOutImages();
        vkFreeDescriptorSets( device, compositePool, 1, &compositeSet );
        compositeSet = VK_NULL_HANDLE;
    }

    // The NRD instance + guide buffers + OUT images all key off the same resolution.
    if( !guideBuffers->PrepareForSize( renderWidth, renderHeight ) ||
        !nrdIntegration->Create( renderWidth, renderHeight ) ||
        !CreateOutImages( renderWidth, renderHeight ) )
    {
        return false;
    }

    VkDescriptorSetAllocateInfo ai = {
        .sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool     = compositePool,
        .descriptorSetCount = 1,
        .pSetLayouts        = &compositeSetLayout,
    };
    if( !VkOk( vkAllocateDescriptorSets( device, &ai, &compositeSet ) ) )
    {
        return false;
    }
    VkDescriptorImageInfo infos[ 3 ] = {
        { .imageView = outImages[ OUT_DIFF ].view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL },
        { .imageView = outImages[ OUT_SPEC ].view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL },
        { .imageView = outImages[ OUT_VALIDATION ].view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL },
    };
    VkWriteDescriptorSet writes[ 3 ] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = compositeSet,
          .dstBinding = 0, .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &infos[ 0 ] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = compositeSet,
          .dstBinding = 1, .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &infos[ 1 ] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = compositeSet,
          .dstBinding = 2, .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &infos[ 2 ] },
    };
    vkUpdateDescriptorSets( device, 3, writes, 0, nullptr );

    // Register every user (non-pool) resource NRD's lineup consumes. IN_MV is a
    // dedicated full-res logical guide image written by Prepass A: RTGL's own
    // framebufMotion is CHECKERBOARD-PACKED, so it cannot be bound directly as
    // NRD's full-res (checkerboardMode=OFF) motion input.
    nrdIntegration->SetUserView( nrd::ResourceType::IN_MV,
        guideBuffers->GetView( nrd::ResourceType::IN_MV ) );
    nrdIntegration->SetUserView( nrd::ResourceType::IN_NORMAL_ROUGHNESS,
        guideBuffers->GetView( nrd::ResourceType::IN_NORMAL_ROUGHNESS ) );
    nrdIntegration->SetUserView( nrd::ResourceType::IN_VIEWZ,
        guideBuffers->GetView( nrd::ResourceType::IN_VIEWZ ) );
    nrdIntegration->SetUserView( nrd::ResourceType::IN_DIFF_RADIANCE_HITDIST,
        guideBuffers->GetView( nrd::ResourceType::IN_DIFF_RADIANCE_HITDIST ) );
    nrdIntegration->SetUserView( nrd::ResourceType::IN_SPEC_RADIANCE_HITDIST,
        guideBuffers->GetView( nrd::ResourceType::IN_SPEC_RADIANCE_HITDIST ) );
    nrdIntegration->SetUserView( nrd::ResourceType::OUT_DIFF_RADIANCE_HITDIST,
        outImages[ OUT_DIFF ].view );
    nrdIntegration->SetUserView( nrd::ResourceType::OUT_SPEC_RADIANCE_HITDIST,
        outImages[ OUT_SPEC ].view );
    nrdIntegration->SetUserView( nrd::ResourceType::OUT_VALIDATION,
        outImages[ OUT_VALIDATION ].view );

    width  = renderWidth;
    height = renderHeight;
    firstRecord = true;
    ready  = true;
    return true;
}

bool NRDDenoiser::FillFrameSettings( NRDIntegration::FrameSettings& fs,
                                     uint32_t                       frameIndex,
                                     const NRDDenoiserParams&       params ) const
{
    const ShGlobalUniform* gu = uniform->GetData();
    if( gu == nullptr )
    {
        return false;
    }
    fs = {};
    fs.viewToClip      = gu->projection;
    fs.viewToClipPrev  = gu->projectionPrev;
    fs.worldToView     = gu->view;
    fs.worldToViewPrev = gu->viewPrev;
    fs.motionVectorScale[ 0 ] = params.motionVectorScale[ 0 ];
    fs.motionVectorScale[ 1 ] = params.motionVectorScale[ 1 ];
    fs.motionVectorScale[ 2 ] = 0.0f; // 2D screen-space motion
    fs.cameraJitter[ 0 ]     = gu->jitterX;
    fs.cameraJitter[ 1 ]     = gu->jitterY;
    fs.cameraJitterPrev[ 0 ] = gu->jitterX;
    fs.cameraJitterPrev[ 1 ] = gu->jitterY;
    fs.denoisingRange   = params.denoisingRange;
    fs.viewZScale       = params.viewZScale;
    // timeDeltaBetweenFrames is in milliseconds; GlobalUniform::timeDelta is seconds.
    fs.timeDelta        = gu->timeDelta * 1000.0f;
    fs.width            = uint16_t( width );
    fs.height           = uint16_t( height );
    fs.frameIndex       = gu->frameId; // monotonic counter, NOT the in-flight slot
    fs.resetHistory     = params.resetHistory || firstRecord;
    fs.enableValidation = params.enableValidation;
    fs.maxAccumulatedFrameNum = params.maxAccumulatedFrameNum;
    fs.hitDistanceScale = params.hitDistanceScale;
    return true;
}

bool NRDDenoiser::RecordComposite( VkCommandBuffer cmd, uint32_t frameIndex )
{
    auto label = CmdLabel{ cmd, "NRD composite" };

    // framebufPreFinal is written by this pass; the SVGF path writes it in its
    // last a-trous iteration. Barrier it as ImageComposition does before consuming.
    FramebufferImageIndex fs[] = { FramebufferImageIndex::FB_IMAGE_INDEX_PRE_FINAL };
    framebuffers->BarrierMultiple( cmd, frameIndex, fs );

    vkCmdBindPipeline( cmd, VK_PIPELINE_BIND_POINT_COMPUTE, compositePipeline );
    VkDescriptorSet sets[] = {
        framebuffers->GetDescSet( frameIndex ),
        uniform->GetDescSet( frameIndex ),
        compositeSet,
    };
    vkCmdBindDescriptorSets( cmd, VK_PIPELINE_BIND_POINT_COMPUTE, compositeLayout, 0,
                             uint32_t( std::size( sets ) ), sets, 0, nullptr );
    vkCmdDispatch( cmd,
                   ( width + COMPOSITE_GROUP - 1 ) / COMPOSITE_GROUP,
                   ( height + COMPOSITE_GROUP - 1 ) / COMPOSITE_GROUP,
                   1 );
    return true;
}

bool NRDDenoiser::Record( VkCommandBuffer          cmd,
                          uint32_t                 frameIndex,
                          const NRDDenoiserParams& params )
{
    if( !ready || !nrdIntegration->IsReady() )
    {
        return false;
    }

    // The FINAL pass + primary raygen wrote these G-buffer channels earlier in
    // the frame; barrier compute->compute before the prepass samplers read them
    // (mirrors Denoiser::Denoise's temporal-accumulation barrier).
    {
        FramebufferImageIndex fs[] = {
            FramebufferImageIndex::FB_IMAGE_INDEX_MOTION,
            FramebufferImageIndex::FB_IMAGE_INDEX_DEPTH_WORLD,
            FramebufferImageIndex::FB_IMAGE_INDEX_NORMAL,
            FramebufferImageIndex::FB_IMAGE_INDEX_METALLIC_ROUGHNESS,
            FramebufferImageIndex::FB_IMAGE_INDEX_VIEW_DIRECTION,
            FramebufferImageIndex::FB_IMAGE_INDEX_UNFILTERED_DIRECT,
            FramebufferImageIndex::FB_IMAGE_INDEX_UNFILTERED_SPECULAR,
            FramebufferImageIndex::FB_IMAGE_INDEX_UNFILTERED_INDIR,
            FramebufferImageIndex::FB_IMAGE_INDEX_ALBEDO,
            FramebufferImageIndex::FB_IMAGE_INDEX_THROUGHPUT,
            FramebufferImageIndex::FB_IMAGE_INDEX_IS_SKY,
        };
        framebuffers->BarrierMultiple( cmd, frameIndex, fs );
    }

    // 1) guide prepasses (produce IN_NORMAL_ROUGHNESS / IN_VIEWZ / radiance+hitT / IN_MV).
    if( !guideBuffers->Record( cmd, frameIndex ) )
    {
        return false;
    }

    // 2) push this frame's settings into the NRD instance (before dispatches, so
    //    GetComputeDispatches produces constants reflecting them).
    NRDIntegration::FrameSettings fs;
    if( !FillFrameSettings( fs, frameIndex, params ) ||
        !nrdIntegration->UpdateSettings( fs ) )
    {
        return false;
    }

    // 3) OUT images are freshly allocated in GENERAL on first record. Transition
    //    UNDEFINED -> GENERAL once (NRD writes them as storage images in GENERAL).
    if( firstRecord )
    {
        VkImageMemoryBarrier barriers[ OUT_COUNT ];
        for( uint32_t i = 0; i < OUT_COUNT; i++ )
        {
            barriers[ i ] = {
                .sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .srcAccessMask       = 0,
                .dstAccessMask       = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                .oldLayout           = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout           = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image               = outImages[ i ].image,
                .subresourceRange    = {
                    .aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
                    .baseMipLevel   = 0,
                    .levelCount     = 1,
                    .baseArrayLayer = 0,
                    .layerCount     = 1,
                },
            };
        }
        vkCmdPipelineBarrier( cmd,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              0, 0, nullptr, 0, nullptr, OUT_COUNT, barriers );
    }

    // 4) NRD compute dispatches (single REBLUR_DIFFUSE_SPECULAR, identifier 0).
    const nrd::Identifier ids[] = { 0 };
    if( !nrdIntegration->RecordDispatches( cmd, frameIndex, ids, 1 ) )
    {
        return false;
    }

    // 5) composite OUT -> framebufPreFinal (downstream order unchanged).
    if( !RecordComposite( cmd, frameIndex ) )
    {
        return false;
    }

    firstRecord = false;
    return true;
}

} // namespace RTGL1
