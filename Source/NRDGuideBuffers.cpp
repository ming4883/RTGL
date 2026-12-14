// Copyright (c) 2020-2021 Sultim Tsyrendashiev
// MIT License
//
// Stage 3: NRD guide-buffer production (implementation).

#include "NRDGuideBuffers.h"

#include "CmdLabel.h"
#include "Framebuffers.h"
#include "GlobalUniform.h"
#include "ShaderManager.h"

namespace RTGL1
{

namespace
{
constexpr uint32_t GROUP_SIZE = 16;

VkFormat GuideFormat( NRDGuideBuffers::Binding b )
{
    switch( b )
    {
        case NRDGuideBuffers::BINDING_NORMAL_ROUGHNESS:
            return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
        case NRDGuideBuffers::BINDING_VIEWZ:
            return VK_FORMAT_R16_SFLOAT;
        case NRDGuideBuffers::BINDING_MV:
            return VK_FORMAT_R16G16B16A16_SFLOAT;
        default:
            return VK_FORMAT_R16G16B16A16_SFLOAT;
    }
}

const char* GuideName( NRDGuideBuffers::Binding b )
{
    switch( b )
    {
        case NRDGuideBuffers::BINDING_NORMAL_ROUGHNESS: return "NRD IN_NORMAL_ROUGHNESS";
        case NRDGuideBuffers::BINDING_VIEWZ:           return "NRD IN_VIEWZ";
        case NRDGuideBuffers::BINDING_DIFF_RADIANCE:   return "NRD IN_DIFF_RADIANCE_HITDIST";
        case NRDGuideBuffers::BINDING_SPEC_RADIANCE:   return "NRD IN_SPEC_RADIANCE_HITDIST";
        case NRDGuideBuffers::BINDING_MV:              return "NRD IN_MV";
        default:                                       return "NRD guide";
    }
}

bool VkOk( VkResult r )
{
    assert( r == VK_SUCCESS );
    return r == VK_SUCCESS;
}
} // namespace

NRDGuideBuffers::NRDGuideBuffers( VkDevice                           _device,
                                  std::shared_ptr< MemoryAllocator > _allocator,
                                  std::shared_ptr< Framebuffers >    _framebuffers,
                                  std::shared_ptr< GlobalUniform >   _uniform,
                                  const ShaderManager&               shaderManager )
    : device( _device ),
      allocator( std::move( _allocator ) ),
      framebuffers( std::move( _framebuffers ) ),
      uniform( std::move( _uniform ) )
{
    CreateDescriptors();
    CreatePipelines( &shaderManager );
}

NRDGuideBuffers::~NRDGuideBuffers()
{
    DestroyPipelines();
    DestroyDescriptors();
    DestroyImages();
}

bool NRDGuideBuffers::AllocImage( Image& out, VkFormat format, uint32_t w, uint32_t h,
                                  const char* name )
{
    VkImageCreateInfo ici = {
        .sType       = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType   = VK_IMAGE_TYPE_2D,
        .format      = format,
        .extent      = { w, h, 1 },
        .mipLevels   = 1,
        .arrayLayers = 1,
        .samples     = VK_SAMPLE_COUNT_1_BIT,
        .tiling      = VK_IMAGE_TILING_OPTIMAL,
        // STORAGE: written by prepass compute; SAMPLED: read by NRD dispatches.
        .usage       = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    if( !VkOk( vkCreateImage( device, &ici, nullptr, &out.image ) ) )
    {
        return false;
    }
    VkMemoryRequirements memReqs = {};
    vkGetImageMemoryRequirements( device, out.image, &memReqs );
    out.memory = allocator->AllocDedicated( memReqs,
                                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                            MemoryAllocator::AllocType::DEFAULT,
                                            name );
    if( out.memory == VK_NULL_HANDLE ||
        !VkOk( vkBindImageMemory( device, out.image, out.memory, 0 ) ) )
    {
        return false;
    }
    VkImageViewCreateInfo vwi = {
        .sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image    = out.image,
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
    if( !VkOk( vkCreateImageView( device, &vwi, nullptr, &out.view ) ) )
    {
        return false;
    }
    SET_DEBUG_NAME( device, out.image, VK_OBJECT_TYPE_IMAGE, name );
    return true;
}

void NRDGuideBuffers::FreeImage( Image& t )
{
    if( t.view )   { vkDestroyImageView( device, t.view, nullptr ); t.view = VK_NULL_HANDLE; }
    if( t.image )  { vkDestroyImage( device, t.image, nullptr ); t.image = VK_NULL_HANDLE; }
    if( t.memory ) { MemoryAllocator::FreeDedicated( device, t.memory ); t.memory = VK_NULL_HANDLE; }
}

bool NRDGuideBuffers::CreateImages( uint32_t w, uint32_t h )
{
    for( uint32_t i = 0; i < BINDING_COUNT; i++ )
    {
        const Binding b = Binding( i );
        if( !AllocImage( images[ i ], GuideFormat( b ), w, h, GuideName( b ) ) )
        {
            return false;
        }
    }
    return true;
}

void NRDGuideBuffers::DestroyImages()
{
    for( Image& t : images )
    {
        FreeImage( t );
    }
}

void NRDGuideBuffers::CreateDescriptors()
{
    // One storage-image binding per guide, in binding order matching the .comp layouts.
    VkDescriptorSetLayoutBinding bindings[ BINDING_COUNT ];
    for( uint32_t i = 0; i < BINDING_COUNT; i++ )
    {
        bindings[ i ] = {
            .binding         = i,
            .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .descriptorCount = 1,
            .stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT,
        };
    }
    VkDescriptorSetLayoutCreateInfo li = {
        .sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = BINDING_COUNT,
        .pBindings    = bindings,
    };
    VkOk( vkCreateDescriptorSetLayout( device, &li, nullptr, &guidesSetLayout ) );

    VkDescriptorPoolSize size = { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, BINDING_COUNT };
    VkDescriptorPoolCreateInfo dpci = {
        .sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .flags         = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
        .maxSets       = 1,
        .poolSizeCount = 1,
        .pPoolSizes    = &size,
    };
    VkOk( vkCreateDescriptorPool( device, &dpci, nullptr, &descPool ) );
}

void NRDGuideBuffers::DestroyDescriptors()
{
    if( descPool )
    {
        vkDestroyDescriptorPool( device, descPool, nullptr );
        descPool = VK_NULL_HANDLE;
    }
    if( guidesSetLayout )
    {
        vkDestroyDescriptorSetLayout( device, guidesSetLayout, nullptr );
        guidesSetLayout = VK_NULL_HANDLE;
    }
    descSet = VK_NULL_HANDLE;
}

void NRDGuideBuffers::CreatePipelines( const ShaderManager* shaderManager )
{
    // set 0 = framebuffers, set 1 = global uniform, set 2 = NRD guide outputs.
    VkDescriptorSetLayout setLayouts[] = {
        framebuffers->GetDescSetLayout(),
        uniform->GetDescSetLayout(),
        guidesSetLayout,
    };
    VkPipelineLayoutCreateInfo pli = {
        .sType          = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = uint32_t( std::size( setLayouts ) ),
        .pSetLayouts    = setLayouts,
    };
    VkOk( vkCreatePipelineLayout( device, &pli, nullptr, &pipelineLayout ) );

    auto make = [ & ]( const char* shader, VkPipeline& out ) {
        VkComputePipelineCreateInfo cpci = {
            .sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage  = shaderManager->GetStageInfo( shader ),
            .layout = pipelineLayout,
        };
        VkOk( vkCreateComputePipelines( device, VK_NULL_HANDLE, 1, &cpci, nullptr, &out ) );
    };
    make( "CNRDGuides", guidesPipeline );
    make( "CNRDRadiance", radiancePipeline );
}

void NRDGuideBuffers::DestroyPipelines()
{
    if( guidesPipeline )   { vkDestroyPipeline( device, guidesPipeline, nullptr ); guidesPipeline = VK_NULL_HANDLE; }
    if( radiancePipeline ) { vkDestroyPipeline( device, radiancePipeline, nullptr ); radiancePipeline = VK_NULL_HANDLE; }
    if( pipelineLayout )   { vkDestroyPipelineLayout( device, pipelineLayout, nullptr ); pipelineLayout = VK_NULL_HANDLE; }
}

void NRDGuideBuffers::OnShaderReload( const ShaderManager* shaderManager )
{
    DestroyPipelines();
    CreatePipelines( shaderManager );
}

bool NRDGuideBuffers::PrepareForSize( uint32_t renderWidth, uint32_t renderHeight )
{
    if( width == renderWidth && height == renderHeight && descSet != VK_NULL_HANDLE )
    {
        return true;
    }
    // Images are recreated; drain the GPU so no in-flight frame still samples them.
    if( descSet != VK_NULL_HANDLE )
    {
        vkDeviceWaitIdle( device );
        DestroyImages();
        vkFreeDescriptorSets( device, descPool, 1, &descSet );
        descSet = VK_NULL_HANDLE;
    }
    if( !CreateImages( renderWidth, renderHeight ) )
    {
        return false;
    }

    VkDescriptorSetAllocateInfo ai = {
        .sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool     = descPool,
        .descriptorSetCount = 1,
        .pSetLayouts        = &guidesSetLayout,
    };
    if( !VkOk( vkAllocateDescriptorSets( device, &ai, &descSet ) ) )
    {
        return false;
    }
    VkDescriptorImageInfo infos[ BINDING_COUNT ];
    VkWriteDescriptorSet  writes[ BINDING_COUNT ];
    for( uint32_t i = 0; i < BINDING_COUNT; i++ )
    {
        infos[ i ] = { .imageView = images[ i ].view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL };
        writes[ i ] = {
            .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet          = descSet,
            .dstBinding      = i,
            .descriptorCount = 1,
            .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .pImageInfo      = &infos[ i ],
        };
    }
    vkUpdateDescriptorSets( device, BINDING_COUNT, writes, 0, nullptr );

    width  = renderWidth;
    height = renderHeight;
    layoutTransitionDone = false;
    return true;
}

bool NRDGuideBuffers::Record( VkCommandBuffer cmd, uint32_t frameIndex )
{
    if( descSet == VK_NULL_HANDLE || guidesPipeline == VK_NULL_HANDLE ||
        radiancePipeline == VK_NULL_HANDLE )
    {
        return false;
    }

    auto label = CmdLabel{ cmd, "NRD guide prepasses" };

    // The images are freshly allocated in PrepareForSize (UNDEFINED); transition
    // them to GENERAL once, on the first record after that. They stay in GENERAL
    // for their whole life (NRD descriptors are written with GENERAL).
    if( !layoutTransitionDone )
    {
        VkImageMemoryBarrier barriers[ BINDING_COUNT ];
        for( uint32_t i = 0; i < BINDING_COUNT; i++ )
        {
            barriers[ i ] = {
                .sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .srcAccessMask       = 0,
                .dstAccessMask       = VK_ACCESS_SHADER_WRITE_BIT,
                .oldLayout           = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout           = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image               = images[ i ].image,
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
                              VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              0, 0, nullptr, 0, nullptr,
                              BINDING_COUNT, barriers );
        layoutTransitionDone = true;
    }

    VkDescriptorSet sets[] = {
        framebuffers->GetDescSet( frameIndex ),
        uniform->GetDescSet( frameIndex ),
        descSet,
    };
    const uint32_t groupsX = ( width + GROUP_SIZE - 1 ) / GROUP_SIZE;
    const uint32_t groupsY = ( height + GROUP_SIZE - 1 ) / GROUP_SIZE;

    vkCmdBindPipeline( cmd, VK_PIPELINE_BIND_POINT_COMPUTE, guidesPipeline );
    vkCmdBindDescriptorSets( cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0,
                             uint32_t( std::size( sets ) ), sets, 0, nullptr );
    vkCmdDispatch( cmd, groupsX, groupsY, 1 );

    // Prepass B reads the same framebuffer samplers (not A's outputs), so a
    // compute->compute write barrier is enough to order A before B for safety.
    VkMemoryBarrier mb = {
        .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
    };
    vkCmdPipelineBarrier( cmd,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          0, 1, &mb, 0, nullptr, 0, nullptr );

    vkCmdBindPipeline( cmd, VK_PIPELINE_BIND_POINT_COMPUTE, radiancePipeline );
    vkCmdDispatch( cmd, groupsX, groupsY, 1 );
    return true;
}

VkImageView NRDGuideBuffers::GetView( nrd::ResourceType type ) const
{
    switch( type )
    {
        case nrd::ResourceType::IN_NORMAL_ROUGHNESS:      return images[ BINDING_NORMAL_ROUGHNESS ].view;
        case nrd::ResourceType::IN_VIEWZ:                 return images[ BINDING_VIEWZ ].view;
        case nrd::ResourceType::IN_MV:                    return images[ BINDING_MV ].view;
        case nrd::ResourceType::IN_DIFF_RADIANCE_HITDIST: return images[ BINDING_DIFF_RADIANCE ].view;
        case nrd::ResourceType::IN_SPEC_RADIANCE_HITDIST: return images[ BINDING_SPEC_RADIANCE ].view;
        default:                                          return VK_NULL_HANDLE;
    }
}

} // namespace RTGL1
