// Copyright (c) 2022 Sultim Tsyrendashiev
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "Volumetric.h"

#include "CmdLabel.h"
#include "ShaderManager.h"
#include "Generated/ShaderCommonC.h"
#include "Utils.h"

static_assert( ILLUMINATION_VOLUME_ == ILLUMINATION_VOLUME ); // redefinition, to not include ShaderCommonC

namespace
{
// must be in sync with declaration in shaders
constexpr VkFormat SCATTERING_VOLUME_FORMAT   = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr VkFormat ILLUMINATION_VOLUME_FORMAT = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
}

RTGL1::Volumetric::Volumetric( VkDevice              _device,
                               CommandBufferManager& _cmdManager,
                               MemoryAllocator&      _allocator,
                               const ShaderManager&  _shaderManager,
                               const GlobalUniform&  _uniform,
                               const BlueNoise&      _rnd,
                               const Framebuffers&   _framebuffers,
                               VkDescriptorSetLayout _vertexDataDescSetLayout,
                               VkDescriptorSetLayout _lightSourcesDescSetLayout,
                               VkDescriptorSetLayout _tlasDescSetLayout,
                               bool                  _supportsRayQueryAndPositionFetch )
    : device( _device )
    , supportsRayQueryAndPositionFetch( _supportsRayQueryAndPositionFetch )
{
    CreateSampler();
    CreateImages( _cmdManager, _allocator );
#if ILLUMINATION_VOLUME
    CreateVolShadowMapImage( _cmdManager, _allocator );
#endif
#if ILLUMINATION_VOLUME
    emissiveSurfels.Init(
        _allocator,
        sizeof( uint32_t ) + EMISSIVE_SURFEL_MAX_COUNT * 3 * sizeof( float ) * 4,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        "Emissive Surfels" );
#endif
    CreateDescriptors();
    UpdateDescriptors();
    CreatePipelineLayouts(
        _uniform, _rnd, _framebuffers, _vertexDataDescSetLayout,
        _lightSourcesDescSetLayout, _tlasDescSetLayout );
    CreatePipelines( _shaderManager );
}

RTGL1::Volumetric::~Volumetric()
{
    vkDestroyDescriptorSetLayout( device, descLayout, nullptr );
    vkDestroyDescriptorPool( device, descPool, nullptr );
    vkDestroySampler( device, volumeSampler, nullptr );
    for( auto i : scattering )
    {
        vkDestroyImage( device, i.image, nullptr );
        vkDestroyImageView( device, i.view, nullptr );
        MemoryAllocator::FreeDedicated( device, i.memory );
    }
#if ILLUMINATION_VOLUME
    vkDestroyImage( device, illumination.image, nullptr );
    vkDestroyImageView( device, illumination.view, nullptr );
    MemoryAllocator::FreeDedicated( device, illumination.memory );
    emissiveSurfels.Destroy();
    vkDestroyImageView( device, volShadowMapStorageView, nullptr );
    vkDestroyImageView( device, volShadowMap.view, nullptr );
    vkDestroyImage( device, volShadowMap.image, nullptr );
    MemoryAllocator::FreeDedicated( device, volShadowMap.memory );
    vkDestroyPipelineLayout( device, surfelBuildPipelineLayout, nullptr );
    vkDestroyPipelineLayout( device, emissiveInjectPipelineLayout, nullptr );
    vkDestroyPipelineLayout( device, volShadowProbePipelineLayout, nullptr );
#endif
    vkDestroyPipelineLayout( device, processPipelineLayout, nullptr );
    vkDestroyPipelineLayout( device, accumPipelineLayout, nullptr );
    DestroyPipelines();
}

void RTGL1::Volumetric::ProcessScattering( VkCommandBuffer      cmd,
                                           uint32_t             frameIndex,
                                           const GlobalUniform& uniform,
                                           const BlueNoise&     rnd,
                                           const Framebuffers&  framebuffers,
                                           float                maxHistoryLength )
{
    CmdLabel label( cmd, "Volumetric Process" );

    // sync
    {
        VkImageMemoryBarrier2 b = {
            .sType        = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .pNext        = nullptr,
            .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                            VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
            .srcAccessMask       = VK_ACCESS_2_SHADER_WRITE_BIT,
            .dstStageMask        = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
            .dstAccessMask       = VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT,
            .oldLayout           = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout           = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = 0,
            .dstQueueFamilyIndex = 0,
            .image               = scattering[ frameIndex ].image,
            .subresourceRange    = { .aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
                                     .baseMipLevel   = 0,
                                     .levelCount     = 1,
                                     .baseArrayLayer = 0,
                                     .layerCount     = 1 },
        };
        VkDependencyInfoKHR info = {
            .sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers    = &b,
        };
        svkCmdPipelineBarrier2KHR( cmd, &info );
    }

    // sum
    {
        vkCmdBindPipeline( cmd, VK_PIPELINE_BIND_POINT_COMPUTE, processPipeline );

        VkDescriptorSet sets[] = {
            this->GetDescSet( frameIndex ),
            uniform.GetDescSet( frameIndex ),
            rnd.GetDescSet(),
        };
        vkCmdBindDescriptorSets( cmd,
                                 VK_PIPELINE_BIND_POINT_COMPUTE,
                                 processPipelineLayout,
                                 0,
                                 std::size( sets ),
                                 sets,
                                 0,
                                 nullptr );

        vkCmdDispatch(
            cmd,
            Utils::GetWorkGroupCountT( VOLUMETRIC_SIZE_X, COMPUTE_VOLUMETRIC_GROUP_SIZE_X ),
            Utils::GetWorkGroupCountT( VOLUMETRIC_SIZE_Y, COMPUTE_VOLUMETRIC_GROUP_SIZE_Y ),
            1 );
    }

    // sync to read scattering 3D image for screen space accum / rasterized world geometry
    {
        VkImageMemoryBarrier2 b = {
            .sType         = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .pNext         = nullptr,
            .srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
            .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
            .dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR |
                            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .dstAccessMask       = VK_ACCESS_2_SHADER_READ_BIT_KHR,
            .oldLayout           = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout           = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = 0,
            .dstQueueFamilyIndex = 0,
            .image               = scattering[ frameIndex ].image,
            .subresourceRange    = { .aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
                                     .baseMipLevel   = 0,
                                     .levelCount     = 1,
                                     .baseArrayLayer = 0,
                                     .layerCount     = 1 },
        };
        VkDependencyInfoKHR info = {
            .sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers    = &b,
        };
        svkCmdPipelineBarrier2KHR( cmd, &info );
    }

    // accumulate to screen space
    {
        vkCmdBindPipeline( cmd, VK_PIPELINE_BIND_POINT_COMPUTE, accumPipeline );

        VkDescriptorSet sets[] = {
            this->GetDescSet( frameIndex ),
            uniform.GetDescSet( frameIndex ),
            rnd.GetDescSet(),
            framebuffers.GetDescSet( frameIndex ),
        };
        vkCmdBindDescriptorSets( cmd,
                                 VK_PIPELINE_BIND_POINT_COMPUTE,
                                 accumPipelineLayout,
                                 0,
                                 std::size( sets ),
                                 sets,
                                 0,
                                 nullptr );

        vkCmdPushConstants( cmd,
                            accumPipelineLayout,
                            VK_SHADER_STAGE_COMPUTE_BIT,
                            0,
                            sizeof( maxHistoryLength ),
                            &maxHistoryLength );

        vkCmdDispatch( cmd,
                       Utils::GetWorkGroupCount( uniform.GetData()->renderWidth,
                                                 COMPUTE_SCATTER_ACCUM_GROUP_SIZE_X ),
                       Utils::GetWorkGroupCount( uniform.GetData()->renderHeight,
                                                 COMPUTE_SCATTER_ACCUM_GROUP_SIZE_X ),
                       1 );
    }
}

void RTGL1::Volumetric::BarrierToReadIllumination( VkCommandBuffer cmd )
{
#if ILLUMINATION_VOLUME
    VkImageMemoryBarrier2 b = {
        .sType         = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .pNext         = nullptr,
        .srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
        .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
        .dstStageMask =
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
        .dstAccessMask       = VK_ACCESS_2_SHADER_READ_BIT_KHR,
        .oldLayout           = VK_IMAGE_LAYOUT_GENERAL,
        .newLayout           = VK_IMAGE_LAYOUT_GENERAL,
        .srcQueueFamilyIndex = 0,
        .dstQueueFamilyIndex = 0,
        .image               = illumination.image,
        .subresourceRange    = { .aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
                                 .baseMipLevel   = 0,
                                 .levelCount     = 1,
                                 .baseArrayLayer = 0,
                                 .layerCount     = 1 },
    };

    VkDependencyInfoKHR info = {
        .sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR,
        .imageMemoryBarrierCount = 1,
        .pImageMemoryBarriers    = &b,
    };

    svkCmdPipelineBarrier2KHR( cmd, &info );
#endif
}

void RTGL1::Volumetric::OnShaderReload( const ShaderManager* shaderManager )
{
    DestroyPipelines();
    CreatePipelines( *shaderManager );
}

void RTGL1::Volumetric::CreateSampler()
{
    VkSamplerCreateInfo info = {
        .sType                   = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter               = VK_FILTER_LINEAR,
        .minFilter               = VK_FILTER_LINEAR,
        .mipmapMode              = VK_SAMPLER_MIPMAP_MODE_LINEAR,
        .addressModeU            = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV            = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW            = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .mipLodBias              = 0.0f,
        .anisotropyEnable        = VK_FALSE,
        .maxAnisotropy           = 0,
        .compareEnable           = VK_FALSE,
        .minLod                  = 0.0f,
        .maxLod                  = VK_LOD_CLAMP_NONE,
        .borderColor             = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
        .unnormalizedCoordinates = VK_FALSE,
    };

    VkResult r = vkCreateSampler( device, &info, nullptr, &volumeSampler );
    VK_CHECKERROR( r );
}

void RTGL1::Volumetric::CreateImages( CommandBufferManager& cmdManager, MemoryAllocator& allocator )
{
    VkCommandBuffer cmd = cmdManager.StartGraphicsCmd();

    std::tuple< VolumeDef*, VkFormat, const char* > all[] = {
        { &scattering[ 0 ], SCATTERING_VOLUME_FORMAT, "Scattering Volume" },
        { &scattering[ 1 ], SCATTERING_VOLUME_FORMAT, "Scattering Volume" },
#if ILLUMINATION_VOLUME
        { &illumination, ILLUMINATION_VOLUME_FORMAT, "Illumination Volume" },
#endif
    };

    for( auto& [ dst, format, debugName ] : all )
    {
        VkImageCreateInfo info = {
            .sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .imageType     = VK_IMAGE_TYPE_3D,
            .format        = format,
            .extent        = {
                .width  = VOLUMETRIC_SIZE_X,
                .height = VOLUMETRIC_SIZE_Y,
                .depth  = VOLUMETRIC_SIZE_Z,
            },
            .mipLevels     = 1,
            .arrayLayers   = 1,
            .samples       = VK_SAMPLE_COUNT_1_BIT,
            .tiling        = VK_IMAGE_TILING_OPTIMAL,
            .usage         = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        };

        VkResult r = vkCreateImage( device, &info, nullptr, &dst->image );
        VK_CHECKERROR( r );

        SET_DEBUG_NAME( device, dst->image, VK_OBJECT_TYPE_IMAGE, debugName );


        VkMemoryRequirements memReqs;
        vkGetImageMemoryRequirements( device, dst->image, &memReqs );

        dst->memory = allocator.AllocDedicated( memReqs,
                                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                                MemoryAllocator::AllocType::DEFAULT,
                                                debugName );

        r = vkBindImageMemory( device, dst->image, dst->memory, 0 );
        VK_CHECKERROR( r );


        VkImageViewCreateInfo viewInfo = {
            .sType            = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image            = dst->image,
            .viewType         = VK_IMAGE_VIEW_TYPE_3D,
            .format           = format,
            .subresourceRange = { .aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
                                  .baseMipLevel   = 0,
                                  .levelCount     = 1,
                                  .baseArrayLayer = 0,
                                  .layerCount     = 1 },
        };

        r = vkCreateImageView( device, &viewInfo, nullptr, &dst->view );
        VK_CHECKERROR( r );

        SET_DEBUG_NAME( device, dst->view, VK_OBJECT_TYPE_IMAGE_VIEW, debugName );

        // to general layout
        Utils::BarrierImage( cmd,
                             dst->image,
                             0,
                             VK_ACCESS_SHADER_WRITE_BIT,
                             VK_IMAGE_LAYOUT_UNDEFINED,
                             VK_IMAGE_LAYOUT_GENERAL );
    }

    cmdManager.Submit( cmd );
    cmdManager.WaitGraphicsIdle();
}

#if ILLUMINATION_VOLUME
void RTGL1::Volumetric::CreateVolShadowMapImage( CommandBufferManager& cmdManager,
                                                  MemoryAllocator&      allocator )
{
    // P0: a 2D array image, one VOL_SHADOW_MAP_SIZE^2 r32f layer per light.
    // Two views: storage (compute writes in P2) and sampled (inject reads in
    // P1/P3). Nothing dispatches against it in P0.
    VkCommandBuffer cmd = cmdManager.StartGraphicsCmd();

    VkImageCreateInfo info = {
        .sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType     = VK_IMAGE_TYPE_2D,
        .format        = VK_FORMAT_R32_SFLOAT,
        .extent        = { .width  = VOL_SHADOW_MAP_SIZE,
                           .height = VOL_SHADOW_MAP_SIZE,
                           .depth  = 1 },
        .mipLevels     = 1,
        .arrayLayers   = VOL_SHADOW_MAP_MAX_LIGHTS,
        .samples       = VK_SAMPLE_COUNT_1_BIT,
        .tiling        = VK_IMAGE_TILING_OPTIMAL,
        .usage         = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                         VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };

    VkResult r = vkCreateImage( device, &info, nullptr, &volShadowMap.image );
    VK_CHECKERROR( r );
    SET_DEBUG_NAME( device, volShadowMap.image, VK_OBJECT_TYPE_IMAGE, "Vol Shadow Map" );

    VkMemoryRequirements memReqs;
    vkGetImageMemoryRequirements( device, volShadowMap.image, &memReqs );
    volShadowMap.memory = allocator.AllocDedicated( memReqs,
                                                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                                    MemoryAllocator::AllocType::DEFAULT,
                                                    "Vol Shadow Map" );
    r = vkBindImageMemory( device, volShadowMap.image, volShadowMap.memory, 0 );
    VK_CHECKERROR( r );

    VkImageViewCreateInfo viewInfo = {
        .sType            = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image            = volShadowMap.image,
        .viewType         = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
        .format           = VK_FORMAT_R32_SFLOAT,
        .subresourceRange = { .aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
                              .baseMipLevel   = 0,
                              .levelCount     = 1,
                              .baseArrayLayer = 0,
                              .layerCount     = VOL_SHADOW_MAP_MAX_LIGHTS },
    };
    r = vkCreateImageView( device, &viewInfo, nullptr, &volShadowMap.view );
    VK_CHECKERROR( r );
    SET_DEBUG_NAME( device, volShadowMap.view, VK_OBJECT_TYPE_IMAGE_VIEW, "Vol Shadow Map" );

    // Storage view also spans the full array: the probe writes image2DArray
    // with layer = gl_GlobalInvocationID.z.
    r = vkCreateImageView( device, &viewInfo, nullptr, &volShadowMapStorageView );
    VK_CHECKERROR( r );
    SET_DEBUG_NAME( device, volShadowMapStorageView, VK_OBJECT_TYPE_IMAGE_VIEW,
                    "Vol Shadow Map (storage)" );

    // P3: initialize EVERY layer to MAX_RAY_LENGTH (a ray "miss").
    // CmVolShadowProbe overwrites the active layers each frame on
    // ray-query devices, but on a device WITHOUT ray-query support the
    // trace pass never runs: the inject pass must then read
    // MAX_RAY_LENGTH everywhere and fall back to V = 1 (the P1 leaking
    // baseline) instead of undefined image contents. A full-array
    // range is also a fix over P0, whose barrier only covered layer 0.
    VkImageSubresourceRange fullRange = {
        .aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
        .baseMipLevel   = 0,
        .levelCount     = 1,
        .baseArrayLayer = 0,
        .layerCount     = VOL_SHADOW_MAP_MAX_LIGHTS,
    };

    Utils::BarrierImage( cmd,
                         volShadowMap.image,
                         0,
                         VK_ACCESS_TRANSFER_WRITE_BIT,
                         VK_IMAGE_LAYOUT_UNDEFINED,
                         VK_IMAGE_LAYOUT_GENERAL,
                         fullRange );

    VkClearColorValue clear    = {};
    clear.float32[ 0 ]        = float( MAX_RAY_LENGTH );
    vkCmdClearColorImage( cmd,
                          volShadowMap.image,
                          VK_IMAGE_LAYOUT_GENERAL,
                          &clear,
                          1,
                          &fullRange );

    Utils::BarrierImage( cmd,
                         volShadowMap.image,
                         VK_ACCESS_TRANSFER_WRITE_BIT,
                         VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                         VK_IMAGE_LAYOUT_GENERAL,
                         VK_IMAGE_LAYOUT_GENERAL,
                         fullRange );

    cmdManager.Submit( cmd );
    cmdManager.WaitGraphicsIdle();
}
#endif

void RTGL1::Volumetric::CreateDescriptors()
{
    VkResult r;

    VkDescriptorSetLayoutBinding bindings[] = {
        {
            .binding         = BINDING_VOLUMETRIC_STORAGE,
            .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .descriptorCount = 1,
            .stageFlags      = VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_COMPUTE_BIT,
        },
        {
            .binding         = BINDING_VOLUMETRIC_SAMPLER,
            .descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .descriptorCount = 1,
            .stageFlags      = VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_COMPUTE_BIT |
                          VK_SHADER_STAGE_FRAGMENT_BIT,
        },
        {
            .binding         = BINDING_VOLUMETRIC_SAMPLER_PREV,
            .descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .descriptorCount = 1,
            .stageFlags      = VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_COMPUTE_BIT |
                          VK_SHADER_STAGE_FRAGMENT_BIT,
        },
#if ILLUMINATION_VOLUME
        {
            .binding         = BINDING_VOLUMETRIC_ILLUMINATION,
            .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .descriptorCount = 1,
            .stageFlags      = VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_COMPUTE_BIT,
        },
        {
            .binding         = BINDING_VOLUMETRIC_ILLUMINATION_SAMPLER,
            .descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .descriptorCount = 1,
            .stageFlags      = VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_COMPUTE_BIT |
                          VK_SHADER_STAGE_FRAGMENT_BIT,
        },
        {
            .binding         = BINDING_VOLUMETRIC_EMISSIVE_SURFELS,
            .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT,
        },
        // P0: per-light volumetric shadow map (storage + sampled views).
        {
            .binding         = BINDING_VOLUMETRIC_SHADOW_MAP,
            .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .descriptorCount = 1,
            .stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT,
        },
        {
            .binding         = BINDING_VOLUMETRIC_SHADOW_MAP_SAMPLER,
            .descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .descriptorCount = 1,
            .stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT,
        },
#endif
    };

    VkDescriptorSetLayoutCreateInfo layoutInfo = {
        .sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .pNext        = nullptr,
        .flags        = 0,
        .bindingCount = std::size( bindings ),
        .pBindings    = bindings,
    };

    r = vkCreateDescriptorSetLayout( device, &layoutInfo, nullptr, &descLayout );
    VK_CHECKERROR( r );

    SET_DEBUG_NAME(
        device, descLayout, VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT, "Volumetric Desc set layout" );

    std::vector< VkDescriptorPoolSize > poolSizes;
    for( auto& binding : bindings )
    {
        auto existingPoolSize = std::ranges::find_if( poolSizes, [ &binding ]( auto& poolSize ) {
            return poolSize.type == binding.descriptorType;
        } );

        if( existingPoolSize != poolSizes.end() )
        {
            existingPoolSize->descriptorCount += ( binding.descriptorCount * MAX_FRAMES_IN_FLIGHT );
            continue;
        }

        const VkDescriptorPoolSize poolSize = {
            .type            = binding.descriptorType,
            .descriptorCount = binding.descriptorCount * MAX_FRAMES_IN_FLIGHT,
        };
        poolSizes.push_back( poolSize );
    }

    VkDescriptorPoolCreateInfo poolInfo = {
        .sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets       = MAX_FRAMES_IN_FLIGHT,
        .poolSizeCount = static_cast< uint32_t >( std::size( poolSizes ) ),
        .pPoolSizes    = poolSizes.data(),
    };

    r = vkCreateDescriptorPool( device, &poolInfo, nullptr, &descPool );
    VK_CHECKERROR( r );

    SET_DEBUG_NAME( device, descPool, VK_OBJECT_TYPE_DESCRIPTOR_POOL, "Volumetric Desc pool" );

    for( auto& d : descSets )
    {
        VkDescriptorSetAllocateInfo allocInfo = {
            .sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool     = descPool,
            .descriptorSetCount = 1,
            .pSetLayouts        = &descLayout,
        };

        r = vkAllocateDescriptorSets( device, &allocInfo, &d );
        VK_CHECKERROR( r );

        SET_DEBUG_NAME( device, d, VK_OBJECT_TYPE_DESCRIPTOR_SET, "Volumetric Desc set" );
    }
}

void RTGL1::Volumetric::UpdateDescriptors()
{
    for( uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++ )
    {
        VkDescriptorImageInfo imgs[] = {
            {
                .sampler     = VK_NULL_HANDLE,
                .imageView   = scattering[ i ].view,
                .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
            },
            {
                .sampler     = volumeSampler,
                .imageView   = scattering[ i ].view,
                .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
            },
            {
                .sampler = volumeSampler,
                .imageView =
                    scattering[ Utils::GetPreviousByModulo( i, MAX_FRAMES_IN_FLIGHT ) ].view,
                .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
            },
#if ILLUMINATION_VOLUME
            {
                .sampler     = VK_NULL_HANDLE,
                .imageView   = illumination.view,
                .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
            },
            {
                .sampler     = volumeSampler,
                .imageView   = illumination.view,
                .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
            },
            // P0: shadow map storage (write) + sampled (read) views.
            {
                .sampler     = VK_NULL_HANDLE,
                .imageView   = volShadowMapStorageView,
                .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
            },
            {
                .sampler     = volumeSampler,
                .imageView   = volShadowMap.view,
                .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
            },
#endif
        };

        VkWriteDescriptorSet wrts[] = {
            {
                .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet          = descSets[ i ],
                .dstBinding      = BINDING_VOLUMETRIC_STORAGE,
                .dstArrayElement = 0,
                .descriptorCount = 1,
                .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                .pImageInfo      = &imgs[ 0 ],
            },
            {
                .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet          = descSets[ i ],
                .dstBinding      = BINDING_VOLUMETRIC_SAMPLER,
                .dstArrayElement = 0,
                .descriptorCount = 1,
                .descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                .pImageInfo      = &imgs[ 1 ],
            },
            {
                .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet          = descSets[ i ],
                .dstBinding      = BINDING_VOLUMETRIC_SAMPLER_PREV,
                .dstArrayElement = 0,
                .descriptorCount = 1,
                .descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                .pImageInfo      = &imgs[ 2 ],
            },
#if ILLUMINATION_VOLUME
            {
                .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet          = descSets[ i ],
                .dstBinding      = BINDING_VOLUMETRIC_ILLUMINATION,
                .dstArrayElement = 0,
                .descriptorCount = 1,
                .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                .pImageInfo      = &imgs[ 3 ],
            },
            {
                .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet          = descSets[ i ],
                .dstBinding      = BINDING_VOLUMETRIC_ILLUMINATION_SAMPLER,
                .dstArrayElement = 0,
                .descriptorCount = 1,
                .descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                .pImageInfo      = &imgs[ 4 ],
            },
            {
                .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet          = descSets[ i ],
                .dstBinding      = BINDING_VOLUMETRIC_SHADOW_MAP,
                .dstArrayElement = 0,
                .descriptorCount = 1,
                .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                .pImageInfo      = &imgs[ 5 ],
            },
            {
                .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet          = descSets[ i ],
                .dstBinding      = BINDING_VOLUMETRIC_SHADOW_MAP_SAMPLER,
                .dstArrayElement = 0,
                .descriptorCount = 1,
                .descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                .pImageInfo      = &imgs[ 6 ],
            },
#endif
        };

        static_assert( std::size( wrts ) == std::size( imgs ) );

        vkUpdateDescriptorSets( device, std::size( wrts ), wrts, 0, nullptr );
#if ILLUMINATION_VOLUME
        VkDescriptorBufferInfo surfelInfo = {
            .buffer = emissiveSurfels.GetBuffer(),
            .offset = 0,
            .range  = emissiveSurfels.GetSize(),
        };
        VkWriteDescriptorSet surfelWrite = {
            .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet          = descSets[ i ],
            .dstBinding      = BINDING_VOLUMETRIC_EMISSIVE_SURFELS,
            .dstArrayElement = 0,
            .descriptorCount = 1,
            .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo     = &surfelInfo,
        };
        vkUpdateDescriptorSets( device, 1, &surfelWrite, 0, nullptr );
#endif
    }
}

VkDescriptorSetLayout RTGL1::Volumetric::GetDescSetLayout() const
{
    return descLayout;
}

VkDescriptorSet RTGL1::Volumetric::GetDescSet( uint32_t frameIndex ) const
{
    return descSets[ frameIndex ];
}

void RTGL1::Volumetric::CreatePipelineLayouts( const GlobalUniform& uniform,
                                               const BlueNoise&     rnd,
                                const Framebuffers&  framebuffers,
                                VkDescriptorSetLayout vertexDataDescSetLayout,
                                VkDescriptorSetLayout lightSourcesDescSetLayout,
                                VkDescriptorSetLayout tlasDescSetLayout )
{
    {
        VkDescriptorSetLayout sets[] = {
            this->GetDescSetLayout(),
            uniform.GetDescSetLayout(),
            rnd.GetDescSetLayout(),
        };

        VkPipelineLayoutCreateInfo info = {
            .sType          = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .pNext          = nullptr,
            .flags          = 0,
            .setLayoutCount = std::size( sets ),
            .pSetLayouts    = sets,
        };

        VkResult r = vkCreatePipelineLayout( device, &info, nullptr, &processPipelineLayout );
        VK_CHECKERROR( r );

        SET_DEBUG_NAME( device,
                        processPipelineLayout,
                        VK_OBJECT_TYPE_PIPELINE_LAYOUT,
                        "Volumetric Process pipeline layout" );
    }
    {
        VkDescriptorSetLayout sets[] = {
            this->GetDescSetLayout(),
            uniform.GetDescSetLayout(),
            rnd.GetDescSetLayout(),
            framebuffers.GetDescSetLayout(),
        };

        VkPushConstantRange push = {
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
            .offset     = 0,
            .size       = sizeof( float ),
        };

        VkPipelineLayoutCreateInfo info = {
            .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .pNext                  = nullptr,
            .flags                  = 0,
            .setLayoutCount         = std::size( sets ),
            .pSetLayouts            = sets,
            .pushConstantRangeCount = 1,
            .pPushConstantRanges    = &push,
        };

        VkResult r = vkCreatePipelineLayout( device, &info, nullptr, &accumPipelineLayout );
        VK_CHECKERROR( r );

        SET_DEBUG_NAME( device,
                        accumPipelineLayout,
                        VK_OBJECT_TYPE_PIPELINE_LAYOUT,
                        "Volumetric Accum pipeline layout" );
    }
#if ILLUMINATION_VOLUME
    {
        VkDescriptorSetLayout sets[] = {
            uniform.GetDescSetLayout(),
            vertexDataDescSetLayout,
            this->GetDescSetLayout(),
        };
        VkPushConstantRange push = {
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
            .offset     = 0,
            .size       = sizeof( uint32_t ),
        };
        VkPipelineLayoutCreateInfo info = {
            .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .pNext                  = nullptr,
            .flags                  = 0,
            .setLayoutCount         = std::size( sets ),
            .pSetLayouts            = sets,
            .pushConstantRangeCount = 1,
            .pPushConstantRanges    = &push,
        };
        VkResult r = vkCreatePipelineLayout( device, &info, nullptr, &surfelBuildPipelineLayout );
        VK_CHECKERROR( r );
    }
    {
        // P1: set 2 = light sources, read by CmEmissiveInject.comp to inject
        // all scene lights into the fog (set 0 volumetric / set 1 uniform).
        VkDescriptorSetLayout sets[] = {
            this->GetDescSetLayout(),
            uniform.GetDescSetLayout(),
            lightSourcesDescSetLayout,
        };
        VkPipelineLayoutCreateInfo info = {
            .sType          = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .pNext          = nullptr,
            .flags          = 0,
            .setLayoutCount = std::size( sets ),
            .pSetLayouts    = sets,
        };
        VkResult r = vkCreatePipelineLayout( device, &info, nullptr, &emissiveInjectPipelineLayout );
        VK_CHECKERROR( r );
    }
    // P2: CVolShadowProbe layout. set 0 = volumetric (shadow map storage),
    // set 1 = global uniform, set 2 = light sources, set 3 = TLAS
    // (rayQueryEXT). Push = lightCount + frameIndex.
    {
        VkDescriptorSetLayout sets[] = {
            this->GetDescSetLayout(),
            uniform.GetDescSetLayout(),
            lightSourcesDescSetLayout,
            tlasDescSetLayout,
        };
        VkPushConstantRange push = {
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
            .offset     = 0,
            .size       = sizeof( uint32_t ) * 2,
        };
        VkPipelineLayoutCreateInfo info = {
            .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .pNext                  = nullptr,
            .flags                  = 0,
            .setLayoutCount         = std::size( sets ),
            .pSetLayouts            = sets,
            .pushConstantRangeCount = 1,
            .pPushConstantRanges    = &push,
        };
        VkResult r = vkCreatePipelineLayout(
            device, &info, nullptr, &volShadowProbePipelineLayout );
        VK_CHECKERROR( r );
    }
#endif
}

void RTGL1::Volumetric::CreatePipelines( const ShaderManager& shaderManager )
{
    assert( processPipeline == VK_NULL_HANDLE );
    assert( accumPipeline == VK_NULL_HANDLE );

    {
        VkComputePipelineCreateInfo info = {
            .sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .pNext  = nullptr,
            .flags  = 0,
            .stage  = shaderManager.GetStageInfo( "CVolumetricProcess" ),
            .layout = processPipelineLayout,
        };

        VkResult r =
            vkCreateComputePipelines( device, VK_NULL_HANDLE, 1, &info, nullptr, &processPipeline );
        VK_CHECKERROR( r );

        SET_DEBUG_NAME(
            device, processPipeline, VK_OBJECT_TYPE_PIPELINE, "Volumetric Process pipeline" );
    }
    {
        VkComputePipelineCreateInfo info = {
            .sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .pNext  = nullptr,
            .flags  = 0,
            .stage  = shaderManager.GetStageInfo( "ScatterAccum" ),
            .layout = accumPipelineLayout,
        };

        VkResult r =
            vkCreateComputePipelines( device, VK_NULL_HANDLE, 1, &info, nullptr, &accumPipeline );
        VK_CHECKERROR( r );

        SET_DEBUG_NAME(
            device, accumPipeline, VK_OBJECT_TYPE_PIPELINE, "Volumetric Accum pipeline" );
    }
#if ILLUMINATION_VOLUME
    {
        VkComputePipelineCreateInfo info = {
            .sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .pNext  = nullptr,
            .flags  = 0,
            .stage  = shaderManager.GetStageInfo( "CEmissiveSurfelBuild" ),
            .layout = surfelBuildPipelineLayout,
        };
        VkResult r = vkCreateComputePipelines(
            device, VK_NULL_HANDLE, 1, &info, nullptr, &surfelBuildPipeline );
        VK_CHECKERROR( r );
    }
    {
        VkComputePipelineCreateInfo info = {
            .sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .pNext  = nullptr,
            .flags  = 0,
            .stage  = shaderManager.GetStageInfo( "CEmissiveInject" ),
            .layout = emissiveInjectPipelineLayout,
        };
        VkResult r = vkCreateComputePipelines(
            device, VK_NULL_HANDLE, 1, &info, nullptr, &emissiveInjectPipeline );
        VK_CHECKERROR( r );
    }
    // P2: the shadow-map shader needs ray-query support. ShaderManager skips
    // it entirely on incapable devices (GetModuleStage == 0), so leave the
    // pipeline null there; TraceVolShadowMap then becomes a no-op.
    volShadowProbePipeline = VK_NULL_HANDLE;
    if( supportsRayQueryAndPositionFetch &&
        shaderManager.GetModuleStage( "CVolShadowProbe" ) == VK_SHADER_STAGE_COMPUTE_BIT )
    {
        VkComputePipelineCreateInfo info = {
            .sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .pNext  = nullptr,
            .flags  = 0,
            .stage  = shaderManager.GetStageInfo( "CVolShadowProbe" ),
            .layout = volShadowProbePipelineLayout,
        };
        VkResult r = vkCreateComputePipelines(
            device, VK_NULL_HANDLE, 1, &info, nullptr, &volShadowProbePipeline );
        VK_CHECKERROR( r );
    }
#endif
}

void RTGL1::Volumetric::DestroyPipelines()
{
    vkDestroyPipeline( device, processPipeline, nullptr );
    processPipeline = VK_NULL_HANDLE;

    vkDestroyPipeline( device, accumPipeline, nullptr );
    accumPipeline = VK_NULL_HANDLE;
#if ILLUMINATION_VOLUME
    vkDestroyPipeline( device, surfelBuildPipeline, nullptr );
    surfelBuildPipeline = VK_NULL_HANDLE;
    vkDestroyPipeline( device, emissiveInjectPipeline, nullptr );
    emissiveInjectPipeline = VK_NULL_HANDLE;
    vkDestroyPipeline( device, volShadowProbePipeline, nullptr );
    volShadowProbePipeline = VK_NULL_HANDLE;
#endif
}


void RTGL1::Volumetric::TraceVolShadowMap( VkCommandBuffer      cmd,
                                           uint32_t             frameIndex,
                                           const GlobalUniform& uniform,
                                           VkDescriptorSet      tlasDescSet,
                                           VkDescriptorSet      lightSourcesDescSet,
                                           uint32_t             lightCount )
{
#if ILLUMINATION_VOLUME
    // P2: only trace when the all-light fog path is actually enabled. On a
    // device without ray-query support the pipeline stays null and this is a
    // pure no-op (the P1 leaking baseline remains in effect).
    // P5: rt_volume_pointShadows = 0 also skips the trace entirely; the
    // inject shader then forces V = 1 (leaking). This is a clean A/B for
    // the cost/quality of the per-light shadow maps.
    if( !supportsRayQueryAndPositionFetch || volShadowProbePipeline == VK_NULL_HANDLE ||
        uniform.GetData()->volumeEnableType != VOLUME_ENABLE_VOLUMETRIC ||
        uniform.GetData()->volumeAllLightsMult <= 0.0f ||
        uniform.GetData()->volumePointShadowsEnable == 0 ||
        lightCount == 0 )
    {
        return;
    }

    CmdLabel label( cmd, "Volumetric all-light shadow map" );

    // P5: dispatch only the RUNTIME active resolution sub-region. The image
    // stays allocated at VOL_SHADOW_MAP_SIZE; both probe and inject shaders
    // read the same uniform value for the oct<->texel mapping.
    const uint32_t mapSize = uniform.GetData()->volumeShadowMapSize;
    const uint32_t layers = std::min(
        { lightCount,
          uint32_t( VOL_SHADOW_MAP_MAX_LIGHTS ),
          uniform.GetData()->volumeMaxLightsPerCell } );

    // The shader writes every texel of every active layer, so no clear is
    // needed; a compute write -> compute write barrier keeps ordering with the
    // previous frame's shadow-map reads (P3 will add the read there).
    {
        VkImageMemoryBarrier2KHR b = {
            .sType            = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2_KHR,
            .pNext            = nullptr,
            .srcStageMask     = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
            .srcAccessMask    = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT,
            .dstStageMask     = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
            .dstAccessMask    = VK_ACCESS_2_SHADER_WRITE_BIT,
            .oldLayout        = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout        = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = 0,
            .dstQueueFamilyIndex = 0,
            .image            = volShadowMap.image,
            .subresourceRange = { .aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
                                  .baseMipLevel   = 0,
                                  .levelCount     = 1,
                                  .baseArrayLayer = 0,
                                  .layerCount     = VOL_SHADOW_MAP_MAX_LIGHTS },
        };
        VkDependencyInfoKHR info = {
            .sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers    = &b,
        };
        svkCmdPipelineBarrier2KHR( cmd, &info );
    }

    {
        vkCmdBindPipeline( cmd, VK_PIPELINE_BIND_POINT_COMPUTE, volShadowProbePipeline );
        VkDescriptorSet sets[] = {
            this->GetDescSet( frameIndex ),
            uniform.GetDescSet( frameIndex ),
            lightSourcesDescSet,
            tlasDescSet,
        };
        vkCmdBindDescriptorSets( cmd,
                                 VK_PIPELINE_BIND_POINT_COMPUTE,
                                 volShadowProbePipelineLayout,
                                 0,
                                 std::size( sets ),
                                 sets,
                                 0,
                                 nullptr );

        struct Push
        {
            uint32_t lightCount;
            uint32_t frameIndex;
        } push = { layers, frameIndex };
        vkCmdPushConstants( cmd,
                            volShadowProbePipelineLayout,
                            VK_SHADER_STAGE_COMPUTE_BIT,
                            0,
                            sizeof( push ),
                            &push );

        vkCmdDispatch( cmd,
                       Utils::GetWorkGroupCount( mapSize,
                                                 uint32_t( COMPUTE_VOL_SHADOW_PROBE_GROUP_SIZE_X ) ),
                       Utils::GetWorkGroupCount( mapSize,
                                                 uint32_t( COMPUTE_VOL_SHADOW_PROBE_GROUP_SIZE_Y ) ),
                       layers );
    }

    // P3 will read this image in InjectEmissive; make the writes visible to a
    // following compute-shader read. (GENERAL layout throughout.)
    {
        VkImageMemoryBarrier2KHR b = {
            .sType            = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2_KHR,
            .pNext            = nullptr,
            .srcStageMask     = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
            .srcAccessMask    = VK_ACCESS_2_SHADER_WRITE_BIT,
            .dstStageMask     = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR |
                                VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
            .dstAccessMask    = VK_ACCESS_2_SHADER_READ_BIT,
            .oldLayout        = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout        = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = 0,
            .dstQueueFamilyIndex = 0,
            .image            = volShadowMap.image,
            .subresourceRange = { .aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
                                  .baseMipLevel   = 0,
                                  .levelCount     = 1,
                                  .baseArrayLayer = 0,
                                  .layerCount     = VOL_SHADOW_MAP_MAX_LIGHTS },
        };
        VkDependencyInfoKHR info = {
            .sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers    = &b,
        };
        svkCmdPipelineBarrier2KHR( cmd, &info );
    }
#endif
}


void RTGL1::Volumetric::InjectEmissive( VkCommandBuffer      cmd,
                                        uint32_t             frameIndex,
                                        const GlobalUniform& uniform,
                                        VkDescriptorSet      vertexDataDescSet,
                                        VkDescriptorSet      lightSourcesDescSet,
                                        uint32_t             geometryInstanceCount )
{
#if ILLUMINATION_VOLUME
    if( uniform.GetData()->illumVolumeEnable == 0 )
    {
        return;
    }

    CmdLabel label( cmd, "Volumetric emissive injection" );

    // ---- Pass A: build emissive surfel list from static geometry ----
    {
        // Reset count to 0 so Pass B reads a valid, freshly-built list.
        VkBufferMemoryBarrier2KHR b = {
            .sType        = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR,
            .pNext        = nullptr,
            .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
            .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR |
                            VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR,
            .dstAccessMask       = VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT |
                          VK_ACCESS_2_TRANSFER_WRITE_BIT,
            .srcQueueFamilyIndex = 0,
            .dstQueueFamilyIndex = 0,
            .buffer              = emissiveSurfels.GetBuffer(),
            .offset              = 0,
            .size                = emissiveSurfels.GetSize(),
        };
        VkDependencyInfoKHR info = {
            .sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR,
            .bufferMemoryBarrierCount = 1,
            .pBufferMemoryBarriers    = &b,
        };
        svkCmdPipelineBarrier2KHR( cmd, &info );

        vkCmdFillBuffer( cmd, emissiveSurfels.GetBuffer(), 0, sizeof( uint32_t ), 0 );
    }

    {
        VkBufferMemoryBarrier2KHR b = {
            .sType        = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR,
            .pNext        = nullptr,
            .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR,
            .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
            .dstAccessMask       = VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT,
            .srcQueueFamilyIndex = 0,
            .dstQueueFamilyIndex = 0,
            .buffer              = emissiveSurfels.GetBuffer(),
            .offset              = 0,
            .size                = emissiveSurfels.GetSize(),
        };
        VkDependencyInfoKHR info = {
            .sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR,
            .bufferMemoryBarrierCount = 1,
            .pBufferMemoryBarriers    = &b,
        };
        svkCmdPipelineBarrier2KHR( cmd, &info );
    }

    {
        vkCmdBindPipeline( cmd, VK_PIPELINE_BIND_POINT_COMPUTE, surfelBuildPipeline );
        VkDescriptorSet sets[] = {
            uniform.GetDescSet( frameIndex ),
            vertexDataDescSet,
            this->GetDescSet( frameIndex ),
        };
        vkCmdBindDescriptorSets( cmd,
                                 VK_PIPELINE_BIND_POINT_COMPUTE,
                                 surfelBuildPipelineLayout,
                                 0,
                                 std::size( sets ),
                                 sets,
                                 0,
                                 nullptr );
        vkCmdPushConstants( cmd,
                            surfelBuildPipelineLayout,
                            VK_SHADER_STAGE_COMPUTE_BIT,
                            0,
                            sizeof( geometryInstanceCount ),
                            &geometryInstanceCount );
        vkCmdDispatch( cmd,
                       Utils::GetWorkGroupCount( geometryInstanceCount,
                                                 COMPUTE_EMISSIVE_BUILD_GROUP_SIZE_X ),
                       1,
                       1 );
    }

    // ---- barrier: surfel writes -> inject reads; illumination ready for write ----
    {
        VkBufferMemoryBarrier2KHR bb = {
            .sType        = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR,
            .pNext        = nullptr,
            .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
            .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
            .dstAccessMask       = VK_ACCESS_2_SHADER_READ_BIT_KHR,
            .srcQueueFamilyIndex = 0,
            .dstQueueFamilyIndex = 0,
            .buffer              = emissiveSurfels.GetBuffer(),
            .offset              = 0,
            .size                = emissiveSurfels.GetSize(),
        };
        VkDependencyInfoKHR info = {
            .sType                    = VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR,
            .bufferMemoryBarrierCount = 1,
            .pBufferMemoryBarriers    = &bb,
        };
        svkCmdPipelineBarrier2KHR( cmd, &info );
    }

    // ---- Pass B: inject per-froxel in-scatter into g_illuminationVolume ----
    {
        vkCmdBindPipeline( cmd, VK_PIPELINE_BIND_POINT_COMPUTE, emissiveInjectPipeline );
        VkDescriptorSet sets[] = {
            this->GetDescSet( frameIndex ),
            uniform.GetDescSet( frameIndex ),
            lightSourcesDescSet,
        };
        vkCmdBindDescriptorSets( cmd,
                                 VK_PIPELINE_BIND_POINT_COMPUTE,
                                 emissiveInjectPipelineLayout,
                                 0,
                                 std::size( sets ),
                                 sets,
                                 0,
                                 nullptr );
        vkCmdDispatch( cmd,
                       Utils::GetWorkGroupCount( uint32_t( VOLUMETRIC_SIZE_X ),
                                                 uint32_t( COMPUTE_EMISSIVE_INJECT_GROUP_SIZE_X ) ),
                       Utils::GetWorkGroupCount( uint32_t( VOLUMETRIC_SIZE_Y ),
                                                 uint32_t( COMPUTE_EMISSIVE_INJECT_GROUP_SIZE_Y ) ),
                       Utils::GetWorkGroupCount( uint32_t( VOLUMETRIC_SIZE_Z ),
                                                 uint32_t( COMPUTE_EMISSIVE_INJECT_GROUP_SIZE_Z ) ) );

    // ---- barrier: injected illumination (compute write) -> volumetric raygen read ----
    {
        VkImageMemoryBarrier2KHR b = {
            .sType         = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2_KHR,
            .pNext         = nullptr,
            .srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
            .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
            .dstStageMask  = VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
            .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT_KHR,
            .oldLayout     = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout     = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = 0,
            .dstQueueFamilyIndex = 0,
            .image         = illumination.image,
            .subresourceRange = { .aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
                                  .baseMipLevel   = 0,
                                  .levelCount     = 1,
                                  .baseArrayLayer = 0,
                                  .layerCount     = 1 },
        };
        VkDependencyInfoKHR info = {
            .sType                  = VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers    = &b,
        };
        svkCmdPipelineBarrier2KHR( cmd, &info );
    }
    }
#endif
}
