// Copyright (c) 2020-2021 Sultim Tsyrendashiev
// MIT License
//
// Stage 3: NRD guide-buffer production. Owns the 4 standalone "user (non-pool)"
// images NRD consumes as IN_NORMAL_ROUGHNESS / IN_VIEWZ /
// IN_DIFF_RADIANCE_HITDIST / IN_SPEC_RADIANCE_HITDIST, plus the two fullscreen
// compute prepasses that produce them from RTGL's existing G-buffer images.
//
// Option B of the NRD plan: these images are NOT part of the Framebuffers array
// (no ShaderCommonCFramebuf regeneration, no layout change). They live in their
// own descriptor set (DESC_SET_NRD_GUIDES = 2) and are registered with
// NRDIntegration::SetUserView by Stage 4.

#pragma once

#include "Common.h"
#include "IShaderDependency.h"
#include "MemoryAllocator.h"
#include "PhysicalDevice.h"

#include <NRD.h>

#include <array>
#include <memory>

namespace RTGL1
{

class Framebuffers;
class GlobalUniform;
class ShaderManager;
struct ResolutionState;

class NRDGuideBuffers final : public IShaderDependency
{
public:
    // Bindings in the DESC_SET_NRD_GUIDES storage-image set (must match the .comp layouts).
    enum Binding : uint32_t
    {
        BINDING_NORMAL_ROUGHNESS = 0,
        BINDING_VIEWZ            = 1,
        BINDING_DIFF_RADIANCE    = 2,
        BINDING_SPEC_RADIANCE    = 3,
        BINDING_MV               = 4,
        BINDING_COUNT            = 5,
    };

    NRDGuideBuffers( VkDevice                           device,
                     std::shared_ptr< MemoryAllocator > allocator,
                     std::shared_ptr< Framebuffers >    framebuffers,
                     std::shared_ptr< GlobalUniform >   uniform,
                     const ShaderManager&               shaderManager );
    ~NRDGuideBuffers() override;

    NRDGuideBuffers( const NRDGuideBuffers& )                = delete;
    NRDGuideBuffers( NRDGuideBuffers&& ) noexcept            = delete;
    NRDGuideBuffers& operator=( const NRDGuideBuffers& )     = delete;
    NRDGuideBuffers& operator=( NRDGuideBuffers&& ) noexcept = delete;

    void OnShaderReload( const ShaderManager* shaderManager ) override;

    // (Re)create the guide images at the given render resolution. Called on resize.
    bool PrepareForSize( uint32_t renderWidth, uint32_t renderHeight );

    // Record the two prepasses into cmd (before NRDIntegration::RecordDispatches).
    // Returns false if the guide images are not ready.
    bool Record( VkCommandBuffer cmd, uint32_t frameIndex );

    VkImageView GetView( nrd::ResourceType type ) const;

private:
    struct Image
    {
        VkImage       image{ VK_NULL_HANDLE };
        VkImageView   view{ VK_NULL_HANDLE };
        VkDeviceMemory memory{ VK_NULL_HANDLE };
    };

    bool CreateImages( uint32_t w, uint32_t h );
    void DestroyImages();
    void CreateDescriptors();
    void DestroyDescriptors();
    void CreatePipelines( const ShaderManager* shaderManager );
    void DestroyPipelines();
    bool AllocImage( Image& out, VkFormat format, uint32_t w, uint32_t h, const char* name );
    void FreeImage( Image& t );

private:
    VkDevice                           device;
    std::shared_ptr< MemoryAllocator > allocator;
    std::shared_ptr< Framebuffers >    framebuffers;
    std::shared_ptr< GlobalUniform >   uniform;

    uint32_t width{ 0 };
    uint32_t height{ 0 };

    std::array< Image, BINDING_COUNT > images;

    VkDescriptorSetLayout guidesSetLayout{ VK_NULL_HANDLE };
    VkDescriptorPool      descPool{ VK_NULL_HANDLE };
    VkDescriptorSet       descSet{ VK_NULL_HANDLE };

    VkPipelineLayout pipelineLayout{ VK_NULL_HANDLE };
    VkPipeline        guidesPipeline{ VK_NULL_HANDLE };
    VkPipeline        radiancePipeline{ VK_NULL_HANDLE };

    bool layoutTransitionDone{ false };
};

}
