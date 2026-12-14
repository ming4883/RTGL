// Copyright (c) 2020-2021 Sultim Tsyrendashiev
// MIT License
//
// Host-side Vulkan translation layer for the vendored NVIDIA NRD v4.18 (Stage 2 of
// docs/nrd-integration-plan.md in the parent repo). NRD is graphics-API-free: it hands
// us a list of pipelines (embedded SPIR-V), texture pools, samplers and per-frame
// compute dispatches; this class turns that description into Vk objects and records the
// dispatches into RTGL's frame command buffer.
//
// Design mirrors dude's H2b/H2d layer but uses RTGL's MemoryAllocator/PhysicalDevice
// machinery. Guide buffers are "user (non-pool)" resources indexed by nrd::ResourceType;
// the caller registers their VkImageViews before calling RecordDispatches. Nothing here
// changes the Framebuffers layout or generated headers (Stage 3 / Option B of the plan).

#pragma once

#include "Common.h"
#include "MemoryAllocator.h"
#include "PhysicalDevice.h"

#include <NRD.h>
#include <NRDDescs.h>

#include <array>
#include <memory>
#include <vector>

namespace RTGL1
{

struct NrdTexture
{
    VkImage       image{ VK_NULL_HANDLE };
    VkImageView   view{ VK_NULL_HANDLE };
    VkDeviceMemory memory{ VK_NULL_HANDLE };
    VkFormat      format{ VK_FORMAT_UNDEFINED };
    uint16_t      w{ 0 };
    uint16_t      h{ 0 };
};

struct NrdPipe
{
    VkDescriptorSetLayout setLayout{ VK_NULL_HANDLE };
    VkPipelineLayout      layout{ VK_NULL_HANDLE };
    VkPipeline            pipeline{ VK_NULL_HANDLE };
    bool                  hasConstantData{ false };
};

// Owns every Vk object the NRD InstanceDesc describes, at one render resolution.
class NRDIntegration
{
public:
    NRDIntegration( VkDevice                            device,
                    std::shared_ptr< MemoryAllocator >  allocator,
                    std::shared_ptr< PhysicalDevice >   physDevice,
                    bool                                supportsComputeShaderDerivatives );
    ~NRDIntegration();

    NRDIntegration( const NRDIntegration& )                = delete;
    NRDIntegration( NRDIntegration&& ) noexcept            = delete;
    NRDIntegration& operator=( const NRDIntegration& )     = delete;
    NRDIntegration& operator=( NRDIntegration&& ) noexcept = delete;

    // Build (or rebuild on resolution change) the whole instance. Returns false if the
    // device lacks the required feature or any object creation fails (NRD stays disabled).
    bool Create( uint32_t renderWidth, uint32_t renderHeight );
    void Destroy( bool deviceIdle );

    bool IsReady() const { return instance != nullptr; }

    // Register a user (non-pool) image view for a given nrd::ResourceType. Call once per
    // resource type that the denoiser lineup consumes, before RecordDispatches.
    void SetUserView( nrd::ResourceType type, VkImageView view );

    // Per-frame settings sourced from RTGL's GlobalUniform, filled by Stage 4.
    struct FrameSettings
    {
        const float* viewToClip;       // 16 floats, column-major
        const float* viewToClipPrev;
        const float* worldToView;
        const float* worldToViewPrev;
        float        motionVectorScale[ 3 ];
        float        cameraJitter[ 2 ];
        float        cameraJitterPrev[ 2 ];
        float        denoisingRange;
        float        viewZScale;
        float        timeDelta;
        uint16_t     width;
        uint16_t     height;
        uint32_t     frameIndex;
        bool         resetHistory;
        bool         enableValidation;
        uint32_t     maxAccumulatedFrameNum; // 0 = library default
        float        hitDistanceScale;       // multiplier on ReblurHitDistanceParameters A/B/C
    };

    // Fill nrd::CommonSettings / nrd::ReblurSettings and push them into the instance.
    // Call once per frame before RecordDispatches. Must be set before
    // GetComputeDispatches so the constant buffer data reflects these settings.
    bool UpdateSettings( const FrameSettings& s );

    // Record one frame of denoiser work for the requested denoiser identifiers into cmd.
    // Pool images are transitioned to GENERAL on first use; user images must already be
    // in GENERAL. Resets the frame slot's descriptor pool once per frameIndex.
    bool RecordDispatches( VkCommandBuffer          cmd,
                           uint32_t                 frameIndex,
                           const nrd::Identifier*   ids,
                           uint32_t                 idCount );

private:
    bool CreateInstance();
    bool CreateSamplers( const nrd::LibraryDesc& lib, const nrd::InstanceDesc& inst );
    bool CreatePipelines( const nrd::LibraryDesc& lib, const nrd::InstanceDesc& inst,
                          uint32_t cbSpace, uint32_t resSpace );
    bool CreateTexturePools( const nrd::InstanceDesc& inst, uint32_t w, uint32_t h );
    bool CreateConstantRing( const nrd::InstanceDesc& inst );
    bool CreateDescriptorPools( const nrd::InstanceDesc& inst );

    bool AllocImage( NrdTexture& out, VkFormat format, uint32_t w, uint32_t h,
                     const char* debugName );
    void FreeImage( NrdTexture& t );

    static VkFormat FormatToVk( nrd::Format f );

private:
    VkDevice                           device;
    std::shared_ptr< MemoryAllocator > allocator;
    std::shared_ptr< PhysicalDevice >  physDevice;
    bool                               supportsComputeShaderDerivatives;

    nrd::Instance* instance{ nullptr };
    uint32_t       width{ 0 };
    uint32_t       height{ 0 };

    std::vector< NrdPipe >     pipes;
    std::vector< NrdTexture >  permTex;
    std::vector< NrdTexture >  transTex;

    VkDescriptorSetLayout cbSetLayout{ VK_NULL_HANDLE };
    std::array< VkSampler, (size_t)nrd::Sampler::MAX_NUM > samplers{};
    uint32_t               samplerCount{ 0 };

    VkBuffer       cb{ VK_NULL_HANDLE };
    VkDeviceMemory cbMemory{ VK_NULL_HANDLE };
    void*          cbMapped{ nullptr };
    uint32_t       cbStride{ 0 };
    uint32_t       cbSets{ 0 };

    std::array< VkDescriptorPool, MAX_FRAMES_IN_FLIGHT > descPools{};

    // user (non-pool) resources, indexed by nrd::ResourceType
    std::array< VkImageView, (size_t)nrd::ResourceType::MAX_NUM > userViews{};

    // scratch reused across dispatches (keeps capacity, avoids per-dispatch malloc)
    std::vector< VkWriteDescriptorSet >    writeScratch;
    std::vector< VkDescriptorImageInfo >   imageInfoScratch;

    bool poolsReady{ false };
};

}
