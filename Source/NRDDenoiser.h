// Copyright (c) 2021 Sultim Tsyrendashiev
// MIT License
//
// Stage 4: frame re-plumbing for the vendored NRD denoiser. Orchestrates one frame
// of NRD work around the existing RTGL frame:
//   guide prepasses (NRDGuideBuffers) -> nrd::SetCommonSettings/ReblurSettings ->
//   NRDIntegration::RecordDispatches -> composite (CmNRDComposite.comp ->
//   framebufPreFinal), so the downstream checkerboard resolve / exposure /
//   tonemapping / image composition order is unchanged.
//
// Also owns the 3 standalone "user (non-pool)" OUT images NRD writes
// (OUT_DIFF_RADIANCE_HITDIST, OUT_SPEC_RADIANCE_HITDIST, OUT_VALIDATION), since
// they are not part of the Framebuffers array (Option B of the plan).

#pragma once

#include "Common.h"
#include "IShaderDependency.h"
#include "MemoryAllocator.h"
#include "NRDIntegration.h"

#include <NRD.h>

#include <array>
#include <memory>

namespace RTGL1
{

class Framebuffers;
class GlobalUniform;
class ShaderManager;
class NRDGuideBuffers;

// Per-frame settings the caller (VulkanDevice::Render) sources from cvars.
struct NRDDenoiserParams
{
    bool     resetHistory{ false };
    bool     enableValidation{ false };
    uint32_t maxAccumulatedFrameNum{ 0 };
    float    hitDistanceScale{ 1.0f };
    float    denoisingRange{ 500000.0f };
    float    viewZScale{ 1.0f };
    float    motionVectorScale[ 2 ]{ 1.0f, 1.0f };
};

class NRDDenoiser final : public IShaderDependency
{
public:
    NRDDenoiser( VkDevice                            device,
                 std::shared_ptr< MemoryAllocator >  allocator,
                 std::shared_ptr< Framebuffers >     framebuffers,
                 std::shared_ptr< GlobalUniform >    uniform,
                 std::shared_ptr< NRDIntegration >   nrdIntegration,
                 std::shared_ptr< NRDGuideBuffers >  guideBuffers,
                 const ShaderManager&                shaderManager );
    ~NRDDenoiser() override;

    NRDDenoiser( const NRDDenoiser& )                = delete;
    NRDDenoiser( NRDDenoiser&& ) noexcept            = delete;
    NRDDenoiser& operator=( const NRDDenoiser& )     = delete;
    NRDDenoiser& operator=( NRDDenoiser&& ) noexcept = delete;

    void OnShaderReload( const ShaderManager* shaderManager ) override;

    // (Re)create OUT images + the NRD instance at the render resolution.
    bool PrepareForSize( uint32_t renderWidth, uint32_t renderHeight );

    // Record the whole NRD frame into cmd, replacing denoiser->Denoise. Returns
    // false if NRD is unavailable (caller should fall back to A-SVGF).
    bool Record( VkCommandBuffer cmd, uint32_t frameIndex, const NRDDenoiserParams& params );

    bool IsReady() const { return ready; }

private:
    struct OutImage
    {
        VkImage        image{ VK_NULL_HANDLE };
        VkImageView    view{ VK_NULL_HANDLE };
        VkDeviceMemory memory{ VK_NULL_HANDLE };
    };

    enum OutIndex : uint32_t
    {
        OUT_DIFF       = 0,
        OUT_SPEC       = 1,
        OUT_VALIDATION = 2,
        OUT_COUNT      = 3,
    };

    bool CreateOutImages( uint32_t w, uint32_t h );
    void DestroyOutImages();
    void CreateCompositeDescriptors();
    void DestroyCompositeDescriptors();
    void CreateCompositePipeline( const ShaderManager* shaderManager );
    void DestroyCompositePipeline();
    bool AllocOut( OutImage& out, uint32_t w, uint32_t h, const char* name );
    void FreeOut( OutImage& t );

    bool FillFrameSettings( NRDIntegration::FrameSettings& fs,
                            uint32_t                       frameIndex,
                            const NRDDenoiserParams&       params ) const;
    bool RecordComposite( VkCommandBuffer cmd, uint32_t frameIndex );

private:
    VkDevice                            device;
    std::shared_ptr< MemoryAllocator >  allocator;
    std::shared_ptr< Framebuffers >     framebuffers;
    std::shared_ptr< GlobalUniform >    uniform;
    std::shared_ptr< NRDIntegration >   nrdIntegration;
    std::shared_ptr< NRDGuideBuffers >  guideBuffers;

    uint32_t width{ 0 };
    uint32_t height{ 0 };
    bool     ready{ false };
    bool     firstRecord{ true }; // history needs CLEAR_AND_RESTART on first frame

    std::array< OutImage, OUT_COUNT > outImages;

    // composite: 2 sampled OUT images (set 2), reusing framebuffers (0) + uniform (1)
    VkDescriptorSetLayout compositeSetLayout{ VK_NULL_HANDLE };
    VkDescriptorPool      compositePool{ VK_NULL_HANDLE };
    VkDescriptorSet       compositeSet{ VK_NULL_HANDLE };
    VkPipelineLayout      compositeLayout{ VK_NULL_HANDLE };
    VkPipeline            compositePipeline{ VK_NULL_HANDLE };
};

}
