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

#pragma once

#include "BlueNoise.h"
#include "CommandBufferManager.h"
#include "Framebuffers.h"
#include "GlobalUniform.h"
#include "IShaderDependency.h"
#include "MemoryAllocator.h"
#include "Buffer.h"

#define ILLUMINATION_VOLUME_ 1

namespace RTGL1
{
class Volumetric : public IShaderDependency
{
public:
    Volumetric( VkDevice              device,
                CommandBufferManager& cmdManager,
                MemoryAllocator&      allocator,
                const ShaderManager&  shaderManager,
                const GlobalUniform&  uniform,
                const BlueNoise&      rnd,
                const Framebuffers&   framebuffers,
                VkDescriptorSetLayout vertexDataDescSetLayout,
                VkDescriptorSetLayout lightSourcesDescSetLayout,
                VkDescriptorSetLayout tlasDescSetLayout,
                bool                  supportsRayQueryAndPositionFetch );
    ~Volumetric() override;

    Volumetric( const Volumetric& other )                = delete;
    Volumetric( Volumetric&& other ) noexcept            = delete;
    Volumetric& operator=( const Volumetric& other )     = delete;
    Volumetric& operator=( Volumetric&& other ) noexcept = delete;

    VkDescriptorSetLayout GetDescSetLayout() const;
    VkDescriptorSet       GetDescSet( uint32_t frameIndex ) const;

    void ProcessScattering( VkCommandBuffer      cmd,
                            uint32_t             frameIndex,
                            const GlobalUniform& uniform,
                            const BlueNoise&     rnd,
                            const Framebuffers&  framebuffers,
                            float                maxHistoryLength );
    void BarrierToReadIllumination( VkCommandBuffer cmd );

    // Rebuild the emissive surfel list from static geometry and inject their
    // in-scatter into g_illuminationVolume. Must run before TraceVolumetric().
    void InjectEmissive( VkCommandBuffer      cmd,
                         uint32_t             frameIndex,
                         const GlobalUniform& uniform,
                         VkDescriptorSet      vertexDataDescSet,
                         VkDescriptorSet      lightSourcesDescSet,
                         uint32_t             geometryInstanceCount );

    // P2: trace one low-res octahedral shadow map per scene light into
    // g_volShadowMap (rayQueryEXT). Must run before InjectEmissive().
    void TraceVolShadowMap( VkCommandBuffer      cmd,
                            uint32_t             frameIndex,
                            const GlobalUniform& uniform,
                            VkDescriptorSet      tlasDescSet,
                            VkDescriptorSet      lightSourcesDescSet,
                            uint32_t             lightCount );

    void OnShaderReload( const ShaderManager* shaderManager ) override;

private:
    void CreateSampler();
    void CreateImages( CommandBufferManager& cmdManager, MemoryAllocator& allocator );
    void CreateVolShadowMapImage( CommandBufferManager& cmdManager, MemoryAllocator& allocator );

    void CreateDescriptors();
    void UpdateDescriptors();

    void CreatePipelineLayouts( const GlobalUniform& uniform,
                                const BlueNoise&     rnd,
                                const Framebuffers&  framebuffers,
                                VkDescriptorSetLayout vertexDataDescSetLayout,
                                VkDescriptorSetLayout lightSourcesDescSetLayout,
                                VkDescriptorSetLayout tlasDescSetLayout );
    void CreatePipelines( const ShaderManager& shaderManager );
    void DestroyPipelines();

private:
    VkDevice device{ VK_NULL_HANDLE };

    struct VolumeDef
    {
        VkImage        image{ VK_NULL_HANDLE };
        VkImageView    view{ VK_NULL_HANDLE };
        VkDeviceMemory memory{ VK_NULL_HANDLE };
    };

    VolumeDef scattering[ MAX_FRAMES_IN_FLIGHT ]{};
#if ILLUMINATION_VOLUME_
    VolumeDef illumination{};
    Buffer    emissiveSurfels{};
    // P0: per-light low-res volumetric shadow map (2D array, r32f).
    // layerCount = VOL_SHADOW_MAP_MAX_LIGHTS. Not dispatched / read in P0.
    VolumeDef volShadowMap{};
    VkImageView volShadowMapStorageView{ VK_NULL_HANDLE };
#endif

    VkSampler volumeSampler{ VK_NULL_HANDLE };

    VkDescriptorPool      descPool{ VK_NULL_HANDLE };
    VkDescriptorSetLayout descLayout{ VK_NULL_HANDLE };
    VkDescriptorSet       descSets[ MAX_FRAMES_IN_FLIGHT ]{};

    VkPipelineLayout processPipelineLayout{ VK_NULL_HANDLE };
    VkPipeline       processPipeline{ VK_NULL_HANDLE };

    VkPipelineLayout accumPipelineLayout{ VK_NULL_HANDLE };
    VkPipeline       accumPipeline{ VK_NULL_HANDLE };

#if ILLUMINATION_VOLUME_
    VkPipelineLayout surfelBuildPipelineLayout{ VK_NULL_HANDLE };
    VkPipeline       surfelBuildPipeline{ VK_NULL_HANDLE };
    VkPipelineLayout emissiveInjectPipelineLayout{ VK_NULL_HANDLE };
    VkPipeline       emissiveInjectPipeline{ VK_NULL_HANDLE };
    // P2: compiled + dispatched when ray-query support and the all-light
    // gate are both on. The pipeline is null when ray queries are unsupported.
    VkPipelineLayout volShadowProbePipelineLayout{ VK_NULL_HANDLE };
    VkPipeline       volShadowProbePipeline{ VK_NULL_HANDLE };
    bool              supportsRayQueryAndPositionFetch{ false };
#endif
};
}
