// Copyright (c) 2020-2021 Sultim Tsyrendashiev
// SPDX-License-Identifier: MIT
//
// Compatibility shim for VK_KHR_compute_shader_derivatives.
//
// The Vulkan SDK bundled for Windows (Source/VulkanSDK/1.3.280.0) predates the KHR
// promotion and only declares the original VK_NV_compute_shader_derivatives extension.
// Newer SDKs (Linux / system Vulkan) declare the KHR one. The two structs are ABI
// identical and VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_NV
// == ..._FEATURES_KHR == 1000201000, so when only the NV variant is available we alias
// the KHR names onto it. The advertised extension string still uses the KHR name so the
// device requests the vendor-neutral extension (required for AMD / cross-platform NRD).

#pragma once

#include <vulkan/vulkan.h>

#ifndef VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME
    #define VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME "VK_KHR_compute_shader_derivatives"
#endif

#ifndef VK_KHR_COMPUTE_SHADER_DERIVATIVES_SPEC_VERSION
    #define VK_KHR_COMPUTE_SHADER_DERIVATIVES_SPEC_VERSION 1
#endif

#ifdef VK_NV_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME
    #ifndef VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR
        #define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR \
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_NV
    #endif
    using VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR =
        VkPhysicalDeviceComputeShaderDerivativesFeaturesNV;
#endif
