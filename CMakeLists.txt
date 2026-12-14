cmake_minimum_required(VERSION 3.20)
project(RayTracedGL1 CXX C)

set(CMAKE_CXX_STANDARD 23)

string(TOUPPER "${CMAKE_BUILD_TYPE}" BUILD_TYPE )

include(CheckIPOSupported)
check_ipo_supported()
set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON)
set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_DEBUG OFF)

set(PublicHeaders 
    Include/RTGL1/RTGL1.h
)

set(Sources
    "Source/RTGL1.cpp"
    "Source/RTGL1A.cpp"
    "Source/VulkanDevice.cpp"
    "Source/VulkanDevice_Init.cpp"
    "Source/Buffer.cpp"
    "Source/Scene.cpp"
    "Source/PhysicalDevice.cpp"
    "Source/Queues.cpp"
    "Source/Swapchain.cpp"
    "Source/GlobalUniform.cpp"
    "Source/CommandBufferManager.cpp"
    "Source/ShaderManager.cpp"
    "Source/RayTracingPipeline.cpp"
    "Source/VertexCollector.cpp"
    "Source/ASManager.cpp"
    "Source/VertexCollectorFilter.cpp"
    "Source/ASBuilder.cpp"
    "Source/ScratchBuffer.cpp"
    "Source/Utils.cpp"
    "Source/PathTracer.cpp"
    "Source/Common.cpp"
    "Source/Matrix.cpp"
    "Source/Rasterizer.cpp"
    "Source/RasterizedDataCollector.cpp"
    "Source/Vma/vk_mem_alloc_imp.cpp"
    "Source/ImageLoader.cpp" 
    "Source/TextureManager.cpp" 
    "Source/MemoryAllocator.cpp" 
    "Source/SamplerManager.cpp" 
    "Source/TextureOverrides.cpp"
    "Source/TextureDescriptors.cpp" 
    "Source/TextureUploader.cpp"
    "Source/VertexCollectorFilterType.cpp"
    "Source/Generated/ShaderCommonCFramebuf.cpp" 
    "Source/Framebuffers.cpp"
    "Source/BlueNoise.cpp"
    "Source/ImageComposition.cpp"
    "Source/Tonemapping.cpp"
    "Source/LightManager.cpp"
    "Source/AutoBuffer.cpp"
    "Source/ASComponent.cpp"
    "Source/CubemapManager.cpp"
    "Source/CubemapUploader.cpp"
    "Source/GeomInfoManager.cpp"
    "Source/VertexPreprocessing.cpp"
    "Source/Denoiser.cpp"
    "Source/NRDIntegration.cpp"
    "Source/NRDGuideBuffers.cpp"
    "Source/NRDDenoiser.cpp"
    "Source/RasterizerPipelines.cpp"
    "Source/RenderCubemap.cpp"
    "Source/DepthCopying.cpp"
    "Source/RasterPass.cpp"
    "Source/SwapchainPass.cpp"
    "Source/RgException.cpp"
    "Source/Bloom.cpp"
    "Source/Sharpening.cpp"
    "Source/DLSS2.cpp"
    "Source/HaltonSequence.cpp"
    "Source/LensFlares.cpp"
    "Source/DecalManager.cpp"
    "Source/EffectBase.cpp"
    "Source/LightGrid.cpp"
    "Source/FSR2.cpp"
    "Source/Stb/stb_image.cpp"
    "Source/Stb/stb_image_write.cpp"
    "Source/ImageLoaderDev.cpp"
    "Source/PortalList.cpp"
    "Source/RestirBuffers.cpp"
    "Source/Volumetric.cpp"
    "Source/DebugWindows.cpp"
    "Source/ScratchImmediate.cpp"
    "Source/GltfExporter.cpp"
    "Source/GltfImporter.cpp"
    "Source/FolderObserver.cpp"
    "Source/TextureExporter.cpp"
    "Source/TextureMeta.cpp"
    "Source/VulkanDevice_Dev.cpp"
    "Source/SceneMeta.cpp"
    "Source/Fluid.cpp"
)



set(KTXSourceFolder Source/KTX/lib)

set(KTXSources
    "${KTXSourceFolder}/texture.c"
    "${KTXSourceFolder}/texture1.c"
    "${KTXSourceFolder}/texture2.c"
    "${KTXSourceFolder}/hashlist.c"
    "${KTXSourceFolder}/checkheader.c"
    "${KTXSourceFolder}/swap.c"
    "${KTXSourceFolder}/memstream.c"
    "${KTXSourceFolder}/filestream.c"
    "${KTXSourceFolder}/vkloader.c"
    "${KTXSourceFolder}/vk_funcs.c"
    "${KTXSourceFolder}/basisu/zstd/zstd.c"
    "${KTXSourceFolder}/dfdutils/createdfd.c"
    "${KTXSourceFolder}/dfdutils/interpretdfd.c"
    "${KTXSourceFolder}/dfdutils/queries.c"
    "${KTXSourceFolder}/dfdutils/vk2dfd.c"
)

option(RG_WITH_EXPORTS          "Compile library for export"                ON)

option(RG_WITH_SURFACE_WIN32    "Build with Win32 VkSurfaceKHR support"     OFF)
option(RG_WITH_SURFACE_METAL    "Build with Metal VkSurfaceKHR support"     OFF)
option(RG_WITH_SURFACE_WAYLAND  "Build with Wayland VkSurfaceKHR support"   OFF)
option(RG_WITH_SURFACE_XCB      "Build with Xcb VkSurfaceKHR support"       OFF)
option(RG_WITH_SURFACE_XLIB     "Build with Xlib VkSurfaceKHR support"      OFF)

option(RG_WITH_IMGUI            "Build RTGL1 with ImGui debug windows"      ON)
option(RG_WITH_DX12             "Build RTGL1 with DX12 features"            ON)
option(RG_WITH_NATIVE_DLSS      "Build RTGL1 with native DLSS2"             ON)

option(RG_WITH_EXAMPLES         "Build with examples executable"            ON)

if (RG_WITH_DX12)
    list(APPEND Sources
        "Source/DLSS3_DX12.cpp"
        "Source/FSR3_DX12.cpp"
        "Source/DX12_Swapchain.cpp"
        "Source/DX12_Vulkan.cpp"
        "Source/DebugWindows_DX12.cpp"
    )
endif()


# for KTX-Software
add_definitions(-DKHRONOS_STATIC -DLIBKTX)


# options to definitions
if (RG_WITH_EXPORTS)
    message(STATUS "RG_WITH_EXPORTS enabled. RTGL1 functions are exported.")
    add_definitions(-DRG_LIBRARY_EXPORTS)
endif()

if (RG_WITH_SURFACE_WIN32)
    message(STATUS "RG_WITH_SURFACE_WIN32 enabled")
    add_definitions(-DNOMINMAX)
    add_definitions(-DRG_USE_SURFACE_WIN32)
    add_definitions(-DVK_USE_PLATFORM_WIN32_KHR)
endif()
if (RG_WITH_SURFACE_METAL)
    message(STATUS "RG_WITH_SURFACE_METAL enabled")
    add_definitions(-DRG_USE_SURFACE_METAL)
    add_definitions(-DVK_USE_PLATFORM_METAL_EXT)
endif()
if (RG_WITH_SURFACE_WAYLAND)
    message(STATUS "RG_WITH_SURFACE_WAYLAND enabled")
    add_definitions(-DRG_USE_SURFACE_WAYLAND)
    add_definitions(-DVK_USE_PLATFORM_WAYLAND_KHR)
endif()
if (RG_WITH_SURFACE_XCB)
    message(STATUS "RG_WITH_SURFACE_XCB enabled")
    add_definitions(-DRG_USE_SURFACE_XCB)
    add_definitions(-DVK_USE_PLATFORM_XCB_KHR)
endif()
if (RG_WITH_SURFACE_XLIB)
    message(STATUS "RG_WITH_SURFACE_XLIB enabled")
    add_definitions(-DRG_USE_SURFACE_XLIB)
    add_definitions(-DVK_USE_PLATFORM_XLIB_KHR)
endif()


# Vulkan
add_library(Vulkan INTERFACE)
if (WIN32)
    set(VulkanSdkDir "Source/VulkanSDK/1.3.280.0")
    message(STATUS "Adding Vulkan from ${VulkanSdkDir}")
    target_include_directories(Vulkan INTERFACE "${VulkanSdkDir}/Include")
    target_link_libraries(Vulkan INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/${VulkanSdkDir}/Lib/vulkan-1.lib")
else()
    find_package(Vulkan REQUIRED)
    message(STATUS "Adding system Vulkan")
    target_link_libraries(Vulkan INTERFACE Vulkan::Vulkan)
endif()


# DirectX 12
if (RG_WITH_DX12)
    message(STATUS "RG_WITH_DX12 enabled")
    add_definitions(-DRG_USE_DX12)
    set(D3D12_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    find_package(D3D12 REQUIRED)
    add_library(D3D12 INTERFACE)
    target_include_directories(D3D12 INTERFACE "Source/DX12/include/directx")
    target_link_libraries(D3D12 INTERFACE ${D3D12_LIBRARIES})
endif()


# Imgui
if (RG_WITH_IMGUI)
    message(STATUS "RG_WITH_IMGUI enabled")
    add_definitions(-DRG_USE_IMGUI)
    set(ImGuiSourceFolder Source/imgui)
    add_library(ImGui STATIC)
    target_sources(ImGui PRIVATE 
        ${ImGuiSourceFolder}/imgui_demo.cpp
        ${ImGuiSourceFolder}/imgui_draw.cpp
        ${ImGuiSourceFolder}/imgui_tables.cpp
        ${ImGuiSourceFolder}/imgui_widgets.cpp
        ${ImGuiSourceFolder}/imgui.cpp
        ${ImGuiSourceFolder}/backends/imgui_impl_vulkan.cpp
        ${ImGuiSourceFolder}/backends/imgui_impl_glfw.cpp
        ${ImGuiSourceFolder}/backends/imgui_impl_dx12.cpp
    )
    target_include_directories(ImGui PUBLIC ${ImGuiSourceFolder} ${ImGuiSourceFolder}/backends)
    # Use Vulkan and GLFW as ImGui backend
    target_link_libraries(ImGui PUBLIC Vulkan)
    # imgui_impl_dx12.cpp (plan B, dev DXGI window) needs the D3D12 libs for
    # D3DCompile / dxgi GUIDs. Harmless when RG_WITH_DX12 is OFF (guarded).
    if (RG_WITH_DX12)
        target_link_libraries(ImGui PRIVATE D3D12)
    endif()
    set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
    set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
    add_subdirectory(Source/glfw)
    target_link_libraries(ImGui PRIVATE glfw)
    target_include_directories(ImGui PRIVATE glfw)
endif()


add_library(RayTracedGL1 SHARED  
    ${Sources}
    ${KTXSources}
    ${PublicHeaders}
)
set(LibraryName "RTGL1")
add_definitions(-DRG_LIBRARY_NAME="${LibraryName}")
set_target_properties(RayTracedGL1 PROPERTIES
    OUTPUT_NAME ${LibraryName}
)

# ---- Automatic shader (SPIR-V) generation ----
# Wires Source/Shaders/GenerateShaders.py into the normal build: building
# RayTracedGL1 (and thus zdoom, which depends on it) first compiles all GLSL
# to SPIR-V and syncs the results into the runtime shader folder, so Visual
# Studio can never run against stale shaders.
find_package(Python3 QUIET COMPONENTS Interpreter)

if(Python3_FOUND)
    set(RTGL_SHADER_SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/Source/Shaders)
    set(RTGL_SHADER_OUT_DIR ${CMAKE_CURRENT_SOURCE_DIR}/Build/shaders)
    set(RTGL_SHADER_GEN_DIR ${CMAKE_CURRENT_SOURCE_DIR}/Source/Generated)
    set(RTGL_SHADER_RUN_DIR ${CMAKE_BINARY_DIR}/rt/shaders)

    # The Python script compiles shader files from the shader folder root
    # only (non-recursive os.listdir), so match that here.
    file(GLOB RTGL_SHADER_SOURCES CONFIGURE_DEPENDS
        ${RTGL_SHADER_SRC_DIR}/*.comp
        ${RTGL_SHADER_SRC_DIR}/*.vert
        ${RTGL_SHADER_SRC_DIR}/*.frag
        ${RTGL_SHADER_SRC_DIR}/*.rgen
        ${RTGL_SHADER_SRC_DIR}/*.rahit
        ${RTGL_SHADER_SRC_DIR}/*.rchit
        ${RTGL_SHADER_SRC_DIR}/*.rmiss
    )
    # Everything shaders #include: headers in subfolders (CAS/, LPM/), shared
    # .glsl includes and the generated GLSL layout header.
    file(GLOB_RECURSE RTGL_SHADER_HEADERS CONFIGURE_DEPENDS
        ${RTGL_SHADER_SRC_DIR}/*.h
        ${RTGL_SHADER_SRC_DIR}/*.inl
        ${RTGL_SHADER_SRC_DIR}/*.glsl
    )
    # "Build/" holds the script's own mtime cache, not shader dependencies.
    list(FILTER RTGL_SHADER_HEADERS EXCLUDE REGEX "/Build/|/\\.vscode/")

    set(RTGL_SPIRV_OUTPUTS "")
    foreach(src IN LISTS RTGL_SHADER_SOURCES)
        get_filename_component(name ${src} NAME)
        list(APPEND RTGL_SPIRV_OUTPUTS ${RTGL_SHADER_OUT_DIR}/${name}.spv)
    endforeach()

    # 1) Regenerate the shared uniform layout headers when the layout
    #    description changes. ShaderCommonCFramebuf.cpp (in ${Sources})
    #    is picked up by MSVC header tracking.
    add_custom_command(
        OUTPUT
            ${RTGL_SHADER_GEN_DIR}/ShaderCommonC.h
            ${RTGL_SHADER_GEN_DIR}/ShaderCommonCFramebuf.h
            ${RTGL_SHADER_GEN_DIR}/ShaderCommonCFramebuf.cpp
            ${RTGL_SHADER_GEN_DIR}/ShaderCommonGLSL.h
        COMMAND "${Python3_EXECUTABLE}" ${RTGL_SHADER_GEN_DIR}/GenerateShaderCommon.py --path ${RTGL_SHADER_GEN_DIR}/
        DEPENDS ${RTGL_SHADER_GEN_DIR}/GenerateShaderCommon.py
        COMMENT "RTGL: generating shader uniform layout headers"
        VERBATIM
    )

    # 2) Compile GLSL to SPIR-V. The script has its own mtime/dependency
    #    cache, so unchanged shaders are skipped in seconds; failed
    #    compiles exit non-zero and fail the build.
    #    NOTE: do NOT put the runtime-folder sync here - this rule is
    #    skipped entirely when the .spv outputs are already up to date,
    #    so anything else in it would never run in that case.
    add_custom_command(
        OUTPUT ${RTGL_SPIRV_OUTPUTS}
        COMMAND "${Python3_EXECUTABLE}" ${RTGL_SHADER_SRC_DIR}/GenerateShaders.py
        WORKING_DIRECTORY ${RTGL_SHADER_SRC_DIR}
        DEPENDS
            ${RTGL_SHADER_SOURCES}
            ${RTGL_SHADER_HEADERS}
            ${RTGL_SHADER_SRC_DIR}/GenerateShaders.py
            ${RTGL_SHADER_GEN_DIR}/GenerateShaderCommon.py
            ${RTGL_SHADER_GEN_DIR}/ShaderCommonGLSL.h
        COMMENT "RTGL: compiling shaders (SPIR-V)"
        VERBATIM
    )

    # 3) Always sync the freshest .spv files into the runtime folder.
    #    A custom target's COMMANDs run on every build (the target itself
    #    is always out of date), while DEPENDS pulls in the compile rule
    #    above only when shader sources actually changed.
    add_custom_target(RtglShaders
        COMMAND ${CMAKE_COMMAND} -E make_directory ${RTGL_SHADER_RUN_DIR}
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${RTGL_SPIRV_OUTPUTS} ${RTGL_SHADER_RUN_DIR}
        DEPENDS ${RTGL_SPIRV_OUTPUTS}
        COMMENT "RTGL: syncing shaders to ${RTGL_SHADER_RUN_DIR}"
        VERBATIM
    )

    # Expose every shader source (and everything they #include) on the
    # RtglShaders target. These are not compiled by MSVC - adding them to a
    # custom target makes Visual Studio list them in Solution Explorer, so the
    # GLSL can be browsed and edited without leaving the IDE.
    set(RTGL_SHADER_ALL_FILES
        ${RTGL_SHADER_SOURCES}
        ${RTGL_SHADER_HEADERS}
        ${RTGL_SHADER_SRC_DIR}/GenerateShaders.py
    )
    target_sources(RtglShaders PRIVATE ${RTGL_SHADER_ALL_FILES})
    source_group(TREE ${RTGL_SHADER_SRC_DIR} PREFIX "Shaders" FILES ${RTGL_SHADER_ALL_FILES})

    add_dependencies(RayTracedGL1 RtglShaders)
else()
    message(STATUS "Python3 not found - automatic RTGL shader generation is disabled; run Source/Shaders/GenerateShaders.py manually")
endif()
# When built as a GZDoom subproject, GZDoom defines _WIN32_WINNT=0x0600 and UNICODE/_UNICODE.
# RTGL1 needs Win7+ DisplayConfig APIs (0x0601) and Streamline needs Win10+ WinTrust APIs (0x0A00);
# its sources also assume ANSI Windows API entry points. Override for this target only.
if(WIN32)
    target_compile_definitions(RayTracedGL1 PRIVATE
        _WIN32_WINNT=0x0A00
        WINVER=0x0A00
        NTDDI_VERSION=0x0A000000
    )
    target_compile_options(RayTracedGL1 PRIVATE /UUNICODE /U_UNICODE)
endif()
set_target_properties(RayTracedGL1 PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY $<IF:$<CONFIG:Debug>,${CMAKE_BINARY_DIR}/rt/bin/debug,${CMAKE_BINARY_DIR}/rt/bin>
)
target_include_directories(RayTracedGL1 PUBLIC "Include")


# Vulkan
target_link_libraries(RayTracedGL1 PRIVATE Vulkan)

# DirectX
if (RG_WITH_DX12)
    target_link_libraries(RayTracedGL1 PRIVATE D3D12)
endif()

# GLM
target_include_directories(RayTracedGL1 PRIVATE Source/glm)


# KTX
target_include_directories(RayTracedGL1 PRIVATE "Source/KTX/include")
target_include_directories(RayTracedGL1 PRIVATE "Source/KTX/include" "Source/KTX/other_include" "Source/KTX/lib/basisu/zstd")

# DLSS
target_include_directories(RayTracedGL1 PRIVATE "Source/Streamline/include")
if (RG_WITH_NATIVE_DLSS AND DEFINED ENV{DLSS_SDK_PATH})
    message(STATUS "Found Native DLSS SDK: $ENV{DLSS_SDK_PATH}")
    target_include_directories(RayTracedGL1 PRIVATE "$ENV{DLSS_SDK_PATH}/include")
    add_definitions(-DRG_USE_NATIVE_DLSS2)
    if (WIN32)
        if (BUILD_TYPE STREQUAL "DEBUG")
            target_link_libraries(RayTracedGL1 PRIVATE "$ENV{DLSS_SDK_PATH}/lib/Windows_x86_64/x86_64/nvsdk_ngx_d_dbg.lib")
        else()
            target_link_libraries(RayTracedGL1 PRIVATE "$ENV{DLSS_SDK_PATH}/lib/Windows_x86_64/x86_64/nvsdk_ngx_d.lib")
        endif()
    else()
        target_link_libraries(RayTracedGL1 PRIVATE "$ENV{DLSS_SDK_PATH}/lib/Linux_x86_64/libnvsdk_ngx.a")
        target_link_libraries(RayTracedGL1 PRIVATE ${CMAKE_DL_LIBS})
    endif()
endif()

# FSR2
target_include_directories(RayTracedGL1 PRIVATE "Source/FSR2/include" )

# Debug windows - ImGui
if (RG_WITH_IMGUI)
    target_link_libraries(RayTracedGL1 PRIVATE ImGui)
    target_include_directories(RayTracedGL1 PRIVATE ImGui)
    target_link_libraries(RayTracedGL1 PRIVATE glfw)
    target_include_directories(RayTracedGL1 PRIVATE glfw)
endif()

# Json parser - glaze
add_library(GlazeWrapper STATIC "Source/JsonParser.cpp")
set_target_properties(GlazeWrapper PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_subdirectory(Source/glaze)
target_include_directories(GlazeWrapper PRIVATE "Include")
target_link_libraries(GlazeWrapper PRIVATE glaze::glaze)
target_link_libraries(RayTracedGL1 PRIVATE GlazeWrapper)

# ---- Vendored NVIDIA NRD v4.18 (MIT) ----
# Vendor-neutral real-time denoisers (AMD / cross-platform). Graphics-API-free C++
# library plus 31 prebuilt embedded SPIR-V compute shader blobs; the host-side Vulkan
# translation layer (NRDIntegration.cpp) will consume its InstanceDesc / dispatch list.
# Built as its own static target because its compile definitions (embed flags, register
# shifts, normal/roughness encoding) must mirror the config the vendored SPIR-V was
# generated with, and must not leak into the rest of the build (README-DUDE.md).
add_library(nrd STATIC
    "Source/NRD/Source/InstanceImpl.cpp"
    "Source/NRD/Source/Reblur.cpp"
    "Source/NRD/Source/Reference.cpp"
    "Source/NRD/Source/Relax.cpp"
    "Source/NRD/Source/Sigma.cpp"
    "Source/NRD/Source/Timer.cpp"
    "Source/NRD/Source/Wrapper.cpp"
    "Source/NRD/ShaderMake/ShaderBlob.cpp")
set_target_properties(nrd PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(nrd PUBLIC "Source/NRD/Include")
target_include_directories(nrd PRIVATE
    "Source/NRD"
    "Source/NRD/Shaders"
    "Source/NRD/MathLib"
    "Source/NRD/Resources")
target_compile_features(nrd PUBLIC cxx_std_17)
# MUST mirror NRDConfig.hlsli / the prebuilt SPIR-V (README-DUDE.md)
target_compile_definitions(nrd PRIVATE
    NRD_EMBEDS_SPIRV_SHADERS=1
    NRD_EMBEDS_DXIL_SHADERS=0
    NRD_EMBEDS_DXBC_SHADERS=0
    SPIRV_SREG_OFFSET=0
    SPIRV_BREG_OFFSET=2
    SPIRV_UREG_OFFSET=3
    SPIRV_TREG_OFFSET=20
    NRD_NORMAL_ENCODING=2
    NRD_ROUGHNESS_ENCODING=1
    NRD_SUPPORTS_VIEWPORT_OFFSET=0
    NRD_SUPPORTS_CHECKERBOARD=1
    NRD_SUPPORTS_HISTORY_CONFIDENCE=1
    NRD_SUPPORTS_DISOCCLUSION_THRESHOLD_MIX=1
    NRD_SUPPORTS_ANTIFIREFLY=1
    NRD_SUPPORTS_QUAD_INTRINSICS=1
    REBLUR_PERFORMANCE_MODE=0)
target_compile_definitions(nrd PUBLIC NRD_STATIC_LIBRARY=1)
if(NOT MSVC)
    target_compile_options(nrd PRIVATE -mssse3 -fPIC -fvisibility=hidden
        -Wno-missing-field-initializers)
endif()
if(MINGW)
    target_compile_options(nrd PRIVATE -include "${CMAKE_CURRENT_SOURCE_DIR}/Source/NRD/dude_mingw_abs.h")
endif()
# The integration layer includes "NRD.h" via nrd's PUBLIC include; linked into the DLL.
target_link_libraries(RayTracedGL1 PRIVATE nrd)

if (RG_WITH_EXAMPLES)
    message(STATUS "RG_WITH_EXAMPLES enabled")
    add_definitions(-DASSET_DIRECTORY="../")
    add_executable(RtglExample Tests/RtglTest.cpp)
    set_property(TARGET RtglExample PROPERTY CXX_STANDARD 20)
    target_link_libraries(RtglExample glfw)
    target_include_directories(ImGui PRIVATE glfw)
    target_include_directories(RtglExample PRIVATE "Include" )
    target_include_directories(RtglExample PUBLIC Source/glm)
    # not needed, but let RtglExample be built after RayTracedGL1
    add_dependencies(RtglExample RayTracedGL1)
endif()

# VS hot-reload - disabled because of glaze
if (MSVC AND WIN32 AND NOT MSVC_VERSION VERSION_LESS 142)
    target_link_options(RayTracedGL1 PRIVATE $<$<CONFIG:Debug>:/INCREMENTAL>)
    target_compile_options(RayTracedGL1 PRIVATE $<$<CONFIG:Debug>:/ZI>)

    target_link_options(RtglExample PRIVATE $<$<CONFIG:Debug>:/INCREMENTAL>)
    target_compile_options(RtglExample PRIVATE $<$<CONFIG:Debug>:/ZI>)
endif()
