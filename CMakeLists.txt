cmake_minimum_required(VERSION 3.24)
project(ShaderScope VERSION 1.5.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF) # ISO C++20, no compiler extensions

option(SHADERSCOPE_TESTS_ONLY "Build only the platform-independent unit tests" OFF)

# ---------------------------------------------------------------------------------------
# Unit tests for the pure formatting code (build and run on any OS).
# ---------------------------------------------------------------------------------------
add_executable(shaderscope_tests tests/test_format.cpp src/format.cpp src/scenes.cpp)
target_include_directories(shaderscope_tests PRIVATE src)
if(MSVC)
    target_compile_options(shaderscope_tests PRIVATE /permissive- /Zc:__cplusplus /W4 /WX /utf-8)
else()
    target_compile_options(shaderscope_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()
enable_testing()
add_test(NAME format COMMAND shaderscope_tests)

if(SHADERSCOPE_TESTS_ONLY)
    return()
endif()

enable_language(RC) # Windows resource compiler (icon, manifest, version info)

# ---------------------------------------------------------------------------------------
# DirectX 12 Agility SDK 1.621 (Shader Model 6.10), from nuget.org, hash-checked.
# ---------------------------------------------------------------------------------------
include(FetchContent)
FetchContent_Declare(agility_sdk
    URL https://api.nuget.org/v3-flatcontainer/microsoft.direct3d.d3d12/1.621.0/microsoft.direct3d.d3d12.1.621.0.nupkg
    URL_HASH SHA256=560fb6b1904812529fb505a71840674ec1f34bbe48fba47729170370cdaf0141
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    DOWNLOAD_NAME agility_sdk.zip
)
# DirectML 1.15.4 (tensor / neural benchmark), redistributable DLL + header from nuget.org.
FetchContent_Declare(directml
    URL https://api.nuget.org/v3-flatcontainer/microsoft.ai.directml/1.15.4/microsoft.ai.directml.1.15.4.nupkg
    URL_HASH SHA256=4e7cb7ddce8cf837a7a75dc029209b520ca0101470fcdf275c1f49736a3615b9
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    DOWNLOAD_NAME directml.zip
)
# DirectX Shader Compiler 1.10 (compiles the ray tracing scene's Shader Model 6.5 shader at
# run time): dxcompiler.dll + dxil.dll from nuget.org.
FetchContent_Declare(dxc
    URL https://api.nuget.org/v3-flatcontainer/microsoft.direct3d.dxc/1.10.2611.19/microsoft.direct3d.dxc.1.10.2611.19.nupkg
    URL_HASH SHA256=df55c8830e00dbda9b43331bc9fded0c48f9429f5ca1a5349d8b5aac4bb22a9d
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    DOWNLOAD_NAME dxc.zip
)
FetchContent_MakeAvailable(agility_sdk directml dxc)
set(AGILITY_DIR ${agility_sdk_SOURCE_DIR}/build/native)
set(DIRECTML_DIR ${directml_SOURCE_DIR})
set(DXC_DIR ${dxc_SOURCE_DIR})

add_executable(ShaderScope WIN32
    src/main.cpp
    src/gpu_info.cpp
    src/sensors.cpp
    src/nvml.cpp
    src/bench.cpp
    src/format.cpp
    src/scenes.cpp
    src/watch.cpp
    src/watch_scene.cpp
    src/dxc.cpp
    src/scene_learn.cpp
    src/scene_water.cpp
    src/scene_sand.cpp
    src/scene_raytrace.cpp
    src/scene_cloth.cpp
    src/scene_int8.cpp
    src/guids.cpp
    res/shaderscope.rc
)
# Agility SDK headers must come before the Windows SDK's older d3d12.h.
target_include_directories(ShaderScope BEFORE PRIVATE ${AGILITY_DIR}/include)
target_include_directories(ShaderScope PRIVATE src ${DIRECTML_DIR}/include)
target_compile_definitions(ShaderScope PRIVATE UNICODE _UNICODE WIN32_LEAN_AND_MEAN NOMINMAX
                           DML_TARGET_VERSION_USE_LATEST # we ship the redistributable DirectML 1.15.4
                           _WIN32_WINNT=0x0A00 WINVER=0x0A00)
target_link_libraries(ShaderScope PRIVATE d3d12 d3d11 dxgi setupapi pdh comctl32 comdlg32 dwmapi
                      version ole32 windowscodecs shell32 gdi32 user32 advapi32 d2d1 dwrite)

if(MSVC)
    target_compile_options(ShaderScope PRIVATE /permissive- /Zc:__cplusplus /W4 /WX /utf-8)
    # The manifest comes from the .rc file.
    target_link_options(ShaderScope PRIVATE /MANIFEST:NO)
else()
    target_compile_options(ShaderScope PRIVATE -Wall -Wextra -Wpedantic -Werror)
    target_link_options(ShaderScope PRIVATE -municode -static)
endif()

# Ship the Agility runtime in .\D3D12\ next to the .exe.
add_custom_command(TARGET ShaderScope POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory $<TARGET_FILE_DIR:ShaderScope>/D3D12
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${AGILITY_DIR}/bin/x64/D3D12Core.dll
            ${AGILITY_DIR}/bin/x64/d3d12SDKLayers.dll
            $<TARGET_FILE_DIR:ShaderScope>/D3D12/
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${DIRECTML_DIR}/bin/x64-win/DirectML.dll
            ${DXC_DIR}/build/native/bin/x64/dxcompiler.dll
            ${DXC_DIR}/build/native/bin/x64/dxil.dll
            $<TARGET_FILE_DIR:ShaderScope>/
)

install(TARGETS ShaderScope RUNTIME DESTINATION .)
install(FILES ${AGILITY_DIR}/bin/x64/D3D12Core.dll ${AGILITY_DIR}/bin/x64/d3d12SDKLayers.dll
        DESTINATION D3D12)
install(FILES ${DIRECTML_DIR}/bin/x64-win/DirectML.dll DESTINATION .)
install(FILES ${DIRECTML_DIR}/LICENSE.txt DESTINATION . RENAME DirectML-LICENSE.txt)
install(FILES ${DXC_DIR}/build/native/bin/x64/dxcompiler.dll ${DXC_DIR}/build/native/bin/x64/dxil.dll DESTINATION .)
install(FILES ${DXC_DIR}/LICENSE-MS.txt DESTINATION . RENAME DXC-LICENSE-MS.txt)
install(FILES ${DXC_DIR}/LICENSE-LLVM.txt DESTINATION . RENAME DXC-LICENSE-LLVM.txt)
install(FILES ${DXC_DIR}/LICENCE-MIT.txt DESTINATION . RENAME DXC-LICENSE-MIT.txt)
install(FILES README.md LICENSE DESTINATION .)
