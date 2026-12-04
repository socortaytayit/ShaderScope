cmake_minimum_required(VERSION 3.24)
project(ShaderScope VERSION 1.3.0 LANGUAGES CXX)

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
FetchContent_MakeAvailable(agility_sdk directml)
set(AGILITY_DIR ${agility_sdk_SOURCE_DIR}/build/native)
set(DIRECTML_DIR ${directml_SOURCE_DIR})

add_executable(ShaderScope WIN32
    src/main.cpp
    src/gpu_info.cpp
    src/sensors.cpp
    src/nvml.cpp
    src/bench.cpp
    src/format.cpp
    src/scenes.cpp
    src/watch.cpp
    src/guids.cpp
    res/shaderscope.rc
)
# Agility SDK headers must come before the Windows SDK's older d3d12.h.
target_include_directories(ShaderScope BEFORE PRIVATE ${AGILITY_DIR}/include)
target_include_directories(ShaderScope PRIVATE src ${DIRECTML_DIR}/include)
target_compile_definitions(ShaderScope PRIVATE UNICODE _UNICODE WIN32_LEAN_AND_MEAN NOMINMAX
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
            ${DIRECTML_DIR}/bin/x64-win/DirectML.dll $<TARGET_FILE_DIR:ShaderScope>/
)

install(TARGETS ShaderScope RUNTIME DESTINATION .)
install(FILES ${AGILITY_DIR}/bin/x64/D3D12Core.dll ${AGILITY_DIR}/bin/x64/d3d12SDKLayers.dll
        DESTINATION D3D12)
install(FILES ${DIRECTML_DIR}/bin/x64-win/DirectML.dll DESTINATION .)
install(FILES ${DIRECTML_DIR}/LICENSE.txt DESTINATION . RENAME DirectML-LICENSE.txt)
install(FILES README.md LICENSE DESTINATION .)
