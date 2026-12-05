// ShaderScope — run-time HLSL compiler for Shader Model 6.x (DXIL), using the bundled
// DirectX Shader Compiler (dxcompiler.dll + dxil.dll next to the .exe).
#pragma once

#include <windows.h>

#include <cstdint>
#include <string>
#include <vector>

#include "comptr.h"

namespace ss {

struct IDxcCompiler3Lite;

class Dxc {
public:
    Dxc() = default;
    Dxc(const Dxc&) = delete;
    Dxc& operator=(const Dxc&) = delete;
    ~Dxc();

    // Loads dxcompiler.dll from the program's folder.
    bool Load(std::string& why);
    // Compiles `source` for `target` (e.g. L"cs_6_5"); errors (shortened) go to `why`.
    bool Compile(const char* source, const wchar_t* target, const wchar_t* entry, std::vector<std::uint8_t>& code,
                 std::string& why);

private:
    HMODULE module_ = nullptr;           // released last (see the destructor)
    IDxcCompiler3Lite* compiler_ = nullptr;
};

} // namespace ss
