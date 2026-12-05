// ShaderScope — run-time HLSL compiler (see dxc.h). ISO C++20.
#include "dxc.h"

#include <algorithm>
#include <cstring>

namespace ss {

// The few DXC interfaces needed, declared here with the same layout as dxcapi.h.
struct DxcSource {
    LPCVOID ptr;
    SIZE_T size;
    UINT encoding;
};
struct IDxcBlobLite : public IUnknown {
    virtual LPVOID STDMETHODCALLTYPE GetBufferPointer() = 0;
    virtual SIZE_T STDMETHODCALLTYPE GetBufferSize() = 0;
};
struct IDxcResultLite : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE GetStatus(HRESULT* status) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetResult(IDxcBlobLite** result) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetErrorBuffer(IDxcBlobLite** errors) = 0;
};
struct IDxcCompiler3Lite : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE Compile(const DxcSource* source, LPCWSTR* args, UINT32 argCount,
                                              IUnknown* includeHandler, REFIID riid, LPVOID* result) = 0;
};

namespace {
using DxcCreateInstanceFn = HRESULT(WINAPI*)(REFCLSID, REFIID, LPVOID*);
const CLSID kCLSID_DxcCompiler = {0x73e22d93, 0xe6ce, 0x47f3, {0xb5, 0xbf, 0xf0, 0x66, 0x4f, 0x39, 0xc1, 0xb0}};
const IID kIID_IDxcCompiler3 = {0x228b4687, 0x5a6a, 0x4730, {0x90, 0x0c, 0x97, 0x02, 0xb2, 0x20, 0x3f, 0x54}};
const IID kIID_IDxcResult = {0x58346cda, 0xdde7, 0x4497, {0x94, 0x61, 0x6f, 0x87, 0xaf, 0x5e, 0x06, 0x59}};

std::wstring ExeFolder() {
    wchar_t path[MAX_PATH * 2] = {};
    const DWORD n = GetModuleFileNameW(nullptr, path, static_cast<DWORD>(std::size(path)));
    std::wstring p(path, n);
    const auto slash = p.find_last_of(L"\\/");
    return slash == std::wstring::npos ? std::wstring() : p.substr(0, slash + 1);
}
} // namespace

Dxc::~Dxc() {
    if (compiler_ != nullptr) {
        compiler_->Release(); // before the DLL goes
    }
    if (module_ != nullptr) {
        FreeLibrary(module_);
    }
}

bool Dxc::Load(std::string& why) {
    if (compiler_ != nullptr) {
        return true;
    }
    module_ = LoadLibraryExW((ExeFolder() + L"dxcompiler.dll").c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    const auto create = module_ == nullptr ? nullptr
                                           : reinterpret_cast<DxcCreateInstanceFn>(
                                                 reinterpret_cast<void*>(GetProcAddress(module_, "DxcCreateInstance")));
    void* p = nullptr;
    if (create == nullptr || FAILED(create(kCLSID_DxcCompiler, kIID_IDxcCompiler3, &p)) || p == nullptr) {
        why = "The shader compiler (dxcompiler.dll) is missing";
        return false;
    }
    compiler_ = static_cast<IDxcCompiler3Lite*>(p);
    return true;
}

#if defined(__GNUC__) && !defined(__clang__)
// GCC reports a false "<anonymous> is used uninitialized" for calls through the
// hand-declared DXC interface; every argument below is initialised.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wuninitialized"
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
bool Dxc::Compile(const char* source, const wchar_t* target, const wchar_t* entry, std::vector<std::uint8_t>& code,
                  std::string& why) {
    if (compiler_ == nullptr && !Load(why)) {
        return false;
    }
    const DxcSource src{source, std::strlen(source), 65001 /* UTF-8 */};
    LPCWSTR args[] = {L"-T", target, L"-E", entry, L"-O3", L"-enable-16bit-types"};
    ComPtr<IDxcResultLite> result;
    HRESULT status = E_FAIL;
    const IID resultIid = kIID_IDxcResult;
    void** out = result.PutVoid();
    if (FAILED(compiler_->Compile(&src, args, static_cast<UINT32>(std::size(args)), nullptr, resultIid, out)) ||
        FAILED(result->GetStatus(&status)) || FAILED(status)) {
        why = "A shader did not compile";
        ComPtr<IDxcBlobLite> errors;
        if (result && SUCCEEDED(result->GetErrorBuffer(errors.Put())) && errors && errors->GetBufferSize() > 0) {
            why += ": " + std::string(static_cast<const char*>(errors->GetBufferPointer()),
                                      std::min<SIZE_T>(errors->GetBufferSize(), 600));
        }
        return false;
    }
    ComPtr<IDxcBlobLite> blob;
    if (FAILED(result->GetResult(blob.Put())) || !blob) {
        why = "A shader did not compile";
        return false;
    }
    const auto* b = static_cast<const std::uint8_t*>(blob->GetBufferPointer());
    code.assign(b, b + blob->GetBufferSize());
    return true;
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

} // namespace ss
