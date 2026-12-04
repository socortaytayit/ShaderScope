// ShaderScope — GPU / DirectX feature collection.
#pragma once

#include <windows.h>
#include <dxgi1_6.h>

#include <cstdint>
#include <string>
#include <vector>

#include "comptr.h"
#include "format.h"

namespace ss {

struct AdapterInfo {
    ComPtr<IDXGIAdapter1> adapter;
    std::string name;
    unsigned vendorId = 0;
    unsigned deviceId = 0;
    std::uint32_t subSysId = 0;
    unsigned revision = 0;
    std::uint64_t dedicatedVideo = 0;
    std::uint64_t dedicatedSystem = 0;
    std::uint64_t sharedSystem = 0;
    LUID luid{};
    bool software = false;
    std::uint64_t umdVersion = 0; // 0 when unknown
};

// Hardware adapters first (high-performance order), software (WARP) last if requested.
std::vector<AdapterInfo> EnumerateAdapters(bool includeSoftware);

// All static pages (everything except live sensors) for one adapter.
std::vector<Page> CollectPages(const AdapterInfo& info);

// "1.621.0 (C:\...\D3D12\D3D12Core.dll)" — which D3D12 runtime this process loaded.
std::string LoadedRuntimeDescription();

std::string Narrow(const wchar_t* text);
std::wstring Widen(const std::string& text);

} // namespace ss
