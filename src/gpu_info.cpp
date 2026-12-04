// ShaderScope — GPU / DirectX feature collection. ISO C++20 + Win32/D3D12 API.
#include "gpu_info.h"

#include <d3d11_4.h>
#include <d3d12.h>
#include <d3d12video.h>
#include <devguid.h>
#include <devpkey.h>
#include <pciprop.h>
#include <setupapi.h>

#include <array>
#include <cstdio>
#include <iterator>
#include <optional>

#include "nvml.h"

namespace ss {

// ---------------------------------------------------------------------------------------
// String helpers
// ---------------------------------------------------------------------------------------
std::string Narrow(const wchar_t* text) {
    if (text == nullptr || *text == L'\0') {
        return {};
    }
    const int len = WideCharToMultiByte(CP_UTF8, 0, text, -1, nullptr, 0, nullptr, nullptr);
    if (len <= 1) {
        return {};
    }
    std::string out(static_cast<std::size_t>(len - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, text, -1, out.data(), len, nullptr, nullptr);
    return out;
}

std::wstring Widen(const std::string& text) {
    if (text.empty()) {
        return {};
    }
    const int len = MultiByteToWideChar(CP_UTF8, 0, text.c_str(), -1, nullptr, 0);
    if (len <= 1) {
        return {};
    }
    std::wstring out(static_cast<std::size_t>(len - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, text.c_str(), -1, out.data(), len);
    return out;
}

namespace {

constexpr const char* kNotReported = "Not reported";

template <class T>
bool Query(ID3D12Device* dev, D3D12_FEATURE feature, T& data) {
    return SUCCEEDED(dev->CheckFeatureSupport(feature, &data, sizeof(T)));
}

void Add(Section& sec, std::string name, std::string value) {
    sec.rows.push_back(Row{std::move(name), std::move(value)});
}

std::string LuidString(const LUID& luid) {
    char buf[48];
    std::snprintf(buf, sizeof buf, "0x%08lX_0x%08lX", static_cast<unsigned long>(luid.HighPart),
                  static_cast<unsigned long>(luid.LowPart));
    return buf;
}

std::string FileTimeDate(const FILETIME& ft) {
    SYSTEMTIME st{};
    if (!FileTimeToSystemTime(&ft, &st)) {
        return kNotReported;
    }
    char buf[32];
    std::snprintf(buf, sizeof buf, "%04u-%02u-%02u", st.wYear, st.wMonth, st.wDay);
    return buf;
}

// ---------------------------------------------------------------------------------------
// Plug and Play (driver date, PCIe link) via SetupAPI
// ---------------------------------------------------------------------------------------
struct PnpInfo {
    bool found = false;
    std::string driverDate;
    std::string driverVersion;
    std::string provider;
    std::string location;
    unsigned curSpeed = 0;
    unsigned curWidth = 0;
    unsigned maxSpeed = 0;
    unsigned maxWidth = 0;
};

std::optional<std::wstring> StringProp(HDEVINFO set, SP_DEVINFO_DATA& dev, const DEVPROPKEY& key) {
    DEVPROPTYPE type = 0;
    DWORD size = 0;
    SetupDiGetDevicePropertyW(set, &dev, &key, &type, nullptr, 0, &size, 0);
    if (size == 0 || type != DEVPROP_TYPE_STRING) {
        return std::nullopt;
    }
    std::wstring buf(size / sizeof(wchar_t) + 1, L'\0');
    if (!SetupDiGetDevicePropertyW(set, &dev, &key, &type, reinterpret_cast<PBYTE>(buf.data()),
                                   size, nullptr, 0)) {
        return std::nullopt;
    }
    buf.resize(wcsnlen(buf.c_str(), buf.size()));
    return buf;
}

unsigned UintProp(HDEVINFO set, SP_DEVINFO_DATA& dev, const DEVPROPKEY& key) {
    DEVPROPTYPE type = 0;
    UINT32 value = 0;
    if (SetupDiGetDevicePropertyW(set, &dev, &key, &type, reinterpret_cast<PBYTE>(&value),
                                  sizeof value, nullptr, 0) &&
        type == DEVPROP_TYPE_UINT32) {
        return value;
    }
    return 0;
}

PnpInfo QueryPnp(const AdapterInfo& a) {
    PnpInfo info;
    if (a.software) {
        return info;
    }
    HDEVINFO set = SetupDiGetClassDevsW(&GUID_DEVCLASS_DISPLAY, nullptr, nullptr, DIGCF_PRESENT);
    if (set == INVALID_HANDLE_VALUE) {
        return info;
    }
    wchar_t want[64];
    std::swprintf(want, std::size(want), L"VEN_%04X&DEV_%04X", a.vendorId, a.deviceId);
    wchar_t wantSub[32];
    std::swprintf(wantSub, std::size(wantSub), L"SUBSYS_%08X", static_cast<unsigned>(a.subSysId));

    SP_DEVINFO_DATA dev{};
    dev.cbSize = sizeof dev;
    for (DWORD i = 0; SetupDiEnumDeviceInfo(set, i, &dev); ++i) {
        wchar_t ids[2048] = {};
        if (!SetupDiGetDeviceRegistryPropertyW(set, &dev, SPDRP_HARDWAREID, nullptr,
                                               reinterpret_cast<PBYTE>(ids), sizeof ids - 4,
                                               nullptr)) {
            continue;
        }
        const std::wstring first = ids; // first entry of the multi-sz is the most specific
        if (first.find(want) == std::wstring::npos) {
            continue;
        }
        if (a.subSysId != 0 && first.find(wantSub) == std::wstring::npos) {
            continue;
        }
        info.found = true;
        FILETIME ft{};
        DEVPROPTYPE type = 0;
        if (SetupDiGetDevicePropertyW(set, &dev, &DEVPKEY_Device_DriverDate, &type,
                                      reinterpret_cast<PBYTE>(&ft), sizeof ft, nullptr, 0) &&
            type == DEVPROP_TYPE_FILETIME) {
            info.driverDate = FileTimeDate(ft);
        }
        if (auto s = StringProp(set, dev, DEVPKEY_Device_DriverVersion)) {
            info.driverVersion = Narrow(s->c_str());
        }
        if (auto s = StringProp(set, dev, DEVPKEY_Device_DriverProvider)) {
            info.provider = Narrow(s->c_str());
        }
        if (auto s = StringProp(set, dev, DEVPKEY_Device_LocationInfo)) {
            info.location = Narrow(s->c_str());
        }
        info.curSpeed = UintProp(set, dev, DEVPKEY_PciDevice_CurrentLinkSpeed);
        info.curWidth = UintProp(set, dev, DEVPKEY_PciDevice_CurrentLinkWidth);
        info.maxSpeed = UintProp(set, dev, DEVPKEY_PciDevice_MaxLinkSpeed);
        info.maxWidth = UintProp(set, dev, DEVPKEY_PciDevice_MaxLinkWidth);
        break;
    }
    SetupDiDestroyDeviceInfoList(set);
    return info;
}

std::string HagsSetting() {
    DWORD value = 0;
    DWORD size = sizeof value;
    if (RegGetValueW(HKEY_LOCAL_MACHINE, L"SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers",
                     L"HwSchMode", RRF_RT_REG_DWORD, nullptr, &value, &size) != ERROR_SUCCESS) {
        return "Default (not set)";
    }
    return value == 2 ? "On" : value == 1 ? "Off" : "Unknown (" + std::to_string(value) + ")";
}

// ---------------------------------------------------------------------------------------
// D3D12 helpers
// ---------------------------------------------------------------------------------------
unsigned HighestShaderModel(ID3D12Device* dev) {
    // Probe from 7.15 downwards: a runtime returns E_INVALIDARG for values it does not
    // know, so this keeps working when a newer Agility SDK (SM 6.11+, 7.x) is dropped in.
    for (unsigned sm = 0x7F; sm >= 0x60; --sm) {
        D3D12_FEATURE_DATA_SHADER_MODEL data{};
        data.HighestShaderModel = static_cast<D3D_SHADER_MODEL>(sm);
        if (Query(dev, D3D12_FEATURE_SHADER_MODEL, data)) {
            return static_cast<unsigned>(data.HighestShaderModel);
        }
    }
    return 0;
}

unsigned MaxFeatureLevel(ID3D12Device* dev) {
    const D3D_FEATURE_LEVEL levels[] = {
        D3D_FEATURE_LEVEL_12_2, D3D_FEATURE_LEVEL_12_1, D3D_FEATURE_LEVEL_12_0,
        D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_1_0_CORE,
    };
    D3D12_FEATURE_DATA_FEATURE_LEVELS data{};
    data.NumFeatureLevels = static_cast<UINT>(std::size(levels));
    data.pFeatureLevelsRequested = levels;
    return Query(dev, D3D12_FEATURE_FEATURE_LEVELS, data)
               ? static_cast<unsigned>(data.MaxSupportedFeatureLevel)
               : 0;
}

std::string DirectXSupport(unsigned fl) {
    if (fl >= D3D_FEATURE_LEVEL_12_2) {
        return "DirectX 12 Ultimate (" + FeatureLevelName(fl) + ")";
    }
    if (fl >= D3D_FEATURE_LEVEL_11_0) {
        return "DirectX 12 (" + FeatureLevelName(fl) + ")";
    }
    return fl == 0 ? "Not supported" : "DirectX 12 compute only";
}

std::string ShaderCacheFlags(unsigned flags) {
    static constexpr std::array<std::pair<unsigned, const char*>, 6> kNames = {{
        {D3D12_SHADER_CACHE_SUPPORT_SINGLE_PSO, "Single PSO"},
        {D3D12_SHADER_CACHE_SUPPORT_LIBRARY, "Library"},
        {D3D12_SHADER_CACHE_SUPPORT_AUTOMATIC_INPROC_CACHE, "In-memory"},
        {D3D12_SHADER_CACHE_SUPPORT_AUTOMATIC_DISK_CACHE, "On-disk"},
        {D3D12_SHADER_CACHE_SUPPORT_DRIVER_MANAGED_CACHE, "Driver-managed"},
        {D3D12_SHADER_CACHE_SUPPORT_SHADER_CONTROL_CLEAR, "Control/clear"},
    }};
    std::string out;
    for (const auto& [bit, name] : kNames) {
        if ((flags & bit) != 0) {
            out += out.empty() ? name : std::string(", ") + name;
        }
    }
    return out.empty() ? "None" : out;
}

std::string MinPrecision(unsigned flags) {
    std::string out;
    if ((flags & D3D12_SHADER_MIN_PRECISION_SUPPORT_10_BIT) != 0) {
        out = "10-bit";
    }
    if ((flags & D3D12_SHADER_MIN_PRECISION_SUPPORT_16_BIT) != 0) {
        out += out.empty() ? "16-bit" : ", 16-bit";
    }
    return out.empty() ? "32-bit only" : out;
}

std::string CrossNodeTier(int t) {
    switch (t) {
    case D3D12_CROSS_NODE_SHARING_TIER_NOT_SUPPORTED: return "Not supported";
    case D3D12_CROSS_NODE_SHARING_TIER_1_EMULATED: return "Tier 1 (emulated)";
    default: return "Tier " + std::to_string(t - 1);
    }
}

std::string RootSignatureVersion(ID3D12Device* dev) {
    for (int v = D3D_ROOT_SIGNATURE_VERSION_1_2; v >= D3D_ROOT_SIGNATURE_VERSION_1_0; --v) {
        D3D12_FEATURE_DATA_ROOT_SIGNATURE data{};
        data.HighestVersion = static_cast<D3D_ROOT_SIGNATURE_VERSION>(v);
        if (Query(dev, D3D12_FEATURE_ROOT_SIGNATURE, data)) {
            return "1." + std::to_string(static_cast<int>(data.HighestVersion) - 1);
        }
    }
    return kNotReported;
}

// ---------------------------------------------------------------------------------------
// Pages
// ---------------------------------------------------------------------------------------
struct DeviceCaps {
    unsigned featureLevel = 0;
    unsigned shaderModel = 0;
    D3D12_FEATURE_DATA_D3D12_OPTIONS o0{};
    D3D12_FEATURE_DATA_D3D12_OPTIONS1 o1{};
    D3D12_FEATURE_DATA_D3D12_OPTIONS5 o5{};
    D3D12_FEATURE_DATA_D3D12_OPTIONS6 o6{};
    D3D12_FEATURE_DATA_D3D12_OPTIONS7 o7{};
    D3D12_FEATURE_DATA_D3D12_OPTIONS9 o9{};
    D3D12_FEATURE_DATA_D3D12_OPTIONS16 o16{};
    D3D12_FEATURE_DATA_D3D12_OPTIONS21 o21{};
    bool has0 = false, has1 = false, has5 = false, has6 = false, has7 = false, has9 = false,
         has16 = false, has21 = false;
};

DeviceCaps ReadCaps(ID3D12Device* dev) {
    DeviceCaps c;
    c.featureLevel = MaxFeatureLevel(dev);
    c.shaderModel = HighestShaderModel(dev);
    c.has0 = Query(dev, D3D12_FEATURE_D3D12_OPTIONS, c.o0);
    c.has1 = Query(dev, D3D12_FEATURE_D3D12_OPTIONS1, c.o1);
    c.has5 = Query(dev, D3D12_FEATURE_D3D12_OPTIONS5, c.o5);
    c.has6 = Query(dev, D3D12_FEATURE_D3D12_OPTIONS6, c.o6);
    c.has7 = Query(dev, D3D12_FEATURE_D3D12_OPTIONS7, c.o7);
    c.has9 = Query(dev, D3D12_FEATURE_D3D12_OPTIONS9, c.o9);
    c.has16 = Query(dev, D3D12_FEATURE_D3D12_OPTIONS16, c.o16);
    c.has21 = Query(dev, D3D12_FEATURE_D3D12_OPTIONS21, c.o21);
    return c;
}

Page GraphicsCardPage(const AdapterInfo& a, ID3D12Device* dev, const DeviceCaps& c) {
    Page page{"Graphics Card", {}};

    Section general{"General", {}};
    Add(general, "Name", a.name);
    Add(general, "Vendor", VendorName(a.vendorId));
    Add(general, "Device ID", Hex4(a.vendorId) + " " + Hex4(a.deviceId));
    Add(general, "Subsystem ID",
        Hex4(a.subSysId & 0xFFFF) + " " + Hex4((a.subSysId >> 16) & 0xFFFF));
    if (const std::string partner = SubvendorName(a.subSysId & 0xFFFF); !partner.empty()) {
        Add(general, "Board partner", partner);
    }
    Add(general, "Revision", Hex4(a.revision).substr(2));
    Add(general, "Adapter type", a.software ? "Software (WARP)" : "Hardware");
    Add(general, "Adapter LUID", LuidString(a.luid));
    page.sections.push_back(std::move(general));

    Section mem{"Memory", {}};
    Add(mem, "Dedicated video memory", MegaBytes(a.dedicatedVideo));
    Add(mem, "Dedicated system memory", MegaBytes(a.dedicatedSystem));
    Add(mem, "Shared system memory", MegaBytes(a.sharedSystem));
    if (dev != nullptr) {
        D3D12_FEATURE_DATA_ARCHITECTURE1 arch{};
        if (Query(dev, D3D12_FEATURE_ARCHITECTURE1, arch)) {
            Add(mem, "Unified memory (UMA)", YesNo(arch.UMA));
        }
    }
    Add(mem, "Resizable BAR (GPU upload heaps)",
        c.has16 ? (c.o16.GPUUploadHeapSupported ? "Enabled" : "Disabled") : kNotReported);
    page.sections.push_back(std::move(mem));

    const PnpInfo pnp = QueryPnp(a);
    Section drv{"Driver", {}};
    Add(drv, "Driver version", a.umdVersion != 0 ? DriverVersionString(a.umdVersion)
                               : pnp.driverVersion.empty() ? kNotReported
                                                           : pnp.driverVersion);
    if (a.vendorId == 0x10DE && a.umdVersion != 0) {
        Add(drv, "NVIDIA driver", NvidiaVersionFromUmd(a.umdVersion));
    }
    Add(drv, "Driver date", pnp.driverDate.empty() ? kNotReported : pnp.driverDate);
    if (!pnp.provider.empty()) {
        Add(drv, "Driver provider", pnp.provider);
    }
    Add(drv, "Hardware-accelerated GPU scheduling", HagsSetting());
    page.sections.push_back(std::move(drv));

    Section bus{"Bus", {}};
    if (pnp.found && pnp.curSpeed != 0) {
        Add(bus, "Bus interface (current)",
            PcieGenName(pnp.curSpeed) + " x" + std::to_string(pnp.curWidth));
        Add(bus, "Bus interface (maximum)",
            PcieGenName(pnp.maxSpeed) + " x" + std::to_string(pnp.maxWidth));
    } else {
        Add(bus, "Bus interface", a.software ? "None (software)" : kNotReported);
    }
    if (!pnp.location.empty()) {
        Add(bus, "Location", pnp.location);
    }
    page.sections.push_back(std::move(bus));

    Section dx{"DirectX", {}};
    Add(dx, "DirectX support", dev != nullptr ? DirectXSupport(c.featureLevel) : "Not supported");
    Add(dx, "Shader model", ShaderModelName(c.shaderModel));
    Add(dx, "Raytracing", c.has5 ? TierName(c.o5.RaytracingTier, TierStyle::Decimal) : kNotReported);
    Add(dx, "Mesh shaders", c.has7 ? TierName(c.o7.MeshShaderTier, TierStyle::Decimal) : kNotReported);
    Add(dx, "Variable rate shading",
        c.has6 ? TierName(c.o6.VariableShadingRateTier, TierStyle::Plain) : kNotReported);
    Add(dx, "Sampler feedback",
        c.has7 ? TierName(c.o7.SamplerFeedbackTier, TierStyle::Hundredths) : kNotReported);
    Add(dx, "Work graphs",
        c.has21 ? TierName(c.o21.WorkGraphsTier, TierStyle::Decimal) : kNotReported);
    if (dev != nullptr) {
        D3D12_FEATURE_DATA_LINEAR_ALGEBRA_SUPPORT la{};
        Add(dx, "LinAlg matrix (neural rendering)",
            Query(dev, D3D12_FEATURE_LINEAR_ALGEBRA_SUPPORT, la)
                ? TierName(la.LinearAlgebraTier, TierStyle::Hex)
                : "Not supported");
    }
    page.sections.push_back(std::move(dx));

    // NVIDIA extras through NVML (ships with the NVIDIA driver).
    if (a.vendorId == 0x10DE) {
        NvmlStatic nv;
        if (Nvml::Instance().ReadStatic(a, nv)) {
            Section n{"NVIDIA (NVML)", {}};
            if (!nv.architecture.empty()) {
                Add(n, "Architecture", nv.architecture);
            }
            if (!nv.vbios.empty()) {
                Add(n, "BIOS version", nv.vbios);
            }
            if (nv.ccMajor > 0) {
                Add(n, "CUDA compute capability",
                    std::to_string(nv.ccMajor) + "." + std::to_string(nv.ccMinor));
            }
            if (nv.cores > 0) {
                Add(n, "CUDA cores", WithThousands(nv.cores));
            }
            if (nv.busWidth > 0) {
                Add(n, "Memory bus width", std::to_string(nv.busWidth) + " bit");
            }
            if (nv.maxGraphicsClock > 0) {
                Add(n, "Max GPU clock", std::to_string(nv.maxGraphicsClock) + " MHz");
            }
            if (nv.maxMemoryClock > 0) {
                Add(n, "Max memory clock", std::to_string(nv.maxMemoryClock) + " MHz");
            }
            if (nv.powerLimitW > 0) {
                Add(n, "Power limit", Fixed(nv.powerLimitW, 0, "W"));
            }
            if (nv.defaultPowerLimitW > 0) {
                Add(n, "Default power limit", Fixed(nv.defaultPowerLimitW, 0, "W"));
            }
            if (nv.slowdownTemp > 0) {
                Add(n, "Slowdown temperature", std::to_string(nv.slowdownTemp) + " \xC2\xB0" "C");
            }
            if (nv.maxPcieGen > 0) {
                Add(n, "PCIe (NVML max)", "Gen " + std::to_string(nv.maxPcieGen) + " x" +
                                              std::to_string(nv.maxPcieWidth));
            }
            page.sections.push_back(std::move(n));
        }
    }
    return page;
}

std::string OutputTechnology(DISPLAYCONFIG_VIDEO_OUTPUT_TECHNOLOGY t) {
    switch (t) {
    case DISPLAYCONFIG_OUTPUT_TECHNOLOGY_HDMI: return "HDMI";
    case DISPLAYCONFIG_OUTPUT_TECHNOLOGY_DISPLAYPORT_EXTERNAL: return "DisplayPort";
    case DISPLAYCONFIG_OUTPUT_TECHNOLOGY_DISPLAYPORT_EMBEDDED: return "DisplayPort (embedded)";
    case DISPLAYCONFIG_OUTPUT_TECHNOLOGY_DVI: return "DVI";
    case DISPLAYCONFIG_OUTPUT_TECHNOLOGY_HD15: return "VGA";
    case DISPLAYCONFIG_OUTPUT_TECHNOLOGY_INTERNAL: return "Internal";
    case DISPLAYCONFIG_OUTPUT_TECHNOLOGY_UDI_EXTERNAL: return "UDI";
    case DISPLAYCONFIG_OUTPUT_TECHNOLOGY_MIRACAST: return "Miracast";
    case DISPLAYCONFIG_OUTPUT_TECHNOLOGY_OTHER: return "Other";
    default: return "Unknown";
    }
}

// Monitor friendly name + connector for a GDI device name such as \\.\DISPLAY1.
std::pair<std::string, std::string> MonitorNameAndConnector(const wchar_t* gdiName) {
    UINT32 pathCount = 0;
    UINT32 modeCount = 0;
    if (GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &pathCount, &modeCount) !=
        ERROR_SUCCESS) {
        return {};
    }
    std::vector<DISPLAYCONFIG_PATH_INFO> paths(pathCount);
    std::vector<DISPLAYCONFIG_MODE_INFO> modes(modeCount);
    if (QueryDisplayConfig(QDC_ONLY_ACTIVE_PATHS, &pathCount, paths.data(), &modeCount,
                           modes.data(), nullptr) != ERROR_SUCCESS) {
        return {};
    }
    for (UINT32 i = 0; i < pathCount; ++i) {
        DISPLAYCONFIG_SOURCE_DEVICE_NAME src{};
        src.header.type = DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME;
        src.header.size = sizeof src;
        src.header.adapterId = paths[i].sourceInfo.adapterId;
        src.header.id = paths[i].sourceInfo.id;
        if (DisplayConfigGetDeviceInfo(&src.header) != ERROR_SUCCESS ||
            wcscmp(src.viewGdiDeviceName, gdiName) != 0) {
            continue;
        }
        DISPLAYCONFIG_TARGET_DEVICE_NAME tgt{};
        tgt.header.type = DISPLAYCONFIG_DEVICE_INFO_GET_TARGET_NAME;
        tgt.header.size = sizeof tgt;
        tgt.header.adapterId = paths[i].targetInfo.adapterId;
        tgt.header.id = paths[i].targetInfo.id;
        if (DisplayConfigGetDeviceInfo(&tgt.header) != ERROR_SUCCESS) {
            continue;
        }
        std::string name = Narrow(tgt.monitorFriendlyDeviceName);
        return {name.empty() ? "Generic monitor" : name, OutputTechnology(tgt.outputTechnology)};
    }
    return {};
}

Page DisplaysPage(const AdapterInfo& a) {
    Page page{"Displays", {}};
    ComPtr<IDXGIOutput> out;
    for (UINT i = 0; a.adapter->EnumOutputs(i, out.Put()) != DXGI_ERROR_NOT_FOUND; ++i) {
        ComPtr<IDXGIOutput6> out6 = out.As<IDXGIOutput6>(IID_IDXGIOutput6);
        DXGI_OUTPUT_DESC1 d{};
        if (!out6 || FAILED(out6->GetDesc1(&d))) {
            continue;
        }
        const auto [monitor, connector] = MonitorNameAndConnector(d.DeviceName);
        Section s{"Display " + std::to_string(i + 1) +
                      (monitor.empty() ? std::string() : " - " + monitor),
                  {}};
        Add(s, "Output", Narrow(d.DeviceName));
        if (!connector.empty()) {
            Add(s, "Connection", connector);
        }
        DEVMODEW mode{};
        mode.dmSize = sizeof mode;
        if (EnumDisplaySettingsW(d.DeviceName, ENUM_CURRENT_SETTINGS, &mode)) {
            Add(s, "Resolution", std::to_string(mode.dmPelsWidth) + " x " +
                                     std::to_string(mode.dmPelsHeight));
            Add(s, "Refresh rate", std::to_string(mode.dmDisplayFrequency) + " Hz");
        }
        Add(s, "Bits per color", std::to_string(d.BitsPerColor));
        const bool hdr = d.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
        Add(s, "HDR", hdr ? "On" : "Off");
        Add(s, "Color space", hdr ? "HDR10 (BT.2020 PQ)"
                              : d.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709
                                  ? "sRGB (BT.709)"
                                  : "Other (" + std::to_string(static_cast<int>(d.ColorSpace)) + ")");
        if (d.MaxLuminance > 0.0f) {
            Add(s, "Max luminance", Fixed(d.MaxLuminance, 0, "nits"));
            Add(s, "Max full-frame luminance", Fixed(d.MaxFullFrameLuminance, 0, "nits"));
            Add(s, "Min luminance", Fixed(d.MinLuminance, 4, "nits"));
        }
        Add(s, "Attached to desktop", YesNo(d.AttachedToDesktop != FALSE));
        page.sections.push_back(std::move(s));
    }
    Section sys{"System", {}};
    ComPtr<IDXGIFactory5> f5;
    BOOL tearing = FALSE;
    if (SUCCEEDED(CreateDXGIFactory1(IID_IDXGIFactory5, f5.PutVoid()))) {
        f5->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &tearing, sizeof tearing);
    }
    Add(sys, "Variable refresh rate (tearing) support", YesNo(tearing != FALSE));
    if (page.sections.empty()) {
        Add(sys, "Connected displays", "None on this adapter");
    }
    page.sections.push_back(std::move(sys));
    return page;
}

Page DirectX12Page(ID3D12Device* dev, const DeviceCaps& c) {
    Page page{"DirectX 12", {}};
    const auto nr = [](bool ok, const std::string& v) { return ok ? v : std::string(kNotReported); };

    Section gen{"General", {}};
    Add(gen, "Feature level", FeatureLevelName(c.featureLevel));
    Add(gen, "Shader model", ShaderModelName(c.shaderModel));
    Add(gen, "Root signature", RootSignatureVersion(dev));
    Add(gen, "D3D12 runtime", LoadedRuntimeDescription());
    page.sections.push_back(std::move(gen));

    {
        Section s{"Architecture", {}};
        D3D12_FEATURE_DATA_ARCHITECTURE1 a{};
        const bool ok = Query(dev, D3D12_FEATURE_ARCHITECTURE1, a);
        Add(s, "Tile-based renderer", nr(ok, YesNo(a.TileBasedRenderer)));
        Add(s, "UMA", nr(ok, YesNo(a.UMA)));
        Add(s, "Cache-coherent UMA", nr(ok, YesNo(a.CacheCoherentUMA)));
        Add(s, "Isolated MMU", nr(ok, YesNo(a.IsolatedMMU)));
        D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT va{};
        const bool okVa = Query(dev, D3D12_FEATURE_GPU_VIRTUAL_ADDRESS_SUPPORT, va);
        Add(s, "Max virtual address bits / resource",
            nr(okVa, std::to_string(va.MaxGPUVirtualAddressBitsPerResource)));
        Add(s, "Max virtual address bits / process",
            nr(okVa, std::to_string(va.MaxGPUVirtualAddressBitsPerProcess)));
        page.sections.push_back(std::move(s));
    }
    {
        Section s{"Raytracing", {}};
        Add(s, "DirectX Raytracing (DXR)",
            nr(c.has5, TierName(c.o5.RaytracingTier, TierStyle::Decimal)));
        D3D12_FEATURE_DATA_D3D12_OPTIONS22 o22{};
        const bool ok22 = Query(dev, D3D12_FEATURE_D3D12_OPTIONS22, o22);
        Add(s, "Shader execution reordering (reorders)",
            nr(ok22, YesNo(o22.ShaderExecutionReorderingActuallyReorders)));
        page.sections.push_back(std::move(s));
    }
    {
        Section s{"Mesh and amplification shaders", {}};
        Add(s, "Mesh shaders", nr(c.has7, TierName(c.o7.MeshShaderTier, TierStyle::Decimal)));
        Add(s, "Pipeline statistics", nr(c.has9, YesNo(c.o9.MeshShaderPipelineStatsSupported)));
        Add(s, "Full-range render target array index",
            nr(c.has9, YesNo(c.o9.MeshShaderSupportsFullRangeRenderTargetArrayIndex)));
        Add(s, "Derivatives in mesh/amplification",
            nr(c.has9, YesNo(c.o9.DerivativesInMeshAndAmplificationShadersSupported)));
        D3D12_FEATURE_DATA_D3D12_OPTIONS10 o10{};
        const bool ok10 = Query(dev, D3D12_FEATURE_D3D12_OPTIONS10, o10);
        Add(s, "Per-primitive shading rate",
            nr(ok10, YesNo(o10.MeshShaderPerPrimitiveShadingRateSupported)));
        page.sections.push_back(std::move(s));
    }
    {
        Section s{"Variable rate shading", {}};
        Add(s, "Tier", nr(c.has6, TierName(c.o6.VariableShadingRateTier, TierStyle::Plain)));
        Add(s, "Additional shading rates", nr(c.has6, YesNo(c.o6.AdditionalShadingRatesSupported)));
        Add(s, "Per-primitive with viewport indexing",
            nr(c.has6, YesNo(c.o6.PerPrimitiveShadingRateSupportedWithViewportIndexing)));
        Add(s, "Shading rate image tile size",
            nr(c.has6 && c.o6.ShadingRateImageTileSize > 0,
               std::to_string(c.o6.ShadingRateImageTileSize) + "x" +
                   std::to_string(c.o6.ShadingRateImageTileSize)));
        D3D12_FEATURE_DATA_D3D12_OPTIONS10 o10{};
        const bool ok10 = Query(dev, D3D12_FEATURE_D3D12_OPTIONS10, o10);
        Add(s, "Sum combiner", nr(ok10, YesNo(o10.VariableRateShadingSumCombinerSupported)));
        page.sections.push_back(std::move(s));
    }
    {
        Section s{"Work graphs and indirect execution", {}};
        Add(s, "Work graphs", nr(c.has21, TierName(c.o21.WorkGraphsTier, TierStyle::Decimal)));
        Add(s, "Execute indirect", nr(c.has21, TierName(c.o21.ExecuteIndirectTier, TierStyle::Decimal)));
        Add(s, "Extended command info", nr(c.has21, YesNo(c.o21.ExtendedCommandInfoSupported)));
        Add(s, "SampleCmp with gradient and bias",
            nr(c.has21, YesNo(c.o21.SampleCmpGradientAndBiasSupported)));
        page.sections.push_back(std::move(s));
    }
    {
        Section s{"Shader operations", {}};
        Add(s, "Double-precision float ops", nr(c.has0, YesNo(c.o0.DoublePrecisionFloatShaderOps)));
        Add(s, "Minimum precision", nr(c.has0, MinPrecision(c.o0.MinPrecisionSupport)));
        D3D12_FEATURE_DATA_D3D12_OPTIONS4 o4{};
        const bool ok4 = Query(dev, D3D12_FEATURE_D3D12_OPTIONS4, o4);
        Add(s, "Native 16-bit shader ops", nr(ok4, YesNo(o4.Native16BitShaderOpsSupported)));
        Add(s, "Int64 shader ops", nr(c.has1, YesNo(c.o1.Int64ShaderOps)));
        Add(s, "Wave ops", nr(c.has1, YesNo(c.o1.WaveOps)));
        Add(s, "Wave lane count", nr(c.has1, std::to_string(c.o1.WaveLaneCountMin) + " to " +
                                                std::to_string(c.o1.WaveLaneCountMax)));
        Add(s, "Total lane count", nr(c.has1, WithThousands(c.o1.TotalLaneCount)));
        Add(s, "Wave matrix multiply (Wave MMA)",
            nr(c.has9, TierName(c.o9.WaveMMATier, TierStyle::Decimal)));
        Add(s, "64-bit atomics on typed resources",
            nr(c.has9, YesNo(c.o9.AtomicInt64OnTypedResourceSupported)));
        Add(s, "64-bit atomics on groupshared",
            nr(c.has9, YesNo(c.o9.AtomicInt64OnGroupSharedSupported)));
        D3D12_FEATURE_DATA_D3D12_OPTIONS11 o11{};
        Add(s, "64-bit atomics on descriptor heap resources",
            nr(Query(dev, D3D12_FEATURE_D3D12_OPTIONS11, o11),
               YesNo(o11.AtomicInt64OnDescriptorHeapResourceSupported)));
        D3D12_FEATURE_DATA_D3D12_OPTIONS3 o3{};
        const bool ok3 = Query(dev, D3D12_FEATURE_D3D12_OPTIONS3, o3);
        Add(s, "Barycentrics", nr(ok3, YesNo(o3.BarycentricsSupported)));
        Add(s, "Expanded compute resource states", nr(c.has1, YesNo(c.o1.ExpandedComputeResourceStates)));
        D3D12_FEATURE_DATA_D3D12_OPTIONS14 o14{};
        Add(s, "Advanced texture ops", nr(Query(dev, D3D12_FEATURE_D3D12_OPTIONS14, o14),
                                          YesNo(o14.AdvancedTextureOpsSupported)));
        Add(s, "Writeable MSAA textures", nr(Query(dev, D3D12_FEATURE_D3D12_OPTIONS14, o14),
                                             YesNo(o14.WriteableMSAATexturesSupported)));
        page.sections.push_back(std::move(s));
    }
    {
        Section s{"Resource binding and heaps", {}};
        Add(s, "Resource binding", nr(c.has0, TierName(c.o0.ResourceBindingTier, TierStyle::PlainFromOne)));
        Add(s, "Resource heap", nr(c.has0, TierName(c.o0.ResourceHeapTier, TierStyle::PlainFromOne)));
        Add(s, "Tiled resources", nr(c.has0, TierName(c.o0.TiledResourcesTier, TierStyle::Plain)));
        D3D12_FEATURE_DATA_D3D12_OPTIONS4 o4{};
        const bool ok4 = Query(dev, D3D12_FEATURE_D3D12_OPTIONS4, o4);
        Add(s, "Shared resource compatibility",
            nr(ok4, TierName(o4.SharedResourceCompatibilityTier, TierStyle::ZeroIsTier0)));
        Add(s, "64KB-aligned MSAA textures", nr(ok4, YesNo(o4.MSAA64KBAlignedTextureSupported)));
        Add(s, "Typed UAV additional formats", nr(c.has0, YesNo(c.o0.TypedUAVLoadAdditionalFormats)));
        Add(s, "Standard swizzle 64KB", nr(c.has0, YesNo(c.o0.StandardSwizzle64KBSupported)));
        Add(s, "SRV-only tiled resources tier 3", nr(c.has5, YesNo(c.o5.SRVOnlyTiledResourceTier3)));
        Add(s, "Cross-node sharing", nr(c.has0, CrossNodeTier(c.o0.CrossNodeSharingTier)));
        Add(s, "Cross-adapter row-major textures",
            nr(c.has0, YesNo(c.o0.CrossAdapterRowMajorTextureSupported)));
        Add(s, "GPU upload heaps (ReBAR)", nr(c.has16, YesNo(c.o16.GPUUploadHeapSupported)));
        D3D12_FEATURE_DATA_EXISTING_HEAPS eh{};
        Add(s, "Existing heaps", nr(Query(dev, D3D12_FEATURE_EXISTING_HEAPS, eh), YesNo(eh.Supported)));
        D3D12_FEATURE_DATA_D3D12_OPTIONS19 o19{};
        const bool ok19 = Query(dev, D3D12_FEATURE_D3D12_OPTIONS19, o19);
        Add(s, "Max view descriptor heap size",
            nr(ok19, WithThousands(o19.MaxViewDescriptorHeapSize)));
        Add(s, "Max sampler descriptor heap size",
            nr(ok19, WithThousands(o19.MaxSamplerDescriptorHeapSize)));
        D3D12_FEATURE_DATA_TIGHT_ALIGNMENT ta{};
        Add(s, "Tight alignment", nr(Query(dev, D3D12_FEATURE_D3D12_TIGHT_ALIGNMENT, ta),
                                     TierName(ta.SupportTier, TierStyle::Plain)));
        page.sections.push_back(std::move(s));
    }
    {
        Section s{"Rasterization and output merger", {}};
        Add(s, "Conservative rasterization",
            nr(c.has0, TierName(c.o0.ConservativeRasterizationTier, TierStyle::Plain)));
        Add(s, "Rasterizer ordered views", nr(c.has0, YesNo(c.o0.ROVsSupported)));
        Add(s, "Output merger logic ops", nr(c.has0, YesNo(c.o0.OutputMergerLogicOp)));
        Add(s, "PS-specified stencil ref", nr(c.has0, YesNo(c.o0.PSSpecifiedStencilRefSupported)));
        Add(s, "VP/RT array index without GS",
            nr(c.has0, YesNo(c.o0.VPAndRTArrayIndexFromAnyShaderFeedingRasterizerSupportedWithoutGSEmulation)));
        D3D12_FEATURE_DATA_D3D12_OPTIONS2 o2{};
        const bool ok2 = Query(dev, D3D12_FEATURE_D3D12_OPTIONS2, o2);
        Add(s, "Depth bounds test", nr(ok2, YesNo(o2.DepthBoundsTestSupported)));
        Add(s, "Programmable sample positions",
            nr(ok2, TierName(o2.ProgrammableSamplePositionsTier, TierStyle::Plain)));
        D3D12_FEATURE_DATA_D3D12_OPTIONS3 o3{};
        const bool ok3 = Query(dev, D3D12_FEATURE_D3D12_OPTIONS3, o3);
        Add(s, "View instancing", nr(ok3, TierName(o3.ViewInstancingTier, TierStyle::Plain)));
        Add(s, "Render passes", nr(c.has5, TierName(c.o5.RenderPassesTier, TierStyle::ZeroIsTier0)));
        Add(s, "Sampler feedback", nr(c.has7, TierName(c.o7.SamplerFeedbackTier, TierStyle::Hundredths)));
        D3D12_FEATURE_DATA_D3D12_OPTIONS15 o15{};
        const bool ok15 = Query(dev, D3D12_FEATURE_D3D12_OPTIONS15, o15);
        Add(s, "Triangle fans", nr(ok15, YesNo(o15.TriangleFanSupported)));
        Add(s, "Dynamic index buffer strip cut", nr(ok15, YesNo(o15.DynamicIndexBufferStripCutSupported)));
        Add(s, "Dynamic depth bias", nr(c.has16, YesNo(c.o16.DynamicDepthBiasSupported)));
        D3D12_FEATURE_DATA_D3D12_OPTIONS13 o13{};
        const bool ok13 = Query(dev, D3D12_FEATURE_D3D12_OPTIONS13, o13);
        Add(s, "Alpha blend factor", nr(ok13, YesNo(o13.AlphaBlendFactorSupported)));
        Add(s, "Inverted viewport height flips Y", nr(ok13, YesNo(o13.InvertedViewportHeightFlipsYSupported)));
        D3D12_FEATURE_DATA_D3D12_OPTIONS19 o19{};
        const bool ok19 = Query(dev, D3D12_FEATURE_D3D12_OPTIONS19, o19);
        Add(s, "Narrow quadrilateral lines", nr(ok19, YesNo(o19.NarrowQuadrilateralLinesSupported)));
        Add(s, "Rasterizer desc 2", nr(ok19, YesNo(o19.RasterizerDesc2Supported)));
        page.sections.push_back(std::move(s));
    }
    {
        Section s{"Barriers, copies and scheduling", {}};
        D3D12_FEATURE_DATA_D3D12_OPTIONS12 o12{};
        const bool ok12 = Query(dev, D3D12_FEATURE_D3D12_OPTIONS12, o12);
        Add(s, "Enhanced barriers", nr(ok12, YesNo(o12.EnhancedBarriersSupported)));
        Add(s, "Relaxed format casting", nr(ok12, YesNo(o12.RelaxedFormatCastingSupported)));
        D3D12_FEATURE_DATA_D3D12_OPTIONS3 o3{};
        const bool ok3 = Query(dev, D3D12_FEATURE_D3D12_OPTIONS3, o3);
        Add(s, "Copy queue timestamps", nr(ok3, YesNo(o3.CopyQueueTimestampQueriesSupported)));
        Add(s, "Casting fully typed formats", nr(ok3, YesNo(o3.CastingFullyTypedFormatSupported)));
        D3D12_FEATURE_DATA_D3D12_OPTIONS13 o13{};
        const bool ok13 = Query(dev, D3D12_FEATURE_D3D12_OPTIONS13, o13);
        Add(s, "Unrestricted buffer/texture copy pitch",
            nr(ok13, YesNo(o13.UnrestrictedBufferTextureCopyPitchSupported)));
        Add(s, "Texture copy between dimensions", nr(ok13, YesNo(o13.TextureCopyBetweenDimensionsSupported)));
        D3D12_FEATURE_DATA_HARDWARE_COPY hc{};
        Add(s, "Hardware copy", nr(Query(dev, D3D12_FEATURE_HARDWARE_COPY, hc), YesNo(hc.Supported)));
        Add(s, "Background processing", nr(c.has6, YesNo(c.o6.BackgroundProcessingSupported)));
        D3D12_FEATURE_DATA_FENCE_BARRIERS fb{};
        fb.CommandListType = D3D12_COMMAND_LIST_TYPE_DIRECT;
        Add(s, "Fence barriers", nr(Query(dev, D3D12_FEATURE_FENCE_BARRIERS, fb),
                                    TierName(fb.FenceBarriersTier, TierStyle::Plain)));
        D3D12_FEATURE_DATA_ASYNC_COMMANDS ac{};
        const bool okAc = Query(dev, D3D12_FEATURE_ASYNC_COMMANDS, ac);
        Add(s, "Batched async command lists",
            nr(okAc, ac.Impl == D3D12_ASYNC_COMMANDS_IMPL_NATIVE     ? "Native"
                     : ac.Impl == D3D12_ASYNC_COMMANDS_IMPL_FALLBACK ? "Fallback"
                                                                     : "Not supported"));
        D3D12_FEATURE_DATA_HARDWARE_SCHEDULING_QUEUE_GROUPINGS qg{};
        Add(s, "Compute queues per 3D queue",
            nr(Query(dev, D3D12_FEATURE_HARDWARE_SCHEDULING_QUEUE_GROUPINGS, qg),
               std::to_string(qg.ComputeQueuesPer3DQueue)));
        D3D12_FEATURE_DATA_PREDICATION pr{};
        Add(s, "Predication", nr(Query(dev, D3D12_FEATURE_PREDICATION, pr), YesNo(pr.Supported)));
        page.sections.push_back(std::move(s));
    }
    {
        Section s{"Shader cache and pipelines", {}};
        D3D12_FEATURE_DATA_SHADER_CACHE sc{};
        Add(s, "Shader cache", nr(Query(dev, D3D12_FEATURE_SHADER_CACHE, sc),
                                  ShaderCacheFlags(static_cast<unsigned>(sc.SupportFlags))));
        D3D12_FEATURE_DATA_PARTIAL_GRAPHICS_PROGRAMS pg{};
        Add(s, "Partial graphics programs",
            nr(Query(dev, D3D12_FEATURE_PARTIAL_GRAPHICS_PROGRAMS, pg),
               TierName(pg.PartialGraphicsProgramsTier, TierStyle::Decimal)));
        D3D12_FEATURE_DATA_EXPLICIT_PSDBS ep{};
        Add(s, "Explicit precompiled shader databases",
            nr(Query(dev, D3D12_FEATURE_EXPLICIT_PSDBS, ep), YesNo(ep.ExplicitPsdbsSupported)));
        D3D12_FEATURE_DATA_APPLICATION_SPECIFIC_DRIVER_STATE ad{};
        Add(s, "Application-specific driver state",
            nr(Query(dev, D3D12_FEATURE_APPLICATION_SPECIFIC_DRIVER_STATE, ad), YesNo(ad.Supported)));
        D3D12_FEATURE_DATA_SERIALIZATION ser{};
        Add(s, "Heap serialization", nr(Query(dev, D3D12_FEATURE_SERIALIZATION, ser),
                                        ser.HeapSerializationTier == D3D12_HEAP_SERIALIZATION_TIER_10
                                            ? "Tier 10"
                                            : "Tier 0"));
        page.sections.push_back(std::move(s));
    }
    {
        Section s{"Debugging and diagnostics", {}};
        D3D12_FEATURE_DATA_DUMP_FILE df{};
        const bool okDf = Query(dev, D3D12_FEATURE_DUMP_FILE, df);
        Add(s, "DirectX dump files (OS)", nr(okDf, YesNo(df.SupportedByOS)));
        Add(s, "DirectX dump files (driver)", nr(okDf, TierName(df.DumpFileDriverTier, TierStyle::Plain)));
        D3D12_FEATURE_DATA_USER_DEFINED_ANNOTATION ua{};
        Add(s, "User-defined annotations",
            nr(Query(dev, D3D12_FEATURE_USER_DEFINED_ANNOTATION, ua), YesNo(ua.Supported)));
        D3D12_FEATURE_DATA_DEBUG_BREAK db{};
        Add(s, "DebugBreak() in shaders",
            nr(Query(dev, D3D12_FEATURE_DEBUG_BREAK, db), YesNo(db.HaltSupported)));
        page.sections.push_back(std::move(s));
    }
    return page;
}

Page ShaderModelPage(ID3D12Device* dev, const DeviceCaps& c) {
    Page page{"Shader Model", {}};
    const unsigned sm = c.shaderModel;

    Section top{"Shader model", {}};
    Add(top, "Highest shader model", ShaderModelName(sm));
    Add(top, "Supported range", sm >= 0x60 ? "6.0 - " + ShaderModelName(sm) : "Below 6.0");
    Add(top, "D3D12 runtime", LoadedRuntimeDescription());
    page.sections.push_back(std::move(top));

    Section byVersion{"Shader model versions", {}};
    struct Milestone {
        unsigned value;
        const char* what;
    };
    static constexpr std::array<Milestone, 11> kMilestones = {{
        {0x60, "Wave intrinsics, 64-bit integers"},
        {0x61, "SV_ViewID, barycentrics"},
        {0x62, "16-bit types, denorm mode"},
        {0x63, "DirectX Raytracing 1.0"},
        {0x64, "Packed dot products, VRS, library subobjects"},
        {0x65, "DXR 1.1 inline raytracing, mesh shaders, sampler feedback"},
        {0x66, "64-bit atomics, dynamic resources, wave size"},
        {0x67, "Advanced texture ops, writable MSAA, quad any/all"},
        {0x68, "Work graphs, extended command info, wave size range"},
        {0x69, "Shader execution reordering, long vectors, opacity micromaps"},
        {0x6a, "LinAlg matrix, group wave index, variable groupshared"},
    }};
    for (const Milestone& m : kMilestones) {
        Add(byVersion, "Shader Model " + ShaderModelName(m.value),
            std::string(sm >= m.value ? "Supported - " : "No - ") + m.what);
    }
    if (sm > 0x6a) {
        Add(byVersion, "Shader Model " + ShaderModelName(sm), "Supported (newer than ShaderScope)");
    }
    page.sections.push_back(std::move(byVersion));

    Section s610{"Shader Model 6.10 features", {}};
    D3D12_FEATURE_DATA_LINEAR_ALGEBRA_SUPPORT la{};
    Add(s610, "LinAlg matrix (neural rendering)",
        Query(dev, D3D12_FEATURE_LINEAR_ALGEBRA_SUPPORT, la)
            ? TierName(la.LinearAlgebraTier, TierStyle::Hex)
            : "Not supported");
    Add(s610, "Group wave index", YesNo(sm >= 0x6a));
    D3D12_FEATURE_DATA_VARIABLE_GROUPSHARED_LIMITS gs{};
    if (Query(dev, D3D12_FEATURE_VARIABLE_GROUPSHARED_LIMITS, gs)) {
        Add(s610, "Max groupshared memory (compute)", Bytes(gs.MaxGroupSharedMemoryPerGroupCS));
        Add(s610, "Max groupshared memory (amplification)", Bytes(gs.MaxGroupSharedMemoryPerGroupAS));
        Add(s610, "Max groupshared memory (mesh)", Bytes(gs.MaxGroupSharedMemoryPerGroupMS));
    } else {
        Add(s610, "Variable groupshared memory", "Not supported (fixed 32 KB)");
    }
    const bool rt = c.has5 && c.o5.RaytracingTier != D3D12_RAYTRACING_TIER_NOT_SUPPORTED;
    Add(s610, "Triangle object positions / cluster ID", YesNo(sm >= 0x6a && rt));
    D3D12_FEATURE_DATA_DEBUG_BREAK db{};
    Add(s610, "DebugBreak()", YesNo(Query(dev, D3D12_FEATURE_DEBUG_BREAK, db) && db.HaltSupported));
    D3D12_FEATURE_DATA_UAV_OF_DEPTH_STENCIL uav{};
    Add(s610, "UAVs of depth/stencil (Agility 1.621)",
        YesNo(Query(dev, D3D12_FEATURE_UAV_OF_DEPTH_STENCIL, uav) && uav.UAVOfDepthStencilSupported));
    page.sections.push_back(std::move(s610));
    return page;
}

// --- Video ----------------------------------------------------------------------------
struct ProfileName {
    GUID guid;
    const char* name;
};

const std::array<ProfileName, 32>& DecodeProfileNames() {
    static const std::array<ProfileName, 32> kNames = {{
        {D3D12_VIDEO_DECODE_PROFILE_MPEG2, "MPEG-2"},
        {D3D12_VIDEO_DECODE_PROFILE_MPEG1_AND_MPEG2, "MPEG-1/2"},
        {D3D12_VIDEO_DECODE_PROFILE_H264, "H.264 / AVC"},
        {D3D12_VIDEO_DECODE_PROFILE_H264_STEREO_PROGRESSIVE, "H.264 stereo progressive"},
        {D3D12_VIDEO_DECODE_PROFILE_H264_STEREO, "H.264 stereo"},
        {D3D12_VIDEO_DECODE_PROFILE_H264_MULTIVIEW, "H.264 multiview"},
        {D3D12_VIDEO_DECODE_PROFILE_VC1, "VC-1"},
        {D3D12_VIDEO_DECODE_PROFILE_VC1_D2010, "VC-1 (2010)"},
        {D3D12_VIDEO_DECODE_PROFILE_MPEG4PT2_SIMPLE, "MPEG-4 Part 2 Simple"},
        {D3D12_VIDEO_DECODE_PROFILE_MPEG4PT2_ADVSIMPLE_NOGMC, "MPEG-4 Part 2 Advanced Simple"},
        {D3D12_VIDEO_DECODE_PROFILE_HEVC_MAIN, "HEVC / H.265 Main"},
        {D3D12_VIDEO_DECODE_PROFILE_HEVC_MAIN10, "HEVC Main 10"},
        {D3D12_VIDEO_DECODE_PROFILE_HEVC_MONOCHROME, "HEVC Monochrome"},
        {D3D12_VIDEO_DECODE_PROFILE_HEVC_MONOCHROME10, "HEVC Monochrome 10"},
        {D3D12_VIDEO_DECODE_PROFILE_HEVC_MAIN12, "HEVC Main 12"},
        {D3D12_VIDEO_DECODE_PROFILE_HEVC_MAIN10_422, "HEVC Main 10 4:2:2"},
        {D3D12_VIDEO_DECODE_PROFILE_HEVC_MAIN12_422, "HEVC Main 12 4:2:2"},
        {D3D12_VIDEO_DECODE_PROFILE_HEVC_MAIN_444, "HEVC Main 4:4:4"},
        {D3D12_VIDEO_DECODE_PROFILE_HEVC_MAIN10_EXT, "HEVC Main 10 Ext"},
        {D3D12_VIDEO_DECODE_PROFILE_HEVC_MAIN10_444, "HEVC Main 10 4:4:4"},
        {D3D12_VIDEO_DECODE_PROFILE_HEVC_MAIN12_444, "HEVC Main 12 4:4:4"},
        {D3D12_VIDEO_DECODE_PROFILE_HEVC_MAIN16, "HEVC Main 16"},
        {D3D12_VIDEO_DECODE_PROFILE_VP9, "VP9 Profile 0"},
        {D3D12_VIDEO_DECODE_PROFILE_VP9_10BIT_PROFILE2, "VP9 Profile 2 (10-bit)"},
        {D3D12_VIDEO_DECODE_PROFILE_VP8, "VP8"},
        {D3D12_VIDEO_DECODE_PROFILE_AV1_PROFILE0, "AV1 Main (Profile 0)"},
        {D3D12_VIDEO_DECODE_PROFILE_AV1_PROFILE1, "AV1 High (Profile 1)"},
        {D3D12_VIDEO_DECODE_PROFILE_AV1_PROFILE2, "AV1 Professional (Profile 2)"},
        {D3D12_VIDEO_DECODE_PROFILE_AV1_12BIT_PROFILE2, "AV1 Profile 2 12-bit"},
        {D3D12_VIDEO_DECODE_PROFILE_AV1_12BIT_PROFILE2_420, "AV1 Profile 2 12-bit 4:2:0"},
        {D3D12_VIDEO_DECODE_PROFILE_MJPEG_VLD_420, "Motion JPEG 4:2:0"},
        {D3D12_VIDEO_DECODE_PROFILE_JPEG_VLD_420, "JPEG 4:2:0"},
    }};
    return kNames;
}

std::string DecodeProfileName(const GUID& g) {
    for (const ProfileName& p : DecodeProfileNames()) {
        if (IsEqualGUID(p.guid, g)) {
            return p.name;
        }
    }
    char buf[64];
    std::snprintf(buf, sizeof buf, "Profile {%08lX-%04X-%04X}", static_cast<unsigned long>(g.Data1),
                  g.Data2, g.Data3);
    return buf;
}

std::string MaxDecodeResolution(ID3D12VideoDevice* video, const GUID& profile) {
    D3D12_VIDEO_DECODE_CONFIGURATION cfg{profile, D3D12_BITSTREAM_ENCRYPTION_TYPE_NONE,
                                         D3D12_VIDEO_FRAME_CODED_INTERLACE_TYPE_NONE};
    D3D12_FEATURE_DATA_VIDEO_DECODE_FORMAT_COUNT fc{};
    fc.Configuration = cfg;
    if (FAILED(video->CheckFeatureSupport(D3D12_FEATURE_VIDEO_DECODE_FORMAT_COUNT, &fc, sizeof fc)) ||
        fc.FormatCount == 0) {
        return "Supported";
    }
    std::vector<DXGI_FORMAT> formats(fc.FormatCount);
    D3D12_FEATURE_DATA_VIDEO_DECODE_FORMATS ff{};
    ff.Configuration = cfg;
    ff.FormatCount = fc.FormatCount;
    ff.pOutputFormats = formats.data();
    if (FAILED(video->CheckFeatureSupport(D3D12_FEATURE_VIDEO_DECODE_FORMATS, &ff, sizeof ff))) {
        return "Supported";
    }
    struct Res {
        UINT w, h;
        const char* label;
    };
    static constexpr std::array<Res, 5> kRes = {{
        {7680, 4320, "8K"}, {4096, 2304, "4K"}, {3840, 2160, "4K"},
        {1920, 1080, "1080p"}, {1280, 720, "720p"},
    }};
    for (const Res& r : kRes) {
        D3D12_FEATURE_DATA_VIDEO_DECODE_SUPPORT ds{};
        ds.Configuration = cfg;
        ds.Width = r.w;
        ds.Height = r.h;
        ds.DecodeFormat = formats.front();
        ds.FrameRate = {30, 1};
        if (SUCCEEDED(video->CheckFeatureSupport(D3D12_FEATURE_VIDEO_DECODE_SUPPORT, &ds, sizeof ds)) &&
            (ds.SupportFlags & D3D12_VIDEO_DECODE_SUPPORT_FLAG_SUPPORTED) != 0) {
            return std::string("Up to ") + r.label + " (" + std::to_string(r.w) + "x" +
                   std::to_string(r.h) + ")";
        }
    }
    return "Below 720p";
}

Page VideoPage(ID3D12Device* dev) {
    Page page{"Video", {}};
    ComPtr<ID3D12VideoDevice> video;
    if (dev == nullptr || FAILED(dev->QueryInterface(IID_ID3D12VideoDevice, video.PutVoid()))) {
        Section s{"Hardware video", {{"D3D12 video", "Not supported"}}};
        page.sections.push_back(std::move(s));
        return page;
    }
    Section dec{"Hardware decode (D3D12 Video)", {}};
    D3D12_FEATURE_DATA_VIDEO_DECODE_PROFILE_COUNT pc{};
    if (SUCCEEDED(video->CheckFeatureSupport(D3D12_FEATURE_VIDEO_DECODE_PROFILE_COUNT, &pc, sizeof pc)) &&
        pc.ProfileCount > 0) {
        std::vector<GUID> profiles(pc.ProfileCount);
        D3D12_FEATURE_DATA_VIDEO_DECODE_PROFILES pp{};
        pp.ProfileCount = pc.ProfileCount;
        pp.pProfiles = profiles.data();
        if (SUCCEEDED(video->CheckFeatureSupport(D3D12_FEATURE_VIDEO_DECODE_PROFILES, &pp, sizeof pp))) {
            for (const GUID& g : profiles) {
                Add(dec, DecodeProfileName(g), MaxDecodeResolution(video.Get(), g));
            }
        }
    }
    bool hasAv1 = false;
    for (const Row& r : dec.rows) {
        hasAv1 = hasAv1 || r.name.rfind("AV1", 0) == 0;
    }
    if (!hasAv1) {
        Add(dec, "AV1", "Not supported");
    }
    if (dec.rows.empty()) {
        Add(dec, "Decode profiles", "None reported");
    }
    page.sections.push_back(std::move(dec));

    Section enc{"Hardware encode (D3D12 Video)", {}};
    ComPtr<ID3D12VideoDevice3> video3 = video.As<ID3D12VideoDevice3>(IID_ID3D12VideoDevice3);
    static constexpr std::array<std::pair<D3D12_VIDEO_ENCODER_CODEC, const char*>, 3> kCodecs = {{
        {D3D12_VIDEO_ENCODER_CODEC_H264, "H.264 / AVC"},
        {D3D12_VIDEO_ENCODER_CODEC_HEVC, "HEVC / H.265"},
        {D3D12_VIDEO_ENCODER_CODEC_AV1, "AV1"},
    }};
    for (const auto& [codec, name] : kCodecs) {
        D3D12_FEATURE_DATA_VIDEO_ENCODER_CODEC ec{};
        ec.Codec = codec;
        const bool ok = video3 && SUCCEEDED(video->CheckFeatureSupport(
                                      D3D12_FEATURE_VIDEO_ENCODER_CODEC, &ec, sizeof ec));
        Add(enc, name, ok && ec.IsSupported ? "Supported" : "Not supported");
    }
    page.sections.push_back(std::move(enc));
    return page;
}

// --- DirectX 11 -------------------------------------------------------------------------
Page DirectX11Page(const AdapterInfo& a) {
    Page page{"DirectX 11", {}};
    const D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0,
                                        D3D_FEATURE_LEVEL_10_1, D3D_FEATURE_LEVEL_10_0};
    ComPtr<ID3D11Device> dev;
    D3D_FEATURE_LEVEL got{};
    const HRESULT hr = D3D11CreateDevice(a.adapter.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, levels,
                                         static_cast<UINT>(std::size(levels)), D3D11_SDK_VERSION,
                                         dev.Put(), &got, nullptr);
    if (FAILED(hr)) {
        page.sections.push_back(Section{"Direct3D 11", {{"Direct3D 11", "Not supported"}}});
        return page;
    }
    const auto q = [&](D3D11_FEATURE f, auto& data) {
        return SUCCEEDED(dev->CheckFeatureSupport(f, &data, sizeof data));
    };
    const auto nr = [](bool ok, const std::string& v) { return ok ? v : std::string(kNotReported); };

    Section gen{"General", {}};
    Add(gen, "Feature level", FeatureLevelName(static_cast<unsigned>(got)));
    D3D11_FEATURE_DATA_THREADING th{};
    const bool okTh = q(D3D11_FEATURE_THREADING, th);
    Add(gen, "Driver concurrent creates", nr(okTh, YesNo(th.DriverConcurrentCreates)));
    Add(gen, "Driver command lists", nr(okTh, YesNo(th.DriverCommandLists)));
    D3D11_FEATURE_DATA_DOUBLES dbl{};
    Add(gen, "Double-precision shaders", nr(q(D3D11_FEATURE_DOUBLES, dbl), YesNo(dbl.DoublePrecisionFloatShaderOps)));
    D3D11_FEATURE_DATA_D3D10_X_HARDWARE_OPTIONS hw10{};
    Add(gen, "Compute shaders on 10.x", nr(q(D3D11_FEATURE_D3D10_X_HARDWARE_OPTIONS, hw10),
                                         YesNo(hw10.ComputeShaders_Plus_RawAndStructuredBuffers_Via_Shader_4_x)));
    page.sections.push_back(std::move(gen));

    Section s111{"Direct3D 11.1", {}};
    D3D11_FEATURE_DATA_D3D11_OPTIONS o{};
    const bool ok = q(D3D11_FEATURE_D3D11_OPTIONS, o);
    Add(s111, "Logic ops in blend state", nr(ok, YesNo(o.OutputMergerLogicOp)));
    Add(s111, "UAV-only rendering forced sample count", nr(ok, YesNo(o.UAVOnlyRenderingForcedSampleCount)));
    Add(s111, "ClearView", nr(ok, YesNo(o.ClearView)));
    Add(s111, "Copy with overlap", nr(ok, YesNo(o.CopyWithOverlap)));
    Add(s111, "Constant buffer partial update", nr(ok, YesNo(o.ConstantBufferPartialUpdate)));
    Add(s111, "Constant buffer offsetting", nr(ok, YesNo(o.ConstantBufferOffsetting)));
    Add(s111, "SAD4 shader instructions", nr(ok, YesNo(o.SAD4ShaderInstructions)));
    Add(s111, "Extended doubles instructions", nr(ok, YesNo(o.ExtendedDoublesShaderInstructions)));
    Add(s111, "Extended resource sharing", nr(ok, YesNo(o.ExtendedResourceSharing)));
    page.sections.push_back(std::move(s111));

    Section s112{"Direct3D 11.2 - 11.4", {}};
    D3D11_FEATURE_DATA_D3D11_OPTIONS1 o1{};
    const bool ok1 = q(D3D11_FEATURE_D3D11_OPTIONS1, o1);
    Add(s112, "Tiled resources", nr(ok1, TierName(o1.TiledResourcesTier, TierStyle::Plain)));
    Add(s112, "Min/max filtering", nr(ok1, YesNo(o1.MinMaxFiltering)));
    Add(s112, "Map on default buffers", nr(ok1, YesNo(o1.MapOnDefaultBuffers)));
    D3D11_FEATURE_DATA_D3D11_OPTIONS2 o2{};
    const bool ok2 = q(D3D11_FEATURE_D3D11_OPTIONS2, o2);
    Add(s112, "Conservative rasterization", nr(ok2, TierName(o2.ConservativeRasterizationTier, TierStyle::Plain)));
    Add(s112, "Rasterizer ordered views", nr(ok2, YesNo(o2.ROVsSupported)));
    Add(s112, "PS-specified stencil ref", nr(ok2, YesNo(o2.PSSpecifiedStencilRefSupported)));
    Add(s112, "Typed UAV additional formats", nr(ok2, YesNo(o2.TypedUAVLoadAdditionalFormats)));
    Add(s112, "Standard swizzle", nr(ok2, YesNo(o2.StandardSwizzle)));
    Add(s112, "Unified memory", nr(ok2, YesNo(o2.UnifiedMemoryArchitecture)));
    D3D11_FEATURE_DATA_D3D11_OPTIONS3 o3{};
    Add(s112, "VP/RT array index from any shader",
        nr(q(D3D11_FEATURE_D3D11_OPTIONS3, o3), YesNo(o3.VPAndRTArrayIndexFromAnyShaderFeedingRasterizer)));
    D3D11_FEATURE_DATA_D3D11_OPTIONS4 o4{};
    Add(s112, "Extended NV12 shared textures",
        nr(q(D3D11_FEATURE_D3D11_OPTIONS4, o4), YesNo(o4.ExtendedNV12SharedTextureSupported)));
    D3D11_FEATURE_DATA_D3D11_OPTIONS5 o5{};
    Add(s112, "Shared resource tier",
        nr(q(D3D11_FEATURE_D3D11_OPTIONS5, o5), TierName(o5.SharedResourceTier, TierStyle::ZeroIsTier0)));
    page.sections.push_back(std::move(s112));
    return page;
}

} // namespace

// ---------------------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------------------
std::vector<AdapterInfo> EnumerateAdapters(bool includeSoftware) {
    std::vector<AdapterInfo> out;
    ComPtr<IDXGIFactory6> factory;
    if (FAILED(CreateDXGIFactory2(0, IID_IDXGIFactory6, factory.PutVoid()))) {
        return out;
    }
    std::vector<AdapterInfo> software;
    ComPtr<IDXGIAdapter1> adapter;
    for (UINT i = 0; factory->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                                                         IID_IDXGIAdapter1, adapter.PutVoid()) !=
                     DXGI_ERROR_NOT_FOUND;
         ++i) {
        DXGI_ADAPTER_DESC1 d{};
        if (FAILED(adapter->GetDesc1(&d))) {
            continue;
        }
        AdapterInfo a;
        a.adapter = adapter;
        a.name = Narrow(d.Description);
        a.vendorId = d.VendorId;
        a.deviceId = d.DeviceId;
        a.subSysId = d.SubSysId;
        a.revision = d.Revision;
        a.dedicatedVideo = d.DedicatedVideoMemory;
        a.dedicatedSystem = d.DedicatedSystemMemory;
        a.sharedSystem = d.SharedSystemMemory;
        a.luid = d.AdapterLuid;
        a.software = (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
        LARGE_INTEGER umd{};
        if (SUCCEEDED(adapter->CheckInterfaceSupport(IID_IDXGIDevice, &umd))) {
            a.umdVersion = static_cast<std::uint64_t>(umd.QuadPart);
        }
        if (a.software) {
            if (includeSoftware) {
                software.push_back(std::move(a));
            }
        } else {
            out.push_back(std::move(a));
        }
    }
    for (AdapterInfo& s : software) {
        out.push_back(std::move(s));
    }
    return out;
}

std::vector<Page> CollectPages(const AdapterInfo& info) {
    ComPtr<ID3D12Device> dev;
    D3D12CreateDevice(info.adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_ID3D12Device, dev.PutVoid());
    DeviceCaps caps;
    if (dev) {
        caps = ReadCaps(dev.Get());
    }
    std::vector<Page> pages;
    pages.push_back(GraphicsCardPage(info, dev.Get(), caps));
    if (dev) {
        pages.push_back(DirectX12Page(dev.Get(), caps));
        pages.push_back(ShaderModelPage(dev.Get(), caps));
    } else {
        pages.push_back(Page{"DirectX 12", {Section{"Direct3D 12", {{"Direct3D 12", "Not supported"}}}}});
    }
    pages.push_back(VideoPage(dev.Get()));
    pages.push_back(DirectX11Page(info));
    pages.push_back(DisplaysPage(info));
    return pages;
}

std::string LoadedRuntimeDescription() {
    HMODULE core = GetModuleHandleW(L"D3D12Core.dll");
    if (core == nullptr) {
        return "Not loaded yet";
    }
    wchar_t path[MAX_PATH * 2] = {};
    const DWORD n = GetModuleFileNameW(core, path, static_cast<DWORD>(std::size(path)));
    if (n == 0) {
        return "Unknown";
    }
    std::string version = "Unknown version";
    DWORD dummy = 0;
    const DWORD size = GetFileVersionInfoSizeW(path, &dummy);
    if (size > 0) {
        std::vector<unsigned char> buf(size);
        VS_FIXEDFILEINFO* ffi = nullptr;
        UINT len = 0;
        if (GetFileVersionInfoW(path, 0, size, buf.data()) &&
            VerQueryValueW(buf.data(), L"\\", reinterpret_cast<void**>(&ffi), &len) && ffi != nullptr) {
            version = std::to_string(HIWORD(ffi->dwFileVersionMS)) + "." +
                      std::to_string(LOWORD(ffi->dwFileVersionMS)) + "." +
                      std::to_string(HIWORD(ffi->dwFileVersionLS)) + "." +
                      std::to_string(LOWORD(ffi->dwFileVersionLS));
        }
    }
    const std::wstring p = path;
    const bool bundled = p.find(L"\\System32\\") == std::wstring::npos &&
                         p.find(L"\\system32\\") == std::wstring::npos;
    return version + (bundled ? " (Agility SDK, bundled)" : " (Windows built-in)");
}

} // namespace ss
