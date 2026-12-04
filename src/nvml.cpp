// ShaderScope — NVML loader. Signatures follow NVIDIA's public nvml.h (CUDA 12/13).
#include "nvml.h"

#include <windows.h>

#include <cstring>

#include "gpu_info.h"

namespace ss {
namespace {

using nvmlReturn = int;
using nvmlDevice = void*;
constexpr nvmlReturn kOk = 0;

struct NvmlPciInfo { // nvmlPciInfo_t (v3)
    char busIdLegacy[16];
    unsigned domain;
    unsigned bus;
    unsigned device;
    unsigned pciDeviceId;     // device << 16 | vendor
    unsigned pciSubSystemId;
    char busId[32];
};
struct NvmlUtilization {
    unsigned gpu;
    unsigned memory;
};
struct NvmlMemory {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
};

using FnVoid = nvmlReturn (*)();
using FnCount = nvmlReturn (*)(unsigned*);
using FnHandle = nvmlReturn (*)(unsigned, nvmlDevice*);
using FnPci = nvmlReturn (*)(nvmlDevice, NvmlPciInfo*);
using FnDevUint = nvmlReturn (*)(nvmlDevice, unsigned*);
using FnDevIntUint = nvmlReturn (*)(nvmlDevice, int, unsigned*);
using FnDevStr = nvmlReturn (*)(nvmlDevice, char*, unsigned);
using FnStr = nvmlReturn (*)(char*, unsigned);
using FnCc = nvmlReturn (*)(nvmlDevice, int*, int*);
using FnUtil = nvmlReturn (*)(nvmlDevice, NvmlUtilization*);
using FnMem = nvmlReturn (*)(nvmlDevice, NvmlMemory*);
using FnPstate = nvmlReturn (*)(nvmlDevice, int*);
using FnCodec = nvmlReturn (*)(nvmlDevice, unsigned*, unsigned*);
using FnArch = nvmlReturn (*)(nvmlDevice, unsigned*);

struct Api {
    FnVoid init = nullptr;
    FnVoid shutdown = nullptr;
    FnCount count = nullptr;
    FnHandle handle = nullptr;
    FnPci pci = nullptr;
    FnDevIntUint temperature = nullptr;
    FnDevIntUint tempThreshold = nullptr;
    FnDevUint fan = nullptr;
    FnDevIntUint clock = nullptr;
    FnDevIntUint maxClock = nullptr;
    FnDevUint power = nullptr;
    FnDevUint powerLimit = nullptr;
    FnDevUint defaultPowerLimit = nullptr;
    FnUtil util = nullptr;
    FnMem memory = nullptr;
    FnDevUint pcieGen = nullptr;
    FnDevUint pcieWidth = nullptr;
    FnDevUint maxPcieGen = nullptr;
    FnDevUint maxPcieWidth = nullptr;
    FnDevStr vbios = nullptr;
    FnStr driver = nullptr;
    FnCc cc = nullptr;
    FnDevUint busWidth = nullptr;
    FnDevUint cores = nullptr;
    FnPstate pstate = nullptr;
    FnCodec encoder = nullptr;
    FnCodec decoder = nullptr;
    FnArch arch = nullptr;
};

// nvmlDeviceArchitecture_t values from nvml.h.
const char* ArchName(unsigned a) {
    switch (a) {
    case 2: return "Kepler";
    case 3: return "Maxwell";
    case 4: return "Pascal";
    case 5: return "Volta";
    case 6: return "Turing";
    case 7: return "Ampere";
    case 8: return "Ada Lovelace";
    case 9: return "Hopper";
    case 10: return "Blackwell";
    default: return "";
    }
}

Api g_api;

template <class F>
void Load(HMODULE m, F& fn, const char* name) {
    // GetProcAddress returns FARPROC; converting through void* is the documented pattern.
    fn = reinterpret_cast<F>(reinterpret_cast<void*>(GetProcAddress(m, name)));
}

constexpr int kTempGpu = 0;
constexpr int kTempThresholdSlowdown = 1;
constexpr int kClockGraphics = 0;
constexpr int kClockMem = 2;
constexpr int kClockVideo = 3;

} // namespace

Nvml& Nvml::Instance() {
    static Nvml instance;
    return instance;
}

Nvml::Nvml() {
    HMODULE m = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (m == nullptr) {
        m = LoadLibraryExW(L"C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvml.dll", nullptr,
                           LOAD_WITH_ALTERED_SEARCH_PATH);
    }
    if (m == nullptr) {
        return;
    }
    module_ = m;
    Load(m, g_api.init, "nvmlInit_v2");
    Load(m, g_api.shutdown, "nvmlShutdown");
    Load(m, g_api.count, "nvmlDeviceGetCount_v2");
    Load(m, g_api.handle, "nvmlDeviceGetHandleByIndex_v2");
    Load(m, g_api.pci, "nvmlDeviceGetPciInfo_v3");
    Load(m, g_api.temperature, "nvmlDeviceGetTemperature");
    Load(m, g_api.tempThreshold, "nvmlDeviceGetTemperatureThreshold");
    Load(m, g_api.fan, "nvmlDeviceGetFanSpeed");
    Load(m, g_api.clock, "nvmlDeviceGetClockInfo");
    Load(m, g_api.maxClock, "nvmlDeviceGetMaxClockInfo");
    Load(m, g_api.power, "nvmlDeviceGetPowerUsage");
    Load(m, g_api.powerLimit, "nvmlDeviceGetEnforcedPowerLimit");
    Load(m, g_api.defaultPowerLimit, "nvmlDeviceGetPowerManagementDefaultLimit");
    Load(m, g_api.util, "nvmlDeviceGetUtilizationRates");
    Load(m, g_api.memory, "nvmlDeviceGetMemoryInfo");
    Load(m, g_api.pcieGen, "nvmlDeviceGetCurrPcieLinkGeneration");
    Load(m, g_api.pcieWidth, "nvmlDeviceGetCurrPcieLinkWidth");
    Load(m, g_api.maxPcieGen, "nvmlDeviceGetMaxPcieLinkGeneration");
    Load(m, g_api.maxPcieWidth, "nvmlDeviceGetMaxPcieLinkWidth");
    Load(m, g_api.vbios, "nvmlDeviceGetVbiosVersion");
    Load(m, g_api.driver, "nvmlSystemGetDriverVersion");
    Load(m, g_api.cc, "nvmlDeviceGetCudaComputeCapability");
    Load(m, g_api.busWidth, "nvmlDeviceGetMemoryBusWidth");
    Load(m, g_api.cores, "nvmlDeviceGetNumGpuCores");
    Load(m, g_api.pstate, "nvmlDeviceGetPerformanceState");
    Load(m, g_api.encoder, "nvmlDeviceGetEncoderUtilization");
    Load(m, g_api.decoder, "nvmlDeviceGetDecoderUtilization");
    Load(m, g_api.arch, "nvmlDeviceGetArchitecture");
    ready_ = g_api.init != nullptr && g_api.count != nullptr && g_api.handle != nullptr &&
             g_api.pci != nullptr && g_api.init() == kOk;
}

Nvml::~Nvml() {
    if (ready_ && g_api.shutdown != nullptr) {
        g_api.shutdown();
    }
    if (module_ != nullptr) {
        FreeLibrary(static_cast<HMODULE>(module_));
    }
}

void* Nvml::DeviceFor(const AdapterInfo& a) {
    if (!ready_ || a.vendorId != 0x10DE) {
        return nullptr;
    }
    unsigned count = 0;
    if (g_api.count(&count) != kOk) {
        return nullptr;
    }
    const unsigned wantId = (a.deviceId << 16) | a.vendorId;
    nvmlDevice fallback = nullptr;
    for (unsigned i = 0; i < count; ++i) {
        nvmlDevice dev = nullptr;
        NvmlPciInfo pci{};
        if (g_api.handle(i, &dev) != kOk || g_api.pci(dev, &pci) != kOk) {
            continue;
        }
        if (pci.pciDeviceId != wantId) {
            continue;
        }
        if (pci.pciSubSystemId == a.subSysId) {
            return dev;
        }
        if (fallback == nullptr) {
            fallback = dev;
        }
    }
    return fallback;
}

bool Nvml::ReadStatic(const AdapterInfo& a, NvmlStatic& out) {
    nvmlDevice dev = DeviceFor(a);
    if (dev == nullptr) {
        return false;
    }
    char buf[96] = {};
    if (g_api.vbios != nullptr && g_api.vbios(dev, buf, sizeof buf) == kOk) {
        out.vbios = buf;
    }
    if (g_api.cc != nullptr) {
        g_api.cc(dev, &out.ccMajor, &out.ccMinor);
    }
    unsigned arch = 0;
    if (g_api.arch != nullptr && g_api.arch(dev, &arch) == kOk) {
        out.architecture = ArchName(arch);
    }
    if (g_api.cores != nullptr) {
        g_api.cores(dev, &out.cores);
    }
    if (g_api.busWidth != nullptr) {
        g_api.busWidth(dev, &out.busWidth);
    }
    if (g_api.maxClock != nullptr) {
        g_api.maxClock(dev, kClockGraphics, &out.maxGraphicsClock);
        g_api.maxClock(dev, kClockMem, &out.maxMemoryClock);
    }
    unsigned mw = 0;
    if (g_api.powerLimit != nullptr && g_api.powerLimit(dev, &mw) == kOk) {
        out.powerLimitW = mw / 1000.0;
    }
    if (g_api.defaultPowerLimit != nullptr && g_api.defaultPowerLimit(dev, &mw) == kOk) {
        out.defaultPowerLimitW = mw / 1000.0;
    }
    if (g_api.tempThreshold != nullptr) {
        g_api.tempThreshold(dev, kTempThresholdSlowdown, &out.slowdownTemp);
    }
    if (g_api.maxPcieGen != nullptr) {
        g_api.maxPcieGen(dev, &out.maxPcieGen);
    }
    if (g_api.maxPcieWidth != nullptr) {
        g_api.maxPcieWidth(dev, &out.maxPcieWidth);
    }
    return true;
}

bool Nvml::ReadLive(const AdapterInfo& a, NvmlLive& out) {
    nvmlDevice dev = DeviceFor(a);
    if (dev == nullptr) {
        return false;
    }
    out.ok = true;
    if (g_api.clock != nullptr) {
        g_api.clock(dev, kClockGraphics, &out.graphicsClock);
        g_api.clock(dev, kClockMem, &out.memoryClock);
        g_api.clock(dev, kClockVideo, &out.videoClock);
    }
    if (g_api.temperature != nullptr) {
        g_api.temperature(dev, kTempGpu, &out.temperature);
    }
    out.hasFan = g_api.fan != nullptr && g_api.fan(dev, &out.fanPercent) == kOk;
    unsigned mw = 0;
    out.hasPower = g_api.power != nullptr && g_api.power(dev, &mw) == kOk;
    out.powerW = mw / 1000.0;
    NvmlUtilization u{};
    if (g_api.util != nullptr && g_api.util(dev, &u) == kOk) {
        out.gpuLoad = u.gpu;
        out.memControllerLoad = u.memory;
    }
    unsigned period = 0;
    if (g_api.encoder != nullptr) {
        g_api.encoder(dev, &out.encoderLoad, &period);
    }
    if (g_api.decoder != nullptr) {
        g_api.decoder(dev, &out.decoderLoad, &period);
    }
    NvmlMemory m{};
    if (g_api.memory != nullptr && g_api.memory(dev, &m) == kOk) {
        out.memUsed = m.used;
        out.memTotal = m.total;
    }
    if (g_api.pcieGen != nullptr) {
        g_api.pcieGen(dev, &out.pcieGen);
    }
    if (g_api.pcieWidth != nullptr) {
        g_api.pcieWidth(dev, &out.pcieWidth);
    }
    if (g_api.pstate != nullptr) {
        g_api.pstate(dev, &out.pstate);
    }
    return true;
}

std::string Nvml::DriverVersion() {
    char buf[96] = {};
    if (ready_ && g_api.driver != nullptr && g_api.driver(buf, sizeof buf) == kOk) {
        return buf;
    }
    return {};
}

} // namespace ss
