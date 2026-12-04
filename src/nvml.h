// ShaderScope — NVIDIA Management Library (nvml.dll), loaded at run time from the NVIDIA
// driver. No NVIDIA SDK is needed to build; on non-NVIDIA systems everything reports
// "unavailable" and the rest of ShaderScope works normally.
#pragma once

#include <string>

namespace ss {

struct AdapterInfo;

struct NvmlStatic {
    std::string vbios;
    std::string architecture; // "Turing", "Ampere", ...
    int ccMajor = 0;
    int ccMinor = 0;
    unsigned cores = 0;
    unsigned busWidth = 0;
    unsigned maxGraphicsClock = 0;
    unsigned maxMemoryClock = 0;
    double powerLimitW = 0;
    double defaultPowerLimitW = 0;
    unsigned slowdownTemp = 0;
    unsigned maxPcieGen = 0;
    unsigned maxPcieWidth = 0;
};

struct NvmlLive {
    bool ok = false;
    unsigned graphicsClock = 0;   // MHz
    unsigned memoryClock = 0;     // MHz
    unsigned videoClock = 0;      // MHz
    unsigned temperature = 0;     // degrees C
    bool hasFan = false;
    unsigned fanPercent = 0;
    double powerW = 0;
    bool hasPower = false;
    unsigned gpuLoad = 0;         // %
    unsigned memControllerLoad = 0;
    unsigned encoderLoad = 0;
    unsigned decoderLoad = 0;
    unsigned long long memUsed = 0;
    unsigned long long memTotal = 0;
    unsigned pcieGen = 0;
    unsigned pcieWidth = 0;
    int pstate = -1;
};

class Nvml {
public:
    static Nvml& Instance();
    bool Available() const { return ready_; }
    bool ReadStatic(const AdapterInfo& a, NvmlStatic& out);
    bool ReadLive(const AdapterInfo& a, NvmlLive& out);
    std::string DriverVersion();

    Nvml(const Nvml&) = delete;
    Nvml& operator=(const Nvml&) = delete;

private:
    Nvml();
    ~Nvml();
    void* DeviceFor(const AdapterInfo& a);

    bool ready_ = false;
    void* module_ = nullptr;
};

} // namespace ss
