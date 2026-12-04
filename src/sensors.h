// ShaderScope — live sensors: Windows GPU performance counters (any vendor) + NVML (NVIDIA).
#pragma once

#include <string>
#include <vector>

#include "gpu_info.h"

namespace ss {

struct SensorValue {
    std::string name;
    double value = 0;
    std::string unit;
    int decimals = 0;
};

class Sensors {
public:
    explicit Sensors(const AdapterInfo& adapter);
    ~Sensors();
    Sensors(const Sensors&) = delete;
    Sensors& operator=(const Sensors&) = delete;

    // Call about once per second. The first call primes rate counters.
    std::vector<SensorValue> Sample();

private:
    void SamplePdh(std::vector<SensorValue>& out);

    AdapterInfo adapter_;
    std::wstring luidTag_;   // "luid_0x00000000_0x0000C3F2"
    void* query_ = nullptr;  // PDH_HQUERY
    void* engine_ = nullptr; // PDH_HCOUNTER
    void* dedicated_ = nullptr;
    void* shared_ = nullptr;
};

} // namespace ss
