// ShaderScope — live sensors.
#include "sensors.h"

#include <windows.h>
#include <pdh.h>
#include <pdhmsg.h>

#include <algorithm>
#include <cstdio>
#include <cwchar>
#include <map>

#include "nvml.h"

namespace ss {
namespace {

// Reads every instance of a PDH counter as (instance name, value).
std::vector<std::pair<std::wstring, double>> ReadArray(void* counter) {
    std::vector<std::pair<std::wstring, double>> out;
    if (counter == nullptr) {
        return out;
    }
    DWORD size = 0;
    DWORD count = 0;
    auto h = static_cast<PDH_HCOUNTER>(counter);
    if (PdhGetFormattedCounterArrayW(h, PDH_FMT_DOUBLE | PDH_FMT_NOCAP100, &size, &count, nullptr) !=
            static_cast<PDH_STATUS>(PDH_MORE_DATA) ||
        size == 0) {
        return out;
    }
    std::vector<unsigned char> buf(size);
    auto* items = reinterpret_cast<PDH_FMT_COUNTERVALUE_ITEM_W*>(buf.data());
    if (PdhGetFormattedCounterArrayW(h, PDH_FMT_DOUBLE | PDH_FMT_NOCAP100, &size, &count, items) !=
        ERROR_SUCCESS) {
        return out;
    }
    out.reserve(count);
    for (DWORD i = 0; i < count; ++i) {
        if (items[i].FmtValue.CStatus == PDH_CSTATUS_VALID_DATA ||
            items[i].FmtValue.CStatus == PDH_CSTATUS_NEW_DATA) {
            out.emplace_back(items[i].szName, items[i].FmtValue.doubleValue);
        }
    }
    return out;
}

std::wstring Between(const std::wstring& s, const wchar_t* start, wchar_t stop) {
    const auto p = s.find(start);
    if (p == std::wstring::npos) {
        return {};
    }
    const auto b = p + wcslen(start);
    const auto e = s.find(stop, b);
    return s.substr(b, e == std::wstring::npos ? std::wstring::npos : e - b);
}

} // namespace

Sensors::Sensors(const AdapterInfo& adapter) : adapter_(adapter) {
    wchar_t tag[64];
    std::swprintf(tag, 64, L"luid_0x%08lX_0x%08lX", static_cast<unsigned long>(adapter.luid.HighPart),
                  static_cast<unsigned long>(adapter.luid.LowPart));
    luidTag_ = tag;

    PDH_HQUERY q = nullptr;
    if (PdhOpenQueryW(nullptr, 0, &q) != ERROR_SUCCESS) {
        return;
    }
    query_ = q;
    PDH_HCOUNTER c = nullptr;
    if (PdhAddEnglishCounterW(q, L"\\GPU Engine(*)\\Utilization Percentage", 0, &c) == ERROR_SUCCESS) {
        engine_ = c;
    }
    if (PdhAddEnglishCounterW(q, L"\\GPU Adapter Memory(*)\\Dedicated Usage", 0, &c) == ERROR_SUCCESS) {
        dedicated_ = c;
    }
    if (PdhAddEnglishCounterW(q, L"\\GPU Adapter Memory(*)\\Shared Usage", 0, &c) == ERROR_SUCCESS) {
        shared_ = c;
    }
    PdhCollectQueryData(q); // prime rate counters
}

Sensors::~Sensors() {
    if (query_ != nullptr) {
        PdhCloseQuery(static_cast<PDH_HQUERY>(query_));
    }
}

void Sensors::SamplePdh(std::vector<SensorValue>& out) {
    if (query_ == nullptr || PdhCollectQueryData(static_cast<PDH_HQUERY>(query_)) != ERROR_SUCCESS) {
        return;
    }
    // Instance: pid_1234_luid_0x..._0x..._phys_0_eng_3_engtype_3D. Sum per engine over
    // processes, then take the busiest engine of each type (as Task Manager does).
    std::map<std::wstring, double> perEngine;
    std::map<std::wstring, std::wstring> engineType;
    for (const auto& [name, value] : ReadArray(engine_)) {
        if (name.find(luidTag_) == std::wstring::npos) {
            continue;
        }
        const std::wstring eng = Between(name, L"_phys_", L'\0') ;
        std::wstring type = Between(name, L"engtype_", L'\0');
        if (type.rfind(L"Compute", 0) == 0) {
            type = L"Compute";
        }
        perEngine[eng] += value;
        engineType[eng] = type;
    }
    std::map<std::wstring, double> perType;
    for (const auto& [eng, value] : perEngine) {
        double& v = perType[engineType[eng]];
        v = std::max(v, std::min(value, 100.0));
    }
    static constexpr std::pair<const wchar_t*, const char*> kTypes[] = {
        {L"3D", "3D engine load"},
        {L"Compute", "Compute engine load"},
        {L"Copy", "Copy engine load"},
        {L"VideoDecode", "Video decode load"},
        {L"VideoEncode", "Video encode load"},
    };
    for (const auto& [key, label] : kTypes) {
        const auto it = perType.find(key);
        if (it != perType.end()) {
            out.push_back({label, it->second, "%", 0});
        }
    }
    const auto adapterBytes = [&](void* counter) {
        double total = 0;
        bool any = false;
        for (const auto& [name, value] : ReadArray(counter)) {
            if (name.find(luidTag_) != std::wstring::npos) {
                total += value;
                any = true;
            }
        }
        return any ? total : -1.0;
    };
    const double ded = adapterBytes(dedicated_);
    if (ded >= 0) {
        out.push_back({"Dedicated memory used", ded / (1024.0 * 1024.0), "MB", 0});
    }
    const double sh = adapterBytes(shared_);
    if (sh >= 0) {
        out.push_back({"Shared memory used", sh / (1024.0 * 1024.0), "MB", 0});
    }
}

std::vector<SensorValue> Sensors::Sample() {
    std::vector<SensorValue> out;
    NvmlLive nv;
    if (Nvml::Instance().ReadLive(adapter_, nv)) {
        out.push_back({"GPU clock", static_cast<double>(nv.graphicsClock), "MHz", 0});
        out.push_back({"Memory clock", static_cast<double>(nv.memoryClock), "MHz", 0});
        out.push_back({"Video clock", static_cast<double>(nv.videoClock), "MHz", 0});
        out.push_back({"GPU temperature", static_cast<double>(nv.temperature), "\xC2\xB0" "C", 0});
        if (nv.hasFan) {
            out.push_back({"Fan speed", static_cast<double>(nv.fanPercent), "%", 0});
        }
        if (nv.hasPower) {
            out.push_back({"Board power draw", nv.powerW, "W", 1});
        }
        out.push_back({"GPU load", static_cast<double>(nv.gpuLoad), "%", 0});
        out.push_back({"Memory controller load", static_cast<double>(nv.memControllerLoad), "%", 0});
        out.push_back({"Video encoder load", static_cast<double>(nv.encoderLoad), "%", 0});
        out.push_back({"Video decoder load", static_cast<double>(nv.decoderLoad), "%", 0});
        if (nv.memTotal > 0) {
            out.push_back({"Memory used (NVML)", static_cast<double>(nv.memUsed) / (1024.0 * 1024.0), "MB", 0});
        }
        if (nv.pcieGen > 0) {
            out.push_back({"PCIe link generation", static_cast<double>(nv.pcieGen), "", 0});
            out.push_back({"PCIe link width", static_cast<double>(nv.pcieWidth), "lanes", 0});
        }
        if (nv.pstate >= 0) {
            out.push_back({"Performance state (P-state)", static_cast<double>(nv.pstate), "", 0});
        }
    }
    SamplePdh(out);
    return out;
}

} // namespace ss
