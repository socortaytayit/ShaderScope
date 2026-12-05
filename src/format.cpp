// ShaderScope — pure formatting helpers. ISO C++20, no platform headers.
#include "format.h"

#include <array>
#include <cstdio>
#include <cstdlib>

namespace ss {

std::string ShaderModelName(unsigned value) {
    if (value == 0) {
        return "Unknown";
    }
    return std::to_string((value >> 4) & 0xF) + "." + std::to_string(value & 0xF);
}

std::string FeatureLevelName(unsigned value) {
    if (value == 0) {
        return "Unknown";
    }
    return std::to_string((value >> 12) & 0xF) + "_" + std::to_string((value >> 8) & 0xF);
}

std::string TierName(int value, TierStyle style) {
    switch (style) {
    case TierStyle::Plain:
        return value <= 0 ? "Not supported" : "Tier " + std::to_string(value);
    case TierStyle::PlainFromOne:
        return "Tier " + std::to_string(value);
    case TierStyle::Decimal:
        return value <= 0 ? "Not supported"
                          : "Tier " + std::to_string(value / 10) + "." + std::to_string(value % 10);
    case TierStyle::Hundredths:
        return value <= 0 ? "Not supported"
                          : "Tier " + std::to_string(value / 100) + "." +
                                std::to_string((value % 100) / 10);
    case TierStyle::Hex:
        return value <= 0 ? "Not supported"
                          : "Tier " + std::to_string((value >> 4) & 0xF) + "." +
                                std::to_string(value & 0xF);
    case TierStyle::ZeroIsTier0:
        return "Tier " + std::to_string(value < 0 ? 0 : value);
    }
    return std::to_string(value);
}

std::string YesNo(bool value) { return value ? "Yes" : "No"; }

std::string WithThousands(std::uint64_t value) {
    std::string digits = std::to_string(value);
    std::string out;
    const auto n = digits.size();
    for (std::size_t i = 0; i < n; ++i) {
        out.push_back(digits[i]);
        const auto left = n - i - 1;
        if (left > 0 && left % 3 == 0) {
            out.push_back(',');
        }
    }
    return out;
}

std::string MegaBytes(std::uint64_t bytes) {
    return WithThousands(bytes / (1024ULL * 1024ULL)) + " MB";
}

std::string Bytes(std::uint64_t bytes) {
    constexpr std::uint64_t kKB = 1024ULL;
    constexpr std::uint64_t kMB = kKB * 1024ULL;
    constexpr std::uint64_t kGB = kMB * 1024ULL;
    char buf[64];
    if (bytes >= 16 * kGB) {
        std::snprintf(buf, sizeof buf, "%.1f GB", static_cast<double>(bytes) / static_cast<double>(kGB));
        return buf;
    }
    if (bytes >= kMB) {
        return MegaBytes(bytes);
    }
    if (bytes >= kKB) {
        return WithThousands(bytes / kKB) + " KB";
    }
    return WithThousands(bytes) + " B";
}

std::string Hex4(unsigned value) {
    char buf[16];
    std::snprintf(buf, sizeof buf, "%04X", value & 0xFFFFu);
    return buf;
}

std::string Hex8(std::uint32_t value) {
    char buf[16];
    std::snprintf(buf, sizeof buf, "%08X", static_cast<unsigned>(value));
    return buf;
}

std::string DriverVersionString(std::uint64_t umd) {
    const auto a = static_cast<unsigned>((umd >> 48) & 0xFFFF);
    const auto b = static_cast<unsigned>((umd >> 32) & 0xFFFF);
    const auto c = static_cast<unsigned>((umd >> 16) & 0xFFFF);
    const auto d = static_cast<unsigned>(umd & 0xFFFF);
    return std::to_string(a) + "." + std::to_string(b) + "." + std::to_string(c) + "." +
           std::to_string(d);
}

std::string NvidiaVersionFromUmd(std::uint64_t umd) {
    const auto c = static_cast<unsigned>((umd >> 16) & 0xFFFF);
    const auto d = static_cast<unsigned>(umd & 0xFFFF);
    const unsigned combined = (c % 10) * 10000 + d; // 16.3505 -> 63505
    char buf[32];
    std::snprintf(buf, sizeof buf, "%u.%02u", combined / 100, combined % 100);
    return buf;
}

std::string VendorName(unsigned vendorId) {
    switch (vendorId) {
    case 0x10DE: return "NVIDIA";
    case 0x1002:
    case 0x1022: return "AMD";
    case 0x8086: return "Intel";
    case 0x1414: return "Microsoft";
    case 0x5143: return "Qualcomm";
    case 0x13B5: return "ARM";
    case 0x106B: return "Apple";
    case 0x15AD: return "VMware";
    case 0x1AB8: return "Parallels";
    case 0x80EE: return "VirtualBox";
    default: return "Unknown (0x" + Hex4(vendorId) + ")";
    }
}

std::string SubvendorName(unsigned id) {
    switch (id) {
    case 0x1043: return "ASUS";
    case 0x1462: return "MSI";
    case 0x1458: return "Gigabyte";
    case 0x19DA: return "Zotac";
    case 0x3842: return "EVGA";
    case 0x1569: return "Palit";
    case 0x10B0: return "Gainward";
    case 0x196E: return "PNY";
    case 0x1B4C: return "Galax / KFA2";
    case 0x7377: return "Colorful";
    case 0x1DA2: return "Sapphire";
    case 0x148C: return "PowerColor";
    case 0x1682: return "XFX";
    case 0x1849: return "ASRock";
    case 0x1028: return "Dell";
    case 0x103C: return "HP";
    case 0x17AA: return "Lenovo";
    case 0x10DE: return "NVIDIA";
    case 0x1002: return "AMD";
    case 0x8086: return "Intel";
    default: return {};
    }
}

std::string PcieGenName(unsigned speed) {
    static constexpr std::array<const char*, 7> kNames = {
        "Unknown", "PCIe 1.1 (2.5 GT/s)", "PCIe 2.0 (5 GT/s)", "PCIe 3.0 (8 GT/s)",
        "PCIe 4.0 (16 GT/s)", "PCIe 5.0 (32 GT/s)", "PCIe 6.0 (64 GT/s)",
    };
    return speed < kNames.size() ? kNames[speed] : "PCIe (speed code " + std::to_string(speed) + ")";
}

std::string Fixed(double value, int decimals, const std::string& unit) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.*f", decimals, value);
    return unit.empty() ? std::string(buf) : std::string(buf) + " " + unit;
}

double PeakFp32(unsigned cudaCores, double gpuMHz) { return 2.0 * cudaCores * gpuMHz * 1e6; }

unsigned CoresPerSm(const std::string& a) {
    if (a == "Turing" || a == "Volta" || a == "Pascal" || a == "Hopper") {
        return 64;
    }
    if (a == "Ampere" || a == "Ada Lovelace" || a == "Blackwell") {
        return 128;
    }
    return 0;
}

double PeakTensorFp16(unsigned cudaCores, const std::string& a, double gpuMHz) {
    if (a != "Turing" && a != "Ampere" && a != "Ada Lovelace" && a != "Blackwell") {
        return 0;
    }
    const unsigned perSm = CoresPerSm(a);
    return perSm == 0 ? 0 : static_cast<double>(cudaCores / perSm) * 1024.0 * gpuMHz * 1e6;
}

double PeakTensorInt8(unsigned cudaCores, const std::string& a, double gpuMHz) {
    return 2.0 * PeakTensorFp16(cudaCores, a, gpuMHz);
}

double PeakInt8Dp4a(unsigned cudaCores, const std::string& a, double gpuMHz) {
    if (a != "Turing" && a != "Ampere" && a != "Ada Lovelace" && a != "Blackwell") {
        return 0;
    }
    const unsigned perSm = CoresPerSm(a);
    return perSm == 0 ? 0 : static_cast<double>(cudaCores / perSm) * 64.0 * 8.0 * gpuMHz * 1e6;
}

double PeakBandwidth(double memMHz, unsigned busWidthBits) { return memMHz * 1e6 * 2.0 * busWidthBits / 8.0; }

namespace {
std::string Num(double v, int decimals) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.*f", decimals, v);
    return buf;
}
} // namespace

std::string PowerLine(double avgW, double peakW, double number, bool flops) {
    if (avgW <= 0) {
        return {};
    }
    const char* dot = " \xC2\xB7 ";
    std::string out = Num(avgW, 0) + " W avg";
    if (peakW > 0) {
        out += dot + Num(peakW, 0) + " W peak";
    }
    if (number > 0) {
        if (flops) {
            const double g = number / 1e9 / avgW;
            out += dot + Num(g, g >= 100 ? 0 : 1) + " GFLOPS/W";
        } else {
            out += dot + Num(number / avgW, 2) + " GB/s per W";
        }
    }
    return out;
}

std::string PowerLimitLine(double peakW, double limitW) {
    if (peakW <= 0) {
        return {};
    }
    std::string out = "Peak board power " + Num(peakW, 0) + " W";
    if (limitW > 0) {
        out += " of " + Num(limitW, 0) + " W limit (" + Num(peakW / limitW * 100.0, 0) + "%)";
    }
    return out;
}

namespace {
std::string Clean(std::string s) {
    for (char& c : s) {
        if (c == '\t' || c == '\n' || c == '\r') {
            c = ' ';
        }
    }
    return s;
}
} // namespace

std::string FormatHistoryLine(const HistoryRecord& r) {
    char nums[160];
    std::snprintf(nums, sizeof nums, "%.4f\t%.4f\t%.4f\t%.2f\t%.4f", r.fp16Tflops, r.fp32GemmTflops, r.fp32Tflops,
                  r.bandwidthGBs, r.nbodyTflops);
    return Clean(r.date) + "\t" + Clean(r.gpu) + "\t" + Clean(r.driver) + "\t" + Clean(r.version) + "\t" + nums;
}

bool ParseHistoryLine(const std::string& line, HistoryRecord& out) {
    std::vector<std::string> f;
    std::size_t start = 0;
    while (true) {
        const std::size_t tab = line.find('\t', start);
        f.push_back(line.substr(start, tab == std::string::npos ? std::string::npos : tab - start));
        if (tab == std::string::npos) {
            break;
        }
        start = tab + 1;
    }
    if (f.size() != 9 || f[0].empty() || f[0][0] == '#') {
        return false;
    }
    HistoryRecord r;
    r.date = f[0];
    r.gpu = f[1];
    r.driver = f[2];
    r.version = f[3];
    double* nums[5] = {&r.fp16Tflops, &r.fp32GemmTflops, &r.fp32Tflops, &r.bandwidthGBs, &r.nbodyTflops};
    for (int i = 0; i < 5; ++i) {
        char* end = nullptr;
        const std::string& s = f[static_cast<std::size_t>(4 + i)];
        *nums[i] = std::strtod(s.c_str(), &end);
        if (s.empty() || end == nullptr || *end != '\0') {
            return false;
        }
    }
    out = r;
    return true;
}

std::string RenderReport(const std::string& header, const std::vector<Page>& pages) {
    std::string out = header;
    for (const Page& page : pages) {
        out += "\n==== " + page.title + " ====\n";
        for (const Section& sec : page.sections) {
            out += "\n[" + sec.title + "]\n";
            for (const Row& row : sec.rows) {
                std::string name = row.name;
                if (name.size() < 44) {
                    name.append(44 - name.size(), ' ');
                }
                out += "  " + name + " " + row.value + "\n";
            }
        }
    }
    return out;
}

} // namespace ss
