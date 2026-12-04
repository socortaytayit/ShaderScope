// ShaderScope — unit tests for the pure formatting helpers (ISO C++20, any platform).
#include <cstdio>
#include <string>

#include "format.h"

namespace {

int g_failures = 0;
int g_checks = 0;

void Expect(const std::string& got, const std::string& want, const char* what) {
    ++g_checks;
    if (got != want) {
        ++g_failures;
        std::printf("FAIL %s: got \"%s\", want \"%s\"\n", what, got.c_str(), want.c_str());
    }
}

void Expect(bool cond, const char* what) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::printf("FAIL %s\n", what);
    }
}

} // namespace

int main() {
    using namespace ss;

    // Shader models, including the newest and future values.
    Expect(ShaderModelName(0x60), "6.0", "SM 6.0");
    Expect(ShaderModelName(0x68), "6.8", "SM 6.8");
    Expect(ShaderModelName(0x69), "6.9", "SM 6.9");
    Expect(ShaderModelName(0x6a), "6.10", "SM 6.10");
    Expect(ShaderModelName(0x6f), "6.15", "SM 6.15 (future)");
    Expect(ShaderModelName(0x70), "7.0", "SM 7.0 (future)");
    Expect(ShaderModelName(0), "Unknown", "SM unknown");

    // Feature levels.
    Expect(FeatureLevelName(0xc200), "12_2", "FL 12_2");
    Expect(FeatureLevelName(0xb000), "11_0", "FL 11_0");
    Expect(FeatureLevelName(0x1000), "1_0", "FL 1_0 core");

    // Tier encodings.
    Expect(TierName(0, TierStyle::Plain), "Not supported", "plain 0");
    Expect(TierName(2, TierStyle::Plain), "Tier 2", "plain 2");
    Expect(TierName(3, TierStyle::PlainFromOne), "Tier 3", "binding 3");
    Expect(TierName(10, TierStyle::Decimal), "Tier 1.0", "DXR 1.0");
    Expect(TierName(12, TierStyle::Decimal), "Tier 1.2", "DXR 1.2");
    Expect(TierName(0, TierStyle::Decimal), "Not supported", "DXR none");
    Expect(TierName(90, TierStyle::Hundredths), "Tier 0.9", "sampler feedback 0.9");
    Expect(TierName(100, TierStyle::Hundredths), "Tier 1.0", "sampler feedback 1.0");
    Expect(TierName(0x10, TierStyle::Hex), "Tier 1.0", "linalg 1.0");
    Expect(TierName(0, TierStyle::Hex), "Not supported", "linalg none");
    Expect(TierName(0, TierStyle::ZeroIsTier0), "Tier 0", "render pass 0");

    // Numbers and memory.
    Expect(WithThousands(0), "0", "thousands 0");
    Expect(WithThousands(999), "999", "thousands 999");
    Expect(WithThousands(1920), "1,920", "thousands 1920");
    Expect(WithThousands(1000000), "1,000,000", "thousands 1e6");
    Expect(MegaBytes(6144ULL * 1024 * 1024), "6,144 MB", "6 GB in MB");
    Expect(Bytes(39ULL * 1024), "39 KB", "39 KB");
    Expect(Bytes(512), "512 B", "512 B");
    Expect(Bytes(24ULL * 1024 * 1024 * 1024), "24.0 GB", "24 GB");
    Expect(Hex4(0x10de), "10DE", "hex4");
    Expect(Hex8(0x19DA4520u), "19DA4520", "hex8");
    Expect(Fixed(37.75, 1, "W"), "37.8 W", "fixed W");
    Expect(Fixed(44.0, 0, ""), "44", "fixed no unit");

    // Driver versions: 32.0.16.3505 -> NVIDIA 635.05, 32.0.16.2140 -> 621.40.
    const auto umd = [](unsigned a, unsigned b, unsigned c, unsigned d) {
        return (static_cast<std::uint64_t>(a) << 48) | (static_cast<std::uint64_t>(b) << 32) |
               (static_cast<std::uint64_t>(c) << 16) | d;
    };
    Expect(DriverVersionString(umd(32, 0, 16, 3505)), "32.0.16.3505", "UMD string");
    Expect(NvidiaVersionFromUmd(umd(32, 0, 16, 3505)), "635.05", "NVIDIA 635.05");
    Expect(NvidiaVersionFromUmd(umd(32, 0, 16, 2140)), "621.40", "NVIDIA 621.40");
    Expect(NvidiaVersionFromUmd(umd(31, 0, 15, 5222)), "552.22", "NVIDIA 552.22");

    // Vendors and PCIe.
    Expect(VendorName(0x10DE), "NVIDIA", "vendor NVIDIA");
    Expect(VendorName(0x1002), "AMD", "vendor AMD");
    Expect(VendorName(0x8086), "Intel", "vendor Intel");
    Expect(VendorName(0x1414), "Microsoft", "vendor Microsoft");
    Expect(VendorName(0x1234), "Unknown (0x1234)", "vendor unknown");
    Expect(SubvendorName(0x19DA), "Zotac", "subvendor Zotac");
    Expect(SubvendorName(0x1043), "ASUS", "subvendor ASUS");
    Expect(SubvendorName(0xABCD), "", "subvendor unknown");
    Expect(PcieGenName(3), "PCIe 3.0 (8 GT/s)", "PCIe gen3");
    Expect(PcieGenName(4), "PCIe 4.0 (16 GT/s)", "PCIe gen4");
    Expect(PcieGenName(9), "PCIe (speed code 9)", "PCIe unknown");

    // Theoretical peaks: RTX 2060 (Turing, 1,920 cores, 30 SMs, 192-bit GDDR6 at 14 Gbps).
    const auto near = [](double got, double want) { return got > want * 0.999 && got < want * 1.001; };
    Expect(near(PeakFp32(1920, 1680), 6.4512e12), "FP32 peak 2060 @1680");
    Expect(CoresPerSm("Turing") == 64 && CoresPerSm("Ampere") == 128 && CoresPerSm("Blackwell") == 128,
           "cores per SM");
    Expect(CoresPerSm("Unknown") == 0, "cores per SM unknown");
    Expect(near(PeakTensorFp16(1920, "Turing", 1680), 30.0 * 1024 * 1680e6), "Tensor peak 2060");
    Expect(near(PeakTensorFp16(16384, "Ada Lovelace", 2520), 128.0 * 1024 * 2520e6), "Tensor peak 4090");
    Expect(PeakTensorFp16(1280, "Pascal", 1700) == 0, "Pascal has no Tensor cores");
    Expect(near(PeakBandwidth(7000, 192), 336e9), "bandwidth 2060 stock");
    Expect(near(PeakBandwidth(7752, 192), 372.096e9), "bandwidth 2060 memory OC");

    // Benchmark history lines round-trip; tabs in names cannot break the format.
    HistoryRecord h;
    h.date = "2026-12-04 22:54";
    h.gpu = "NVIDIA GeForce\tRTX 2060";
    h.driver = "635.05";
    h.version = "1.2.0";
    h.fp16Tflops = 41.12;
    h.fp32GemmTflops = 6.55;
    h.fp32Tflops = 7.42;
    h.bandwidthGBs = 334.1;
    h.nbodyTflops = 5.14;
    HistoryRecord back;
    Expect(ParseHistoryLine(FormatHistoryLine(h), back), "history round-trip parses");
    Expect(back.gpu, "NVIDIA GeForce RTX 2060", "history gpu tab cleaned");
    Expect(back.driver, "635.05", "history driver");
    Expect(near(back.fp16Tflops, 41.12) && near(back.bandwidthGBs, 334.1) && near(back.nbodyTflops, 5.14),
           "history numbers");
    Expect(!ParseHistoryLine("# date\tgpu", back), "history header ignored");
    Expect(!ParseHistoryLine("a\tb\tc\td\tx\t1\t2\t3\t4", back), "history bad number rejected");

    // Report layout.
    const std::vector<Page> pages = {
        Page{"DirectX 12", {Section{"General", {Row{"Shader model", "6.10"}}}}},
    };
    const std::string report = RenderReport("HEADER\n", pages);
    Expect(report.find("HEADER") == 0, "report header first");
    Expect(report.find("==== DirectX 12 ====") != std::string::npos, "report page title");
    Expect(report.find("[General]") != std::string::npos, "report section");
    Expect(report.find("Shader model") != std::string::npos && report.find("6.10") != std::string::npos,
           "report row");

    std::printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
