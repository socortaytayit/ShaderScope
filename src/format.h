// ShaderScope — pure formatting helpers (no Windows headers, unit-tested on any platform).
// ISO C++20.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ss {

// One "Name: Value" line, grouped into sections and pages (tabs).
struct Row {
    std::string name;
    std::string value;
};

struct Section {
    std::string title;
    std::vector<Row> rows;
};

struct Page {
    std::string title;
    std::vector<Section> sections;
};

// D3D_SHADER_MODEL encodes major.minor as 0xMm ("6.10" = 0x6a).
std::string ShaderModelName(unsigned value);

// D3D_FEATURE_LEVEL encodes major/minor in bits 12-15 / 8-11 ("12_2" = 0xc200).
std::string FeatureLevelName(unsigned value);

// Tier enums come in a few encodings.
enum class TierStyle {
    Plain,       // 0 = Not supported, n = Tier n
    PlainFromOne,// n = Tier n (no "not supported" value, e.g. resource binding)
    Decimal,     // 0 = Not supported, 10 = Tier 1.0, 11 = Tier 1.1
    Hundredths,  // 0 = Not supported, 90 = Tier 0.9, 100 = Tier 1.0 (sampler feedback)
    Hex,         // 0 = Not supported, 0x10 = Tier 1.0 (linear algebra)
    ZeroIsTier0, // 0 = Tier 0, n = Tier n (render passes, shared resources)
};
std::string TierName(int value, TierStyle style);

std::string YesNo(bool value);
std::string Bytes(std::uint64_t bytes);          // "6,144 MB" / "8.0 GB"
std::string MegaBytes(std::uint64_t bytes);      // "6144 MB"
std::string Hex4(unsigned value);                // "10DE"
std::string Hex8(std::uint32_t value);           // "19DA10DE"
std::string WithThousands(std::uint64_t value);  // "1,920"

// Driver version from DXGI's UMD LARGE_INTEGER (e.g. 32.0.16.3505).
std::string DriverVersionString(std::uint64_t umd);
// NVIDIA marketing version from the UMD version: 32.0.16.3505 -> "635.05".
std::string NvidiaVersionFromUmd(std::uint64_t umd);

std::string VendorName(unsigned vendorId);
// Board partner from the PCI subsystem vendor ID (low 16 bits of DXGI SubSysId).
std::string SubvendorName(unsigned subvendorId);

// PCIe DEVPKEY link speed (1 = Gen1 ... 6 = Gen6) -> "PCIe 4.0 (16 GT/s)".
std::string PcieGenName(unsigned speed);

// Formats a percentage/temperature etc. with fixed decimals.
std::string Fixed(double value, int decimals, const std::string& unit);

// Text report of all pages, used by --report and "Save Report".
std::string RenderReport(const std::string& header, const std::vector<Page>& pages);

} // namespace ss
