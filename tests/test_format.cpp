// ShaderScope — unit tests for the pure formatting helpers (ISO C++20, any platform).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <string>

#include "format.h"
#include "scenes.h"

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
    const auto near = [](double got, double want) { return std::fabs(got - want) <= std::fabs(want) * 0.001; };
    Expect(near(PeakFp32(1920, 1680), 6.4512e12), "FP32 peak 2060 @1680");
    Expect(CoresPerSm("Turing") == 64 && CoresPerSm("Ampere") == 128 && CoresPerSm("Blackwell") == 128,
           "cores per SM");
    Expect(CoresPerSm("Unknown") == 0, "cores per SM unknown");
    Expect(near(PeakTensorFp16(1920, "Turing", 1680), 30.0 * 1024 * 1680e6), "Tensor peak 2060");
    Expect(near(PeakTensorFp16(16384, "Ada Lovelace", 2520), 128.0 * 1024 * 2520e6), "Tensor peak 4090");
    Expect(PeakTensorFp16(1280, "Pascal", 1700) == 0, "Pascal has no Tensor cores");
    Expect(near(PeakBandwidth(7000, 192), 336e9), "bandwidth 2060 stock");
    Expect(near(PeakBandwidth(7752, 192), 372.096e9), "bandwidth 2060 memory OC");

    // INT8 peaks: RTX 2060 (Turing, 1,920 cores = 30 SMs) at 1,680 MHz.
    Expect(near(PeakInt8Dp4a(1920, "Turing", 1680), 30.0 * 512 * 1680e6), "int8 dp4a peak rtx 2060");
    Expect(near(PeakTensorInt8(1920, "Turing", 1680), 2.0 * 30 * 1024 * 1680e6), "int8 tensor peak rtx 2060");
    Expect(PeakInt8Dp4a(1920, "Pascal", 1680) == 0 && PeakTensorInt8(2560, "Pascal", 1600) == 0,
           "int8 peaks unknown before Turing");

    // Board power lines.
    Expect(PowerLine(112.4, 158.2, 6.55e12, true), "112 W avg \xC2\xB7 158 W peak \xC2\xB7 58.3 GFLOPS/W", "power line flops");
    Expect(PowerLine(50, 60, 7.5e12, true), "50 W avg \xC2\xB7 60 W peak \xC2\xB7 150 GFLOPS/W", "power line >=100 no decimals");
    Expect(PowerLine(120, 130, 334.1, false), "120 W avg \xC2\xB7 130 W peak \xC2\xB7 2.78 GB/s per W", "power line bandwidth");
    Expect(PowerLine(0, 0, 1e12, true), "", "power line without power");
    Expect(PowerLine(100, 0, 0, true), "100 W avg", "power line avg only");
    Expect(PowerLimitLine(161.6, 160), "Peak board power 162 W of 160 W limit (101%)", "power limit line");
    Expect(PowerLimitLine(90, 0), "Peak board power 90 W", "power limit unknown");
    Expect(PowerLimitLine(0, 160), "", "power limit nothing measured");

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

    // Watch scenes: generator, FP16, galaxy and neural-art setup match the design prototype.
    {
        using namespace ss::scenes;
        Lcg r(1234);
        const double u0 = r.Uniform(), u1 = r.Uniform(), u2 = r.Uniform();
        Expect(near(u0, 0.7143076658248901) && near(u1, 0.2070130705833435) && near(u2, 0.7495418190956116),
               "lcg sequence");
        Expect(std::fabs(r.Normal() - 0.4800106939383277) < 1e-9, "lcg normal");

        Expect(ToHalf(1.0f) == 0x3C00 && ToHalf(0.5f) == 0x3800 && ToHalf(-2.0f) == 0xC000, "half basics");
        Expect(ToHalf(65504.0f) == 0x7BFF && ToHalf(1e6f) == 0x7C00, "half max / overflow");
        Expect(ToHalf(0.0f) == 0 && ToHalf(5.96046448e-8f) == 0x0001, "half zero / smallest subnormal");
        Expect(FromHalf(0x3555) > 0.333f && FromHalf(0x3555) < 0.3334f, "half 1/3");
        bool roundTrip = true;
        for (unsigned bits = 0; bits < 0x7C00; ++bits) {
            roundTrip = roundTrip && ToHalf(FromHalf(static_cast<std::uint16_t>(bits))) == bits;
        }
        Expect(roundTrip, "half round-trip of every finite value");

        const GalaxyState g = MakeGalaxyPair(7, 4100);
        Expect(g.pos.size() == 4096 && g.vel.size() == 4096, "galaxy bodies rounded to 256");
        Expect(RoundBodies(100) == 512, "galaxy minimum bodies");
        double mass = 0;
        for (const auto& p : g.pos) {
            mass += p[3];
        }
        Expect(std::fabs(mass - 2.0) < 1e-3, "galaxy total mass 2");
        Expect(g.pos[0][3] == kCoreMass && g.pos[2048][3] == kCoreMass, "galaxy cores");
        Expect(g.pos[0][0] < -1.0f && g.pos[2048][0] > 1.0f, "galaxies start apart");

        const Cppn net = MakeCppn(1234);
        Expect(net.weights.size() == kCppnLayers, "cppn layer count");
        Expect(net.weights[0].size() == 8 * 128 && net.weights.back().size() == 128 * 4, "cppn shapes");
        Expect(std::fabs(net.weights[0][0] - 0.19345849752426147) < 1e-6 &&
                   std::fabs(net.weights.back()[127 * 4 + 3] - -0.42723801732063293) < 1e-6,
               "cppn weights match prototype");
        const std::vector<float> bias = CppnBias(net, 3.0);
        Expect(std::fabs(bias[0] - -0.7442941581848092) < 1e-4 && std::fabs(bias[127] - -0.3098327581333024) < 1e-4,
               "cppn bias");
        const double x = 0.3, y = -0.4, rr = std::sqrt(x * x + y * y);
        const float f[8] = {static_cast<float>(x), static_cast<float>(y), static_cast<float>(rr),
                            static_cast<float>(std::sin(4 * x + 2 * y)), static_cast<float>(std::cos(5 * y - 1.5 * x)),
                            static_cast<float>(std::sin(6 * rr)), static_cast<float>(std::cos(3 * x * y)), 0.5f};
        const auto px = CppnPixel(net, f, bias);
        Expect(std::fabs(px[0] - 0.16688720) < 2e-4 && std::fabs(px[1] - 0.36204604) < 2e-4 &&
                   std::fabs(px[2] - 0.28412748) < 2e-4 && std::fabs(px[3] - 0.93630498) < 2e-4,
               "cppn pixel matches prototype");
        const std::vector<float> feat = CppnFeatures(16, 9);
        Expect(feat.size() == 16 * 9 * 8, "cppn features size");
        Expect(near(feat[0], -16.0 / 9.0) && near(feat[1], -1.0) && feat[7] == 0.5f, "cppn first pixel features");
        Expect(near(CppnFlopsPerFrame(960, 540), 2.0 * 99840 * 960 * 540), "cppn flops per frame");
        Expect(std::string(PaletteAt(0).name) == "Nebula" && std::string(PaletteAt(-1).name) == "Ember",
               "palette wrap");
    }

    // Scenes added in 1.4.0.
    {
        using namespace ss::scenes;
        // AI learns: features, parameter layout, initialisation, Adam, PSNR.
        float f[kLearnInputs];
        LearnFeatures(0.25f, -0.5f, f);
        Expect(f[0] == 0.25f && f[1] == -0.5f, "learn features keep x, y");
        Expect(std::fabs(f[2] - std::sin(0.5f * 3.14159265f * 0.25f)) < 1e-5f &&
                   std::fabs(f[5] - std::cos(0.5f * 3.14159265f * -0.5f)) < 1e-5f,
               "learn features octave 0");
        Expect(std::fabs(f[kLearnInputs - 4] - std::sin(256.0f * 3.14159265f * 0.25f)) < 1e-3f, "learn features octave 9");
        const LearnLayout l = MakeLearnLayout();
        Expect(l.count == 42 * 128 + 128 + 2 * (128 * 128 + 128) + 128 * 3 + 3, "learn parameter count");
        Expect(l.bias[3] + 3 == l.count && l.weight[1] == 42 * 128 + 128, "learn offsets");
        const std::vector<float> p = LearnInitialParameters(5);
        double sq = 0;
        for (unsigned i = 0; i < 128 * 128; ++i) {
            sq += static_cast<double>(p[l.weight[1] + i]) * p[l.weight[1] + i];
        }
        Expect(std::fabs(sq / (128 * 128) - 2.0 / 128) < 0.002, "learn He initialisation variance");
        Expect(p[l.bias[0]] == 0.0f && p[l.bias[3] + 2] == 0.0f, "learn biases start at zero");
        Expect(near(LearnFlopsForward(1), 2.0 * 38528), "learn forward flops");
        Expect(std::fabs(AdamStepSize(1e-3f, 0.9f, 0.99f, 1) - 1e-3f * std::sqrt(0.01f) / 0.1f) < 1e-7f,
               "adam bias correction step 1");
        Expect(std::fabs(AdamStepSize(1e-3f, 0.9f, 0.99f, 100000) - 1e-3f) < 1e-6f, "adam step size converges to lr");
        Expect(near(Psnr(0.001), 30.0) && Psnr(0) == 99.0, "psnr");

        // Water: dam break layout.
        const WaterSetup w = MakeDamBreak(20000);
        Expect(w.pos.size() > 19000 && w.pos.size() < 21500, "water particle count near request");
        Expect(near(w.radius, 2.0 * w.spacing), "water radius = 2 x spacing");
        bool inside = true;
        for (const auto& q : w.pos) {
            inside = inside && q[0] > 0 && q[0] < kWaterWidth && q[1] > 0 && q[1] < kWaterHeight;
        }
        Expect(inside, "water starts inside the tank");

        // Sand: the block rule only moves grains, never creates or destroys them, and walls stay.
        bool conserved = true, wallsStay = true;
        for (std::uint32_t pattern = 0; pattern < 81; ++pattern) {
            std::array<std::uint32_t, 4> b{};
            std::uint32_t x = pattern;
            for (auto& cell : b) {
                const std::uint32_t m = x % 3;
                x /= 3;
                cell = m == 0 ? kSandEmpty : m == 1 ? (kSandGrain | 0x1200u) : kSandWall;
            }
            for (std::uint32_t rnd = 0; rnd < 8; ++rnd) {
                const auto o = SandBlock(b, rnd);
                auto sb = b, so = o;
                std::sort(sb.begin(), sb.end());
                std::sort(so.begin(), so.end());
                conserved = conserved && sb == so;
                for (int i = 0; i < 4; ++i) {
                    wallsStay = wallsStay && ((b[i] == kSandWall) == (o[i] == kSandWall));
                }
            }
        }
        Expect(conserved, "sand: grains are conserved in every block");
        Expect(wallsStay, "sand: walls never move");
        const auto fall = SandBlock({kSandGrain, kSandEmpty, kSandEmpty, kSandEmpty}, 0);
        Expect(fall[0] == kSandEmpty && fall[2] == kSandGrain, "sand: a grain falls");
        const auto slide = SandBlock({kSandGrain, kSandEmpty, kSandWall, kSandEmpty}, 2);
        Expect(slide[3] == kSandGrain && slide[0] == kSandEmpty, "sand: a grain slides off a support");
        const auto rest = SandBlock({kSandGrain, kSandEmpty, kSandWall, kSandEmpty}, 0);
        Expect(rest[0] == kSandGrain, "sand: sometimes a grain stays (pile angle)");
        Expect(Hash32(1) != Hash32(2) && Hash32(0) == Hash32(0), "hash");

        // Cloth links come in opposite pairs.
        bool pairs = true;
        for (int k = 0; k < kClothLinks; ++k) {
            const ClothLink a = ClothLinkOffsets()[static_cast<std::size_t>(k)];
            const ClothLink b = ClothLinkOffsets()[static_cast<std::size_t>(k ^ 1)];
            pairs = pairs && a.dx == -b.dx && a.dy == -b.dy;
        }
        Expect(pairs, "cloth links pair with their opposite");
        Expect(near(ClothRestLength(4, 0.1f), 0.1414214) && near(ClothRestLength(8, 0.1f), 0.2), "cloth rest lengths");

        // Ray tracing: geometry and an animation without overlapping spheres.
        std::vector<float> verts;
        std::vector<std::uint32_t> idx;
        Icosphere(3, verts, idx);
        Expect(idx.size() == 1280 * 3 && verts.size() == 642 * 3, "icosphere 3 subdivisions");
        bool unit = true;
        for (std::size_t i = 0; i < verts.size(); i += 3) {
            unit = unit && std::fabs(verts[i] * verts[i] + verts[i + 1] * verts[i + 1] + verts[i + 2] * verts[i + 2] - 1) < 1e-5f;
        }
        Expect(unit, "icosphere vertices on the unit sphere");
        bool apart = true, aboveFloor = true;
        for (double t = 0; t < 60; t += 0.37) {
            const auto sp = RtSpheres(t);
            for (std::size_t i = 0; i < sp.size(); ++i) {
                aboveFloor = aboveFloor && sp[i].y - sp[i].radius >= -1e-4f;
                for (std::size_t j = i + 1; j < sp.size(); ++j) {
                    const float dx = sp[i].x - sp[j].x, dy = sp[i].y - sp[j].y, dz = sp[i].z - sp[j].z;
                    apart = apart && std::sqrt(dx * dx + dy * dy + dz * dz) > sp[i].radius + sp[j].radius;
                }
            }
        }
        Expect(apart, "ray-traced spheres never overlap");
        // INT8 quantisation.
        const std::int8_t q4[4] = {1, -2, 127, -127};
        Expect(PackInt8(q4) == 0x817FFE01u, "int8 pack order (lowest byte first)");
        Expect(Dot4AddI8(PackInt8(q4), PackInt8(q4), 5) == 5 + 1 + 4 + 16129 + 16129, "dot4add reference");
        Expect(QuantizeValue(0.5f, 1.0f / 127) == 64 && QuantizeValue(9.0f, 0.01f) == 127 &&
                   QuantizeValue(-9.0f, 0.01f) == -127,
               "int8 rounding and clamping");
        {
            const Cppn net = MakeCppn(1234);
            const Int8Layer L = QuantizeInt8(net.weights[1], 128, 128);
            Expect(L.packed.size() == 128 * 32, "int8 layer packed size");
            float worst = 0;
            for (unsigned r = 0; r < 128; ++r) {
                for (unsigned c = 0; c < 128; ++c) {
                    const std::uint32_t word = L.packed[c * 32 + r / 4];
                    const auto qv = static_cast<std::int8_t>((word >> (8 * (r % 4))) & 0xFFu);
                    worst = std::max(worst, std::fabs(static_cast<float>(qv) * L.scale - net.weights[1][r * 128 + c]));
                }
            }
            Expect(worst <= L.scale * 0.5f + 1e-6f, "int8 dequantisation error within half a step");
            // A quantised dot product matches the float one closely.
            std::int8_t a8[128];
            float af[128];
            for (int i = 0; i < 128; ++i) {
                af[i] = std::tanh(0.03f * static_cast<float>(i - 64));
                a8[i] = QuantizeValue(af[i], 1.0f / 127);
            }
            std::int32_t acc = 0;
            for (int i = 0; i < 32; ++i) {
                acc = Dot4AddI8(PackInt8(a8 + 4 * i), L.packed[7 * 32 + i], acc);
            }
            double ref = 0;
            for (int i = 0; i < 128; ++i) {
                ref += af[i] * net.weights[1][static_cast<std::size_t>(i) * 128 + 7];
            }
            Expect(std::fabs(acc * (L.scale / 127.0) - ref) < 0.05 * (1 + std::fabs(ref)), "int8 dot product ~ float");
        }

        bool placesOk = RtPlaceCount() == 4;
        for (int place = 0; place < RtPlaceCount(); ++place) {
            const auto objs = RtObjects(place, 3.7);
            placesOk = placesOk && !objs.empty() && objs.size() <= kRtMaxObjects && objs[0].kind == 0;
            for (const auto& ob : objs) {
                placesOk = placesOk && std::isfinite(ob.x) && std::isfinite(ob.y) && std::isfinite(ob.z) && (ob.kind == 0 || (ob.sx > 0 &&
                           ob.sy > 0 && ob.sz > 0));
            }
            const RtPlace& pl = RtPlaceAt(place);
            placesOk = placesOk && pl.bounces >= 1 && std::fabs(pl.sun[0] * pl.sun[0] + pl.sun[1] * pl.sun[1] +
                                                                pl.sun[2] * pl.sun[2] - 1.0f) < 1e-4f;
        }
        Expect(placesOk, "ray tracing places: valid objects, floor first, unit sun");
        Expect(RtObjects(2, 0).size() > 700, "city has hundreds of buildings");
        Expect(RtObjects(3, 0).size() == 401, "crystal garden has 400 spheres");
        Expect(aboveFloor, "ray-traced spheres stay above the floor");
    }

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
