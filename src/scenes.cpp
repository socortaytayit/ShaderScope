// ShaderScope — Watch-window scene setup (see scenes.h). ISO C++20.
#include "scenes.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numbers>
#include <utility>

namespace ss::scenes {

double Lcg::Uniform() {
    s_ = s_ * 1664525u + 1013904223u;
    return static_cast<double>(s_ >> 8) / 16777216.0;
}

double Lcg::Normal() {
    const double u1 = std::max(Uniform(), 1e-7);
    const double u2 = Uniform();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * std::numbers::pi * u2);
}

unsigned RoundBodies(unsigned bodies) { return std::max(512u, bodies / 256u * 256u); }

namespace {

void AddGalaxy(Lcg& r, unsigned n, const std::array<double, 3>& center, const std::array<double, 3>& velocity,
               double tilt, GalaxyState& out) {
    constexpr double kStars = 1.0 - kCoreMass;
    constexpr double kScale = 0.25; // exponential disk scale length
    out.pos.push_back({static_cast<float>(center[0]), static_cast<float>(center[1]), static_cast<float>(center[2]),
                       kCoreMass});
    out.vel.push_back({static_cast<float>(velocity[0]), static_cast<float>(velocity[1]),
                       static_cast<float>(velocity[2]), 0.0f});
    const double ct = std::cos(tilt);
    const double st = std::sin(tilt);
    const float starMass = static_cast<float>(kStars / static_cast<double>(n - 1));
    for (unsigned i = 1; i < n; ++i) {
        const double rad = std::min(0.03 + -std::log(1.0 - r.Uniform() * 0.98) * kScale, 1.2);
        const double th = r.Uniform() * 2.0 * std::numbers::pi;
        const double z = (r.Uniform() - 0.5) * 0.04;
        // Circular speed from the mass inside the orbit (core + exponential disk).
        const double q = rad / kScale;
        const double enclosed = kCoreMass + kStars * (1.0 - std::exp(-q) * (1.0 + q));
        const double v = std::sqrt(enclosed / std::sqrt(rad * rad + kGalaxySoftening2));
        const double x = rad * std::cos(th);
        const double y = rad * std::sin(th);
        const double vx = -v * std::sin(th);
        const double vy = v * std::cos(th);
        // Tilt the disk about the x axis.
        out.pos.push_back({static_cast<float>(center[0] + x), static_cast<float>(center[1] + y * ct - z * st),
                           static_cast<float>(center[2] + y * st + z * ct), starMass});
        out.vel.push_back({static_cast<float>(velocity[0] + vx), static_cast<float>(velocity[1] + vy * ct),
                           static_cast<float>(velocity[2] + vy * st), 0.0f});
    }
}

} // namespace

GalaxyState MakeGalaxyPair(std::uint32_t seed, unsigned bodies) {
    const unsigned n = RoundBodies(bodies);
    GalaxyState s;
    s.pos.reserve(n);
    s.vel.reserve(n);
    Lcg r(seed);
    AddGalaxy(r, n / 2, {-1.1, -0.35, 0.0}, {0.22, 0.10, 0.0}, 0.5, s);
    AddGalaxy(r, n - n / 2, {1.1, 0.35, 0.0}, {-0.22, -0.10, 0.0}, -0.9, s);
    return s;
}

Cppn MakeCppn(std::uint32_t seed) {
    constexpr double kGainIn = 2.5, kGainHidden = 1.5, kGainOut = 3.0, kGainLatent = 1.5;
    Lcg r(seed);
    Cppn net;
    const auto matrix = [&](unsigned k, unsigned n, double gain) {
        std::vector<float> m(static_cast<std::size_t>(k) * n);
        const double scale = gain / std::sqrt(static_cast<double>(k));
        for (float& w : m) {
            w = static_cast<float>(r.Normal() * scale);
        }
        return m;
    };
    net.weights.push_back(matrix(kCppnInputs, kCppnWidth, kGainIn));
    for (unsigned i = 0; i < kCppnHidden; ++i) {
        net.weights.push_back(matrix(kCppnWidth, kCppnWidth, kGainHidden));
    }
    net.weights.push_back(matrix(kCppnWidth, kCppnOutputs, kGainOut));
    net.latent = matrix(kCppnLatent, kCppnWidth, kGainLatent);
    for (unsigned i = 0; i < kCppnLatent; ++i) {
        net.freq.push_back(static_cast<float>(0.05 + 0.25 * r.Uniform()));
        net.phase.push_back(static_cast<float>(r.Uniform() * 2.0 * std::numbers::pi));
    }
    return net;
}

std::vector<float> CppnBias(const Cppn& net, double t) {
    std::vector<float> bias(kCppnWidth, 0.0f);
    for (unsigned z = 0; z < kCppnLatent; ++z) {
        const double v = std::sin(t * net.freq[z] + net.phase[z]);
        for (unsigned j = 0; j < kCppnWidth; ++j) {
            bias[j] += static_cast<float>(v * net.latent[static_cast<std::size_t>(z) * kCppnWidth + j]);
        }
    }
    return bias;
}

std::vector<float> CppnFeatures(unsigned width, unsigned height) {
    std::vector<float> f(static_cast<std::size_t>(width) * height * kCppnInputs);
    const double aspect = static_cast<double>(width) / static_cast<double>(height);
    std::size_t o = 0;
    for (unsigned py = 0; py < height; ++py) {
        const double y = static_cast<double>(py) / (height - 1) * 2.0 - 1.0;
        for (unsigned px = 0; px < width; ++px) {
            const double x = (static_cast<double>(px) / (width - 1) * 2.0 - 1.0) * aspect;
            const double rr = std::sqrt(x * x + y * y);
            const double v[kCppnInputs] = {x,
                                           y,
                                           rr,
                                           std::sin(4 * x + 2 * y),
                                           std::cos(5 * y - 1.5 * x),
                                           std::sin(6 * rr),
                                           std::cos(3 * x * y),
                                           0.5};
            for (double e : v) {
                f[o++] = static_cast<float>(e);
            }
        }
    }
    return f;
}

std::array<float, kCppnOutputs> CppnPixel(const Cppn& net, const float* features, const std::vector<float>& bias) {
    std::vector<double> a(features, features + kCppnInputs);
    for (std::size_t layer = 0; layer < net.weights.size(); ++layer) {
        const std::vector<float>& w = net.weights[layer];
        const std::size_t k = a.size();
        const std::size_t n = w.size() / k;
        std::vector<double> next(n, 0.0);
        for (std::size_t j = 0; j < n; ++j) {
            double s = layer == 0 ? bias[j] : 0.0;
            for (std::size_t i = 0; i < k; ++i) {
                s += a[i] * w[i * n + j];
            }
            next[j] = layer + 1 == net.weights.size() ? 1.0 / (1.0 + std::exp(-s)) : std::tanh(s);
        }
        a = std::move(next);
    }
    std::array<float, kCppnOutputs> out{};
    for (unsigned i = 0; i < kCppnOutputs; ++i) {
        out[i] = static_cast<float>(a[i]);
    }
    return out;
}

double CppnFlopsPerFrame(unsigned width, unsigned height) {
    const double macs = static_cast<double>(kCppnInputs) * kCppnWidth +
                        static_cast<double>(kCppnHidden) * kCppnWidth * kCppnWidth +
                        static_cast<double>(kCppnWidth) * kCppnOutputs;
    return 2.0 * macs * width * height;
}

int PaletteCount() { return 3; }

const Palette& PaletteAt(int index) {
    static const Palette kPalettes[] = {
        {"Nebula", {0.5f, 0.5f, 0.5f}, {0.5f, 0.5f, 0.5f}, {1.0f, 1.0f, 1.0f}, {0.00f, 0.10f, 0.20f}},
        {"Aurora", {0.5f, 0.5f, 0.5f}, {0.5f, 0.5f, 0.5f}, {1.0f, 0.7f, 0.4f}, {0.00f, 0.15f, 0.20f}},
        {"Ember", {0.5f, 0.5f, 0.5f}, {0.5f, 0.5f, 0.5f}, {0.8f, 0.8f, 0.5f}, {0.00f, 0.20f, 0.50f}},
    };
    const int n = PaletteCount();
    return kPalettes[((index % n) + n) % n];
}

std::uint16_t ToHalf(float f) {
    std::uint32_t x = 0;
    std::memcpy(&x, &f, sizeof x);
    const std::uint32_t sign = (x >> 16) & 0x8000u;
    const std::uint32_t exp = (x >> 23) & 0xFFu;
    std::uint32_t mant = x & 0x7FFFFFu;
    if (exp == 0xFF) { // Inf / NaN
        return static_cast<std::uint16_t>(sign | 0x7C00u | (mant != 0 ? 0x200u : 0u));
    }
    const int e = static_cast<int>(exp) - 127 + 15;
    if (e >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7C00u);
    }
    if (e <= 0) { // subnormal half or zero
        if (e < -10) {
            return static_cast<std::uint16_t>(sign);
        }
        mant |= 0x800000u;
        const unsigned shift = static_cast<unsigned>(14 - e);
        std::uint32_t h = mant >> shift;
        const std::uint32_t rem = mant & ((1u << shift) - 1u);
        const std::uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1u) != 0)) {
            ++h;
        }
        return static_cast<std::uint16_t>(sign | h);
    }
    std::uint32_t h = (static_cast<std::uint32_t>(e) << 10) | (mant >> 13);
    const std::uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u) != 0)) {
        ++h; // may carry into the exponent, which is the correct rounding
    }
    return static_cast<std::uint16_t>(sign | h);
}

float FromHalf(std::uint16_t h) {
    const std::uint32_t sign = (static_cast<std::uint32_t>(h) & 0x8000u) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1Fu;
    std::uint32_t mant = h & 0x3FFu;
    std::uint32_t x = 0;
    if (exp == 0) {
        if (mant == 0) {
            x = sign;
        } else { // subnormal: normalise
            int e = -1;
            do {
                ++e;
                mant <<= 1;
            } while ((mant & 0x400u) == 0);
            x = sign | (static_cast<std::uint32_t>(127 - 15 - e) << 23) | ((mant & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        x = sign | 0x7F800000u | (mant << 13);
    } else {
        x = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f = 0;
    std::memcpy(&f, &x, sizeof f);
    return f;
}

} // namespace ss::scenes

// ======================================================================================
// Scenes added in 1.4.0
// ======================================================================================
namespace ss::scenes {

void LearnFeatures(float x, float y, float* out) {
    out[0] = x;
    out[1] = y;
    for (unsigned k = 0; k < kLearnOctaves; ++k) {
        const float f = static_cast<float>(std::numbers::pi * 0.5 * static_cast<double>(1u << k));
        out[2 + 4 * k] = std::sin(f * x);
        out[3 + 4 * k] = std::cos(f * x);
        out[4 + 4 * k] = std::sin(f * y);
        out[5 + 4 * k] = std::cos(f * y);
    }
}

LearnLayout MakeLearnLayout() {
    LearnLayout l{};
    const unsigned in[kLearnLayers] = {kLearnInputs, kLearnWidth, kLearnWidth, kLearnWidth};
    const unsigned out[kLearnLayers] = {kLearnWidth, kLearnWidth, kLearnWidth, 3};
    unsigned off = 0;
    for (unsigned i = 0; i < kLearnLayers; ++i) {
        l.in[i] = in[i];
        l.out[i] = out[i];
        l.weight[i] = off;
        off += in[i] * out[i];
        l.bias[i] = off;
        off += out[i];
    }
    l.count = off;
    return l;
}

std::vector<float> LearnInitialParameters(std::uint32_t seed) {
    const LearnLayout l = MakeLearnLayout();
    std::vector<float> p(l.count, 0.0f);
    Lcg r(seed);
    for (unsigned i = 0; i < kLearnLayers; ++i) {
        const double scale = std::sqrt(2.0 / l.in[i]);
        for (unsigned j = 0; j < l.in[i] * l.out[i]; ++j) {
            p[l.weight[i] + j] = static_cast<float>(r.Normal() * scale);
        }
    }
    return p;
}

double LearnFlopsForward(unsigned rows) {
    const LearnLayout l = MakeLearnLayout();
    double macs = 0;
    for (unsigned i = 0; i < kLearnLayers; ++i) {
        macs += static_cast<double>(l.in[i]) * l.out[i];
    }
    return 2.0 * macs * rows;
}

double LearnFlopsPerStep(unsigned batch) { return 3.0 * LearnFlopsForward(batch); }

float AdamStepSize(float lr, float beta1, float beta2, unsigned t) {
    const double b1 = 1.0 - std::pow(static_cast<double>(beta1), static_cast<double>(t));
    const double b2 = 1.0 - std::pow(static_cast<double>(beta2), static_cast<double>(t));
    return static_cast<float>(lr * std::sqrt(b2) / b1);
}

double Psnr(double mse) { return mse <= 1e-12 ? 99.0 : 10.0 * std::log10(1.0 / mse); }

WaterSetup MakeDamBreak(unsigned particles) {
    constexpr float kDamW = 1.1f, kDamH = 1.45f, kInset = 0.02f;
    WaterSetup s;
    s.spacing = std::sqrt(kDamW * kDamH / static_cast<float>(std::max(particles, 16u)));
    s.radius = 2.0f * s.spacing;
    Lcg r(99);
    for (float y = kInset + s.spacing * 0.5f; y < kInset + kDamH; y += s.spacing) {
        for (float x = kInset + s.spacing * 0.5f; x < kInset + kDamW; x += s.spacing) {
            const float jx = static_cast<float>((r.Uniform() - 0.5) * 0.02) * s.spacing;
            const float jy = static_cast<float>((r.Uniform() - 0.5) * 0.02) * s.spacing;
            s.pos.push_back({x + jx, y + jy});
        }
    }
    return s;
}

std::uint32_t Hash32(std::uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

std::array<std::uint32_t, 4> SandBlock(std::array<std::uint32_t, 4> c, std::uint32_t rnd) {
    // Indices: 0 top-left, 1 top-right, 2 bottom-left, 3 bottom-right.
    const auto grain = [&](int i) { return SandMaterial(c[i]) == kSandGrain; };
    const auto empty = [&](int i) { return c[i] == kSandEmpty; };
    // Fall straight down.
    if (grain(0) && empty(2)) {
        std::swap(c[0], c[2]);
    }
    if (grain(1) && empty(3)) {
        std::swap(c[1], c[3]);
    }
    // Slide diagonally off a support, most of the time (gives a natural pile angle).
    const bool slide = ((rnd >> 1) & 3u) != 0;
    const auto left = [&] {
        if (slide && grain(1) && empty(2) && !empty(3)) {
            std::swap(c[1], c[2]);
        }
    };
    const auto right = [&] {
        if (slide && grain(0) && empty(3) && !empty(2)) {
            std::swap(c[0], c[3]);
        }
    };
    if ((rnd & 1u) != 0) {
        left();
        right();
    } else {
        right();
        left();
    }
    return c;
}

const std::array<ClothLink, kClothLinks>& ClothLinkOffsets() {
    // Opposite links are pairs (k, k ^ 1).
    static const std::array<ClothLink, kClothLinks> kLinks = {{{1, 0},
                                                                {-1, 0},
                                                                {0, 1},
                                                                {0, -1},
                                                                {1, 1},
                                                                {-1, -1},
                                                                {1, -1},
                                                                {-1, 1},
                                                                {2, 0},
                                                                {-2, 0},
                                                                {0, 2},
                                                                {0, -2}}};
    return kLinks;
}

float ClothRestLength(int link, float spacing) {
    const ClothLink& l = ClothLinkOffsets()[static_cast<std::size_t>(link)];
    return spacing * std::sqrt(static_cast<float>(l.dx * l.dx + l.dy * l.dy));
}

std::vector<RtSphere> RtSpheres(double t) {
    std::vector<RtSphere> s;
    s.push_back({0.0f, 1.2f, 0.0f, 1.2f, 1, 0.95f, 0.95f, 0.95f}); // centre mirror
    static const float kColours[8][3] = {{0.90f, 0.25f, 0.30f}, {0.95f, 0.75f, 0.30f}, {0.30f, 0.65f, 0.95f},
                                         {0.35f, 0.85f, 0.45f}, {0.85f, 0.45f, 0.95f}, {0.95f, 0.55f, 0.20f},
                                         {0.30f, 0.90f, 0.85f}, {0.92f, 0.92f, 0.92f}};
    static const int kMaterials[8] = {0, 3, 2, 0, 1, 0, 2, 3};
    for (int i = 0; i < 8; ++i) {
        const double a = t * 0.25 + i * std::numbers::pi / 4.0;
        const double bounce = std::fabs(std::sin(t * 1.7 + i * 0.9)) * 0.9;
        const float r = 0.55f;
        s.push_back({static_cast<float>(3.1 * std::cos(a)), static_cast<float>(r + bounce),
                     static_cast<float>(3.1 * std::sin(a)), r, kMaterials[i], kColours[i][0], kColours[i][1],
                     kColours[i][2]});
    }
    for (int i = 0; i < 3; ++i) {
        const double a = -t * 0.6 + i * 2.0 * std::numbers::pi / 3.0;
        s.push_back({static_cast<float>(1.95 * std::cos(a)), 0.3f, static_cast<float>(1.95 * std::sin(a)), 0.3f,
                     i == 1 ? 2 : 0, 0.95f, 0.95f, 0.98f});
    }
    return s;
}

void Icosphere(int subdivisions, std::vector<float>& vertices, std::vector<std::uint32_t>& indices) {
    const float p = (1.0f + std::sqrt(5.0f)) / 2.0f;
    std::vector<std::array<float, 3>> v = {{-1, p, 0}, {1, p, 0},  {-1, -p, 0}, {1, -p, 0}, {0, -1, p},  {0, 1, p},
                                           {0, -1, -p}, {0, 1, -p}, {p, 0, -1}, {p, 0, 1},  {-p, 0, -1}, {-p, 0, 1}};
    std::vector<std::uint32_t> f = {0, 11, 5, 0, 5,  1,  0, 1, 7, 0, 7,  10, 0, 10, 11, 1, 5, 9, 5, 11,
                                    4, 11, 10, 2, 10, 7, 6, 7, 1, 8, 3,  9,  4, 3,  4,  2, 3, 2, 6, 3,
                                    6, 8,  3,  8, 9,  4, 9, 5, 2, 4, 11, 6,  2, 10, 8,  6, 7, 9, 8, 1};
    const auto normalise = [](std::array<float, 3> a) {
        const float l = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
        return std::array<float, 3>{a[0] / l, a[1] / l, a[2] / l};
    };
    for (auto& a : v) {
        a = normalise(a);
    }
    for (int s = 0; s < subdivisions; ++s) {
        std::vector<std::uint32_t> next;
        std::vector<std::pair<std::uint64_t, std::uint32_t>> cache;
        const auto mid = [&](std::uint32_t a, std::uint32_t b) {
            const std::uint64_t key = (static_cast<std::uint64_t>(std::min(a, b)) << 32) | std::max(a, b);
            for (const auto& [k, idx] : cache) {
                if (k == key) {
                    return idx;
                }
            }
            v.push_back(normalise({(v[a][0] + v[b][0]) / 2, (v[a][1] + v[b][1]) / 2, (v[a][2] + v[b][2]) / 2}));
            const auto idx = static_cast<std::uint32_t>(v.size() - 1);
            cache.emplace_back(key, idx);
            return idx;
        };
        for (std::size_t i = 0; i < f.size(); i += 3) {
            const std::uint32_t a = f[i], b = f[i + 1], c = f[i + 2];
            const std::uint32_t ab = mid(a, b), bc = mid(b, c), ca = mid(c, a);
            next.insert(next.end(), {a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca});
        }
        f = std::move(next);
    }
    vertices.clear();
    for (const auto& a : v) {
        vertices.insert(vertices.end(), a.begin(), a.end());
    }
    indices = std::move(f);
}

} // namespace ss::scenes
