// ShaderScope — scene setup for the Watch window, shared by the GPU code and the unit
// tests. Pure ISO C++20, no Windows headers: the galaxy-collision initial conditions, the
// neural-art network (a CPPN: compositional pattern-producing network) and FP16 helpers.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace ss::scenes {

// Small deterministic generator (same sequence as the design prototype), so a scene
// looks the same on every PC.
class Lcg {
public:
    explicit Lcg(std::uint32_t seed) : s_(seed) {}
    double Uniform();  // [0, 1)
    double Normal();   // Box-Muller, mean 0, sd 1

private:
    std::uint32_t s_;
};

// ---- Galaxy collision (N-body) ---------------------------------------------------------
// Two disk galaxies, each a heavy core plus stars in circular orbits, on a collision course.
// Units: G = 1, each galaxy has mass 1 (core 0.3, stars 0.7).
constexpr float kGalaxySoftening2 = 0.004f; // eps^2, same role as in the N-body benchmark
constexpr float kGalaxyStep = 0.01f;        // integration time step
constexpr float kGalaxyRestartTime = 16.0f; // the merger has settled by then
constexpr float kCoreMass = 0.3f;

struct GalaxyState {
    std::vector<std::array<float, 4>> pos; // x, y, z, mass
    std::vector<std::array<float, 4>> vel; // vx, vy, vz, 0
};
// `bodies` is rounded down to a multiple of 256 (the GPU tile size), minimum 512.
GalaxyState MakeGalaxyPair(std::uint32_t seed, unsigned bodies);
unsigned RoundBodies(unsigned bodies);

// ---- Neural art (CPPN) ---------------------------------------------------------------
// Per pixel: 8 input features of the pixel position -> 7 tanh layers of 128 -> 4 sigmoid
// outputs, which a pixel shader turns into colour. Animation: the first layer's bias moves
// along a slow path through an 8-dimensional latent space.
constexpr unsigned kCppnInputs = 8;
constexpr unsigned kCppnWidth = 128;
constexpr unsigned kCppnHidden = 6;  // 128 -> 128 layers after the first
constexpr unsigned kCppnOutputs = 4;
constexpr unsigned kCppnLatent = 8;
constexpr unsigned kCppnLayers = kCppnHidden + 2; // GEMMs per frame

struct Cppn {
    // Row-major K x N matrices, one per layer, in order: input, hidden..., output.
    std::vector<std::vector<float>> weights;
    std::vector<float> latent;   // kCppnLatent x kCppnWidth
    std::vector<float> freq;     // per latent dimension
    std::vector<float> phase;
};
Cppn MakeCppn(std::uint32_t seed);
// First-layer bias for animation time t (kCppnWidth values).
std::vector<float> CppnBias(const Cppn& net, double t);
// Input features for a width x height image: (width*height) x kCppnInputs, row-major.
std::vector<float> CppnFeatures(unsigned width, unsigned height);
// One pixel on the CPU (reference for tests).
std::array<float, kCppnOutputs> CppnPixel(const Cppn& net, const float* features, const std::vector<float>& bias);
// Multiply-add FLOPs of one frame (2 per multiply-add).
double CppnFlopsPerFrame(unsigned width, unsigned height);

// Colour palettes the shader uses: colour = a + b * cos(2 pi (c * x + d)).
struct Palette {
    const char* name;
    float a[3], b[3], c[3], d[3];
};
int PaletteCount();
const Palette& PaletteAt(int index);

// ---- IEEE 754 half precision ---------------------------------------------------------
std::uint16_t ToHalf(float f);
float FromHalf(std::uint16_t h);

} // namespace ss::scenes
