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

// ---- INT8 quantisation (INT8 scene) ---------------------------------------------------------
// A K x N weight matrix (row-major, as in Cppn) quantised symmetrically to signed 8 bits:
// w ~= q * scale, q in [-127, 127]. Packed for dot4add_i8packed: for each output column n,
// K/4 words; byte j (lowest first) of word i holds row 4i + j.
struct Int8Layer {
    float scale = 0;
    unsigned k = 0, n = 0;
    std::vector<std::uint32_t> packed; // n * (k / 4)
};
Int8Layer QuantizeInt8(const std::vector<float>& w, unsigned k, unsigned n);
std::int8_t QuantizeValue(float v, float scale); // round to nearest, clamp to [-127, 127]
std::uint32_t PackInt8(const std::int8_t q[4]);
// Reference for the GPU's dot4add_i8packed: acc + sum of the four signed byte products.
std::int32_t Dot4AddI8(std::uint32_t a, std::uint32_t b, std::int32_t acc);

// ---- IEEE 754 half precision ---------------------------------------------------------
std::uint16_t ToHalf(float f);
float FromHalf(std::uint16_t h);

// ---- AI learns to draw (network trained live) ----------------------------------------
// Input: pixel position plus sin/cos at kLearnOctaves frequencies ("Fourier features"),
// so a small network can learn sharp edges. Network: inputs -> 3 x 128 ReLU -> 3 sigmoid.
constexpr unsigned kLearnOctaves = 10;
constexpr unsigned kLearnInputs = 2 + 4 * kLearnOctaves; // 42
constexpr unsigned kLearnWidth = 128;
constexpr unsigned kLearnLayers = 4;
// Features of one point (x in [-aspect, aspect], y in [-1, 1]); out has kLearnInputs values.
void LearnFeatures(float x, float y, float* out);
// Parameter layout: all weights and biases in one array; offsets of each tensor.
struct LearnLayout {
    unsigned in[kLearnLayers], out[kLearnLayers];
    unsigned weight[kLearnLayers], bias[kLearnLayers]; // offsets into the parameter array
    unsigned count;                                     // total parameters
};
LearnLayout MakeLearnLayout();
// He-initialised weights, zero biases.
std::vector<float> LearnInitialParameters(std::uint32_t seed);
// FLOPs of one training step (forward + backward) for a batch.
double LearnFlopsPerStep(unsigned batch);
double LearnFlopsForward(unsigned rows);
// Adam step size with bias correction for step t (1-based).
float AdamStepSize(float lr, float beta1, float beta2, unsigned t);
double Psnr(double mse); // dB for values in [0, 1]

// ---- Water (particle fluid) ------------------------------------------------------------
constexpr float kWaterWidth = 3.2f;
constexpr float kWaterHeight = 1.8f;
struct WaterSetup {
    float spacing = 0;   // particle spacing
    float radius = 0;    // interaction radius h (= 2 x spacing)
    std::vector<std::array<float, 2>> pos;
};
// A block of water ("dam") on the left of the tank, about `particles` particles.
WaterSetup MakeDamBreak(unsigned particles);

// ---- Sand (falling-sand cellular automaton) ---------------------------------------------
// Cell: 0 empty; low byte = material; bits 8.. = colour data. Updated in 2 x 2 blocks
// (Margolus neighbourhood) so each block is independent: grains only swap places, so sand
// is never created or destroyed.
constexpr std::uint32_t kSandEmpty = 0;
constexpr std::uint32_t kSandGrain = 1;
constexpr std::uint32_t kSandWall = 2;
inline std::uint32_t SandMaterial(std::uint32_t cell) { return cell & 0xFFu; }
// The block rule, shared with the GPU shader: cells top-left, top-right, bottom-left,
// bottom-right (y grows downward); `rnd` is any random 32-bit value.
std::array<std::uint32_t, 4> SandBlock(std::array<std::uint32_t, 4> c, std::uint32_t rnd);
std::uint32_t Hash32(std::uint32_t x);

// ---- Cloth ---------------------------------------------------------------------------------
// Each particle links to up to 12 neighbours: 4 structural, 4 shear, 4 bend.
constexpr int kClothLinks = 12;
struct ClothLink {
    int dx, dy;
};
const std::array<ClothLink, kClothLinks>& ClothLinkOffsets();
float ClothRestLength(int link, float spacing);
constexpr float kClothTearStretch = 1.9f; // a link breaks when stretched beyond this

// ---- Ray tracing --------------------------------------------------------------------------
struct RtSphere {
    float x, y, z, radius;
    int material; // 0 diffuse, 1 mirror, 2 glass, 3 gold
    float r, g, b;
};
// The animated scene at time t (seconds).
std::vector<RtSphere> RtSpheres(double t);
// Places for the ray tracing scene. Objects: the floor (kind 0, a plane at y), spheres
// (kind 1, radius sx) and boxes (kind 2, half extents sx, sy, sz).
// Materials: 0 paint, 1 mirror, 2 glass, 3 gold, 4 glossy (half mirror, tinted).
struct RtObject {
    int kind;
    float x, y, z;
    float sx, sy, sz;
    int material;
    float r, g, b;
};
struct RtPlace {
    const char* name;
    const char* about;
    unsigned bounces;    // default bounce limit
    float target[3];     // camera looks here
    float distance;      // camera distance
    float pitch;         // camera elevation (radians)
    float sun[3];        // direction to the sun (normalised)
};
constexpr unsigned kRtMaxObjects = 2048;
int RtPlaceCount();
const RtPlace& RtPlaceAt(int place);
std::vector<RtObject> RtObjects(int place, double t); // object 0 is always the floor
// Unit icosphere (radius 1): vertices xyz, triangle indices.
void Icosphere(int subdivisions, std::vector<float>& vertices, std::vector<std::uint32_t>& indices);

} // namespace ss::scenes
