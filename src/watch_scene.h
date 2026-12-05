// ShaderScope — framework for the Watch window's scenes added in 1.4.0 (AI learns, Water,
// Sand, Ray tracing, Cloth). The viewer (watch.cpp) owns the window, swap chain and HUD; a
// scene simulates, draws into the frame and describes itself for the HUD.
#pragma once

#include <windows.h>
#include <d3d11.h>
#include <d3dcommon.h>

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include "comptr.h"
#include "gpu_info.h"

namespace ss::watch {

using CompileFn =
    std::function<ComPtr<ID3DBlob>(const char* source, const char* entry, const char* target, std::string& why)>;

struct Gpu {
    ID3D11Device* dev = nullptr;
    ID3D11DeviceContext* ctx = nullptr;
    CompileFn compile;
    const AdapterInfo* adapter = nullptr;
    bool software = false; // WARP / Basic Render Driver: scenes use small sizes
};

struct Frame {
    ID3D11RenderTargetView* back = nullptr;   // B8G8R8A8 back buffer
    ID3D11RenderTargetView* hdrRtv = nullptr; // R16G16B16A16_FLOAT, same size
    ID3D11ShaderResourceView* hdrSrv = nullptr;
    UINT width = 0, height = 0; // pixels
    float scale = 1.0f;         // pixels per DIP
};

struct Hud {
    std::string title, subtitle;
    std::string work;    // green line: the numbers
    std::string detail;  // grey line: what it is doing
    std::string keys;    // key help at the bottom
    double gpuMs = 0;
    const char* per = "frame";
    std::string error;   // replaces the numbers (e.g. "This GPU has no ray tracing")
};

// Simple drawing on top of the frame, in DIPs (Direct2D underneath).
class Overlay {
public:
    virtual ~Overlay() = default;
    virtual float Width() const = 0;
    virtual float Height() const = 0;
    virtual void Line(float x0, float y0, float x1, float y1, std::uint32_t rgb, float alpha, float width) = 0;
    virtual void Box(float l, float t, float r, float b, std::uint32_t rgb, float alpha, bool fill, float radius) = 0;
    virtual void Label(const std::string& text, float l, float t, float r, float b, std::uint32_t rgb,
                       float alpha) = 0;
};

class Scene {
public:
    virtual ~Scene() = default;
    virtual bool Init(const Gpu& gpu, std::string& why) = 0;
    // dt = 0 when paused.
    virtual void Update(double dt) = 0;
    virtual void Draw(const Frame& frame) = 0;
    virtual void Describe(Hud& hud) = 0;
    virtual void Decorate(Overlay&) {}
    virtual void Key(WPARAM) {}
    virtual void Reset() {}
    // Mouse in pixels of the frame; right = right button.
    virtual void MouseDown(float, float, bool) {}
    virtual void MouseMove(float, float) {}
    virtual void MouseUp() {}
    virtual void Wheel(int) {}
    // For --capture: advance to a representative state (blocking).
    virtual void Prepare() {}
    // Scenes that take a file from the user (AI learns: a picture to learn).
    virtual bool AcceptsFiles() const { return false; }
    virtual bool OpenFile(const std::wstring&, std::string& why) {
        why = "This scene does not open files";
        return false;
    }
    // Scenes with several set-ups (ray tracing places); --capture saves each one.
    virtual int Variants() const { return 1; }
    virtual void SetVariant(int) {}
    // Ray tracing reports a GPU without the feature as "unsupported", not as a failure.
    virtual bool Unsupported() const { return false; }
};

std::unique_ptr<Scene> MakeLearnScene();
std::unique_ptr<Scene> MakeWaterScene();
std::unique_ptr<Scene> MakeSandScene();
std::unique_ptr<Scene> MakeRayTracingScene();
std::unique_ptr<Scene> MakeClothScene();
std::unique_ptr<Scene> MakeInt8Scene();

// ---- Shared Direct3D 11 helpers ------------------------------------------------------
// Full-screen triangle: vertex shader "vsfull" with TEXCOORD0 uv (0,0 top-left).
extern const char* const kFullscreenVS;

struct GpuBuffer {
    ComPtr<ID3D11Buffer> buffer;
    ComPtr<ID3D11ShaderResourceView> srv;
    ComPtr<ID3D11UnorderedAccessView> uav;
    explicit operator bool() const { return static_cast<bool>(buffer); }
};
// Structured buffer of `count` elements of `stride` bytes, with SRV and UAV.
GpuBuffer MakeStructured(ID3D11Device* dev, UINT stride, UINT count, const void* init);
ComPtr<ID3D11Buffer> MakeConstants(ID3D11Device* dev, UINT bytes);
ComPtr<ID3D11ComputeShader> MakeCs(const Gpu& gpu, const char* source, const char* entry, std::string& why);
ComPtr<ID3D11VertexShader> MakeVs(const Gpu& gpu, const char* source, const char* entry, std::string& why);
ComPtr<ID3D11PixelShader> MakePs(const Gpu& gpu, const char* source, const char* entry, std::string& why);
void SetViewport(ID3D11DeviceContext* ctx, float x, float y, float w, float h);
void UnbindCompute(ID3D11DeviceContext* ctx);
// Blocks until the GPU has finished all submitted work.
void WaitForGpu(ID3D11Device* dev, ID3D11DeviceContext* ctx);

// GPU time of a section of work, read back a few frames later without stalling.
class GpuTimer {
public:
    void Begin(ID3D11Device* dev, ID3D11DeviceContext* ctx);
    void End(ID3D11DeviceContext* ctx, double work); // work done in the section (any unit)
    void Collect(ID3D11DeviceContext* ctx, bool wait);
    double Ms() const { return ms_; }       // smoothed GPU milliseconds per section
    double Rate() const { return rate_; }   // smoothed work per second
    void SetSync(bool sync) { sync_ = sync; }

private:
    struct Slot {
        ComPtr<ID3D11Query> disjoint, t0, t1;
        double work = 0;
        bool pending = false;
    };
    Slot slots_[4];
    int next_ = 0;
    bool open_ = false;
    bool sync_ = false;
    double ms_ = 0, rate_ = 0;
};

// Camera helpers (row-major matrices, column vectors, right-handed, depth 0..1).
struct Mat4 {
    float m[16];
};
Mat4 Multiply(const Mat4& a, const Mat4& b);
Mat4 LookAtRH(const float eye[3], const float at[3], const float up[3]);
Mat4 PerspectiveRH(float fovY, float aspect, float zn, float zf);

std::string Thousands(std::uint64_t v);
// "1.85 TFLOPS" or "350 GFLOPS" (or MFLOPS) from FLOP/s.
std::string FlopsText(double flopsPerSecond);

} // namespace ss::watch
