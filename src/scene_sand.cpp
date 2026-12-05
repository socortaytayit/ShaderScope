// ShaderScope — Watch scene "Sand": a falling-sand cellular automaton on the GPU.
// Every cell is updated each iteration in 2 x 2 blocks (Margolus neighbourhood), with the
// block grid shifted by one cell on alternate iterations. The block rule is the one in
// scenes.cpp (SandBlock), which the unit tests check for conservation of sand.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "scenes.h"
#include "watch_scene.h"

namespace ss::watch {
namespace {

const char* kSandShader = R"(
cbuffer C : register(b0) {
    uint W; uint H; uint offset; uint seed;
    int bx; int by; int radius; uint mode;   // brush: mode 0 erase, 1 sand, 2 wall
    uint colour; uint density; uint2 pad;
};
RWStructuredBuffer<uint> cells : register(u0);

uint Hash(uint x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}
bool Grain(uint c) { return (c & 0xFFu) == 1u; }
void Swap(inout uint a, inout uint b) { uint t = a; a = b; b = t; }

[numthreads(16, 16, 1)]
void step(uint3 id : SV_DispatchThreadID) {
    int x0 = int(id.x) * 2 - int(offset);
    int y0 = int(id.y) * 2 - int(offset);
    if (x0 >= int(W) || y0 >= int(H)) return;
    int2 p[4] = { int2(x0, y0), int2(x0 + 1, y0), int2(x0, y0 + 1), int2(x0 + 1, y0 + 1) };
    uint c[4];
    bool inside[4];
    [unroll] for (int i = 0; i < 4; ++i) {
        inside[i] = p[i].x >= 0 && p[i].y >= 0 && p[i].x < int(W) && p[i].y < int(H);
        c[i] = inside[i] ? cells[p[i].y * W + p[i].x] : 2u;   // outside = wall
    }
    uint rnd = Hash(id.x * 7919u + id.y * 104729u + seed * 15485863u);
    // Same rule as SandBlock() in scenes.cpp.
    if (Grain(c[0]) && c[2] == 0u) Swap(c[0], c[2]);
    if (Grain(c[1]) && c[3] == 0u) Swap(c[1], c[3]);
    bool slide = ((rnd >> 1) & 3u) != 0u;
    if ((rnd & 1u) != 0u) {
        if (slide && Grain(c[1]) && c[2] == 0u && c[3] != 0u) Swap(c[1], c[2]);
        if (slide && Grain(c[0]) && c[3] == 0u && c[2] != 0u) Swap(c[0], c[3]);
    } else {
        if (slide && Grain(c[0]) && c[3] == 0u && c[2] != 0u) Swap(c[0], c[3]);
        if (slide && Grain(c[1]) && c[2] == 0u && c[3] != 0u) Swap(c[1], c[2]);
    }
    [unroll] for (int j = 0; j < 4; ++j) {
        if (inside[j]) cells[p[j].y * W + p[j].x] = c[j];
    }
}

[numthreads(16, 16, 1)]
void brush(uint3 id : SV_DispatchThreadID) {
    int x = bx - radius + int(id.x);
    int y = by - radius + int(id.y);
    if (x < 0 || y < 0 || x >= int(W) || y >= int(H)) return;
    int dx = x - bx, dy = y - by;
    if (dx * dx + dy * dy > radius * radius) return;
    uint i = uint(y) * W + uint(x);
    uint r = Hash(i * 2654435761u + seed);
    uint c = cells[i];
    if (mode == 0u) {
        if ((c & 0xFFu) != 2u || density > 0u) cells[i] = 0u;
    } else if (mode == 1u) {
        if (c == 0u && (r % 100u) < density) cells[i] = 1u | (((r >> 8) & 0xFFu) << 8) | (colour << 16);
    } else {
        cells[i] = 2u | (((r >> 8) & 0xFFu) << 8);
    }
}
)";

const char* kSandDraw = R"(
cbuffer C : register(b0) { uint W; uint H; uint2 pad; };
StructuredBuffer<uint> cells : register(t0);
struct F { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
float3 Hue(float h) {
    float3 k = saturate(abs(frac(h + float3(0, 2.0 / 3.0, 1.0 / 3.0)) * 6 - 3) - 1);
    return lerp(float3(1, 1, 1), k, 0.62);
}
float4 main(F i) : SV_Target {
    uint2 p = min(uint2(i.uv * float2(W, H)), uint2(W - 1, H - 1));
    uint c = cells[p.y * W + p.x];
    uint m = c & 0xFFu;
    float shade = ((c >> 8) & 0xFFu) / 255.0;
    if (m == 1u) {
        float3 col = Hue(((c >> 16) & 0xFFu) / 255.0) * (0.78 + 0.27 * shade);
        return float4(col * float3(1.0, 0.93, 0.80), 1);
    }
    if (m == 2u) {
        float g = 0.34 + 0.10 * shade;
        return float4(g, g * 0.97, g * 0.93, 1);
    }
    float3 bg = lerp(float3(0.05, 0.06, 0.10), float3(0.015, 0.018, 0.03), i.uv.y);
    return float4(bg, 1);
}
)";

struct Constants {
    UINT W, H, offset, seed;
    INT bx, by, radius;
    UINT mode, colour, density, pad[2];
};

class SandScene final : public Scene {
public:
    bool Init(const Gpu& gpu, std::string& why) override {
        gpu_ = gpu;
        w_ = gpu.software ? 320 : 960;
        h_ = gpu.software ? 180 : 540;
        step_ = MakeCs(gpu, kSandShader, "step", why);
        brush_ = MakeCs(gpu, kSandShader, "brush", why);
        std::string vsSrc = kFullscreenVS;
        vs_ = MakeVs(gpu, vsSrc.c_str(), "vsfull", why);
        const std::string ps = std::string(kFullscreenVS) + kSandDraw;
        ps_ = MakePs(gpu, ps.c_str(), "main", why);
        cb_ = MakeConstants(gpu.dev, sizeof(Constants));
        drawCb_ = MakeConstants(gpu.dev, 16);
        if (!step_ || !brush_ || !vs_ || !ps_ || !cb_ || !drawCb_) {
            if (why.empty()) {
                why = "Sand shaders failed";
            }
            return false;
        }
        Reset();
        return static_cast<bool>(cells_);
    }

    void Reset() override {
        std::vector<std::uint32_t> c(static_cast<std::size_t>(w_) * h_, scenes::kSandEmpty);
        const auto wall = [&](int x, int y) {
            if (x >= 0 && y >= 0 && x < static_cast<int>(w_) && y < static_cast<int>(h_)) {
                c[static_cast<std::size_t>(y) * w_ + static_cast<std::size_t>(x)] =
                    scenes::kSandWall | ((scenes::Hash32(static_cast<std::uint32_t>(x * 31 + y * 17)) & 0xFFu) << 8);
            }
        };
        const auto ramp = [&](float x0, float y0, float x1, float y1, int thick) {
            const int steps = static_cast<int>(std::max(std::fabs(x1 - x0), std::fabs(y1 - y0)) * static_cast<float>(w_));
            for (int i = 0; i <= steps; ++i) {
                const float t = static_cast<float>(i) / static_cast<float>(std::max(steps, 1));
                const int x = static_cast<int>((x0 + (x1 - x0) * t) * static_cast<float>(w_));
                const int y = static_cast<int>((y0 + (y1 - y0) * t) * static_cast<float>(h_));
                for (int k = 0; k < thick; ++k) {
                    wall(x, y + k);
                }
            }
        };
        const int t = std::max(2, static_cast<int>(h_ / 120));
        // A funnel, two shelves and a bowl.
        ramp(0.08f, 0.30f, 0.44f, 0.46f, t);
        ramp(0.92f, 0.30f, 0.56f, 0.46f, t);
        ramp(0.10f, 0.66f, 0.30f, 0.72f, t);
        ramp(0.90f, 0.66f, 0.70f, 0.72f, t);
        ramp(0.36f, 0.80f, 0.42f, 0.90f, t);
        ramp(0.42f, 0.90f, 0.58f, 0.90f, t);
        ramp(0.58f, 0.90f, 0.64f, 0.80f, t);
        cells_ = MakeStructured(gpu_.dev, 4, w_ * h_, c.data());
        iteration_ = 0;
        time_ = 0;
    }

    void Update(double dt) override {
        if (dt <= 0) {
            return;
        }
        time_ += dt;
        timer_.Begin(gpu_.dev, gpu_.ctx);
        // Three pourers that wander along the top, slowly changing colour.
        for (int i = 0; i < 3; ++i) {
            const double x = 0.5 + 0.38 * std::sin(time_ * (0.21 + 0.07 * i) + i * 2.1);
            const auto hue = static_cast<UINT>(std::fmod(time_ * 9.0 + i * 85.0, 256.0));
            Brush(static_cast<int>(x * w_), static_cast<int>(h_ * 0.03), static_cast<int>(std::max(2u, w_ / 240)), 1,
                  hue, 45);
        }
        if (mouseDown_) {
            const int r = static_cast<int>(std::max(3u, w_ / 110));
            if (mouseRight_) {
                Brush(mouseCell_[0], mouseCell_[1], r, 2, 0, 100);
            } else if (eraser_) {
                Brush(mouseCell_[0], mouseCell_[1], r * 2, 0, 0, 1);
            } else {
                Brush(mouseCell_[0], mouseCell_[1], r, 1, static_cast<UINT>(std::fmod(time_ * 40.0, 256.0)), 60);
            }
        }
        for (int i = 0; i < iterations_; ++i) {
            Constants k{w_, h_, static_cast<UINT>(iteration_ & 1), static_cast<UINT>(iteration_), 0, 0, 0, 0, 0, 0, {0, 0}};
            gpu_.ctx->UpdateSubresource(cb_.Get(), 0, nullptr, &k, 0, 0);
            Bind(step_.Get());
            gpu_.ctx->Dispatch((w_ / 2 + 1 + 15) / 16, (h_ / 2 + 1 + 15) / 16, 1);
            ++iteration_;
        }
        UnbindCompute(gpu_.ctx);
        timer_.End(gpu_.ctx, static_cast<double>(w_) * h_ * iterations_);
    }

    void Draw(const Frame& f) override {
        frameW_ = f.width;
        frameH_ = f.height;
        const UINT k[4] = {w_, h_, 0, 0};
        gpu_.ctx->UpdateSubresource(drawCb_.Get(), 0, nullptr, k, 0, 0);
        ID3D11RenderTargetView* rtv[] = {f.back};
        gpu_.ctx->OMSetRenderTargets(1, rtv, nullptr);
        gpu_.ctx->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFF);
        SetViewport(gpu_.ctx, 0, 0, static_cast<float>(f.width), static_cast<float>(f.height));
        gpu_.ctx->IASetInputLayout(nullptr);
        gpu_.ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        gpu_.ctx->VSSetShader(vs_.Get(), nullptr, 0);
        gpu_.ctx->PSSetShader(ps_.Get(), nullptr, 0);
        ID3D11Buffer* cb[] = {drawCb_.Get()};
        gpu_.ctx->PSSetConstantBuffers(0, 1, cb);
        ID3D11ShaderResourceView* srv[] = {cells_.srv.Get()};
        gpu_.ctx->PSSetShaderResources(0, 1, srv);
        gpu_.ctx->Draw(3, 0);
        ID3D11ShaderResourceView* none[] = {nullptr};
        gpu_.ctx->PSSetShaderResources(0, 1, none);
    }

    void Describe(Hud& h) override {
        timer_.Collect(gpu_.ctx, false);
        h.title = "Sand";
        h.subtitle = "Falling-sand cellular automaton \xC2\xB7 Direct3D 11 compute";
        char buf[200];
        std::snprintf(buf, sizeof buf, "%s cells   \xC2\xB7   %d updates per frame   \xC2\xB7   %.2f G cell updates/s",
                      Thousands(static_cast<std::uint64_t>(w_) * h_).c_str(), iterations_, timer_.Rate() / 1e9);
        h.work = buf;
        std::snprintf(buf, sizeof buf, "%u\xC3\x97%u grid, 2\xC3\x97" "2 blocks, grains only swap places%s",
                      w_, h_, eraser_ ? "   \xC2\xB7   eraser on" : "");
        h.detail = buf;
        h.keys = "drag  pour sand     right-drag  build wall     E  eraser     C  clear sand     + / \xE2\x88\x92  speed"
                 "     Space  pause     R  reset";
        h.gpuMs = timer_.Ms();
    }

    void Key(WPARAM k) override {
        if (k == 'E') {
            eraser_ = !eraser_;
        } else if (k == 'C') {
            Brush(static_cast<int>(w_ / 2), static_cast<int>(h_ / 2), static_cast<int>(w_ + h_), 0, 0, 0);
            UnbindCompute(gpu_.ctx);
        } else if ((k == VK_OEM_PLUS || k == VK_ADD) && iterations_ < 64) {
            iterations_ *= 2;
        } else if ((k == VK_OEM_MINUS || k == VK_SUBTRACT) && iterations_ > 2) {
            iterations_ /= 2;
        }
    }

    void MouseDown(float x, float y, bool right) override {
        mouseDown_ = true;
        mouseRight_ = right;
        MouseMove(x, y);
    }
    void MouseMove(float x, float y) override {
        if (frameW_ == 0 || frameH_ == 0) {
            return;
        }
        mouseCell_[0] = static_cast<int>(x / static_cast<float>(frameW_) * static_cast<float>(w_));
        mouseCell_[1] = static_cast<int>(y / static_cast<float>(frameH_) * static_cast<float>(h_));
    }
    void MouseUp() override { mouseDown_ = false; }

    void Prepare() override {
        timer_.SetSync(true);
        for (int i = 0; i < 360; ++i) {
            Update(1.0 / 60.0);
            if (i % 30 == 29) {
                WaitForGpu(gpu_.dev, gpu_.ctx);
            }
        }
    }

private:
    void Bind(ID3D11ComputeShader* cs) {
        gpu_.ctx->CSSetShader(cs, nullptr, 0);
        ID3D11Buffer* cb[] = {cb_.Get()};
        gpu_.ctx->CSSetConstantBuffers(0, 1, cb);
        ID3D11UnorderedAccessView* uav[] = {cells_.uav.Get()};
        gpu_.ctx->CSSetUnorderedAccessViews(0, 1, uav, nullptr);
    }

    // mode: 0 erase (density > 0 also erases walls), 1 sand, 2 wall.
    void Brush(int x, int y, int radius, UINT mode, UINT colour, UINT density) {
        const UINT seed = scenes::Hash32(static_cast<std::uint32_t>(iteration_ * 977 + x * 31 + y));
        Constants k{w_, h_, 0, seed, x, y, radius, mode, colour & 0xFFu, density, {0, 0}};
        gpu_.ctx->UpdateSubresource(cb_.Get(), 0, nullptr, &k, 0, 0);
        Bind(brush_.Get());
        const UINT n = static_cast<UINT>(2 * radius + 1);
        gpu_.ctx->Dispatch((n + 15) / 16, (n + 15) / 16, 1);
    }

    Gpu gpu_;
    UINT w_ = 0, h_ = 0;
    ComPtr<ID3D11ComputeShader> step_, brush_;
    ComPtr<ID3D11VertexShader> vs_;
    ComPtr<ID3D11PixelShader> ps_;
    ComPtr<ID3D11Buffer> cb_, drawCb_;
    GpuBuffer cells_;
    GpuTimer timer_;
    int iterations_ = 8;
    int iteration_ = 0;
    double time_ = 0;
    bool mouseDown_ = false, mouseRight_ = false, eraser_ = false;
    int mouseCell_[2] = {0, 0};
    UINT frameW_ = 0, frameH_ = 0;
};

} // namespace

std::unique_ptr<Scene> MakeSandScene() { return std::make_unique<SandScene>(); }

} // namespace ss::watch
