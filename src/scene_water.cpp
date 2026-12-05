// ShaderScope — Watch scene "Water": a 2-D particle fluid (smoothed particles with
// double-density relaxation, after Clavet et al. 2005), all on the GPU.
// Each sub-step: neighbour grid (count, prefix sum, scatter) -> viscosity + gravity ->
// density -> pressure relaxation. Drawn by splatting particles into a float target and
// shading the resulting density field as water with foam where it moves fast.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numbers>
#include <vector>

#include "scenes.h"
#include "watch_scene.h"

namespace ss::watch {
namespace {

// Pressure, near-pressure and viscosity, tuned in the design prototype.
constexpr float kPressure = 0.1f;
constexpr float kNearPressure = 0.02f;
constexpr float kViscosity = 1.0f;

const char* kWaterShader = R"(
cbuffer C : register(b0) {
    uint N; uint GW; uint GH; uint cells;
    float h; float dt; float tankW; float tankH;
    float2 gravity; float rho0; uint seed;
    float2 mouse; float2 mouseVel;
    float mouseRadius; uint mouseOn; uint settle; float pad;
};
RWStructuredBuffer<float2> pos : register(u0);
RWStructuredBuffer<float2> vel : register(u1);
RWStructuredBuffer<float2> pred : register(u2);
RWStructuredBuffer<float2> dens : register(u3);
RWStructuredBuffer<uint> cellCount : register(u4);
RWStructuredBuffer<uint> cellStart : register(u5);
RWStructuredBuffer<uint> rank : register(u6);
RWStructuredBuffer<uint> sorted : register(u7);

static const float kPressure = PRESSURE;
static const float kNear = NEAR_PRESSURE;
static const float kVisc = VISCOSITY;

uint Hash(uint x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x; }
int2 CellOf(float2 p) { return clamp(int2(p / h), int2(0, 0), int2(GW - 1, GH - 1)); }

[numthreads(256, 1, 1)] void clear(uint3 id : SV_DispatchThreadID) { if (id.x < cells) cellCount[id.x] = 0; }

[numthreads(256, 1, 1)] void count(uint3 id : SV_DispatchThreadID) {
    if (id.x >= N) return;
    int2 c = CellOf(pos[id.x]);
    uint r;
    InterlockedAdd(cellCount[c.y * GW + c.x], 1, r);
    rank[id.x] = r;
}

// Exclusive prefix sum of cellCount into cellStart, one group of 1024 threads.
groupshared uint partial[1024];
[numthreads(1024, 1, 1)] void scan(uint3 id : SV_GroupThreadID) {
    uint per = (cells + 1023) / 1024;
    uint first = id.x * per;
    uint sum = 0;
    for (uint i = 0; i < per; ++i) { uint k = first + i; if (k < cells) sum += cellCount[k]; }
    partial[id.x] = sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 1; s < 1024; s <<= 1) {
        uint v = id.x >= s ? partial[id.x - s] : 0;
        GroupMemoryBarrierWithGroupSync();
        partial[id.x] += v;
        GroupMemoryBarrierWithGroupSync();
    }
    uint run = partial[id.x] - sum;
    for (uint j = 0; j < per; ++j) { uint k = first + j; if (k < cells) { cellStart[k] = run; run += cellCount[k]; } }
}

[numthreads(256, 1, 1)] void scatter(uint3 id : SV_DispatchThreadID) {
    if (id.x >= N) return;
    int2 c = CellOf(pos[id.x]);
    sorted[cellStart[c.y * GW + c.x] + rank[id.x]] = id.x;
}

// Gravity, viscosity impulses from neighbours, the mouse, then predicted position.
[numthreads(256, 1, 1)] void predict(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    if (i >= N) return;
    float2 p = pos[i];
    float2 v = vel[i];
    float2 dv = gravity * dt;
    int2 c = CellOf(p);
    for (int y = max(c.y - 1, 0); y <= min(c.y + 1, int(GH) - 1); ++y)
    for (int x = max(c.x - 1, 0); x <= min(c.x + 1, int(GW) - 1); ++x) {
        uint cell = uint(y) * GW + uint(x);
        uint s = cellStart[cell], e = s + cellCount[cell];
        for (uint k = s; k < e; ++k) {
            uint j = sorted[k];
            if (j == i) continue;
            float2 d = pos[j] - p;
            float r = length(d);
            if (r >= h || r < 1e-7) continue;
            float2 n = d / r;
            float q = 1 - r / h;
            float u = dot(v - vel[j], n);
            if (u > 0) dv -= 0.5 * dt * q * kVisc * u * u * n;
        }
    }
    v += dv;
    if (mouseOn != 0) {
        float md = length(p - mouse);
        if (md < mouseRadius) v += (mouseVel - v) * 0.25 * (1 - md / mouseRadius);
    }
    pred[i] = p + v * dt;
}

[numthreads(256, 1, 1)] void density(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    if (i >= N) return;
    float2 p = pred[i];
    float rho = 0, nearRho = 0;
    int2 c = CellOf(pos[i]);
    for (int y = max(c.y - 1, 0); y <= min(c.y + 1, int(GH) - 1); ++y)
    for (int x = max(c.x - 1, 0); x <= min(c.x + 1, int(GW) - 1); ++x) {
        uint cell = uint(y) * GW + uint(x);
        uint s = cellStart[cell], e = s + cellCount[cell];
        for (uint k = s; k < e; ++k) {
            uint j = sorted[k];
            if (j == i) continue;
            float r = length(pred[j] - p);
            if (r >= h) continue;
            float q = 1 - r / h;
            rho += q * q;
            nearRho += q * q * q;
        }
    }
    dens[i] = float2(kPressure * (rho - rho0) / rho0, kNear * nearRho / rho0);
}

// Pressure relaxation, walls, and the new velocity from the position change.
[numthreads(256, 1, 1)] void relax(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    if (i >= N) return;
    float2 p = pred[i];
    float2 di = dens[i];
    float2 disp = 0;
    int2 c = CellOf(pos[i]);
    for (int y = max(c.y - 1, 0); y <= min(c.y + 1, int(GH) - 1); ++y)
    for (int x = max(c.x - 1, 0); x <= min(c.x + 1, int(GW) - 1); ++x) {
        uint cell = uint(y) * GW + uint(x);
        uint s = cellStart[cell], e = s + cellCount[cell];
        for (uint k = s; k < e; ++k) {
            uint j = sorted[k];
            if (j == i) continue;
            float2 d = pred[j] - p;
            float r = length(d);
            if (r >= h || r < 1e-7) continue;
            float q = 1 - r / h;
            float2 dj = dens[j];
            float D = h * ((di.x + dj.x) * 0.5 * q + (di.y + dj.y) * 0.5 * q * q);
            disp -= 0.5 * D * d / r;
        }
    }
    p += disp;
    // Walls, with a little jitter so particles never pile up on exactly the same point.
    uint r1 = Hash(i * 9781u + seed), r2 = Hash(r1);
    float jx = (r1 & 0xFFFF) / 65535.0 * 0.04 * h, jy = (r2 & 0xFFFF) / 65535.0 * 0.04 * h;
    float m = 0.1 * h;
    p.x = clamp(p.x, m + jx, tankW - m - jx);
    p.y = clamp(p.y, m + jy, tankH - m - jy);
    float2 v = (p - pos[i]) / dt;
    vel[i] = settle != 0 ? float2(0, 0) : v;
    pos[i] = p;
}
)";

const char* kWaterDraw = R"(
cbuffer D : register(b0) { float2 world; float size; float bright; };
StructuredBuffer<float2> pos : register(t0);
StructuredBuffer<float2> vel : register(t1);
struct O { float4 pos : SV_Position; float2 uv : TEXCOORD0; float speed : TEXCOORD1; };
static const float2 kCorners[6] = { float2(-1,-1), float2(1,-1), float2(1,1), float2(-1,-1), float2(1,1), float2(-1,1) };
O vsmain(uint vid : SV_VertexID) {
    uint i = vid / 6;
    float2 k = kCorners[vid % 6];
    float2 p = pos[i] + k * size;
    O o;
    o.pos = float4(p.x / world.x * 2 - 1, p.y / world.y * 2 - 1, 0, 1);
    o.uv = k;
    o.speed = length(vel[i]);
    return o;
}
float4 psmain(O i) : SV_Target {
    float w = exp(-dot(i.uv, i.uv) * 4.0);
    return float4(w, w * i.speed, 0, 0);
}
)";

const char* kWaterShade = R"(
Texture2D<float4> field : register(t0);
SamplerState smp : register(s0);
float4 main(F i) : SV_Target {
    float4 f = field.Sample(smp, i.uv);
    float d = f.r;
    float speed = f.g / max(f.r, 1e-3);
    float3 bg = lerp(float3(0.10, 0.12, 0.17), float3(0.03, 0.035, 0.05), i.uv.y);
    bg += 0.03 * step(0.5, frac(i.uv.x * 16)) * step(0.5, frac(i.uv.y * 9)) ;
    float mask = smoothstep(0.45, 1.0, d);
    float depth = saturate((d - 1.0) / 3.0);
    float3 water = lerp(float3(0.20, 0.62, 0.92), float3(0.03, 0.20, 0.50), depth);
    float foam = saturate((speed - 1.6) * 0.45) * saturate(1.6 - depth * 2);
    water = lerp(water, float3(0.92, 0.97, 1.0), foam);
    float edge = mask * (1 - smoothstep(1.0, 1.6, d));
    water += edge * 0.25;
    return float4(lerp(bg, water, mask), 1);
}
)";

struct Constants {
    UINT N, GW, GH, cells;
    float h, dt, tankW, tankH;
    float gravity[2];
    float rho0;
    UINT seed;
    float mouse[2], mouseVel[2];
    float mouseRadius;
    UINT mouseOn, settle;
    float pad;
};

std::string Define(const char* src) {
    std::string s = src;
    const auto replace = [&](const char* key, float value) {
        char buf[32];
        std::snprintf(buf, sizeof buf, "%.6f", static_cast<double>(value));
        for (std::size_t at = s.find(key); at != std::string::npos; at = s.find(key, at)) {
            s.replace(at, std::strlen(key), buf);
        }
    };
    replace("NEAR_PRESSURE", kNearPressure);
    replace("PRESSURE", kPressure);
    replace("VISCOSITY", kViscosity);
    return s;
}

class WaterScene final : public Scene {
public:
    bool Init(const Gpu& gpu, std::string& why) override {
        gpu_ = gpu;
        const std::string src = Define(kWaterShader);
        const char* names[] = {"clear", "count", "scan", "scatter", "predict", "density", "relax"};
        for (int i = 0; i < 7; ++i) {
            cs_[i] = MakeCs(gpu, src.c_str(), names[i], why);
            if (!cs_[i]) {
                return false;
            }
        }
        vs_ = MakeVs(gpu, kWaterDraw, "vsmain", why);
        splat_ = MakePs(gpu, kWaterDraw, "psmain", why);
        const std::string shade = std::string(kFullscreenVS) + kWaterShade;
        fullVs_ = MakeVs(gpu, shade.c_str(), "vsfull", why);
        shade_ = MakePs(gpu, shade.c_str(), "main", why);
        cb_ = MakeConstants(gpu.dev, sizeof(Constants));
        drawCb_ = MakeConstants(gpu.dev, 16);
        D3D11_BLEND_DESC bd{};
        bd.RenderTarget[0].BlendEnable = TRUE;
        bd.RenderTarget[0].SrcBlend = bd.RenderTarget[0].DestBlend = D3D11_BLEND_ONE;
        bd.RenderTarget[0].SrcBlendAlpha = bd.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_ONE;
        bd.RenderTarget[0].BlendOp = bd.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
        bd.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
        D3D11_SAMPLER_DESC sd{};
        sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
        sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
        sd.MaxLOD = D3D11_FLOAT32_MAX;
        D3D11_RASTERIZER_DESC rd{};
        rd.FillMode = D3D11_FILL_SOLID;
        rd.CullMode = D3D11_CULL_NONE; // particle quads face either way
        rd.DepthClipEnable = TRUE;
        if (!vs_ || !splat_ || !fullVs_ || !shade_ || !cb_ || !drawCb_ ||
            FAILED(gpu.dev->CreateRasterizerState(&rd, raster_.Put())) ||
            FAILED(gpu.dev->CreateBlendState(&bd, additive_.Put())) ||
            FAILED(gpu.dev->CreateSamplerState(&sd, sampler_.Put()))) {
            if (why.empty()) {
                why = "Water shaders failed";
            }
            return false;
        }
        Reset();
        return static_cast<bool>(pos_);
    }

    void Reset() override {
        const scenes::WaterSetup s = scenes::MakeDamBreak(gpu_.software ? 3000 : 24000);
        n_ = static_cast<UINT>(s.pos.size());
        h_ = s.radius;
        gw_ = static_cast<UINT>(std::ceil(scenes::kWaterWidth / h_));
        gh_ = static_cast<UINT>(std::ceil(scenes::kWaterHeight / h_));
        // Sub-steps so a particle moving 5 m/s travels under 0.4 h per step.
        substeps_ = std::clamp(static_cast<int>(std::ceil(5.0 / 60.0 / (0.4 * h_))), 2, 24);
        // Rest density of the starting lattice (spacing h / 2), measured like the shader does.
        rho0_ = 0;
        for (int y = -2; y <= 2; ++y) {
            for (int x = -2; x <= 2; ++x) {
                const float r = std::sqrt(static_cast<float>(x * x + y * y)) * 0.5f;
                if ((x != 0 || y != 0) && r < 1.0f) {
                    rho0_ += (1 - r) * (1 - r);
                }
            }
        }
        std::vector<float> zero(static_cast<std::size_t>(n_) * 2, 0.0f);
        pos_ = MakeStructured(gpu_.dev, 8, n_, s.pos.data());
        vel_ = MakeStructured(gpu_.dev, 8, n_, zero.data());
        pred_ = MakeStructured(gpu_.dev, 8, n_, nullptr);
        dens_ = MakeStructured(gpu_.dev, 8, n_, nullptr);
        rank_ = MakeStructured(gpu_.dev, 4, n_, nullptr);
        sorted_ = MakeStructured(gpu_.dev, 4, n_, nullptr);
        count_ = MakeStructured(gpu_.dev, 4, gw_ * gh_, nullptr);
        start_ = MakeStructured(gpu_.dev, 4, gw_ * gh_, nullptr);
        tilt_ = 0;
        // Let the starting block relax before it is released.
        for (int i = 0; i < 40; ++i) {
            Substep(true);
        }
        UnbindCompute(gpu_.ctx);
    }

    void Update(double dt) override {
        if (dt <= 0 || !pos_) {
            return;
        }
        timer_.Begin(gpu_.dev, gpu_.ctx);
        for (int i = 0; i < substeps_; ++i) {
            Substep(false);
        }
        UnbindCompute(gpu_.ctx);
        timer_.End(gpu_.ctx, static_cast<double>(n_) * substeps_);
        mouseVel_[0] *= 0.8f;
        mouseVel_[1] *= 0.8f;
    }

    void Draw(const Frame& f) override {
        frameW_ = f.width;
        frameH_ = f.height;
        const float k[4] = {scenes::kWaterWidth, scenes::kWaterHeight, h_ * 1.1f, 1.0f};
        gpu_.ctx->UpdateSubresource(drawCb_.Get(), 0, nullptr, k, 0, 0);
        const float black[4] = {0, 0, 0, 0};
        gpu_.ctx->ClearRenderTargetView(f.hdrRtv, black);
        ID3D11RenderTargetView* hdr[] = {f.hdrRtv};
        gpu_.ctx->OMSetRenderTargets(1, hdr, nullptr);
        gpu_.ctx->OMSetBlendState(additive_.Get(), nullptr, 0xFFFFFFFF);
        SetViewport(gpu_.ctx, 0, 0, static_cast<float>(f.width), static_cast<float>(f.height));
        gpu_.ctx->RSSetState(raster_.Get());
        gpu_.ctx->IASetInputLayout(nullptr);
        gpu_.ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        gpu_.ctx->VSSetShader(vs_.Get(), nullptr, 0);
        gpu_.ctx->PSSetShader(splat_.Get(), nullptr, 0);
        ID3D11Buffer* cb[] = {drawCb_.Get()};
        gpu_.ctx->VSSetConstantBuffers(0, 1, cb);
        ID3D11ShaderResourceView* srv[] = {pos_.srv.Get(), vel_.srv.Get()};
        gpu_.ctx->VSSetShaderResources(0, 2, srv);
        gpu_.ctx->Draw(n_ * 6, 0);
        ID3D11ShaderResourceView* none[] = {nullptr, nullptr};
        gpu_.ctx->VSSetShaderResources(0, 2, none);

        ID3D11RenderTargetView* back[] = {f.back};
        gpu_.ctx->OMSetRenderTargets(1, back, nullptr);
        gpu_.ctx->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFF);
        gpu_.ctx->VSSetShader(fullVs_.Get(), nullptr, 0);
        gpu_.ctx->PSSetShader(shade_.Get(), nullptr, 0);
        ID3D11ShaderResourceView* field[] = {f.hdrSrv};
        ID3D11SamplerState* smp[] = {sampler_.Get()};
        gpu_.ctx->PSSetShaderResources(0, 1, field);
        gpu_.ctx->PSSetSamplers(0, 1, smp);
        gpu_.ctx->Draw(3, 0);
        gpu_.ctx->PSSetShaderResources(0, 1, none);
    }

    void Describe(Hud& h) override {
        timer_.Collect(gpu_.ctx, false);
        h.title = "Water";
        h.subtitle = "Particle fluid \xC2\xB7 Direct3D 11 compute";
        char buf[200];
        std::snprintf(buf, sizeof buf, "%s particles   \xC2\xB7   %d sub-steps per frame   \xC2\xB7   %.1f M particle-steps/s",
                      Thousands(n_).c_str(), substeps_, timer_.Rate() / 1e6);
        h.work = buf;
        std::snprintf(buf, sizeof buf, "Double-density relaxation, GPU neighbour grid of %s cells   \xC2\xB7   tilt %+.0f\xC2\xB0",
                      Thousands(static_cast<std::uint64_t>(gw_) * gh_).c_str(), static_cast<double>(tilt_));
        h.detail = buf;
        h.keys = "drag  stir the water     \xE2\x86\x90 / \xE2\x86\x92  tilt the tank     \xE2\x86\x91  level     Space  pause"
                 "     R  new dam break";
        h.gpuMs = timer_.Ms();
    }

    void Key(WPARAM k) override {
        if (k == VK_LEFT) {
            tilt_ = std::max(tilt_ - 10.0f, -40.0f);
        } else if (k == VK_RIGHT) {
            tilt_ = std::min(tilt_ + 10.0f, 40.0f);
        } else if (k == VK_UP) {
            tilt_ = 0;
        }
    }

    void MouseDown(float x, float y, bool) override {
        mouseOn_ = true;
        ToWorld(x, y, mouse_);
    }
    void MouseMove(float x, float y) override {
        if (!mouseOn_) {
            return;
        }
        float p[2];
        ToWorld(x, y, p);
        mouseVel_[0] = (p[0] - mouse_[0]) * 60.0f;
        mouseVel_[1] = (p[1] - mouse_[1]) * 60.0f;
        mouse_[0] = p[0];
        mouse_[1] = p[1];
    }
    void MouseUp() override { mouseOn_ = false; }

    void Prepare() override {
        timer_.SetSync(true);
        for (int i = 0; i < 70; ++i) { // a little over a second: the wave is crossing the tank
            Update(1.0 / 60.0);
            WaitForGpu(gpu_.dev, gpu_.ctx);
        }
    }

private:
    void ToWorld(float x, float y, float* out) const {
        out[0] = frameW_ > 0 ? x / static_cast<float>(frameW_) * scenes::kWaterWidth : 0;
        out[1] = frameH_ > 0 ? (1 - y / static_cast<float>(frameH_)) * scenes::kWaterHeight : 0;
    }

    void Substep(bool settle) {
        const float dt = 1.0f / (60.0f * static_cast<float>(substeps_));
        const float a = tilt_ * static_cast<float>(std::numbers::pi) / 180.0f;
        Constants k{n_,
                    gw_,
                    gh_,
                    gw_ * gh_,
                    h_,
                    dt,
                    scenes::kWaterWidth,
                    scenes::kWaterHeight,
                    {9.8f * std::sin(a), -9.8f * std::cos(a)},
                    rho0_,
                    ++seed_,
                    {mouse_[0], mouse_[1]},
                    {mouseVel_[0], mouseVel_[1]},
                    0.18f,
                    mouseOn_ ? 1u : 0u,
                    settle ? 1u : 0u,
                    0.0f};
        gpu_.ctx->UpdateSubresource(cb_.Get(), 0, nullptr, &k, 0, 0);
        ID3D11Buffer* cb[] = {cb_.Get()};
        gpu_.ctx->CSSetConstantBuffers(0, 1, cb);
        ID3D11UnorderedAccessView* uav[] = {pos_.uav.Get(),  vel_.uav.Get(),   pred_.uav.Get(), dens_.uav.Get(),
                                            count_.uav.Get(), start_.uav.Get(), rank_.uav.Get(), sorted_.uav.Get()};
        gpu_.ctx->CSSetUnorderedAccessViews(0, 8, uav, nullptr);
        const UINT groups = (n_ + 255) / 256;
        const UINT cellGroups = (gw_ * gh_ + 255) / 256;
        const UINT dispatch[7] = {cellGroups, groups, 1, groups, groups, groups, groups};
        for (int i = 0; i < 7; ++i) {
            gpu_.ctx->CSSetShader(cs_[i].Get(), nullptr, 0);
            gpu_.ctx->Dispatch(dispatch[i], 1, 1);
        }
    }

    Gpu gpu_;
    ComPtr<ID3D11ComputeShader> cs_[7];
    ComPtr<ID3D11VertexShader> vs_, fullVs_;
    ComPtr<ID3D11PixelShader> splat_, shade_;
    ComPtr<ID3D11Buffer> cb_, drawCb_;
    ComPtr<ID3D11BlendState> additive_;
    ComPtr<ID3D11RasterizerState> raster_;
    ComPtr<ID3D11SamplerState> sampler_;
    GpuBuffer pos_, vel_, pred_, dens_, rank_, sorted_, count_, start_;
    GpuTimer timer_;
    UINT n_ = 0, gw_ = 0, gh_ = 0, seed_ = 1;
    float h_ = 0.05f, rho0_ = 1.0f, tilt_ = 0;
    int substeps_ = 4;
    bool mouseOn_ = false;
    float mouse_[2] = {0, 0}, mouseVel_[2] = {0, 0};
    UINT frameW_ = 0, frameH_ = 0;
};

} // namespace

std::unique_ptr<Scene> MakeWaterScene() { return std::make_unique<WaterScene>(); }

} // namespace ss::watch
