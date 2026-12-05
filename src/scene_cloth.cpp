// ShaderScope — Watch scene "Cloth": a flag on a pole, simulated with position-based
// dynamics on the GPU (Jacobi constraint passes over structural, shear and bend links),
// blown by gusting wind, hit by a moving sphere, and tearable with the mouse.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <vector>

#include "scenes.h"
#include "watch_scene.h"

namespace ss::watch {
namespace {

const char* kClothCommon = R"(
cbuffer C : register(b0) {
    row_major float4x4 viewProj;
    uint NX; uint NY; float spacing; float dt;
    float4 wind;          // xyz, strength in w
    float4 sphere;        // centre, radius
    float2 mouse; float mouseRadius; uint mouseMode;   // 0 none, 1 grab, 2 cut
    float2 screen; float tearStretch; float time;
    float4 eye;
};
static const int2 kLinks[12] = { int2(1,0), int2(-1,0), int2(0,1), int2(0,-1), int2(1,1), int2(-1,-1),
                                 int2(1,-1), int2(-1,1), int2(2,0), int2(-2,0), int2(0,2), int2(0,-2) };
static const float kStiff[12] = { 1, 1, 1, 1, 0.8, 0.8, 0.8, 0.8, 0.3, 0.3, 0.3, 0.3 };
)";

const char* kClothSim = R"(
RWStructuredBuffer<float4> pos : register(u0);   // xyz, inverse mass (0 = pinned)
RWStructuredBuffer<float4> vel : register(u1);
RWStructuredBuffer<float4> predA : register(u2);
RWStructuredBuffer<float4> predB : register(u3);
RWStructuredBuffer<uint> mask : register(u4);    // broken links

uint Hash(uint x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x; }
float3 Normal(RWStructuredBuffer<float4> p, int x, int y) {
    float3 dx = p[y * NX + min(x + 1, int(NX) - 1)].xyz - p[y * NX + max(x - 1, 0)].xyz;
    float3 dy = p[min(y + 1, int(NY) - 1) * NX + x].xyz - p[max(y - 1, 0) * NX + x].xyz;
    float3 n = cross(dx, dy);
    float l = length(n);
    return l > 1e-8 ? n / l : float3(0, 0, 1);
}
float2 ToScreen(float3 p, out float depth) {
    float4 c = mul(viewProj, float4(p, 1));
    depth = c.w;
    return (float2(c.x, -c.y) / c.w * 0.5 + 0.5) * screen;
}

[numthreads(256, 1, 1)] void predict(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    if (i >= NX * NY) return;
    int x = int(i % NX), y = int(i / NX);
    float4 p = pos[i];
    float4 v = vel[i];
    if (p.w > 0) {
        // Wind pushes along the surface normal (so the flag flutters) plus a gentle drag.
        float3 n = Normal(pos, x, y);
        float gust = 0.6 + 0.4 * sin(time * 1.7 + x * 0.21) * sin(time * 0.9 + y * 0.17);
        float3 w = wind.xyz * gust;
        float3 rel = w - v.xyz;
        // Quadratic air drag, stronger across the cloth than along it (light fabric: large
        // area for its mass), so the flag streams out and flutters.
        float rn = dot(rel, n);
        float3 across = rn * n, along = rel - across;
        float3 a = float3(0, -9.8, 0) + wind.w * (abs(rn) * across + 0.15 * length(along) * along);
        v.xyz += a * dt;
    }
    if (mouseMode != 0) {
        float depth;
        float2 s = ToScreen(p.xyz, depth);
        if (depth > 0 && length(s - mouse) < mouseRadius) {
            if (mouseMode == 2) {
                mask[i] = 0xFFFu;   // cut: break every link of this particle
            } else if (p.w > 0) {
                // Grab: pull toward the point under the mouse at the particle's depth.
                // Move along the camera plane toward the mouse.
                float3 toward;
                float3 right = normalize(cross(normalize(p.xyz - eye.xyz), float3(0, 1, 0)));
                float3 up = normalize(cross(right, normalize(p.xyz - eye.xyz)));
                float2 d = (mouse - s) / screen.y * depth * 0.9;
                toward = right * d.x * -1 + up * -d.y;
                v.xyz = v.xyz * 0.5 + toward / dt * 0.08;
            }
        }
    }
    vel[i] = v;
    predA[i] = float4(p.w > 0 ? p.xyz + v.xyz * dt : p.xyz, p.w);
}

bool Intact(uint i, uint j, int k) {
    return ((mask[i] >> k) & 1u) == 0u && ((mask[j] >> (k ^ 1)) & 1u) == 0u;
}

void Solve(RWStructuredBuffer<float4> src, RWStructuredBuffer<float4> dst, uint i) {
    int x = int(i % NX), y = int(i / NX);
    float4 p = src[i];
    if (p.w == 0) { dst[i] = p; return; }
    float3 sum = 0;
    float wsum = 0;
    uint broken = mask[i];
    [unroll] for (int k = 0; k < 12; ++k) {
        int2 q = int2(x, y) + kLinks[k];
        if (q.x < 0 || q.y < 0 || q.x >= int(NX) || q.y >= int(NY)) continue;
        uint j = uint(q.y) * NX + uint(q.x);
        if (!Intact(i, j, k)) continue;
        float4 pj = src[j];
        float3 d = pj.xyz - p.xyz;
        float r = length(d);
        float rest = spacing * length(float2(kLinks[k]));
        if (r > rest * tearStretch && tearStretch > 0) { broken |= 1u << k; continue; }
        if (r < 1e-7) continue;
        float share = pj.w > 0 ? 0.5 : 1.0;   // a pinned neighbour does not move
        sum += kStiff[k] * share * (r - rest) * d / r;
        wsum += kStiff[k];
    }
    mask[i] = broken;
    // Jacobi average with over-relaxation 1.5 (stable: gain stays below ~0.24 per link).
    if (wsum > 0) p.xyz += sum * (1.5 / wsum);
    // The sphere.
    float3 c = p.xyz - sphere.xyz;
    float cl = length(c);
    float rad = sphere.w + spacing * 0.6;
    if (cl < rad && cl > 1e-6) p.xyz = sphere.xyz + c / cl * rad;
    dst[i] = p;
}

[numthreads(256, 1, 1)] void solveAB(uint3 id : SV_DispatchThreadID) { if (id.x < NX * NY) Solve(predA, predB, id.x); }
[numthreads(256, 1, 1)] void solveBA(uint3 id : SV_DispatchThreadID) { if (id.x < NX * NY) Solve(predB, predA, id.x); }

[numthreads(256, 1, 1)] void finish(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    if (i >= NX * NY) return;
    float4 p = predA[i];
    float4 old = pos[i];
    if (old.w > 0) vel[i] = float4((p.xyz - old.xyz) / dt * 0.998, 0);
    pos[i] = p;
}
)";

const char* kClothDraw = R"(
StructuredBuffer<float4> pos : register(t0);
StructuredBuffer<uint> mask : register(t1);
struct O { float4 pos : SV_Position; float3 world : TEXCOORD0; float3 n : TEXCOORD1; float2 uv : TEXCOORD2; };
bool Intact(uint i, uint j, int k) { return ((mask[i] >> k) & 1u) == 0u && ((mask[j] >> (k ^ 1)) & 1u) == 0u; }
float3 GridNormal(int x, int y) {
    float3 dx = pos[y * NX + min(x + 1, int(NX) - 1)].xyz - pos[y * NX + max(x - 1, 0)].xyz;
    float3 dy = pos[min(y + 1, int(NY) - 1) * NX + x].xyz - pos[max(y - 1, 0) * NX + x].xyz;
    return normalize(cross(dx, dy) + 1e-9);
}
O vsmain(uint vid : SV_VertexID) {
    uint quad = vid / 6, tri = (vid / 3) & 1, corner = vid % 3;
    int qx = int(quad % (NX - 1)), qy = int(quad / (NX - 1));
    // tri 0: (0,0) (1,0) (1,1)   tri 1: (0,0) (1,1) (0,1)
    int2 c0 = int2(qx, qy), c1 = tri == 0 ? int2(qx + 1, qy) : int2(qx + 1, qy + 1), c2 = tri == 0 ? int2(qx + 1, qy + 1) : int2(qx, qy + 1);
    uint i0 = c0.y * NX + c0.x, i1 = c1.y * NX + c1.x, i2 = c2.y * NX + c2.x;
    bool ok = tri == 0 ? (Intact(i0, i1, 0) && Intact(i1, i2, 2) && Intact(i0, i2, 4))
                       : (Intact(i0, i1, 4) && Intact(i1, i2, 1) && Intact(i0, i2, 2));
    int2 g = corner == 0 ? c0 : corner == 1 ? c1 : c2;
    float3 p = pos[g.y * NX + g.x].xyz;
    O o;
    o.world = p;
    o.n = GridNormal(g.x, g.y);
    o.uv = float2(g) / float2(NX - 1, NY - 1);
    o.pos = ok ? mul(viewProj, float4(p, 1)) : float4(0, 0, -1, 1);   // torn: off-screen, culled
    return o;
}
float3 Plaid(float2 uv) {
    float2 t = uv * float2(9, 6);
    float a = step(0.78, frac(t.x)) * 0.6 + step(0.92, frac(t.x * 2)) * 0.3;
    float b = step(0.78, frac(t.y)) * 0.6 + step(0.92, frac(t.y * 2)) * 0.3;
    float3 base = float3(0.06, 0.16, 0.34);
    float3 col = lerp(base, float3(0.10, 0.55, 0.55), saturate(a + b) * 0.8);
    col = lerp(col, float3(0.95, 0.72, 0.22), step(0.95, frac(t.x * 2 + 0.03)) + step(0.95, frac(t.y * 2 + 0.03)));
    return col;
}
float4 psmain(O i, bool front : SV_IsFrontFace) : SV_Target {
    float3 n = normalize(i.n) * (front ? 1 : -1);
    float3 v = normalize(eye.xyz - i.world);
    if (dot(n, v) < 0) n = -n;
    float3 l = normalize(float3(0.45, 0.8, 0.55));
    float diff = saturate(dot(n, l));
    float sheen = pow(saturate(dot(n, normalize(l + v))), 24) * 0.25;
    float3 col = Plaid(i.uv) * (0.28 + 0.9 * diff) + sheen;
    return float4(col, 1);
}
// The pole: an 8-sided prism along y at x = 0.
O vspole(uint vid : SV_VertexID) {
    uint side = vid / 6, k = vid % 6;
    float a0 = side * 6.2831853 / 8, a1 = (side + 1) * 6.2831853 / 8;
    float2 c = float2(k == 1 || k == 2 || k == 4 ? a1 : a0, k == 2 || k == 4 || k == 5 ? 1 : 0);
    float r = spacing * 1.2;
    float3 p = float3(-r + r * cos(c.x), lerp(-1.5, NY * spacing + 0.4, c.y), r * sin(c.x));
    O o;
    o.world = p;
    o.n = float3(cos(c.x), 0, sin(c.x));
    o.uv = 0;
    o.pos = mul(viewProj, float4(p, 1));
    return o;
}
float4 pspole(O i) : SV_Target {
    float d = saturate(dot(normalize(i.n), normalize(float3(0.45, 0.8, 0.55))));
    return float4(float3(0.55, 0.56, 0.6) * (0.3 + 0.8 * d), 1);
}
// The sphere as a ray-cast impostor on a camera-facing quad.
struct S { float4 pos : SV_Position; float3 world : TEXCOORD0; };
S vssphere(uint vid : SV_VertexID) {
    static const float2 kC[6] = { float2(-1,-1), float2(1,-1), float2(1,1), float2(-1,-1), float2(1,1), float2(-1,1) };
    float3 f = normalize(sphere.xyz - eye.xyz);
    float3 r = normalize(cross(f, float3(0, 1, 0)));
    float3 u = cross(r, f);
    float3 p = sphere.xyz + (r * kC[vid].x + u * kC[vid].y) * sphere.w * 1.5 - f * sphere.w;
    S o;
    o.world = p;
    o.pos = mul(viewProj, float4(p, 1));
    return o;
}
float4 pssphere(S i, out float depth : SV_Depth) : SV_Target {
    float3 rd = normalize(i.world - eye.xyz);
    float3 oc = eye.xyz - sphere.xyz;
    float b = dot(oc, rd), c = dot(oc, oc) - sphere.w * sphere.w;
    float h = b * b - c;
    if (h < 0) discard;
    float t = -b - sqrt(h);
    float3 p = eye.xyz + rd * t;
    float3 n = normalize(p - sphere.xyz);
    float4 clip = mul(viewProj, float4(p, 1));
    depth = clip.z / clip.w;
    float d = saturate(dot(n, normalize(float3(0.45, 0.8, 0.55))));
    float spec = pow(saturate(dot(reflect(rd, n), normalize(float3(0.45, 0.8, 0.55)))), 40);
    return float4(float3(0.85, 0.32, 0.22) * (0.25 + 0.85 * d) + spec * 0.6, 1);
}
)";

const char* kSky = R"(
float4 main(F i) : SV_Target {
    float3 top = float3(0.16, 0.30, 0.52), bottom = float3(0.62, 0.74, 0.86);
    return float4(lerp(top, bottom, i.uv.y), 1);
}
)";

struct Constants {
    Mat4 viewProj;
    UINT NX, NY;
    float spacing, dt;
    float wind[4];
    float sphere[4];
    float mouse[2];
    float mouseRadius;
    UINT mouseMode;
    float screen[2];
    float tearStretch, time;
    float eye[4];
};

class ClothScene final : public Scene {
public:
    bool Init(const Gpu& gpu, std::string& why) override {
        gpu_ = gpu;
        nx_ = gpu.software ? 48 : 120;
        ny_ = gpu.software ? 32 : 80;
        const std::string sim = std::string(kClothCommon) + kClothSim;
        const std::string draw = std::string(kClothCommon) + kClothDraw;
        const std::string sky = std::string(kFullscreenVS) + kSky;
        predict_ = MakeCs(gpu, sim.c_str(), "predict", why);
        solveAB_ = MakeCs(gpu, sim.c_str(), "solveAB", why);
        solveBA_ = MakeCs(gpu, sim.c_str(), "solveBA", why);
        finish_ = MakeCs(gpu, sim.c_str(), "finish", why);
        vs_ = MakeVs(gpu, draw.c_str(), "vsmain", why);
        ps_ = MakePs(gpu, draw.c_str(), "psmain", why);
        poleVs_ = MakeVs(gpu, draw.c_str(), "vspole", why);
        polePs_ = MakePs(gpu, draw.c_str(), "pspole", why);
        sphereVs_ = MakeVs(gpu, draw.c_str(), "vssphere", why);
        spherePs_ = MakePs(gpu, draw.c_str(), "pssphere", why);
        skyVs_ = MakeVs(gpu, sky.c_str(), "vsfull", why);
        skyPs_ = MakePs(gpu, sky.c_str(), "main", why);
        cb_ = MakeConstants(gpu.dev, sizeof(Constants));
        D3D11_RASTERIZER_DESC rd{};
        rd.FillMode = D3D11_FILL_SOLID;
        rd.CullMode = D3D11_CULL_NONE;
        rd.DepthClipEnable = TRUE;
        D3D11_DEPTH_STENCIL_DESC dd{};
        dd.DepthEnable = TRUE;
        dd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
        dd.DepthFunc = D3D11_COMPARISON_LESS;
        if (!predict_ || !solveAB_ || !solveBA_ || !finish_ || !vs_ || !ps_ || !poleVs_ || !polePs_ || !sphereVs_ ||
            !spherePs_ || !skyVs_ || !skyPs_ || !cb_ || FAILED(gpu.dev->CreateRasterizerState(&rd, raster_.Put())) ||
            FAILED(gpu.dev->CreateDepthStencilState(&dd, depthState_.Put()))) {
            if (why.empty()) {
                why = "Cloth shaders failed";
            }
            return false;
        }
        Reset();
        return static_cast<bool>(pos_);
    }

    void Reset() override {
        spacing_ = 3.0f / static_cast<float>(nx_ - 1);
        std::vector<float> p, v;
        for (UINT y = 0; y < ny_; ++y) {
            for (UINT x = 0; x < nx_; ++x) {
                p.insert(p.end(), {static_cast<float>(x) * spacing_, 2.4f - static_cast<float>(y) * spacing_,
                                   0.002f * static_cast<float>(x % 3), x == 0 ? 0.0f : 1.0f});
                v.insert(v.end(), {0, 0, 0, 0});
            }
        }
        const UINT n = nx_ * ny_;
        std::vector<std::uint32_t> m(n, 0);
        pos_ = MakeStructured(gpu_.dev, 16, n, p.data());
        vel_ = MakeStructured(gpu_.dev, 16, n, v.data());
        predA_ = MakeStructured(gpu_.dev, 16, n, p.data());
        predB_ = MakeStructured(gpu_.dev, 16, n, p.data());
        mask_ = MakeStructured(gpu_.dev, 4, n, m.data());
        time_ = 0;
    }

    void Update(double dt) override {
        if (dt <= 0 || !pos_) {
            return;
        }
        time_ += dt;
        const int substeps = 6;
        const int iterations = gpu_.software ? 6 : 8;
        timer_.Begin(gpu_.dev, gpu_.ctx);
        for (int s = 0; s < substeps; ++s) {
            Constants k = Make(static_cast<float>(1.0 / 60.0 / substeps));
            gpu_.ctx->UpdateSubresource(cb_.Get(), 0, nullptr, &k, 0, 0);
            ID3D11Buffer* cb[] = {cb_.Get()};
            gpu_.ctx->CSSetConstantBuffers(0, 1, cb);
            ID3D11UnorderedAccessView* uav[] = {pos_.uav.Get(), vel_.uav.Get(), predA_.uav.Get(), predB_.uav.Get(),
                                                mask_.uav.Get()};
            gpu_.ctx->CSSetUnorderedAccessViews(0, 5, uav, nullptr);
            const UINT groups = (nx_ * ny_ + 255) / 256;
            gpu_.ctx->CSSetShader(predict_.Get(), nullptr, 0);
            gpu_.ctx->Dispatch(groups, 1, 1);
            for (int i = 0; i < iterations; ++i) {
                gpu_.ctx->CSSetShader((i % 2 == 0 ? solveAB_ : solveBA_).Get(), nullptr, 0);
                gpu_.ctx->Dispatch(groups, 1, 1);
            }
            gpu_.ctx->CSSetShader(finish_.Get(), nullptr, 0);
            gpu_.ctx->Dispatch(groups, 1, 1);
        }
        ID3D11UnorderedAccessView* none[5] = {};
        gpu_.ctx->CSSetUnorderedAccessViews(0, 5, none, nullptr);
        timer_.End(gpu_.ctx, static_cast<double>(nx_) * ny_ * substeps * (iterations + 2));
    }

    void Draw(const Frame& f) override {
        frameW_ = f.width;
        frameH_ = f.height;
        if (depthW_ != f.width || depthH_ != f.height) {
            D3D11_TEXTURE2D_DESC td{};
            td.Width = f.width;
            td.Height = f.height;
            td.MipLevels = 1;
            td.ArraySize = 1;
            td.Format = DXGI_FORMAT_D32_FLOAT;
            td.SampleDesc.Count = 1;
            td.Usage = D3D11_USAGE_DEFAULT;
            td.BindFlags = D3D11_BIND_DEPTH_STENCIL;
            depth_.Reset();
            dsv_.Reset();
            ComPtr<ID3D11Texture2D> tex;
            if (FAILED(gpu_.dev->CreateTexture2D(&td, nullptr, tex.Put())) ||
                FAILED(gpu_.dev->CreateDepthStencilView(tex.Get(), nullptr, dsv_.Put()))) {
                return;
            }
            depth_ = tex;
            depthW_ = f.width;
            depthH_ = f.height;
        }
        Constants k = Make(0);
        gpu_.ctx->UpdateSubresource(cb_.Get(), 0, nullptr, &k, 0, 0);
        auto* ctx = gpu_.ctx;
        ctx->ClearDepthStencilView(dsv_.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);
        ID3D11RenderTargetView* rtv[] = {f.back};
        ctx->OMSetRenderTargets(1, rtv, nullptr);
        ctx->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFF);
        SetViewport(ctx, 0, 0, static_cast<float>(f.width), static_cast<float>(f.height));
        ctx->RSSetState(raster_.Get());
        ctx->IASetInputLayout(nullptr);
        ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx->VSSetShader(skyVs_.Get(), nullptr, 0);
        ctx->PSSetShader(skyPs_.Get(), nullptr, 0);
        ctx->Draw(3, 0);

        ctx->OMSetRenderTargets(1, rtv, dsv_.Get());
        ctx->OMSetDepthStencilState(depthState_.Get(), 0);
        ID3D11Buffer* cb[] = {cb_.Get()};
        ctx->VSSetConstantBuffers(0, 1, cb);
        ctx->PSSetConstantBuffers(0, 1, cb);
        ID3D11ShaderResourceView* srv[] = {pos_.srv.Get(), mask_.srv.Get()};
        ctx->VSSetShaderResources(0, 2, srv);
        ctx->VSSetShader(vs_.Get(), nullptr, 0);
        ctx->PSSetShader(ps_.Get(), nullptr, 0);
        ctx->Draw((nx_ - 1) * (ny_ - 1) * 6, 0);
        ctx->VSSetShader(poleVs_.Get(), nullptr, 0);
        ctx->PSSetShader(polePs_.Get(), nullptr, 0);
        ctx->Draw(48, 0);
        ctx->VSSetShader(sphereVs_.Get(), nullptr, 0);
        ctx->PSSetShader(spherePs_.Get(), nullptr, 0);
        ctx->Draw(6, 0);
        ID3D11ShaderResourceView* none[] = {nullptr, nullptr};
        ctx->VSSetShaderResources(0, 2, none);
        ctx->OMSetDepthStencilState(nullptr, 0);
        ctx->OMSetRenderTargets(1, rtv, nullptr);
    }

    void Describe(Hud& h) override {
        timer_.Collect(gpu_.ctx, false);
        h.title = "Cloth";
        h.subtitle = "Position-based dynamics \xC2\xB7 Direct3D 11 compute";
        char buf[200];
        std::snprintf(buf, sizeof buf, "%s particles   \xC2\xB7   %s links   \xC2\xB7   %.1f M particle updates/s",
                      Thousands(static_cast<std::uint64_t>(nx_) * ny_).c_str(),
                      Thousands(static_cast<std::uint64_t>(nx_) * ny_ * 6).c_str(), timer_.Rate() / 1e6);
        h.work = buf;
        std::snprintf(buf, sizeof buf, "Wind %s   \xC2\xB7   tearing %s   \xC2\xB7   6 sub-steps \xC3\x97 %d constraint passes",
                      windLevel_ == 0 ? "calm" : windLevel_ == 1 ? "breeze" : "gale", tear_ ? "on" : "off",
                      gpu_.software ? 6 : 8);
        h.detail = buf;
        h.keys = "drag  pull the cloth     right-drag  cut     W  wind     T  tearing     \xE2\x86\x90 / \xE2\x86\x92  orbit"
                 "     wheel  zoom     Space  pause     R  reset";
        h.gpuMs = timer_.Ms();
    }

    void Key(WPARAM k) override {
        if (k == 'W') {
            windLevel_ = (windLevel_ + 1) % 3;
        } else if (k == 'T') {
            tear_ = !tear_;
        } else if (k == VK_LEFT) {
            yaw_ -= 0.15f;
        } else if (k == VK_RIGHT) {
            yaw_ += 0.15f;
        }
    }
    void MouseDown(float x, float y, bool right) override {
        mouseMode_ = right ? 2u : 1u;
        mouse_[0] = x;
        mouse_[1] = y;
    }
    void MouseMove(float x, float y) override {
        mouse_[0] = x;
        mouse_[1] = y;
    }
    void MouseUp() override { mouseMode_ = 0; }
    void Wheel(int d) override { distance_ = std::clamp(distance_ * (d > 0 ? 0.9f : 1.1f), 2.5f, 12.0f); }

    void Prepare() override {
        timer_.SetSync(true);
        for (int i = 0; i < 150; ++i) {
            Update(1.0 / 60.0);
            if (i % 10 == 9) {
                WaitForGpu(gpu_.dev, gpu_.ctx);
            }
        }
    }

private:
    Constants Make(float dt) const {
        const float target[3] = {1.4f, 1.3f, 0.0f};
        const float eye[3] = {target[0] + distance_ * std::sin(yaw_), 1.7f, target[2] + distance_ * std::cos(yaw_)};
        const float up[3] = {0, 1, 0};
        const float aspect = frameH_ > 0 ? static_cast<float>(frameW_) / static_cast<float>(frameH_) : 16.0f / 9.0f;
        const Mat4 vp = Multiply(PerspectiveRH(0.85f, aspect, 0.05f, 100.0f), LookAtRH(eye, target, up));
        static const float kWind[3] = {0.0f, 9.0f, 17.0f};
        const float wz = static_cast<float>(1.5 * std::sin(time_ * 0.37));
        // The sphere swings through the flag every few seconds.
        const double phase = std::sin(time_ * 0.35);
        Constants k{vp,
                    nx_,
                    ny_,
                    spacing_,
                    dt,
                    {kWind[windLevel_], 0.0f, wz, 0.6f},
                    {1.9f, 1.05f, static_cast<float>(2.4 * phase), 0.34f},
                    {mouse_[0], mouse_[1]},
                    18.0f * (frameH_ > 0 ? static_cast<float>(frameH_) / 720.0f : 1.0f),
                    mouseMode_,
                    {static_cast<float>(frameW_), static_cast<float>(frameH_)},
                    tear_ ? scenes::kClothTearStretch : 0.0f,
                    static_cast<float>(time_),
                    {eye[0], eye[1], eye[2], 0}};
        return k;
    }

    Gpu gpu_;
    UINT nx_ = 0, ny_ = 0;
    float spacing_ = 0.03f;
    ComPtr<ID3D11ComputeShader> predict_, solveAB_, solveBA_, finish_;
    ComPtr<ID3D11VertexShader> vs_, poleVs_, sphereVs_, skyVs_;
    ComPtr<ID3D11PixelShader> ps_, polePs_, spherePs_, skyPs_;
    ComPtr<ID3D11Buffer> cb_;
    ComPtr<ID3D11RasterizerState> raster_;
    ComPtr<ID3D11DepthStencilState> depthState_;
    ComPtr<ID3D11Texture2D> depth_;
    ComPtr<ID3D11DepthStencilView> dsv_;
    UINT depthW_ = 0, depthH_ = 0;
    GpuBuffer pos_, vel_, predA_, predB_, mask_;
    GpuTimer timer_;
    double time_ = 0;
    int windLevel_ = 1;
    bool tear_ = true;
    UINT mouseMode_ = 0;
    float mouse_[2] = {0, 0};
    float yaw_ = 0.35f, distance_ = 5.6f;
    UINT frameW_ = 0, frameH_ = 0;
};

} // namespace

std::unique_ptr<Scene> MakeClothScene() { return std::make_unique<ClothScene>(); }

} // namespace ss::watch
