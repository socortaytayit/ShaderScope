// ShaderScope — Watch scene "Ray tracing": spheres of mirror, glass, gold and paint over a
// checkered floor, rendered with DirectX Raytracing 1.1 inline ray queries (Shader Model
// 6.5, hardware RT cores where present). The top-level acceleration structure is rebuilt
// every frame as the spheres move. Shaders are compiled at run time by the bundled DXC
// (dxcompiler.dll + dxil.dll). The image is read back and shown through Direct3D 11.
#include "watch_scene.h"

#include <d3d12.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numbers>
#include <vector>

#include "scenes.h"

namespace ss::watch {
namespace {

// The few DXC interfaces needed, declared here (same layout as dxcapi.h).
struct DxcSource {
    LPCVOID ptr;
    SIZE_T size;
    UINT encoding;
};
struct IDxcBlobLite : public IUnknown {
    virtual LPVOID STDMETHODCALLTYPE GetBufferPointer() = 0;
    virtual SIZE_T STDMETHODCALLTYPE GetBufferSize() = 0;
};
struct IDxcResultLite : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE GetStatus(HRESULT* status) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetResult(IDxcBlobLite** result) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetErrorBuffer(IDxcBlobLite** errors) = 0;
};
struct IDxcCompiler3Lite : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE Compile(const DxcSource* source, LPCWSTR* args, UINT32 argCount,
                                              IUnknown* includeHandler, REFIID riid, LPVOID* result) = 0;
};
using DxcCreateInstanceFn = HRESULT(WINAPI*)(REFCLSID, REFIID, LPVOID*);
constexpr CLSID kCLSID_DxcCompiler = {0x73e22d93, 0xe6ce, 0x47f3, {0xb5, 0xbf, 0xf0, 0x66, 0x4f, 0x39, 0xc1, 0xb0}};
constexpr IID kIID_IDxcCompiler3 = {0x228b4687, 0x5a6a, 0x4730, {0x90, 0x0c, 0x97, 0x02, 0xb2, 0x20, 0x3f, 0x54}};
constexpr IID kIID_IDxcResult = {0x58346cda, 0xdde7, 0x4497, {0x94, 0x61, 0x6f, 0x87, 0xaf, 0x5e, 0x06, 0x59}};

const char* kRayShader = R"(
struct Sphere { float3 c; float r; int mat; float3 col; };
cbuffer C : register(b0) {
    float4 eye; float4 fwd; float4 right; float4 up; float4 sun;
    uint W; uint H; uint bounces; float time;
};
RaytracingAccelerationStructure scene : register(t0);
StructuredBuffer<Sphere> spheres : register(t1);
RWStructuredBuffer<uint> outPix : register(u0);

float3 Sky(float3 d) {
    float3 sky = lerp(float3(0.80, 0.86, 0.95), float3(0.20, 0.40, 0.78), saturate(d.y * 1.4));
    if (d.y < 0) sky = lerp(float3(0.80, 0.86, 0.95), float3(0.35, 0.33, 0.32), saturate(-d.y * 3));
    float s = max(dot(d, sun.xyz), 0);
    return sky + float3(1.0, 0.92, 0.78) * (pow(s, 900) * 30 + pow(s, 12) * 0.25);
}

bool Trace(float3 o, float3 d, out float t, out uint inst) {
    RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    RayDesc r; r.Origin = o; r.Direction = d; r.TMin = 1e-3; r.TMax = 1e4;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xFF, r);
    q.Proceed();
    t = 0; inst = 0;
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) { t = q.CommittedRayT(); inst = q.CommittedInstanceID(); return true; }
    return false;
}

bool Blocked(float3 o, float3 d) {
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    RayDesc r; r.Origin = o; r.Direction = d; r.TMin = 1e-3; r.TMax = 1e4;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xFF, r);
    q.Proceed();
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}

groupshared uint groupRays;
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex, uint3 g : SV_GroupID) {
    if (gi == 0) groupRays = 0;
    GroupMemoryBarrierWithGroupSync();
    uint rays = 0;
    if (id.x < W && id.y < H) {
        float2 ndc = (float2(id.xy) + 0.5) / float2(W, H) * 2 - 1;
        float3 d = normalize(fwd.xyz + ndc.x * right.xyz - ndc.y * up.xyz);
        float3 o = eye.xyz;
        float3 through = 1, col = 0;
        for (uint b = 0; b <= bounces; ++b) {
            float t; uint inst;
            ++rays;
            if (!Trace(o, d, t, inst)) { col += through * Sky(d); break; }
            float3 p = o + d * t;
            float3 n, albedo;
            int mat;
            if (inst == 0) {
                n = float3(0, 1, 0);
                float c = (int(floor(p.x)) + int(floor(p.z))) & 1;
                albedo = lerp(float3(0.82, 0.82, 0.80), float3(0.16, 0.17, 0.20), c);
                mat = 0;
            } else {
                // The mesh only approximates the sphere: move the hit onto the exact surface so
                // bounced rays cannot hit their own sphere again.
                Sphere s = spheres[inst - 1];
                float3 oc = o - s.c;
                float bq = dot(oc, d), cq = dot(oc, oc) - s.r * s.r, disc = bq * bq - cq;
                if (disc > 0) {
                    float sq = sqrt(disc), t0 = -bq - sq, t1 = -bq + sq;
                    float te = abs(t0 - t) < abs(t1 - t) ? t0 : t1;
                    if (te > 0) p = o + d * te;
                }
                n = normalize(p - s.c);
                p = s.c + n * s.r;
                albedo = s.col;
                mat = s.mat;
            }
            bool inside = dot(d, n) > 0;
            float3 nn = inside ? -n : n;
            if (mat == 0) {
                ++rays;
                float lit = Blocked(p + nn * 2e-3, sun.xyz) ? 0 : saturate(dot(nn, sun.xyz));
                float3 ambient = lerp(float3(0.30, 0.29, 0.28), float3(0.45, 0.55, 0.75), nn.y * 0.5 + 0.5);
                float3 direct = albedo * (lit * float3(1.0, 0.93, 0.82) * 1.15 + ambient * 0.35);
                float refl = inst == 0 ? 0.22 : 0.06;
                col += through * direct * (1 - refl);
                through *= refl;
                d = reflect(d, nn);
                o = p + nn * 2e-3;
            } else if (mat == 1 || mat == 3) {
                through *= mat == 3 ? float3(1.0, 0.78, 0.36) : float3(0.92, 0.93, 0.95);
                d = reflect(d, nn);
                o = p + nn * 2e-3;
            } else {
                float eta = inside ? 1.5 : 1 / 1.5;
                float cosi = saturate(-dot(d, nn));
                float fres = 0.04 + 0.96 * pow(1 - cosi, 5);
                float3 r = refract(d, nn, eta);
                if (dot(r, r) < 1e-6) {
                    d = reflect(d, nn);
                    o = p + nn * 2e-3;
                } else {
                    col += through * fres * Sky(reflect(d, nn));
                    through *= (1 - fres) * float3(0.96, 0.99, 1.0);
                    d = r;
                    o = p - nn * 6e-3;   // below the mesh facets, which sit just inside the sphere
                }
            }
            if (max(through.x, max(through.y, through.z)) < 0.02) break;
        }
        col = col / (1 + col * 0.25);                  // gentle tone map
        col = pow(saturate(col), 1 / 2.2);
        uint3 c8 = uint3(col * 255 + 0.5);
        outPix[id.y * W + id.x] = c8.r | (c8.g << 8) | (c8.b << 16) | 0xFF000000u;
    }
    InterlockedAdd(groupRays, rays);
    GroupMemoryBarrierWithGroupSync();
    if (gi == 0) outPix[W * H + g.y * ((W + 7) / 8) + g.x] = groupRays;
}
)";

const char* kRtBlit = R"(
Texture2D<float4> src : register(t0);
SamplerState smp : register(s0);
float4 main(F i) : SV_Target { return float4(src.Sample(smp, i.uv).rgb, 1); }
)";

struct Constants {
    float eye[4], fwd[4], right[4], up[4], sun[4];
    UINT W, H, bounces;
    float time;
};

struct GpuSphere {
    float c[3];
    float r;
    int mat;
    float col[3];
};

// DLL kept loaded until everything that came from it is released (first member).
struct Dll {
    HMODULE h = nullptr;
    Dll() = default;
    Dll(const Dll&) = delete;
    Dll& operator=(const Dll&) = delete;
    ~Dll() {
        if (h != nullptr) {
            FreeLibrary(h);
        }
    }
};

std::wstring ExeFolder() {
    wchar_t path[MAX_PATH * 2] = {};
    const DWORD n = GetModuleFileNameW(nullptr, path, static_cast<DWORD>(std::size(path)));
    std::wstring p(path, n);
    const auto slash = p.find_last_of(L"\\/");
    return slash == std::wstring::npos ? std::wstring() : p.substr(0, slash + 1);
}

class RayTracingScene final : public Scene {
public:
    ~RayTracingScene() override {
        if (event_ != nullptr) {
            CloseHandle(event_);
        }
    }

    bool Init(const Gpu& gpu, std::string& why) override {
        gpu_ = gpu;
        D3D11_SAMPLER_DESC sd{};
        sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
        sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
        sd.MaxLOD = D3D11_FLOAT32_MAX;
        const std::string blit = std::string(kFullscreenVS) + kRtBlit;
        vs_ = MakeVs(gpu, blit.c_str(), "vsfull", why);
        ps_ = MakePs(gpu, blit.c_str(), "main", why);
        if (!vs_ || !ps_ || FAILED(gpu.dev->CreateSamplerState(&sd, sampler_.Put()))) {
            return false;
        }
        // From here on, a missing feature is reported in the HUD, not as a failure.
        if (!Setup(reason_)) {
            unsupported_ = true;
        }
        return true;
    }

    bool Unsupported() const override { return unsupported_; }

    void Update(double dt) override { time_ += dt; }

    void Draw(const Frame& f) override {
        auto* ctx = gpu_.ctx;
        ID3D11RenderTargetView* rtv[] = {f.back};
        ctx->OMSetRenderTargets(1, rtv, nullptr);
        if (unsupported_) {
            const float c[4] = {0.05f, 0.06f, 0.09f, 1};
            ctx->ClearRenderTargetView(f.back, c);
            return;
        }
        // Render at the window's size (capped), smaller on a software GPU.
        const float cap = gpu_.software ? 480.0f : 1920.0f;
        const float s = std::min(1.0f, cap / static_cast<float>(f.width));
        const UINT w = std::max(64u, static_cast<UINT>(static_cast<float>(f.width) * s));
        const UINT h = std::max(36u, static_cast<UINT>(static_cast<float>(f.height) * s));
        if ((w != w_ || h != h_) && !Resize(w, h)) {
            unsupported_ = true;
            reason_ = "Not enough memory for the ray-traced image";
            return;
        }
        if (!Render()) {
            unsupported_ = true;
            reason_ = "Ray tracing failed on the GPU";
            return;
        }
        ctx->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFF);
        SetViewport(ctx, 0, 0, static_cast<float>(f.width), static_cast<float>(f.height));
        ctx->IASetInputLayout(nullptr);
        ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx->VSSetShader(vs_.Get(), nullptr, 0);
        ctx->PSSetShader(ps_.Get(), nullptr, 0);
        ID3D11ShaderResourceView* srv[] = {imageSrv_.Get()};
        ID3D11SamplerState* smp[] = {sampler_.Get()};
        ctx->PSSetShaderResources(0, 1, srv);
        ctx->PSSetSamplers(0, 1, smp);
        ctx->Draw(3, 0);
        ID3D11ShaderResourceView* none[] = {nullptr};
        ctx->PSSetShaderResources(0, 1, none);
    }

    void Describe(Hud& h) override {
        h.title = "Ray tracing";
        h.subtitle = "DirectX Raytracing 1.1 \xC2\xB7 inline ray queries";
        h.keys = "drag  orbit     wheel  zoom     B  bounces     Space  pause     R  reset camera";
        if (unsupported_) {
            h.error = reason_;
            return;
        }
        char buf[220];
        std::snprintf(buf, sizeof buf, "%u\xC3\x97%u   \xC2\xB7   up to %u bounces   \xC2\xB7   %.0f M rays/s   \xC2\xB7   %.2f rays per pixel",
                      w_, h_, bounces_, raysPerSecond_ / 1e6, raysPerPixel_);
        h.work = buf;
        h.detail = "Mirror, glass, gold and paint   \xC2\xB7   scene rebuilt every frame   \xC2\xB7   shadows, reflections, refraction";
        h.gpuMs = gpuMs_;
    }

    void Key(WPARAM k) override {
        if (k == 'B') {
            bounces_ = bounces_ >= 8 ? 1 : bounces_ + 1;
        }
    }
    void Reset() override {
        yaw_ = 0.6f;
        pitch_ = 0.32f;
        distance_ = 9.0f;
    }
    void MouseDown(float x, float y, bool) override {
        dragging_ = true;
        dragX_ = x;
        dragY_ = y;
    }
    void MouseMove(float x, float y) override {
        if (!dragging_) {
            return;
        }
        yaw_ -= (x - dragX_) * 0.005f;
        pitch_ = std::clamp(pitch_ + (y - dragY_) * 0.004f, 0.05f, 1.3f);
        dragX_ = x;
        dragY_ = y;
    }
    void MouseUp() override { dragging_ = false; }
    void Wheel(int d) override { distance_ = std::clamp(distance_ * (d > 0 ? 0.9f : 1.1f), 4.0f, 20.0f); }
    void Prepare() override { time_ = 2.4; }

private:
    bool Setup(std::string& why) {
        dxc_.h = LoadLibraryExW((ExeFolder() + L"dxcompiler.dll").c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        const auto create = dxc_.h == nullptr
                                ? nullptr
                                : reinterpret_cast<DxcCreateInstanceFn>(
                                      reinterpret_cast<void*>(GetProcAddress(dxc_.h, "DxcCreateInstance")));
        if (create == nullptr || FAILED(create(kCLSID_DxcCompiler, kIID_IDxcCompiler3, compiler_.PutVoid()))) {
            why = "The shader compiler (dxcompiler.dll) is missing";
            return false;
        }
        if (FAILED(D3D12CreateDevice(gpu_.adapter->adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_ID3D12Device5,
                                     dev_.PutVoid()))) {
            why = "This GPU has no Direct3D 12 device with ray tracing";
            return false;
        }
        D3D12_FEATURE_DATA_D3D12_OPTIONS5 o5{};
        D3D12_FEATURE_DATA_SHADER_MODEL sm{D3D_SHADER_MODEL_6_5};
        if (FAILED(dev_->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &o5, sizeof o5)) ||
            o5.RaytracingTier < D3D12_RAYTRACING_TIER_1_1) {
            why = "This GPU or driver has no DirectX Raytracing 1.1";
            return false;
        }
        if (FAILED(dev_->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof sm)) ||
            sm.HighestShaderModel < D3D_SHADER_MODEL_6_5) {
            why = "This GPU or driver has no Shader Model 6.5";
            return false;
        }
        D3D12_COMMAND_QUEUE_DESC q{};
        q.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        D3D12_QUERY_HEAP_DESC qh{};
        qh.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        qh.Count = 2;
        if (FAILED(dev_->CreateCommandQueue(&q, IID_ID3D12CommandQueue, queue_.PutVoid())) ||
            FAILED(dev_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_ID3D12CommandAllocator,
                                                alloc_.PutVoid())) ||
            FAILED(dev_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc_.Get(), nullptr,
                                           IID_ID3D12GraphicsCommandList4, list_.PutVoid())) ||
            FAILED(dev_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_ID3D12Fence, fence_.PutVoid())) ||
            FAILED(queue_->GetTimestampFrequency(&tickHz_)) ||
            FAILED(dev_->CreateQueryHeap(&qh, IID_ID3D12QueryHeap, queries_.PutVoid()))) {
            why = "Direct3D 12 setup failed";
            return false;
        }
        list_->Close();
        event_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        return Pipeline(why) && Geometry(why);
    }

#if defined(__GNUC__) && !defined(__clang__)
// GCC reports a false "<anonymous> is used uninitialized" for the call through the
// hand-declared DXC interface; every argument below is initialised.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wuninitialized"
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
    bool Pipeline(std::string& why) {
        const DxcSource src{kRayShader, std::strlen(kRayShader), 65001 /* UTF-8 */};
        LPCWSTR args[] = {L"-T", L"cs_6_5", L"-E", L"main", L"-O3"};
        ComPtr<IDxcResultLite> result;
        HRESULT status = E_FAIL;
        const IID resultIid = kIID_IDxcResult;
        void** out = result.PutVoid();
        if (FAILED(compiler_->Compile(&src, args, static_cast<UINT32>(std::size(args)), nullptr, resultIid, out)) ||
            FAILED(result->GetStatus(&status)) || FAILED(status)) {
            why = "The ray tracing shader did not compile";
            ComPtr<IDxcBlobLite> errors;
            if (result && SUCCEEDED(result->GetErrorBuffer(errors.Put())) && errors && errors->GetBufferSize() > 0) {
                why += ": " + std::string(static_cast<const char*>(errors->GetBufferPointer()),
                                          std::min<SIZE_T>(errors->GetBufferSize(), 600));
            }
            return false;
        }
        ComPtr<IDxcBlobLite> code;
        if (FAILED(result->GetResult(code.Put())) || !code) {
            why = "The ray tracing shader did not compile";
            return false;
        }
        D3D12_ROOT_PARAMETER params[4]{};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        params[2].Descriptor.ShaderRegister = 1;
        params[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        for (auto& p : params) {
            p.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        }
        D3D12_ROOT_SIGNATURE_DESC rs{};
        rs.NumParameters = 4;
        rs.pParameters = params;
        ComPtr<ID3DBlob> blob, error;
        if (FAILED(D3D12SerializeRootSignature(&rs, D3D_ROOT_SIGNATURE_VERSION_1, blob.Put(), error.Put())) ||
            FAILED(dev_->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_ID3D12RootSignature,
                                             root_.PutVoid()))) {
            why = "Root signature failed";
            return false;
        }
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
        pd.pRootSignature = root_.Get();
        pd.CS = {code->GetBufferPointer(), code->GetBufferSize()};
        if (FAILED(dev_->CreateComputePipelineState(&pd, IID_ID3D12PipelineState, pso_.PutVoid()))) {
            why = "Ray tracing pipeline failed";
            return false;
        }
        return true;
    }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

    ComPtr<ID3D12Resource> Buffer(UINT64 size, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_STATES state,
                                  bool uav = false) {
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = heap;
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = std::max<UINT64>(size, 256);
        rd.Height = 1;
        rd.DepthOrArraySize = 1;
        rd.MipLevels = 1;
        rd.SampleDesc.Count = 1;
        rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        rd.Flags = uav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
        ComPtr<ID3D12Resource> r;
        dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, state, nullptr, IID_ID3D12Resource, r.PutVoid());
        return r;
    }

    ComPtr<ID3D12Resource> Upload(const void* data, UINT64 size) {
        ComPtr<ID3D12Resource> r = Buffer(size, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        void* p = nullptr;
        const D3D12_RANGE none{0, 0};
        if (r && SUCCEEDED(r->Map(0, &none, &p))) {
            std::memcpy(p, data, static_cast<std::size_t>(size));
            r->Unmap(0, nullptr);
        }
        return r;
    }

    bool SubmitAndWait() {
        if (FAILED(list_->Close())) {
            return false;
        }
        ID3D12CommandList* lists[] = {list_.Get()};
        queue_->ExecuteCommandLists(1, lists);
        ++fenceValue_;
        queue_->Signal(fence_.Get(), fenceValue_);
        if (fence_->GetCompletedValue() < fenceValue_) {
            fence_->SetEventOnCompletion(fenceValue_, event_);
            WaitForSingleObject(event_, 60000);
        }
        return fence_->GetCompletedValue() >= fenceValue_ && SUCCEEDED(dev_->GetDeviceRemovedReason());
    }

    void UavBarrier(ID3D12Resource* r) {
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        b.UAV.pResource = r;
        list_->ResourceBarrier(1, &b);
    }

    void Transition(ID3D12Resource* r, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to) {
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = r;
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        b.Transition.StateBefore = from;
        b.Transition.StateAfter = to;
        list_->ResourceBarrier(1, &b);
    }

    // Builds one bottom-level structure (sphere mesh or floor) and returns it.
    ComPtr<ID3D12Resource> Blas(const std::vector<float>& v, const std::vector<std::uint32_t>& idx,
                                std::vector<ComPtr<ID3D12Resource>>& keep) {
        ComPtr<ID3D12Resource> vb = Upload(v.data(), v.size() * 4);
        ComPtr<ID3D12Resource> ib = Upload(idx.data(), idx.size() * 4);
        if (!vb || !ib) {
            return {};
        }
        D3D12_RAYTRACING_GEOMETRY_DESC g{};
        g.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
        g.Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE;
        g.Triangles.VertexBuffer.StartAddress = vb->GetGPUVirtualAddress();
        g.Triangles.VertexBuffer.StrideInBytes = 12;
        g.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
        g.Triangles.VertexCount = static_cast<UINT>(v.size() / 3);
        g.Triangles.IndexBuffer = ib->GetGPUVirtualAddress();
        g.Triangles.IndexFormat = DXGI_FORMAT_R32_UINT;
        g.Triangles.IndexCount = static_cast<UINT>(idx.size());
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS in{};
        in.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
        in.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
        in.NumDescs = 1;
        in.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
        in.pGeometryDescs = &g;
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO info{};
        dev_->GetRaytracingAccelerationStructurePrebuildInfo(&in, &info);
        ComPtr<ID3D12Resource> as = Buffer(info.ResultDataMaxSizeInBytes, D3D12_HEAP_TYPE_DEFAULT,
                                           D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, true);
        ComPtr<ID3D12Resource> scratch =
            Buffer(info.ScratchDataSizeInBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true);
        if (!as || !scratch) {
            return {};
        }
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd{};
        bd.Inputs = in;
        bd.DestAccelerationStructureData = as->GetGPUVirtualAddress();
        bd.ScratchAccelerationStructureData = scratch->GetGPUVirtualAddress();
        list_->BuildRaytracingAccelerationStructure(&bd, 0, nullptr);
        UavBarrier(as.Get());
        keep.insert(keep.end(), {vb, ib, scratch});
        return as;
    }

    bool Geometry(std::string& why) {
        std::vector<float> sv, fv = {-60, 0, -60, 60, 0, -60, 60, 0, 60, -60, 0, 60};
        std::vector<std::uint32_t> si, fi = {0, 2, 1, 0, 3, 2};
        scenes::Icosphere(3, sv, si);
        std::vector<ComPtr<ID3D12Resource>> keep;
        if (FAILED(alloc_->Reset()) || FAILED(list_->Reset(alloc_.Get(), nullptr))) {
            why = "Command list failed";
            return false;
        }
        sphereBlas_ = Blas(sv, si, keep);
        floorBlas_ = Blas(fv, fi, keep);
        if (!sphereBlas_ || !floorBlas_ || !SubmitAndWait()) {
            why = "Building the acceleration structures failed";
            return false;
        }
        // Per-frame data: instances, spheres and constants (upload heap, mapped).
        sphereCount_ = static_cast<UINT>(scenes::RtSpheres(0).size());
        const UINT instances = sphereCount_ + 1;
        instanceBuf_ = Buffer(sizeof(D3D12_RAYTRACING_INSTANCE_DESC) * instances, D3D12_HEAP_TYPE_UPLOAD,
                              D3D12_RESOURCE_STATE_GENERIC_READ);
        sphereBuf_ = Buffer(sizeof(GpuSphere) * sphereCount_, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        constBuf_ = Buffer(256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS in{};
        in.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
        in.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD;
        in.NumDescs = instances;
        in.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO info{};
        dev_->GetRaytracingAccelerationStructurePrebuildInfo(&in, &info);
        tlas_ = Buffer(info.ResultDataMaxSizeInBytes, D3D12_HEAP_TYPE_DEFAULT,
                       D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, true);
        tlasScratch_ =
            Buffer(info.ScratchDataSizeInBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true);
        tsReadback_ = Buffer(16, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        if (!instanceBuf_ || !sphereBuf_ || !constBuf_ || !tlas_ || !tlasScratch_ || !tsReadback_) {
            why = "Not enough GPU memory for ray tracing";
            return false;
        }
        Reset();
        return true;
    }

    bool Resize(UINT w, UINT h) {
        w_ = w;
        h_ = h;
        groups_ = ((w + 7) / 8) * ((h + 7) / 8);
        const UINT64 bytes = (static_cast<UINT64>(w) * h + groups_) * 4;
        out_ = Buffer(bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true);
        readback_ = Buffer(bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        D3D11_TEXTURE2D_DESC td{};
        td.Width = w;
        td.Height = h;
        td.MipLevels = 1;
        td.ArraySize = 1;
        td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_DEFAULT;
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        image_.Reset();
        imageSrv_.Reset();
        return out_ && readback_ && SUCCEEDED(gpu_.dev->CreateTexture2D(&td, nullptr, image_.Put())) &&
               SUCCEEDED(gpu_.dev->CreateShaderResourceView(image_.Get(), nullptr, imageSrv_.Put()));
    }

    bool Render() {
        // Scene data for this moment.
        const std::vector<scenes::RtSphere> spheres = scenes::RtSpheres(time_);
        void* p = nullptr;
        const D3D12_RANGE none{0, 0};
        if (FAILED(instanceBuf_->Map(0, &none, &p))) {
            return false;
        }
        auto* inst = static_cast<D3D12_RAYTRACING_INSTANCE_DESC*>(p);
        std::memset(inst, 0, sizeof(D3D12_RAYTRACING_INSTANCE_DESC) * (sphereCount_ + 1));
        inst[0].Transform[0][0] = inst[0].Transform[1][1] = inst[0].Transform[2][2] = 1;
        inst[0].InstanceID = 0;
        inst[0].InstanceMask = 0xFF;
        inst[0].AccelerationStructure = floorBlas_->GetGPUVirtualAddress();
        for (UINT i = 0; i < sphereCount_; ++i) {
            const scenes::RtSphere& s = spheres[i];
            D3D12_RAYTRACING_INSTANCE_DESC& d = inst[i + 1];
            d.Transform[0][0] = d.Transform[1][1] = d.Transform[2][2] = s.radius;
            d.Transform[0][3] = s.x;
            d.Transform[1][3] = s.y;
            d.Transform[2][3] = s.z;
            d.InstanceID = i + 1;
            d.InstanceMask = 0xFF;
            d.AccelerationStructure = sphereBlas_->GetGPUVirtualAddress();
        }
        instanceBuf_->Unmap(0, nullptr);
        if (FAILED(sphereBuf_->Map(0, &none, &p))) {
            return false;
        }
        auto* gs = static_cast<GpuSphere*>(p);
        for (UINT i = 0; i < sphereCount_; ++i) {
            const scenes::RtSphere& s = spheres[i];
            gs[i] = GpuSphere{{s.x, s.y, s.z}, s.radius, s.material, {s.r, s.g, s.b}};
        }
        sphereBuf_->Unmap(0, nullptr);

        // Camera orbiting the centre; right/up scaled by the field of view.
        const float yaw = yaw_ + (dragging_ ? 0.0f : static_cast<float>(time_ * 0.06));
        const float eye[3] = {distance_ * std::sin(yaw) * std::cos(pitch_), 1.0f + distance_ * std::sin(pitch_),
                              distance_ * std::cos(yaw) * std::cos(pitch_)};
        float fwd[3] = {-eye[0], 1.0f - eye[1], -eye[2]};
        const float fl = std::sqrt(fwd[0] * fwd[0] + fwd[1] * fwd[1] + fwd[2] * fwd[2]);
        for (float& c : fwd) {
            c /= fl;
        }
        float right[3] = {-fwd[2], 0, fwd[0]};
        const float rl = std::sqrt(right[0] * right[0] + right[2] * right[2]);
        right[0] /= rl;
        right[2] /= rl;
        const float up[3] = {right[1] * fwd[2] - right[2] * fwd[1], right[2] * fwd[0] - right[0] * fwd[2],
                             right[0] * fwd[1] - right[1] * fwd[0]};
        const float ty = std::tan(0.42f), tx = ty * static_cast<float>(w_) / static_cast<float>(h_);
        const float sl = std::sqrt(0.5f * 0.5f + 0.8f * 0.8f + 0.3f * 0.3f);
        Constants k{{eye[0], eye[1], eye[2], 0},
                    {fwd[0], fwd[1], fwd[2], 0},
                    {right[0] * tx, right[1] * tx, right[2] * tx, 0},
                    {up[0] * ty, up[1] * ty, up[2] * ty, 0},
                    {0.5f / sl, 0.8f / sl, 0.3f / sl, 0},
                    w_,
                    h_,
                    bounces_,
                    static_cast<float>(time_)};
        if (FAILED(constBuf_->Map(0, &none, &p))) {
            return false;
        }
        std::memcpy(p, &k, sizeof k);
        constBuf_->Unmap(0, nullptr);

        if (FAILED(alloc_->Reset()) || FAILED(list_->Reset(alloc_.Get(), nullptr))) {
            return false;
        }
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd{};
        bd.Inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
        bd.Inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD;
        bd.Inputs.NumDescs = sphereCount_ + 1;
        bd.Inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
        bd.Inputs.InstanceDescs = instanceBuf_->GetGPUVirtualAddress();
        bd.DestAccelerationStructureData = tlas_->GetGPUVirtualAddress();
        bd.ScratchAccelerationStructureData = tlasScratch_->GetGPUVirtualAddress();
        list_->BuildRaytracingAccelerationStructure(&bd, 0, nullptr);
        UavBarrier(tlas_.Get());
        list_->SetComputeRootSignature(root_.Get());
        list_->SetPipelineState(pso_.Get());
        list_->SetComputeRootConstantBufferView(0, constBuf_->GetGPUVirtualAddress());
        list_->SetComputeRootShaderResourceView(1, tlas_->GetGPUVirtualAddress());
        list_->SetComputeRootShaderResourceView(2, sphereBuf_->GetGPUVirtualAddress());
        list_->SetComputeRootUnorderedAccessView(3, out_->GetGPUVirtualAddress());
        list_->EndQuery(queries_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
        list_->Dispatch((w_ + 7) / 8, (h_ + 7) / 8, 1);
        list_->EndQuery(queries_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
        list_->ResolveQueryData(queries_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, tsReadback_.Get(), 0);
        const UINT64 bytes = (static_cast<UINT64>(w_) * h_ + groups_) * 4;
        Transition(out_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        list_->CopyBufferRegion(readback_.Get(), 0, out_.Get(), 0, bytes);
        Transition(out_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        if (!SubmitAndWait()) {
            return false;
        }
        const D3D12_RANGE all{0, static_cast<SIZE_T>(bytes)};
        if (FAILED(readback_->Map(0, &all, &p))) {
            return false;
        }
        const auto* px = static_cast<const std::uint32_t*>(p);
        gpu_.ctx->UpdateSubresource(image_.Get(), 0, nullptr, px, w_ * 4, 0);
        double rays = 0;
        for (UINT i = 0; i < groups_; ++i) {
            rays += px[static_cast<std::size_t>(w_) * h_ + i];
        }
        readback_->Unmap(0, &none);
        const D3D12_RANGE ts{0, 16};
        if (SUCCEEDED(tsReadback_->Map(0, &ts, &p))) {
            const auto* t = static_cast<const UINT64*>(p);
            if (t[1] > t[0]) {
                const double sec = static_cast<double>(t[1] - t[0]) / static_cast<double>(tickHz_);
                gpuMs_ = gpuMs_ <= 0 ? sec * 1000 : gpuMs_ * 0.9 + sec * 100;
                const double rate = rays / sec;
                raysPerSecond_ = raysPerSecond_ <= 0 ? rate : raysPerSecond_ * 0.9 + rate * 0.1;
            }
            tsReadback_->Unmap(0, &none);
        }
        raysPerPixel_ = rays / (static_cast<double>(w_) * h_);
        return true;
    }

    Dll dxc_; // first member: unloaded last
    Gpu gpu_;
    ComPtr<IDxcCompiler3Lite> compiler_;
    ComPtr<ID3D12Device5> dev_;
    ComPtr<ID3D12CommandQueue> queue_;
    ComPtr<ID3D12CommandAllocator> alloc_;
    ComPtr<ID3D12GraphicsCommandList4> list_;
    ComPtr<ID3D12Fence> fence_;
    ComPtr<ID3D12QueryHeap> queries_;
    ComPtr<ID3D12RootSignature> root_;
    ComPtr<ID3D12PipelineState> pso_;
    ComPtr<ID3D12Resource> sphereBlas_, floorBlas_, tlas_, tlasScratch_, instanceBuf_, sphereBuf_, constBuf_, out_,
        readback_, tsReadback_;
    ComPtr<ID3D11VertexShader> vs_;
    ComPtr<ID3D11PixelShader> ps_;
    ComPtr<ID3D11SamplerState> sampler_;
    ComPtr<ID3D11Texture2D> image_;
    ComPtr<ID3D11ShaderResourceView> imageSrv_;
    HANDLE event_ = nullptr;
    UINT64 fenceValue_ = 0, tickHz_ = 1;
    UINT w_ = 0, h_ = 0, groups_ = 0, sphereCount_ = 0, bounces_ = 4;
    double time_ = 0, gpuMs_ = 0, raysPerSecond_ = 0, raysPerPixel_ = 0;
    float yaw_ = 0.6f, pitch_ = 0.32f, distance_ = 9.0f;
    bool dragging_ = false;
    float dragX_ = 0, dragY_ = 0;
    bool unsupported_ = false;
    std::string reason_;
};

} // namespace

std::unique_ptr<Scene> MakeRayTracingScene() { return std::make_unique<RayTracingScene>(); }

} // namespace ss::watch
