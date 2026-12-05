// ShaderScope — Watch scene "INT8": the Neural-art network computed twice on the GPU, once in
// FP32 and once quantised to 8-bit integers (weights and activations; dot4add_i8packed, the
// DP4a instruction, Shader Model 6.4). Shown side by side with a movable split, or as a
// difference image, with the time and throughput of each path and the image PSNR between
// them. Direct3D 12 compute; the images are read back and shown through Direct3D 11.
#include "watch_scene.h"

#include <d3d12.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "dxc.h"
#include "scenes.h"

namespace ss::watch {
namespace {

const char* kInt8Shader = R"(
cbuffer C : register(b0) {
    uint M; uint W; uint H; float time;
    float aspect; uint offW0; uint offOut; uint pad0;
    float4 pa; float4 pb; float4 pc; float4 pd;
    float4 scale[2];          // per-layer weight scales, layers 0..7
    uint4 woff[2];            // float weight offsets per layer
    uint4 qoff[2];            // packed int8 weight offsets per layer
    float4 bias[32];          // first-layer bias (128)
};
cbuffer L : register(b1) { uint layer; uint src; uint dst; uint lpad; };
StructuredBuffer<float> feat : register(t0);
StructuredBuffer<float> wf : register(t1);
StructuredBuffer<uint> wq : register(t2);
RWStructuredBuffer<float> actF : register(u0);   // 2 slots of M x 128
RWStructuredBuffer<uint> actQ : register(u1);    // 2 slots of M x 32 (packed int8)
RWStructuredBuffer<uint> image : register(u2);   // FP32 image, then INT8 image

float Scale(uint l) { return scale[l / 4][l % 4]; }
uint WOff(uint l) { return woff[l / 4][l % 4]; }
uint QOff(uint l) { return qoff[l / 4][l % 4]; }
float Bias(uint j) { return bias[j / 4][j % 4]; }
int Q(float v) { return clamp(int(round(v * 127.0)), -127, 127); }
uint Pack(int a, int b, int c, int d) { return (uint(a) & 0xFF) | ((uint(b) & 0xFF) << 8) | ((uint(c) & 0xFF) << 16) | ((uint(d) & 0xFF) << 24); }

// Layer 0 (8 -> 128, tanh) in FP32 for both paths, written as floats and as packed int8.
[numthreads(64, 1, 1)]
void layer0(uint3 id : SV_DispatchThreadID) {
    uint row = id.x;
    if (row >= M) return;
    float f[8];
    [unroll] for (uint k = 0; k < 8; ++k) f[k] = feat[row * 8 + k];
    for (uint j = 0; j < 128; j += 4) {
        float4 a;
        [unroll] for (uint c = 0; c < 4; ++c) {
            float s = Bias(j + c);
            [unroll] for (uint k = 0; k < 8; ++k) s += f[k] * wf[offW0 + k * 128 + j + c];
            a[c] = tanh(s);
            actF[row * 128 + j + c] = a[c];
        }
        actQ[row * 32 + j / 4] = Pack(Q(a.x), Q(a.y), Q(a.z), Q(a.w));
    }
}

// FP32 hidden layer: 16 rows x 64 columns per group, 4 columns per thread, K = 128 in chunks.
groupshared float As[16][33];
groupshared float Bs[32][65];
[numthreads(16, 16, 1)]
void gemm32(uint3 g : SV_GroupID, uint3 t : SV_GroupThreadID) {
    uint row = g.y * 16 + t.y, col = g.x * 64 + t.x * 4;
    uint ti = t.y * 16 + t.x;
    uint inBase = src * M * 128, outBase = dst * M * 128, w = WOff(layer);
    float4 acc = 0;
    for (uint k0 = 0; k0 < 128; k0 += 32) {
        for (uint i = ti; i < 16 * 32; i += 256) {
            uint r = i / 32, k = i % 32, gr = g.y * 16 + r;
            As[r][k] = gr < M ? actF[inBase + gr * 128 + k0 + k] : 0;
        }
        for (uint i2 = ti; i2 < 32 * 64; i2 += 256) {
            uint k = i2 / 64, c = i2 % 64;
            Bs[k][c] = wf[w + (k0 + k) * 128 + g.x * 64 + c];
        }
        GroupMemoryBarrierWithGroupSync();
        [unroll] for (uint k = 0; k < 32; ++k) {
            float a = As[t.y][k];
            acc += a * float4(Bs[k][t.x * 4], Bs[k][t.x * 4 + 1], Bs[k][t.x * 4 + 2], Bs[k][t.x * 4 + 3]);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (row < M) {
        actF[outBase + row * 128 + col] = tanh(acc.x);
        actF[outBase + row * 128 + col + 1] = tanh(acc.y);
        actF[outBase + row * 128 + col + 2] = tanh(acc.z);
        actF[outBase + row * 128 + col + 3] = tanh(acc.w);
    }
}

// INT8 hidden layer: same tiling, 8-bit activations and weights, DP4a, INT32 accumulators.
groupshared uint Aq[16][33];
groupshared uint Bq[64][33];
[numthreads(16, 16, 1)]
void gemm8(uint3 g : SV_GroupID, uint3 t : SV_GroupThreadID) {
    uint row = g.y * 16 + t.y, col = g.x * 64 + t.x * 4;
    uint ti = t.y * 16 + t.x;
    uint inBase = src * M * 32, outBase = dst * M * 32, w = QOff(layer);
    for (uint i = ti; i < 16 * 32; i += 256) {
        uint r = i / 32, k = i % 32, gr = g.y * 16 + r;
        Aq[r][k] = gr < M ? actQ[inBase + gr * 32 + k] : 0;
    }
    for (uint i2 = ti; i2 < 64 * 32; i2 += 256) {
        uint c = i2 / 32, k = i2 % 32;
        Bq[c][k] = wq[w + (g.x * 64 + c) * 32 + k];
    }
    GroupMemoryBarrierWithGroupSync();
    int acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    [unroll] for (uint k = 0; k < 32; ++k) {
        uint a = Aq[t.y][k];
        acc0 = dot4add_i8packed(a, Bq[t.x * 4][k], acc0);
        acc1 = dot4add_i8packed(a, Bq[t.x * 4 + 1][k], acc1);
        acc2 = dot4add_i8packed(a, Bq[t.x * 4 + 2][k], acc2);
        acc3 = dot4add_i8packed(a, Bq[t.x * 4 + 3][k], acc3);
    }
    if (row < M) {
        float s = Scale(layer) / 127.0;
        actQ[outBase + row * 32 + col / 4] =
            Pack(Q(tanh(acc0 * s)), Q(tanh(acc1 * s)), Q(tanh(acc2 * s)), Q(tanh(acc3 * s)));
    }
}

uint Shade(float4 o, uint row) {
    float2 uv = (float2(row % W, row / W) + 0.5) / float2(W, H);
    float3 col = pa.rgb + pb.rgb * cos(6.2831853 * (pc.rgb * (o.r * 1.6 + 0.02 * time) + pd.rgb));
    float light = 0.25 + 0.95 * pow(saturate(o.g), 1.5);
    col = col * light + pow(saturate(o.b), 8.0) * 0.6;
    float2 v = uv - 0.5;
    col *= 1 - 0.9 * dot(v, v);
    col = pow(saturate(col), 1 / 1.1);
    uint3 c8 = uint3(col * 255 + 0.5);
    return c8.r | (c8.g << 8) | (c8.b << 16) | 0xFF000000u;
}

[numthreads(64, 1, 1)]
void out32(uint3 id : SV_DispatchThreadID) {
    uint row = id.x;
    if (row >= M) return;
    uint base = src * M * 128 + row * 128, w = WOff(7);
    float4 s = 0;
    for (uint k = 0; k < 128; ++k) {
        float a = actF[base + k];
        s += a * float4(wf[w + k * 4], wf[w + k * 4 + 1], wf[w + k * 4 + 2], wf[w + k * 4 + 3]);
    }
    image[row] = Shade(1 / (1 + exp(-s)), row);
}

[numthreads(64, 1, 1)]
void out8(uint3 id : SV_DispatchThreadID) {
    uint row = id.x;
    if (row >= M) return;
    uint base = src * M * 32 + row * 32, w = QOff(7);
    int4 acc = 0;
    for (uint k = 0; k < 32; ++k) {
        uint a = actQ[base + k];
        acc.x = dot4add_i8packed(a, wq[w + k], acc.x);
        acc.y = dot4add_i8packed(a, wq[w + 32 + k], acc.y);
        acc.z = dot4add_i8packed(a, wq[w + 64 + k], acc.z);
        acc.w = dot4add_i8packed(a, wq[w + 96 + k], acc.w);
    }
    float4 s = float4(acc) * (Scale(7) / 127.0);
    image[M + row] = Shade(1 / (1 + exp(-s)), row);
}
)";

// Split view (FP32 left, INT8 right) or the difference between them.
const char* kInt8View = R"(
Texture2D<float4> fp32 : register(t0);
Texture2D<float4> int8 : register(t1);
SamplerState smp : register(s0);
cbuffer V : register(b0) { float split; float diff; float2 uvScale; };
float4 main(F i) : SV_Target {
    float2 uv = 0.5 + (i.uv - 0.5) * uvScale;
    float3 a = fp32.Sample(smp, uv).rgb, b = int8.Sample(smp, uv).rgb;
    if (diff > 0.5) {
        float d = saturate(length(a - b) * 6.0);
        return float4(lerp(float3(0.03, 0.04, 0.07), float3(1.0, 0.55, 0.15), d) + d * d * 0.4, 1);
    }
    float3 c = i.uv.x < split ? a : b;
    if (abs(i.uv.x - split) < 0.0015) c = float3(1, 1, 1);
    return float4(c, 1);
}
)";

struct Constants {
    UINT M, W, H;
    float time;
    float aspect;
    UINT offW0, offOut, pad0;
    float pa[4], pb[4], pc[4], pd[4];
    float scale[8];
    UINT woff[8];
    UINT qoff[8];
    float bias[128];
};

class Int8Scene final : public Scene {
public:
    ~Int8Scene() override {
        if (event_ != nullptr) {
            CloseHandle(event_);
        }
    }

    bool Init(const Gpu& gpu, std::string& why) override {
        gpu_ = gpu;
        w_ = gpu.software ? 256 : 640;
        h_ = gpu.software ? 144 : 360;
        m_ = w_ * h_;
        const std::string view = std::string(kFullscreenVS) + kInt8View;
        vs_ = MakeVs(gpu, view.c_str(), "vsfull", why);
        ps_ = MakePs(gpu, view.c_str(), "main", why);
        cb_ = MakeConstants(gpu.dev, 16);
        D3D11_SAMPLER_DESC sd{};
        sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
        sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
        sd.MaxLOD = D3D11_FLOAT32_MAX;
        if (!vs_ || !ps_ || !cb_ || FAILED(gpu.dev->CreateSamplerState(&sd, sampler_.Put())) || !Textures()) {
            if (why.empty()) {
                why = "INT8 scene setup failed";
            }
            return false;
        }
        if (!Setup(reason_)) {
            unsupported_ = true; // shown in the HUD
        }
        return true;
    }

    bool Unsupported() const override { return unsupported_; }

    void Update(double dt) override {
        time_ += dt * 1.2;
        if (!unsupported_ && !Run()) {
            unsupported_ = true;
            reason_ = "The INT8 network failed on the GPU";
        }
    }

    void Draw(const Frame& f) override {
        frameW_ = f.width;
        auto* ctx = gpu_.ctx;
        ID3D11RenderTargetView* rtv[] = {f.back};
        ctx->OMSetRenderTargets(1, rtv, nullptr);
        if (unsupported_) {
            const float c[4] = {0.05f, 0.06f, 0.09f, 1};
            ctx->ClearRenderTargetView(f.back, c);
            return;
        }
        const float aspect = static_cast<float>(f.width) / static_cast<float>(f.height);
        const float img = static_cast<float>(w_) / static_cast<float>(h_);
        const float k[4] = {split_, diff_ ? 1.0f : 0.0f, aspect > img ? 1.0f : aspect / img,
                            aspect > img ? img / aspect : 1.0f};
        ctx->UpdateSubresource(cb_.Get(), 0, nullptr, k, 0, 0);
        ctx->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFF);
        SetViewport(ctx, 0, 0, static_cast<float>(f.width), static_cast<float>(f.height));
        ctx->IASetInputLayout(nullptr);
        ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx->VSSetShader(vs_.Get(), nullptr, 0);
        ctx->PSSetShader(ps_.Get(), nullptr, 0);
        ID3D11Buffer* cb[] = {cb_.Get()};
        ctx->PSSetConstantBuffers(0, 1, cb);
        ID3D11ShaderResourceView* srv[] = {srv_[0].Get(), srv_[1].Get()};
        ID3D11SamplerState* smp[] = {sampler_.Get()};
        ctx->PSSetShaderResources(0, 2, srv);
        ctx->PSSetSamplers(0, 1, smp);
        ctx->Draw(3, 0);
        ID3D11ShaderResourceView* none[] = {nullptr, nullptr};
        ctx->PSSetShaderResources(0, 2, none);
    }

    void Decorate(Overlay& o) override {
        if (unsupported_ || diff_) {
            return;
        }
        const float x = o.Width() * split_;
        const float y = o.Height() - 92;
        o.Box(x - 128, y, x - 8, y + 24, 0x05070B, 0.75f, true, 8);
        o.Label("FP32", x - 118, y + 3, x - 8, y + 24, 0x8FD3FF, 1);
        o.Box(x + 8, y, x + 168, y + 24, 0x05070B, 0.75f, true, 8);
        o.Label("INT8 (DP4a)", x + 18, y + 3, x + 168, y + 24, 0xF4C152, 1);
    }

    void Describe(Hud& h) override {
        h.title = "INT8";
        h.subtitle = "The same network in FP32 and in 8-bit integers \xC2\xB7 Direct3D 12 compute";
        h.keys = "drag  move the split     D  difference view     N  new network     Space  pause     R  restart";
        if (unsupported_) {
            h.error = reason_;
            return;
        }
        const double flops = Ops();
        char buf[240];
        std::snprintf(buf, sizeof buf,
                      "FP32 %.2f ms (%s)   \xC2\xB7   INT8 %.2f ms (%.2f TOPS)   \xC2\xB7   INT8 is %.1f\xC3\x97 faster",
                      ms32_, FlopsText(ms32_ > 0 ? flops / (ms32_ / 1000) : 0).c_str(), ms8_,
                      ms8_ > 0 ? flops / (ms8_ / 1000) / 1e12 : 0.0, ms8_ > 0 ? ms32_ / ms8_ : 0.0);
        h.work = buf;
        std::snprintf(buf, sizeof buf,
                      "%u\xC3\x97%u px, 6 layers 128\xC3\x97" "128 + output, weights and activations in 8 bits   \xC2\xB7   "
                      "difference: PSNR %.1f dB%s",
                      w_, h_, psnr_, diff_ ? " (shown \xC3\x97" "6)" : "");
        h.detail = buf;
        h.gpuMs = ms32_ + ms8_;
    }

    void Key(WPARAM k) override {
        if (k == 'D') {
            diff_ = !diff_;
        } else if (k == 'N' && !unsupported_) {
            ++seed_;
            Upload();
        }
    }
    void Reset() override { time_ = 0; }
    void MouseDown(float x, float, bool) override {
        dragging_ = true;
        MouseMove(x, 0);
    }
    void MouseMove(float x, float) override {
        if (dragging_ && frameW_ > 0) {
            split_ = std::clamp(x / static_cast<float>(frameW_), 0.02f, 0.98f);
        }
    }
    void MouseUp() override { dragging_ = false; }
    void Prepare() override { time_ = 10.0; }

private:
    double Ops() const { return 6.0 * 2.0 * m_ * 128.0 * 128.0 + 2.0 * m_ * 128.0 * 4.0; }

    bool Textures() {
        for (int i = 0; i < 2; ++i) {
            D3D11_TEXTURE2D_DESC td{};
            td.Width = w_;
            td.Height = h_;
            td.MipLevels = 1;
            td.ArraySize = 1;
            td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            td.SampleDesc.Count = 1;
            td.Usage = D3D11_USAGE_DEFAULT;
            td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
            if (FAILED(gpu_.dev->CreateTexture2D(&td, nullptr, tex_[i].Put())) ||
                FAILED(gpu_.dev->CreateShaderResourceView(tex_[i].Get(), nullptr, srv_[i].Put()))) {
                return false;
            }
        }
        return true;
    }

    ComPtr<ID3D12Resource> Buffer(UINT64 size, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_STATES state, bool uav) {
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

    bool Setup(std::string& why) {
        if (!dxc_.Load(why)) {
            return false;
        }
        if (FAILED(D3D12CreateDevice(gpu_.adapter->adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_ID3D12Device,
                                     dev_.PutVoid()))) {
            why = "No Direct3D 12 device";
            return false;
        }
        D3D12_FEATURE_DATA_SHADER_MODEL sm{D3D_SHADER_MODEL_6_4};
        if (FAILED(dev_->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof sm)) ||
            sm.HighestShaderModel < D3D_SHADER_MODEL_6_4) {
            why = "This GPU or driver has no Shader Model 6.4 (needed for INT8 dot products)";
            return false;
        }
        D3D12_COMMAND_QUEUE_DESC q{};
        q.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        D3D12_QUERY_HEAP_DESC qh{};
        qh.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        qh.Count = 4;
        if (FAILED(dev_->CreateCommandQueue(&q, IID_ID3D12CommandQueue, queue_.PutVoid())) ||
            FAILED(dev_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_ID3D12CommandAllocator,
                                                alloc_.PutVoid())) ||
            FAILED(dev_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc_.Get(), nullptr,
                                           IID_ID3D12GraphicsCommandList, list_.PutVoid())) ||
            FAILED(dev_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_ID3D12Fence, fence_.PutVoid())) ||
            FAILED(queue_->GetTimestampFrequency(&tickHz_)) ||
            FAILED(dev_->CreateQueryHeap(&qh, IID_ID3D12QueryHeap, queries_.PutVoid()))) {
            why = "Direct3D 12 setup failed";
            return false;
        }
        list_->Close();
        event_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);

        // Root signature: CBV b0, root constants b1, SRV t0-t2, UAV u0-u2.
        D3D12_ROOT_PARAMETER p[8]{};
        p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        p[1].Constants.ShaderRegister = 1;
        p[1].Constants.Num32BitValues = 4;
        for (UINT i = 0; i < 3; ++i) {
            p[2 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
            p[2 + i].Descriptor.ShaderRegister = i;
            p[5 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
            p[5 + i].Descriptor.ShaderRegister = i;
        }
        D3D12_ROOT_SIGNATURE_DESC rs{};
        rs.NumParameters = 8;
        rs.pParameters = p;
        ComPtr<ID3DBlob> blob, error;
        if (FAILED(D3D12SerializeRootSignature(&rs, D3D_ROOT_SIGNATURE_VERSION_1, blob.Put(), error.Put())) ||
            FAILED(dev_->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_ID3D12RootSignature,
                                             root_.PutVoid()))) {
            why = "Root signature failed";
            return false;
        }
        const wchar_t* entries[5] = {L"layer0", L"gemm32", L"gemm8", L"out32", L"out8"};
        for (int i = 0; i < 5; ++i) {
            std::vector<std::uint8_t> code;
            if (!dxc_.Compile(kInt8Shader, L"cs_6_4", entries[i], code, why)) {
                return false;
            }
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
            pd.pRootSignature = root_.Get();
            pd.CS = {code.data(), code.size()};
            if (FAILED(dev_->CreateComputePipelineState(&pd, IID_ID3D12PipelineState, pso_[i].PutVoid()))) {
                why = "INT8 pipeline failed";
                return false;
            }
        }
        // Buffers.
        const UINT64 m = m_;
        const std::vector<float> features = scenes::CppnFeatures(w_, h_);
        feat_ = Buffer(features.size() * 4, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false);
        wf_ = Buffer(200000 * 4, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false);
        wq_ = Buffer(60000 * 4, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false);
        cbuf_ = Buffer(sizeof(Constants), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false);
        actF_ = Buffer(2 * m * 128 * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true);
        actQ_ = Buffer(2 * m * 32 * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true);
        image_ = Buffer(2 * m * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true);
        readback_ = Buffer(2 * m * 4, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);
        tsReadback_ = Buffer(32, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);
        if (!feat_ || !wf_ || !wq_ || !cbuf_ || !actF_ || !actQ_ || !image_ || !readback_ || !tsReadback_ ||
            !Write(feat_.Get(), features.data(), features.size() * 4)) {
            why = "Not enough GPU memory for the INT8 scene";
            return false;
        }
        return Upload();
    }

    bool Write(ID3D12Resource* r, const void* data, std::size_t bytes) {
        void* p = nullptr;
        const D3D12_RANGE none{0, 0};
        if (FAILED(r->Map(0, &none, &p))) {
            return false;
        }
        std::memcpy(p, data, bytes);
        r->Unmap(0, nullptr);
        return true;
    }

    // Weights of the current network: floats for FP32, packed int8 for INT8.
    bool Upload() {
        net_ = scenes::MakeCppn(seed_);
        std::vector<float> wf;
        std::vector<std::uint32_t> wq;
        for (unsigned l = 0; l < scenes::kCppnLayers; ++l) {
            const unsigned k = l == 0 ? scenes::kCppnInputs : scenes::kCppnWidth;
            const unsigned n = l + 1 == scenes::kCppnLayers ? scenes::kCppnOutputs : scenes::kCppnWidth;
            woff_[l] = static_cast<UINT>(wf.size());
            wf.insert(wf.end(), net_.weights[l].begin(), net_.weights[l].end());
            if (l > 0) {
                const scenes::Int8Layer q = scenes::QuantizeInt8(net_.weights[l], k, n);
                qoff_[l] = static_cast<UINT>(wq.size());
                scale_[l] = q.scale;
                wq.insert(wq.end(), q.packed.begin(), q.packed.end());
            }
        }
        return Write(wf_.Get(), wf.data(), wf.size() * 4) && Write(wq_.Get(), wq.data(), wq.size() * 4);
    }

    void Barrier() {
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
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

    void Layer(int pso, UINT layer, UINT src, UINT dst, UINT gx, UINT gy) {
        list_->SetPipelineState(pso_[pso].Get());
        const UINT c[4] = {layer, src, dst, 0};
        list_->SetComputeRoot32BitConstants(1, 4, c, 0);
        list_->Dispatch(gx, gy, 1);
        Barrier();
    }

    bool Run() {
        Constants k{};
        k.M = m_;
        k.W = w_;
        k.H = h_;
        k.time = static_cast<float>(time_);
        k.aspect = static_cast<float>(w_) / static_cast<float>(h_);
        const scenes::Palette& pal = scenes::PaletteAt(0);
        for (int i = 0; i < 3; ++i) {
            k.pa[i] = pal.a[i];
            k.pb[i] = pal.b[i];
            k.pc[i] = pal.c[i];
            k.pd[i] = pal.d[i];
        }
        for (int l = 0; l < 8; ++l) {
            k.scale[l] = scale_[l];
            k.woff[l] = woff_[l];
            k.qoff[l] = qoff_[l];
        }
        k.offW0 = woff_[0];
        const std::vector<float> bias = scenes::CppnBias(net_, time_);
        std::copy(bias.begin(), bias.end(), k.bias);
        if (!Write(cbuf_.Get(), &k, sizeof k) || FAILED(alloc_->Reset()) || FAILED(list_->Reset(alloc_.Get(), nullptr))) {
            return false;
        }
        list_->SetComputeRootSignature(root_.Get());
        list_->SetComputeRootConstantBufferView(0, cbuf_->GetGPUVirtualAddress());
        list_->SetComputeRootShaderResourceView(2, feat_->GetGPUVirtualAddress());
        list_->SetComputeRootShaderResourceView(3, wf_->GetGPUVirtualAddress());
        list_->SetComputeRootShaderResourceView(4, wq_->GetGPUVirtualAddress());
        list_->SetComputeRootUnorderedAccessView(5, actF_->GetGPUVirtualAddress());
        list_->SetComputeRootUnorderedAccessView(6, actQ_->GetGPUVirtualAddress());
        list_->SetComputeRootUnorderedAccessView(7, image_->GetGPUVirtualAddress());
        const UINT rows = (m_ + 63) / 64, tiles = (m_ + 15) / 16;
        Layer(0, 0, 0, 0, rows, 1);
        // FP32: layers 1-6 ping-pong between the two slots, then the output layer.
        list_->EndQuery(queries_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
        for (UINT l = 1; l <= 6; ++l) {
            Layer(1, l, (l - 1) % 2, l % 2, 2, tiles);
        }
        Layer(3, 7, 0, 0, rows, 1);
        list_->EndQuery(queries_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
        // INT8: the same.
        list_->EndQuery(queries_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2);
        for (UINT l = 1; l <= 6; ++l) {
            Layer(2, l, (l - 1) % 2, l % 2, 2, tiles);
        }
        Layer(4, 7, 0, 0, rows, 1);
        list_->EndQuery(queries_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 3);
        list_->ResolveQueryData(queries_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 4, tsReadback_.Get(), 0);
        Transition(image_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        list_->CopyBufferRegion(readback_.Get(), 0, image_.Get(), 0, 2ull * m_ * 4);
        Transition(image_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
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
        if (fence_->GetCompletedValue() < fenceValue_ || FAILED(dev_->GetDeviceRemovedReason())) {
            return false;
        }
        void* p = nullptr;
        const D3D12_RANGE all{0, static_cast<SIZE_T>(2ull * m_ * 4)}, none{0, 0};
        if (FAILED(readback_->Map(0, &all, &p))) {
            return false;
        }
        const auto* px = static_cast<const std::uint32_t*>(p);
        gpu_.ctx->UpdateSubresource(tex_[0].Get(), 0, nullptr, px, w_ * 4, 0);
        gpu_.ctx->UpdateSubresource(tex_[1].Get(), 0, nullptr, px + m_, w_ * 4, 0);
        // Image difference (PSNR of the INT8 picture against the FP32 one), every 8th pixel.
        double se = 0;
        std::size_t count = 0;
        for (UINT i = 0; i < m_; i += 8) {
            for (int c = 0; c < 3; ++c) {
                const double d = (static_cast<double>((px[i] >> (8 * c)) & 0xFF) -
                                  static_cast<double>((px[m_ + i] >> (8 * c)) & 0xFF)) / 255.0;
                se += d * d;
                ++count;
            }
        }
        readback_->Unmap(0, &none);
        psnr_ = scenes::Psnr(count > 0 ? se / static_cast<double>(count) : 0);
        const D3D12_RANGE ts{0, 32};
        if (SUCCEEDED(tsReadback_->Map(0, &ts, &p))) {
            const auto* t = static_cast<const UINT64*>(p);
            const auto ms = [&](UINT64 a, UINT64 b) {
                return b > a ? static_cast<double>(b - a) / static_cast<double>(tickHz_) * 1000.0 : 0.0;
            };
            const double a = ms(t[0], t[1]), b = ms(t[2], t[3]);
            ms32_ = ms32_ <= 0 ? a : ms32_ * 0.9 + a * 0.1;
            ms8_ = ms8_ <= 0 ? b : ms8_ * 0.9 + b * 0.1;
            tsReadback_->Unmap(0, &none);
        }
        return true;
    }

    Dxc dxc_; // first member: the compiler DLL is unloaded last
    Gpu gpu_;
    UINT w_ = 0, h_ = 0, m_ = 0;
    ComPtr<ID3D12Device> dev_;
    ComPtr<ID3D12CommandQueue> queue_;
    ComPtr<ID3D12CommandAllocator> alloc_;
    ComPtr<ID3D12GraphicsCommandList> list_;
    ComPtr<ID3D12Fence> fence_;
    ComPtr<ID3D12QueryHeap> queries_;
    ComPtr<ID3D12RootSignature> root_;
    ComPtr<ID3D12PipelineState> pso_[5];
    ComPtr<ID3D12Resource> feat_, wf_, wq_, cbuf_, actF_, actQ_, image_, readback_, tsReadback_;
    ComPtr<ID3D11VertexShader> vs_;
    ComPtr<ID3D11PixelShader> ps_;
    ComPtr<ID3D11Buffer> cb_;
    ComPtr<ID3D11SamplerState> sampler_;
    ComPtr<ID3D11Texture2D> tex_[2];
    ComPtr<ID3D11ShaderResourceView> srv_[2];
    HANDLE event_ = nullptr;
    UINT64 fenceValue_ = 0, tickHz_ = 1;
    scenes::Cppn net_;
    std::uint32_t seed_ = 1234;
    UINT woff_[8] = {}, qoff_[8] = {};
    float scale_[8] = {};
    double time_ = 0, ms32_ = 0, ms8_ = 0, psnr_ = 0;
    float split_ = 0.5f;
    bool diff_ = false, dragging_ = false;
    UINT frameW_ = 0;
    bool unsupported_ = false;
    std::string reason_;
};

} // namespace

std::unique_ptr<Scene> MakeInt8Scene() { return std::make_unique<Int8Scene>(); }

} // namespace ss::watch
