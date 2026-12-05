// ShaderScope — Watch scene "AI learns to draw": a neural network is trained live on the
// GPU to reproduce a picture from pixel coordinates. Everything is in compute shaders:
// tiled matrix multiply (forward and backward), ReLU masks, bias gradients and the Adam
// optimiser, on one big buffer. The picture it learns is drawn with Direct2D.
#include "watch_scene.h"

#include <d2d1.h>
#include <dwrite.h>
#include <wincodec.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <deque>
#include <vector>

#include "scenes.h"

namespace ss::watch {
namespace {

constexpr IID kIID_ID2D1Factory = {0x06152247, 0x6f50, 0x465a, {0x92, 0x45, 0x11, 0x8b, 0xfd, 0x3b, 0x60, 0x07}};
constexpr IID kIID_IDWriteFactory = {0xb859ee5a, 0xd838, 0x4b5b, {0xa2, 0xe8, 0x1a, 0xdc, 0x7d, 0x93, 0xdb, 0x48}};
constexpr float kLearningRate = 2e-3f;
constexpr float kBeta1 = 0.9f, kBeta2 = 0.99f;
constexpr unsigned kStepsPerPicture = 4000;
constexpr int kPictures = 3;      // built-in pictures
constexpr int kCustomPicture = 3; // the user's own picture

const char* kLearnShader = R"(
cbuffer C : register(b0) {
    uint M; uint N; uint K; uint flags;          // gemm: C[MxN] = op(A)[MxK] op(B)[KxN]
    uint offA; uint offB; uint offC; uint offBias;
    uint lda; uint ldb; uint ldc; uint offMask;
    uint rows; uint offX; uint offT; uint seed;   // sample / output
    uint TW; uint TH; uint RW; uint RH;           // target and render sizes
    uint chunk; uint offY; uint offPartial; uint count;
    float step; float aspect; float2 pad;
};
RWStructuredBuffer<float> mem : register(u0);
RWTexture2D<float4> image : register(u1);
Texture2D<float4> target : register(t0);
SamplerState smp : register(s0);

uint Hash(uint x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x; }

float LoadA(uint r, uint k) { return (flags & 8u) ? mem[offA + k * lda + r] : mem[offA + r * lda + k]; }
float LoadB(uint k, uint c) { return (flags & 16u) ? mem[offB + c * ldb + k] : mem[offB + k * ldb + c]; }

groupshared float As[16][17];
groupshared float Bs[16][17];
[numthreads(16, 16, 1)]
void gemm(uint3 g : SV_GroupID, uint3 t : SV_GroupThreadID) {
    uint row = g.y * 16 + t.y, col = g.x * 16 + t.x;
    float acc = 0;
    for (uint k0 = 0; k0 < K; k0 += 16) {
        uint ka = k0 + t.x, kb = k0 + t.y;
        As[t.y][t.x] = (row < M && ka < K) ? LoadA(row, ka) : 0;
        uint bc = g.x * 16 + t.x;
        Bs[t.y][t.x] = (kb < K && bc < N) ? LoadB(kb, bc) : 0;
        GroupMemoryBarrierWithGroupSync();
        [unroll] for (uint k = 0; k < 16; ++k) acc += As[t.y][k] * Bs[k][t.x];
        GroupMemoryBarrierWithGroupSync();
    }
    if (row < M && col < N) {
        if (flags & 1u) acc += mem[offBias + col];
        if (flags & 2u) acc = max(acc, 0);
        if (flags & 4u) acc = mem[offMask + row * ldc + col] > 0 ? acc : 0;
        mem[offC + row * ldc + col] = acc;
    }
}

void Features(float x, float y, uint base) {
    mem[base] = x;
    mem[base + 1] = y;
    [unroll] for (uint k = 0; k < 10; ++k) {
        float f = 1.5707963 * float(1u << k);
        mem[base + 2 + 4 * k] = sin(f * x);
        mem[base + 3 + 4 * k] = cos(f * x);
        mem[base + 4 + 4 * k] = sin(f * y);
        mem[base + 5 + 4 * k] = cos(f * y);
    }
}

// Training batch: random pixels of the target picture. Render: a chunk of the output image.
[numthreads(256, 1, 1)]
void sample(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    if (i >= rows) return;
    float2 uv;
    if (flags == 0u) {
        uint r = Hash(i * 2654435761u ^ seed);
        uint px = r % TW, py = (Hash(r) >> 4) % TH;
        uv = (float2(px, py) + 0.5) / float2(TW, TH);
        float3 t = target.Load(int3(px, py, 0)).rgb;
        mem[offT + i * 3] = t.r; mem[offT + i * 3 + 1] = t.g; mem[offT + i * 3 + 2] = t.b;
    } else {
        uint p = min(chunk + i, RW * RH - 1);
        uv = (float2(p % RW, p / RW) + 0.5) / float2(RW, RH);
    }
    Features((uv.x * 2 - 1) * aspect, uv.y * 2 - 1, offX + i * 42);
}

// Output layer gradient: mean squared error through the sigmoid.
[numthreads(256, 1, 1)]
void outgrad(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    if (i >= rows) return;
    [unroll] for (uint c = 0; c < 3; ++c) {
        float o = 1 / (1 + exp(-mem[offY + i * 3 + c]));
        mem[offC + i * 3 + c] = (o - mem[offT + i * 3 + c]) * (2.0 / rows) * o * (1 - o);
    }
}

// Bias gradient: column sums of the layer's error (M rows, N columns, row stride ldc).
[numthreads(64, 1, 1)]
void colsum(uint3 id : SV_DispatchThreadID) {
    uint c = id.x;
    if (c >= N) return;
    float s = 0;
    for (uint r = 0; r < M; ++r) s += mem[offA + r * ldc + c];
    mem[offC + c] = s;
}

// Adam: params at offA, gradients offB, moments offC (m) and offMask (v); step = corrected rate.
[numthreads(256, 1, 1)]
void adam(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    if (i >= count) return;
    float g = mem[offB + i];
    float m = 0.9 * mem[offC + i] + 0.1 * g;
    float v = 0.99 * mem[offMask + i] + 0.01 * g * g;
    mem[offC + i] = m;
    mem[offMask + i] = v;
    mem[offA + i] -= step * m / (sqrt(v) + 1e-8);
}

// Writes a chunk of the output image and the squared error per group.
groupshared float errs[256];
[numthreads(256, 1, 1)]
void output(uint3 id : SV_DispatchThreadID, uint3 g : SV_GroupID, uint3 t : SV_GroupThreadID) {
    uint i = id.x;
    float e = 0;
    uint p = chunk + i;
    if (i < rows && p < RW * RH) {
        float3 o;
        o.r = 1 / (1 + exp(-mem[offY + i * 3]));
        o.g = 1 / (1 + exp(-mem[offY + i * 3 + 1]));
        o.b = 1 / (1 + exp(-mem[offY + i * 3 + 2]));
        uint2 px = uint2(p % RW, p / RW);
        image[px] = float4(o, 1);
        float3 want = target.SampleLevel(smp, (float2(px) + 0.5) / float2(RW, RH), 0).rgb;
        float3 d = o - want;
        e = dot(d, d) / 3;
    }
    errs[t.x] = e;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128; s > 0; s >>= 1) {
        if (t.x < s) errs[t.x] += errs[t.x + s];
        GroupMemoryBarrierWithGroupSync();
    }
    if (t.x == 0) mem[offPartial + chunk / 256 + g.x] = errs[0];
}

[numthreads(1, 1, 1)]
void reduce(uint3 id : SV_DispatchThreadID) {
    float s = 0;
    for (uint i = 0; i < count; ++i) s += mem[offPartial + i];
    mem[offC] = s / float(RW * RH);
}
)";

const char* kBlit = R"(
Texture2D<float4> src : register(t0);
SamplerState smp : register(s0);
cbuffer B : register(b0) { float2 uvScale; float2 pad; };
float4 main(F i) : SV_Target {
    float2 uv = 0.5 + (i.uv - 0.5) * uvScale;
    float3 c = src.Sample(smp, uv).rgb;
    return float4(c, 1);
}
)";

struct Constants {
    UINT M, N, K, flags;
    UINT offA, offB, offC, offBias;
    UINT lda, ldb, ldc, offMask;
    UINT rows, offX, offT, seed;
    UINT TW, TH, RW, RH;
    UINT chunk, offY, offPartial, count;
    float step, aspect, pad[2];
};

class LearnScene final : public Scene {
public:
    bool Init(const Gpu& gpu, std::string& why) override {
        gpu_ = gpu;
        batch_ = gpu.software ? 1024 : 8192;
        tw_ = gpu.software ? 192 : 480;
        th_ = gpu.software ? 108 : 270;
        rw_ = tw_;
        rh_ = th_;
        const char* names[] = {"gemm", "sample", "outgrad", "colsum", "adam", "output", "reduce"};
        ComPtr<ID3D11ComputeShader>* slots[] = {&gemm_, &sample_, &outgrad_, &colsum_, &adam_, &output_, &reduce_};
        for (int i = 0; i < 7; ++i) {
            *slots[i] = MakeCs(gpu, kLearnShader, names[i], why);
            if (!*slots[i]) {
                return false;
            }
        }
        const std::string blit = std::string(kFullscreenVS) + kBlit;
        vs_ = MakeVs(gpu, blit.c_str(), "vsfull", why);
        ps_ = MakePs(gpu, blit.c_str(), "main", why);
        cb_ = MakeConstants(gpu.dev, sizeof(Constants));
        blitCb_ = MakeConstants(gpu.dev, 16);
        D3D11_SAMPLER_DESC sd{};
        sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
        sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
        sd.MaxLOD = D3D11_FLOAT32_MAX;
        if (!vs_ || !ps_ || !cb_ || !blitCb_ || FAILED(gpu.dev->CreateSamplerState(&sd, sampler_.Put())) ||
            !Textures(why)) {
            if (why.empty()) {
                why = "AI scene setup failed";
            }
            return false;
        }
        // Memory layout in floats.
        layout_ = scenes::MakeLearnLayout();
        const UINT L = layout_.count;
        params_ = 0;
        grads_ = L;
        m_ = 2 * L;
        v_ = 3 * L;
        x_ = 4 * L;
        t_ = x_ + batch_ * scenes::kLearnInputs;
        for (int i = 0; i < 3; ++i) {
            a_[i] = t_ + batch_ * 3 + static_cast<UINT>(i) * batch_ * scenes::kLearnWidth;
        }
        y_ = a_[2] + batch_ * scenes::kLearnWidth;
        dy_ = y_ + batch_ * 3;
        e_[0] = dy_ + batch_ * 3;
        e_[1] = e_[0] + batch_ * scenes::kLearnWidth;
        partial_ = e_[1] + batch_ * scenes::kLearnWidth;
        loss_ = partial_ + (rw_ * rh_ + 255) / 256 + 8;
        total_ = loss_ + 4;
        D3D11_BUFFER_DESC sd2{};
        sd2.ByteWidth = 16;
        sd2.Usage = D3D11_USAGE_STAGING;
        sd2.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        for (auto& s : staging_) {
            if (FAILED(gpu.dev->CreateBuffer(&sd2, nullptr, s.buffer.Put()))) {
                why = "AI scene staging failed";
                return false;
            }
        }
        Reset();
        return static_cast<bool>(mem_);
    }

    void Reset() override {
        std::vector<float> init(total_, 0.0f);
        const std::vector<float> p = scenes::LearnInitialParameters(static_cast<std::uint32_t>(11 + picture_ * 7 + resets_));
        std::copy(p.begin(), p.end(), init.begin());
        mem_ = MakeStructured(gpu_.dev, 4, total_, init.data());
        ++resets_;
        step_ = 0;
        history_.clear();
        psnr_ = 0;
        DrawPicture(picture_);
    }

    void Update(double dt) override {
        if (!mem_) {
            return;
        }
        timer_.Begin(gpu_.dev, gpu_.ctx);
        double flops = 0;
        if (dt > 0) {
            for (int s = 0; s < stepsPerFrame_; ++s) {
                TrainStep();
                flops += scenes::LearnFlopsPerStep(batch_);
            }
        }
        Render();
        flops += scenes::LearnFlopsForward(rw_ * rh_);
        UnbindAll();
        timer_.End(gpu_.ctx, flops);
        ReadLoss();
        if (dt > 0 && step_ >= kStepsPerPicture && picture_ != kCustomPicture) {
            picture_ = (picture_ + 1) % kPictures; // the user's own picture keeps learning
            Reset();
        }
    }

    void Draw(const Frame& f) override {
        scale_ = f.scale;
        frameW_ = f.width;
        frameH_ = f.height;
        auto* ctx = gpu_.ctx;
        ID3D11RenderTargetView* rtv[] = {f.back};
        ctx->OMSetRenderTargets(1, rtv, nullptr);
        ctx->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFF);
        ctx->IASetInputLayout(nullptr);
        ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx->VSSetShader(vs_.Get(), nullptr, 0);
        ctx->PSSetShader(ps_.Get(), nullptr, 0);
        ID3D11SamplerState* smp[] = {sampler_.Get()};
        ctx->PSSetSamplers(0, 1, smp);
        ID3D11Buffer* cb[] = {blitCb_.Get()};
        ctx->PSSetConstantBuffers(0, 1, cb);
        // The network's picture, filling the window (cropped to keep its shape).
        const float aspect = static_cast<float>(f.width) / static_cast<float>(f.height);
        const float img = static_cast<float>(rw_) / static_cast<float>(rh_);
        const float k[4] = {aspect > img ? 1.0f : aspect / img, aspect > img ? img / aspect : 1.0f, 0, 0};
        ctx->UpdateSubresource(blitCb_.Get(), 0, nullptr, k, 0, 0);
        SetViewport(ctx, 0, 0, static_cast<float>(f.width), static_cast<float>(f.height));
        ID3D11ShaderResourceView* out[] = {imageSrv_.Get()};
        ctx->PSSetShaderResources(0, 1, out);
        ctx->Draw(3, 0);
        // The target picture, inset at the bottom right.
        Inset(inset_);
        const float one[4] = {1, 1, 0, 0};
        ctx->UpdateSubresource(blitCb_.Get(), 0, nullptr, one, 0, 0);
        SetViewport(ctx, inset_[0] * f.scale, inset_[1] * f.scale, (inset_[2] - inset_[0]) * f.scale,
                    (inset_[3] - inset_[1]) * f.scale);
        ID3D11ShaderResourceView* tgt[] = {targetSrv_.Get()};
        ctx->PSSetShaderResources(0, 1, tgt);
        ctx->Draw(3, 0);
        ID3D11ShaderResourceView* none[] = {nullptr};
        ctx->PSSetShaderResources(0, 1, none);
        SetViewport(ctx, 0, 0, static_cast<float>(f.width), static_cast<float>(f.height));
    }

    void Decorate(Overlay& o) override {
        // Label and frame of the inset.
        o.Box(inset_[0] - 2, inset_[1] - 2, inset_[2] + 2, inset_[3] + 2, 0xFFFFFF, 0.6f, false, 4);
        o.Box(inset_[0], inset_[1] - 24, inset_[0] + 160, inset_[1] - 4, 0x05070B, 0.7f, true, 6);
        o.Label(picture_ == kCustomPicture ? "Your picture" : "Target picture", inset_[0] + 8, inset_[1] - 23,
                inset_[2], inset_[1] - 4, 0xE8ECF2, 1);
        // PSNR curve: how close the network's drawing is to the target.
        const float w = 300, h = 120;
        const float l = 16, b = o.Height() - 52, t = b - h, r = l + w;
        o.Box(l, t - 24, r, b + 4, 0x05070B, 0.72f, true, 10);
        o.Label("Picture quality (PSNR) while learning", l + 10, t - 20, r, t, 0xE8ECF2, 1);
        const auto yOf = [&](double db) { return b - static_cast<float>(std::clamp((db - 10.0) / 35.0, 0.0, 1.0)) * (h - 8); };
        for (double db : {20.0, 30.0, 40.0}) {
            o.Line(l + 34, yOf(db), r - 8, yOf(db), 0xFFFFFF, 0.12f, 1);
            char lab[16];
            std::snprintf(lab, sizeof lab, "%.0f dB", db);
            o.Label(lab, l + 4, yOf(db) - 8, l + 40, yOf(db) + 8, 0x8B93A3, 1);
        }
        if (history_.size() > 1) {
            const double maxStep = std::max<double>(kStepsPerPicture, static_cast<double>(history_.back().first));
            float px = 0, py = 0;
            bool first = true;
            for (const auto& [s, db] : history_) {
                const float x = l + 40 + static_cast<float>(s / maxStep) * (w - 50);
                const float y = yOf(db);
                if (!first) {
                    o.Line(px, py, x, y, 0x9BE15D, 1, 2);
                }
                first = false;
                px = x;
                py = y;
            }
        }
    }

    void Describe(Hud& h) override {
        timer_.Collect(gpu_.ctx, false);
        h.title = "AI learns to draw";
        h.subtitle = "A neural network trained live \xC2\xB7 FP32 compute shaders";
        char buf[220];
        std::snprintf(buf, sizeof buf, "Step %s   \xC2\xB7   %d per frame   \xC2\xB7   %s pixels per step   \xC2\xB7   PSNR %.1f dB   \xC2\xB7   %s",
                      Thousands(step_).c_str(), stepsPerFrame_, Thousands(batch_).c_str(), psnr_,
                      FlopsText(timer_.Rate()).c_str());
        h.work = buf;
        if (picture_ == kCustomPicture) {
            std::snprintf(buf, sizeof buf, "Network 42 \xE2\x86\x92 128 \xE2\x86\x92 128 \xE2\x86\x92 128 \xE2\x86\x92 3 (ReLU), Adam   \xC2\xB7   your picture: %s",
                          customName_.c_str());
        } else {
            std::snprintf(buf, sizeof buf, "Network 42 \xE2\x86\x92 128 \xE2\x86\x92 128 \xE2\x86\x92 128 \xE2\x86\x92 3 (ReLU), Adam   \xC2\xB7   picture %d of %d, next at step %s",
                          picture_ + 1, kPictures, Thousands(kStepsPerPicture).c_str());
        }
        h.detail = buf;
        h.keys = "O  your own picture (or drop a file here)     N  next picture     + / \xE2\x88\x92  training speed     Space  pause"
                 "     R  start again";
        h.gpuMs = timer_.Ms();
    }

    void Key(WPARAM k) override {
        if ((k == VK_OEM_PLUS || k == VK_ADD) && stepsPerFrame_ < 32) {
            stepsPerFrame_ *= 2;
        } else if ((k == VK_OEM_MINUS || k == VK_SUBTRACT) && stepsPerFrame_ > 1) {
            stepsPerFrame_ /= 2;
        } else if (k == 'N') {
            const int count = custom_.empty() ? kPictures : kPictures + 1;
            picture_ = (picture_ + 1) % count;
            Reset();
        }
    }

    // The user's picture: any format Windows can decode, cropped to the training frame's
    // shape and scaled to its size.
    bool OpenFile(const std::wstring& path, std::string& why) override {
        ComPtr<IWICImagingFactory> wic;
        ComPtr<IWICBitmapDecoder> dec;
        ComPtr<IWICBitmapFrameDecode> frame;
        ComPtr<IWICBitmapClipper> clip;
        ComPtr<IWICBitmapScaler> scaler;
        ComPtr<IWICFormatConverter> conv;
        UINT sw = 0, sh = 0;
        if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_IWICImagingFactory,
                                    wic.PutVoid())) ||
            FAILED(wic->CreateDecoderFromFilename(path.c_str(), nullptr, GENERIC_READ, WICDecodeMetadataCacheOnLoad,
                                                  dec.Put())) ||
            FAILED(dec->GetFrame(0, frame.Put())) || FAILED(frame->GetSize(&sw, &sh)) || sw == 0 || sh == 0) {
            why = "This file is not a picture Windows can open";
            return false;
        }
        const double want = static_cast<double>(tw_) / static_cast<double>(th_);
        WICRect r{0, 0, static_cast<INT>(sw), static_cast<INT>(sh)};
        if (static_cast<double>(sw) / sh > want) {
            r.Width = std::max(1, static_cast<INT>(sh * want));
            r.X = (static_cast<INT>(sw) - r.Width) / 2;
        } else {
            r.Height = std::max(1, static_cast<INT>(sw / want));
            r.Y = (static_cast<INT>(sh) - r.Height) / 2;
        }
        std::vector<std::uint8_t> px(static_cast<std::size_t>(tw_) * th_ * 4);
        if (FAILED(wic->CreateBitmapClipper(clip.Put())) || FAILED(clip->Initialize(frame.Get(), &r)) ||
            FAILED(wic->CreateBitmapScaler(scaler.Put())) ||
            FAILED(scaler->Initialize(clip.Get(), tw_, th_, WICBitmapInterpolationModeFant)) ||
            FAILED(wic->CreateFormatConverter(conv.Put())) ||
            FAILED(conv->Initialize(scaler.Get(), GUID_WICPixelFormat32bppBGRA, WICBitmapDitherTypeNone, nullptr, 0,
                                    WICBitmapPaletteTypeCustom)) ||
            FAILED(conv->CopyPixels(nullptr, tw_ * 4, static_cast<UINT>(px.size()), px.data()))) {
            why = "The picture could not be read";
            return false;
        }
        // Transparent parts over the same dark background as the built-in pictures.
        for (std::size_t i = 0; i < px.size(); i += 4) {
            const unsigned a = px[i + 3];
            static const unsigned kBg[3] = {0x1E, 0x12, 0x0E}; // B, G, R
            for (int c = 0; c < 3; ++c) {
                px[i + c] = static_cast<std::uint8_t>((px[i + c] * a + kBg[c] * (255 - a)) / 255);
            }
            px[i + 3] = 255;
        }
        custom_ = std::move(px);
        const std::size_t slash = path.find_last_of(L"\\/");
        customName_ = Narrow((slash == std::wstring::npos ? path : path.substr(slash + 1)).c_str());
        picture_ = kCustomPicture;
        Reset();
        return true;
    }
    bool AcceptsFiles() const override { return true; }

    void Prepare() override {
        timer_.SetSync(true);
        const int saved = stepsPerFrame_;
        stepsPerFrame_ = 20;
        for (int i = 0; i < 40; ++i) {
            Update(1.0 / 60.0);
            WaitForGpu(gpu_.dev, gpu_.ctx);
        }
        stepsPerFrame_ = saved;
        for (int i = 0; i < 4; ++i) {
            ReadLoss(true);
        }
    }

private:
    void Inset(float* r) const {
        const float wDip = static_cast<float>(frameW_) / scale_, hDip = static_cast<float>(frameH_) / scale_;
        const float w = std::clamp(wDip * 0.24f, 160.0f, 420.0f);
        const float h = w * static_cast<float>(th_) / static_cast<float>(tw_);
        r[0] = wDip - w - 20;
        r[1] = hDip - h - 56;
        r[2] = wDip - 20;
        r[3] = hDip - 56;
    }

    bool Textures(std::string& why) {
        D3D11_TEXTURE2D_DESC td{};
        td.Width = tw_;
        td.Height = th_;
        td.MipLevels = 1;
        td.ArraySize = 1;
        td.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
        td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_DEFAULT;
        td.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
        D3D11_TEXTURE2D_DESC od = td;
        od.Width = rw_;
        od.Height = rh_;
        od.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        od.BindFlags = D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_SHADER_RESOURCE;
        if (FAILED(gpu_.dev->CreateTexture2D(&td, nullptr, target_.Put())) ||
            FAILED(gpu_.dev->CreateShaderResourceView(target_.Get(), nullptr, targetSrv_.Put())) ||
            FAILED(gpu_.dev->CreateTexture2D(&od, nullptr, image_.Put())) ||
            FAILED(gpu_.dev->CreateShaderResourceView(image_.Get(), nullptr, imageSrv_.Put())) ||
            FAILED(gpu_.dev->CreateUnorderedAccessView(image_.Get(), nullptr, imageUav_.Put())) ||
            FAILED(D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, kIID_ID2D1Factory, nullptr, d2d_.PutVoid())) ||
            FAILED(DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED, kIID_IDWriteFactory,
                                       reinterpret_cast<IUnknown**>(dwrite_.Put())))) {
            why = "AI scene textures failed";
            return false;
        }
        ComPtr<IDXGISurface> surface = target_.As<IDXGISurface>(IID_IDXGISurface);
        const D2D1_RENDER_TARGET_PROPERTIES props = D2D1::RenderTargetProperties(
            D2D1_RENDER_TARGET_TYPE_DEFAULT, D2D1::PixelFormat(DXGI_FORMAT_B8G8R8A8_UNORM, D2D1_ALPHA_MODE_PREMULTIPLIED),
            96.0f, 96.0f);
        if (!surface || FAILED(d2d_->CreateDxgiSurfaceRenderTarget(surface.Get(), &props, painter_.Put()))) {
            why = "AI scene picture target failed";
            return false;
        }
        return true;
    }

    // The three pictures the network learns (drawn in DIPs = pixels of the target).
    void DrawPicture(int which) {
        if (which == kCustomPicture && !custom_.empty()) {
            gpu_.ctx->UpdateSubresource(target_.Get(), 0, nullptr, custom_.data(), tw_ * 4, 0);
            return;
        }
        const float W = static_cast<float>(tw_), H = static_cast<float>(th_);
        ComPtr<ID2D1SolidColorBrush> brush;
        painter_->BeginDraw();
        const auto fill = [&](std::uint32_t rgb) {
            brush.Reset();
            painter_->CreateSolidColorBrush(D2D1::ColorF(rgb), brush.Put());
            return brush.Get();
        };
        const auto text = [&](const wchar_t* s, float size, float x, float y, std::uint32_t rgb) {
            ComPtr<IDWriteTextFormat> f;
            if (SUCCEEDED(dwrite_->CreateTextFormat(L"Segoe UI", nullptr, DWRITE_FONT_WEIGHT_BOLD, DWRITE_FONT_STYLE_NORMAL,
                                                    DWRITE_FONT_STRETCH_NORMAL, size, L"en-us", f.Put()))) {
                painter_->DrawTextW(s, static_cast<UINT32>(std::wcslen(s)), f.Get(), D2D1::RectF(x, y, W, H), fill(rgb));
            }
        };
        const auto poly = [&](std::initializer_list<D2D1_POINT_2F> pts, std::uint32_t rgb) {
            ComPtr<ID2D1PathGeometry> g;
            ComPtr<ID2D1GeometrySink> sink;
            if (FAILED(d2d_->CreatePathGeometry(g.Put())) || FAILED(g->Open(sink.Put()))) {
                return;
            }
            const D2D1_POINT_2F* p = pts.begin();
            sink->BeginFigure(p[0], D2D1_FIGURE_BEGIN_FILLED);
            for (std::size_t i = 1; i < pts.size(); ++i) {
                sink->AddLine(p[i]);
            }
            sink->EndFigure(D2D1_FIGURE_END_CLOSED);
            sink->Close();
            painter_->FillGeometry(g.Get(), fill(rgb));
        };
        const auto circle = [&](float x, float y, float r, std::uint32_t rgb) {
            painter_->FillEllipse(D2D1::Ellipse(D2D1::Point2F(x, y), r, r), fill(rgb));
        };
        if (which == 0) {
            painter_->Clear(D2D1::ColorF(0x0E121E));
            circle(W * 0.21f, H * 0.36f, H * 0.24f, 0xF0B43C);
            painter_->FillRectangle(D2D1::RectF(W * 0.66f, H * 0.18f, W * 0.89f, H * 0.74f), fill(0x3CA0F0));
            poly({{W * 0.44f, H * 0.80f}, {W * 0.55f, H * 0.38f}, {W * 0.66f, H * 0.80f}}, 0xDC466E);
            text(L"ShaderScope", H * 0.19f, W * 0.15f, H * 0.64f, 0xF0F0F0);
        } else if (which == 1) {
            painter_->Clear(D2D1::ColorF(0x101826));
            for (int i = 0; i < 9; ++i) {
                const float y0 = H * static_cast<float>(i) / 9.0f;
                painter_->FillRectangle(D2D1::RectF(0, y0, W, y0 + H / 18.0f), fill(i % 2 == 0 ? 0x14324A : 0x1C2236));
            }
            for (int i = 5; i >= 1; --i) {
                circle(W * 0.78f, H * 0.48f, H * 0.075f * static_cast<float>(i), i % 2 == 0 ? 0x2FB9A6 : 0xF2F2F2);
            }
            text(L"Socor", H * 0.22f, W * 0.06f, H * 0.12f, 0xF4C152);
            text(L"Taytay IT", H * 0.22f, W * 0.06f, H * 0.44f, 0xF2F2F2);
        } else {
            // Sunset over mountains.
            for (int i = 0; i < 24; ++i) {
                const float t = static_cast<float>(i) / 23.0f;
                const auto mix = [&](int a, int b) { return static_cast<std::uint32_t>(a + (b - a) * t); };
                const std::uint32_t c = (mix(0x2A, 0xF6) << 16) | (mix(0x1E, 0x9A) << 8) | mix(0x5C, 0x5A);
                painter_->FillRectangle(D2D1::RectF(0, H * 0.62f * t, W, H * 0.62f * t + H * 0.03f), fill(c));
            }
            circle(W * 0.58f, H * 0.56f, H * 0.16f, 0xFFD27A);
            poly({{0, H * 0.70f}, {W * 0.18f, H * 0.36f}, {W * 0.33f, H * 0.62f}, {W * 0.46f, H * 0.42f},
                  {W * 0.66f, H * 0.72f}, {0, H * 0.72f}},
                 0x3B2D4F);
            poly({{W * 0.42f, H * 0.72f}, {W * 0.72f, H * 0.40f}, {W * 0.86f, H * 0.56f}, {W, H * 0.44f}, {W, H * 0.72f}},
                 0x2A2140);
            painter_->FillRectangle(D2D1::RectF(0, H * 0.72f, W, H), fill(0x1D2C4C));
            for (int i = 0; i < 6; ++i) {
                const float y = H * (0.76f + 0.04f * static_cast<float>(i));
                const float half = W * (0.10f - 0.012f * static_cast<float>(i));
                painter_->FillRectangle(D2D1::RectF(W * 0.58f - half, y, W * 0.58f + half, y + H * 0.012f), fill(0xF6B060));
            }
        }
        painter_->EndDraw();
    }

    void Gemm(UINT M, UINT N, UINT K, UINT flags, UINT a, UINT lda, UINT b, UINT ldb, UINT c, UINT ldc, UINT bias,
              UINT maskOff) {
        Constants k{};
        k.M = M;
        k.N = N;
        k.K = K;
        k.flags = flags;
        k.offA = a;
        k.lda = lda;
        k.offB = b;
        k.ldb = ldb;
        k.offC = c;
        k.ldc = ldc;
        k.offBias = bias;
        k.offMask = maskOff;
        Run(gemm_.Get(), k, (N + 15) / 16, (M + 15) / 16);
    }

    Constants Base(UINT rows) const {
        Constants k{};
        k.rows = rows;
        k.offX = x_;
        k.offT = t_;
        k.offY = y_;
        k.TW = tw_;
        k.TH = th_;
        k.RW = rw_;
        k.RH = rh_;
        k.aspect = static_cast<float>(tw_) / static_cast<float>(th_);
        k.offPartial = partial_;
        return k;
    }

    void Run(ID3D11ComputeShader* cs, const Constants& k, UINT gx, UINT gy) {
        auto* ctx = gpu_.ctx;
        ctx->UpdateSubresource(cb_.Get(), 0, nullptr, &k, 0, 0);
        ctx->CSSetShader(cs, nullptr, 0);
        ID3D11Buffer* cb[] = {cb_.Get()};
        ctx->CSSetConstantBuffers(0, 1, cb);
        ID3D11UnorderedAccessView* uav[] = {mem_.uav.Get(), imageUav_.Get()};
        ctx->CSSetUnorderedAccessViews(0, 2, uav, nullptr);
        ID3D11ShaderResourceView* srv[] = {targetSrv_.Get()};
        ctx->CSSetShaderResources(0, 1, srv);
        ID3D11SamplerState* smp[] = {sampler_.Get()};
        ctx->CSSetSamplers(0, 1, smp);
        ctx->Dispatch(gx, gy, 1);
    }

    void UnbindAll() {
        ID3D11UnorderedAccessView* uav[2] = {};
        gpu_.ctx->CSSetUnorderedAccessViews(0, 2, uav, nullptr);
        ID3D11ShaderResourceView* srv[1] = {};
        gpu_.ctx->CSSetShaderResources(0, 1, srv);
    }

    // Forward pass of `rows` rows already sampled into X; output pre-activations in Y.
    void Forward(UINT rows) {
        const UINT in[4] = {x_, a_[0], a_[1], a_[2]};
        const UINT out[4] = {a_[0], a_[1], a_[2], y_};
        for (UINT l = 0; l < scenes::kLearnLayers; ++l) {
            const bool last = l + 1 == scenes::kLearnLayers;
            Gemm(rows, layout_.out[l], layout_.in[l], last ? 1u : 3u, in[l], layout_.in[l], params_ + layout_.weight[l],
                 layout_.out[l], out[l], layout_.out[l], params_ + layout_.bias[l], 0);
        }
    }

    void TrainStep() {
        ++step_;
        Constants s = Base(batch_);
        s.flags = 0;
        s.seed = scenes::Hash32(step_ * 7919u + static_cast<UINT>(resets_) * 104729u);
        Run(sample_.Get(), s, (batch_ + 255) / 256, 1);
        Forward(batch_);
        Constants g = Base(batch_);
        g.offC = dy_;
        Run(outgrad_.Get(), g, (batch_ + 255) / 256, 1);
        // Backward: D is the error at the current layer's output.
        const UINT layerIn[4] = {x_, a_[0], a_[1], a_[2]};
        UINT d = dy_;
        int e = 0;
        for (int l = static_cast<int>(scenes::kLearnLayers) - 1; l >= 0; --l) {
            const UINT in = layout_.in[l], out = layout_.out[l];
            // dW = in^T * D
            Gemm(in, out, batch_, 8u, layerIn[l], in, d, out, grads_ + layout_.weight[l], out, 0, 0);
            // db = column sums of D
            Constants c = Base(batch_);
            c.M = batch_;
            c.N = out;
            c.offA = d;
            c.ldc = out;
            c.offC = grads_ + layout_.bias[l];
            Run(colsum_.Get(), c, (out + 63) / 64, 1);
            if (l > 0) {
                // D_prev = (D * W^T) masked by ReLU of the layer input.
                Gemm(batch_, in, out, 16u | 4u, d, out, params_ + layout_.weight[l], out, e_[e], in, 0, layerIn[l]);
                d = e_[e];
                e ^= 1;
            }
        }
        Constants a{};
        a.offA = params_;
        a.offB = grads_;
        a.offC = m_;
        a.offMask = v_;
        a.count = layout_.count;
        a.step = scenes::AdamStepSize(kLearningRate, kBeta1, kBeta2, step_);
        Run(adam_.Get(), a, (layout_.count + 255) / 256, 1);
    }

    void Render() {
        const UINT pixels = rw_ * rh_;
        for (UINT chunk = 0; chunk < pixels; chunk += batch_) {
            Constants s = Base(batch_);
            s.flags = 1;
            s.chunk = chunk;
            Run(sample_.Get(), s, (batch_ + 255) / 256, 1);
            Forward(batch_);
            Constants o = Base(batch_);
            o.chunk = chunk;
            Run(output_.Get(), o, (batch_ + 255) / 256, 1);
        }
        Constants r = Base(batch_);
        r.count = (pixels + 255) / 256;
        r.offC = loss_;
        Run(reduce_.Get(), r, 1, 1);
        // Copy the loss for reading back a couple of frames later.
        Staging& st = staging_[stagingNext_];
        const D3D11_BOX box{loss_ * 4, 0, 0, loss_ * 4 + 4, 1, 1};
        gpu_.ctx->CopySubresourceRegion(st.buffer.Get(), 0, 0, 0, 0, mem_.buffer.Get(), 0, &box);
        st.pending = true;
        st.step = step_;
        stagingNext_ = (stagingNext_ + 1) % 3;
    }

    void ReadLoss(bool wait = false) {
        for (Staging& st : staging_) {
            if (!st.pending) {
                continue;
            }
            D3D11_MAPPED_SUBRESOURCE m{};
            if (FAILED(gpu_.ctx->Map(st.buffer.Get(), 0, D3D11_MAP_READ, wait ? 0 : D3D11_MAP_FLAG_DO_NOT_WAIT, &m))) {
                continue;
            }
            float mse = 0;
            std::memcpy(&mse, m.pData, 4);
            gpu_.ctx->Unmap(st.buffer.Get(), 0);
            st.pending = false;
            psnr_ = scenes::Psnr(mse);
            if (history_.empty() || st.step > history_.back().first) {
                history_.emplace_back(st.step, psnr_);
                if (history_.size() > 400) {
                    // Keep the curve light: drop every other point.
                    std::deque<std::pair<unsigned, double>> thin;
                    for (std::size_t i = 0; i < history_.size(); i += 2) {
                        thin.push_back(history_[i]);
                    }
                    history_ = std::move(thin);
                }
            }
        }
    }

    struct Staging {
        ComPtr<ID3D11Buffer> buffer;
        bool pending = false;
        unsigned step = 0;
    };

    Gpu gpu_;
    UINT batch_ = 0, tw_ = 0, th_ = 0, rw_ = 0, rh_ = 0;
    scenes::LearnLayout layout_{};
    UINT params_ = 0, grads_ = 0, m_ = 0, v_ = 0, x_ = 0, t_ = 0, a_[3] = {}, y_ = 0, dy_ = 0, e_[2] = {}, partial_ = 0,
         loss_ = 0, total_ = 0;
    ComPtr<ID3D11ComputeShader> gemm_, sample_, outgrad_, colsum_, adam_, output_, reduce_;
    ComPtr<ID3D11VertexShader> vs_;
    ComPtr<ID3D11PixelShader> ps_;
    ComPtr<ID3D11Buffer> cb_, blitCb_;
    ComPtr<ID3D11SamplerState> sampler_;
    ComPtr<ID3D11Texture2D> target_, image_;
    ComPtr<ID3D11ShaderResourceView> targetSrv_, imageSrv_;
    ComPtr<ID3D11UnorderedAccessView> imageUav_;
    ComPtr<ID2D1Factory> d2d_;
    ComPtr<IDWriteFactory> dwrite_;
    ComPtr<ID2D1RenderTarget> painter_;
    GpuBuffer mem_;
    GpuTimer timer_;
    Staging staging_[3];
    int stagingNext_ = 0;
    unsigned step_ = 0;
    int stepsPerFrame_ = 2;
    int picture_ = 0;
    int resets_ = 0;
    double psnr_ = 0;
    std::deque<std::pair<unsigned, double>> history_;
    std::vector<std::uint8_t> custom_; // the user's picture, BGRA at the target size
    std::string customName_;
    float inset_[4] = {0, 0, 0, 0};
    float scale_ = 1.0f;
    UINT frameW_ = 0, frameH_ = 0;
};

} // namespace

std::unique_ptr<Scene> MakeLearnScene() { return std::make_unique<LearnScene>(); }

} // namespace ss::watch
