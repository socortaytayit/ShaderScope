// ShaderScope — shared helpers for the Watch scenes (see watch_scene.h). ISO C++20.
#include "watch_scene.h"

#include <cmath>
#include <cstdio>
#include <thread>

#include "format.h"

namespace ss::watch {

const char* const kFullscreenVS = R"(
struct F { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
F vsfull(uint vid : SV_VertexID) {
    F o;
    float2 p = float2((vid << 1) & 2, vid & 2);
    o.uv = p;
    o.pos = float4(p * float2(2, -2) + float2(-1, 1), 0, 1);
    return o;
}
)";

GpuBuffer MakeStructured(ID3D11Device* dev, UINT stride, UINT count, const void* init) {
    GpuBuffer b;
    D3D11_BUFFER_DESC d{};
    d.ByteWidth = stride * count;
    d.Usage = D3D11_USAGE_DEFAULT;
    d.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
    d.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
    d.StructureByteStride = stride;
    D3D11_SUBRESOURCE_DATA sd{init, 0, 0};
    if (FAILED(dev->CreateBuffer(&d, init != nullptr ? &sd : nullptr, b.buffer.Put())) ||
        FAILED(dev->CreateShaderResourceView(b.buffer.Get(), nullptr, b.srv.Put())) ||
        FAILED(dev->CreateUnorderedAccessView(b.buffer.Get(), nullptr, b.uav.Put()))) {
        return GpuBuffer{};
    }
    return b;
}

ComPtr<ID3D11Buffer> MakeConstants(ID3D11Device* dev, UINT bytes) {
    D3D11_BUFFER_DESC d{};
    d.ByteWidth = (bytes + 15) / 16 * 16;
    d.Usage = D3D11_USAGE_DEFAULT;
    d.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    ComPtr<ID3D11Buffer> b;
    dev->CreateBuffer(&d, nullptr, b.Put());
    return b;
}

ComPtr<ID3D11ComputeShader> MakeCs(const Gpu& gpu, const char* source, const char* entry, std::string& why) {
    ComPtr<ID3D11ComputeShader> s;
    const ComPtr<ID3DBlob> code = gpu.compile(source, entry, "cs_5_0", why);
    if (code) {
        gpu.dev->CreateComputeShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, s.Put());
    }
    return s;
}

ComPtr<ID3D11VertexShader> MakeVs(const Gpu& gpu, const char* source, const char* entry, std::string& why) {
    ComPtr<ID3D11VertexShader> s;
    const ComPtr<ID3DBlob> code = gpu.compile(source, entry, "vs_5_0", why);
    if (code) {
        gpu.dev->CreateVertexShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, s.Put());
    }
    return s;
}

ComPtr<ID3D11PixelShader> MakePs(const Gpu& gpu, const char* source, const char* entry, std::string& why) {
    ComPtr<ID3D11PixelShader> s;
    const ComPtr<ID3DBlob> code = gpu.compile(source, entry, "ps_5_0", why);
    if (code) {
        gpu.dev->CreatePixelShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, s.Put());
    }
    return s;
}

void SetViewport(ID3D11DeviceContext* ctx, float x, float y, float w, float h) {
    const D3D11_VIEWPORT vp{x, y, w, h, 0.0f, 1.0f};
    ctx->RSSetViewports(1, &vp);
}

void UnbindCompute(ID3D11DeviceContext* ctx) {
    ID3D11ShaderResourceView* srv[4] = {};
    ID3D11UnorderedAccessView* uav[4] = {};
    ctx->CSSetShaderResources(0, 4, srv);
    ctx->CSSetUnorderedAccessViews(0, 4, uav, nullptr);
}

void WaitForGpu(ID3D11Device* dev, ID3D11DeviceContext* ctx) {
    D3D11_QUERY_DESC qd{D3D11_QUERY_EVENT, 0};
    ComPtr<ID3D11Query> q;
    if (FAILED(dev->CreateQuery(&qd, q.Put()))) {
        return;
    }
    ctx->End(q.Get());
    ctx->Flush();
    BOOL done = FALSE;
    const auto start = std::chrono::steady_clock::now();
    while (ctx->GetData(q.Get(), &done, sizeof done, 0) != S_OK &&
           std::chrono::steady_clock::now() - start < std::chrono::seconds(120)) {
        std::this_thread::yield();
    }
}

void GpuTimer::Begin(ID3D11Device* dev, ID3D11DeviceContext* ctx) {
    Collect(ctx, false);
    Slot& s = slots_[next_];
    if (s.pending) {
        return; // all slots in flight: skip timing this section
    }
    if (!s.disjoint) {
        D3D11_QUERY_DESC qd{D3D11_QUERY_TIMESTAMP_DISJOINT, 0};
        dev->CreateQuery(&qd, s.disjoint.Put());
        qd.Query = D3D11_QUERY_TIMESTAMP;
        dev->CreateQuery(&qd, s.t0.Put());
        dev->CreateQuery(&qd, s.t1.Put());
    }
    if (s.disjoint && s.t0 && s.t1) {
        ctx->Begin(s.disjoint.Get());
        ctx->End(s.t0.Get());
        open_ = true;
    }
}

void GpuTimer::End(ID3D11DeviceContext* ctx, double work) {
    if (!open_) {
        return;
    }
    open_ = false;
    Slot& s = slots_[next_];
    ctx->End(s.t1.Get());
    ctx->End(s.disjoint.Get());
    s.work = work;
    s.pending = true;
    next_ = (next_ + 1) % 4;
    if (sync_) {
        Collect(ctx, true);
    }
}

void GpuTimer::Collect(ID3D11DeviceContext* ctx, bool wait) {
    for (Slot& s : slots_) {
        if (!s.pending) {
            continue;
        }
        const UINT flags = wait ? 0 : D3D11_ASYNC_GETDATA_DONOTFLUSH;
        D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj{};
        const auto start = std::chrono::steady_clock::now();
        while (ctx->GetData(s.disjoint.Get(), &dj, sizeof dj, flags) != S_OK) {
            if (!wait || std::chrono::steady_clock::now() - start > std::chrono::seconds(120)) {
                break;
            }
            std::this_thread::yield();
        }
        UINT64 a = 0, b = 0;
        if (ctx->GetData(s.disjoint.Get(), &dj, sizeof dj, flags) != S_OK ||
            ctx->GetData(s.t0.Get(), &a, sizeof a, flags) != S_OK ||
            ctx->GetData(s.t1.Get(), &b, sizeof b, flags) != S_OK) {
            continue;
        }
        s.pending = false;
        if (!dj.Disjoint && dj.Frequency != 0 && b > a) {
            const double sec = static_cast<double>(b - a) / static_cast<double>(dj.Frequency);
            ms_ = ms_ <= 0 ? sec * 1000 : ms_ * 0.9 + sec * 100;
            const double r = s.work / sec;
            rate_ = rate_ <= 0 ? r : rate_ * 0.9 + r * 0.1;
        }
    }
}

Mat4 Multiply(const Mat4& a, const Mat4& b) {
    Mat4 r{};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            float s = 0;
            for (int k = 0; k < 4; ++k) {
                s += a.m[i * 4 + k] * b.m[k * 4 + j];
            }
            r.m[i * 4 + j] = s;
        }
    }
    return r;
}

Mat4 LookAtRH(const float eye[3], const float at[3], const float up[3]) {
    float f[3] = {at[0] - eye[0], at[1] - eye[1], at[2] - eye[2]};
    const auto norm = [](float* v) {
        const float l = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        v[0] /= l;
        v[1] /= l;
        v[2] /= l;
    };
    norm(f);
    float r[3] = {f[1] * up[2] - f[2] * up[1], f[2] * up[0] - f[0] * up[2], f[0] * up[1] - f[1] * up[0]};
    norm(r);
    const float u[3] = {r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]};
    const auto dot = [](const float* a, const float* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
    return Mat4{{r[0], r[1], r[2], -dot(r, eye), u[0], u[1], u[2], -dot(u, eye), -f[0], -f[1], -f[2], dot(f, eye), 0,
                 0, 0, 1}};
}

Mat4 PerspectiveRH(float fovY, float aspect, float zn, float zf) {
    const float t = 1.0f / std::tan(fovY / 2);
    return Mat4{{t / aspect, 0, 0, 0, 0, t, 0, 0, 0, 0, zf / (zn - zf), zn * zf / (zn - zf), 0, 0, -1, 0}};
}

std::string Thousands(std::uint64_t v) { return WithThousands(v); }

std::string FlopsText(double f) {
    char buf[32];
    if (f >= 1e12) {
        std::snprintf(buf, sizeof buf, "%.2f TFLOPS", f / 1e12);
    } else if (f >= 1e9) {
        std::snprintf(buf, sizeof buf, "%.0f GFLOPS", f / 1e9);
    } else {
        std::snprintf(buf, sizeof buf, "%.0f MFLOPS", f / 1e6);
    }
    return buf;
}

} // namespace ss::watch
