// ShaderScope — Watch window (see watch.h). ISO C++20 + Win32, Direct3D 11 (galaxy and
// presentation), Direct3D 12 + DirectML (neural network), Direct2D/DirectWrite (HUD).
#include "watch.h"

#include <windows.h>
#include <windowsx.h>
#include <commdlg.h>
#include <shellapi.h>
#include <d2d1.h>
#include <d3d11.h>
#include <d3d12.h>
#include <d3dcompiler.h>
#include <dwrite.h>
#include <dxgi1_6.h>
#include <wincodec.h>
#include "dml_sal.h"
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4003) // C4003 comes from DirectML.h's own SAL macros, not this code
#endif
#include <DirectML.h>
#ifdef _MSC_VER
#pragma warning(pop)
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <numbers>
#include <string>
#include <thread>
#include <vector>

#include "comptr.h"
#include "format.h"
#include "nvml.h"
#include "scenes.h"
#include "watch_scene.h"

namespace ss {
namespace {

// Interface IDs declared with __declspec(uuid) only in their headers.
constexpr IID kIID_IDMLDevice = {0x6dbd6437, 0x96fd, 0x423f, {0xa9, 0x8c, 0xae, 0x5e, 0x7c, 0x2a, 0x57, 0x3f}};
constexpr IID kIID_IDMLOperator = {0x26caae7a, 0x3081, 0x4633, {0x95, 0x81, 0x22, 0x6f, 0xbe, 0x57, 0x69, 0x5d}};
constexpr IID kIID_IDMLCompiledOperator = {0x6b15e56a, 0xbf5c, 0x4902, {0x92, 0xd8, 0xda, 0x3a, 0x65, 0x0a, 0xfe, 0xa4}};
constexpr IID kIID_IDMLOperatorInitializer = {0x427c1113, 0x435c, 0x469c, {0x86, 0x76, 0x4d, 0x5d, 0xd0, 0x72, 0xf8, 0x13}};
constexpr IID kIID_IDMLBindingTable = {0x29c687dc, 0xde74, 0x4e3b, {0xab, 0x00, 0x11, 0x68, 0xf2, 0xfc, 0x3c, 0xfc}};
constexpr IID kIID_IDMLCommandRecorder = {0xe6857a76, 0x2e3e, 0x4fdd, {0xbf, 0xf4, 0x5d, 0x2b, 0xa1, 0x0f, 0xb4, 0x53}};
constexpr IID kIID_ID2D1Factory = {0x06152247, 0x6f50, 0x465a, {0x92, 0x45, 0x11, 0x8b, 0xfd, 0x3b, 0x60, 0x07}};
constexpr IID kIID_IDWriteFactory = {0xb859ee5a, 0xd838, 0x4b5b, {0xa2, 0xe8, 0x1a, 0xdc, 0x7d, 0x93, 0xdb, 0x48}};

using DMLCreateDeviceFn = HRESULT(WINAPI*)(ID3D12Device*, DML_CREATE_DEVICE_FLAGS, REFIID, void**);
using D3DCompileFn = HRESULT(WINAPI*)(LPCVOID, SIZE_T, LPCSTR, const D3D_SHADER_MACRO*, ID3DInclude*, LPCSTR,
                                     LPCSTR, UINT, UINT, ID3DBlob**, ID3DBlob**);

constexpr UINT kCaptureW = 1280;
constexpr UINT kCaptureH = 720;
constexpr unsigned kDefaultBodies = 32768;
constexpr unsigned kMinBodies = 4096;
constexpr unsigned kMaxBodies = 131072;
constexpr double kStepsPerSecond = 60.0; // simulation speed independent of the refresh rate
constexpr std::uint32_t kNetSeed = 1234;
constexpr std::uint32_t kGalaxySeed = 7;
constexpr UINT WM_WATCH_SCENE = WM_APP + 20;

template <class F>
F LoadProc(HMODULE m, const char* name) {
    return m == nullptr ? nullptr : reinterpret_cast<F>(reinterpret_cast<void*>(GetProcAddress(m, name)));
}

std::wstring ExeDir() {
    wchar_t path[MAX_PATH * 2] = {};
    const DWORD n = GetModuleFileNameW(nullptr, path, static_cast<DWORD>(std::size(path)));
    std::wstring p(path, n);
    const auto slash = p.find_last_of(L"\\/");
    return slash == std::wstring::npos ? std::wstring() : p.substr(0, slash + 1);
}

// d3d12.h returns these by value for MSVC and through an out-parameter for other Windows
// compilers (the real ABI); follow the header's own condition.
D3D12_CPU_DESCRIPTOR_HANDLE CpuStart(ID3D12DescriptorHeap* h) {
#if defined(_MSC_VER) || !defined(_WIN32)
    return h->GetCPUDescriptorHandleForHeapStart();
#else
    D3D12_CPU_DESCRIPTOR_HANDLE r{};
    h->GetCPUDescriptorHandleForHeapStart(&r);
    return r;
#endif
}
D3D12_GPU_DESCRIPTOR_HANDLE GpuStart(ID3D12DescriptorHeap* h) {
#if defined(_MSC_VER) || !defined(_WIN32)
    return h->GetGPUDescriptorHandleForHeapStart();
#else
    D3D12_GPU_DESCRIPTOR_HANDLE r{};
    h->GetGPUDescriptorHandleForHeapStart(&r);
    return r;
#endif
}

// ---------------------------------------------------------------------------------------
// Shaders (compiled at run time with d3dcompiler_47.dll)
// ---------------------------------------------------------------------------------------

// One integration step. The force loop is the N-body benchmark's tiled kernel.
const char* kGalaxyCS = R"(
cbuffer C : register(b0) { uint n; float eps2; float dt; float pad; };
StructuredBuffer<float4> posIn : register(t0);
RWStructuredBuffer<float4> posOut : register(u0);
RWStructuredBuffer<float4> vel : register(u1);
groupshared float4 tile[256];
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_GroupThreadID, uint3 did : SV_DispatchThreadID) {
    float4 p = posIn[did.x];
    float3 a = 0;
    for (uint t = 0; t < n; t += 256) {
        tile[tid.x] = posIn[t + tid.x];
        GroupMemoryBarrierWithGroupSync();
        for (uint j = 0; j < 256; ++j) {
            float3 r = tile[j].xyz - p.xyz;
            float inv = rsqrt(dot(r, r) + eps2);
            a += r * (tile[j].w * inv * inv * inv);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    float4 v = vel[did.x];
    v.xyz += a * dt;
    p.xyz += v.xyz * dt;
    vel[did.x] = v;
    posOut[did.x] = p;
}
)";

// Each body is a camera-facing quad (6 vertices from SV_VertexID) with a gaussian glow,
// blended additively into a floating-point target. Colour by speed: warm = slow outer
// stars, blue-white = fast inner orbits and tidal streams.
const char* kParticleShader = R"(
cbuffer V : register(b0) {
    row_major float4x4 viewProj;
    float4 right;
    float4 up;
    float size;
    float bright;
    float2 pad;
};
StructuredBuffer<float4> pos : register(t0);
StructuredBuffer<float4> vel : register(t1);
struct O { float4 pos : SV_Position; float2 uv : TEXCOORD0; float3 col : COLOR0; };
static const float2 kCorners[6] = { float2(-1,-1), float2(1,-1), float2(1,1), float2(-1,-1), float2(1,1), float2(-1,1) };
O vsmain(uint vid : SV_VertexID) {
    uint i = vid / 6;
    float2 k = kCorners[vid % 6];
    float4 p = pos[i];
    float sp = length(vel[i].xyz);
    float t = saturate((sp - 0.25) / 1.1);
    float3 col = lerp(float3(1.0, 0.70, 0.40), float3(0.42, 0.62, 1.0), t);
    float s = size;
    if (p.w > 0.05) { s *= 3.5; col = float3(1.6, 1.5, 1.3) * 3.0; }
    float3 wp = p.xyz + (right.xyz * k.x + up.xyz * k.y) * s;
    O o;
    o.pos = mul(viewProj, float4(wp, 1));
    o.uv = k;
    o.col = col * bright;
    return o;
}
float4 psmain(O i) : SV_Target {
    float g = exp(-dot(i.uv, i.uv) * 4.0);
    return float4(i.col * g, 1);
}
)";

// Full-screen triangle + tone mapping of the galaxy, and the neural-art shading.
const char* kScreenShader = R"(
struct F { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
F vsfull(uint vid : SV_VertexID) {
    F o;
    float2 p = float2((vid << 1) & 2, vid & 2);
    o.uv = p;
    o.pos = float4(p * float2(2, -2) + float2(-1, 1), 0, 1);
    return o;
}
Texture2D<float4> src : register(t0);
SamplerState smp : register(s0);
cbuffer P : register(b0) {
    float4 pa; float4 pb; float4 pc; float4 pd;
    float time; float exposure; float2 uvScale;
};
float4 pstonemap(F i) : SV_Target {
    float3 h = src.Sample(smp, i.uv).rgb;
    float3 bg = lerp(float3(0.010, 0.012, 0.022), float3(0.020, 0.016, 0.034), i.uv.y);
    return float4(bg + (1 - exp(-h * exposure)), 1);
}
float4 psneural(F i) : SV_Target {
    float2 uv = 0.5 + (i.uv - 0.5) * uvScale;
    float4 o = src.Sample(smp, uv);
    float3 col = pa.rgb + pb.rgb * cos(6.2831853 * (pc.rgb * (o.r * 1.6 + 0.02 * time) + pd.rgb));
    float light = 0.25 + 0.95 * pow(saturate(o.g), 1.5);
    col = col * light + pow(saturate(o.b), 8.0) * 0.6;
    float2 v = i.uv - 0.5;
    col *= 1 - 0.9 * dot(v, v);
    return float4(pow(saturate(col), 1 / 1.1), 1);
}
)";

// ---------------------------------------------------------------------------------------
// Small vector maths (row-major matrices, column vectors: p' = M p)
// ---------------------------------------------------------------------------------------
struct Vec3 {
    float x, y, z;
};
Vec3 Sub(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 Cross(Vec3 a, Vec3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
float Dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 Norm(Vec3 a) {
    const float l = std::sqrt(Dot(a, a));
    return {a.x / l, a.y / l, a.z / l};
}
struct Mat4 {
    float m[16];
};
Mat4 Mul(const Mat4& a, const Mat4& b) {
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
// Right-handed look-at and perspective with D3D clip depth 0..1.
Mat4 LookAt(Vec3 eye, Vec3 at, Vec3 up, Vec3& right, Vec3& camUp) {
    const Vec3 f = Norm(Sub(at, eye));
    right = Norm(Cross(f, up));
    camUp = Cross(right, f);
    return Mat4{{right.x, right.y, right.z, -Dot(right, eye), camUp.x, camUp.y, camUp.z, -Dot(camUp, eye), -f.x, -f.y,
                 -f.z, Dot(f, eye), 0, 0, 0, 1}};
}
Mat4 Perspective(float fovY, float aspect, float zn, float zf) {
    const float t = 1.0f / std::tan(fovY / 2);
    return Mat4{{t / aspect, 0, 0, 0, 0, t, 0, 0, 0, 0, zf / (zn - zf), zn * zf / (zn - zf), 0, 0, -1, 0}};
}

// ---------------------------------------------------------------------------------------
// Neural art: the network on Direct3D 12 + DirectML
// ---------------------------------------------------------------------------------------
// Owns a loaded DLL. Declared as the first member of its owner, so it is destroyed last:
// the DLL stays loaded until every object it created has been released.
struct Module {
    HMODULE handle = nullptr;
    Module() = default;
    Module(const Module&) = delete;
    Module& operator=(const Module&) = delete;
    ~Module() {
        if (handle != nullptr) {
            FreeLibrary(handle);
        }
    }
};

class NeuralNet {
public:
    ~NeuralNet() {
        if (event_ != nullptr) {
            CloseHandle(event_);
        }
    }

    bool Init(IDXGIAdapter1* adapter, unsigned w, unsigned h, std::string& why) {
        w_ = w;
        h_ = h;
        m_ = w * h;
        const std::wstring path = ExeDir() + L"DirectML.dll";
        dml_dll_.handle = LoadLibraryExW(path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        version_ = "1.15.4";
        if (dml_dll_.handle == nullptr) {
            dml_dll_.handle = LoadLibraryExW(L"DirectML.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
            version_ = "Windows built-in";
        }
        const auto create = LoadProc<DMLCreateDeviceFn>(dml_dll_.handle, "DMLCreateDevice");
        if (create == nullptr) {
            why = "DirectML.dll not found";
            return false;
        }
        if (FAILED(D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_11_0, IID_ID3D12Device, dev_.PutVoid()))) {
            why = "No Direct3D 12 device";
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
                                           IID_ID3D12GraphicsCommandList, list_.PutVoid())) ||
            FAILED(dev_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_ID3D12Fence, fence_.PutVoid())) ||
            FAILED(queue_->GetTimestampFrequency(&tickHz_)) ||
            FAILED(dev_->CreateQueryHeap(&qh, IID_ID3D12QueryHeap, queries_.PutVoid())) ||
            FAILED(create(dev_.Get(), DML_CREATE_DEVICE_FLAG_NONE, kIID_IDMLDevice, dml_.PutVoid()))) {
            why = "Direct3D 12 / DirectML setup failed";
            return false;
        }
        list_->Close();
        event_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);

        // Buffers. Activations ping-pong between two M x 128 FP16 buffers.
        const UINT64 m = m_;
        featBytes_ = m * scenes::kCppnInputs * 2;
        actBytes_ = m * scenes::kCppnWidth * 2;
        outBytes_ = m * scenes::kCppnOutputs * 2;
        UINT64 off = 0;
        for (unsigned l = 0; l < scenes::kCppnLayers; ++l) {
            const UINT64 k = l == 0 ? scenes::kCppnInputs : scenes::kCppnWidth;
            const UINT64 n = l + 1 == scenes::kCppnLayers ? scenes::kCppnOutputs : scenes::kCppnWidth;
            wOff_[l] = off;
            wBytes_[l] = k * n * 2;
            off += (wBytes_[l] + 255) / 256 * 256;
        }
        weightBytes_ = off;
        const auto uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        const auto st = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        feat_ = Buffer(featBytes_, D3D12_HEAP_TYPE_DEFAULT, uav, st);
        act_[0] = Buffer(actBytes_, D3D12_HEAP_TYPE_DEFAULT, uav, st);
        act_[1] = Buffer(actBytes_, D3D12_HEAP_TYPE_DEFAULT, uav, st);
        out_ = Buffer(outBytes_, D3D12_HEAP_TYPE_DEFAULT, uav, st);
        weights_ = Buffer(weightBytes_, D3D12_HEAP_TYPE_DEFAULT, uav, st);
        bias_ = Buffer(256, D3D12_HEAP_TYPE_DEFAULT, uav, st);
        upload_ = Buffer(std::max(featBytes_, weightBytes_), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
                         D3D12_RESOURCE_STATE_GENERIC_READ);
        biasUpload_ = Buffer(256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
        readback_ = Buffer(outBytes_, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE,
                           D3D12_RESOURCE_STATE_COPY_DEST);
        tsReadback_ = Buffer(16, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        if (event_ == nullptr || !feat_ || !act_[0] || !act_[1] || !out_ || !weights_ || !bias_ || !upload_ ||
            !biasUpload_ || !readback_ || !tsReadback_) {
            why = "Not enough GPU memory for the network";
            return false;
        }

        // Three operator shapes: input layer (+ animated bias), hidden layer, output layer.
        if (!Gemm(scenes::kCppnInputs, scenes::kCppnWidth, true, DML_OPERATOR_ACTIVATION_TANH, ops_[0]) ||
            !Gemm(scenes::kCppnWidth, scenes::kCppnWidth, false, DML_OPERATOR_ACTIVATION_TANH, ops_[1]) ||
            !Gemm(scenes::kCppnWidth, scenes::kCppnOutputs, false, DML_OPERATOR_ACTIVATION_SIGMOID, ops_[2])) {
            why = "DirectML could not build the network";
            return false;
        }
        return Bind(why) && Upload(feat_.Get(), Halves(scenes::CppnFeatures(w, h)));
    }

    bool SetNetwork(const scenes::Cppn& net) {
        std::vector<std::uint16_t> all(static_cast<std::size_t>(weightBytes_ / 2), 0);
        for (unsigned l = 0; l < scenes::kCppnLayers; ++l) {
            const std::vector<std::uint16_t> h = Halves(net.weights[l]);
            std::copy(h.begin(), h.end(), all.begin() + static_cast<std::ptrdiff_t>(wOff_[l] / 2));
        }
        return Upload(weights_.Get(), all);
    }

    // Runs the network for one frame; `field` receives M x 4 FP16 outputs.
    bool Run(const std::vector<float>& bias, std::vector<std::uint16_t>& field, double& gpuSeconds) {
        void* p = nullptr;
        D3D12_RANGE none{0, 0};
        if (FAILED(biasUpload_->Map(0, &none, &p))) {
            return false;
        }
        const std::vector<std::uint16_t> hb = Halves(bias);
        std::memcpy(p, hb.data(), hb.size() * 2);
        biasUpload_->Unmap(0, nullptr);
        if (FAILED(alloc_->Reset()) || FAILED(list_->Reset(alloc_.Get(), nullptr))) {
            return false;
        }
        Transition(bias_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
        list_->CopyBufferRegion(bias_.Get(), 0, biasUpload_.Get(), 0, hb.size() * 2);
        Transition(bias_.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        ID3D12DescriptorHeap* heaps[] = {heap_.Get()};
        list_->SetDescriptorHeaps(1, heaps);
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        list_->EndQuery(queries_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
        for (unsigned l = 0; l < scenes::kCppnLayers; ++l) {
            rec_->RecordDispatch(list_.Get(), OpFor(l), tables_[l].Get());
            list_->ResourceBarrier(1, &barrier);
        }
        list_->EndQuery(queries_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
        list_->ResolveQueryData(queries_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, tsReadback_.Get(), 0);
        Transition(out_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        list_->CopyBufferRegion(readback_.Get(), 0, out_.Get(), 0, outBytes_);
        Transition(out_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        if (!SubmitAndWait()) {
            return false;
        }
        D3D12_RANGE all{0, static_cast<SIZE_T>(outBytes_)};
        if (FAILED(readback_->Map(0, &all, &p))) {
            return false;
        }
        field.resize(static_cast<std::size_t>(outBytes_ / 2));
        std::memcpy(field.data(), p, static_cast<std::size_t>(outBytes_));
        readback_->Unmap(0, &none);
        D3D12_RANGE ts{0, 16};
        if (SUCCEEDED(tsReadback_->Map(0, &ts, &p))) {
            const auto* t = static_cast<const UINT64*>(p);
            gpuSeconds = t[1] > t[0] ? static_cast<double>(t[1] - t[0]) / static_cast<double>(tickHz_) : 0.0;
            tsReadback_->Unmap(0, &none);
        }
        return true;
    }

    const std::string& Version() const { return version_; }

private:
    static std::vector<std::uint16_t> Halves(const std::vector<float>& f) {
        std::vector<std::uint16_t> h(f.size());
        for (std::size_t i = 0; i < f.size(); ++i) {
            h[i] = scenes::ToHalf(f[i]);
        }
        return h;
    }

    ComPtr<ID3D12Resource> Buffer(UINT64 size, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_FLAGS flags,
                                  D3D12_RESOURCE_STATES state) {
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
        rd.Flags = flags;
        ComPtr<ID3D12Resource> r;
        dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, state, nullptr, IID_ID3D12Resource,
                                      r.PutVoid());
        return r;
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
            WaitForSingleObject(event_, 30000);
        }
        return fence_->GetCompletedValue() >= fenceValue_ && SUCCEEDED(dev_->GetDeviceRemovedReason());
    }

    bool Upload(ID3D12Resource* dst, const std::vector<std::uint16_t>& data) {
        void* p = nullptr;
        D3D12_RANGE none{0, 0};
        if (FAILED(upload_->Map(0, &none, &p))) {
            return false;
        }
        std::memcpy(p, data.data(), data.size() * 2);
        upload_->Unmap(0, nullptr);
        if (FAILED(alloc_->Reset()) || FAILED(list_->Reset(alloc_.Get(), nullptr))) {
            return false;
        }
        Transition(dst, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
        list_->CopyBufferRegion(dst, 0, upload_.Get(), 0, data.size() * 2);
        Transition(dst, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        return SubmitAndWait();
    }

    // out = act(A[M x k] * B[k x n] (+ bias broadcast over the rows)), FP16.
    bool Gemm(UINT k, UINT n, bool withBias, DML_OPERATOR_TYPE activation, ComPtr<IDMLCompiledOperator>& out) {
        const UINT aSizes[4] = {1, 1, m_, k};
        const UINT bSizes[4] = {1, 1, k, n};
        const UINT oSizes[4] = {1, 1, m_, n};
        const UINT cStrides[4] = {0, 0, 0, 1};
        DML_BUFFER_TENSOR_DESC a{DML_TENSOR_DATA_TYPE_FLOAT16, DML_TENSOR_FLAG_NONE, 4, aSizes, nullptr,
                                 static_cast<UINT64>(m_) * k * 2, 0};
        DML_BUFFER_TENSOR_DESC b{DML_TENSOR_DATA_TYPE_FLOAT16, DML_TENSOR_FLAG_NONE, 4, bSizes, nullptr,
                                 static_cast<UINT64>(k) * n * 2, 0};
        DML_BUFFER_TENSOR_DESC c{DML_TENSOR_DATA_TYPE_FLOAT16, DML_TENSOR_FLAG_NONE, 4, oSizes, cStrides,
                                 (static_cast<UINT64>(n) * 2 + 3) / 4 * 4, 0};
        DML_BUFFER_TENSOR_DESC o{DML_TENSOR_DATA_TYPE_FLOAT16, DML_TENSOR_FLAG_NONE, 4, oSizes, nullptr,
                                 static_cast<UINT64>(m_) * n * 2, 0};
        DML_TENSOR_DESC at{DML_TENSOR_TYPE_BUFFER, &a}, bt{DML_TENSOR_TYPE_BUFFER, &b}, ct{DML_TENSOR_TYPE_BUFFER, &c},
            ot{DML_TENSOR_TYPE_BUFFER, &o};
        DML_ACTIVATION_TANH_OPERATOR_DESC tanhDesc{nullptr, nullptr};
        DML_ACTIVATION_SIGMOID_OPERATOR_DESC sigDesc{nullptr, nullptr};
        DML_OPERATOR_DESC fused{activation, activation == DML_OPERATOR_ACTIVATION_TANH
                                                ? static_cast<const void*>(&tanhDesc)
                                                : static_cast<const void*>(&sigDesc)};
        DML_GEMM_OPERATOR_DESC g{};
        g.ATensor = &at;
        g.BTensor = &bt;
        g.CTensor = withBias ? &ct : nullptr;
        g.OutputTensor = &ot;
        g.TransA = DML_MATRIX_TRANSFORM_NONE;
        g.TransB = DML_MATRIX_TRANSFORM_NONE;
        g.Alpha = 1.0f;
        g.Beta = withBias ? 1.0f : 0.0f;
        g.FusedActivation = &fused;
        DML_OPERATOR_DESC od{DML_OPERATOR_GEMM, &g};
        ComPtr<IDMLOperator> op;
        return SUCCEEDED(dml_->CreateOperator(&od, kIID_IDMLOperator, op.PutVoid())) &&
               SUCCEEDED(dml_->CompileOperator(op.Get(), DML_EXECUTION_FLAG_ALLOW_HALF_PRECISION_COMPUTATION,
                                               kIID_IDMLCompiledOperator, out.PutVoid()));
    }

    IDMLCompiledOperator* OpFor(unsigned layer) const {
        return layer == 0 ? ops_[0].Get() : layer + 1 == scenes::kCppnLayers ? ops_[2].Get() : ops_[1].Get();
    }

    // Initialises the three operators, then makes one binding table per layer.
    bool Bind(std::string& why) {
        IDMLCompiledOperator* ops[3] = {ops_[0].Get(), ops_[1].Get(), ops_[2].Get()};
        ComPtr<IDMLOperatorInitializer> init;
        if (FAILED(dml_->CreateOperatorInitializer(3, ops, kIID_IDMLOperatorInitializer, init.PutVoid())) ||
            FAILED(dml_->CreateCommandRecorder(kIID_IDMLCommandRecorder, rec_.PutVoid()))) {
            why = "DirectML initialisation failed";
            return false;
        }
        const DML_BINDING_PROPERTIES ip = init->GetBindingProperties();
        UINT perTable = std::max(ip.RequiredDescriptorCount, 1u);
        UINT64 temp = ip.TemporaryResourceSize;
        DML_BINDING_PROPERTIES ep[3];
        for (int i = 0; i < 3; ++i) {
            ep[i] = ops_[i]->GetBindingProperties();
            perTable = std::max(perTable, ep[i].RequiredDescriptorCount);
            temp = std::max(temp, ep[i].TemporaryResourceSize);
            if (ep[i].PersistentResourceSize > 0) {
                persist_[i] = Buffer(ep[i].PersistentResourceSize, D3D12_HEAP_TYPE_DEFAULT,
                                     D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                if (!persist_[i]) {
                    why = "Not enough GPU memory for DirectML";
                    return false;
                }
            }
        }
        if (temp > 0) {
            temp_ = Buffer(temp, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                           D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            if (!temp_) {
                why = "Not enough GPU memory for DirectML";
                return false;
            }
        }
        D3D12_DESCRIPTOR_HEAP_DESC hd{};
        hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        hd.NumDescriptors = perTable * (scenes::kCppnLayers + 1);
        hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        if (FAILED(dev_->CreateDescriptorHeap(&hd, IID_ID3D12DescriptorHeap, heap_.PutVoid()))) {
            why = "Descriptor heap failed";
            return false;
        }
        const UINT inc = dev_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        const auto tableDesc = [&](IDMLDispatchable* d, UINT slot) {
            DML_BINDING_TABLE_DESC t{};
            t.Dispatchable = d;
            t.CPUDescriptorHandle = CpuStart(heap_.Get());
            t.CPUDescriptorHandle.ptr += static_cast<SIZE_T>(slot) * perTable * inc;
            t.GPUDescriptorHandle = GpuStart(heap_.Get());
            t.GPUDescriptorHandle.ptr += static_cast<UINT64>(slot) * perTable * inc;
            t.SizeInDescriptors = perTable;
            return t;
        };
        const DML_BUFFER_BINDING tempB{temp_.Get(), 0, temp};
        const DML_BINDING_DESC tempD{DML_BINDING_TYPE_BUFFER, &tempB};

        // Initialiser: outputs are the persistent resources of the three operators.
        {
            DML_BINDING_TABLE_DESC t = tableDesc(init.Get(), scenes::kCppnLayers);
            ComPtr<IDMLBindingTable> table;
            if (FAILED(dml_->CreateBindingTable(&t, kIID_IDMLBindingTable, table.PutVoid()))) {
                why = "DirectML binding failed";
                return false;
            }
            DML_BUFFER_BINDING pb[3];
            DML_BINDING_DESC pd[3];
            for (int i = 0; i < 3; ++i) {
                pb[i] = DML_BUFFER_BINDING{persist_[i].Get(), 0, ep[i].PersistentResourceSize};
                pd[i] = persist_[i] ? DML_BINDING_DESC{DML_BINDING_TYPE_BUFFER, &pb[i]}
                                    : DML_BINDING_DESC{DML_BINDING_TYPE_NONE, nullptr};
            }
            table->BindOutputs(3, pd);
            if (ip.TemporaryResourceSize > 0) {
                table->BindTemporaryResource(&tempD);
            }
            if (FAILED(alloc_->Reset()) || FAILED(list_->Reset(alloc_.Get(), nullptr))) {
                return false;
            }
            ID3D12DescriptorHeap* heaps[] = {heap_.Get()};
            list_->SetDescriptorHeaps(1, heaps);
            rec_->RecordDispatch(list_.Get(), init.Get(), table.Get());
            if (!SubmitAndWait()) {
                why = "DirectML initialisation failed on the GPU";
                return false;
            }
        }

        // Execution tables: features -> act0 -> act1 -> ... -> output.
        for (unsigned l = 0; l < scenes::kCppnLayers; ++l) {
            const int opIndex = l == 0 ? 0 : l + 1 == scenes::kCppnLayers ? 2 : 1;
            DML_BINDING_TABLE_DESC t = tableDesc(OpFor(l), l);
            if (FAILED(dml_->CreateBindingTable(&t, kIID_IDMLBindingTable, tables_[l].PutVoid()))) {
                why = "DirectML binding failed";
                return false;
            }
            ID3D12Resource* in = l == 0 ? feat_.Get() : act_[(l - 1) % 2].Get();
            const UINT64 inBytes = l == 0 ? featBytes_ : actBytes_;
            ID3D12Resource* dst = l + 1 == scenes::kCppnLayers ? out_.Get() : act_[l % 2].Get();
            const UINT64 dstBytes = l + 1 == scenes::kCppnLayers ? outBytes_ : actBytes_;
            const DML_BUFFER_BINDING ab{in, 0, inBytes};
            const DML_BUFFER_BINDING bb{weights_.Get(), wOff_[l], wBytes_[l]};
            const DML_BUFFER_BINDING cb{bias_.Get(), 0, 256};
            const DML_BUFFER_BINDING ob{dst, 0, dstBytes};
            const DML_BINDING_DESC inputs[3] = {{DML_BINDING_TYPE_BUFFER, &ab},
                                                {DML_BINDING_TYPE_BUFFER, &bb},
                                                l == 0 ? DML_BINDING_DESC{DML_BINDING_TYPE_BUFFER, &cb}
                                                       : DML_BINDING_DESC{DML_BINDING_TYPE_NONE, nullptr}};
            const DML_BINDING_DESC output{DML_BINDING_TYPE_BUFFER, &ob};
            tables_[l]->BindInputs(3, inputs);
            tables_[l]->BindOutputs(1, &output);
            if (ep[opIndex].TemporaryResourceSize > 0) {
                tables_[l]->BindTemporaryResource(&tempD);
            }
            if (persist_[opIndex]) {
                const DML_BUFFER_BINDING pb{persist_[opIndex].Get(), 0, ep[opIndex].PersistentResourceSize};
                const DML_BINDING_DESC pd{DML_BINDING_TYPE_BUFFER, &pb};
                tables_[l]->BindPersistentResource(&pd);
            }
        }
        return true;
    }

    Module dml_dll_; // first member: destroyed last
    unsigned w_ = 0, h_ = 0, m_ = 0;
    std::string version_;
    HANDLE event_ = nullptr;
    UINT64 fenceValue_ = 0;
    UINT64 tickHz_ = 0;
    UINT64 featBytes_ = 0, actBytes_ = 0, outBytes_ = 0, weightBytes_ = 0;
    UINT64 wOff_[scenes::kCppnLayers] = {};
    UINT64 wBytes_[scenes::kCppnLayers] = {};
    ComPtr<ID3D12Device> dev_;
    ComPtr<ID3D12CommandQueue> queue_;
    ComPtr<ID3D12CommandAllocator> alloc_;
    ComPtr<ID3D12GraphicsCommandList> list_;
    ComPtr<ID3D12Fence> fence_;
    ComPtr<ID3D12QueryHeap> queries_;
    ComPtr<IDMLDevice> dml_;
    ComPtr<IDMLCompiledOperator> ops_[3];
    ComPtr<IDMLCommandRecorder> rec_;
    ComPtr<ID3D12DescriptorHeap> heap_;
    ComPtr<IDMLBindingTable> tables_[scenes::kCppnLayers];
    ComPtr<ID3D12Resource> feat_, act_[2], out_, weights_, bias_, upload_, biasUpload_, readback_, tsReadback_, temp_;
    ComPtr<ID3D12Resource> persist_[3];
};

// ---------------------------------------------------------------------------------------
// The viewer: Direct3D 11 scenes + Direct2D HUD, to a window or an offscreen texture
// ---------------------------------------------------------------------------------------
struct Pill {
    D2D1_RECT_F rect;
    WatchScene scene;
};

D2D1_COLOR_F Rgb(std::uint32_t rgb, float alpha) {
    return {static_cast<float>((rgb >> 16) & 0xFF) / 255.0f, static_cast<float>((rgb >> 8) & 0xFF) / 255.0f,
            static_cast<float>(rgb & 0xFF) / 255.0f, alpha};
}

// Lets a scene draw labels, frames and charts on the HUD layer.
class HudOverlay final : public watch::Overlay {
public:
    HudOverlay(ID2D1RenderTarget* rt, ID2D1SolidColorBrush* brush, IDWriteTextFormat* font, float w, float h)
        : rt_(rt), brush_(brush), font_(font), w_(w), h_(h) {}
    float Width() const override { return w_; }
    float Height() const override { return h_; }
    void Line(float x0, float y0, float x1, float y1, std::uint32_t rgb, float alpha, float width) override {
        brush_->SetColor(Rgb(rgb, alpha));
        rt_->DrawLine({x0, y0}, {x1, y1}, brush_, width);
    }
    void Box(float l, float t, float r, float b, std::uint32_t rgb, float alpha, bool fill, float radius) override {
        brush_->SetColor(Rgb(rgb, alpha));
        const D2D1_ROUNDED_RECT rr{{l, t, r, b}, radius, radius};
        if (fill) {
            rt_->FillRoundedRectangle(rr, brush_);
        } else {
            rt_->DrawRoundedRectangle(rr, brush_, 1.5f);
        }
    }
    void Label(const std::string& text, float l, float t, float r, float b, std::uint32_t rgb, float alpha) override {
        const std::wstring w = Widen(text);
        brush_->SetColor(Rgb(rgb, alpha));
        rt_->DrawTextW(w.c_str(), static_cast<UINT32>(w.size()), font_, {l, t, r, b}, brush_);
    }

private:
    ID2D1RenderTarget* rt_;
    ID2D1SolidColorBrush* brush_;
    IDWriteTextFormat* font_;
    float w_, h_;
};

class Viewer {
public:
    bool Init(const AdapterInfo& adapter, HWND wnd, UINT w, UINT h, std::string& why) {
        adapter_ = adapter;
        wnd_ = wnd;
        w_ = std::max(w, 64u);
        h_ = std::max(h, 64u);
        software_ = adapter.software || adapter.vendorId == 0x1414; // WARP / Microsoft Basic Render Driver
        compiler_.handle = LoadLibraryExW(L"d3dcompiler_47.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        compile_ = LoadProc<D3DCompileFn>(compiler_.handle, "D3DCompile");
        const D3D_FEATURE_LEVEL fl[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
        if (compile_ == nullptr ||
            FAILED(D3D11CreateDevice(adapter.adapter.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr,
                                     D3D11_CREATE_DEVICE_BGRA_SUPPORT, fl, static_cast<UINT>(std::size(fl)),
                                     D3D11_SDK_VERSION, dev_.Put(), nullptr, ctx_.Put()))) {
            why = "No Direct3D 11 device with Direct2D support";
            return false;
        }
        if (FAILED(D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, kIID_ID2D1Factory, nullptr, d2d_.PutVoid())) ||
            FAILED(DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED, kIID_IDWriteFactory,
                                       reinterpret_cast<IUnknown**>(dwrite_.Put())))) {
            why = "Direct2D is not available";
            return false;
        }
        const auto font = [&](float size, DWRITE_FONT_WEIGHT weight, ComPtr<IDWriteTextFormat>& f) {
            return SUCCEEDED(dwrite_->CreateTextFormat(L"Segoe UI", nullptr, weight, DWRITE_FONT_STYLE_NORMAL,
                                                       DWRITE_FONT_STRETCH_NORMAL, size, L"en-us", f.Put()));
        };
        if (!font(17.0f, DWRITE_FONT_WEIGHT_BOLD, fTitle_) || !font(12.5f, DWRITE_FONT_WEIGHT_NORMAL, fBody_) ||
            !font(12.5f, DWRITE_FONT_WEIGHT_SEMI_BOLD, fBold_) || !font(11.5f, DWRITE_FONT_WEIGHT_NORMAL, fSmall_)) {
            why = "DirectWrite fonts failed";
            return false;
        }
        fSmall_->SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP);
        fBody_->SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP);
        fBold_->SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP);
        fBold_->SetTextAlignment(DWRITE_TEXT_ALIGNMENT_CENTER);
        if (!Shaders(why) || !Targets(why)) {
            return false;
        }
        bodies_ = software_ ? kMinBodies : kDefaultBodies;
        if (!ResetGalaxy()) {
            why = "Could not create the galaxy buffers";
            return false;
        }
        lastNvml_ = std::chrono::steady_clock::now() - std::chrono::seconds(2);
        return true;
    }

    void SetScene(WatchScene s) { scene_ = s; }
    WatchScene Scene() const { return scene_; }
    void SetSync(bool sync) { sync_ = sync; }
    void SetNeuralTime(double t) { netTime_ = t; }
    std::string& Error() { return error_; }
    const std::string& NetError() const { return netError_; }

    // Advances the active scene by `dt` seconds of wall time and draws a frame.
    bool Frame(double dt) {
        if (dt > 0) {
            fps_ = fps_ <= 0 ? 1.0 / dt : fps_ * 0.95 + 0.05 / dt;
        }
        ReadNvml();
        bool ok = true;
        if (scene_ == WatchScene::Galaxy) {
            if (!paused_) {
                stepCarry_ += dt * kStepsPerSecond;
                int steps = static_cast<int>(stepCarry_);
                stepCarry_ -= steps;
                steps = std::min(steps, 4);
                if (simTime_ >= scenes::kGalaxyRestartTime) {
                    ++galaxySeed_;
                    ok = ResetGalaxy();
                }
                if (ok && steps > 0) {
                    StepGalaxy(steps);
                }
                if (!dragging_) {
                    yaw_ += static_cast<float>(dt * 0.05);
                }
            }
            DrawGalaxy();
        } else if (scene_ == WatchScene::Neural) {
            ok = DrawNeural(paused_ ? 0.0 : dt);
        } else if (watch::Scene* s = Extra(); s != nullptr) {
            s->Update(paused_ ? 0.0 : dt);
            s->Draw(watch::Frame{backRtv_.Get(), hdrRtv_.Get(), hdrSrv_.Get(), w_, h_, Scale()});
            ctx_->ClearState();
        } else {
            const float c[4] = {0.05f, 0.06f, 0.09f, 1};
            ctx_->ClearRenderTargetView(backRtv_.Get(), c);
        }
        if (ok) {
            DrawHud();
        }
        return ok;
    }

    // The scene object of AI learns, Water, Sand, Ray tracing or Cloth (created on first use).
    watch::Scene* Extra() {
        const int i = static_cast<int>(scene_) - static_cast<int>(WatchScene::Learn);
        if (i < 0 || i >= kExtraScenes) {
            return nullptr;
        }
        if (!extra_[i] && extraError_[i].empty()) {
            std::unique_ptr<watch::Scene> s;
            switch (scene_) {
            case WatchScene::Learn:
                s = watch::MakeLearnScene();
                break;
            case WatchScene::Water:
                s = watch::MakeWaterScene();
                break;
            case WatchScene::Sand:
                s = watch::MakeSandScene();
                break;
            case WatchScene::RayTracing:
                s = watch::MakeRayTracingScene();
                break;
            case WatchScene::Int8:
                s = watch::MakeInt8Scene();
                break;
            default:
                s = watch::MakeClothScene();
                break;
            }
            watch::Gpu gpu;
            gpu.dev = dev_.Get();
            gpu.ctx = ctx_.Get();
            gpu.compile = [this](const char* src, const char* entry, const char* target, std::string& why) {
                return Compile(src, entry, target, why);
            };
            gpu.adapter = &adapter_;
            gpu.software = software_;
            std::string why;
            if (s->Init(gpu, why)) {
                extra_[i] = std::move(s);
            } else {
                extraError_[i] = why.empty() ? "This scene could not start" : why;
            }
            ctx_->ClearState();
        }
        return extra_[i].get();
    }

    // Capture: picks a set-up of the current extra scene.
    void SetExtraVariant(int v) {
        if (watch::Scene* s = Extra(); s != nullptr) {
            s->SetVariant(v);
        }
    }

    // A picture for "AI learns": from the Open dialog (O) or dropped on the window.
    void OpenPicture(const std::wstring& path) {
        scene_ = WatchScene::Learn;
        watch::Scene* s = Extra();
        std::string why;
        if (s == nullptr || !s->OpenFile(path, why)) {
            MessageBoxW(wnd_, Widen(why.empty() ? ExtraError() : why).c_str(), L"ShaderScope Watch", MB_ICONWARNING);
        }
    }
    void ChoosePicture() {
        wchar_t file[MAX_PATH * 2] = {};
        OPENFILENAMEW ofn{};
        ofn.lStructSize = sizeof ofn;
        ofn.hwndOwner = wnd_;
        ofn.lpstrFilter = L"Pictures\0*.png;*.jpg;*.jpeg;*.bmp;*.gif;*.tif;*.tiff;*.webp;*.heic;*.jxr\0All files\0*.*\0";
        ofn.lpstrFile = file;
        ofn.nMaxFile = static_cast<DWORD>(std::size(file));
        ofn.lpstrTitle = L"Choose a picture for the network to learn";
        ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
        if (GetOpenFileNameW(&ofn)) {
            OpenPicture(file);
        }
    }

    // Capture: brings the current extra scene to a representative state.
    void PrepareExtra() {
        if (watch::Scene* s = Extra(); s != nullptr) {
            s->Prepare();
        }
    }
    const std::string& ExtraError() {
        static const std::string none;
        const int i = static_cast<int>(scene_) - static_cast<int>(WatchScene::Learn);
        return i >= 0 && i < kExtraScenes ? extraError_[i] : none;
    }

    // Simulates `steps` steps without drawing (capture warm-up).
    void Simulate(int steps) {
        while (steps > 0) {
            const int n = std::min(steps, 25);
            StepGalaxy(n);
            ctx_->Flush();
            steps -= n;
            WaitIdle();
        }
    }

    bool Present() {
        if (!swap_) {
            return true;
        }
        const HRESULT hr = swap_->Present(1, 0);
        if (hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET) {
            error_ = "The GPU was reset (driver timeout or removal).";
            return false;
        }
        return true;
    }

    void Resize(UINT w, UINT h) {
        if (!swap_ || w == 0 || h == 0 || (w == w_ && h == h_)) {
            return;
        }
        ctx_->OMSetRenderTargets(0, nullptr, nullptr);
        ctx_->ClearState();
        hud_.Reset();
        backRtv_.Reset();
        back_.Reset();
        hdr_.Reset();
        hdrRtv_.Reset();
        hdrSrv_.Reset();
        ctx_->Flush();
        w_ = w;
        h_ = h;
        if (SUCCEEDED(swap_->ResizeBuffers(0, w, h, DXGI_FORMAT_UNKNOWN, 0))) {
            std::string why;
            Targets(why);
        }
    }

    bool SavePng(const std::wstring& path) {
        D3D11_TEXTURE2D_DESC d{};
        back_->GetDesc(&d);
        d.Usage = D3D11_USAGE_STAGING;
        d.BindFlags = 0;
        d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        d.MiscFlags = 0;
        ComPtr<ID3D11Texture2D> staging;
        if (FAILED(dev_->CreateTexture2D(&d, nullptr, staging.Put()))) {
            return false;
        }
        ctx_->CopyResource(staging.Get(), back_.Get());
        D3D11_MAPPED_SUBRESOURCE m{};
        if (FAILED(ctx_->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &m))) {
            return false;
        }
        ComPtr<IWICImagingFactory> wic;
        ComPtr<IWICBitmap> bmp;
        ComPtr<IWICStream> stream;
        ComPtr<IWICBitmapEncoder> enc;
        ComPtr<IWICBitmapFrameEncode> frame;
        const bool ok =
            SUCCEEDED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_IWICImagingFactory,
                                       wic.PutVoid())) &&
            SUCCEEDED(wic->CreateBitmapFromMemory(d.Width, d.Height, GUID_WICPixelFormat32bppBGRA, m.RowPitch,
                                                  m.RowPitch * d.Height, static_cast<BYTE*>(m.pData), bmp.Put())) &&
            SUCCEEDED(wic->CreateStream(stream.Put())) &&
            SUCCEEDED(stream->InitializeFromFilename(path.c_str(), GENERIC_WRITE)) &&
            SUCCEEDED(wic->CreateEncoder(GUID_ContainerFormatPng, nullptr, enc.Put())) &&
            SUCCEEDED(enc->Initialize(stream.Get(), WICBitmapEncoderNoCache)) &&
            SUCCEEDED(enc->CreateNewFrame(frame.Put(), nullptr)) && SUCCEEDED(frame->Initialize(nullptr)) &&
            SUCCEEDED(frame->WriteSource(bmp.Get(), nullptr)) && SUCCEEDED(frame->Commit()) &&
            SUCCEEDED(enc->Commit());
        ctx_->Unmap(staging.Get(), 0);
        return ok;
    }

    // ---- Input --------------------------------------------------------------------------
    bool Key(WPARAM key) {
        if (key >= '1' && key < '1' + kWatchSceneCount) {
            scene_ = static_cast<WatchScene>(key - '1');
            return true;
        }
        if (watch::Scene* s = Extra(); s != nullptr) {
            if (key == VK_SPACE) {
                paused_ = !paused_;
            } else if (key == 'O' && s->AcceptsFiles()) {
                ChoosePicture();
            } else if (key == 'R') {
                s->Reset();
            } else {
                s->Key(key);
            }
            return true;
        }
        switch (key) {
        case '1':
            scene_ = WatchScene::Galaxy;
            return true;
        case '2':
            scene_ = WatchScene::Neural;
            return true;
        case VK_SPACE:
            paused_ = !paused_;
            return true;
        case 'R':
            if (scene_ == WatchScene::Galaxy) {
                ResetGalaxy();
            } else {
                netTime_ = 0;
            }
            return true;
        case VK_OEM_PLUS:
        case VK_ADD:
            if (scene_ == WatchScene::Galaxy && bodies_ < kMaxBodies) {
                bodies_ *= 2;
                ResetGalaxy();
            }
            return true;
        case VK_OEM_MINUS:
        case VK_SUBTRACT:
            if (scene_ == WatchScene::Galaxy && bodies_ > kMinBodies) {
                bodies_ /= 2;
                ResetGalaxy();
            }
            return true;
        case 'P':
            palette_ = (palette_ + 1) % scenes::PaletteCount();
            return true;
        case 'N':
            if (scene_ == WatchScene::Neural && net_) {
                ++netSeed_;
                net_->SetNetwork(Network());
            }
            return true;
        default:
            return false;
        }
    }
    void MouseDown(int x, int y, bool right) {
        const float dx = static_cast<float>(x) / Scale();
        const float dy = static_cast<float>(y) / Scale();
        for (const Pill& p : pills_) {
            if (dx >= p.rect.left && dx <= p.rect.right && dy >= p.rect.top && dy <= p.rect.bottom) {
                scene_ = p.scene;
                return;
            }
        }
        if (watch::Scene* s = Extra(); s != nullptr) {
            s->MouseDown(static_cast<float>(x), static_cast<float>(y), right);
            return;
        }
        if (right) {
            return;
        }
        dragging_ = true;
        dragX_ = x;
        dragY_ = y;
    }
    void MouseMove(int x, int y) {
        if (watch::Scene* s = Extra(); s != nullptr) {
            s->MouseMove(static_cast<float>(x), static_cast<float>(y));
            return;
        }
        if (!dragging_) {
            return;
        }
        yaw_ -= static_cast<float>(x - dragX_) * 0.005f;
        pitch_ = std::clamp(pitch_ + static_cast<float>(y - dragY_) * 0.005f, -1.45f, 1.45f);
        dragX_ = x;
        dragY_ = y;
    }
    void MouseUp() {
        dragging_ = false;
        if (watch::Scene* s = Extra(); s != nullptr) {
            s->MouseUp();
        }
    }
    void Wheel(int delta) {
        if (watch::Scene* s = Extra(); s != nullptr) {
            s->Wheel(delta);
            return;
        }
        distance_ = std::clamp(distance_ * (delta > 0 ? 0.9f : 1.1f), 1.5f, 12.0f);
    }

private:
    float Scale() const { return wnd_ != nullptr ? static_cast<float>(GetDpiForWindow(wnd_)) / 96.0f : 1.0f; }

    ComPtr<ID3DBlob> Compile(const char* src, const char* entry, const char* target, std::string& why) {
        ComPtr<ID3DBlob> code, errors;
        if (FAILED(compile_(src, std::strlen(src), "watch", nullptr, nullptr, entry, target,
                            D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, code.Put(), errors.Put()))) {
            why = std::string("Shader ") + entry + " failed to compile";
            if (errors) {
                why += ": " + std::string(static_cast<const char*>(errors->GetBufferPointer()),
                                          errors->GetBufferSize());
            }
            code.Reset();
        }
        return code;
    }

    bool Shaders(std::string& why) {
        const ComPtr<ID3DBlob> cs = Compile(kGalaxyCS, "main", "cs_5_0", why);
        const ComPtr<ID3DBlob> pvs = Compile(kParticleShader, "vsmain", "vs_5_0", why);
        const ComPtr<ID3DBlob> pps = Compile(kParticleShader, "psmain", "ps_5_0", why);
        const ComPtr<ID3DBlob> fvs = Compile(kScreenShader, "vsfull", "vs_5_0", why);
        const ComPtr<ID3DBlob> tps = Compile(kScreenShader, "pstonemap", "ps_5_0", why);
        const ComPtr<ID3DBlob> nps = Compile(kScreenShader, "psneural", "ps_5_0", why);
        if (!cs || !pvs || !pps || !fvs || !tps || !nps ||
            FAILED(dev_->CreateComputeShader(cs->GetBufferPointer(), cs->GetBufferSize(), nullptr, galaxyCs_.Put())) ||
            FAILED(dev_->CreateVertexShader(pvs->GetBufferPointer(), pvs->GetBufferSize(), nullptr, particleVs_.Put())) ||
            FAILED(dev_->CreatePixelShader(pps->GetBufferPointer(), pps->GetBufferSize(), nullptr, particlePs_.Put())) ||
            FAILED(dev_->CreateVertexShader(fvs->GetBufferPointer(), fvs->GetBufferSize(), nullptr, fullVs_.Put())) ||
            FAILED(dev_->CreatePixelShader(tps->GetBufferPointer(), tps->GetBufferSize(), nullptr, tonemapPs_.Put())) ||
            FAILED(dev_->CreatePixelShader(nps->GetBufferPointer(), nps->GetBufferSize(), nullptr, neuralPs_.Put()))) {
            if (why.empty()) {
                why = "Shader creation failed";
            }
            return false;
        }
        D3D11_BLEND_DESC bd{};
        bd.RenderTarget[0].BlendEnable = TRUE;
        bd.RenderTarget[0].SrcBlend = D3D11_BLEND_ONE;
        bd.RenderTarget[0].DestBlend = D3D11_BLEND_ONE;
        bd.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
        bd.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE;
        bd.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_ONE;
        bd.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
        bd.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
        D3D11_RASTERIZER_DESC rd{};
        rd.FillMode = D3D11_FILL_SOLID;
        rd.CullMode = D3D11_CULL_NONE;
        rd.DepthClipEnable = TRUE;
        D3D11_SAMPLER_DESC sd{};
        sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
        sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
        sd.MaxLOD = D3D11_FLOAT32_MAX;
        return SUCCEEDED(dev_->CreateBlendState(&bd, additive_.Put())) &&
               SUCCEEDED(dev_->CreateRasterizerState(&rd, raster_.Put())) &&
               SUCCEEDED(dev_->CreateSamplerState(&sd, sampler_.Put())) && Constant(galaxyCb_, 16) &&
               Constant(particleCb_, 112) && Constant(screenCb_, 80);
    }

    bool Constant(ComPtr<ID3D11Buffer>& b, UINT size) {
        D3D11_BUFFER_DESC d{};
        d.ByteWidth = size;
        d.Usage = D3D11_USAGE_DEFAULT;
        d.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        return SUCCEEDED(dev_->CreateBuffer(&d, nullptr, b.Put()));
    }

    // Swap chain (window) or offscreen texture, plus the HDR target and the HUD target.
    bool Targets(std::string& why) {
        if (wnd_ != nullptr && !swap_) {
            ComPtr<IDXGIFactory2> factory;
            if (FAILED(adapter_.adapter->GetParent(IID_IDXGIFactory2, factory.PutVoid()))) {
                why = "DXGI 1.2 is required";
                return false;
            }
            DXGI_SWAP_CHAIN_DESC1 sd{};
            sd.Width = w_;
            sd.Height = h_;
            sd.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
            sd.SampleDesc.Count = 1;
            sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
            sd.BufferCount = 2;
            sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
            if (FAILED(factory->CreateSwapChainForHwnd(dev_.Get(), wnd_, &sd, nullptr, nullptr, swap_.Put()))) {
                sd.SwapEffect = DXGI_SWAP_EFFECT_DISCARD;
                sd.BufferCount = 1;
                if (FAILED(factory->CreateSwapChainForHwnd(dev_.Get(), wnd_, &sd, nullptr, nullptr, swap_.Put()))) {
                    why = "Could not create the swap chain";
                    return false;
                }
            }
            factory->MakeWindowAssociation(wnd_, DXGI_MWA_NO_ALT_ENTER);
        }
        if (swap_) {
            if (FAILED(swap_->GetBuffer(0, IID_ID3D11Texture2D, back_.PutVoid()))) {
                why = "Swap chain buffer unavailable";
                return false;
            }
        } else {
            D3D11_TEXTURE2D_DESC td{};
            td.Width = w_;
            td.Height = h_;
            td.MipLevels = 1;
            td.ArraySize = 1;
            td.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
            td.SampleDesc.Count = 1;
            td.Usage = D3D11_USAGE_DEFAULT;
            td.BindFlags = D3D11_BIND_RENDER_TARGET;
            if (FAILED(dev_->CreateTexture2D(&td, nullptr, back_.Put()))) {
                why = "Offscreen target failed";
                return false;
            }
        }
        D3D11_TEXTURE2D_DESC hd{};
        hd.Width = w_;
        hd.Height = h_;
        hd.MipLevels = 1;
        hd.ArraySize = 1;
        hd.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        hd.SampleDesc.Count = 1;
        hd.Usage = D3D11_USAGE_DEFAULT;
        hd.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
        ComPtr<IDXGISurface> surface = back_.As<IDXGISurface>(IID_IDXGISurface);
        const float dpi = 96.0f * Scale();
        const D2D1_RENDER_TARGET_PROPERTIES props = D2D1::RenderTargetProperties(
            D2D1_RENDER_TARGET_TYPE_DEFAULT,
            D2D1::PixelFormat(DXGI_FORMAT_B8G8R8A8_UNORM, D2D1_ALPHA_MODE_PREMULTIPLIED), dpi, dpi);
        if (FAILED(dev_->CreateRenderTargetView(back_.Get(), nullptr, backRtv_.Put())) ||
            FAILED(dev_->CreateTexture2D(&hd, nullptr, hdr_.Put())) ||
            FAILED(dev_->CreateRenderTargetView(hdr_.Get(), nullptr, hdrRtv_.Put())) ||
            FAILED(dev_->CreateShaderResourceView(hdr_.Get(), nullptr, hdrSrv_.Put())) || !surface ||
            FAILED(d2d_->CreateDxgiSurfaceRenderTarget(surface.Get(), &props, hud_.Put()))) {
            why = "Render targets failed";
            return false;
        }
        hud_->SetTextAntialiasMode(D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE);
        hud_->CreateSolidColorBrush(D2D1::ColorF(0xFFFFFF), brush_.Put());
        return true;
    }

    // ---- Galaxy -------------------------------------------------------------------------
    bool ResetGalaxy() {
        const scenes::GalaxyState s = scenes::MakeGalaxyPair(galaxySeed_, bodies_);
        bodies_ = static_cast<unsigned>(s.pos.size());
        const auto buffer = [&](const void* init, ComPtr<ID3D11Buffer>& b, ComPtr<ID3D11ShaderResourceView>& srv,
                                ComPtr<ID3D11UnorderedAccessView>& uav) {
            D3D11_BUFFER_DESC d{};
            d.ByteWidth = bodies_ * 16;
            d.Usage = D3D11_USAGE_DEFAULT;
            d.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
            d.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
            d.StructureByteStride = 16;
            D3D11_SUBRESOURCE_DATA sd{init, 0, 0};
            b.Reset();
            srv.Reset();
            uav.Reset();
            return SUCCEEDED(dev_->CreateBuffer(&d, &sd, b.Put())) &&
                   SUCCEEDED(dev_->CreateShaderResourceView(b.Get(), nullptr, srv.Put())) &&
                   SUCCEEDED(dev_->CreateUnorderedAccessView(b.Get(), nullptr, uav.Put()));
        };
        ctx_->ClearState();
        simTime_ = 0;
        stepCarry_ = 0;
        cur_ = 0;
        return buffer(s.pos.data(), pos_[0], posSrv_[0], posUav_[0]) &&
               buffer(s.pos.data(), pos_[1], posSrv_[1], posUav_[1]) &&
               buffer(s.vel.data(), vel_, velSrv_, velUav_);
    }

    void StepGalaxy(int steps) {
        struct {
            UINT n;
            float eps2, dt, pad;
        } c{bodies_, scenes::kGalaxySoftening2, scenes::kGalaxyStep, 0.0f};
        ctx_->UpdateSubresource(galaxyCb_.Get(), 0, nullptr, &c, 0, 0);
        BeginTimer();
        ctx_->CSSetShader(galaxyCs_.Get(), nullptr, 0);
        ID3D11Buffer* cbs[] = {galaxyCb_.Get()};
        ctx_->CSSetConstantBuffers(0, 1, cbs);
        for (int i = 0; i < steps; ++i) {
            ID3D11ShaderResourceView* srvs[] = {posSrv_[cur_].Get()};
            ID3D11UnorderedAccessView* uavs[] = {posUav_[1 - cur_].Get(), velUav_.Get()};
            ctx_->CSSetShaderResources(0, 1, srvs);
            ctx_->CSSetUnorderedAccessViews(0, 2, uavs, nullptr);
            ctx_->Dispatch(bodies_ / 256, 1, 1);
            ID3D11ShaderResourceView* nullSrv[] = {nullptr};
            ID3D11UnorderedAccessView* nullUav[] = {nullptr, nullptr};
            ctx_->CSSetShaderResources(0, 1, nullSrv);
            ctx_->CSSetUnorderedAccessViews(0, 2, nullUav, nullptr);
            cur_ = 1 - cur_;
            simTime_ += scenes::kGalaxyStep;
        }
        EndTimer(static_cast<double>(bodies_) * bodies_ * steps, steps);
    }

    void Viewport() {
        D3D11_VIEWPORT vp{0, 0, static_cast<float>(w_), static_cast<float>(h_), 0, 1};
        ctx_->RSSetViewports(1, &vp);
        ctx_->RSSetState(raster_.Get());
    }

    void DrawGalaxy() {
        const Vec3 eye{distance_ * std::sin(yaw_) * std::cos(pitch_), distance_ * std::sin(pitch_),
                       distance_ * std::cos(yaw_) * std::cos(pitch_)};
        Vec3 right{}, up{};
        const Mat4 view = LookAt(eye, {0, 0, 0}, {0, 1, 0}, right, up);
        const Mat4 proj = Perspective(0.785398f, static_cast<float>(w_) / static_cast<float>(h_), 0.05f, 100.0f);
        struct {
            Mat4 viewProj;
            float right[4];
            float up[4];
            float size, bright, pad[2];
        } c{Mul(proj, view), {right.x, right.y, right.z, 0}, {up.x, up.y, up.z, 0}, 0.011f,
            static_cast<float>(0.55 * std::sqrt(static_cast<double>(kDefaultBodies) / bodies_)), {0, 0}};
        ctx_->UpdateSubresource(particleCb_.Get(), 0, nullptr, &c, 0, 0);

        const float black[4] = {0, 0, 0, 0};
        ctx_->ClearRenderTargetView(hdrRtv_.Get(), black);
        ID3D11RenderTargetView* rtvs[] = {hdrRtv_.Get()};
        ctx_->OMSetRenderTargets(1, rtvs, nullptr);
        ctx_->OMSetBlendState(additive_.Get(), nullptr, 0xFFFFFFFF);
        Viewport();
        ctx_->IASetInputLayout(nullptr);
        ctx_->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx_->VSSetShader(particleVs_.Get(), nullptr, 0);
        ctx_->PSSetShader(particlePs_.Get(), nullptr, 0);
        ID3D11Buffer* cbs[] = {particleCb_.Get()};
        ctx_->VSSetConstantBuffers(0, 1, cbs);
        ID3D11ShaderResourceView* srvs[] = {posSrv_[cur_].Get(), velSrv_.Get()};
        ctx_->VSSetShaderResources(0, 2, srvs);
        ctx_->Draw(bodies_ * 6, 0);
        ID3D11ShaderResourceView* nullSrv[] = {nullptr, nullptr};
        ctx_->VSSetShaderResources(0, 2, nullSrv);

        // Tone map to the screen.
        ScreenConstants(1.0f);
        ID3D11RenderTargetView* back[] = {backRtv_.Get()};
        ctx_->OMSetRenderTargets(1, back, nullptr);
        ctx_->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFF);
        ctx_->VSSetShader(fullVs_.Get(), nullptr, 0);
        ctx_->PSSetShader(tonemapPs_.Get(), nullptr, 0);
        ID3D11ShaderResourceView* hdr[] = {hdrSrv_.Get()};
        ID3D11SamplerState* smp[] = {sampler_.Get()};
        ID3D11Buffer* scb[] = {screenCb_.Get()};
        ctx_->PSSetShaderResources(0, 1, hdr);
        ctx_->PSSetSamplers(0, 1, smp);
        ctx_->PSSetConstantBuffers(0, 1, scb);
        ctx_->Draw(3, 0);
        ctx_->PSSetShaderResources(0, 1, nullSrv);
    }

    void ScreenConstants(float exposure) {
        const scenes::Palette& p = scenes::PaletteAt(palette_);
        const float imageAspect = static_cast<float>(netW_) / static_cast<float>(netH_);
        const float aspect = static_cast<float>(w_) / static_cast<float>(h_);
        struct {
            float a[4], b[4], c[4], d[4];
            float time, exposure, uvScale[2];
        } c{{p.a[0], p.a[1], p.a[2], 0},
            {p.b[0], p.b[1], p.b[2], 0},
            {p.c[0], p.c[1], p.c[2], 0},
            {p.d[0], p.d[1], p.d[2], 0},
            static_cast<float>(netTime_),
            exposure,
            {aspect > imageAspect ? 1.0f : aspect / imageAspect, aspect > imageAspect ? imageAspect / aspect : 1.0f}};
        ctx_->UpdateSubresource(screenCb_.Get(), 0, nullptr, &c, 0, 0);
    }

    // ---- Neural art ---------------------------------------------------------------------
    const scenes::Cppn& Network() {
        if (cppn_.weights.empty() || cppnSeed_ != netSeed_) {
            cppn_ = scenes::MakeCppn(netSeed_);
            cppnSeed_ = netSeed_;
        }
        return cppn_;
    }

    bool DrawNeural(double dt) {
        if (!net_ && !netFailed_) {
            netW_ = software_ ? 480 : 960;
            netH_ = software_ ? 270 : 540;
            auto net = std::make_unique<NeuralNet>();
            std::string why;
            if (net->Init(adapter_.adapter.Get(), netW_, netH_, why) && net->SetNetwork(Network())) {
                net_ = std::move(net);
                D3D11_TEXTURE2D_DESC td{};
                td.Width = netW_;
                td.Height = netH_;
                td.MipLevels = 1;
                td.ArraySize = 1;
                td.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
                td.SampleDesc.Count = 1;
                td.Usage = D3D11_USAGE_DEFAULT;
                td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
                if (FAILED(dev_->CreateTexture2D(&td, nullptr, field_.Put())) ||
                    FAILED(dev_->CreateShaderResourceView(field_.Get(), nullptr, fieldSrv_.Put()))) {
                    netFailed_ = true;
                    netError_ = "Texture creation failed";
                }
            } else {
                netFailed_ = true;
                netError_ = why.empty() ? "DirectML setup failed" : why;
            }
        }
        const float black[4] = {0.02f, 0.02f, 0.03f, 1};
        ctx_->ClearRenderTargetView(backRtv_.Get(), black);
        if (netFailed_) {
            return true; // the HUD shows the reason
        }
        netTime_ += dt * 1.2;
        double gpu = 0;
        if (!net_->Run(scenes::CppnBias(Network(), netTime_), field16_, gpu)) {
            error_ = "The neural network failed on the GPU.";
            return false;
        }
        if (gpu > 0) {
            computeMs_ = computeMs_ <= 0 ? gpu * 1000 : computeMs_ * 0.9 + gpu * 100;
            work_ = scenes::CppnFlopsPerFrame(netW_, netH_) / gpu;
        }
        ctx_->UpdateSubresource(field_.Get(), 0, nullptr, field16_.data(), netW_ * 8, 0);
        ScreenConstants(1.0f);
        ID3D11RenderTargetView* back[] = {backRtv_.Get()};
        ctx_->OMSetRenderTargets(1, back, nullptr);
        ctx_->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFF);
        Viewport();
        ctx_->IASetInputLayout(nullptr);
        ctx_->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx_->VSSetShader(fullVs_.Get(), nullptr, 0);
        ctx_->PSSetShader(neuralPs_.Get(), nullptr, 0);
        ID3D11ShaderResourceView* srv[] = {fieldSrv_.Get()};
        ID3D11SamplerState* smp[] = {sampler_.Get()};
        ID3D11Buffer* scb[] = {screenCb_.Get()};
        ctx_->PSSetShaderResources(0, 1, srv);
        ctx_->PSSetSamplers(0, 1, smp);
        ctx_->PSSetConstantBuffers(0, 1, scb);
        ctx_->Draw(3, 0);
        ID3D11ShaderResourceView* nullSrv[] = {nullptr};
        ctx_->PSSetShaderResources(0, 1, nullSrv);
        return true;
    }

    // ---- GPU timing of the galaxy compute (read back a few frames later) ----------------
    struct Timer {
        ComPtr<ID3D11Query> disjoint, t0, t1;
        double interactions = 0;
        int steps = 1;
        bool pending = false;
    };

    void BeginTimer() {
        CollectTimers(false);
        Timer& t = timers_[timerSlot_];
        if (t.pending) {
            return; // all slots busy: skip timing this frame
        }
        D3D11_QUERY_DESC qd{D3D11_QUERY_TIMESTAMP_DISJOINT, 0};
        if (!t.disjoint) {
            dev_->CreateQuery(&qd, t.disjoint.Put());
            qd.Query = D3D11_QUERY_TIMESTAMP;
            dev_->CreateQuery(&qd, t.t0.Put());
            dev_->CreateQuery(&qd, t.t1.Put());
        }
        if (t.disjoint && t.t0 && t.t1) {
            ctx_->Begin(t.disjoint.Get());
            ctx_->End(t.t0.Get());
            timing_ = true;
        }
    }

    void EndTimer(double interactions, int steps) {
        if (!timing_) {
            return;
        }
        timing_ = false;
        Timer& t = timers_[timerSlot_];
        ctx_->End(t.t1.Get());
        ctx_->End(t.disjoint.Get());
        t.interactions = interactions;
        t.steps = std::max(steps, 1);
        t.pending = true;
        timerSlot_ = (timerSlot_ + 1) % static_cast<int>(std::size(timers_));
        if (sync_) {
            CollectTimers(true);
        }
    }

    void CollectTimers(bool wait) {
        for (Timer& t : timers_) {
            if (!t.pending) {
                continue;
            }
            D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj{};
            UINT64 a = 0, b = 0;
            const UINT flags = wait ? 0 : D3D11_ASYNC_GETDATA_DONOTFLUSH;
            const auto start = std::chrono::steady_clock::now();
            while (ctx_->GetData(t.disjoint.Get(), &dj, sizeof dj, flags) != S_OK) {
                if (!wait || std::chrono::steady_clock::now() - start > std::chrono::seconds(30)) {
                    break;
                }
                std::this_thread::yield();
            }
            if (ctx_->GetData(t.disjoint.Get(), &dj, sizeof dj, flags) != S_OK ||
                ctx_->GetData(t.t0.Get(), &a, sizeof a, flags) != S_OK ||
                ctx_->GetData(t.t1.Get(), &b, sizeof b, flags) != S_OK) {
                continue;
            }
            t.pending = false;
            if (!dj.Disjoint && dj.Frequency != 0 && b > a) {
                const double s = static_cast<double>(b - a) / static_cast<double>(dj.Frequency);
                const double perStep = s * 1000 / t.steps;
                computeMs_ = computeMs_ <= 0 ? perStep : computeMs_ * 0.9 + perStep * 0.1;
                const double rate = t.interactions / s;
                work_ = work_ <= 0 ? rate : work_ * 0.9 + rate * 0.1;
            }
        }
    }

    void WaitIdle() {
        D3D11_QUERY_DESC qd{D3D11_QUERY_EVENT, 0};
        ComPtr<ID3D11Query> q;
        if (SUCCEEDED(dev_->CreateQuery(&qd, q.Put()))) {
            ctx_->End(q.Get());
            ctx_->Flush();
            BOOL done = FALSE;
            const auto start = std::chrono::steady_clock::now();
            while (ctx_->GetData(q.Get(), &done, sizeof done, 0) != S_OK &&
                   std::chrono::steady_clock::now() - start < std::chrono::seconds(60)) {
                std::this_thread::yield();
            }
        }
    }

    // ---- NVML (clocks, power, temperature), twice a second ------------------------------
    void ReadNvml() {
        const auto now = std::chrono::steady_clock::now();
        if (now - lastNvml_ < std::chrono::milliseconds(500)) {
            return;
        }
        lastNvml_ = now;
        NvmlLive live;
        haveLive_ = Nvml::Instance().ReadLive(adapter_, live) && live.graphicsClock > 0;
        if (haveLive_) {
            live_ = live;
        }
    }

    // ---- HUD ---------------------------------------------------------------------------
    void Text(const std::string& s, IDWriteTextFormat* f, D2D1_RECT_F r, D2D1_COLOR_F c) {
        const std::wstring w = Widen(s);
        brush_->SetColor(c);
        hud_->DrawTextW(w.c_str(), static_cast<UINT32>(w.size()), f, r, brush_.Get());
    }
    void Round(D2D1_RECT_F r, float radius, D2D1_COLOR_F c, bool fill) {
        brush_->SetColor(c);
        const D2D1_ROUNDED_RECT rr{r, radius, radius};
        if (fill) {
            hud_->FillRoundedRectangle(rr, brush_.Get());
        } else {
            hud_->DrawRoundedRectangle(rr, brush_.Get(), 1.0f);
        }
    }

    void DrawHud() {
        const D2D1_COLOR_F white{0.91f, 0.93f, 0.95f, 1};
        const D2D1_COLOR_F muted{0.62f, 0.66f, 0.73f, 1};
        const D2D1_COLOR_F accent{0.61f, 0.88f, 0.36f, 1};
        const D2D1_COLOR_F amber{0.96f, 0.71f, 0.27f, 1};
        const D2D1_COLOR_F panel{0.03f, 0.04f, 0.06f, 0.72f};
        const bool galaxy = scene_ == WatchScene::Galaxy;
        const float scale = Scale();
        const float wDip = static_cast<float>(w_) / scale;
        const float hDip = static_cast<float>(h_) / scale;
        watch::Scene* extra = Extra();

        std::vector<std::pair<std::string, D2D1_COLOR_F>> lines;
        std::string title, subtitle, keys;
        char buf[200];
        const auto perfLine = [&](double ms, const char* per) {
            if (fps_ > 0) {
                std::snprintf(buf, sizeof buf, "%.0f FPS   \xC2\xB7   GPU %.2f ms per %s", fps_, ms, per);
            } else {
                std::snprintf(buf, sizeof buf, "GPU %.2f ms per %s", ms, per);
            }
            return std::string(buf);
        };
        if (galaxy || scene_ == WatchScene::Neural) {
            std::string perf = perfLine(computeMs_, galaxy ? "step" : "frame");
            std::string work, what;
            if (galaxy) {
                std::string v, u;
                FormatFlopsLocal(work_ * 20.0, v, u);
                std::snprintf(buf, sizeof buf, "%s bodies   \xC2\xB7   %.1f G interactions/s   \xC2\xB7   %s %s",
                              WithThousands(bodies_).c_str(), work_ / 1e9, v.c_str(), u.c_str());
                work = buf;
                std::snprintf(buf, sizeof buf, "Simulated time %.1f of %.0f   \xC2\xB7   same gravity kernel as the benchmark",
                              simTime_, static_cast<double>(scenes::kGalaxyRestartTime));
                what = buf;
            } else if (netFailed_) {
                perf = "Neural network unavailable: " + netError_;
            } else {
                std::string v, u;
                FormatFlopsLocal(work_, v, u);
                std::snprintf(buf, sizeof buf, "%u\xC3\x97%u px   \xC2\xB7   %.0f GFLOP per frame   \xC2\xB7   %s %s FP16",
                              netW_, netH_, scenes::CppnFlopsPerFrame(netW_, netH_) / 1e9, v.c_str(), u.c_str());
                work = buf;
                what = std::string("8 layers \xC3\x97 128 (tanh) \xC2\xB7 DirectML ") +
                       (net_ ? net_->Version() : std::string()) + "   \xC2\xB7   palette " +
                       scenes::PaletteAt(palette_).name + ", network #" + std::to_string(netSeed_ - kNetSeed + 1);
            }
            lines.emplace_back(perf, netFailed_ && !galaxy ? amber : white);
            if (!work.empty()) {
                lines.emplace_back(work, accent);
            }
            if (!what.empty()) {
                lines.emplace_back(what, muted);
            }
            title = galaxy ? "Galaxy collision" : "Neural art";
            subtitle = galaxy ? "N-body physics \xC2\xB7 Direct3D 11 compute" : "A neural network paints every pixel";
            keys = galaxy ? "+ / \xE2\x88\x92  bodies     drag  rotate     wheel  zoom     Space  pause     R  restart"
                          : "P  palette     N  new network     Space  pause     R  restart";
        } else {
            watch::Hud h;
            if (extra != nullptr) {
                extra->Describe(h);
            } else {
                h.title = scene_ == WatchScene::Learn ? "AI learns to draw"
                          : scene_ == WatchScene::Water ? "Water"
                          : scene_ == WatchScene::Sand  ? "Sand"
                          : scene_ == WatchScene::RayTracing ? "Ray tracing"
                          : scene_ == WatchScene::Int8       ? "INT8"
                                                              : "Cloth";
                h.error = ExtraError();
            }
            title = h.title;
            subtitle = h.subtitle;
            keys = h.keys;
            if (!h.error.empty()) {
                lines.emplace_back(h.error, amber);
            } else {
                lines.emplace_back(perfLine(h.gpuMs, h.per), white);
                if (!h.work.empty()) {
                    lines.emplace_back(h.work, accent);
                }
                if (!h.detail.empty()) {
                    lines.emplace_back(h.detail, muted);
                }
            }
        }
        if (haveLive_) {
            std::snprintf(buf, sizeof buf, "%s MHz   \xC2\xB7   %s   \xC2\xB7   %u \xC2\xB0" "C   \xC2\xB7   %u%% load",
                          WithThousands(live_.graphicsClock).c_str(),
                          live_.hasPower ? (Fixed(live_.powerW, 0, "W")).c_str() : "power n/a", live_.temperature,
                          live_.gpuLoad);
            lines.emplace_back(buf, amber);
        } else {
            lines.emplace_back(adapter_.name, muted);
        }
        if (paused_) {
            lines.emplace_back("Paused (Space to resume)", amber);
        }

        // Scene pills, sized to their labels.
        static const char* const kPillLabels[kWatchSceneCount] = {"1  Galaxy", "2  Neural art", "3  AI learns",
                                                                  "4  Water",  "5  Sand",       "6  Ray tracing",
                                                                  "7  Cloth",  "8  INT8"};
        float pillW[kWatchSceneCount];
        float rowW = 0;
        for (int i = 0; i < kWatchSceneCount; ++i) {
            pillW[i] = TextWidth(kPillLabels[i], fBold_.Get()) + 24.0f;
            rowW += pillW[i] + 6.0f;
        }
        const float x = 16.0f, y = 16.0f, lh = 19.0f;
        const float pw = std::max(560.0f, rowW + 26.0f);
        const float ph = 14.0f + 24.0f + 8.0f + 26.0f + 10.0f + lh * static_cast<float>(lines.size()) + 10.0f;
        hud_->BeginDraw();
        if (extra != nullptr) {
            HudOverlay overlay(hud_.Get(), brush_.Get(), fSmall_.Get(), wDip, hDip);
            extra->Decorate(overlay);
        }
        Round({x, y, x + pw, y + ph}, 12.0f, panel, true);
        Round({x, y, x + pw, y + ph}, 12.0f, {1, 1, 1, 0.10f}, false);
        Text(title, fTitle_.Get(), {x + 16, y + 12, x + pw - 16, y + 40}, white);
        Text(subtitle, fSmall_.Get(), {x + 26 + TextWidth(title, fTitle_.Get()), y + 18, x + pw - 16, y + 36}, muted);
        pills_.clear();
        float px = x + 16;
        const float py = y + 46;
        for (int i = 0; i < kWatchSceneCount; ++i) {
            const auto s = static_cast<WatchScene>(i);
            const D2D1_RECT_F r{px, py, px + pillW[i], py + 24};
            const bool on = s == scene_;
            Round(r, 12.0f, on ? white : D2D1_COLOR_F{1, 1, 1, 0.06f}, true);
            if (!on) {
                Round(r, 12.0f, {1, 1, 1, 0.18f}, false);
            }
            Text(kPillLabels[i], fBold_.Get(), {r.left, r.top + 4, r.right, r.bottom},
                 on ? D2D1_COLOR_F{0.05f, 0.06f, 0.08f, 1} : white);
            pills_.push_back({r, s});
            px += pillW[i] + 6.0f;
        }
        float ly = py + 26 + 10;
        for (const auto& [line, c] : lines) {
            Text(line, fBody_.Get(), {x + 16, ly, x + pw - 12, ly + lh}, c);
            ly += lh;
        }
        // Key help along the bottom.
        const std::string help = "1 \xE2\x80\x93 8  scene     " + keys + "     F11  full screen     Esc  close";
        const float helpW = std::min(wDip - 16, x + TextWidth(help, fSmall_.Get()) + 30.0f);
        Round({x, hDip - 40, helpW, hDip - 14}, 10.0f, panel, true);
        Text(help, fSmall_.Get(), {x + 14, hDip - 35, wDip - 16, hDip - 16}, muted);
        Text("ShaderScope \xC2\xB7 Socor Taytay IT", fSmall_.Get(), {wDip - 220, y + 4, wDip - 12, y + 22},
             {1, 1, 1, 0.35f});
        hud_->EndDraw();
    }

    float TextWidth(const std::string& s, IDWriteTextFormat* f) {
        const std::wstring w = Widen(s);
        ComPtr<IDWriteTextLayout> layout;
        DWRITE_TEXT_METRICS m{};
        if (FAILED(dwrite_->CreateTextLayout(w.c_str(), static_cast<UINT32>(w.size()), f, 4000.0f, 100.0f,
                                             layout.Put())) ||
            FAILED(layout->GetMetrics(&m))) {
            return static_cast<float>(s.size()) * 7.0f;
        }
        return m.widthIncludingTrailingWhitespace;
    }

    static void FormatFlopsLocal(double fps, std::string& value, std::string& unit) {
        char buf[32];
        if (fps >= 1e12) {
            std::snprintf(buf, sizeof buf, "%.2f", fps / 1e12);
            unit = "TFLOPS";
        } else {
            std::snprintf(buf, sizeof buf, "%.1f", fps / 1e9);
            unit = "GFLOPS";
        }
        value = buf;
    }

    Module compiler_; // first member: destroyed last
    AdapterInfo adapter_;
    HWND wnd_ = nullptr;
    UINT w_ = 0, h_ = 0;
    bool software_ = false;
    D3DCompileFn compile_ = nullptr;
    ComPtr<ID3D11Device> dev_;
    ComPtr<ID3D11DeviceContext> ctx_;
    ComPtr<IDXGISwapChain1> swap_;
    ComPtr<ID3D11Texture2D> back_, hdr_;
    ComPtr<ID3D11RenderTargetView> backRtv_, hdrRtv_;
    ComPtr<ID3D11ShaderResourceView> hdrSrv_;
    ComPtr<ID2D1Factory> d2d_;
    ComPtr<IDWriteFactory> dwrite_;
    ComPtr<IDWriteTextFormat> fTitle_, fBody_, fBold_, fSmall_;
    ComPtr<ID2D1RenderTarget> hud_;
    ComPtr<ID2D1SolidColorBrush> brush_;
    ComPtr<ID3D11ComputeShader> galaxyCs_;
    ComPtr<ID3D11VertexShader> particleVs_, fullVs_;
    ComPtr<ID3D11PixelShader> particlePs_, tonemapPs_, neuralPs_;
    ComPtr<ID3D11BlendState> additive_;
    ComPtr<ID3D11RasterizerState> raster_;
    ComPtr<ID3D11SamplerState> sampler_;
    ComPtr<ID3D11Buffer> galaxyCb_, particleCb_, screenCb_;
    ComPtr<ID3D11Buffer> pos_[2], vel_;
    ComPtr<ID3D11ShaderResourceView> posSrv_[2], velSrv_;
    ComPtr<ID3D11UnorderedAccessView> posUav_[2], velUav_;
    ComPtr<ID3D11Texture2D> field_;
    ComPtr<ID3D11ShaderResourceView> fieldSrv_;
    std::unique_ptr<NeuralNet> net_;
    scenes::Cppn cppn_;
    std::uint32_t cppnSeed_ = 0;
    std::vector<std::uint16_t> field16_;
    bool netFailed_ = false;
    std::string netError_;
    unsigned netW_ = 960, netH_ = 540;
    std::uint32_t netSeed_ = kNetSeed;
    double netTime_ = 0;
    int palette_ = 0;
    WatchScene scene_ = WatchScene::Galaxy;
    unsigned bodies_ = kDefaultBodies;
    std::uint32_t galaxySeed_ = kGalaxySeed;
    int cur_ = 0;
    double simTime_ = 0;
    double stepCarry_ = 0;
    float yaw_ = 0.0f, pitch_ = 0.32f, distance_ = 4.6f;
    bool dragging_ = false;
    int dragX_ = 0, dragY_ = 0;
    bool paused_ = false;
    bool sync_ = false;
    Timer timers_[4];
    int timerSlot_ = 0;
    bool timing_ = false;
    double computeMs_ = 0;
    double work_ = 0; // interactions/s (galaxy) or FLOP/s (neural)
    double fps_ = 0;
    std::chrono::steady_clock::time_point lastNvml_{};
    bool haveLive_ = false;
    NvmlLive live_{};
    std::vector<Pill> pills_;
    static constexpr int kExtraScenes = kWatchSceneCount - 2;
    std::unique_ptr<watch::Scene> extra_[kExtraScenes];
    std::string extraError_[kExtraScenes];
    std::string error_;
};

// ---------------------------------------------------------------------------------------
// Window and thread
// ---------------------------------------------------------------------------------------
std::mutex g_lock;
std::thread g_thread;
std::atomic<HWND> g_wnd{nullptr};

struct WindowState {
    Viewer* viewer = nullptr;
    bool fullscreen = false;
    WINDOWPLACEMENT placement{};
};

void ToggleFullscreen(HWND wnd, WindowState& s) {
    const LONG_PTR style = GetWindowLongPtrW(wnd, GWL_STYLE);
    if (!s.fullscreen) {
        MONITORINFO mi{};
        mi.cbSize = sizeof mi;
        s.placement.length = sizeof s.placement;
        if (GetWindowPlacement(wnd, &s.placement) && GetMonitorInfoW(MonitorFromWindow(wnd, MONITOR_DEFAULTTONEAREST), &mi)) {
            SetWindowLongPtrW(wnd, GWL_STYLE, style & ~static_cast<LONG_PTR>(WS_OVERLAPPEDWINDOW));
            SetWindowPos(wnd, HWND_TOP, mi.rcMonitor.left, mi.rcMonitor.top, mi.rcMonitor.right - mi.rcMonitor.left,
                         mi.rcMonitor.bottom - mi.rcMonitor.top, SWP_NOOWNERZORDER | SWP_FRAMECHANGED);
            s.fullscreen = true;
        }
    } else {
        SetWindowLongPtrW(wnd, GWL_STYLE, style | WS_OVERLAPPEDWINDOW);
        SetWindowPlacement(wnd, &s.placement);
        SetWindowPos(wnd, nullptr, 0, 0, 0, 0,
                     SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOOWNERZORDER | SWP_FRAMECHANGED);
        s.fullscreen = false;
    }
}

LRESULT CALLBACK WatchProc(HWND wnd, UINT msg, WPARAM wp, LPARAM lp) {
    auto* s = reinterpret_cast<WindowState*>(GetWindowLongPtrW(wnd, GWLP_USERDATA));
    Viewer* v = s != nullptr ? s->viewer : nullptr;
    switch (msg) {
    case WM_SIZE:
        if (v != nullptr && wp != SIZE_MINIMIZED) {
            v->Resize(LOWORD(lp), HIWORD(lp));
        }
        return 0;
    case WM_KEYDOWN:
        if (wp == VK_ESCAPE) {
            if (s != nullptr && s->fullscreen) {
                ToggleFullscreen(wnd, *s);
            } else {
                DestroyWindow(wnd);
            }
            return 0;
        }
        if (wp == VK_F11 && s != nullptr) {
            ToggleFullscreen(wnd, *s);
            return 0;
        }
        if (v != nullptr) {
            v->Key(wp);
        }
        return 0;
    case WM_DROPFILES: {
        const auto drop = reinterpret_cast<HDROP>(wp);
        wchar_t file[MAX_PATH * 2] = {};
        const UINT n = DragQueryFileW(drop, 0, file, static_cast<UINT>(std::size(file)));
        DragFinish(drop);
        if (v != nullptr && n > 0) {
            v->OpenPicture(file);
        }
        return 0;
    }
    case WM_WATCH_SCENE:
        if (v != nullptr) {
            v->SetScene(static_cast<WatchScene>(wp));
        }
        return 0;
    case WM_LBUTTONDOWN:
    case WM_RBUTTONDOWN:
        SetCapture(wnd);
        if (v != nullptr) {
            v->MouseDown(GET_X_LPARAM(lp), GET_Y_LPARAM(lp), msg == WM_RBUTTONDOWN);
        }
        return 0;
    case WM_MOUSEMOVE:
        if (v != nullptr) {
            v->MouseMove(GET_X_LPARAM(lp), GET_Y_LPARAM(lp));
        }
        return 0;
    case WM_LBUTTONUP:
    case WM_RBUTTONUP:
        ReleaseCapture();
        if (v != nullptr) {
            v->MouseUp();
        }
        return 0;
    case WM_MOUSEWHEEL:
        if (v != nullptr) {
            v->Wheel(GET_WHEEL_DELTA_WPARAM(wp));
        }
        return 0;
    case WM_DESTROY:
        PostQuitMessage(0);
        return 0;
    default:
        return DefWindowProcW(wnd, msg, wp, lp);
    }
}

void WatchThread(AdapterInfo adapter, WatchScene scene) {
    // Single-threaded apartment: the Open dialog and drag and drop need it.
    CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    const HINSTANCE inst = GetModuleHandleW(nullptr);
    WNDCLASSEXW wc{};
    wc.cbSize = sizeof wc;
    wc.lpfnWndProc = WatchProc;
    wc.hInstance = inst;
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.hIcon = LoadIconW(inst, MAKEINTRESOURCEW(1));
    wc.lpszClassName = L"ShaderScopeWatch";
    RegisterClassExW(&wc);
    const UINT dpi = GetDpiForSystem();
    RECT r{0, 0, MulDiv(1280, static_cast<int>(dpi), 96), MulDiv(720, static_cast<int>(dpi), 96)};
    AdjustWindowRectExForDpi(&r, WS_OVERLAPPEDWINDOW, FALSE, 0, dpi);
    const std::wstring title = L"ShaderScope Watch \x2014 " + Widen(adapter.name);
    HWND wnd = CreateWindowExW(0, wc.lpszClassName, title.c_str(), WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT,
                               r.right - r.left, r.bottom - r.top, nullptr, nullptr, inst, nullptr);
    if (wnd == nullptr) {
        CoUninitialize();
        return;
    }
    {
        // Keep the window inside the work area on small screens (e.g. 1366 x 768).
        RECT wr{};
        GetWindowRect(wnd, &wr);
        MONITORINFO mi{};
        mi.cbSize = sizeof mi;
        if (GetMonitorInfoW(MonitorFromRect(&wr, MONITOR_DEFAULTTONEAREST), &mi)) {
            const RECT& wa = mi.rcWork;
            const LONG ww = std::min(wr.right - wr.left, wa.right - wa.left);
            const LONG wh = std::min(wr.bottom - wr.top, wa.bottom - wa.top);
            SetWindowPos(wnd, nullptr, wa.left + (wa.right - wa.left - ww) / 2, wa.top + (wa.bottom - wa.top - wh) / 2,
                         ww, wh, SWP_NOZORDER | SWP_NOACTIVATE);
        }
    }
    WindowState state;
    {
        Viewer viewer;
        RECT client{};
        GetClientRect(wnd, &client);
        std::string why;
        if (!viewer.Init(adapter, wnd, static_cast<UINT>(client.right), static_cast<UINT>(client.bottom), why)) {
            DestroyWindow(wnd);
            MessageBoxW(nullptr, Widen("The Watch window could not start: " + why).c_str(), L"ShaderScope",
                        MB_ICONERROR);
            CoUninitialize();
            return;
        }
        viewer.SetScene(scene);
        state.viewer = &viewer;
        SetWindowLongPtrW(wnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(&state));
        g_wnd = wnd;
        DragAcceptFiles(wnd, TRUE); // drop a picture for "AI learns"
        ShowWindow(wnd, SW_SHOWNORMAL);
        SetForegroundWindow(wnd);
        auto last = std::chrono::steady_clock::now();
        bool running = true;
        while (running) {
            MSG msg;
            while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
                if (msg.message == WM_QUIT) {
                    running = false;
                    break;
                }
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            if (!running) {
                break;
            }
            if (IsIconic(wnd)) {
                WaitMessage();
                last = std::chrono::steady_clock::now();
                continue;
            }
            const auto now = std::chrono::steady_clock::now();
            const double dt = std::min(std::chrono::duration<double>(now - last).count(), 0.1);
            last = now;
            if (!viewer.Frame(dt) || !viewer.Present()) {
                const std::wstring msgText = Widen(viewer.Error().empty() ? "Rendering failed." : viewer.Error());
                g_wnd = nullptr;
                SetWindowLongPtrW(wnd, GWLP_USERDATA, 0);
                DestroyWindow(wnd);
                MessageBoxW(nullptr, msgText.c_str(), L"ShaderScope Watch", MB_ICONWARNING);
                break;
            }
        }
        g_wnd = nullptr;
        SetWindowLongPtrW(wnd, GWLP_USERDATA, 0);
        if (IsWindow(wnd)) {
            DestroyWindow(wnd);
        }
    }
    CoUninitialize();
}

} // namespace

void OpenWatch(const AdapterInfo& adapter, WatchScene scene) {
    std::lock_guard<std::mutex> guard(g_lock);
    if (HWND w = g_wnd.load(); w != nullptr) {
        PostMessageW(w, WM_WATCH_SCENE, static_cast<WPARAM>(scene), 0);
        if (IsIconic(w)) {
            ShowWindow(w, SW_RESTORE);
        }
        SetForegroundWindow(w);
        return;
    }
    if (g_thread.joinable()) {
        g_thread.join(); // a previous window was closed by the user
    }
    g_thread = std::thread(WatchThread, adapter, scene);
}

void CloseWatch() {
    std::lock_guard<std::mutex> guard(g_lock);
    if (HWND w = g_wnd.load(); w != nullptr) {
        PostMessageW(w, WM_CLOSE, 0, 0);
    }
    if (g_thread.joinable()) {
        g_thread.join();
    }
}

int WatchVariants(WatchScene scene) { return scene == WatchScene::RayTracing ? scenes::RtPlaceCount() : 1; }

bool CaptureWatch(const AdapterInfo& adapter, WatchScene scene, const std::wstring& pngPath, std::string& why,
                  int variant) {
    Viewer viewer;
    if (!viewer.Init(adapter, nullptr, kCaptureW, kCaptureH, why)) {
        return false;
    }
    viewer.SetSync(true);
    viewer.SetScene(scene);
    if (scene == WatchScene::Galaxy) {
        viewer.Simulate(420); // the galaxies have met and thrown out tidal tails by then
        viewer.Frame(0);
        viewer.Frame(0);
    } else if (scene == WatchScene::Neural) {
        viewer.SetNeuralTime(10.0);
        if (!viewer.Frame(0)) {
            why = viewer.Error();
            return false;
        }
    } else {
        viewer.Frame(0); // creates the scene
        viewer.SetExtraVariant(variant);
        viewer.PrepareExtra();
        viewer.Frame(0);
    }
    if (!viewer.SavePng(pngPath)) {
        why = "Could not save " + Narrow(pngPath.c_str());
        return false;
    }
    if (scene == WatchScene::Neural && !viewer.NetError().empty()) {
        why = viewer.NetError(); // the PNG shows the reason too
        return false;
    }
    if (!viewer.ExtraError().empty()) {
        why = viewer.ExtraError();
        return false;
    }
    return true;
}

} // namespace ss
