// ShaderScope — GPU benchmarks. ISO C++20 + Win32/D3D11/D3D12/DirectML.
//
//  * Tensor / neural: DirectML GEMM (matrix multiply, the core of neural networks) in FP16,
//    which DirectML runs on Tensor cores / matrix engines where the GPU has them, and in
//    FP32 for comparison. Timed with D3D12 timestamp queries.
//  * FP32 compute: a compute shader of independent fused multiply-adds (peak shader math).
//  * Memory bandwidth: a compute shader that streams a 128 MB buffer.
//  * Physics simulation: an all-pairs N-body gravity step with groupshared tiling.
//
// The D3D11 shaders are compiled at run time with d3dcompiler_47.dll (part of Windows).
#include "bench.h"

#include <d3d11.h>
#include <d3d12.h>
#include <d3dcompiler.h>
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
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#include "comptr.h"
#include "format.h"

namespace ss {
namespace {

// DirectML interface IDs (DirectML.h declares them with __declspec(uuid) only).
constexpr IID kIID_IDMLDevice = {0x6dbd6437, 0x96fd, 0x423f, {0xa9, 0x8c, 0xae, 0x5e, 0x7c, 0x2a, 0x57, 0x3f}};
constexpr IID kIID_IDMLOperator = {0x26caae7a, 0x3081, 0x4633, {0x95, 0x81, 0x22, 0x6f, 0xbe, 0x57, 0x69, 0x5d}};
constexpr IID kIID_IDMLCompiledOperator = {0x6b15e56a, 0xbf5c, 0x4902, {0x92, 0xd8, 0xda, 0x3a, 0x65, 0x0a, 0xfe, 0xa4}};
constexpr IID kIID_IDMLOperatorInitializer = {0x427c1113, 0x435c, 0x469c, {0x86, 0x76, 0x4d, 0x5d, 0xd0, 0x72, 0xf8, 0x13}};
constexpr IID kIID_IDMLBindingTable = {0x29c687dc, 0xde74, 0x4e3b, {0xab, 0x00, 0x11, 0x68, 0xf2, 0xfc, 0x3c, 0xfc}};
constexpr IID kIID_IDMLCommandRecorder = {0xe6857a76, 0x2e3e, 0x4fdd, {0xbf, 0xf4, 0x5d, 0x2b, 0xa1, 0x0f, 0xb4, 0x53}};

using DMLCreateDeviceFn = HRESULT(WINAPI*)(ID3D12Device*, DML_CREATE_DEVICE_FLAGS, REFIID, void**);
using D3DCompileFn = HRESULT(WINAPI*)(LPCVOID, SIZE_T, LPCSTR, const D3D_SHADER_MACRO*, ID3DInclude*, LPCSTR,
                                     LPCSTR, UINT, UINT, ID3DBlob**, ID3DBlob**);

constexpr double kTargetSeconds = 0.35;  // measured time per test
constexpr double kMaxSubmission = 0.25;  // keep each GPU submission far below the 2 s TDR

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

BenchResult Failed(const char* id, const char* name, const std::string& why) {
    BenchResult r;
    r.id = id;
    r.name = name;
    r.value = why;
    r.ok = false;
    return r;
}

// ---------------------------------------------------------------------------------------
// D3D12 helpers (DirectML)
// ---------------------------------------------------------------------------------------
struct Gpu12 {
    ComPtr<ID3D12Device> dev;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12Fence> fence;
    ComPtr<ID3D12QueryHeap> queries;
    ComPtr<ID3D12Resource> readback;
    HANDLE event = nullptr;
    UINT64 fenceValue = 0;
    UINT64 tickHz = 0;

    ~Gpu12() {
        if (event != nullptr) {
            CloseHandle(event);
        }
    }

    bool Init(IDXGIAdapter1* adapter) {
        if (FAILED(D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_11_0, IID_ID3D12Device, dev.PutVoid()))) {
            return false;
        }
        D3D12_COMMAND_QUEUE_DESC q{};
        q.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        if (FAILED(dev->CreateCommandQueue(&q, IID_ID3D12CommandQueue, queue.PutVoid())) ||
            FAILED(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_ID3D12CommandAllocator,
                                               alloc.PutVoid())) ||
            FAILED(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr,
                                          IID_ID3D12GraphicsCommandList, list.PutVoid())) ||
            FAILED(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_ID3D12Fence, fence.PutVoid())) ||
            FAILED(queue->GetTimestampFrequency(&tickHz))) {
            return false;
        }
        list->Close();
        event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        D3D12_QUERY_HEAP_DESC qh{};
        qh.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        qh.Count = 2;
        if (FAILED(dev->CreateQueryHeap(&qh, IID_ID3D12QueryHeap, queries.PutVoid()))) {
            return false;
        }
        readback = Buffer(16, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        return event != nullptr && readback;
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
        dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, state, nullptr, IID_ID3D12Resource,
                                     r.PutVoid());
        return r;
    }

    bool Begin() { return SUCCEEDED(alloc->Reset()) && SUCCEEDED(list->Reset(alloc.Get(), nullptr)); }

    bool SubmitAndWait() {
        if (FAILED(list->Close())) {
            return false;
        }
        ID3D12CommandList* lists[] = {list.Get()};
        queue->ExecuteCommandLists(1, lists);
        ++fenceValue;
        queue->Signal(fence.Get(), fenceValue);
        if (fence->GetCompletedValue() < fenceValue) {
            fence->SetEventOnCompletion(fenceValue, event);
            WaitForSingleObject(event, 30000);
        }
        return fence->GetCompletedValue() >= fenceValue && SUCCEEDED(dev->GetDeviceRemovedReason());
    }

    double ReadSeconds() {
        void* p = nullptr;
        D3D12_RANGE range{0, 16};
        if (FAILED(readback->Map(0, &range, &p))) {
            return -1;
        }
        const auto* t = static_cast<const UINT64*>(p);
        const double s = static_cast<double>(t[1] - t[0]) / static_cast<double>(tickHz);
        D3D12_RANGE none{0, 0};
        readback->Unmap(0, &none);
        return s;
    }
};

struct DmlGemm {
    HMODULE module = nullptr;
    DMLCreateDeviceFn create = nullptr;
    std::string version;

    DmlGemm() {
        const std::wstring path = ExeDir() + L"DirectML.dll";
        module = LoadLibraryExW(path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (module == nullptr) {
            module = LoadLibraryExW(L"DirectML.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
            version = "Windows built-in";
        } else {
            version = "1.15.4";
        }
        create = LoadProc<DMLCreateDeviceFn>(module, "DMLCreateDevice");
    }
    ~DmlGemm() {
        if (module != nullptr) {
            FreeLibrary(module);
        }
    }

    // Runs `runs` back-to-back n x n x n GEMMs and returns GPU seconds (or < 0 on failure).
    double Run(Gpu12& g, bool fp16, UINT n, UINT runs) {
        ComPtr<IDMLDevice> dml;
        if (create == nullptr || FAILED(create(g.dev.Get(), DML_CREATE_DEVICE_FLAG_NONE, kIID_IDMLDevice, dml.PutVoid()))) {
            return -1;
        }
        const UINT elem = fp16 ? 2 : 4;
        const UINT sizes[4] = {1, 1, n, n};
        DML_BUFFER_TENSOR_DESC bt{};
        bt.DataType = fp16 ? DML_TENSOR_DATA_TYPE_FLOAT16 : DML_TENSOR_DATA_TYPE_FLOAT32;
        bt.Flags = DML_TENSOR_FLAG_NONE;
        bt.DimensionCount = 4;
        bt.Sizes = sizes;
        bt.TotalTensorSizeInBytes = static_cast<UINT64>(n) * n * elem;
        DML_TENSOR_DESC td{DML_TENSOR_TYPE_BUFFER, &bt};
        DML_GEMM_OPERATOR_DESC gemm{};
        gemm.ATensor = &td;
        gemm.BTensor = &td;
        gemm.CTensor = nullptr;
        gemm.OutputTensor = &td;
        gemm.TransA = DML_MATRIX_TRANSFORM_NONE;
        gemm.TransB = DML_MATRIX_TRANSFORM_NONE;
        gemm.Alpha = 1.0f;
        gemm.Beta = 0.0f;
        DML_OPERATOR_DESC od{DML_OPERATOR_GEMM, &gemm};

        ComPtr<IDMLOperator> op;
        ComPtr<IDMLCompiledOperator> compiled;
        ComPtr<IDMLOperatorInitializer> init;
        const DML_EXECUTION_FLAGS flags = fp16 ? DML_EXECUTION_FLAG_ALLOW_HALF_PRECISION_COMPUTATION
                                               : DML_EXECUTION_FLAG_NONE;
        if (FAILED(dml->CreateOperator(&od, kIID_IDMLOperator, op.PutVoid())) ||
            FAILED(dml->CompileOperator(op.Get(), flags, kIID_IDMLCompiledOperator, compiled.PutVoid()))) {
            return -1;
        }
        IDMLCompiledOperator* ops[] = {compiled.Get()};
        if (FAILED(dml->CreateOperatorInitializer(1, ops, kIID_IDMLOperatorInitializer, init.PutVoid()))) {
            return -1;
        }
        const DML_BINDING_PROPERTIES ip = init->GetBindingProperties();
        const DML_BINDING_PROPERTIES ep = compiled->GetBindingProperties();
        const UINT descriptors = std::max(ip.RequiredDescriptorCount, ep.RequiredDescriptorCount);

        D3D12_DESCRIPTOR_HEAP_DESC hd{};
        hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        hd.NumDescriptors = std::max(descriptors, 1u);
        hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        ComPtr<ID3D12DescriptorHeap> heap;
        if (FAILED(g.dev->CreateDescriptorHeap(&hd, IID_ID3D12DescriptorHeap, heap.PutVoid()))) {
            return -1;
        }
        const auto uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        const auto st = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        const UINT64 bytes = bt.TotalTensorSizeInBytes;
        ComPtr<ID3D12Resource> a = g.Buffer(bytes, D3D12_HEAP_TYPE_DEFAULT, uav, st);
        ComPtr<ID3D12Resource> b = g.Buffer(bytes, D3D12_HEAP_TYPE_DEFAULT, uav, st);
        ComPtr<ID3D12Resource> c = g.Buffer(bytes, D3D12_HEAP_TYPE_DEFAULT, uav, st);
        const UINT64 tempSize = std::max(ip.TemporaryResourceSize, ep.TemporaryResourceSize);
        ComPtr<ID3D12Resource> temp, persist;
        if (tempSize > 0) {
            temp = g.Buffer(tempSize, D3D12_HEAP_TYPE_DEFAULT, uav, st);
        }
        if (ep.PersistentResourceSize > 0) {
            persist = g.Buffer(ep.PersistentResourceSize, D3D12_HEAP_TYPE_DEFAULT, uav, st);
        }
        if (!a || !b || !c || (tempSize > 0 && !temp) || (ep.PersistentResourceSize > 0 && !persist)) {
            return -1;
        }

        DML_BINDING_TABLE_DESC tdesc{};
        tdesc.Dispatchable = init.Get();
        // d3d12.h returns these by value for MSVC and through an out-parameter for other
        // Windows compilers (the real ABI); follow the header's own condition.
#if defined(_MSC_VER) || !defined(_WIN32)
        tdesc.CPUDescriptorHandle = heap->GetCPUDescriptorHandleForHeapStart();
        tdesc.GPUDescriptorHandle = heap->GetGPUDescriptorHandleForHeapStart();
#else
        heap->GetCPUDescriptorHandleForHeapStart(&tdesc.CPUDescriptorHandle);
        heap->GetGPUDescriptorHandleForHeapStart(&tdesc.GPUDescriptorHandle);
#endif
        tdesc.SizeInDescriptors = hd.NumDescriptors;
        ComPtr<IDMLBindingTable> table;
        ComPtr<IDMLCommandRecorder> rec;
        if (FAILED(dml->CreateBindingTable(&tdesc, kIID_IDMLBindingTable, table.PutVoid())) ||
            FAILED(dml->CreateCommandRecorder(kIID_IDMLCommandRecorder, rec.PutVoid()))) {
            return -1;
        }
        const auto bufBinding = [](ID3D12Resource* r, UINT64 size) {
            return DML_BUFFER_BINDING{r, 0, size};
        };
        DML_BUFFER_BINDING tempB = bufBinding(temp.Get(), tempSize);
        DML_BUFFER_BINDING persistB = bufBinding(persist.Get(), ep.PersistentResourceSize);
        DML_BINDING_DESC tempD{DML_BINDING_TYPE_BUFFER, &tempB};
        DML_BINDING_DESC persistD{DML_BINDING_TYPE_BUFFER, &persistB};

        // Initialize the operator.
        if (ip.TemporaryResourceSize > 0) {
            table->BindTemporaryResource(&tempD);
        }
        if (ep.PersistentResourceSize > 0) {
            table->BindOutputs(1, &persistD);
        }
        ID3D12DescriptorHeap* heaps[] = {heap.Get()};
        if (!g.Begin()) {
            return -1;
        }
        g.list->SetDescriptorHeaps(1, heaps);
        rec->RecordDispatch(g.list.Get(), init.Get(), table.Get());
        if (!g.SubmitAndWait()) {
            return -1;
        }

        // Execute: runs GEMMs between two timestamps.
        tdesc.Dispatchable = compiled.Get();
        if (FAILED(table->Reset(&tdesc))) {
            return -1;
        }
        DML_BUFFER_BINDING ab = bufBinding(a.Get(), bytes);
        DML_BUFFER_BINDING bb = bufBinding(b.Get(), bytes);
        DML_BUFFER_BINDING cb = bufBinding(c.Get(), bytes);
        DML_BINDING_DESC inputs[3] = {{DML_BINDING_TYPE_BUFFER, &ab}, {DML_BINDING_TYPE_BUFFER, &bb},
                                      {DML_BINDING_TYPE_NONE, nullptr}};
        DML_BINDING_DESC output{DML_BINDING_TYPE_BUFFER, &cb};
        table->BindInputs(3, inputs);
        table->BindOutputs(1, &output);
        if (ep.TemporaryResourceSize > 0) {
            table->BindTemporaryResource(&tempD);
        }
        if (ep.PersistentResourceSize > 0) {
            table->BindPersistentResource(&persistD);
        }
        if (!g.Begin()) {
            return -1;
        }
        g.list->SetDescriptorHeaps(1, heaps);
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        rec->RecordDispatch(g.list.Get(), compiled.Get(), table.Get()); // warm-up
        g.list->ResourceBarrier(1, &barrier);
        g.list->EndQuery(g.queries.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
        for (UINT i = 0; i < runs; ++i) {
            rec->RecordDispatch(g.list.Get(), compiled.Get(), table.Get());
            g.list->ResourceBarrier(1, &barrier);
        }
        g.list->EndQuery(g.queries.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
        g.list->ResolveQueryData(g.queries.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, g.readback.Get(), 0);
        if (!g.SubmitAndWait()) {
            return -1;
        }
        return g.ReadSeconds();
    }
};

// Picks the largest matrix size whose single GEMM stays under kMaxSubmission, then the
// number of runs that fills kTargetSeconds.
bool GemmBench(Gpu12& g, DmlGemm& dml, bool fp16, double& flops, UINT& nOut, UINT& runsOut) {
    const double t512 = dml.Run(g, fp16, 512, 1);
    if (t512 <= 0) {
        return false;
    }
    UINT n = 512;
    for (UINT cand : {4096u, 2048u, 1024u}) {
        const double scale = std::pow(static_cast<double>(cand) / 512.0, 3.0);
        if (t512 * scale < kMaxSubmission / 4) {
            n = cand;
            break;
        }
    }
    const double one = t512 * std::pow(static_cast<double>(n) / 512.0, 3.0);
    const UINT runs = static_cast<UINT>(std::clamp(kTargetSeconds / std::max(one, 1e-6), 1.0, 40.0));
    const double t = dml.Run(g, fp16, n, runs);
    if (t <= 0) {
        return false;
    }
    flops = 2.0 * n * static_cast<double>(n) * n * runs / t;
    nOut = n;
    runsOut = runs;
    return true;
}

// ---------------------------------------------------------------------------------------
// D3D11 compute helpers
// ---------------------------------------------------------------------------------------
const char* kFmaShader = R"(
cbuffer C : register(b0) { uint iters; float seed; uint2 pad; };
RWStructuredBuffer<float> outBuf : register(u0);
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    float a0 = id.x * 1e-7 + seed, a1 = a0 + 0.1, a2 = a0 + 0.2, a3 = a0 + 0.3;
    float a4 = a0 + 0.4, a5 = a0 + 0.5, a6 = a0 + 0.6, a7 = a0 + 0.7;
    const float m = 0.99991, c = 0.00007;
    [loop] for (uint i = 0; i < iters; ++i) {
        [unroll] for (uint k = 0; k < 4; ++k) {
            a0 = mad(a0, m, c); a1 = mad(a1, m, c); a2 = mad(a2, m, c); a3 = mad(a3, m, c);
            a4 = mad(a4, m, c); a5 = mad(a5, m, c); a6 = mad(a6, m, c); a7 = mad(a7, m, c);
        }
    }
    outBuf[id.x] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}
)";

const char* kCopyShader = R"(
StructuredBuffer<float4> src : register(t0);
RWStructuredBuffer<float4> dst : register(u0);
[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
    uint i = (gid.y * 2048 + gid.x) * 256 + tid.x;
    dst[i] = src[i] * 1.0001;
}
)";

const char* kNBodyShader = R"(
cbuffer C : register(b0) { uint n; float eps2; uint2 pad; };
StructuredBuffer<float4> pos : register(t0);
RWStructuredBuffer<float4> acc : register(u0);
groupshared float4 tile[256];
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_GroupThreadID, uint3 did : SV_DispatchThreadID) {
    float4 p = pos[did.x];
    float3 a = 0;
    for (uint t = 0; t < n; t += 256) {
        tile[tid.x] = pos[t + tid.x];
        GroupMemoryBarrierWithGroupSync();
        [unroll(8)] for (uint j = 0; j < 256; ++j) {
            float3 r = tile[j].xyz - p.xyz;
            float inv = rsqrt(dot(r, r) + eps2);
            a += r * (tile[j].w * inv * inv * inv);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    acc[did.x] = float4(a, 0);
}
)";

struct Gpu11 {
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    D3DCompileFn compile = nullptr;
    HMODULE compiler = nullptr;

    ~Gpu11() {
        if (compiler != nullptr) {
            FreeLibrary(compiler);
        }
    }

    bool Init(IDXGIAdapter1* adapter) {
        compiler = LoadLibraryExW(L"d3dcompiler_47.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        compile = LoadProc<D3DCompileFn>(compiler, "D3DCompile");
        const D3D_FEATURE_LEVEL fl[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
        return compile != nullptr &&
               SUCCEEDED(D3D11CreateDevice(adapter, D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, fl,
                                           static_cast<UINT>(std::size(fl)), D3D11_SDK_VERSION, dev.Put(),
                                           nullptr, ctx.Put()));
    }

    ComPtr<ID3D11ComputeShader> Shader(const char* src) {
        ComPtr<ID3DBlob> code, errors;
        ComPtr<ID3D11ComputeShader> cs;
        if (SUCCEEDED(compile(src, std::strlen(src), "bench", nullptr, nullptr, "main", "cs_5_0",
                              D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, code.Put(), errors.Put()))) {
            dev->CreateComputeShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, cs.Put());
        }
        return cs;
    }

    ComPtr<ID3D11Buffer> Structured(UINT stride, UINT count, const void* init, bool uav) {
        D3D11_BUFFER_DESC d{};
        d.ByteWidth = stride * count;
        d.Usage = D3D11_USAGE_DEFAULT;
        d.BindFlags = uav ? D3D11_BIND_UNORDERED_ACCESS : D3D11_BIND_SHADER_RESOURCE;
        d.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
        d.StructureByteStride = stride;
        D3D11_SUBRESOURCE_DATA sd{init, 0, 0};
        ComPtr<ID3D11Buffer> b;
        dev->CreateBuffer(&d, init != nullptr ? &sd : nullptr, b.Put());
        return b;
    }

    ComPtr<ID3D11Buffer> Constants(const void* data, UINT size) {
        D3D11_BUFFER_DESC d{};
        d.ByteWidth = size;
        d.Usage = D3D11_USAGE_DEFAULT;
        d.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        D3D11_SUBRESOURCE_DATA sd{data, 0, 0};
        ComPtr<ID3D11Buffer> b;
        dev->CreateBuffer(&d, &sd, b.Put());
        return b;
    }

    // Waits until the GPU has finished all submitted work.
    void WaitIdle() {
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
               std::chrono::steady_clock::now() - start < std::chrono::seconds(30)) {
            std::this_thread::yield();
        }
    }

    // Time of `work` in seconds, or < 0. Uses GPU timestamps, cross-checked with the wall
    // clock: some drivers (e.g. the WARP software renderer) under-report timestamps for
    // long dispatch chains, and the wall clock can only over-report, never under-report.
    template <class Work>
    double Time(Work&& work) {
        WaitIdle();
        const auto wallStart = std::chrono::steady_clock::now();
        const double gpu = GpuTime(work);
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - wallStart).count();
        if (gpu <= 0) {
            return wall;
        }
        return wall > gpu * 1.5 ? wall : gpu;
    }

    template <class Work>
    double GpuTime(Work&& work) {
        D3D11_QUERY_DESC qd{D3D11_QUERY_TIMESTAMP_DISJOINT, 0};
        ComPtr<ID3D11Query> disjoint, t0, t1;
        dev->CreateQuery(&qd, disjoint.Put());
        qd.Query = D3D11_QUERY_TIMESTAMP;
        dev->CreateQuery(&qd, t0.Put());
        dev->CreateQuery(&qd, t1.Put());
        if (!disjoint || !t0 || !t1) {
            return -1;
        }
        ctx->Begin(disjoint.Get());
        ctx->End(t0.Get());
        work();
        ctx->End(t1.Get());
        ctx->End(disjoint.Get());
        D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj{};
        const auto start = std::chrono::steady_clock::now();
        while (ctx->GetData(disjoint.Get(), &dj, sizeof dj, 0) != S_OK) {
            if (std::chrono::steady_clock::now() - start > std::chrono::seconds(30)) {
                return -1;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        UINT64 a = 0, b = 0;
        while (ctx->GetData(t0.Get(), &a, sizeof a, 0) != S_OK) {
        }
        while (ctx->GetData(t1.Get(), &b, sizeof b, 0) != S_OK) {
        }
        if (dj.Disjoint || dj.Frequency == 0) {
            return -1;
        }
        return static_cast<double>(b - a) / static_cast<double>(dj.Frequency);
    }
};

struct Consts {
    UINT a;
    float b;
    UINT pad[2];
};

bool Fp32Bench(Gpu11& g, double& flops, std::string& detail) {
    ComPtr<ID3D11ComputeShader> cs = g.Shader(kFmaShader);
    constexpr UINT kGroups = 4096;
    constexpr UINT kThreads = kGroups * 256;
    ComPtr<ID3D11Buffer> out = g.Structured(4, kThreads, nullptr, true);
    ComPtr<ID3D11UnorderedAccessView> uav;
    if (!cs || !out || FAILED(g.dev->CreateUnorderedAccessView(out.Get(), nullptr, uav.Put()))) {
        return false;
    }
    const auto run = [&](UINT iters) {
        Consts c{iters, 0.5f, {0, 0}};
        ComPtr<ID3D11Buffer> cb = g.Constants(&c, sizeof c);
        ID3D11Buffer* cbs[] = {cb.Get()};
        ID3D11UnorderedAccessView* uavs[] = {uav.Get()};
        g.ctx->CSSetShader(cs.Get(), nullptr, 0);
        g.ctx->CSSetConstantBuffers(0, 1, cbs);
        g.ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
        return g.Time([&] { g.ctx->Dispatch(kGroups, 1, 1); });
    };
    run(16); // warm-up
    const double probe = run(64);
    if (probe <= 0) {
        return false;
    }
    const UINT iters = static_cast<UINT>(std::clamp(64.0 * kMaxSubmission / probe, 64.0, 65536.0));
    const double t = run(iters);
    if (t <= 0) {
        return false;
    }
    flops = static_cast<double>(kThreads) * iters * 32.0 * 2.0 / t;
    detail = WithThousands(kThreads) + " threads x " + WithThousands(iters * 32ULL) + " FMA";
    return true;
}

bool BandwidthBench(Gpu11& g, double& bytesPerSecond, std::string& detail) {
    ComPtr<ID3D11ComputeShader> cs = g.Shader(kCopyShader);
    constexpr UINT kCount = 2048 * 16 * 256; // float4 elements = 128 MB
    ComPtr<ID3D11Buffer> src = g.Structured(16, kCount, nullptr, false);
    ComPtr<ID3D11Buffer> dst = g.Structured(16, kCount, nullptr, true);
    ComPtr<ID3D11ShaderResourceView> srv;
    ComPtr<ID3D11UnorderedAccessView> uav;
    if (!cs || !src || !dst || FAILED(g.dev->CreateShaderResourceView(src.Get(), nullptr, srv.Put())) ||
        FAILED(g.dev->CreateUnorderedAccessView(dst.Get(), nullptr, uav.Put()))) {
        return false;
    }
    ID3D11ShaderResourceView* srvs[] = {srv.Get()};
    ID3D11UnorderedAccessView* uavs[] = {uav.Get()};
    g.ctx->CSSetShader(cs.Get(), nullptr, 0);
    g.ctx->CSSetShaderResources(0, 1, srvs);
    g.ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
    const auto run = [&](UINT passes) {
        return g.Time([&] {
            for (UINT i = 0; i < passes; ++i) {
                g.ctx->Dispatch(2048, 16, 1);
            }
        });
    };
    run(1);
    const double one = run(1);
    if (one <= 0) {
        return false;
    }
    const UINT passes = static_cast<UINT>(std::clamp(kMaxSubmission / one, 1.0, 100.0));
    const double t = run(passes);
    if (t <= 0) {
        return false;
    }
    const double bytes = 2.0 * 16.0 * kCount * passes; // read + write
    bytesPerSecond = bytes / t;
    detail = "128 MB read + write x " + std::to_string(passes);
    return true;
}

// CPU reference for one body (same formula as the shader).
void NBodyReference(const std::vector<float>& pos, UINT n, UINT body, float eps2, double out[3]) {
    out[0] = out[1] = out[2] = 0;
    const float* p = &pos[static_cast<std::size_t>(body) * 4];
    for (UINT j = 0; j < n; ++j) {
        const float* q = &pos[static_cast<std::size_t>(j) * 4];
        const double rx = q[0] - p[0], ry = q[1] - p[1], rz = q[2] - p[2];
        const double inv = 1.0 / std::sqrt(rx * rx + ry * ry + rz * rz + eps2);
        const double s = q[3] * inv * inv * inv;
        out[0] += rx * s;
        out[1] += ry * s;
        out[2] += rz * s;
    }
}

bool NBodyBench(Gpu11& g, double& flops, double& interactions, std::string& detail, bool& valid) {
    ComPtr<ID3D11ComputeShader> cs = g.Shader(kNBodyShader);
    if (!cs) {
        return false;
    }
    valid = true;
    // validate: read the result back and compare 8 bodies with the CPU reference, so a
    // driver that skips work cannot produce a fake score.
    const auto run = [&](UINT n, UINT steps, bool validate) {
        std::vector<float> init(static_cast<std::size_t>(n) * 4);
        UINT seed = 12345;
        for (float& v : init) {
            seed = seed * 1664525u + 1013904223u;
            v = static_cast<float>(seed >> 8) / 16777216.0f * 2.0f - 1.0f;
        }
        for (UINT i = 0; i < n; ++i) {
            init[static_cast<std::size_t>(i) * 4 + 3] = 1.0f; // mass
        }
        ComPtr<ID3D11Buffer> pos = g.Structured(16, n, init.data(), false);
        ComPtr<ID3D11Buffer> acc = g.Structured(16, n, nullptr, true);
        ComPtr<ID3D11ShaderResourceView> srv;
        ComPtr<ID3D11UnorderedAccessView> uav;
        Consts c{n, 0.01f, {0, 0}};
        ComPtr<ID3D11Buffer> cb = g.Constants(&c, sizeof c);
        if (!pos || !acc || !cb || FAILED(g.dev->CreateShaderResourceView(pos.Get(), nullptr, srv.Put())) ||
            FAILED(g.dev->CreateUnorderedAccessView(acc.Get(), nullptr, uav.Put()))) {
            return -1.0;
        }
        ID3D11ShaderResourceView* srvs[] = {srv.Get()};
        ID3D11UnorderedAccessView* uavs[] = {uav.Get()};
        ID3D11Buffer* cbs[] = {cb.Get()};
        g.ctx->CSSetShader(cs.Get(), nullptr, 0);
        g.ctx->CSSetShaderResources(0, 1, srvs);
        g.ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
        g.ctx->CSSetConstantBuffers(0, 1, cbs);
        const double t = g.Time([&] {
            for (UINT s = 0; s < steps; ++s) {
                g.ctx->Dispatch(n / 256, 1, 1);
            }
        });
        if (validate && t > 0) {
            D3D11_BUFFER_DESC sd{};
            sd.ByteWidth = 16 * 8;
            sd.Usage = D3D11_USAGE_STAGING;
            sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            ComPtr<ID3D11Buffer> staging;
            D3D11_BOX box{0, 0, 0, 16 * 8, 1, 1};
            D3D11_MAPPED_SUBRESOURCE m{};
            valid = SUCCEEDED(g.dev->CreateBuffer(&sd, nullptr, staging.Put()));
            if (valid) {
                g.ctx->CopySubresourceRegion(staging.Get(), 0, 0, 0, 0, acc.Get(), 0, &box);
                valid = SUCCEEDED(g.ctx->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &m));
            }
            if (valid) {
                const auto* gpu = static_cast<const float*>(m.pData);
                for (UINT b = 0; b < 8 && valid; ++b) {
                    double ref[3];
                    NBodyReference(init, n, b, 0.01f, ref);
                    for (int k = 0; k < 3; ++k) {
                        const double err = std::fabs(gpu[b * 4 + k] - ref[k]);
                        valid = valid && err <= 1e-2 * (std::fabs(ref[k]) + 1.0);
                    }
                }
                g.ctx->Unmap(staging.Get(), 0);
            }
        }
        return t;
    };
    run(4096, 1, false);
    const double t4k = run(4096, 1, false);
    if (t4k <= 0) {
        return false;
    }
    UINT n = 4096;
    for (UINT cand : {65536u, 32768u, 16384u, 8192u}) {
        const double scale = (static_cast<double>(cand) / 4096.0) * (static_cast<double>(cand) / 4096.0);
        if (t4k * scale < kMaxSubmission / 4) {
            n = cand;
            break;
        }
    }
    const double oneStep = t4k * (static_cast<double>(n) / 4096.0) * (static_cast<double>(n) / 4096.0);
    const UINT steps = static_cast<UINT>(std::clamp(kMaxSubmission / std::max(oneStep, 1e-6), 1.0, 50.0));
    const double t = run(n, steps, true);
    if (t <= 0) {
        return false;
    }
    interactions = static_cast<double>(n) * n * steps / t;
    flops = interactions * 20.0; // standard N-body convention: 20 FLOPs per interaction
    char buf[96];
    std::snprintf(buf, sizeof buf, "%s bodies, %.1f simulation steps/s", WithThousands(n).c_str(), steps / t);
    detail = buf;
    return true;
}

} // namespace

void FormatFlops(double fps, std::string& value, std::string& unit) {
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

std::vector<BenchResult> RunBenchmarks(IDXGIAdapter1* adapter, const BenchProgress& progress,
                                       const std::atomic<bool>& cancel) {
    std::vector<BenchResult> out;
    const auto step = [&](const char* stage, int pct) {
        if (progress) {
            progress(stage, pct);
        }
        return !cancel.load();
    };

    // --- Tensor / neural (DirectML) ---
    double fp16 = 0, fp32 = 0;
    {
        Gpu12 g12;
        DmlGemm dml;
        const bool ok12 = g12.Init(adapter);
        if (!step("Tensor / neural: FP16 matrix multiply (DirectML)", 5)) {
            return out;
        }
        UINT n = 0, runs = 0;
        if (ok12 && GemmBench(g12, dml, true, fp16, n, runs)) {
            BenchResult r{"fp16-gemm", "Tensor / neural (FP16 matrix multiply)", "", "", "", fp16, true};
            FormatFlops(fp16, r.value, r.unit);
            r.detail = std::to_string(n) + " x " + std::to_string(n) + " GEMM, " + std::to_string(runs) +
                       " runs, DirectML " + dml.version;
            out.push_back(r);
        } else {
            out.push_back(Failed("fp16-gemm", "Tensor / neural (FP16 matrix multiply)",
                                 ok12 ? "DirectML could not run FP16 GEMM" : "No Direct3D 12 device"));
        }
        if (!step("Neural baseline: FP32 matrix multiply (DirectML)", 25)) {
            return out;
        }
        if (ok12 && GemmBench(g12, dml, false, fp32, n, runs)) {
            BenchResult r{"fp32-gemm", "Neural baseline (FP32 matrix multiply)", "", "", "", fp32, true};
            FormatFlops(fp32, r.value, r.unit);
            r.detail = std::to_string(n) + " x " + std::to_string(n) + " GEMM, " + std::to_string(runs) +
                       " runs, DirectML " + dml.version;
            out.push_back(r);
        } else {
            out.push_back(Failed("fp32-gemm", "Neural baseline (FP32 matrix multiply)", "DirectML could not run FP32 GEMM"));
        }
        if (fp16 > 0 && fp32 > 0) {
            BenchResult r{"tensor-speedup", "Tensor speed-up (FP16 vs FP32)", "", "x", "", fp16 / fp32, true};
            char buf[32];
            std::snprintf(buf, sizeof buf, "%.1f", fp16 / fp32);
            r.value = buf;
            r.detail = fp16 / fp32 >= 2.5 ? "FP16 runs on Tensor cores / matrix engines"
                                          : "No large FP16 gain: no matrix engines used";
            out.push_back(r);
        }
    }

    // --- D3D11 compute benchmarks ---
    Gpu11 g11;
    const bool ok11 = g11.Init(adapter);
    if (!step("FP32 shader compute", 45)) {
        return out;
    }
    double flops = 0;
    std::string detail;
    if (ok11 && Fp32Bench(g11, flops, detail)) {
        BenchResult r{"fp32-compute", "FP32 shader compute", "", "", detail, flops, true};
        FormatFlops(flops, r.value, r.unit);
        out.push_back(r);
    } else {
        out.push_back(Failed("fp32-compute", "FP32 shader compute", ok11 ? "Compute shader failed" : "No Direct3D 11 device"));
    }
    if (!step("Memory bandwidth", 65)) {
        return out;
    }
    double bps = 0;
    if (ok11 && BandwidthBench(g11, bps, detail)) {
        char buf[32];
        std::snprintf(buf, sizeof buf, "%.1f", bps / 1e9);
        out.push_back(BenchResult{"bandwidth", "Memory bandwidth", buf, "GB/s", detail, bps / 1e9, true});
    } else {
        out.push_back(Failed("bandwidth", "Memory bandwidth", "Compute shader failed"));
    }
    if (!step("Physics simulation (N-body)", 80)) {
        return out;
    }
    double inter = 0;
    double nbodyFlops = 0;
    bool valid = true;
    const bool ran = ok11 && NBodyBench(g11, nbodyFlops, inter, detail, valid);
    if (ran && !valid) {
        out.push_back(Failed("nbody", "Physics simulation (N-body gravity)",
                             "Result check failed: the driver returned wrong forces"));
    } else if (ran) {
        BenchResult r{"nbody", "Physics simulation (N-body gravity)", "", "", "", nbodyFlops, true};
        FormatFlops(nbodyFlops, r.value, r.unit);
        char buf[64];
        std::snprintf(buf, sizeof buf, "%.1f billion interactions/s, ", inter / 1e9);
        r.detail = buf + detail;
        out.push_back(r);
    } else {
        out.push_back(Failed("nbody", "Physics simulation (N-body gravity)", "Compute shader failed"));
    }
    step("Done", 100);
    return out;
}

} // namespace ss
