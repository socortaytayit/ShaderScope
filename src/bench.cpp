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
#include "dxc.h"
#include "nvml.h"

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

constexpr double kTargetSeconds = 3.0;   // sustained GPU time measured per test
constexpr double kWarmupSeconds = 3.0;   // load before measuring, so the GPU reaches boost clocks
constexpr double kChunkSeconds = 0.2;    // one GPU submission: far below the 2 s Windows TDR
constexpr int kMaxChunks = 500;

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


// Throughput over many short GPU submissions: total work / total GPU time, plus the
// spread between submissions so the user can see how stable the number is.
struct Sustained {
    double rate = 0;      // work units per second
    double spreadPct = 0; // relative standard deviation between submissions
    int samples = 0;
    double seconds = 0;
};

// Average GPU / memory clock while a test runs, read from NVML after every submission.
class ClockSampler {
public:
    explicit ClockSampler(const AdapterInfo& a) : a_(a) {}
    void Reset() { gpu_ = mem_ = watts_ = peakW_ = 0, count_ = powerCount_ = 0; }
    void Sample() {
        NvmlLive live;
        if (Nvml::Instance().ReadLive(a_, live) && live.graphicsClock > 0) {
            gpu_ += live.graphicsClock;
            mem_ += live.memoryClock;
            ++count_;
            if (live.hasPower && live.powerW > 0) {
                watts_ += live.powerW;
                peakW_ = std::max(peakW_, static_cast<double>(live.powerW));
                ++powerCount_;
            }
        }
    }
    double GpuMHz() const { return count_ > 0 ? gpu_ / count_ : 0; }
    double MemMHz() const { return count_ > 0 ? mem_ / count_ : 0; }
    double AvgW() const { return powerCount_ > 0 ? watts_ / powerCount_ : 0; }
    double PeakW() const { return peakW_; }

private:
    const AdapterInfo& a_;
    double gpu_ = 0;
    double mem_ = 0;
    int count_ = 0;
    double watts_ = 0;
    double peakW_ = 0;
    int powerCount_ = 0;
};

ClockSampler* g_sampler = nullptr; // set by RunBenchmarks for the duration of a run

// chunk() runs one submission and returns {seconds, work}; seconds <= 0 means failure.
template <class Chunk>
bool Sustain(Chunk&& chunk, double target, const std::atomic<bool>& cancel, Sustained& out) {
    if (g_sampler != nullptr) {
        g_sampler->Reset();
    }
    std::vector<double> rates;
    double total = 0;
    double work = 0;
    while (total < target && static_cast<int>(rates.size()) < kMaxChunks && !cancel.load()) {
        const auto [t, w] = chunk();
        if (t <= 0) {
            return false;
        }
        if (g_sampler != nullptr) {
            g_sampler->Sample(); // right after the submission, while clocks are still up
        }
        rates.push_back(w / t);
        total += t;
        work += w;
    }
    if (rates.empty() || total <= 0) {
        return false;
    }
    double mean = 0;
    for (double r : rates) {
        mean += r;
    }
    mean /= static_cast<double>(rates.size());
    double var = 0;
    for (double r : rates) {
        var += (r - mean) * (r - mean);
    }
    var /= static_cast<double>(rates.size());
    out.rate = work / total;
    out.spreadPct = mean > 0 ? std::sqrt(var) / mean * 100.0 : 0;
    out.samples = static_cast<int>(rates.size());
    out.seconds = total;
    return true;
}

std::string SustainedDetail(const Sustained& s) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.1f s, %d runs, \xC2\xB1%.1f%%", s.seconds, s.samples, s.spreadPct);
    return buf;
}

// ---------------------------------------------------------------------------------------
// DirectML GEMM: set up once, then time any number of submissions.
// ---------------------------------------------------------------------------------------
struct DmlLibrary {
    HMODULE module = nullptr;
    DMLCreateDeviceFn create = nullptr;
    std::string version;

    DmlLibrary() {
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
    ~DmlLibrary() {
        if (module != nullptr) {
            FreeLibrary(module);
        }
    }
    DmlLibrary(const DmlLibrary&) = delete;
    DmlLibrary& operator=(const DmlLibrary&) = delete;
};

enum class GemmKind { Fp16, Fp32, Int8 };

class GemmSession {
public:
    GemmSession(Gpu12& g, DmlLibrary& lib) : g_(g), lib_(lib) {}

    bool Init(GemmKind kind, UINT n) {
        const bool fp16 = kind == GemmKind::Fp16;
        const bool int8 = kind == GemmKind::Int8;
        n_ = n;
        if (lib_.create == nullptr ||
            FAILED(lib_.create(g_.dev.Get(), DML_CREATE_DEVICE_FLAG_NONE, kIID_IDMLDevice, dml_.PutVoid()))) {
            return false;
        }
        const UINT elem = fp16 ? 2 : (int8 ? 1 : 4);
        sizes_[0] = 1;
        sizes_[1] = 1;
        sizes_[2] = n;
        sizes_[3] = n;
        bt_.DataType = fp16 ? DML_TENSOR_DATA_TYPE_FLOAT16
                            : (int8 ? DML_TENSOR_DATA_TYPE_INT8 : DML_TENSOR_DATA_TYPE_FLOAT32);
        bt_.Flags = DML_TENSOR_FLAG_NONE;
        bt_.DimensionCount = 4;
        bt_.Sizes = sizes_;
        bt_.TotalTensorSizeInBytes = static_cast<UINT64>(n) * n * elem;
        // INT8 inputs give INT32 results; the other kinds keep their input type.
        ot_ = bt_;
        if (int8) {
            ot_.DataType = DML_TENSOR_DATA_TYPE_INT32;
            ot_.TotalTensorSizeInBytes = static_cast<UINT64>(n) * n * 4;
        }
        DML_TENSOR_DESC td{DML_TENSOR_TYPE_BUFFER, &bt_};
        DML_TENSOR_DESC od32{DML_TENSOR_TYPE_BUFFER, &ot_};
        DML_GEMM_OPERATOR_DESC gemm{};
        gemm.ATensor = &td;
        gemm.BTensor = &td;
        gemm.CTensor = nullptr;
        gemm.OutputTensor = &td;
        gemm.TransA = DML_MATRIX_TRANSFORM_NONE;
        gemm.TransB = DML_MATRIX_TRANSFORM_NONE;
        gemm.Alpha = 1.0f;
        gemm.Beta = 0.0f;
        DML_MATRIX_MULTIPLY_INTEGER_OPERATOR_DESC imm{&td, nullptr, &td, nullptr, &od32};
        DML_OPERATOR_DESC od = int8 ? DML_OPERATOR_DESC{DML_OPERATOR_MATRIX_MULTIPLY_INTEGER, &imm}
                                    : DML_OPERATOR_DESC{DML_OPERATOR_GEMM, &gemm};
        ComPtr<IDMLOperator> op;
        ComPtr<IDMLOperatorInitializer> init;
        const DML_EXECUTION_FLAGS flags =
            fp16 ? DML_EXECUTION_FLAG_ALLOW_HALF_PRECISION_COMPUTATION : DML_EXECUTION_FLAG_NONE;
        if (FAILED(dml_->CreateOperator(&od, kIID_IDMLOperator, op.PutVoid())) ||
            FAILED(dml_->CompileOperator(op.Get(), flags, kIID_IDMLCompiledOperator, compiled_.PutVoid()))) {
            return false;
        }
        IDMLCompiledOperator* ops[] = {compiled_.Get()};
        if (FAILED(dml_->CreateOperatorInitializer(1, ops, kIID_IDMLOperatorInitializer, init.PutVoid()))) {
            return false;
        }
        const DML_BINDING_PROPERTIES ip = init->GetBindingProperties();
        exec_ = compiled_->GetBindingProperties();
        D3D12_DESCRIPTOR_HEAP_DESC hd{};
        hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        hd.NumDescriptors = std::max({ip.RequiredDescriptorCount, exec_.RequiredDescriptorCount, 1u});
        hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        if (FAILED(g_.dev->CreateDescriptorHeap(&hd, IID_ID3D12DescriptorHeap, heap_.PutVoid()))) {
            return false;
        }
        const auto uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        const auto st = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        bytes_ = bt_.TotalTensorSizeInBytes;
        outBytes_ = ot_.TotalTensorSizeInBytes;
        a_ = g_.Buffer(bytes_, D3D12_HEAP_TYPE_DEFAULT, uav, st);
        b_ = g_.Buffer(bytes_, D3D12_HEAP_TYPE_DEFAULT, uav, st);
        c_ = g_.Buffer(outBytes_, D3D12_HEAP_TYPE_DEFAULT, uav, st);
        tempSize_ = std::max(ip.TemporaryResourceSize, exec_.TemporaryResourceSize);
        if (tempSize_ > 0) {
            temp_ = g_.Buffer(tempSize_, D3D12_HEAP_TYPE_DEFAULT, uav, st);
        }
        if (exec_.PersistentResourceSize > 0) {
            persist_ = g_.Buffer(exec_.PersistentResourceSize, D3D12_HEAP_TYPE_DEFAULT, uav, st);
        }
        if (!a_ || !b_ || !c_ || (tempSize_ > 0 && !temp_) || (exec_.PersistentResourceSize > 0 && !persist_)) {
            return false;
        }
        tdesc_.Dispatchable = init.Get();
        // d3d12.h returns these by value for MSVC and through an out-parameter for other
        // Windows compilers (the real ABI); follow the header's own condition.
#if defined(_MSC_VER) || !defined(_WIN32)
        tdesc_.CPUDescriptorHandle = heap_->GetCPUDescriptorHandleForHeapStart();
        tdesc_.GPUDescriptorHandle = heap_->GetGPUDescriptorHandleForHeapStart();
#else
        heap_->GetCPUDescriptorHandleForHeapStart(&tdesc_.CPUDescriptorHandle);
        heap_->GetGPUDescriptorHandleForHeapStart(&tdesc_.GPUDescriptorHandle);
#endif
        tdesc_.SizeInDescriptors = hd.NumDescriptors;
        if (FAILED(dml_->CreateBindingTable(&tdesc_, kIID_IDMLBindingTable, table_.PutVoid())) ||
            FAILED(dml_->CreateCommandRecorder(kIID_IDMLCommandRecorder, rec_.PutVoid()))) {
            return false;
        }
        tempB_ = DML_BUFFER_BINDING{temp_.Get(), 0, tempSize_};
        persistB_ = DML_BUFFER_BINDING{persist_.Get(), 0, exec_.PersistentResourceSize};
        DML_BINDING_DESC tempD{DML_BINDING_TYPE_BUFFER, &tempB_};
        DML_BINDING_DESC persistD{DML_BINDING_TYPE_BUFFER, &persistB_};
        if (ip.TemporaryResourceSize > 0) {
            table_->BindTemporaryResource(&tempD);
        }
        if (exec_.PersistentResourceSize > 0) {
            table_->BindOutputs(1, &persistD);
        }
        ID3D12DescriptorHeap* heaps[] = {heap_.Get()};
        if (!g_.Begin()) {
            return false;
        }
        g_.list->SetDescriptorHeaps(1, heaps);
        rec_->RecordDispatch(g_.list.Get(), init.Get(), table_.Get());
        if (!g_.SubmitAndWait()) {
            return false;
        }
        // Bind for execution once; the table stays valid for every timed submission.
        tdesc_.Dispatchable = compiled_.Get();
        if (FAILED(table_->Reset(&tdesc_))) {
            return false;
        }
        ab_ = DML_BUFFER_BINDING{a_.Get(), 0, bytes_};
        bb_ = DML_BUFFER_BINDING{b_.Get(), 0, bytes_};
        cb_ = DML_BUFFER_BINDING{c_.Get(), 0, outBytes_};
        DML_BINDING_DESC output{DML_BINDING_TYPE_BUFFER, &cb_};
        if (int8) {
            // A, A zero point (none), B, B zero point (none).
            DML_BINDING_DESC inputs[4] = {{DML_BINDING_TYPE_BUFFER, &ab_},
                                          {DML_BINDING_TYPE_NONE, nullptr},
                                          {DML_BINDING_TYPE_BUFFER, &bb_},
                                          {DML_BINDING_TYPE_NONE, nullptr}};
            table_->BindInputs(4, inputs);
        } else {
            DML_BINDING_DESC inputs[3] = {{DML_BINDING_TYPE_BUFFER, &ab_}, {DML_BINDING_TYPE_BUFFER, &bb_},
                                          {DML_BINDING_TYPE_NONE, nullptr}};
            table_->BindInputs(3, inputs);
        }
        table_->BindOutputs(1, &output);
        if (exec_.TemporaryResourceSize > 0) {
            table_->BindTemporaryResource(&tempD);
        }
        if (exec_.PersistentResourceSize > 0) {
            table_->BindPersistentResource(&persistD);
        }
        return Time(1) > 0; // warm-up
    }

    // GPU seconds for `runs` back-to-back GEMMs (or < 0).
    double Time(UINT runs) {
        ID3D12DescriptorHeap* heaps[] = {heap_.Get()};
        if (!g_.Begin()) {
            return -1;
        }
        g_.list->SetDescriptorHeaps(1, heaps);
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        g_.list->EndQuery(g_.queries.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
        for (UINT i = 0; i < runs; ++i) {
            rec_->RecordDispatch(g_.list.Get(), compiled_.Get(), table_.Get());
            g_.list->ResourceBarrier(1, &barrier);
        }
        g_.list->EndQuery(g_.queries.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
        g_.list->ResolveQueryData(g_.queries.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, g_.readback.Get(), 0);
        if (!g_.SubmitAndWait()) {
            return -1;
        }
        return g_.ReadSeconds();
    }

    double FlopsPerRun() const { return 2.0 * n_ * static_cast<double>(n_) * n_; }

private:
    Gpu12& g_;
    DmlLibrary& lib_;
    UINT n_ = 0;
    UINT sizes_[4] = {};
    DML_BUFFER_TENSOR_DESC bt_{}, ot_{};
    DML_BINDING_PROPERTIES exec_{};
    DML_BINDING_TABLE_DESC tdesc_{};
    DML_BUFFER_BINDING ab_{}, bb_{}, cb_{}, tempB_{}, persistB_{};
    UINT64 bytes_ = 0;
    UINT64 outBytes_ = 0;
    UINT64 tempSize_ = 0;
    ComPtr<IDMLDevice> dml_;
    ComPtr<IDMLCompiledOperator> compiled_;
    ComPtr<ID3D12DescriptorHeap> heap_;
    ComPtr<IDMLBindingTable> table_;
    ComPtr<IDMLCommandRecorder> rec_;
    ComPtr<ID3D12Resource> a_, b_, c_, temp_, persist_;
};

// Largest matrix size whose single GEMM fits a submission comfortably, then sustained runs.
bool GemmBench(Gpu12& g, DmlLibrary& lib, GemmKind kind, const std::atomic<bool>& cancel, Sustained& out,
               UINT& nOut) {
    double t512 = -1;
    {
        GemmSession probe(g, lib);
        if (!probe.Init(kind, 512)) {
            return false;
        }
        t512 = probe.Time(4) / 4.0;
    }
    if (t512 <= 0) {
        return false;
    }
    UINT n = 512;
    for (UINT cand : {4096u, 2048u, 1024u}) {
        if (t512 * std::pow(static_cast<double>(cand) / 512.0, 3.0) < kChunkSeconds / 4) {
            n = cand;
            break;
        }
    }
    GemmSession s(g, lib);
    if (!s.Init(kind, n)) {
        return false;
    }
    const double one = s.Time(1);
    if (one <= 0) {
        return false;
    }
    const UINT runs = static_cast<UINT>(std::clamp(kChunkSeconds / one, 1.0, 200.0));
    nOut = n;
    return Sustain([&] { return std::pair<double, double>{s.Time(runs), s.FlopsPerRun() * runs}; }, kTargetSeconds,
                   cancel, out);
}

// ---------------------------------------------------------------------------------------
// INT8 dot products (DP4a, Shader Model 6.4): each dot4add_i8packed is four 8-bit
// multiplies and four adds. Eight independent accumulator chains per thread; each chain
// feeds its own result back in, so the compiler cannot fold the loop away.
// ---------------------------------------------------------------------------------------
const char* kDp4aShader = R"(
cbuffer C : register(b0) { uint iters; uint seed; uint2 pad; };
RWStructuredBuffer<int> outBuf : register(u0);
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint y = 0x01FF02FEu ^ seed;
    int a0 = int(id.x), a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3, a4 = a0 + 4, a5 = a0 + 5, a6 = a0 + 6, a7 = a0 + 7;
    [loop] for (uint i = 0; i < iters; ++i) {
        [unroll] for (uint k = 0; k < 4; ++k) {
            a0 = dot4add_i8packed(uint(a0), y, a0); a1 = dot4add_i8packed(uint(a1), y, a1);
            a2 = dot4add_i8packed(uint(a2), y, a2); a3 = dot4add_i8packed(uint(a3), y, a3);
            a4 = dot4add_i8packed(uint(a4), y, a4); a5 = dot4add_i8packed(uint(a5), y, a5);
            a6 = dot4add_i8packed(uint(a6), y, a6); a7 = dot4add_i8packed(uint(a7), y, a7);
        }
    }
    outBuf[id.x] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}
)";

class Dp4aKernel {
public:
    static constexpr UINT kThreads = 1u << 20;
    static constexpr double kOpsPerIter = 4.0 * 8.0 * 8.0; // 4 unrolled x 8 chains x 8 ops

    bool Init(Gpu12& g, std::string& why) {
        g_ = &g;
        D3D12_FEATURE_DATA_SHADER_MODEL sm{D3D_SHADER_MODEL_6_4};
        if (FAILED(g.dev->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof sm)) ||
            sm.HighestShaderModel < D3D_SHADER_MODEL_6_4) {
            why = "Shader Model 6.4 not supported";
            return false;
        }
        std::vector<std::uint8_t> code;
        if (!dxc_.Compile(kDp4aShader, L"cs_6_4", L"main", code, why)) {
            return false;
        }
        D3D12_ROOT_PARAMETER params[2]{};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[0].Constants.Num32BitValues = 4;
        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        D3D12_ROOT_SIGNATURE_DESC rs{};
        rs.NumParameters = 2;
        rs.pParameters = params;
        ComPtr<ID3DBlob> blob, error;
        if (FAILED(D3D12SerializeRootSignature(&rs, D3D_ROOT_SIGNATURE_VERSION_1, blob.Put(), error.Put())) ||
            FAILED(g.dev->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_ID3D12RootSignature,
                                              root_.PutVoid()))) {
            why = "Root signature failed";
            return false;
        }
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
        pd.pRootSignature = root_.Get();
        pd.CS = {code.data(), code.size()};
        out_ = g.Buffer(kThreads * 4ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        if (FAILED(g.dev->CreateComputePipelineState(&pd, IID_ID3D12PipelineState, pso_.PutVoid())) || !out_) {
            why = "INT8 pipeline failed";
            return false;
        }
        return true;
    }

    // GPU seconds for one dispatch of `iters` loop iterations (or < 0).
    double Run(UINT iters) {
        Gpu12& g = *g_;
        if (!g.Begin()) {
            return -1;
        }
        g.list->SetComputeRootSignature(root_.Get());
        g.list->SetPipelineState(pso_.Get());
        const UINT k[4] = {iters, ++seed_, 0, 0};
        g.list->SetComputeRoot32BitConstants(0, 4, k, 0);
        g.list->SetComputeRootUnorderedAccessView(1, out_->GetGPUVirtualAddress());
        g.list->EndQuery(g.queries.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
        g.list->Dispatch(kThreads / 256, 1, 1);
        g.list->EndQuery(g.queries.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
        g.list->ResolveQueryData(g.queries.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, g.readback.Get(), 0);
        if (!g.SubmitAndWait()) {
            return -1;
        }
        return g.ReadSeconds();
    }

    // Iterations so one dispatch takes about a quarter of a measurement chunk.
    UINT Calibrate() {
        UINT iters = 16;
        for (int i = 0; i < 12; ++i) {
            const double t = Run(iters);
            if (t <= 0) {
                return 0;
            }
            if (t > kChunkSeconds / 8 || iters >= (1u << 20)) {
                return std::max(1u, static_cast<UINT>(iters * (kChunkSeconds / 4) / t));
            }
            iters *= 4;
        }
        return iters;
    }

private:
    Dxc dxc_; // first: the compiler DLL is unloaded last
    Gpu12* g_ = nullptr;
    ComPtr<ID3D12RootSignature> root_;
    ComPtr<ID3D12PipelineState> pso_;
    ComPtr<ID3D12Resource> out_;
    UINT seed_ = 0;
};

bool Dp4aBench(Gpu12& g, const std::atomic<bool>& cancel, Sustained& out, std::string& detail) {
    Dp4aKernel k;
    if (!k.Init(g, detail)) {
        return false;
    }
    const UINT iters = k.Calibrate();
    if (iters == 0) {
        detail = "INT8 kernel failed";
        return false;
    }
    const double ops = static_cast<double>(Dp4aKernel::kThreads) * iters * Dp4aKernel::kOpsPerIter;
    detail = WithThousands(Dp4aKernel::kThreads) + " threads x " + WithThousands(iters * 32ULL) +
             " dot4add, Shader Model 6.4";
    return Sustain([&] { return std::pair<double, double>{k.Run(iters), ops}; }, kTargetSeconds, cancel, out);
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
        for (uint j = 0; j < 256; ++j) {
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
                                           static_cast<UINT>(std::size(fl)), D3D11_SDK_VERSION, dev.Put(), nullptr,
                                           ctx.Put()));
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

    // Spins (no sleeping: Windows sleeps can last 15 ms) until `q` has data.
    template <class T>
    bool Wait(ID3D11Query* q, T* data) {
        const auto start = std::chrono::steady_clock::now();
        while (ctx->GetData(q, data, sizeof(T), 0) != S_OK) {
            if (std::chrono::steady_clock::now() - start > std::chrono::seconds(30)) {
                return false;
            }
            std::this_thread::yield();
        }
        return true;
    }

    void WaitIdle() {
        D3D11_QUERY_DESC qd{D3D11_QUERY_EVENT, 0};
        ComPtr<ID3D11Query> q;
        if (SUCCEEDED(dev->CreateQuery(&qd, q.Put()))) {
            ctx->End(q.Get());
            ctx->Flush();
            BOOL done = FALSE;
            Wait(q.Get(), &done);
        }
    }

    // Seconds for `work`: GPU timestamps; the wall clock only when the timestamps are
    // missing or clearly wrong (more than 50 ms short), as on the WARP software renderer.
    template <class Work>
    double Time(Work&& work) {
        WaitIdle();
        const auto wallStart = std::chrono::steady_clock::now();
        D3D11_QUERY_DESC qd{D3D11_QUERY_TIMESTAMP_DISJOINT, 0};
        ComPtr<ID3D11Query> disjoint, t0, t1;
        dev->CreateQuery(&qd, disjoint.Put());
        qd.Query = D3D11_QUERY_TIMESTAMP;
        dev->CreateQuery(&qd, t0.Put());
        dev->CreateQuery(&qd, t1.Put());
        double gpu = -1;
        if (disjoint && t0 && t1) {
            ctx->Begin(disjoint.Get());
            ctx->End(t0.Get());
            work();
            ctx->End(t1.Get());
            ctx->End(disjoint.Get());
            ctx->Flush();
            D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj{};
            UINT64 a = 0, b = 0;
            if (Wait(disjoint.Get(), &dj) && Wait(t0.Get(), &a) && Wait(t1.Get(), &b) && !dj.Disjoint &&
                dj.Frequency != 0 && b > a) {
                gpu = static_cast<double>(b - a) / static_cast<double>(dj.Frequency);
            }
        } else {
            work();
            WaitIdle();
        }
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - wallStart).count();
        if (gpu <= 0 || wall - gpu > 0.05) {
            return wall;
        }
        return gpu;
    }
};

struct Consts {
    UINT a;
    float b;
    UINT pad[2];
};

// The FMA kernel: one dispatch of `iters` x 32 FMAs per thread.
struct FmaKernel {
    static constexpr UINT kGroups = 4096;
    static constexpr UINT kThreads = kGroups * 256;
    Gpu11& g;
    ComPtr<ID3D11ComputeShader> cs;
    ComPtr<ID3D11Buffer> out;
    ComPtr<ID3D11UnorderedAccessView> uav;

    explicit FmaKernel(Gpu11& gpu) : g(gpu) {
        cs = g.Shader(kFmaShader);
        out = g.Structured(4, kThreads, nullptr, true);
        if (out) {
            g.dev->CreateUnorderedAccessView(out.Get(), nullptr, uav.Put());
        }
    }
    bool Ok() const { return cs && uav; }
    void Bind(UINT iters, ComPtr<ID3D11Buffer>& cb) {
        Consts c{iters, 0.5f, {0, 0}};
        cb = g.Constants(&c, sizeof c);
        ID3D11Buffer* cbs[] = {cb.Get()};
        ID3D11UnorderedAccessView* uavs[] = {uav.Get()};
        g.ctx->CSSetShader(cs.Get(), nullptr, 0);
        g.ctx->CSSetConstantBuffers(0, 1, cbs);
        g.ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
    }
    // Picks iterations so one dispatch takes about kChunkSeconds.
    UINT Calibrate() {
        ComPtr<ID3D11Buffer> cb;
        Bind(256, cb);
        g.Time([&] { g.ctx->Dispatch(kGroups, 1, 1); }); // warm-up / shader compile
        const double probe = g.Time([&] { g.ctx->Dispatch(kGroups, 1, 1); });
        if (probe <= 0) {
            return 0;
        }
        return static_cast<UINT>(std::clamp(256.0 * kChunkSeconds / probe, 64.0, 262144.0));
    }
    double Run(UINT iters) {
        ComPtr<ID3D11Buffer> cb;
        Bind(iters, cb);
        return g.Time([&] { g.ctx->Dispatch(kGroups, 1, 1); });
    }
};

// Keeps the GPU busy so it reaches its boost clocks before anything is measured.
void WarmUp(Gpu11& g, const std::atomic<bool>& cancel) {
    FmaKernel k(g);
    if (!k.Ok()) {
        return;
    }
    const UINT iters = k.Calibrate();
    double total = 0;
    while (iters > 0 && total < kWarmupSeconds && !cancel.load()) {
        const double t = k.Run(iters);
        if (t <= 0) {
            return;
        }
        total += t;
    }
}

bool Fp32Bench(Gpu11& g, const std::atomic<bool>& cancel, Sustained& out, std::string& detail) {
    FmaKernel k(g);
    if (!k.Ok()) {
        return false;
    }
    const UINT iters = k.Calibrate();
    if (iters == 0) {
        return false;
    }
    detail = WithThousands(FmaKernel::kThreads) + " threads x " + WithThousands(iters * 32ULL) + " FMA";
    const double flops = static_cast<double>(FmaKernel::kThreads) * iters * 32.0 * 2.0;
    return Sustain([&] { return std::pair<double, double>{k.Run(iters), flops}; }, kTargetSeconds, cancel, out);
}

bool BandwidthBench(Gpu11& g, const std::atomic<bool>& cancel, Sustained& out) {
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
    run(2);
    const double one = run(4) / 4.0;
    if (one <= 0) {
        return false;
    }
    const UINT passes = static_cast<UINT>(std::clamp(kChunkSeconds / one, 1.0, 500.0));
    const double bytes = 2.0 * 16.0 * kCount * passes; // read + write
    return Sustain([&] { return std::pair<double, double>{run(passes), bytes}; }, kTargetSeconds, cancel, out);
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

class NBodySim {
public:
    NBodySim(Gpu11& g, ID3D11ComputeShader* cs, UINT n) : g_(g), cs_(cs), n_(n), init_(static_cast<std::size_t>(n) * 4) {
        UINT seed = 12345;
        for (float& v : init_) {
            seed = seed * 1664525u + 1013904223u;
            v = static_cast<float>(seed >> 8) / 16777216.0f * 2.0f - 1.0f;
        }
        for (UINT i = 0; i < n; ++i) {
            init_[static_cast<std::size_t>(i) * 4 + 3] = 1.0f; // mass
        }
        pos_ = g.Structured(16, n, init_.data(), false);
        acc_ = g.Structured(16, n, nullptr, true);
        Consts c{n, kEps2, {0, 0}};
        cb_ = g.Constants(&c, sizeof c);
        ok_ = pos_ && acc_ && cb_ && SUCCEEDED(g.dev->CreateShaderResourceView(pos_.Get(), nullptr, srv_.Put())) &&
              SUCCEEDED(g.dev->CreateUnorderedAccessView(acc_.Get(), nullptr, uav_.Put()));
    }
    bool Ok() const { return ok_; }
    double Run(UINT steps) {
        ID3D11ShaderResourceView* srvs[] = {srv_.Get()};
        ID3D11UnorderedAccessView* uavs[] = {uav_.Get()};
        ID3D11Buffer* cbs[] = {cb_.Get()};
        g_.ctx->CSSetShader(cs_, nullptr, 0);
        g_.ctx->CSSetShaderResources(0, 1, srvs);
        g_.ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
        g_.ctx->CSSetConstantBuffers(0, 1, cbs);
        return g_.Time([&] {
            for (UINT s = 0; s < steps; ++s) {
                g_.ctx->Dispatch(n_ / 256, 1, 1);
            }
        });
    }
    // Reads back 8 bodies and compares them with the CPU reference, so a driver that
    // skips work cannot produce a fake score.
    bool Validate() {
        D3D11_BUFFER_DESC sd{};
        sd.ByteWidth = 16 * 8;
        sd.Usage = D3D11_USAGE_STAGING;
        sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        ComPtr<ID3D11Buffer> staging;
        if (FAILED(g_.dev->CreateBuffer(&sd, nullptr, staging.Put()))) {
            return false;
        }
        D3D11_BOX box{0, 0, 0, 16 * 8, 1, 1};
        g_.ctx->CopySubresourceRegion(staging.Get(), 0, 0, 0, 0, acc_.Get(), 0, &box);
        D3D11_MAPPED_SUBRESOURCE m{};
        if (FAILED(g_.ctx->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &m))) {
            return false;
        }
        const auto* gpu = static_cast<const float*>(m.pData);
        bool valid = true;
        for (UINT b = 0; b < 8 && valid; ++b) {
            double ref[3];
            NBodyReference(init_, n_, b, kEps2, ref);
            for (int k = 0; k < 3; ++k) {
                valid = valid && std::fabs(gpu[b * 4 + k] - ref[k]) <= 1e-2 * (std::fabs(ref[k]) + 1.0);
            }
        }
        g_.ctx->Unmap(staging.Get(), 0);
        return valid;
    }
    double InteractionsPerStep() const { return static_cast<double>(n_) * n_; }

private:
    static constexpr float kEps2 = 0.01f;
    Gpu11& g_;
    ID3D11ComputeShader* cs_;
    UINT n_;
    std::vector<float> init_;
    ComPtr<ID3D11Buffer> pos_, acc_, cb_;
    ComPtr<ID3D11ShaderResourceView> srv_;
    ComPtr<ID3D11UnorderedAccessView> uav_;
    bool ok_ = false;
};

bool NBodyBench(Gpu11& g, const std::atomic<bool>& cancel, Sustained& out, UINT& bodies, bool& valid) {
    ComPtr<ID3D11ComputeShader> cs = g.Shader(kNBodyShader);
    if (!cs) {
        return false;
    }
    double t4k = -1;
    {
        NBodySim probe(g, cs.Get(), 4096);
        if (!probe.Ok()) {
            return false;
        }
        probe.Run(1);
        t4k = probe.Run(4) / 4.0;
    }
    if (t4k <= 0) {
        return false;
    }
    UINT n = 4096;
    for (UINT cand : {65536u, 32768u, 16384u, 8192u}) {
        const double scale = (static_cast<double>(cand) / 4096.0) * (static_cast<double>(cand) / 4096.0);
        if (t4k * scale < kChunkSeconds / 2) {
            n = cand;
            break;
        }
    }
    NBodySim sim(g, cs.Get(), n);
    if (!sim.Ok()) {
        return false;
    }
    const double one = sim.Run(1);
    if (one <= 0) {
        return false;
    }
    const UINT steps = static_cast<UINT>(std::clamp(kChunkSeconds / one, 1.0, 500.0));
    bodies = n;
    if (!Sustain([&] { return std::pair<double, double>{sim.Run(steps), sim.InteractionsPerStep() * steps}; },
                 kTargetSeconds, cancel, out)) {
        return false;
    }
    valid = sim.Validate();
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

void FormatOps(double ops, std::string& value, std::string& unit) {
    char buf[32];
    if (ops >= 1e12) {
        std::snprintf(buf, sizeof buf, "%.2f", ops / 1e12);
        unit = "TOPS";
    } else {
        std::snprintf(buf, sizeof buf, "%.1f", ops / 1e9);
        unit = "GOPS";
    }
    value = buf;
}

int PeakPercent(const BenchResult& r) {
    if (!r.ok || r.peak <= 0 || r.number <= 0) {
        return -1;
    }
    return static_cast<int>(r.number / r.peak * 100.0 + 0.5);
}

std::vector<BenchResult> RunBenchmarks(const AdapterInfo& info, const BenchProgress& progress,
                                       const std::atomic<bool>& cancel) {
    IDXGIAdapter1* adapter = info.adapter.Get();
    std::vector<BenchResult> out;
    ClockSampler sampler(info);
    g_sampler = &sampler;
    struct Reset {
        ~Reset() { g_sampler = nullptr; }
    } resetSampler;
    NvmlStatic spec;
    const bool haveSpec = Nvml::Instance().ReadStatic(info, spec) && spec.cores > 0;
    // Theoretical peak for the clocks seen during the last sustained test.
    const auto setPeak = [&](BenchResult& r, double peak, bool bandwidth) {
        if (peak <= 0 || !r.ok) {
            return;
        }
        const double mhz = bandwidth ? sampler.MemMHz() : sampler.GpuMHz();
        std::string v, u;
        if (bandwidth) {
            r.peak = peak / 1e9;
            char buf[32];
            std::snprintf(buf, sizeof buf, "%.0f", r.peak);
            v = buf;
            u = "GB/s";
        } else {
            r.peak = peak;
            FormatFlops(peak, v, u);
        }
        r.peakNote = "of " + v + " " + u + " peak at " + WithThousands(static_cast<unsigned long long>(mhz + 0.5)) +
                     (bandwidth ? " MHz memory" : " MHz");
    };
    // Board power seen during the last sustained test.
    const auto setPower = [&](BenchResult& r) {
        r.avgW = sampler.AvgW();
        r.peakW = sampler.PeakW();
    };
    const auto step = [&](const char* stage, int pct) {
        if (progress) {
            progress(stage, pct);
        }
        return !cancel.load();
    };

    Gpu11 g11;
    const bool ok11 = g11.Init(adapter);
    if (!step("Warming up the GPU (boost clocks)", 2)) {
        return out;
    }
    if (ok11) {
        WarmUp(g11, cancel);
    }

    // --- Tensor / neural (DirectML) ---
    double fp16 = 0, fp32 = 0;
    {
        Gpu12 g12;
        DmlLibrary dml;
        const bool ok12 = g12.Init(adapter);
        if (!step("Tensor / neural: FP16 matrix multiply (DirectML)", 12)) {
            return out;
        }
        Sustained s;
        UINT n = 0;
        if (ok12 && GemmBench(g12, dml, GemmKind::Fp16, cancel, s, n)) {
            fp16 = s.rate;
            BenchResult r{"fp16-gemm", "Tensor / neural (FP16 matrix multiply)", "", "", "", fp16, true, 0, {}, 0, 0};
            FormatFlops(fp16, r.value, r.unit);
            r.detail = std::to_string(n) + "\xC2\xB3 GEMM, " + SustainedDetail(s) + ", DirectML " + dml.version;
            if (haveSpec) {
                setPeak(r, PeakTensorFp16(spec.cores, spec.architecture, sampler.GpuMHz()), false);
            }
            setPower(r);
            out.push_back(r);
        } else {
            out.push_back(Failed("fp16-gemm", "Tensor / neural (FP16 matrix multiply)",
                                 ok12 ? "DirectML could not run FP16 GEMM" : "No Direct3D 12 device"));
        }
        if (!step("Neural baseline: FP32 matrix multiply (DirectML)", 30)) {
            return out;
        }
        if (ok12 && GemmBench(g12, dml, GemmKind::Fp32, cancel, s, n)) {
            fp32 = s.rate;
            BenchResult r{"fp32-gemm", "Neural baseline (FP32 matrix multiply)", "", "", "", fp32, true, 0, {}, 0, 0};
            FormatFlops(fp32, r.value, r.unit);
            r.detail = std::to_string(n) + "\xC2\xB3 GEMM, " + SustainedDetail(s) + ", DirectML " + dml.version;
            if (haveSpec) {
                setPeak(r, PeakFp32(spec.cores, sampler.GpuMHz()), false);
            }
            setPower(r);
            out.push_back(r);
        } else {
            out.push_back(Failed("fp32-gemm", "Neural baseline (FP32 matrix multiply)", "DirectML could not run FP32 GEMM"));
        }
        // --- INT8 (quantised AI): matrix multiply through DirectML, and shader DP4a ---
        double int8Mm = 0, int8Dp4a = 0;
        if (!step("INT8 matrix multiply (DirectML)", 38)) {
            return out;
        }
        if (ok12 && GemmBench(g12, dml, GemmKind::Int8, cancel, s, n)) {
            int8Mm = s.rate;
            BenchResult r{"int8-gemm", "INT8 matrix multiply (DirectML)", "", "", "", int8Mm, true, 0, {}, 0, 0};
            FormatOps(int8Mm, r.value, r.unit);
            r.detail = std::to_string(n) + "\xC2\xB3 INT8 \xE2\x86\x92 INT32, " + SustainedDetail(s) + ", DirectML " +
                       dml.version;
            if (haveSpec) {
                setPeak(r, PeakTensorInt8(spec.cores, spec.architecture, sampler.GpuMHz()), false);
            }
            setPower(r);
            out.push_back(r);
        } else {
            out.push_back(Failed("int8-gemm", "INT8 matrix multiply (DirectML)",
                                 ok12 ? "DirectML could not run INT8 matrix multiply" : "No Direct3D 12 device"));
        }
        if (!step("INT8 dot products (DP4a)", 44)) {
            return out;
        }
        std::string dp4aDetail;
        if (ok12 && Dp4aBench(g12, cancel, s, dp4aDetail)) {
            int8Dp4a = s.rate;
            BenchResult r{"int8-dp4a", "INT8 dot products (DP4a shader)", "", "", "", int8Dp4a, true, 0, {}, 0, 0};
            FormatOps(int8Dp4a, r.value, r.unit);
            r.detail = dp4aDetail + ", " + SustainedDetail(s);
            if (haveSpec) {
                setPeak(r, PeakInt8Dp4a(spec.cores, spec.architecture, sampler.GpuMHz()), false);
            }
            setPower(r);
            out.push_back(r);
        } else {
            out.push_back(Failed("int8-dp4a", "INT8 dot products (DP4a shader)",
                                 dp4aDetail.empty() ? "INT8 shader failed" : dp4aDetail));
        }
        if (int8Mm > 0 && int8Dp4a > 0) {
            // Tell the user whether DirectML's INT8 reached the Tensor cores.
            for (BenchResult& r : out) {
                if (r.id == "int8-gemm") {
                    r.detail += int8Mm > 1.8 * int8Dp4a ? "; faster than DP4a: Tensor cores / matrix engines"
                                                         : "; not faster than DP4a: no INT8 matrix engines used";
                }
            }
        }

        if (fp16 > 0 && fp32 > 0) {
            BenchResult r{"tensor-speedup", "Tensor speed-up (FP16 vs FP32)", "", "x", "", fp16 / fp32, true, 0, {}, 0, 0};
            char buf[32];
            std::snprintf(buf, sizeof buf, "%.1f", fp16 / fp32);
            r.value = buf;
            r.detail = fp16 / fp32 >= 2.5 ? "FP16 runs on Tensor cores / matrix engines"
                                          : "No large FP16 gain: no matrix engines used";
            out.push_back(r);
        }
    }

    // --- D3D11 compute ---
    if (!step("FP32 shader compute", 54)) {
        return out;
    }
    Sustained s;
    std::string detail;
    if (ok11 && Fp32Bench(g11, cancel, s, detail)) {
        BenchResult r{"fp32-compute", "FP32 shader compute", "", "", detail + ", " + SustainedDetail(s), s.rate, true, 0, {}, 0, 0};
        FormatFlops(s.rate, r.value, r.unit);
        if (haveSpec) {
            setPeak(r, PeakFp32(spec.cores, sampler.GpuMHz()), false);
        }
        setPower(r);
        out.push_back(r);
    } else {
        out.push_back(Failed("fp32-compute", "FP32 shader compute", ok11 ? "Compute shader failed" : "No Direct3D 11 device"));
    }
    if (!step("Memory bandwidth", 70)) {
        return out;
    }
    if (ok11 && BandwidthBench(g11, cancel, s)) {
        char buf[32];
        std::snprintf(buf, sizeof buf, "%.1f", s.rate / 1e9);
        BenchResult r{"bandwidth", "Memory bandwidth", buf, "GB/s", "128 MB read + write, " + SustainedDetail(s),
                      s.rate / 1e9, true, 0, {}, 0, 0};
        if (haveSpec && spec.busWidth > 0) {
            setPeak(r, PeakBandwidth(sampler.MemMHz(), spec.busWidth), true);
        }
        setPower(r);
        out.push_back(r);
    } else {
        out.push_back(Failed("bandwidth", "Memory bandwidth", "Compute shader failed"));
    }
    if (!step("Physics simulation (N-body)", 85)) {
        return out;
    }
    UINT bodies = 0;
    bool valid = true;
    const bool ran = ok11 && NBodyBench(g11, cancel, s, bodies, valid);
    if (ran && !valid) {
        out.push_back(Failed("nbody", "Physics simulation (N-body gravity)",
                             "Result check failed: the driver returned wrong forces"));
    } else if (ran) {
        const double flops = s.rate * 20.0; // standard N-body convention: 20 FLOPs per interaction
        BenchResult r{"nbody", "Physics simulation (N-body gravity)", "", "", "", flops, true, 0, {}, 0, 0};
        FormatFlops(flops, r.value, r.unit);
        char buf[96];
        std::snprintf(buf, sizeof buf, "%.1f G interactions/s, %s bodies, ", s.rate / 1e9, WithThousands(bodies).c_str());
        r.detail = buf + SustainedDetail(s);
        if (haveSpec) {
            setPeak(r, PeakFp32(spec.cores, sampler.GpuMHz()), false);
        }
        setPower(r);
        out.push_back(r);
    } else {
        out.push_back(Failed("nbody", "Physics simulation (N-body gravity)", "Compute shader failed"));
    }
    step("Done", 100);
    return out;
}

} // namespace ss
