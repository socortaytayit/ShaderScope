// ShaderScope — GPU benchmarks: tensor/neural (DirectML GEMM), FP32 compute, memory
// bandwidth and an N-body physics simulation.
#pragma once

#include <windows.h>
#include <dxgi1_6.h>

#include <atomic>
#include <functional>
#include <string>
#include <vector>

namespace ss {

struct BenchResult {
    std::string id;      // stable key: "fp16-gemm", "fp32-gemm", "tensor-speedup", ...
    std::string name;    // "Tensor / neural (FP16 matrix multiply)"
    std::string value;   // "12.4"
    std::string unit;    // "TFLOPS"
    std::string detail;  // "4096 x 4096 x 4096 · DirectML 1.15.4 · 20 runs"
    double number = 0;   // value as a number, for bars and comparisons
    bool ok = false;     // false: value holds the reason it could not run
};

// stage text and 0-100 progress
using BenchProgress = std::function<void(const std::string& stage, int percent)>;

// Runs every benchmark on one adapter. Blocking: call it from a worker thread.
// Each test sizes itself so a single GPU submission stays well under the Windows
// GPU timeout (2 s), so it is safe on slow and software adapters too.
std::vector<BenchResult> RunBenchmarks(IDXGIAdapter1* adapter, const BenchProgress& progress,
                                       const std::atomic<bool>& cancel);

// Formats GFLOP/s as "6.45 TFLOPS" style value + unit.
void FormatFlops(double flopsPerSecond, std::string& value, std::string& unit);

} // namespace ss
