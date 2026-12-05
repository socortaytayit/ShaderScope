// ShaderScope — GPU benchmarks: tensor/neural (DirectML GEMM), FP32 compute, memory
// bandwidth and an N-body physics simulation.
#pragma once

#include <windows.h>
#include <dxgi1_6.h>

#include <atomic>
#include <functional>
#include <string>
#include <vector>

#include "gpu_info.h"

namespace ss {

struct BenchResult {
    std::string id;      // stable key: "fp16-gemm", "fp32-gemm", "tensor-speedup", ...
    std::string name;    // "Tensor / neural (FP16 matrix multiply)"
    std::string value;   // "12.4"
    std::string unit;    // "TFLOPS"
    std::string detail;  // "4096 x 4096 x 4096 · DirectML 1.15.4 · 20 runs"
    double number = 0;   // value as a number, for bars and comparisons
    bool ok = false;     // false: value holds the reason it could not run
    double peak = 0;     // theoretical peak in the same unit as `number` (0 = unknown)
    std::string peakNote; // "of 59.3 TFLOPS peak at 1,932 MHz"
    double avgW = 0;      // average board power during the test (NVML; 0 = unknown)
    double peakW = 0;     // highest board power sample during the test
};

// stage text and 0-100 progress
using BenchProgress = std::function<void(const std::string& stage, int percent)>;

// Runs every benchmark on one adapter. Blocking: call it from a worker thread.
// Each test sizes itself so a single GPU submission stays well under the Windows
// GPU timeout (2 s), so it is safe on slow and software adapters too.
// Theoretical peaks use the clocks NVML reports while each test runs, and board power is
// sampled the same way (NVIDIA only).
std::vector<BenchResult> RunBenchmarks(const AdapterInfo& adapter, const BenchProgress& progress,
                                       const std::atomic<bool>& cancel);

// "87% of peak" style percentage, or -1 when the peak is unknown.
int PeakPercent(const BenchResult& r);

// Formats GFLOP/s as "6.45 TFLOPS" style value + unit.
void FormatFlops(double flopsPerSecond, std::string& value, std::string& unit);
// "25.8" + "TOPS" (integer operations per second).
void FormatOps(double opsPerSecond, std::string& value, std::string& unit);

} // namespace ss
