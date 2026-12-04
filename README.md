# ShaderScope

A GPU and DirectX feature inspector and benchmark for Windows, in the spirit of GPU-Z,
focused on **everything DirectX 12 can tell you**, including the **newest shader models**,
with a modern dark dashboard UI drawn with Direct2D.

GPU-Z and dxdiag query the D3D12 runtime built into Windows, which stops at Shader Model 6.8.
ShaderScope bundles the **DirectX 12 Agility SDK 1.621** runtime, so it reports what your
driver really supports: **Shader Model 6.10**, LinAlg matrix (neural rendering), variable
groupshared memory and the rest of the 2026 feature set. It probes up to Shader Model 7.15,
so a newer Agility SDK can be dropped into the `D3D12` folder without rebuilding.

## Tabs

| Tab | What it shows |
|---|---|
| **Overview** | GPU card with architecture, board partner, driver and badges (DirectX 12 Ultimate, shader model, raytracing, Resizable BAR), stat tiles (VRAM, shaders, clock, bus) and live bars (temperature, load, power, VRAM), then: name, vendor, device/subsystem IDs, memory, driver version and date (plus the NVIDIA marketing version), PCIe link (current and maximum), DirectX support, shader model, DXR/mesh/VRS/sampler feedback/work graphs/LinAlg tiers, Resizable BAR, hardware-accelerated GPU scheduling. NVIDIA: BIOS, CUDA compute capability, cores, bus width, clocks, power limits (NVML) |
| **Sensors** | Live tiles with bars and min/max: GPU/memory/video clock, temperature, fan, board power, GPU/memory controller/encoder/decoder load, VRAM, PCIe link, P-state (NVIDIA via NVML), plus 3D/compute/copy/video engine load and dedicated/shared memory for **any** vendor (Windows GPU performance counters) |
| **DirectX 12** | Every `D3D12_OPTIONS` through `OPTIONS22` and the 1.62x features: architecture, raytracing, SER, mesh shaders, VRS, work graphs, execute indirect, shader ops and wave sizes, Wave MMA, 64-bit atomics, resource binding/heaps, descriptor heap limits, rasterization, enhanced barriers, fence barriers, async command lists, shader cache, partial graphics programs, dump files, DebugBreak |
| **Shader Model** | Highest shader model, every version from 6.0 to 6.10 with its headline features, and the Shader Model 6.10 feature set |
| **Video** | Every hardware decode profile the driver reports (H.264, HEVC 8/10/12-bit, 4:2:2, 4:4:4, VP9, AV1, ...) with its maximum resolution, and H.264/HEVC/AV1 hardware encode |
| **DirectX 11** | Feature level, threading, 11.1-11.4 options |
| **Displays** | Each monitor: name, connection (HDMI/DisplayPort), resolution, refresh rate, bit depth, HDR state, luminance; variable refresh (tearing) support |
| **Benchmark** | **Tensor / neural**: FP16 matrix multiply through DirectML (Tensor cores / matrix engines where present) vs FP32, with the Tensor speed-up; **FP32 shader compute** (TFLOPS); **memory bandwidth** (GB/s); **physics simulation**: all-pairs N-body gravity (GFLOPS, interactions/s), checked against a CPU reference. A 3-second warm-up brings the GPU to boost clocks, then each test is measured for about 3 seconds of GPU time (about 30 seconds in all) and shows its run-to-run spread; each GPU submission stays far below the Windows GPU timeout. Every tile shows its share of the theoretical peak at the measured clock and, on NVIDIA, the **board power** during the test (average, peak and GFLOPS per watt); the run's peak power is compared with the card's power limit, so power throttling is visible |

Values are coloured: green = supported, red = not supported, grey = not reported by the driver.
**Ctrl+C** copies the current tab as text, **Ctrl+Tab** switches tabs, **F5** refreshes, and
**Save Report** writes everything (with benchmark results, if run) to a text file.

### Watch window

**Watch it live** on the Benchmark tab opens a separate window with two real-time scenes and a
HUD with FPS, GPU time per frame, TFLOPS, GPU clock, watts, temperature and load:

* **Galaxy** (physics): two disk galaxies collide, merge and throw out tidal tails. Every body
  pulls on every other body each step, using the same tiled N-body kernel as the benchmark
  (Direct3D 11 compute), drawn as glowing particles. 32,768 bodies by default (`+`/`-`: 4,096
  to 131,072), drag to rotate, mouse wheel to zoom.
* **Neural art** (AI): a small neural network (8 inputs, 7 layers of 128, 4 outputs) computes
  every pixel, about 100 GFLOP per frame in FP16 matrix multiplies through DirectML, on Tensor
  cores where the GPU has them. `P` changes the palette, `N` makes a new network.

Keys: `1`/`2` scene, `Space` pause, `R` restart, `F11` full screen, `Esc` close.

Windows has no live counter for Tensor-core activity, so ShaderScope shows Tensor use through
the FP16 vs FP32 matrix-multiply speed-up in the Benchmark tab.

## Usage

Download `ShaderScope-win64.zip` from the latest **Actions** run (Artifacts) or **Releases**,
extract it, keep the `D3D12` folder and `DirectML.dll` next to `ShaderScope.exe`, and run it.
No install needed.

Command line:

| Option | Meaning |
|---|---|
| `--report <file>` | Write a text report of every GPU and exit |
| `--benchmark <file>` | Run the benchmarks on every GPU, write the results and exit |
| `--capture <folder>` | Save a PNG of every tab and exit (with `--with-benchmark`, also one of each Watch scene) |
| `--with-benchmark` | With `--capture`: run the benchmark first |
| `--gpu <n>` | Start on adapter *n* (0 = first) |
| `--include-software` | Also list the WARP software adapter |

## Requirements

* Windows 10 21H2 or Windows 11, 64-bit.
* Shader Model 6.10 needs a driver that exposes it (December 2026: NVIDIA developer driver
  635.05, AMD Agility SDK Retail Edition 26.20.12.04, Intel Beta 32.0.101.9261).
* NVIDIA sensors use `nvml.dll`, which ships with the NVIDIA driver. Other vendors get the
  Windows performance-counter sensors.

## Building

CMake 3.24+ and Visual Studio 2022 or newer (or MinGW-w64). The Agility SDK 1.621 and
DirectML 1.15.4 NuGet packages are downloaded and hash-checked automatically.

```
cmake -S . -B build -A x64
cmake --build build --config Release
cmake --install build --config Release --prefix dist/ShaderScope
```

The code is ISO C++20 (`CMAKE_CXX_EXTENSIONS OFF`) and builds warning-free with
`/permissive- /W4 /WX` (MSVC) and `-Wall -Wextra -Wpedantic -Werror` (MinGW).

CI runs on every push: unit tests (Linux), an MSVC build with a full text-report check, a
benchmark run and a screenshot of every tab on the Windows runner, and a strict MinGW build.

## License

MIT. Copyright (c) 2026 Socor Taytay IT (Prince Harold Llego, Christopher Balag). See [LICENSE](LICENSE).
ShaderScope is not affiliated with TechPowerUp or GPU-Z.
