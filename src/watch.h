// ShaderScope — "Watch" window: live visualisations of what the benchmark measures.
//   Galaxy     : two colliding disk galaxies, an all-pairs N-body simulation that uses the
//                same tiled gravity kernel as the physics benchmark (Direct3D 11 compute),
//                drawn as glowing particles.
//   Neural art : every pixel computed by a small neural network (8 GEMMs per frame,
//                FP16, DirectML, Tensor cores where the GPU has them).
#pragma once

#include <string>

#include "gpu_info.h"

namespace ss {

enum class WatchScene { Galaxy = 0, Neural = 1 };

// Opens the Watch window on its own thread (or brings it forward and switches scene).
void OpenWatch(const AdapterInfo& adapter, WatchScene scene);
// Closes the window, if open, and waits for its thread.
void CloseWatch();
// Renders one scene offscreen at 1280 x 720 (simulating a few seconds first) and saves it
// as a PNG, HUD included. Used by --capture.
bool CaptureWatch(const AdapterInfo& adapter, WatchScene scene, const std::wstring& pngPath, std::string& why);

} // namespace ss
