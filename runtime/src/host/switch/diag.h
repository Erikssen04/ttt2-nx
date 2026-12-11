#pragma once

// nx F2.5n: live draw diagnostic, set from the controller (host/switch/input.cpp) and read by the deko3d renderer
// once per frame. Hold ZL + R3 (right stick pressed): D-pad right cycles the category, up/down the PS index inside
// it (0: all the category's draws; k: only those of the k-th distinct PS seen in it), left dumps the targets (F2.5p;
// A in F2.5o). Category 7 (F2.5p): the index is a shader variant number instead (variants/<ps>_<key>_<n>.dksh).
// The title gets no input from that controller while the two are held.

#include <atomic>
#include <cstdint>

namespace cafe::host::nx {

// G153: category 8 = every draw (the debug menu's Skip PS runs it); index up to 255 (a combat frame has 100-200 PS).
constexpr uint32_t kDiagCategories = 9; // 0 normal ... 8 (see gpu/deko3d/renderer.cpp, diag_names)
constexpr uint32_t kDiagMaxIndex = 255;

// Bits 0-7: category; bits 8-15: PS index (0: all).
inline std::atomic<uint32_t> g_draw_diag{0};
inline std::atomic<bool> g_diag_combo{false};
// F2.5o: ZL + R3 + D-pad left (F2.5p; A before): each press asks the renderer to dump the render targets of the frame to logs/dumps/.
inline std::atomic<uint32_t> g_dump_request{0}; // ZL + R3 held right now (the renderer shows a blue square)
// S2-R: ZL + R3 + D-pad down: each press stops the frame trace when it runs as a ring (TTT2_NX_FRAME_TRACE=<s>:0:ring).
inline std::atomic<uint32_t> g_trace_stop{0};

} // namespace cafe::host::nx
