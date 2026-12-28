#pragma once

// nx P4b: lightweight in-game debug menu (toggle with R3 + Minus since G216) and optional performance HUD.
// G204: also a quick menu for players (resolution, HUD, shadows and effects); either menu can be turned off.
// Zero GPU/CPU cost when both menu and HUD are hidden; ~390 KiB RGBA8 texture when visible.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace cafe::host::nx {

constexpr uint32_t kDebugOverlayW = 480;
constexpr uint32_t kDebugOverlayH = 448; // G159/G183: 400 -> 448 for GPU phase switches


// Shadow quality modes (P8a/G183/G184d): 0 = Full, 1 = Half-Rate (30 Hz), 2 = Off, 3 = Chars Only, 4 = Low (256px).
constexpr int kShadowModeCount = 5;
inline const char* shadow_mode_name(int idx) {
    switch (idx) {
    case 1: return "Half-Rate (30Hz)";
    case 2: return "Off";
    case 3: return "Chars Only";
    case 4: return "Low (256px)";
    default: return "Full";
    }
}

// Resolution presets (scaling factor applied to 720p-derived render targets).
// 0 = Auto (1.0x, title's own dynamic width), 1 = 360p, 2 = 480p, 3 = 540p, 4 = 720p, 5 = 900p, 6 = 1080p.
constexpr int kResPresetCount = 7;
inline const char* res_preset_name(int idx) {
    switch (idx) {
    case 1: return "360p (0.50x)";
    case 2: return "480p (0.67x)";
    case 3: return "540p (0.75x)";
    case 4: return "720p (1.00x)";
    case 5: return "900p (1.25x)";
    case 6: return "1080p (1.50x)";
    default: return "Auto (1.00x)";
    }
}
inline float res_preset_scale(int idx) {
    switch (idx) {
    case 1: return 0.50f;
    case 2: return 480.0f / 720.0f;
    case 3: return 0.75f;
    case 4: return 1.00f;
    case 5: return 1.25f;
    case 6: return 1.50f;
    default: return 1.00f;
    }
}

struct DebugState {
    std::atomic<bool> menu_open{false};
    // G204: which R3 menus exist (settings.ini [game] QuickMenu / DebugMenu: TTT2_NX_QUICK_MENU, TTT2_NX_DEBUG_MENU).
    // R3 + Minus (G216) opens the quick one when it exists (its last row opens the full one, if that exists too), else the full one.
    std::atomic<bool> quick_menu_allowed{true};
    std::atomic<bool> debug_menu_allowed{true};
    std::atomic<bool> quick_open{false}; // the open menu is the quick one
    std::atomic<int> quick_cursor{0};
    std::atomic<bool> hud_enabled{true};
    std::atomic<bool> bilinear{true};
    std::atomic<int> res_preset{0};
    std::atomic<int> shadow_mode{0};
    // S3-W: OFF = the renderer's P8c skip (864x480 color-only draws replaced by a black clear). The native way
    // (clearing PostFilter bit 0x04 in sub_04E944B0) blacks the 3D scene in most stages (G116, G119): removed.
    std::atomic<bool> bloom_enabled{true};
    std::atomic<bool> dof_enabled{true};          // S3-U: OFF clears native PostFilter bit 0x01 (a GPU blur pass, no draw-count change)
    std::atomic<bool> light_shafts_enabled{true}; // S3-R: native PostFilter bit 4 (SunShaft)
    std::atomic<bool> heat_haze_enabled{true};    // S3-R: native PostFilter bit 1 (HeatHaze)
    std::atomic<bool> weather_enabled{true};      // S3-R: StageParticleMT emitter updates (rain/petals)
    std::atomic<bool> state_cache{true};
    std::atomic<bool> hw_comp{true};
    std::atomic<bool> gpu_timing{false};
    // G143 (PAINT): the GamePad's touch screen from a pointer: the controller's gyro moves it, ZL or ZR held touches,
    // L3 centres it. Menu item and [dev] TTT2_NX_POINTER=on. Handheld, the console's touch screen always works.
    std::atomic<bool> pointer_mode{true}; // G148 b
    std::atomic<float> pointer_gain{12.0f}; // screen widths per turn of the controller (TTT2_NX_POINTER_GAIN)
    std::atomic<bool> pointer_invert_x{false}, pointer_invert_y{false}; // TTT2_NX_POINTER_INVERT=x|y|xy
    // Read by the renderer to draw the pointer (0..1, top-left origin) while pointer_mode is on.
    std::atomic<float> pointer_x{0.5f}, pointer_y{0.5f};
    std::atomic<bool> pointer_down{false};
    // G144 a: Customize -> PAINT is open (entered/left by the archive entries the title reads, see input.cpp), and
    // the pointer really in use (pointer_mode, PAINT open and the console docked). TTT2_NX_PAINT_GATE=0: as G143.
    std::atomic<bool> paint_active{false};
    std::atomic<bool> pointer_active{false};
    // G153: renderer switches changeable live from the menu. The renderer parses settings.ini at start-up, publishes
    // its values here and reads them back every frame. They act per draw or per texture bind (a texture already
    // bound keeps its way until it is bound again).
    std::atomic<int> feedback_copy{1};           // 0 once, 1 ps, 2 draw (TTT2_NX_FEEDBACK_COPY)
    std::atomic<bool> blocks_from_targets{true}; // TTT2_NX_BLOCKS
    std::atomic<bool> keep_gpu_tex{true};        // TTT2_NX_KEEP_GPU_TEX
    std::atomic<bool> depth_part{true};          // TTT2_NX_DEPTH_PART
    std::atomic<bool> target_1d{true};           // TTT2_NX_TARGET_1D
    std::atomic<bool> skip_stream_out{false};    // TTT2_NX_SKIP_SO
    std::atomic<bool> alpha_test8{true};         // G153 f: TTT2_NX_ALPHA8 (needs dkc51's shaders)
    std::atomic<bool> fast_surface_copy{true};   // G159 C1: TTT2_NX_FAST_COPYSURF (GX2CopySurface on the CPU by rows; on since G160)
    std::atomic<bool> skip_inert{false};         // G159 C5: TTT2_NX_SKIP_INERT (draws that write nothing)
    std::atomic<bool> lazy_barrier{false};        // G183 G1: TTT2_NX_LAZY_BARRIER (defer DkBarrier_Full until resource used)
    std::atomic<bool> fxaa{false};               // G183 AA: TTT2_NX_FXAA (single-pass FXAA in present)
    std::atomic<bool> gsr1{false};               // Snapdragon GSR 1 single-pass spatial upscaler in present()
    std::atomic<bool> native_find{true};         // G161: TTT2_NX_NATIVE_FIND (sub_08D27390 in native, nx_hot_funcs.cpp); on since G163 (b23-1: 1000 console hotchecks, 0 bad)
    std::atomic<bool> native_eval{true};         // G163: TTT2_NX_NATIVE_EVAL (sub_089BA02C/sub_089B9EA4 in native)
    std::atomic<bool> leaf_inline{true};         // G163: TTT2_NX_LEAF_INLINE (one-instruction virtual callees run in line)
    // G153: skip the draws of the k-th distinct PS seen since this was turned on (0: off). It runs the live draw
    // diagnostic's category 8 (all draws, diag.h); the ZL + R3 diagnostic, when on, wins. Published by the renderer:
    // how many PS it has seen, the chosen one's key and the draws skipped (cumulative).
    std::atomic<int> skip_ps{0};
    std::atomic<bool> skip_ps_group{false}; // on: PS #k to #k+9 (to find the group quickly, then one by one)
    std::atomic<uint32_t> ps_seen{0};
    std::atomic<uint64_t> skip_ps_key{0};
    std::atomic<uint64_t> skip_ps_draws{0};
    std::atomic<int> cursor{0};
    std::atomic<uint32_t> dirty_gen{1};

    // Live telemetry updated by renderer (0.5 s) and heartbeat thread (1.0 s).
    std::atomic<uint32_t> fps_x10{0};
    std::atomic<uint32_t> draws_per_frame{0};
    std::atomic<uint32_t> rec_us_x10{0};
    std::atomic<uint32_t> gpu_busy_us{0};
    std::atomic<uint32_t> gpu_idle_us{0};
    std::atomic<uint32_t> scene_w{0};
    std::atomic<uint32_t> scene_h{0};
    std::atomic<int> core_pct[4]{{0}, {0}, {0}, {-1}};
    std::atomic<uint32_t> cpu_mhz{0};
    std::atomic<uint32_t> gpu_mhz{0};
    std::atomic<uint32_t> emc_mhz{0};
    std::atomic<uint32_t> ram_used_mb{0};
    std::atomic<uint32_t> ram_total_mb{0};
};

DebugState& debug_state();

// Reads initial settings from [dev] env vars (TTT2_NX_BILINEAR, TTT2_NX_RES, TTT2_NX_HUD, ...).
void debug_menu_init();

// Called from input_poll() with raw Switch buttons (HidNpadButton_*).
// Returns true when the debug menu consumed the input (do not forward to the title).
bool debug_menu_handle_input(uint64_t held_buttons, bool combo = false); // combo: ZL + R3 held (S2-T)

// Renders either the compact HUD (top strip) or the full menu into `rgba` (kDebugOverlayW x kDebugOverlayH x 4).
// Returns height in pixels actually drawn (0 if neither HUD nor menu is visible).
uint32_t debug_menu_render(uint8_t* rgba);

// G153: every menu switch and its value on one line ("Res:540p (0.75x) Shd:Off ..."), for the periodic log line.
void live_switch_summary(char* out, size_t size);

} // namespace cafe::host::nx
