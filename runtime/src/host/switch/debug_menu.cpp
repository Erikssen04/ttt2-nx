#include "host/switch/debug_menu.h"
#include "host/switch/input.h"

#include <switch.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <thread>

namespace cafe::host::nx {
namespace {

// Minimal 8x8 bitmap font for ASCII 32..126 (public domain 8x8 basic font).
constexpr uint8_t kFont8x8[95][8] = {
    {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00}, // ' '
    {0x18,0x3C,0x3C,0x18,0x18,0x00,0x18,0x00}, // '!'
    {0x36,0x36,0x00,0x00,0x00,0x00,0x00,0x00}, // '"'
    {0x36,0x36,0x7F,0x36,0x7F,0x36,0x36,0x00}, // '#'
    {0x0C,0x3E,0x03,0x1E,0x30,0x1F,0x0C,0x00}, // '$'
    {0x00,0x63,0x33,0x18,0x0C,0x66,0x63,0x00}, // '%'
    {0x1C,0x36,0x1C,0x6E,0x3B,0x33,0x6E,0x00}, // '&'
    {0x06,0x06,0x03,0x00,0x00,0x00,0x00,0x00}, // '''
    {0x18,0x0C,0x06,0x06,0x06,0x0C,0x18,0x00}, // '('
    {0x06,0x0C,0x18,0x18,0x18,0x0C,0x06,0x00}, // ')'
    {0x00,0x66,0x3C,0xFF,0x3C,0x66,0x00,0x00}, // '*'
    {0x00,0x0C,0x0C,0x3F,0x0C,0x0C,0x00,0x00}, // '+'
    {0x00,0x00,0x00,0x00,0x00,0x0C,0x0C,0x06}, // ','
    {0x00,0x00,0x00,0x3F,0x00,0x00,0x00,0x00}, // '-'
    {0x00,0x00,0x00,0x00,0x00,0x0C,0x0C,0x00}, // '.'
    {0x60,0x30,0x18,0x0C,0x06,0x03,0x01,0x00}, // '/'
    {0x3E,0x63,0x73,0x7B,0x6F,0x67,0x3E,0x00}, // '0'
    {0x0C,0x0E,0x0C,0x0C,0x0C,0x0C,0x3F,0x00}, // '1'
    {0x1E,0x33,0x30,0x1C,0x06,0x33,0x3F,0x00}, // '2'
    {0x1E,0x33,0x30,0x1C,0x30,0x33,0x1E,0x00}, // '3'
    {0x38,0x3C,0x36,0x33,0x7F,0x30,0x78,0x00}, // '4'
    {0x3F,0x03,0x1F,0x30,0x30,0x33,0x1E,0x00}, // '5'
    {0x1C,0x06,0x03,0x1F,0x33,0x33,0x1E,0x00}, // '6'
    {0x3F,0x33,0x30,0x18,0x0C,0x0C,0x0C,0x00}, // '7'
    {0x1E,0x33,0x33,0x1E,0x33,0x33,0x1E,0x00}, // '8'
    {0x1E,0x33,0x33,0x3E,0x30,0x18,0x0E,0x00}, // '9'
    {0x00,0x0C,0x0C,0x00,0x00,0x0C,0x0C,0x00}, // ':'
    {0x00,0x0C,0x0C,0x00,0x00,0x0C,0x0C,0x06}, // ';'
    {0x18,0x0C,0x06,0x03,0x06,0x0C,0x18,0x00}, // '<'
    {0x00,0x00,0x3F,0x00,0x00,0x3F,0x00,0x00}, // '='
    {0x06,0x0C,0x18,0x30,0x18,0x0C,0x06,0x00}, // '>'
    {0x1E,0x33,0x30,0x18,0x0C,0x00,0x0C,0x00}, // '?'
    {0x3E,0x63,0x7B,0x7B,0x7B,0x03,0x1E,0x00}, // '@'
    {0x0C,0x1E,0x33,0x33,0x3F,0x33,0x33,0x00}, // 'A'
    {0x3F,0x66,0x66,0x3E,0x66,0x66,0x3F,0x00}, // 'B'
    {0x3C,0x66,0x03,0x03,0x03,0x66,0x3C,0x00}, // 'C'
    {0x1F,0x36,0x66,0x66,0x66,0x36,0x1F,0x00}, // 'D'
    {0x7F,0x46,0x16,0x1E,0x16,0x46,0x7F,0x00}, // 'E'
    {0x7F,0x46,0x16,0x1E,0x16,0x06,0x0F,0x00}, // 'F'
    {0x3C,0x66,0x03,0x03,0x73,0x66,0x7C,0x00}, // 'G'
    {0x33,0x33,0x33,0x3F,0x33,0x33,0x33,0x00}, // 'H'
    {0x1E,0x0C,0x0C,0x0C,0x0C,0x0C,0x1E,0x00}, // 'I'
    {0x78,0x30,0x30,0x30,0x33,0x33,0x1E,0x00}, // 'J'
    {0x67,0x66,0x36,0x1E,0x36,0x66,0x67,0x00}, // 'K'
    {0x0F,0x06,0x06,0x06,0x46,0x66,0x7F,0x00}, // 'L'
    {0x63,0x77,0x7F,0x7F,0x6B,0x63,0x63,0x00}, // 'M'
    {0x63,0x67,0x6F,0x7B,0x73,0x63,0x63,0x00}, // 'N'
    {0x1C,0x36,0x63,0x63,0x63,0x36,0x1C,0x00}, // 'O'
    {0x3F,0x66,0x66,0x3E,0x06,0x06,0x0F,0x00}, // 'P'
    {0x1E,0x33,0x33,0x33,0x3B,0x1E,0x38,0x00}, // 'Q'
    {0x3F,0x66,0x66,0x3E,0x36,0x66,0x67,0x00}, // 'R'
    {0x1E,0x33,0x07,0x0E,0x38,0x33,0x1E,0x00}, // 'S'
    {0x3F,0x2D,0x0C,0x0C,0x0C,0x0C,0x1E,0x00}, // 'T'
    {0x33,0x33,0x33,0x33,0x33,0x33,0x3F,0x00}, // 'U'
    {0x33,0x33,0x33,0x33,0x33,0x1E,0x0C,0x00}, // 'V'
    {0x63,0x63,0x63,0x6B,0x7F,0x77,0x63,0x00}, // 'W'
    {0x63,0x63,0x36,0x1C,0x1C,0x36,0x63,0x00}, // 'X'
    {0x33,0x33,0x33,0x1E,0x0C,0x0C,0x1E,0x00}, // 'Y'
    {0x7F,0x63,0x31,0x18,0x4C,0x66,0x7F,0x00}, // 'Z'
    {0x1E,0x06,0x06,0x06,0x06,0x06,0x1E,0x00}, // '['
    {0x03,0x06,0x0C,0x18,0x30,0x60,0x40,0x00}, // '\'
    {0x1E,0x18,0x18,0x18,0x18,0x18,0x1E,0x00}, // ']'
    {0x08,0x1C,0x36,0x63,0x00,0x00,0x00,0x00}, // '^'
    {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0xFF}, // '_'
    {0x0C,0x0C,0x18,0x00,0x00,0x00,0x00,0x00}, // '`'
    {0x00,0x00,0x1E,0x30,0x3E,0x33,0x6E,0x00}, // 'a'
    {0x07,0x06,0x06,0x3E,0x66,0x66,0x3B,0x00}, // 'b'
    {0x00,0x00,0x1E,0x33,0x03,0x33,0x1E,0x00}, // 'c'
    {0x38,0x30,0x30,0x3E,0x33,0x33,0x6E,0x00}, // 'd'
    {0x00,0x00,0x1E,0x33,0x3F,0x03,0x1E,0x00}, // 'e'
    {0x1C,0x36,0x06,0x0F,0x06,0x06,0x0F,0x00}, // 'f'
    {0x00,0x00,0x6E,0x33,0x33,0x3E,0x30,0x1F}, // 'g'
    {0x07,0x06,0x36,0x6E,0x66,0x66,0x67,0x00}, // 'h'
    {0x0C,0x00,0x0E,0x0C,0x0C,0x0C,0x1E,0x00}, // 'i'
    {0x30,0x00,0x30,0x30,0x30,0x33,0x33,0x1E}, // 'j'
    {0x07,0x06,0x66,0x36,0x1E,0x36,0x67,0x00}, // 'k'
    {0x0E,0x0C,0x0C,0x0C,0x0C,0x0C,0x1E,0x00}, // 'l'
    {0x00,0x00,0x33,0x7F,0x7F,0x6B,0x63,0x00}, // 'm'
    {0x00,0x00,0x1F,0x33,0x33,0x33,0x33,0x00}, // 'n'
    {0x00,0x00,0x1E,0x33,0x33,0x33,0x1E,0x00}, // 'o'
    {0x00,0x00,0x3B,0x66,0x66,0x3E,0x06,0x0F}, // 'p'
    {0x00,0x00,0x6E,0x33,0x33,0x3E,0x30,0x78}, // 'q'
    {0x00,0x00,0x3B,0x6E,0x66,0x06,0x0F,0x00}, // 'r'
    {0x00,0x00,0x3E,0x03,0x1E,0x30,0x1F,0x00}, // 's'
    {0x08,0x0C,0x3E,0x0C,0x0C,0x2C,0x18,0x00}, // 't'
    {0x00,0x00,0x33,0x33,0x33,0x33,0x6E,0x00}, // 'u'
    {0x00,0x00,0x33,0x33,0x33,0x1E,0x0C,0x00}, // 'v'
    {0x00,0x00,0x63,0x6B,0x7F,0x7F,0x36,0x00}, // 'w'
    {0x00,0x00,0x63,0x36,0x1C,0x36,0x63,0x00}, // 'x'
    {0x00,0x00,0x33,0x33,0x33,0x3E,0x30,0x1F}, // 'y'
    {0x00,0x00,0x3F,0x19,0x0C,0x26,0x3F,0x00}, // 'z'
    {0x38,0x0C,0x0C,0x07,0x0C,0x0C,0x38,0x00}, // '{'
    {0x18,0x18,0x18,0x00,0x18,0x18,0x18,0x00}, // '|'
    {0x07,0x0C,0x0C,0x38,0x0C,0x0C,0x07,0x00}, // '}'
    {0x6E,0x3B,0x00,0x00,0x00,0x00,0x00,0x00}, // '~'
};

// The menu's rows, in order (G153: an enum; the switch's live renderer switches and Skip PS added).
enum Item : int {
    kHud, kBilinear, kRes, kShadows, kBloom, kDof, kShafts, kWeather, kStateCache, kGpuTiming, kPointer,
    kFeedback, kBlocks, kKeepGpuTex, kDepthPart, kTarget1D, kSkipSO, kAlpha8, kFastCopy, kSkipInert, kLazyBarrier, kFxaa, kGsr1, kNativeFind, kNativeEval, kLeafInline, kSkipPS, kSkipGroup,
    kMenuItems
};
constexpr const char* kLabels[kMenuItems] = {
    "HUD Stats Overlay",
    "Scan Filter (Bilinear)",
    "Internal Resolution",
    "Shadows (MEM1 Off/Half)",
    "Bloom / Glare",
    "Depth of Field",
    "Light Shafts (S3-R)",
    "Weather / Particles",
    "State Cache (Build P3)",
    "GPU Timing Counters",
    "PAINT Pointer (gyro, A)",
    "Feedback copy",
    "Blocks from targets",
    "Keep GPU textures",
    "Depth part copy",
    "1D over 1-high target",
    "Skip stream-out draws",
    "Alpha test at 8 bits",
    "Fast GX2CopySurface",
    "Skip draws writing 0",
    "Lazy barrier (G1)",
    "FXAA (present AA)",
    "GSR1 (upscaler)",
    "Native find 08D27390",
    "Native eval 089BA02C",
    "Inline leaf virtuals",
    "Skip PS (X/Y: +-10)",
    "Skip PS: group of 10",
};
// Short names for the periodic log line (G153).
constexpr const char* kShort[kMenuItems] = {
    "Hud", "Bil", "Res", "Shd", "Blm", "DoF", "Shf", "Wth", "SC", "GpuT", "Ptr",
    "Fb", "Blk", "KeepGpuTex", "DepthPart", "T1D", "SkipSO", "Alpha8", "FastCopy", "SkipInert", "LazyBar", "FXAA", "GSR1", "NFind", "NEval", "Leaf", "SkipPS", "Group10",
};
const char* on_off(const std::atomic<bool>& b) { return b.load(std::memory_order_relaxed) ? "ON" : "OFF"; }

void value_text(int item, char* out, size_t size) {
    const auto& st = debug_state();
    switch (item) {
    case kHud: std::snprintf(out, size, "%s", on_off(st.hud_enabled)); break;
    case kBilinear: std::snprintf(out, size, "%s", st.bilinear.load(std::memory_order_relaxed) ? "BILINEAR" : "NEAREST"); break;
    case kRes: std::snprintf(out, size, "%s", res_preset_name(st.res_preset.load(std::memory_order_relaxed))); break;
    case kShadows: std::snprintf(out, size, "%s", shadow_mode_name(st.shadow_mode.load(std::memory_order_relaxed))); break;
    case kBloom: std::snprintf(out, size, "%s", on_off(st.bloom_enabled)); break;
    case kDof: std::snprintf(out, size, "%s", on_off(st.dof_enabled)); break;
    case kShafts: std::snprintf(out, size, "%s", on_off(st.light_shafts_enabled)); break;
    case kWeather: std::snprintf(out, size, "%s", on_off(st.weather_enabled)); break;
    case kStateCache: std::snprintf(out, size, "%s", on_off(st.state_cache)); break;
    case kGpuTiming: std::snprintf(out, size, "%s", on_off(st.gpu_timing)); break;
    case kPointer: std::snprintf(out, size, "%s", on_off(st.pointer_mode)); break;
    case kFeedback: {
        static constexpr const char* kModes[3] = {"once", "ps", "draw"};
        std::snprintf(out, size, "%s", kModes[std::clamp(st.feedback_copy.load(std::memory_order_relaxed), 0, 2)]);
        break;
    }
    case kBlocks: std::snprintf(out, size, "%s", on_off(st.blocks_from_targets)); break;
    case kKeepGpuTex: std::snprintf(out, size, "%s", on_off(st.keep_gpu_tex)); break;
    case kDepthPart: std::snprintf(out, size, "%s", on_off(st.depth_part)); break;
    case kTarget1D: std::snprintf(out, size, "%s", on_off(st.target_1d)); break;
    case kSkipSO: std::snprintf(out, size, "%s", on_off(st.skip_stream_out)); break;
    case kAlpha8: std::snprintf(out, size, "%s", on_off(st.alpha_test8)); break;
    case kFastCopy: std::snprintf(out, size, "%s", on_off(st.fast_surface_copy)); break;
    case kSkipInert: std::snprintf(out, size, "%s", on_off(st.skip_inert)); break;
    case kLazyBarrier: std::snprintf(out, size, "%s", on_off(st.lazy_barrier)); break;
    case kFxaa: std::snprintf(out, size, "%s", on_off(st.fxaa)); break;
    case kGsr1: std::snprintf(out, size, "%s", on_off(st.gsr1)); break;
    case kNativeFind: std::snprintf(out, size, "%s", on_off(st.native_find)); break;
    case kNativeEval: std::snprintf(out, size, "%s", on_off(st.native_eval)); break;
    case kLeafInline: std::snprintf(out, size, "%s", on_off(st.leaf_inline)); break;
    case kSkipGroup: std::snprintf(out, size, "%s", on_off(st.skip_ps_group)); break;
    case kSkipPS: {
        const int k = st.skip_ps.load(std::memory_order_relaxed);
        const uint64_t key = st.skip_ps_key.load(std::memory_order_relaxed);
        const char* group = st.skip_ps_group.load(std::memory_order_relaxed) ? "-+9" : "";
        if (k <= 0) std::snprintf(out, size, "OFF");
        else if (key != 0) std::snprintf(out, size, "#%d%s/%u %016llx", k, group, st.ps_seen.load(std::memory_order_relaxed),
                                         static_cast<unsigned long long>(key));
        else std::snprintf(out, size, "#%d%s/%u (not seen yet)", k, group, st.ps_seen.load(std::memory_order_relaxed));
        break;
    }
    default: if (size) out[0] = 0; break;
    }
}

// G153: every change made from the menu goes to the log, with the wall clock (screenshots are named by it).
void log_change(int item) {
    char val[96];
    value_text(item, val, sizeof val);
    if (item == kSkipPS) { // G153 f: the hash is the renderer's next frame's: here it was the previous choice's (b18-1)
        const int k = debug_state().skip_ps.load(std::memory_order_relaxed);
        if (k > 0) std::snprintf(val, sizeof val, "#%d%s (hash: the next \"diag (F2.5n)\" line)", k,
                                 debug_state().skip_ps_group.load(std::memory_order_relaxed) ? "-+9" : "");
    }
    const std::time_t now = std::time(nullptr);
    char when[16];
    std::strftime(when, sizeof when, "%H:%M:%S", std::localtime(&now));
    std::fprintf(stderr, "ttt2: live: %s %s = %s\n", when, kLabels[item], val);
}

// G204: the quick menu's rows (the player's: resolution, HUD, shadows, effects, controllers) and, last, the way to the full menu.
enum QuickItem : int { qRes, qGsr1, qShadows, qFxaa, qBloom, qDof, qShafts, qHaze, qWeather, qHud, qControllers, qFull, kQuickItems };
constexpr const char* kQuickLabels[kQuickItems] = {
    "Resolution", "GSR1 (upscaler)", "Shadows", "FXAA (anti-aliasing)", "Bloom / glare", "Depth of field", "Light shafts", "Heat haze",
    "Weather / particles", "Performance HUD", "Controllers (1-4P)", "Full debug menu",
};
// The full menu's row with the same switch (value_text, log_change); -1: none.
constexpr int kQuickAsFull[kQuickItems] = {kRes, kGsr1, kShadows, kFxaa, kBloom, kDof, kShafts, -1, kWeather, kHud, -1, -1};

int quick_items() {
    return debug_state().debug_menu_allowed.load(std::memory_order_relaxed) ? kQuickItems : kQuickItems - 1;
}

void quick_value(int item, char* out, size_t size) {
    const auto& st = debug_state();
    if (item == qHaze) std::snprintf(out, size, "%s", on_off(st.heat_haze_enabled));
    else if (item == qControllers) std::snprintf(out, size, "A: pair/split");
    else if (item == qFull) std::snprintf(out, size, "A: open");
    else value_text(kQuickAsFull[item], out, size);
}

// A change made in the quick menu, logged as the full menu's are (G153).
void quick_log(int item) {
    char val[48];
    quick_value(item, val, sizeof val);
    const std::time_t now = std::time(nullptr);
    char when[16];
    std::strftime(when, sizeof when, "%H:%M:%S", std::localtime(&now));
    std::fprintf(stderr, "ttt2: live: %s (quick menu) %s = %s\n", when, kQuickLabels[item], val);
}

bool quick_input(uint64_t pressed) {
    auto& st = debug_state();
    const int count = quick_items();
    int cur = std::clamp(st.quick_cursor.load(std::memory_order_relaxed), 0, count - 1);
    if (pressed & HidNpadButton_Up) cur = (cur + count - 1) % count;
    else if (pressed & HidNpadButton_Down) cur = (cur + 1) % count;
    st.quick_cursor.store(cur, std::memory_order_relaxed);
    const int delta = (pressed & (HidNpadButton_Right | HidNpadButton_A)) ? 1 : (pressed & HidNpadButton_Left) ? -1 : 0;
    if (delta != 0) {
        const auto flip = [](std::atomic<bool>& b) { b.store(!b.load(std::memory_order_relaxed), std::memory_order_relaxed); };
        switch (cur) {
        case qRes:
            st.res_preset.store((st.res_preset.load(std::memory_order_relaxed) + delta + kResPresetCount) % kResPresetCount,
                                std::memory_order_relaxed);
            break;
        case qGsr1: flip(st.gsr1); break;
        case qShadows:
            st.shadow_mode.store((st.shadow_mode.load(std::memory_order_relaxed) + delta + kShadowModeCount) % kShadowModeCount,
                                 std::memory_order_relaxed);
            break;
        case qFxaa: flip(st.fxaa); break;
        case qBloom: flip(st.bloom_enabled); break;
        case qDof: flip(st.dof_enabled); break;
        case qShafts: flip(st.light_shafts_enabled); break;
        case qHaze: flip(st.heat_haze_enabled); break;
        case qWeather: flip(st.weather_enabled); break;
        case qHud: flip(st.hud_enabled); break;
        case qControllers:
            if (pressed & HidNpadButton_A) {
                st.menu_open.store(false, std::memory_order_relaxed);
                st.quick_open.store(false, std::memory_order_relaxed);
                input_request_controller_applet();
            }
            break;
        case qFull:
            if (pressed & HidNpadButton_A) st.quick_open.store(false, std::memory_order_relaxed); // the full menu, same R3
            break;
        default: break;
        }
        if (cur != qFull && cur != qControllers) quick_log(cur);
    }
    if (pressed) st.dirty_gen.fetch_add(1, std::memory_order_relaxed);
    return true;
}

// G228: a graphics profile (settings.ini [docked] / [handheld], main_switch.cpp). With AutoProfile on, the one of the
// console's mode is live; on a dock or undock the live values (with the quick menu's changes) go back to the profile
// being left and the other one's are loaded. Only the input thread touches these after debug_menu_init().
struct Profile {
    int res = 0, shadows = 0;
    bool fxaa = false, gsr1 = false, bloom = true, dof = true, shafts = true, haze = true, weather = true;
};
Profile g_profiles[2]; // 0 docked, 1 handheld
std::atomic<int> g_profile{-1}; // the live one; -1: AutoProfile off (the render thread reads it)

bool is_off(const char* v) { return v && (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0); }

// The profile's value (TTT2_NX_DOCKED_X / TTT2_NX_HANDHELD_X), else the common one (TTT2_NX_X); prefix "": common only.
const char* profile_env(const char* prefix, const char* name) {
    char var[64];
    std::snprintf(var, sizeof var, "TTT2_NX_%s%s", prefix, name);
    if (const char* v = std::getenv(var)) return v;
    std::snprintf(var, sizeof var, "TTT2_NX_%s", name);
    return std::getenv(var);
}

// The same parsing as before G228, per profile.
Profile read_profile(const char* prefix) {
    Profile p;
    if (const char* v = profile_env(prefix, "RES")) {
        if (std::strcmp(v, "360") == 0 || std::strcmp(v, "360p") == 0) p.res = 1;
        else if (std::strcmp(v, "480") == 0 || std::strcmp(v, "480p") == 0) p.res = 2;
        else if (std::strcmp(v, "540") == 0 || std::strcmp(v, "540p") == 0) p.res = 3;
        else if (std::strcmp(v, "720") == 0 || std::strcmp(v, "720p") == 0) p.res = 4;
        else if (std::strcmp(v, "900") == 0 || std::strcmp(v, "900p") == 0) p.res = 5;
        else if (std::strcmp(v, "1080") == 0 || std::strcmp(v, "1080p") == 0) p.res = 6;
    }
    if (const char* v = profile_env(prefix, "SHADOWS")) {
        if (std::strcmp(v, "half") == 0 || std::strcmp(v, "1") == 0) p.shadows = 1;
        else if (std::strcmp(v, "off") == 0 || std::strcmp(v, "0") == 0 || std::strcmp(v, "2") == 0) p.shadows = 2;
        else if (std::strcmp(v, "chars") == 0 || std::strcmp(v, "3") == 0) p.shadows = 3;
        else if (std::strcmp(v, "low") == 0 || std::strcmp(v, "4") == 0) p.shadows = 4;
    }
    if (const char* v = profile_env(prefix, "FXAA"); v && (std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0)) p.fxaa = true;
    if (const char* v = profile_env(prefix, "GSR1")) {
        if (std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0) p.gsr1 = true;
        else if (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0) p.gsr1 = false;
    }
    // S3-W: TTT2_NX_BLOOM=off (also 0, renderer or native, the S3-S names) turns bloom off in the renderer.
    if (const char* v = profile_env(prefix, "BLOOM");
        is_off(v) || (v && (std::strcmp(v, "renderer") == 0 || std::strcmp(v, "native") == 0))) {
        p.bloom = false;
    }
    // S3-U: TTT2_NX_DOF=on|off (the S3-R TTT2_NX_DOF_REDUCTION is still read: off or >= 100 means off).
    if (is_off(profile_env(prefix, "DOF"))) {
        p.dof = false;
    } else if (const char* r = std::getenv("TTT2_NX_DOF_REDUCTION");
               r && (std::strcmp(r, "off") == 0 || std::strcmp(r, "OFF") == 0 || std::atoi(r) >= 100)) {
        p.dof = false;
    }
    if (is_off(profile_env(prefix, "SHAFTS"))) p.shafts = false;
    if (is_off(profile_env(prefix, "HAZE"))) p.haze = false;
    if (is_off(profile_env(prefix, "WEATHER"))) p.weather = false;
    return p;
}

void apply_profile(const Profile& p) {
    auto& st = debug_state();
    st.res_preset.store(p.res, std::memory_order_relaxed);
    st.shadow_mode.store(p.shadows, std::memory_order_relaxed);
    st.fxaa.store(p.fxaa, std::memory_order_relaxed);
    st.gsr1.store(p.gsr1, std::memory_order_relaxed);
    st.bloom_enabled.store(p.bloom, std::memory_order_relaxed);
    st.dof_enabled.store(p.dof, std::memory_order_relaxed);
    st.light_shafts_enabled.store(p.shafts, std::memory_order_relaxed);
    st.heat_haze_enabled.store(p.haze, std::memory_order_relaxed);
    st.weather_enabled.store(p.weather, std::memory_order_relaxed);
}

Profile live_profile() {
    const auto& st = debug_state();
    Profile p;
    p.res = st.res_preset.load(std::memory_order_relaxed);
    p.shadows = st.shadow_mode.load(std::memory_order_relaxed);
    p.fxaa = st.fxaa.load(std::memory_order_relaxed);
    p.gsr1 = st.gsr1.load(std::memory_order_relaxed);
    p.bloom = st.bloom_enabled.load(std::memory_order_relaxed);
    p.dof = st.dof_enabled.load(std::memory_order_relaxed);
    p.shafts = st.light_shafts_enabled.load(std::memory_order_relaxed);
    p.haze = st.heat_haze_enabled.load(std::memory_order_relaxed);
    p.weather = st.weather_enabled.load(std::memory_order_relaxed);
    return p;
}

const char* profile_name(int i) { return i == 0 ? "docked" : "handheld"; }

void log_profile(const char* what, int i, const Profile& p) {
    std::fprintf(stderr, "ttt2: nx: profile (G228): %s %s: Res %s, Shadows %s, FXAA %d, GSR1 %d, Bloom %d, DoF %d, Shafts %d, "
                 "Haze %d, Weather %d\n", what, profile_name(i), res_preset_name(p.res), shadow_mode_name(p.shadows),
                 p.fxaa, p.gsr1, p.bloom, p.dof, p.shafts, p.haze, p.weather);
}

int console_profile() { return appletGetOperationMode() == AppletOperationMode_Console ? 0 : 1; }

void init_profiles() {
    if (is_off(std::getenv("TTT2_NX_AUTO_PROFILE"))) { // as before G228: [game] (and [docked], the default profile) only
        const Profile p = read_profile("DOCKED_");
        apply_profile(p);
        log_profile("AutoProfile off, fixed", 0, p);
        return;
    }
    g_profiles[0] = read_profile("DOCKED_");
    g_profiles[1] = read_profile("HANDHELD_");
    const int mode = console_profile();
    g_profile.store(mode);
    apply_profile(g_profiles[mode]);
    log_profile("start", mode, g_profiles[mode]);
    log_profile("other", 1 - mode, g_profiles[1 - mode]);
}

// Every input poll: libnx updates the mode in appletMainLoop() (the main thread) on OperationModeChanged.
void poll_profile() {
    const int live = g_profile.load(std::memory_order_relaxed);
    if (live < 0) return;
    const int mode = console_profile();
    if (mode == live) return;
    g_profiles[live] = live_profile();
    g_profile.store(mode, std::memory_order_relaxed);
    apply_profile(g_profiles[mode]);
    debug_state().dirty_gen.fetch_add(1, std::memory_order_relaxed);
    const std::time_t now = std::time(nullptr);
    char what[32];
    std::strftime(what, sizeof what, "%H:%M:%S now", std::localtime(&now));
    log_profile(what, mode, g_profiles[mode]);
}

uint64_t g_prev_buttons = 0;
bool g_r3_with_zl = false; // S2-T: ZL was held at some moment of the current R3 press
bool g_r3_with_minus = false; // G216: Minus was held at some moment of the current R3 press (R3 + Minus opens the menus)

void fill_rect(uint8_t* rgba, uint32_t x, uint32_t y, uint32_t w, uint32_t h, uint32_t col) {
    const uint32_t x1 = std::min(x + w, kDebugOverlayW);
    const uint32_t y1 = std::min(y + h, kDebugOverlayH);
    const uint8_t r = col & 0xFF, g = (col >> 8) & 0xFF, b = (col >> 16) & 0xFF, a = (col >> 24) & 0xFF;
    for (uint32_t py = y; py < y1; ++py) {
        uint8_t* row = rgba + (py * kDebugOverlayW + x) * 4;
        for (uint32_t px = x; px < x1; ++px) {
            row[0] = r; row[1] = g; row[2] = b; row[3] = a;
            row += 4;
        }
    }
}

void draw_char(uint8_t* rgba, uint32_t x, uint32_t y, char ch, uint32_t col) {
    if (ch < 32 || ch > 126) ch = '?';
    const uint8_t* glyph = kFont8x8[ch - 32];
    const uint8_t r = col & 0xFF, g = (col >> 8) & 0xFF, b = (col >> 16) & 0xFF, a = (col >> 24) & 0xFF;
    for (uint32_t row = 0; row < 8 && y + row < kDebugOverlayH; ++row) {
        const uint8_t bits = glyph[row];
        if (!bits) continue;
        uint8_t* dst = rgba + ((y + row) * kDebugOverlayW + x) * 4;
        for (uint32_t c = 0; c < 8 && x + c < kDebugOverlayW; ++c) {
            if (bits & (1u << c)) {
                dst[0] = r; dst[1] = g; dst[2] = b; dst[3] = a;
            }
            dst += 4;
        }
    }
}

void draw_text(uint8_t* rgba, uint32_t x, uint32_t y, const char* s, uint32_t col) {
    for (; *s && x + 8 <= kDebugOverlayW; ++s, x += 8) {
        draw_char(rgba, x, y, *s, col);
    }
}

} // namespace

DebugState& debug_state() {
    static DebugState s;
    return s;
}

void debug_menu_init() {
    auto& st = debug_state();
    // G204: the menus R3 can open (unset: both, as before; the release defaults of main_switch.cpp: quick only).
    if (const char* v = std::getenv("TTT2_NX_QUICK_MENU"); v && std::strcmp(v, "0") == 0) st.quick_menu_allowed.store(false);
    if (const char* v = std::getenv("TTT2_NX_DEBUG_MENU"); v && std::strcmp(v, "0") == 0) st.debug_menu_allowed.store(false);
    std::fprintf(stderr, "ttt2: nx: R3 menus (G204): quick %s, debug %s\n", st.quick_menu_allowed.load() ? "on" : "off",
                 st.debug_menu_allowed.load() ? "on" : "off");
    if (const char* v = std::getenv("TTT2_NX_HUD"); v && std::strcmp(v, "0") == 0) st.hud_enabled.store(false);
    if (const char* v = std::getenv("TTT2_NX_BILINEAR"); v && std::strcmp(v, "0") == 0) st.bilinear.store(false);
    if (const char* v = std::getenv("TTT2_NX_STATE_CACHE"); v && std::strcmp(v, "0") == 0) st.state_cache.store(false);
    if (const char* v = std::getenv("TTT2_NX_HW_COMP"); v && std::strcmp(v, "0") == 0) st.hw_comp.store(false);
    if (const char* v = std::getenv("TTT2_NX_GPU_TIMING"); v && std::atoi(v) != 0) st.gpu_timing.store(true);
    if (const char* v = std::getenv("TTT2_NX_NATIVE_FIND")) st.native_find.store(std::atoi(v) != 0); // G161 (on by default since G163)
    if (const char* v = std::getenv("TTT2_NX_NATIVE_EVAL")) st.native_eval.store(std::atoi(v) != 0); // G163
    if (const char* v = std::getenv("TTT2_NX_LEAF_INLINE")) st.leaf_inline.store(std::atoi(v) != 0); // G163
    init_profiles(); // G228: resolution, shadows and effects, per mode
    if (const char* v = std::getenv("TTT2_NX_LAZY_BARRIER"); v && (std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0)) {
        st.lazy_barrier.store(true);
    }
    // G143 (PAINT): the gyro pointer for the dock.
    // G148 b: on by default again (PAINT is detected since G147 c: only on its screen, only docked); TTT2_NX_POINTER=off.
    if (const char* v = std::getenv("TTT2_NX_POINTER"); v && (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0)) {
        st.pointer_mode.store(false);
    }
    if (const char* v = std::getenv("TTT2_NX_POINTER_GAIN")) {
        const float g = static_cast<float>(std::atof(v));
        if (g > 0.5f && g < 200.0f) st.pointer_gain.store(g);
    }
    if (const char* v = std::getenv("TTT2_NX_POINTER_INVERT")) {
        st.pointer_invert_x.store(std::strchr(v, 'x') != nullptr || std::strchr(v, 'X') != nullptr);
        st.pointer_invert_y.store(std::strchr(v, 'y') != nullptr || std::strchr(v, 'Y') != nullptr);
    }
    st.dirty_gen.fetch_add(1, std::memory_order_relaxed);
}

bool debug_menu_handle_input(uint64_t held, bool combo) {
    poll_profile(); // G228
    auto& st = debug_state();
    const uint64_t pressed = held & ~g_prev_buttons;
    const uint64_t before = g_prev_buttons;
    g_prev_buttons = held;
    if (combo) { // S2-T: the draw diagnostic's combination: only track the buttons
        if (held & HidNpadButton_StickR) g_r3_with_zl = true;
        return false;
    }

    // Single R3 press (without ZL held, so ZL+R3 stays reserved for F2.5n draw diagnostic).
    // S2-T: on R3's release, and only when ZL was not held at any moment of that press: ZL + R3 + down (the ring's
    // stop, S2-R) opened the menu when R3 went down before ZL or came up after it. input_poll() now calls this every
    // poll, also while the combination is held, so that g_prev_buttons stays current.
    const bool zl_held = (held & HidNpadButton_ZL) != 0;
    const uint64_t released = before & ~held & HidNpadButton_StickR;
    if (held & HidNpadButton_StickR) g_r3_with_zl |= zl_held;
    // G216: the menus open and close with R3 + Minus (Minus held at some moment of the R3 press), so that R3 alone
    // stays the game's. B still closes them.
    if (held & HidNpadButton_StickR) g_r3_with_minus |= (held & HidNpadButton_Minus) != 0;
    const bool r3_clean = !g_r3_with_zl && g_r3_with_minus;
    if (!(held & HidNpadButton_StickR)) g_r3_with_zl = g_r3_with_minus = false;
    if (released && r3_clean) {
        // G204: the quick menu first when it exists; with neither menu allowed, R3 is only the game's.
        const bool quick = st.quick_menu_allowed.load(std::memory_order_relaxed);
        const bool full = st.debug_menu_allowed.load(std::memory_order_relaxed);
        const bool open = !st.menu_open.load(std::memory_order_relaxed);
        if (open && !quick && !full) return false;
        if (open) st.quick_open.store(quick, std::memory_order_relaxed);
        st.menu_open.store(open, std::memory_order_relaxed);
        st.dirty_gen.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    if (!st.menu_open.load(std::memory_order_relaxed)) return false;

    if (pressed & HidNpadButton_B) {
        st.menu_open.store(false, std::memory_order_relaxed);
        st.dirty_gen.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    if (st.quick_open.load(std::memory_order_relaxed)) return quick_input(pressed);

    int cur = st.cursor.load(std::memory_order_relaxed);
    if (pressed & HidNpadButton_Up) {
        cur = (cur + kMenuItems - 1) % kMenuItems;
        st.cursor.store(cur, std::memory_order_relaxed);
        st.dirty_gen.fetch_add(1, std::memory_order_relaxed);
    } else if (pressed & HidNpadButton_Down) {
        cur = (cur + 1) % kMenuItems;
        st.cursor.store(cur, std::memory_order_relaxed);
        st.dirty_gen.fetch_add(1, std::memory_order_relaxed);
    }

    int delta = (pressed & (HidNpadButton_Right | HidNpadButton_A)) ? 1
              : (pressed & HidNpadButton_Left) ? -1 : 0;
    if (cur == kSkipPS && delta == 0) delta = (pressed & HidNpadButton_X) ? 10 : (pressed & HidNpadButton_Y) ? -10 : 0;
    if (delta != 0) {
        const auto flip = [](std::atomic<bool>& b) { b.store(!b.load(std::memory_order_relaxed), std::memory_order_relaxed); };
        switch (cur) {
        case kHud: flip(st.hud_enabled); break;
        case kBilinear: flip(st.bilinear); break;
        case kRes: {
            int r = (st.res_preset.load(std::memory_order_relaxed) + delta + kResPresetCount) % kResPresetCount;
            st.res_preset.store(r, std::memory_order_relaxed);
            break;
        }
        case kShadows: {
            int sm = (st.shadow_mode.load(std::memory_order_relaxed) + delta + kShadowModeCount) % kShadowModeCount;
            st.shadow_mode.store(sm, std::memory_order_relaxed);
            break;
        }
        case kBloom: flip(st.bloom_enabled); break;
        case kDof: flip(st.dof_enabled); break;
        case kShafts: flip(st.light_shafts_enabled); break;
        case kWeather: flip(st.weather_enabled); break;
        case kStateCache: flip(st.state_cache); break;
        case kGpuTiming: flip(st.gpu_timing); break;
        case kPointer: flip(st.pointer_mode); break;
        case kFeedback: st.feedback_copy.store((st.feedback_copy.load(std::memory_order_relaxed) + delta + 3) % 3,
                                               std::memory_order_relaxed); break;
        case kBlocks: flip(st.blocks_from_targets); break;
        case kKeepGpuTex: flip(st.keep_gpu_tex); break;
        case kDepthPart: flip(st.depth_part); break;
        case kTarget1D: flip(st.target_1d); break;
        case kSkipSO: flip(st.skip_stream_out); break;
        case kAlpha8: flip(st.alpha_test8); break;
        case kFastCopy: flip(st.fast_surface_copy); break;
        case kSkipInert: flip(st.skip_inert); break;
        case kLazyBarrier: flip(st.lazy_barrier); break;
        case kFxaa: flip(st.fxaa); break;
        case kGsr1: flip(st.gsr1); break;
        case kNativeFind: flip(st.native_find); break;
        case kNativeEval: flip(st.native_eval); break;
        case kLeafInline: flip(st.leaf_inline); break;
        case kSkipGroup: flip(st.skip_ps_group); break;
        case kSkipPS: {
            // 0 (off) .. the PS seen so far (at least 1: turning it on starts the count). Left from off: the last one.
            const int seen = static_cast<int>(std::min<uint32_t>(st.ps_seen.load(std::memory_order_relaxed), 255));
            const int top = std::max(seen, 1);
            int k = st.skip_ps.load(std::memory_order_relaxed);
            if (k == 0 && delta < 0) k = top;
            else k = std::clamp(k + delta, 0, top);
            st.skip_ps.store(k, std::memory_order_relaxed);
            break;
        }
        default: break;
        }
        // (Skip PS: logged by the renderer too, with its key, when it takes it.)
        log_change(cur);
        st.dirty_gen.fetch_add(1, std::memory_order_relaxed);
    }
    return true;
}

void live_switch_summary(char* out, size_t size) {
    size_t n = 0;
    for (int i = 0; i < kMenuItems && n + 1 < size; ++i) {
        if (i == kHud || i == kPointer) continue; // (not about the image)
        char val[48];
        value_text(i, val, sizeof val);
        const int w = std::snprintf(out + n, size - n, "%s%s:%s", n ? " " : "", kShort[i], val);
        if (w < 0) break;
        n += static_cast<size_t>(w);
    }
    if (size) out[std::min(n, size - 1)] = 0;
}

uint32_t debug_menu_render(uint8_t* rgba) {
    const auto& st = debug_state();
    const bool open = st.menu_open.load(std::memory_order_relaxed);
    const bool hud = st.hud_enabled.load(std::memory_order_relaxed);
    if (!open && !hud) return 0;

    constexpr uint32_t kBg = 0xD814141Cu;       // dark translucent panel (ABGR little-endian -> RGBA)
    constexpr uint32_t kHdr = 0xF0283850u;      // header bar
    constexpr uint32_t kSel = 0xE8305888u;      // selected row highlight
    constexpr uint32_t kWhite = 0xFFFFFFFFu;
    constexpr uint32_t kYellow = 0xFF60E8FFu;
    constexpr uint32_t kGreen = 0xFF70FF70u;
    constexpr uint32_t kCyan = 0xFFFFE060u;
    constexpr uint32_t kGray = 0xFFAAAAAAu;

    const float fps = st.fps_x10.load(std::memory_order_relaxed) / 10.0f;
    const uint32_t draws = st.draws_per_frame.load(std::memory_order_relaxed);
    const float rec_ms = st.rec_us_x10.load(std::memory_order_relaxed) / 10000.0f;
    const float gpu_busy = st.gpu_busy_us.load(std::memory_order_relaxed) / 1000.0f;
    const float gpu_idle = st.gpu_idle_us.load(std::memory_order_relaxed) / 1000.0f;
    const int c0 = st.core_pct[0].load(std::memory_order_relaxed);
    const int c1 = st.core_pct[1].load(std::memory_order_relaxed);
    const int c2 = st.core_pct[2].load(std::memory_order_relaxed);
    const int c3 = st.core_pct[3].load(std::memory_order_relaxed);
    const uint32_t cpu_m = st.cpu_mhz.load(std::memory_order_relaxed);
    const uint32_t gpu_m = st.gpu_mhz.load(std::memory_order_relaxed);
    const uint32_t emc_m = st.emc_mhz.load(std::memory_order_relaxed);
    const uint32_t ram_u = st.ram_used_mb.load(std::memory_order_relaxed);
    const uint32_t ram_t = st.ram_total_mb.load(std::memory_order_relaxed);
    const uint32_t sw = st.scene_w.load(std::memory_order_relaxed);
    const uint32_t sh = st.scene_h.load(std::memory_order_relaxed);

    if (open && st.quick_open.load(std::memory_order_relaxed)) {
        // G204: the quick menu, alone (the HUD comes back when it closes).
        constexpr uint32_t kQRow = 16;
        const int count = quick_items();
        const uint32_t qh = 26 + static_cast<uint32_t>(count) * kQRow + 22;
        fill_rect(rgba, 0, 0, kDebugOverlayW, qh, kBg);
        fill_rect(rgba, 0, 0, kDebugOverlayW, 20, kHdr);
        draw_text(rgba, 8, 6, "QUICK SETTINGS   D-Pad / A: change   B, R3+(-): close", kYellow);
        const int qcur = std::clamp(st.quick_cursor.load(std::memory_order_relaxed), 0, count - 1);
        char qline[128];
        for (int i = 0; i < count; ++i) {
            const uint32_t y = 28 + static_cast<uint32_t>(i) * kQRow;
            if (i == qcur) fill_rect(rgba, 4, y - 4, kDebugOverlayW - 8, kQRow, kSel);
            char val[48];
            quick_value(i, val, sizeof val);
            std::snprintf(qline, sizeof qline, "%c %-22s %s", i == qcur ? '>' : ' ', kQuickLabels[i], val);
            draw_text(rgba, 8, y, qline, i == qcur ? kYellow : kWhite);
        }
        // G228: the live profile (its changes last until restart, also across docking).
        draw_text(rgba, 8, 28 + static_cast<uint32_t>(count) * kQRow + 4,
                  g_profile.load(std::memory_order_relaxed) == 0   ? "Docked. Until restart. To keep: settings.ini [docked]"
                  : g_profile.load(std::memory_order_relaxed) == 1 ? "Handheld. Until restart. To keep: settings.ini [handheld]"
                                   : "Until restart. To keep: settings.ini [docked]",
                  kGray);
        return qh;
    }

    const uint32_t height = open ? kDebugOverlayH : 56u;
    fill_rect(rgba, 0, 0, kDebugOverlayW, height, kBg);

    char line[128];
    // Top HUD telemetry (always shown when HUD or Menu is visible)
    std::snprintf(line, sizeof line, "FPS:%4.1f | Draws:%3u (rec:%4.1fms) | %ux%u",
                  fps, draws, rec_ms, sw, sh);
    draw_text(rgba, 8, 6, line, fps >= 58.0f ? kGreen : (fps >= 45.0f ? kYellow : kWhite));

    if (st.gpu_timing.load(std::memory_order_relaxed)) {
        if (c3 >= 0) {
            std::snprintf(line, sizeof line, "GPU:%4.1fms (%4.1f) | C0:%2d C1:%2d C2:%2d C3:%2d%%",
                          gpu_busy, gpu_idle, c0, c1, c2, c3);
        } else {
            std::snprintf(line, sizeof line, "GPU:%4.1fms (idle:%4.1f) | CPU C0:%2d%% C1:%2d%% C2:%2d%%",
                          gpu_busy, gpu_idle, c0, c1, c2);
        }
    } else {
        if (c3 >= 0) {
            std::snprintf(line, sizeof line, "GPU:timing off    | C0:%2d C1:%2d C2:%2d C3:%2d%%",
                          c0, c1, c2, c3);
        } else {
            std::snprintf(line, sizeof line, "GPU:timing off       | CPU C0:%2d%% C1:%2d%% C2:%2d%%",
                          c0, c1, c2);
        }
    }
    draw_text(rgba, 8, 20, line, kCyan);

    if (st.skip_ps.load(std::memory_order_relaxed) > 0) { // G153: while on, the HUD says which PS is hidden
        char val[48];
        value_text(kSkipPS, val, sizeof val);
        std::snprintf(line, sizeof line, "SKIP PS %s", val);
        draw_text(rgba, 8, 34, line, kYellow);
    } else {
        std::snprintf(line, sizeof line, "CLK:%u/%u/%u MHz | RAM:%u/%u MiB [R3+(-):Menu]",
                      cpu_m, gpu_m, emc_m, ram_u, ram_t);
        draw_text(rgba, 8, 34, line, kGray);
    }

    if (!open) return height;

    // Divider + Debug Menu
    fill_rect(rgba, 0, 52, kDebugOverlayW, 18, kHdr);
    draw_text(rgba, 8, 57, "DEBUG MENU  D-Pad:Nav  A/<>:Set  B/R3+(-):Close", kYellow);

    // G153: 13-pixel rows (20 items; G153 f: 14 -> 13 for "Alpha test at 8 bits"); every change is logged ("ttt2: live:").
    // G159: 22 items (the overlay is 400 high: 76 + 22 * 13 + the footer). G161: 23 (footer ends at 385).
    const int cur = st.cursor.load(std::memory_order_relaxed);
    constexpr uint32_t kRow = 13;
    for (int i = 0; i < kMenuItems; ++i) {
        const uint32_t y = 76 + static_cast<uint32_t>(i) * kRow;
        if (i == cur) fill_rect(rgba, 4, y - 3, kDebugOverlayW - 8, kRow, kSel);
        char val[48];
        value_text(i, val, sizeof val);
        std::snprintf(line, sizeof line, "%c %-23s:%s", i == cur ? '>' : ' ', kLabels[i], val);
        draw_text(rgba, 8, y, line, i == cur ? kYellow : kWhite);
    }

    const uint32_t footer_y = 76 + static_cast<uint32_t>(kMenuItems) * kRow + 2;
    std::snprintf(line, sizeof line, "HW Compression (P4): %s (settings.ini TTT2_NX_HW_COMP)",
                  st.hw_comp.load(std::memory_order_relaxed) ? "ON" : "OFF");
    draw_text(rgba, 8, footer_y, line, kGray);
    return height;
}

} // namespace cafe::host::nx
