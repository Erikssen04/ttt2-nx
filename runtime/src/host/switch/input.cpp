// nx F3: controllers on the Switch. Each connected npad (handheld joined with Npad 1, then Npad 2-4) is a
// "device" for the same rules as host/window.cpp's assign(): outside the title's several-player modes every
// device drives the GamePad; in them the first to press + takes the GamePad, each later one a Pro Controller.
// Buttons by position (Switch A = east = the GamePad's A). Untested on hardware when written.

#include "host/switch/input.h"

#include "host/switch/debug_menu.h"
#include "host/switch/diag.h"
#include "host/switch/joycon_profiles.h"

#include "cafe/input.h"
#include "cafe/ppc_ops.h"
#include "cafe/runtime.h"
#include "gpu/gpu.h"
#include "cafe/vfs.h"

#include <switch.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <optional>
#include <utility>

namespace cafe::host::nx {
namespace {

constexpr int kPads = 5; // No1-No4 (0..3) and Handheld (4) kept separate so Handheld + 4 pads never collide
constexpr size_t kOwners = 1 + os::kProControllers; // the GamePad, then the Pro Controllers

std::array<PadState, kPads> g_pads;
bool g_ready = false;
std::atomic<bool> g_applet_requested{false};
int g_last_pad_mask = -1;
std::function<bool(bool)> g_own_check;
std::mutex g_check_mutex;

bool g_own = false;
std::array<std::optional<int>, kOwners> g_owners; // the pad that took each controller
std::array<bool, kPads> g_plus_held{};
uint64_t g_diag_held = 0; // F2.5n: D-pad buttons held during the diagnostic combination (edges only)

struct Map {
    uint64_t pad;
    uint32_t vpad;
};
constexpr Map kButtons[] = {
    {HidNpadButton_A, os::vpad::kA},         {HidNpadButton_B, os::vpad::kB},
    {HidNpadButton_X, os::vpad::kX},         {HidNpadButton_Y, os::vpad::kY},
    {HidNpadButton_Up, os::vpad::kUp},       {HidNpadButton_Down, os::vpad::kDown},
    {HidNpadButton_Left, os::vpad::kLeft},   {HidNpadButton_Right, os::vpad::kRight},
    {HidNpadButton_L, os::vpad::kL},         {HidNpadButton_R, os::vpad::kR},
    {HidNpadButton_ZL, os::vpad::kZL},       {HidNpadButton_ZR, os::vpad::kZR},
    {HidNpadButton_Plus, os::vpad::kPlus},   {HidNpadButton_Minus, os::vpad::kMinus},
    {HidNpadButton_StickL, os::vpad::kStickL}, {HidNpadButton_StickR, os::vpad::kStickR},
};

// G198: a single Joy-Con held sideways (one per player). Two ways it shows up: as its own style (NpadJoyLeft /
// NpadJoyRight, after the system's controller screen splits a pair) or, in the default dual assignment, as a Joy-Con
// pair with only one side connected (b: user, a lone right Joy-Con read as the right half of a pair). Both are turned
// here. Buttons by position, as a whole controller (east A, south B, north X, west Y; same table as devkitPro's SDL),
// SL -> L, SR -> R, minus or plus -> plus (start), the stick click -> L3; the one stick is the left stick, turned a
// quarter (padGetStickPos gives it as the Joy-Con is built). TTT2_NX_JOYCON_SIDEWAYS=0: off (as before).
enum class Grip { kWhole, kLeft, kRight };
bool g_sideways = true;
std::array<int, kPads> g_grip_logged{-1, -1, -1, -1, -1};
uint32_t g_sideways_lines = 0;

Grip grip(const PadState& pad) {
    const uint32_t style = padGetStyleSet(&pad);
    if (style & (HidNpadStyleTag_NpadFullKey | HidNpadStyleTag_NpadHandheld)) return Grip::kWhole;
    if (style & HidNpadStyleTag_NpadJoyDual) {
        const uint32_t attr = padGetAttributes(&pad);
        const bool l = attr & HidNpadAttribute_IsLeftConnected, r = attr & HidNpadAttribute_IsRightConnected;
        return l == r ? Grip::kWhole : l ? Grip::kLeft : Grip::kRight;
    }
    if (style & HidNpadStyleTag_NpadJoyLeft) return Grip::kLeft;
    if (style & HidNpadStyleTag_NpadJoyRight) return Grip::kRight;
    return Grip::kWhole;
}

uint32_t sideways_buttons(uint64_t p, Grip g) {
    uint32_t v = 0;
    const auto map = [&](uint64_t from, uint32_t to) { if (p & from) v |= to; };
    if (g == Grip::kLeft) {
        map(HidNpadButton_Down, os::vpad::kA);
        map(HidNpadButton_Left, os::vpad::kB);
        map(HidNpadButton_Right, os::vpad::kX);
        map(HidNpadButton_Up, os::vpad::kY);
        map(HidNpadButton_StickL, os::vpad::kStickL);
    } else {
        map(HidNpadButton_X, os::vpad::kA);
        map(HidNpadButton_A, os::vpad::kB);
        map(HidNpadButton_Y, os::vpad::kX);
        map(HidNpadButton_B, os::vpad::kY);
        map(HidNpadButton_StickR, os::vpad::kStickL);
    }
    // As in tkdr-nx's switch_pad.c (console-tested): SL / SR of either side, + or - is start.
    map(HidNpadButton_AnySL, os::vpad::kL);
    map(HidNpadButton_AnySR, os::vpad::kR);
    map(HidNpadButton_Plus | HidNpadButton_Minus, os::vpad::kPlus);
    return v;
}

float stick(int32_t v) {
    const float f = static_cast<float>(v) / 32767.0f;
    return std::fabs(f) < 0.15f ? 0.0f : std::clamp(f, -1.0f, 1.0f);
}

void merge(os::GamepadState& into, const os::GamepadState& s) {
    into.buttons |= s.buttons;
    into.left_x = std::clamp(into.left_x + s.left_x, -1.0f, 1.0f);
    into.left_y = std::clamp(into.left_y + s.left_y, -1.0f, 1.0f);
    into.right_x = std::clamp(into.right_x + s.right_x, -1.0f, 1.0f);
    into.right_y = std::clamp(into.right_y + s.right_y, -1.0f, 1.0f);
}

// G148 d: the Joy-Cons attached to the console (handheld) are in active_handheld, not active_id_mask: before, they
// counted as no controller (b14, user: attached Joy-Cons did nothing; detached, alone or paired, they worked).
bool connected(const PadState& pad) {
    return pad.style_set != 0 && (pad.active_id_mask != 0 || pad.active_handheld);
}

// F2.5n: ZL + R3 held on any pad: the D-pad steps the renderer's draw diagnostic (host/switch/diag.h).
// F2.5p: right = next category, up/down = index, left = dump the frame's targets.
// Returns true when that pad is in the combination (its input then goes nowhere).
bool diag_combination(uint64_t held, uint64_t& dpad) {
    constexpr uint64_t kCombo = HidNpadButton_ZL | HidNpadButton_StickR;
    if ((held & kCombo) != kCombo) return false;
    dpad |= held & (HidNpadButton_Left | HidNpadButton_Right | HidNpadButton_Up | HidNpadButton_Down);
    return true;
}

void diag_step(uint64_t dpad) {
    const uint64_t pressed = dpad & ~g_diag_held;
    g_diag_held = dpad;
    if (pressed == 0) return;
    // F2.5p: D-pad left dumps the targets (was A, F2.5o: too hard to press with R3 held); right cycles the category.
    if (pressed & HidNpadButton_Left) g_dump_request.fetch_add(1, std::memory_order_relaxed);
    if (pressed & HidNpadButton_Down) g_trace_stop.fetch_add(1, std::memory_order_relaxed); // S2-R (index stays >= 0)
    uint32_t v = g_draw_diag.load(std::memory_order_relaxed);
    uint32_t category = v & 0xFF, index = (v >> 8) & 0xFF;
    if (pressed & HidNpadButton_Right) category = (category + 1) % kDiagCategories, index = 0;
    if (pressed & HidNpadButton_Up) index = std::min(index + 1, kDiagMaxIndex);
    if (pressed & HidNpadButton_Down) index = index ? index - 1 : 0;
    g_draw_diag.store(category | (index << 8), std::memory_order_relaxed);
}

// G143 (PAINT): the GamePad's touch screen. Handheld, the console's touch screen (1280x720 panel, the game's screen).
// In the dock, a pointer (debug menu or TTT2_NX_POINTER=on): the controller's gyro moves it (HOS axes: x right,
// y forward, z up, rotations per second; turning right is -z, tilting up +x), A held touches (G148 b; before ZL or ZR), L3 centres it.
// Those buttons then go to the pointer only. Gyro: player 1's Pro Controller, else the right Joy-Con of a pair,
// else the handheld Joy-Cons. Untested on hardware when written.
struct Pointer {
    bool sensors = false;
    HidSixAxisSensorHandle handles[4]{}; // handheld, No1 full key, No1 Joy-Con pair (left, right)
    int current = -1;
    uint64_t last_sampling = 0;
    float x = 0.5f, y = 0.5f;
    bool logged = false;
};
Pointer g_pointer;
bool g_touch_ready = false;
bool g_paint_gate = true;  // G147 c: touch (and pointer) only on PAINT's screen; TTT2_NX_PAINT_GATE=0: everywhere
bool g_paint_log = false;  // G145 c: TTT2_NX_PAINT_LOG=1
bool g_paint_write_back = true; // G147 c: TTT2_NX_PAINT_WRITE_BACK=0: PAINT's targets not copied to guest memory
bool g_paint_open = false;
int g_paint_state = -2, g_paint_tool = -2;
uint32_t g_paint_lines = 0;
std::chrono::steady_clock::time_point g_paint_start;

// G147 c (Petexy's title/paint.cpp, d452d41): CUSTOMIZE > PAINT from the title's own paint object. **0x107A71EC is the
// customize manager; manager + 0x6A7D8 its realtime paint object. Its word at +60 is the state (0 none, 1 CUSTOMIZE's
// menus, 4 PAINT's first dialog, 5 the paint screen, 8 a moment as the camera tool is left, 7 the thumbnail shot and
// its questions) and at +68 the tool (0 pen, 1 eraser, 2 history, 3 camera: PAINT POSITION). The strokes are 256 x 256
// RGBA8 targets the title reads with the CPU (to keep them on the model and save them): while the mode is open
// (state > 1) the renderer copies them to guest memory. Before (G144 a/G145 c): archive reads, which failed (b12-1).
constexpr uint32_t kCustomize = 0x107A71EC, kPaintObject = 0x6A7D8, kPaintState = 60, kPaintTool = 68;
constexpr uint32_t kPaintTileBytes = 256 * 256 * 4;

std::optional<uint32_t> guest_word(uint32_t address) {
    if (address == 0 || !guest_memory_committed(address, 4)) return std::nullopt;
    return ppc::ld32(guest_base(), address);
}

// The state and the tool (-1: no paint object).
std::pair<int, int> read_paint() {
    const std::optional<uint32_t> holder = guest_word(kCustomize);
    const std::optional<uint32_t> manager = holder ? guest_word(*holder) : std::nullopt;
    const std::optional<uint32_t> paint = manager && *manager ? guest_word(*manager + kPaintObject) : std::nullopt;
    if (!paint || *paint == 0) return {-1, -1};
    const std::optional<uint32_t> state = guest_word(*paint + kPaintState), tool = guest_word(*paint + kPaintTool);
    return {state ? static_cast<int>(*state) : -1, tool ? static_cast<int>(*tool) : -1};
}

void pointer_sensors(bool on) {
    if (on == g_pointer.sensors) return;
    static bool have_handles = false;
    if (on && !have_handles) {
        hidGetSixAxisSensorHandles(&g_pointer.handles[0], 1, HidNpadIdType_Handheld, HidNpadStyleTag_NpadHandheld);
        hidGetSixAxisSensorHandles(&g_pointer.handles[1], 1, HidNpadIdType_No1, HidNpadStyleTag_NpadFullKey);
        hidGetSixAxisSensorHandles(&g_pointer.handles[2], 2, HidNpadIdType_No1, HidNpadStyleTag_NpadJoyDual);
        have_handles = true;
    }
    for (auto& h : g_pointer.handles) {
        const Result rc = on ? hidStartSixAxisSensor(h) : hidStopSixAxisSensor(h);
        if (R_FAILED(rc)) std::fprintf(stderr, "ttt2: nx: pointer: six-axis sensor %s: rc 0x%X\n", on ? "start" : "stop", rc);
    }
    g_pointer.sensors = on;
    g_pointer.current = -1;
    std::fprintf(stderr, "ttt2: nx: pointer (G143, PAINT): gyro %s\n", on ? "on" : "off");
}

// Moves the pointer by the gyro samples since the last poll (200 Hz).
void pointer_update(const PadState& p1) {
    auto& st = debug_state();
    int which = -1;
    const uint32_t style = padGetStyleSet(&p1);
    if (style & HidNpadStyleTag_NpadFullKey) which = 1;
    else if (style & HidNpadStyleTag_NpadJoyDual) which = (padGetAttributes(&p1) & HidNpadAttribute_IsRightConnected) ? 3 : 2;
    else if (style & HidNpadStyleTag_NpadHandheld) which = 0;
    if (which < 0) return;
    if (which != g_pointer.current) {
        g_pointer.current = which;
        g_pointer.last_sampling = 0;
        std::fprintf(stderr, "ttt2: nx: pointer: gyro of the %s\n",
                     which == 0 ? "handheld Joy-Cons" : which == 1 ? "Pro Controller" : which == 3 ? "right Joy-Con" : "left Joy-Con");
    }
    HidSixAxisSensorState s[16];
    const size_t n = hidGetSixAxisSensorStates(g_pointer.handles[which], s, 16);
    const float gain = st.pointer_gain.load(std::memory_order_relaxed);
    const float sx = st.pointer_invert_x.load(std::memory_order_relaxed) ? -1.0f : 1.0f;
    const float sy = st.pointer_invert_y.load(std::memory_order_relaxed) ? -1.0f : 1.0f;
    for (size_t i = n; i-- > 0;) { // oldest first
        if (g_pointer.last_sampling != 0 && s[i].sampling_number <= g_pointer.last_sampling) continue;
        if (!(s[i].attributes & HidSixAxisSensorAttribute_IsConnected)) continue;
        g_pointer.last_sampling = s[i].sampling_number;
        const float dt = static_cast<float>(std::clamp<uint64_t>(s[i].delta_time, 1000000, 50000000)) * 1e-9f;
        // Same angle per pixel on both axes: a turn sweeps `gain` widths, so 1280/720 times as many heights.
        g_pointer.x += sx * -s[i].angular_velocity.z * dt * gain;
        g_pointer.y += sy * -s[i].angular_velocity.x * dt * gain * (1280.0f / 720.0f);
    }
    if (n > 0 && !g_pointer.logged) {
        g_pointer.logged = true;
        std::fprintf(stderr, "ttt2: nx: pointer: first gyro sample %.3f %.3f %.3f rot/s, accel %.2f %.2f %.2f g\n",
                     s[0].angular_velocity.x, s[0].angular_velocity.y, s[0].angular_velocity.z, s[0].acceleration.x,
                     s[0].acceleration.y, s[0].acceleration.z);
    }
    g_pointer.x = std::clamp(g_pointer.x, 0.0f, 1.0f);
    g_pointer.y = std::clamp(g_pointer.y, 0.0f, 1.0f);
}

// HD Rumble per physical Switch pad (pad 0 = Handheld / Npad 1, pads 1-3 = Npad 2-4).
struct PadRumble {
    HidNpadIdType id = HidNpadIdType_Other;
    HidNpadStyleTag tag = static_cast<HidNpadStyleTag>(0);
    HidVibrationDeviceHandle handles[2]{};
    s32 count = 0;
    float last_low = 0.0f;
    float last_high = 0.0f;
    uint64_t last_send_ms = 0;
};
bool g_rumble_enabled = true;
std::array<PadRumble, kPads> g_pad_rumble{};

void rumble_send(PadRumble& pr, float low, float high, uint64_t now_ms) {
    if (pr.count <= 0) return;
    // Calibrated dual-band HD Rumble for Switch LRA actuators:
    // - low (f12): continuous analog heavy motor (0..1) with gamma curve & dynamic bass frequency.
    // - high (f13): crisp impact pulse (binary 0/1 on PS3) kept subtle so it never masks low's dynamics.
    const float cl = std::clamp(low, 0.0f, 1.0f);
    const float ch = std::clamp(high, 0.0f, 1.0f);
    const float amp_l = cl > 0.0f ? std::pow(cl, 1.35f) * 0.56f : 0.0f;
    const float amp_h = ch > 0.0f ? (0.14f + cl * 0.14f) * ch : 0.0f;
    const float freq_l = 80.0f + cl * 60.0f;   // 80..140 Hz (deep thump -> punchy impact)
    const float freq_h = 240.0f + cl * 80.0f;  // 240..320 Hz (crisp hit texture)
    HidVibrationValue vals[2]{};
    for (s32 i = 0; i < pr.count; ++i) {
        vals[i].amp_low = amp_l;
        vals[i].freq_low = freq_l;
        vals[i].amp_high = amp_h;
        vals[i].freq_high = freq_h;
    }
    hidSendVibrationValues(pr.handles, vals, pr.count);
    pr.last_low = cl;
    pr.last_high = ch;
    pr.last_send_ms = now_ms;
}

void rumble_ensure_handles(int pad_idx, const PadState& pad) {
    PadRumble& pr = g_pad_rumble[static_cast<size_t>(pad_idx)];
    HidNpadIdType id = HidNpadIdType_No1;
    HidNpadStyleTag tag = static_cast<HidNpadStyleTag>(0);
    s32 count = 0;
    const uint32_t style = padGetStyleSet(&pad);
    if (pad_idx == 4) {
        if (pad.active_handheld) {
            id = HidNpadIdType_Handheld;
            tag = HidNpadStyleTag_NpadHandheld;
            count = 2;
        }
    } else {
        id = static_cast<HidNpadIdType>(HidNpadIdType_No1 + pad_idx);
        if (style & HidNpadStyleTag_NpadFullKey) {
            tag = HidNpadStyleTag_NpadFullKey;
            count = 1;
        } else if (style & HidNpadStyleTag_NpadJoyDual) {
            tag = HidNpadStyleTag_NpadJoyDual;
            count = 2;
        } else if (style & HidNpadStyleTag_NpadJoyLeft) {
            tag = HidNpadStyleTag_NpadJoyLeft;
            count = 1;
        } else if (style & HidNpadStyleTag_NpadJoyRight) {
            tag = HidNpadStyleTag_NpadJoyRight;
            count = 1;
        }
    }
    if (count == 0) {
        pr.count = 0;
        pr.tag = static_cast<HidNpadStyleTag>(0);
        return;
    }
    if (pr.id == id && pr.tag == tag && pr.count == count) return;
    if (pr.count > 0 && (pr.last_low > 0.0f || pr.last_high > 0.0f)) {
        rumble_send(pr, 0.0f, 0.0f, 0);
    }
    std::memset(pr.handles, 0, sizeof(pr.handles));
    const Result rc = hidInitializeVibrationDevices(pr.handles, count, id, tag);
    if (R_SUCCEEDED(rc)) {
        pr.id = id;
        pr.tag = tag;
        pr.count = count;
        pr.last_low = 0.0f;
        pr.last_high = 0.0f;
        pr.last_send_ms = 0;
    } else {
        pr.count = 0;
        std::fprintf(stderr, "ttt2: nx: rumble: hidInitializeVibrationDevices(pad=%d id=%d tag=0x%X) rc=0x%X\n",
                     pad_idx, static_cast<int>(id), static_cast<unsigned>(tag), rc);
    }
}

} // namespace

void input_init() {
    padConfigureInput(4, HidNpadStyleSet_NpadFullCtrl | HidNpadStyleTag_NpadJoyLeft |
                             HidNpadStyleTag_NpadJoyRight | HidNpadStyleTag_NpadGc);
    // G198: single Joy-Cons are held sideways (for the system's controller screen too).
    if (const char* v = std::getenv("TTT2_NX_JOYCON_SIDEWAYS"); v && std::strcmp(v, "0") == 0) g_sideways = false;
    if (g_sideways) hidSetNpadJoyHoldType(HidNpadJoyHoldType_Horizontal);
    std::fprintf(stderr, "ttt2: nx: single Joy-Cons (G198): %s\n", g_sideways ? "sideways" : "off (TTT2_NX_JOYCON_SIDEWAYS=0)");
    padInitialize(&g_pads[0], HidNpadIdType_No1);
    padInitialize(&g_pads[1], HidNpadIdType_No2);
    padInitialize(&g_pads[2], HidNpadIdType_No3);
    padInitialize(&g_pads[3], HidNpadIdType_No4);
    padInitialize(&g_pads[4], HidNpadIdType_Handheld);
    hidInitializeTouchScreen(); // G143 (PAINT)
    g_touch_ready = true;
    // G147 c: PAINT from the title's paint object (read_paint), see above.
    if (const char* v = std::getenv("TTT2_NX_PAINT_LOG"); v && std::strcmp(v, "1") == 0) g_paint_log = true;
    if (const char* v = std::getenv("TTT2_NX_PAINT_GATE"); v && std::strcmp(v, "0") == 0) g_paint_gate = false;
    if (const char* v = std::getenv("TTT2_NX_PAINT_WRITE_BACK"); v && std::strcmp(v, "0") == 0) g_paint_write_back = false;
    g_paint_start = std::chrono::steady_clock::now();
    std::fprintf(stderr, "ttt2: nx: PAINT (G147 c): from the title's paint object; touch %s, strokes to guest memory %s\n",
                 g_paint_gate ? "only on its screen" : "everywhere (TTT2_NX_PAINT_GATE=0)",
                 g_paint_write_back ? "while it is open" : "off (TTT2_NX_PAINT_WRITE_BACK=0)");
    if (const char* v = std::getenv("TTT2_NX_RUMBLE"); v && std::strcmp(v, "0") == 0) g_rumble_enabled = false;
    std::fprintf(stderr, "ttt2: nx: rumble: %s\n", g_rumble_enabled ? "on" : "off (TTT2_NX_RUMBLE=0)");
    g_ready = true;
}

void input_stop_rumble() {
    for (auto& pr : g_pad_rumble) {
        if (pr.count > 0 && (pr.last_low > 0.0f || pr.last_high > 0.0f)) {
            rumble_send(pr, 0.0f, 0.0f, 0);
        }
    }
}

void input_request_controller_applet() {
    g_applet_requested.store(true, std::memory_order_release);
}

void input_set_own_check(std::function<bool(bool)> check) {
    std::lock_guard lock(g_check_mutex);
    g_own_check = std::move(check);
}

void input_poll() {
    if (!g_ready) return;
    if (g_applet_requested.exchange(false, std::memory_order_acq_rel)) {
        input_stop_rumble();
        HidLaControllerSupportArg arg;
        hidLaCreateControllerSupportArg(&arg);
        arg.hdr.player_count_min = 1;
        arg.hdr.player_count_max = 4;
        arg.hdr.enable_take_over_connection = 1;
        arg.hdr.enable_left_justify = 1;
        arg.hdr.enable_permit_joy_dual = 1;
        arg.hdr.enable_single_mode = 0;
        HidLaControllerSupportResultInfo res{};
        const Result rc = hidLaShowControllerSupportForSystem(&res, &arg, false);
        if (g_sideways) hidSetNpadJoyHoldType(HidNpadJoyHoldType_Horizontal);
        std::fprintf(stderr, "ttt2: nx: controllers (4P): applet rc=0x%X players=%d selected=0x%X\n",
                     rc, static_cast<int>(res.player_count), static_cast<unsigned>(res.selected_id));
        g_plus_held = {};
        g_grip_logged.fill(-1);
    }
    std::array<os::GamepadState, kPads> states{};
    std::array<bool, kPads> present{};
    int count = 0;
    uint64_t diag_dpad = 0;
    uint64_t all_held = 0;
    bool any_combo = false;
    std::array<Grip, kPads> grips{}; // G202: for the Single Joy-Con profiles
    for (int i = 0; i < kPads; ++i) {
        padUpdate(&g_pads[i]);
        present[i] = connected(g_pads[i]);
        if (!present[i]) continue;
        ++count;
        grips[i] = g_sideways ? grip(g_pads[i]) : Grip::kWhole;
        const uint64_t held = padGetButtons(&g_pads[i]);
        all_held |= held;
        if (diag_combination(held, diag_dpad)) { any_combo = true; continue; } // (F2.5n: nothing to the title)
        if (debug_state().menu_open.load(std::memory_order_relaxed)) continue;
        const Grip g = g_sideways ? grip(g_pads[i]) : Grip::kWhole;
        if (static_cast<int>(g) != g_grip_logged[i]) {
            g_grip_logged[i] = static_cast<int>(g);
            std::fprintf(stderr, "ttt2: nx: pad %d (G198): style 0x%X, attributes 0x%X: %s\n", i + 1,
                         padGetStyleSet(&g_pads[i]), padGetAttributes(&g_pads[i]),
                         g == Grip::kLeft ? "single left Joy-Con, sideways" : g == Grip::kRight ? "single right Joy-Con, sideways" : "whole controller");
        }
        if (g != Grip::kWhole) {
            states[i].buttons = sideways_buttons(held, g);
            // The left Joy-Con's top points left (its up is left, its rail up); the right one's top points right.
            const HidAnalogStickState s0 = padGetStickPos(&g_pads[i], 0), s1 = padGetStickPos(&g_pads[i], 1);
            const auto mag = [](const HidAnalogStickState& s) { return std::abs(s.x) + std::abs(s.y); };
            const HidAnalogStickState s = g == Grip::kLeft ? s0 : (mag(s1) >= mag(s0) ? s1 : s0);
            states[i].left_x = stick(g == Grip::kLeft ? -s.y : s.y);
            states[i].left_y = stick(g == Grip::kLeft ? s.x : -s.x);
            static std::array<uint64_t, kPads> last{};
            if (held != last[i] && g_sideways_lines < 200) {
                ++g_sideways_lines;
                std::fprintf(stderr, "ttt2: nx: pad %d (G198): sideways buttons 0x%llX -> 0x%X\n", i + 1,
                             static_cast<unsigned long long>(held), states[i].buttons);
            }
            last[i] = held;
            continue;
        }
        // G216: R3 + Minus opens the menus: with R3 held, Minus does not reach the title.
        const uint64_t to_title = (held & HidNpadButton_StickR) ? held & ~HidNpadButton_Minus : held;
        for (const Map& m : kButtons) {
            if (to_title & m.pad) states[i].buttons |= m.vpad;
        }
        const HidAnalogStickState l = padGetStickPos(&g_pads[i], 0), r = padGetStickPos(&g_pads[i], 1);
        states[i].left_x = stick(l.x);
        states[i].left_y = stick(l.y); // libnx: up positive
        states[i].right_x = stick(r.x);
        states[i].right_y = stick(r.y);
    }

    debug_menu_handle_input(all_held, any_combo); // S2-T: every poll (it only tracks the buttons during the combination)
    const bool menu_open = debug_state().menu_open.load(std::memory_order_relaxed);
    if (menu_open) {
        for (auto& s : states) s = {};
    }

    // G147 c: PAINT's state from the title; its strokes go back to guest memory while it is open.
    const auto [paint_state, paint_tool] = read_paint();
    const bool paint_open = paint_state > 1;
    if (paint_open != g_paint_open) {
        g_paint_open = paint_open;
        if (g_paint_write_back) gpu::set_cpu_read_targets(paint_open ? kPaintTileBytes : 0);
    }
    if ((paint_state != g_paint_state || paint_tool != g_paint_tool) && g_paint_lines < 400) {
        ++g_paint_lines;
        const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - g_paint_start).count();
        std::fprintf(stderr, "ttt2: nx: PAINT (G147 c): %.2f s: state %d, tool %d\n", t, paint_state, paint_tool);
    }
    g_paint_state = paint_state;
    g_paint_tool = paint_tool;
    const bool paint_screen = paint_state == 5 || paint_state == 8;
    debug_state().paint_active.store(paint_screen, std::memory_order_relaxed);
    // G143 (PAINT): the touch screen, then the pointer. G147 c: only on PAINT's screen; the pointer only docked.
    const bool paint = !g_paint_gate || paint_screen;
    const bool docked = appletGetOperationMode() == AppletOperationMode_Console;
    bool touch = false;
    float touch_x = 0.0f, touch_y = 0.0f;
    if (g_touch_ready && !menu_open && paint) {
        HidTouchScreenState ts = {};
        if (hidGetTouchScreenStates(&ts, 1) && ts.count > 0) {
            touch = true;
            touch_x = static_cast<float>(ts.touches[0].x) / 1280.0f;
            touch_y = static_cast<float>(ts.touches[0].y) / 720.0f;
        }
    }
    {
        auto& ds = debug_state();
        // G148 b: on by default in the dock, on PAINT's screen with a drawing tool (the camera tool, 3, keeps A for the
        // title); A held touches (before: ZL or ZR) and A no longer reaches the title there. B still finishes (b14-2:
        // state 5 -> 7 on B), the d-pad still changes the tool.
        const bool pointer = ds.pointer_mode.load(std::memory_order_relaxed) && paint && docked &&
                             (!g_paint_gate || paint_tool != 3);
        ds.pointer_active.store(pointer, std::memory_order_relaxed);
        pointer_sensors(pointer);
        bool down = false;
        if (pointer) {
            pointer_update(g_pads[0]);
            if (all_held & HidNpadButton_StickL) g_pointer.x = 0.5f, g_pointer.y = 0.5f;
            down = !menu_open && !any_combo && (all_held & HidNpadButton_A) != 0;
            for (auto& s : states) s.buttons &= ~(os::vpad::kA | os::vpad::kStickL);
            if (down && !touch) {
                touch = true;
                touch_x = g_pointer.x;
                touch_y = g_pointer.y;
            }
            ds.pointer_x.store(g_pointer.x, std::memory_order_relaxed);
            ds.pointer_y.store(g_pointer.y, std::memory_order_relaxed);
        }
        ds.pointer_down.store(down, std::memory_order_relaxed);
    }

    g_diag_combo.store(any_combo, std::memory_order_relaxed);
    diag_step(diag_dpad);

    const bool joined = std::any_of(g_owners.begin(), g_owners.end(), [](const auto& o) { return o.has_value(); });
    bool own = false;
    {
        std::lock_guard lock(g_check_mutex);
        if (g_own_check) own = g_own_check(joined);
    }
    if (own != g_own) {
        g_own = own;
        g_owners = {};
        std::fprintf(stderr, "ttt2: nx: players (G200): %s\n",
                     own ? "own controllers (join with +)" : "fixed: pad 1 the GamePad, pads 2-4 Pro 1-3");
    }
    for (auto& owner : g_owners) {
        if (owner && !present[*owner]) owner.reset();
    }
    const auto now = std::chrono::steady_clock::now();
    int pad_mask = 0;
    for (int i = 0; i < kPads; ++i) {
        if (present[i]) pad_mask |= (1 << i);
    }
    if (pad_mask != g_last_pad_mask) {
        g_last_pad_mask = pad_mask;
        std::fprintf(stderr, "ttt2: nx: pads (4P): %d connected (mask 0x%X)\n", count, static_cast<unsigned>(pad_mask));
    }
    for (int i = 0; i < kPads; ++i) {
        const bool plus = present[i] && (states[i].buttons & os::vpad::kPlus);
        const bool pressed = plus && !g_plus_held[i];
        g_plus_held[i] = plus;
        if (!g_own || !pressed) continue;
        if (std::find(g_owners.begin(), g_owners.end(), i) != g_owners.end()) continue;
        const auto free = std::find(g_owners.begin(), g_owners.end(), std::nullopt);
        if (free == g_owners.end()) continue;
        *free = i;
        std::fprintf(stderr, "ttt2: nx: players (4P): pad %d joined as P%zu\n",
                     i + 1, static_cast<size_t>(free - g_owners.begin()) + 1);
    }

    os::GamepadState gamepad{};
    std::array<std::optional<os::GamepadState>, os::kProControllers> pro{};
    std::array<int, kOwners> fixed_slot_to_pad;
    fixed_slot_to_pad.fill(-1);
    // G202: what drives each of the title's controllers (the GamePad = P1, Pro 1-3 = P2-P4), for the Joy-Con profiles.
    std::array<SlotGrip, 4> slots;
    slots.fill(SlotGrip::kNone);
    const auto drives = [&](size_t slot, int pad) {
        if (slot < slots.size() && slots[slot] == SlotGrip::kNone)
            slots[slot] = grips[static_cast<size_t>(pad)] == Grip::kWhole ? SlotGrip::kWhole : SlotGrip::kJoyCon;
    };
    // G200 + 4P: outside the modes for several players, pack all present pads sequentially without gaps
    // so P1-P4 (GamePad + Pro 1-3) always map cleanly even when Handheld or a wireless slot is absent.
    if (!g_own) {
        size_t slot = 0;
        for (int i = 0; i < kPads && slot < kOwners; ++i) {
            if (!present[i]) continue;
            fixed_slot_to_pad[slot] = i;
            if (slot == 0) {
                gamepad = states[i];
                drives(0, i);
            } else if (slot - 1 < pro.size()) {
                pro[slot - 1] = states[i];
                drives(slot, i);
            }
            ++slot;
        }
    }
    for (int i = 0; i < kPads && g_own; ++i) {
        if (!present[i]) continue;
        const auto owned = std::find(g_owners.begin(), g_owners.end(), i);
        if (owned == g_owners.begin()) {
            gamepad = states[i];
            drives(0, i);
        } else if (owned != g_owners.end()) {
            pro[static_cast<size_t>(owned - g_owners.begin()) - 1] = states[i];
            drives(static_cast<size_t>(owned - g_owners.begin()), i);
        } else if (!g_owners[0]) {
            merge(gamepad, states[i]);
            drives(0, i);
        }
    }
    // As on the PC: VS Battle and Pair Play need a Pro Controller connected beyond the GamePad's device.
    size_t connected_pros = static_cast<size_t>(std::min(std::max(count - 1, 0), os::kProControllers));
    for (size_t c = 1; c < kOwners; ++c) {
        if (g_owners[c]) connected_pros = std::max(connected_pros, c);
    }
    for (size_t c = 0; c < connected_pros; ++c) {
        if (!pro[c]) pro[c] = os::GamepadState{};
    }
    // G144 a: what reaches the title (TTT2_NX_PAINT_LOG=1; confirm and eraser), up to 2000 lines.
    if (g_paint_log) {
        static uint32_t last_buttons = 0, lines = 0;
        static bool last_touch = false;
        if ((gamepad.buttons != last_buttons || touch != last_touch) && lines < 2000) {
            ++lines;
            std::fprintf(stderr, "ttt2: nx: PAINT input: buttons 0x%08X, touch %d at %.0f,%.0f%s\n", gamepad.buttons,
                         touch ? 1 : 0, touch_x * 1280.0f, touch_y * 720.0f, debug_state().pointer_active.load(std::memory_order_relaxed) ? " (pointer)" : "");
        }
        last_buttons = gamepad.buttons;
        last_touch = touch;
    }
    gamepad.touch = touch;
    gamepad.touch_x = touch_x;
    gamepad.touch_y = touch_y;
    os::set_gamepad_state(gamepad);
    os::set_pro_controller_states(pro);
    if (!menu_open) joycon_profiles_update(slots);

    // Update Switch HD Rumble from the title's dual-band motor state.
    {
        const uint64_t now_ms = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count());
        std::array<float, kPads> pad_low{};
        std::array<float, kPads> pad_high{};
        if (g_rumble_enabled && !menu_open) {
            const auto rumble = os::get_rumble_states();
            for (size_t s = 0; s < rumble.size(); ++s) {
                if ((rumble[s].low <= 0.0f && rumble[s].high <= 0.0f) || now_ms >= rumble[s].expire_ms) continue;
                int target_pad = -1;
                if (g_own) {
                    if (s < g_owners.size() && g_owners[s]) target_pad = *g_owners[s];
                } else {
                    if (s < fixed_slot_to_pad.size()) target_pad = fixed_slot_to_pad[s];
                }
                if (target_pad >= 0 && target_pad < kPads && present[target_pad]) {
                    // Smooth fade-out over the last 35 ms so short hits feel crisp instead of buzzing.
                    const uint64_t rem = rumble[s].expire_ms - now_ms;
                    const float env = rem < 35u ? static_cast<float>(rem) / 35.0f : 1.0f;
                    const size_t idx = static_cast<size_t>(target_pad);
                    pad_low[idx] = std::max(pad_low[idx], rumble[s].low * env);
                    pad_high[idx] = std::max(pad_high[idx], rumble[s].high * env);
                }
            }
        }
        for (int i = 0; i < kPads; ++i) {
            PadRumble& pr = g_pad_rumble[static_cast<size_t>(i)];
            if (!present[i]) {
                pr.count = 0;
                pr.last_low = 0.0f;
                pr.last_high = 0.0f;
                continue;
            }
            rumble_ensure_handles(i, g_pads[i]);
            const float tl = pad_low[static_cast<size_t>(i)];
            const float th = pad_high[static_cast<size_t>(i)];
            const bool active = tl > 0.0f || th > 0.0f;
            if (std::fabs(tl - pr.last_low) > 0.015f || std::fabs(th - pr.last_high) > 0.015f ||
                (active && now_ms - pr.last_send_ms >= 20)) {
                rumble_send(pr, tl, th, now_ms);
            }
        }
    }
}

} // namespace cafe::host::nx
