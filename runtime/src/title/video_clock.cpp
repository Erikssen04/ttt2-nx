// The clock the title's video player (CRI Mana) shows its pictures by (G157).
//
// The player (criManaPlayer_Create, sub_090C2F58, its only caller) sets its
// master timer with sub_090CF830 (r3: the player's CriMvPly, r4: the timer
// type, stored at +0x434): 0 none, 1 the system timer (OSGetTime), 2 the
// sound voice's played samples (AXGetVoiceOffsets), the title's choice. Our
// AX moves a voice's position in 3 ms frames, so with type 2 the video time
// moves in 3 ms steps and the picture shown changes a vsync early or late in
// bursts (b20-3: 3-1 cadences for 3-6 s; ANALISIS-GEMINI-VIBRACION.md).
//
// [dev] TTT2_NX_MANA_SYSTIMER=1 asks for type 1 in its place: the video
// follows the system clock and no longer the sound (it does not wait for the
// sound if the sound stops; a video of 2 minutes drifts a few ms at most).
// Default 0: the title's type.
//
// G185c (idea G158): [dev] TTT2_NX_MANA_VSYNC_CLOCK=1 forces type 1 AND
// quantizes CriManaTimer::GetTime (sub_090C7910) to the display's last vsync
// tick (cafe::gpu::swap_status().last_vsync). In b21-1, type 1 alone still had
// 3-1 bursts because the video thread read OSGetTime() with ~5 ms jitter
// against the vsync edge; quantizing to last_vsync removes that jitter.

#include "cafe/ppc_ops.h"
#include "gpu/gpu.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace cafe::os {
int64_t os_time_from_timebase(uint64_t tb);
} // namespace cafe::os

namespace {

bool mana_vsync_clock_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("TTT2_NX_MANA_VSYNC_CLOCK");
        return v != nullptr && std::strcmp(v, "0") != 0;
    }();
    return on;
}

} // namespace

PPC_FUNC(sub_090CF830_orig);
PPC_FUNC(sub_090CF830) {
    static const bool system_timer = [] {
        const char* v = std::getenv("TTT2_NX_MANA_SYSTIMER");
        return v != nullptr && std::strcmp(v, "0") != 0;
    }();
    const bool vsync_clock = mana_vsync_clock_enabled();
    const uint32_t asked = static_cast<uint32_t>(ctx.r[4]);
    if ((system_timer || vsync_clock) && asked == 2) ctx.r[4] = 1;
    std::fprintf(stderr, "ttt2: video: master timer %u (%s%s) for player %08X (TTT2_NX_MANA_SYSTIMER / VSYNC_CLOCK)\n",
                 static_cast<uint32_t>(ctx.r[4]), ctx.r[4] == 1 ? "system clock" : ctx.r[4] == 2 ? "sound" : "none",
                 vsync_clock ? ", vsync-quantized" : "", static_cast<uint32_t>(ctx.r[3]));
    sub_090CF830_orig(ctx, base);
}

// CriManaTimer::GetTime(CriManaTimer* this /*r3*/, uint64_t* out_time /*r4*/, uint64_t* out_unit /*r5*/)
PPC_FUNC(sub_090C7910_orig);
PPC_FUNC(sub_090C7910) {
    if (!mana_vsync_clock_enabled()) {
        sub_090C7910_orig(ctx, base);
        return;
    }
    const uint32_t self = ctx.r[3];
    const uint32_t out_time = ctx.r[4];
    const uint32_t out_unit = ctx.r[5];
    if (PPC_LOAD_U32(self + 16) != 1) {
        sub_090C7910_orig(ctx, base);
        return;
    }
    const uint64_t last_vsync = cafe::gpu::swap_status().last_vsync;
    if (last_vsync == 0) {
        sub_090C7910_orig(ctx, base);
        return;
    }
    constexpr uint64_t kTimerHz = 62156250ULL; // bus_clock >> 2 (coreinit_misc.cpp)
    constexpr uint64_t kUnit = 1000000ULL;
    constexpr uint64_t kWrapUs = (~0ULL) / kTimerHz; // 64-bit (os_ticks * 1e6) wrap period (~296.78 s)
    const int64_t os_ticks = cafe::os::os_time_from_timebase(last_vsync);
    // Match sub_090C7910_orig's exact 64-bit truncated multiply (mulhwu/mullw) so now_us shares
    // the exact same modulo-2^64 domain as start_us written by CriManaTimer::Start().
    const uint64_t now_us = (static_cast<uint64_t>(os_ticks) * kUnit) / kTimerHz;
    const uint64_t start_us = (static_cast<uint64_t>(PPC_LOAD_U32(self)) << 32) | PPC_LOAD_U32(self + 4);
    uint64_t elapsed_us = 0ULL;
    if (now_us >= start_us) {
        elapsed_us = now_us - start_us;
    } else if (start_us - now_us > 100000ULL) {
        // Real 296.78 s 64-bit multiply wrap (not frame-0 vsync slightly before Start()).
        elapsed_us = (kWrapUs - start_us) + now_us;
    }
    PPC_STORE_U32(out_unit, 0u);
    PPC_STORE_U32(out_unit + 4, static_cast<uint32_t>(kUnit));
    PPC_STORE_U32(out_time, static_cast<uint32_t>(elapsed_us >> 32));
    PPC_STORE_U32(out_time + 4, static_cast<uint32_t>(elapsed_us));
}
