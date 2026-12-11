// nx G186b/G186c/G190: optional audio quality-of-life enhancements for TTT2 Wii U.
//
// 1) G186b/G187a (TTT2_NX_SELECT_WELCOME, default 1; =0 disables):
//    Plays the unused announcer line "Welcome to the King of Iron Fist Tag Tournament 2"
//    clean/dry without the 500/1000 ms stadium-echo link taps: tone 1 (LNK_sel_syvo_gamestart2,
//    direct kSoundTable ID 0x0534 in se_Slt_StartChar.nus3bank; tone 0 / 0x2145 adds 4 echo taps)
//    once on entering Character Select (when CharaSelectMode::Impl::state_main first runs and
//    both se_Slt_StartChar.nus3bank and the Lumen UI are loaded).
//
// 2) G186c/G191a/G192a (TTT2_NX_FULL_KO_SCREAM, default 1; =0 disables):
//    (a) Protects a defeated fighter's K.O. Scream (sub_07752B68 called from 0x07754B24) from
//        subsequent se_Chr_* voice calls in sub_07752B68 during 4000 ms.
//    (b) Captures the NuSound3 bank & voice object of the active K.O. Scream in sub_08D9F6BC.
//    (c) Blocks Group::ApplyStateToVoice KeyOff (sub_08DB0A1C called from 0x08DB4D54, which
//        cuts off K.O. Screams at ~920 ms / ~55 frames on 60 FPS console) for g_ko_voice only
//        during the 4000 ms window (reset on round start / HP>0). The voice still ends cleanly
//        when its PCM/ADPCM sample finishes naturally, and bank unloads / Stop are untouched.
//    (d) Blocks BankKeyOff (sub_078CF6B4, replay skip) for g_ko_bank during the same window.

#include "cafe/ppc_ops.h"

#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

bool select_welcome_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("TTT2_NX_SELECT_WELCOME");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return on;
}

bool g_welcome_pending = false;

bool full_ko_scream_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("TTT2_NX_FULL_KO_SCREAM");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return on;
}

int64_t steady_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

std::atomic<uint32_t> g_ko_player{0};
std::atomic<int64_t> g_ko_until_ms{0};
std::atomic<bool> g_in_ko_play{false};
std::atomic<uint32_t> g_ko_bank{0};
std::atomic<uint32_t> g_ko_voice{0};
std::atomic<bool> g_ko_keyoff_logged{false};
std::atomic<int64_t> g_ko_t0_ms{0};

// G196a: time only. Before (G192a) the window also closed when the K.O.'d player's word at +96 went above 0; during
// the K.O. replay the title restores that state, so the window closed before the ~920 ms group KeyOff (G195-a: voice
// captured, 0 "blocked GroupKeyOff" and 0 "not blocked" lines). A new K.O. restarts it.
bool ko_window_active(uint8_t* /*base*/, int64_t now_ms) {
    const int64_t until = g_ko_until_ms.load(std::memory_order_relaxed);
    if (until == 0) return false;
    if (now_ms >= until) {
        g_ko_until_ms.store(0, std::memory_order_relaxed);
        g_ko_player.store(0, std::memory_order_relaxed);
        return false;
    }
    return true;
}

// G196a: up to 6 lines per K.O. about the K.O. voice (G217: only the blocked KeyOffs are logged now).
std::atomic<int> g_ko_voice_lines{0};
bool ko_voice_line() { return g_ko_voice_lines.fetch_add(1, std::memory_order_relaxed) < 6; }

} // namespace

PPC_FUNC(sub_078DD6FC); // uint32_t PlaySound(uint32_t sound_id)

// CharaSelectMode::Impl::state_req2 — runs once on entering character select (queues se_Slt_StartChar.nus3bank).
PPC_FUNC(sub_07160284_orig);
PPC_FUNC(sub_07160284) {
    if (select_welcome_enabled()) g_welcome_pending = true;
    sub_07160284_orig(ctx, base);
}

// CharaSelectMode::Impl::state_main — per-frame loop once bank + Lumen UI are loaded.
PPC_FUNC(sub_071626A8_orig);
PPC_FUNC(sub_071626A8) {
    sub_071626A8_orig(ctx, base);
    if (!g_welcome_pending) return;
    g_welcome_pending = false;
    uint32_t saved_r[10];
    for (int i = 0; i < 10; ++i) saved_r[i] = ctx.r[3 + i];
    const uint32_t saved_lr = ctx.lr;
    const uint32_t saved_ctr = ctx.ctr;
    const uint8_t saved_ca = ctx.xer_ca;
    const auto saved_cr0 = ctx.cr[0];
    const auto saved_cr1 = ctx.cr[1];

    ctx.r[3] = 0x0534u; // LNK_sel_syvo_gamestart2 (se_Slt_StartChar.nus3bank tone 1: dry voice, no echo taps)
    sub_078DD6FC(ctx, base);
    const uint32_t handle = ctx.r[3];

    for (int i = 0; i < 10; ++i) ctx.r[3 + i] = saved_r[i];
    ctx.lr = saved_lr;
    ctx.ctr = saved_ctr;
    ctx.xer_ca = saved_ca;
    ctx.cr[0] = saved_cr0;
    ctx.cr[1] = saved_cr1;
    std::fprintf(stderr, "ttt2: audio: chara select welcome (0x0534 dry) -> handle 0x%X\n", handle);
}

// Fighter combat voice playback (se_Chr_*): sub_07752B68(player /*r3*/, sound_id /*r4*/).
PPC_FUNC(sub_07752B68_orig);
PPC_FUNC(sub_07752B68) {
    if (!full_ko_scream_enabled()) {
        sub_07752B68_orig(ctx, base);
        return;
    }
    const uint32_t player = ctx.r[3];
    const uint32_t sid = ctx.r[4];
    if (player == 0 || sid == 0xFFFFFFFFu) {
        sub_07752B68_orig(ctx, base);
        return;
    }
    const uint32_t slot = PPC_LOAD_U32(player + 76);
    const uint32_t fighter_id = PPC_LOAD_U32(player + 84);
    const int32_t health = static_cast<int32_t>(PPC_LOAD_U32(player + 96));
    const int64_t now_ms = steady_ms();
    const bool active = ko_window_active(base, now_ms);

    constexpr uint32_t kKoScreamCallerLr = 0x07754B24u; // sub_077549A8 events & 0x200 (cat. 4 K.O. Scream)
    if (ctx.lr == kKoScreamCallerLr) {
        if (active && player == g_ko_player.load(std::memory_order_relaxed)) {
            std::fprintf(stderr,
                         "ttt2: audio: KO scream protected: blocked duplicate KO (slot=%u id=%u sid=0x%X hp=%d)\n",
                         slot, fighter_id, sid, health);
            return;
        }
        g_ko_player.store(player, std::memory_order_relaxed);
        g_ko_until_ms.store(now_ms + 4000, std::memory_order_relaxed);
        g_ko_t0_ms.store(now_ms, std::memory_order_relaxed);
        g_ko_bank.store(0, std::memory_order_relaxed);
        g_ko_voice.store(0, std::memory_order_relaxed);
        g_ko_keyoff_logged.store(false, std::memory_order_relaxed);
        g_ko_voice_lines.store(0, std::memory_order_relaxed);
        std::fprintf(stderr, "ttt2: audio: KO scream started (slot=%u id=%u sid=0x%X hp=%d)\n", slot, fighter_id, sid,
                     health);
        g_in_ko_play.store(true, std::memory_order_relaxed);
        sub_07752B68_orig(ctx, base);
        g_in_ko_play.store(false, std::memory_order_relaxed);
        return;
    }

    if (active) {
        std::fprintf(stderr,
                     "ttt2: audio: KO scream protected: blocked slot=%u id=%u sid=0x%X hp=%d lr=0x%08X\n",
                     slot, fighter_id, sid, health, ctx.lr);
        return;
    }

    sub_07752B68_orig(ctx, base);
}

// Capture the NuSound3 bank & voice object of the active K.O. Scream when sub_07752B68 plays it.
// sub_08D9F6BC(bank_handle /*r3*/, tone_id /*r4*/, voice_handle_out /*r5*/)
PPC_FUNC(sub_08D9F6BC_orig);
PPC_FUNC(sub_08D9F6BC) {
    const bool in_ko = g_in_ko_play.load(std::memory_order_relaxed);
    const uint32_t bank_h = ctx.r[3];
    const uint32_t vh_out = ctx.r[5];
    const uint32_t sp = ctx.r[1];
    sub_08D9F6BC_orig(ctx, base);
    if (in_ko && ctx.r[3] == 0) {
        // G195a: the new voice is the local at (sp - 24) + 8, written by the bank's PlayTone (0x08D9F72C).
        // vh_out is 0 on the sub_078CF274 path, so it cannot be relied on (G192a never matched on console).
        const uint32_t voice = PPC_LOAD_U32(sp - 16);
        if (bank_h != 0) g_ko_bank.store(PPC_LOAD_U32(bank_h), std::memory_order_relaxed);
        g_ko_voice.store(voice, std::memory_order_relaxed);
        std::fprintf(stderr, "ttt2: audio: KO scream voice=0x%08X vh_out=0x%08X\n", voice, vh_out);
    }
}

// Block KeyOff of g_ko_voice while the K.O. window is active (G192a: only from Group::ApplyStateToVoice, lr 0x08DB4D54,
// ~920 ms / 55 frames after the K.O.; G196a: from any caller, each logged). Natural sample end and Unload are unaffected.
PPC_FUNC(sub_08DB0A1C_orig);
PPC_FUNC(sub_08DB0A1C) {
    const uint32_t v = ctx.r[3];
    if (full_ko_scream_enabled() && v != 0 && v == g_ko_voice.load(std::memory_order_relaxed)) {
        const int64_t now_ms = steady_ms();
        const int64_t dt = now_ms - g_ko_t0_ms.load(std::memory_order_relaxed);
        if (ko_window_active(base, now_ms)) {
            if (ko_voice_line()) {
                std::fprintf(stderr, "ttt2: audio: KO scream protected: blocked KeyOff (+%lldms voice=0x%08X arg=0x%X lr=0x%08X)\n",
                             static_cast<long long>(dt), v, ctx.r[4], ctx.lr);
            }
            ctx.r[3] = 0u;
            return;
        }
    }
    sub_08DB0A1C_orig(ctx, base);
}

// G196a: Voice::Stop (sub_08DB0A60) on the K.O. voice was logged here (diagnostic); G217: removed for the release.
// The override stays, as a plain call, because the generated code expects it.
PPC_FUNC(sub_08DB0A60_orig);
PPC_FUNC(sub_08DB0A60) { sub_08DB0A60_orig(ctx, base); }

// Protect the defeated fighter's bank from BankKeyOff (sub_078CF6B4, called by sub_078DEC0C on
// replay / win-pose transitions) while the K.O. Scream is still playing. Does not intercept
// bank unload (sub_078CFA40 calls sub_08D9F92C directly).
PPC_FUNC(sub_078CF6B4_orig);
PPC_FUNC(sub_078CF6B4) {
    if (full_ko_scream_enabled() && ctx.r[3] != 0) {
        const uint32_t ko_bank = g_ko_bank.load(std::memory_order_relaxed);
        if (ko_bank != 0) {
            const uint32_t bank_h = PPC_LOAD_U32(ctx.r[3] + 16);
            if (bank_h != 0 && PPC_LOAD_U32(bank_h) == ko_bank) {
                const int64_t now_ms = steady_ms();
                if (ko_window_active(base, now_ms)) {
                    const int64_t dt = now_ms - g_ko_t0_ms.load(std::memory_order_relaxed);
                    std::fprintf(stderr,
                                 "ttt2: audio: KO scream protected: blocked BankKeyOff (+%lldms bank=0x%08X lr=0x%08X)\n",
                                 static_cast<long long>(dt), ko_bank, ctx.lr);
                    ctx.r[3] = 1u;
                    return;
                }
            }
        }
    }
    sub_078CF6B4_orig(ctx, base);
}

// G196b: the sound-slot wait behind the 4.9 s freeze of Devil Jin's win pose (G195-a stall dumps: the main thread in
// sub_077CC6EC, up to 600 x sleep(8 ms) + the NuSound3 pump sub_08DA2608 until sub_076D59E4(slot) is ready). For any
// call of sub_077CC6EC over 100 ms: its arguments, the pump's calls and results, the commands it ran (sub_08DA5850)
// and the last ready check.
namespace {
thread_local bool t_in_sound_slot = false;
uint32_t g_sw_pump = 0, g_sw_pump_ok = 0, g_sw_pump_e2 = 0, g_sw_pump_e3 = 0, g_sw_pump_other = 0, g_sw_pump_last = 0;
uint32_t g_sw_cmds = 0, g_sw_ready_calls = 0, g_sw_ready_last = 0;
uint32_t g_sw_cmd_vals[8];
uint32_t g_sw_cmd_counts[8];
int g_sw_cmd_kinds = 0;
} // namespace

namespace cafe::title {
// Called by roster.cpp's sub_077CC6EC (Petexy's override of the sound-slot function, which swaps added fighters' keys)
// around the original.
void sound_slot_call(::cafe::PPCContext& ctx, uint8_t* base, void (*orig)(::cafe::PPCContext&, uint8_t*)) {
    if (t_in_sound_slot) { // (not expected to nest)
        orig(ctx, base);
        return;
    }
    const uint32_t a3 = ctx.r[3], a4 = ctx.r[4], a5 = ctx.r[5];
    g_sw_pump = g_sw_pump_ok = g_sw_pump_e2 = g_sw_pump_e3 = g_sw_pump_other = g_sw_pump_last = 0;
    g_sw_cmds = g_sw_ready_calls = g_sw_ready_last = 0;
    g_sw_cmd_kinds = 0;
    t_in_sound_slot = true;
    const int64_t t0 = steady_ms();
    orig(ctx, base);
    const int64_t dt = steady_ms() - t0;
    t_in_sound_slot = false;
    if (dt < 100) return;
    char kinds[200];
    int n = 0;
    kinds[0] = 0;
    for (int i = 0; i < g_sw_cmd_kinds && n >= 0 && n < int(sizeof kinds) - 24; ++i) {
        n += std::snprintf(kinds + n, sizeof kinds - n, " %08X x%u", g_sw_cmd_vals[i], g_sw_cmd_counts[i]);
    }
    std::fprintf(stderr,
                 "ttt2: audio: sound slot wait %lld ms: id=%u mode=%u arg=0x%08X (cat %u, sub %u) ret=0x%X; pump %u calls "
                 "(ok %u, 0x80000002 %u, 0x80000003 %u, other %u, last 0x%X), %u commands run:%s; ready checks %u, last %u"
                 "\n",
                 static_cast<long long>(dt), a3, a4, a5, (a5 >> 12) & 0xFFFu, a5 & 0xFFFu, ctx.r[3], g_sw_pump, g_sw_pump_ok,
                 g_sw_pump_e2, g_sw_pump_e3, g_sw_pump_other, g_sw_pump_last, g_sw_cmds, kinds, g_sw_ready_calls,
                 g_sw_ready_last);
}
} // namespace cafe::title

PPC_FUNC(sub_08DA2608_orig);
PPC_FUNC(sub_08DA2608) {
    sub_08DA2608_orig(ctx, base);
    if (!t_in_sound_slot) return;
    ++g_sw_pump;
    const uint32_t r = ctx.r[3];
    g_sw_pump_last = r;
    if (r == 0) ++g_sw_pump_ok;
    else if (r == 0x80000002u) ++g_sw_pump_e2;
    else if (r == 0x80000003u) ++g_sw_pump_e3;
    else ++g_sw_pump_other;
}

PPC_FUNC(sub_08DA5850_orig);
PPC_FUNC(sub_08DA5850) {
    if (t_in_sound_slot) {
        ++g_sw_cmds;
        const uint32_t c = ctx.r[3] != 0 ? PPC_LOAD_U32(ctx.r[3]) : 0u;
        int i = 0;
        while (i < g_sw_cmd_kinds && g_sw_cmd_vals[i] != c) ++i;
        if (i < g_sw_cmd_kinds) ++g_sw_cmd_counts[i];
        else if (g_sw_cmd_kinds < 8) g_sw_cmd_vals[g_sw_cmd_kinds] = c, g_sw_cmd_counts[g_sw_cmd_kinds++] = 1;
    }
    sub_08DA5850_orig(ctx, base);
}

PPC_FUNC(sub_076D59E4_orig);
PPC_FUNC(sub_076D59E4) {
    sub_076D59E4_orig(ctx, base);
    if (!t_in_sound_slot) return;
    ++g_sw_ready_calls;
    g_sw_ready_last = ctx.r[3];
}
