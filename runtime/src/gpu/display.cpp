// The display: a vertical blank every 1/59.94 s, as the Wii U drives the TV
// and GamePad, or, when the window's display refreshes at a multiple of
// 60 Hz, at every 60th of a second of its refreshes (host_vsync). A frame
// whose swap command has executed on the GPU flips at the next vertical
// blank that respects the swap interval. Swap and flip counts and times are
// what GX2GetSwapStatus reports; titles pace their main loops on them.

#include "gpu/gpu.h"
#include "os/kernel.h"
#ifdef __SWITCH__
#include <switch.h>
#include "host/switch/frametrace.h" // nx (S2-J): TTT2_NX_FRAME_TRACE
#include "host/switch/stats_log.h"  // nx: the 10 s vsync report only with TTT2_NX_STATS=1
extern "C" ViDisplay* ttt2_nx_default_display(void); // host/switch/window_switch.cpp (build 5)
#define NX_FT(id, arg) ::cafe::host::nx::ft(::cafe::host::nx::id, static_cast<uint32_t>(arg))
#define NX_FT_NAME(name) ::cafe::host::nx::ft_thread_name(name)
#else
#define NX_FT(id, arg) ((void)0)
#define NX_FT_NAME(name) ((void)0)
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

extern "C" uint64_t cafe_ppc_timebase(void);

namespace cafe::gpu {
namespace {

constexpr auto kRefreshPeriod = std::chrono::nanoseconds(1001000000 / 60); // 59.94 Hz

// All under the kernel lock, so guest waits see consistent values.
uint32_t g_swaps = 0;
uint32_t g_frames_ready = 0;
uint32_t g_flips = 0;
uint64_t g_last_flip = 0;
uint64_t g_last_vsync = 0;
uint64_t g_vsyncs = 0;
uint64_t g_last_flip_vsync = 0;
uint32_t g_swap_interval = 1;
int64_t g_last_flip_ns = 0; // nx (S2-K): steady ns of the last flip
#ifdef __SWITCH__
// G185a: lightweight long-flip detector (printed outside KernelLock in display_main).
int64_t g_hitch_threshold_ns = 100'000'000LL; // TTT2_NX_HITCH_MS (default 100 ms; 0 = off)
std::atomic<uint64_t> g_hitch_ns{0};
std::atomic<uint32_t> g_hitch_flip{0};
std::atomic<uint32_t> g_hitch_count{0};
#endif

int64_t steady_ns();

void flip(uint64_t now) {
    const int64_t cur_ns = steady_ns();
#ifdef __SWITCH__
    if (g_hitch_threshold_ns > 0 && g_flips > 120 && g_last_flip_ns > 0) {
        const int64_t dt = cur_ns - g_last_flip_ns;
        if (dt >= g_hitch_threshold_ns) {
            g_hitch_count.fetch_add(1, std::memory_order_relaxed);
            g_hitch_flip.store(g_flips + 1, std::memory_order_relaxed);
            g_hitch_ns.store(static_cast<uint64_t>(dt), std::memory_order_release);
        }
    }
#endif
    ++g_flips;
    g_last_flip = now;
    g_last_flip_vsync = g_vsyncs;
    g_last_flip_ns = cur_ns;
    NX_FT(kFtFlip, g_flips);
}

// Steady-clock nanoseconds of the last host_vsync, and the blanks the
// timer gave since (under the kernel lock).
std::atomic<int64_t> g_last_host_vsync{0};
uint32_t g_timer_vsyncs = 0;

int64_t steady_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// nx (S2-K, G44): adaptive flip. A frame whose swap executes on the GPU after a blank that could have shown it
// (a blank has passed since the last flip) flips at once, as a blank of its own, instead of a whole period later;
// the timer's next blank then comes a period after it. Flips stay at least a period apart (at most 59.94 a
// second); frames on time still wait for their blank. Only while the timer drives the blanks (not host_vsync).
// On by default on Switch; TTT2_NX_ADAPTIVE_FLIP=0 turns it off.
bool g_adaptive = false;
std::atomic<int64_t> g_next_blank{0}; // steady ns of the timer's next blank (stored under the kernel lock)
uint32_t g_adaptive_flips = 0;        // under the kernel lock

void vsync_locked() {
    const uint64_t now = cafe_ppc_timebase();
    ++g_vsyncs;
    g_last_vsync = now;
    NX_FT(kFtTick, g_vsyncs);
    if (g_frames_ready > g_flips && g_vsyncs - g_last_flip_vsync >= std::max<uint32_t>(g_swap_interval, 1)) {
        flip(now);
    }
    os::wake(os::kWaitDisplay);
}

void display_main() {
    pthread_setname_np(pthread_self(), "display");
    track_thread_cpu("display");
    NX_FT_NAME("display");
    const int64_t period = kRefreshPeriod.count();
    g_next_blank.store(steady_ns() + period);
    int64_t report_at = steady_ns() + 10'000'000'000LL;
    uint32_t report_flips = 0, report_adaptive = 0;
    uint64_t report_vsyncs = 0;
    for (;;) {
        const int64_t target = g_next_blank.load();
        std::this_thread::sleep_until(std::chrono::steady_clock::time_point(std::chrono::nanoseconds(target)));
#ifdef __SWITCH__
        if (const uint64_t h_ns = g_hitch_ns.exchange(0, std::memory_order_acquire); h_ns != 0) {
            std::fprintf(stderr, "ttt2: nx: hitch: flip #%u interval %.1f ms (total >=%.0fms: %u)\n",
                         g_hitch_flip.load(std::memory_order_relaxed), static_cast<double>(h_ns) / 1e6,
                         static_cast<double>(g_hitch_threshold_ns) / 1e6,
                         g_hitch_count.load(std::memory_order_relaxed));
        }
#endif
        // The host display's blanks stand in while they come.
        if (steady_ns() - g_last_host_vsync.load() < 2 * period) {
            g_next_blank.store(steady_ns() + period);
            continue;
        }
        {
            os::KernelLock lock(os::kernel_mutex());
            // An adaptive flip gave a blank meanwhile and moved this one.
            if (g_next_blank.load() != target) continue;
            if (steady_ns() - g_last_host_vsync.load() >= 2 * period) {
                // (At most the blanks a host catch-up reports.)
                g_timer_vsyncs = std::min(g_timer_vsyncs + 1, 4u);
                vsync_locked();
            }
            // Far behind (debugger, suspended process): resynchronise.
            const int64_t now = steady_ns();
            g_next_blank.store(now - target > 10 * period ? now + period : target + period);
        }
        if (g_adaptive && steady_ns() >= report_at) {
            uint32_t flips, adaptive;
            uint64_t vsyncs;
            {
                os::KernelLock lock(os::kernel_mutex());
                flips = g_flips;
                adaptive = g_adaptive_flips;
                vsyncs = g_vsyncs;
            }
            std::fprintf(stderr, "ttt2: nx: display: last 10 s: %u flips (%u adaptive), %u blanks\n",
                         flips - report_flips, adaptive - report_adaptive,
                         static_cast<unsigned>(vsyncs - report_vsyncs));
            report_flips = flips;
            report_adaptive = adaptive;
            report_vsyncs = vsyncs;
            report_at += 10'000'000'000LL;
        }
    }
}

// nx (build 5, G134): the real display's blanks, from vi's vsync event. The title's blanks otherwise come from the
// 59.94 Hz timer above while the panel or TV refreshes at 60 Hz: the swapchain's queue loses a frame every ~16.7 s
// (a frame shown twice), and the present's phase against the real blank drifts. TTT2_NX_HOST_VSYNC:
//   1 / on      the real blanks drive the title's (host_vsync); the timer stands in if they stop for two periods;
//   measure     (default) only measured: the rate, and the blanks with no present since the previous one (a frame
//               shown twice, or a present that came just after its blank) or with two or more;
//   0 / off     no vsync thread.
std::atomic<uint32_t> g_presents{0}; // the renderer's presents (note_present)
#ifdef __SWITCH__
int g_host_vsync_mode = 1; // 0 off, 1 measure, 2 drive

void host_vsync_main() {
    pthread_setname_np(pthread_self(), "vsync");
    NX_FT_NAME("vsync");
    // The default window's display (host/switch/window_switch.cpp): a second open of "Default" fails (0x1272).
    static ViDisplay own_display;
    ViDisplay* vi_display = ttt2_nx_default_display();
    ::Event event;
    Result rc = 0;
    const char* step = "default window's display";
    if (vi_display == nullptr) {
        step = "viOpenDefaultDisplay";
        rc = viOpenDefaultDisplay(&own_display);
        vi_display = &own_display;
    }
    if (R_SUCCEEDED(rc)) {
        step = "viGetDisplayVsyncEvent";
        rc = viGetDisplayVsyncEvent(vi_display, &event);
    }
    if (R_FAILED(rc)) {
        std::fprintf(stderr, "ttt2: nx: display: real vsync unavailable (%s: 0x%X): the 59.94 Hz timer stays\n", step, rc);
        return;
    }
    // Above the runtime's threads (0x2C) and the guest's (0x3B): the blank is taken when it comes.
    svcSetThreadPriority(CUR_THREAD_HANDLE, 0x28);
    const bool drive = g_host_vsync_mode == 2;
    std::fprintf(stderr, "ttt2: nx: display: real vsync event open; %s\n",
                 drive ? "it drives the title's blanks (TTT2_NX_HOST_VSYNC=1)" : "measured only (TTT2_NX_HOST_VSYNC=measure)");
    double period = 1e9 / 60.0;
    int64_t last = 0, window_start = 0, report_at = 0;
    uint32_t last_presents = g_presents.load(std::memory_order_relaxed);
    uint32_t blanks = 0, none = 0, multi = 0, missed = 0, timeouts = 0;
    for (;;) {
        if (R_FAILED(eventWait(&event, 100'000'000ULL))) { // (none for 100 ms: the timer stands in meanwhile)
            ++timeouts;
            last = 0;
            continue;
        }
        const int64_t now = steady_ns();
        uint32_t passed = 1;
        if (last != 0) {
            const double blanks_passed = static_cast<double>(now - last) / period;
            passed = static_cast<uint32_t>(std::clamp<int64_t>(static_cast<int64_t>(blanks_passed + 0.5), 1, 4));
            missed += passed - 1;
        }
        last = now;
        const uint32_t p = g_presents.load(std::memory_order_relaxed);
        const uint32_t presented = p - last_presents;
        last_presents = p;
        if (presented == 0) ++none;
        else if (presented >= 2) ++multi;
        NX_FT(kFtHostVsync, std::min<uint32_t>(presented, 255) << 8 | passed);
        if (drive) host_vsync(passed);
        if (window_start == 0) {
            window_start = now;
            report_at = now + 10'000'000'000LL;
            blanks = none = multi = missed = timeouts = 0;
            continue;
        }
        ++blanks;
        if (now >= report_at) {
            const double hz = (blanks + missed) * 1e9 / static_cast<double>(now - window_start);
            if (hz > 40.0 && hz < 80.0) period = 1e9 / hz;
            if (::cafe::host::nx::stats_log_enabled())
            std::fprintf(stderr, "ttt2: nx: display: real vsync %.3f Hz (last %.1f s: %u blanks, %u missed); blanks with "
                                 "no new present %u, with 2+ %u; %u timeouts\n",
                         hz, (now - window_start) / 1e9, blanks, missed, none, multi, timeouts);
            window_start = now;
            report_at = now + 10'000'000'000LL;
            blanks = none = multi = missed = timeouts = 0;
        }
    }
}
#endif

} // namespace

void note_present() { g_presents.fetch_add(1, std::memory_order_relaxed); }

void host_vsync(uint32_t count) {
    os::KernelLock lock(os::kernel_mutex());
    g_last_host_vsync.store(steady_ns());
    // Blanks the timer gave while the host's stopped count against these.
    const uint32_t covered = std::min(count, g_timer_vsyncs);
    g_timer_vsyncs -= covered;
    for (uint32_t i = covered; i < count; ++i) vsync_locked();
}

void host_vsync_stopped() {
    // As if the last came a period earlier: the timer's next check gives a
    // blank, at least a period after the host's last.
    g_last_host_vsync.fetch_sub(kRefreshPeriod.count());
}

void forget_timer_vsyncs() {
    os::KernelLock lock(os::kernel_mutex());
    g_timer_vsyncs = 0;
}

void start_display() {
#ifdef __SWITCH__
    const char* v = std::getenv("TTT2_NX_ADAPTIVE_FLIP");
    g_adaptive = v && std::strcmp(v, "1") == 0; // S2-R: off unless asked for (S2-K lost, G45)
    std::fprintf(stderr, "ttt2: nx: display: adaptive flip %s\n", g_adaptive ? "on (TTT2_NX_ADAPTIVE_FLIP=1)" : "off");
    if (const char* hm = std::getenv("TTT2_NX_HITCH_MS")) {
        const int ms = std::atoi(hm);
        g_hitch_threshold_ns = ms > 0 ? static_cast<int64_t>(ms) * 1'000'000LL : 0;
    }
    if (const char* h = std::getenv("TTT2_NX_HOST_VSYNC")) {
        if (std::strcmp(h, "0") == 0 || std::strcmp(h, "off") == 0) g_host_vsync_mode = 0;
        else if (std::strcmp(h, "1") == 0 || std::strcmp(h, "on") == 0) g_host_vsync_mode = 2;
    }
    std::fprintf(stderr, "ttt2: nx: display: TTT2_NX_HOST_VSYNC %s\n",
                 g_host_vsync_mode == 2 ? "on (real blanks drive the title)" : g_host_vsync_mode == 1 ? "measure" : "off");
    if (g_host_vsync_mode != 0) std::thread(host_vsync_main).detach();
#endif
    std::thread(display_main).detach();
}

SwapStatus swap_status() {
    os::KernelLock lock(os::kernel_mutex());
    return {g_swaps, g_flips, g_last_flip, g_last_vsync};
}

void note_swap_requested() {
    os::KernelLock lock(os::kernel_mutex());
    ++g_swaps;
}

void frame_ready() {
    os::KernelLock lock(os::kernel_mutex());
    ++g_frames_ready;
    NX_FT(kFtFrameReady, g_frames_ready);
    if (g_swap_interval == 0) {
        flip(cafe_ppc_timebase());
    } else if (const int64_t now = steady_ns();
               g_adaptive && g_frames_ready > g_flips && g_vsyncs - g_last_flip_vsync >= g_swap_interval &&
               now - g_last_flip_ns >= static_cast<int64_t>(g_swap_interval) * kRefreshPeriod.count() &&
               now - g_last_host_vsync.load() >= 2 * kRefreshPeriod.count()) {
        // Late: a blank that could have shown it has passed, and a period since the last flip (not just blanks
        // the timer gave in a row to catch up). A blank now (it flips); the next a period later.
        ++g_adaptive_flips;
        NX_FT(kFtAdaptive, g_frames_ready);
        vsync_locked(); // (wakes the waiters)
        g_next_blank.store(steady_ns() + kRefreshPeriod.count());
        return;
    }
    os::wake(os::kWaitDisplay);
}

void wait_for_vsync() {
    os::KernelLock lock(os::kernel_mutex());
    const uint64_t target = g_vsyncs + 1;
    NX_FT(kFtVsyncBegin, target);
    os::wait_until(lock, os::kWaitDisplay, [&] { return g_vsyncs >= target; });
    NX_FT(kFtVsyncEnd, g_vsyncs);
}

void wait_for_flip() {
    os::KernelLock lock(os::kernel_mutex());
    if (g_flips == g_swaps) return; // nothing pending
    const uint32_t target = g_flips + 1;
    os::wait_until(lock, os::kWaitDisplay, [&] { return g_flips >= target; });
}

void set_swap_interval(uint32_t interval) {
    os::KernelLock lock(os::kernel_mutex());
    g_swap_interval = interval;
}

uint32_t swap_interval() {
    os::KernelLock lock(os::kernel_mutex());
    return g_swap_interval;
}

} // namespace cafe::gpu
