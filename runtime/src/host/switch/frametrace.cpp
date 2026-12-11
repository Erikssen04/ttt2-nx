// nx (S2-J): per-frame event trace; see frametrace.h.
#include "host/switch/frametrace.h"
#include "host/switch/diag.h"

#include <switch.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <malloc.h>
#include <unistd.h>

extern "C" char* fake_heap_end; // libnx: the end of the newlib heap

namespace cafe::host::nx {

std::atomic<bool> g_ft_on{false};

namespace {

struct Event {
    uint32_t tick; // (armGetSystemTick() - g_t0) >> kTickShift (1.2 MHz: wraps after an hour)
    uint32_t arg;
    uint16_t id;
    uint16_t thread; // index in g_names (0: unnamed)
};
static_assert(sizeof(Event) == 12);

// S2-T: 262144 (3 MiB; ~2,700 events/s in a fight: ~95 s kept) so that a ring holds a minute of fighting. (S2-J: 1.5 MiB
// left the profiler no memory to open its file in Ryujinx; since S2-J the trace's file is opened when armed, and S2-S
// still had 2.2 MiB free in the arena plus 880 MiB unclaimed at its end: the console log's "heap free" lines.)
// G132: 524288 (6 MiB): the GPU segments add ~40 events per frame.
constexpr uint32_t kCapacity = 524288;
constexpr int kMaxThreads = 128;
constexpr int kTickShift = 4; // S2-R: a ring may run for minutes (19.2 MHz in 32 bits wrapped after 223 s)
static_assert((kCapacity & (kCapacity - 1)) == 0);

Event* g_ring = nullptr;
std::atomic<uint32_t> g_next{0};
std::atomic<uint32_t> g_dropped{0};
uint64_t g_t0 = 0;
uint64_t g_base = 0; // G132: the trace thread's start (start_s of each file counts from it)
constexpr int kMaxSegments = 20; // G132
double g_start_s = 0, g_seconds = 0;
bool g_ring_mode = false; // S2-R

char g_names[kMaxThreads][24];
std::atomic<int> g_thread_count{1}; // 0 is "?"
thread_local uint16_t t_slot = 0;

uint16_t slot() {
    if (t_slot == 0) {
        const int i = g_thread_count.fetch_add(1);
        if (i >= kMaxThreads) return 0;
        u64 tid = 0;
        if (R_SUCCEEDED(svcGetThreadId(&tid, CUR_THREAD_HANDLE))) {
            std::snprintf(g_names[i], sizeof g_names[i], "tid%llu", static_cast<unsigned long long>(tid));
        }
        t_slot = static_cast<uint16_t>(i);
    }
    return t_slot;
}

Thread g_thread;
FILE* g_file = nullptr; // opened when armed, while there is memory for it
char g_path[64] = "sdmc:/switch/ttt2-nx/logs/frametrace.bin"; // S2-T: or -2, -3...

// Free heap: in malloc's arena and not yet claimed from the system (KiB).
void heap_free(unsigned& arena_kib, unsigned& top_kib) {
    const struct mallinfo mi = mallinfo();
    arena_kib = static_cast<unsigned>(mi.fordblks / 1024);
    top_kib = static_cast<unsigned>((fake_heap_end - static_cast<char*>(sbrk(0))) / 1024);
}
alignas(0x1000) uint8_t g_stack[16 * 1024];

// S2-T: a session does not overwrite an earlier trace: frametrace.bin, then frametrace-2.bin, -3... Opened ahead of
// time, while there is memory for it (S2-J).
FILE* open_next_file() {
    std::snprintf(g_path, sizeof g_path, "sdmc:/switch/ttt2-nx/logs/frametrace.bin");
    for (int n = 2; n < 1000; ++n) {
        FILE* old = std::fopen(g_path, "rb");
        if (old == nullptr) break;
        std::fclose(old);
        std::snprintf(g_path, sizeof g_path, "sdmc:/switch/ttt2-nx/logs/frametrace-%d.bin", n);
    }
    return std::fopen(g_path, "wb");
}

// Writes the events since g_t0 (the ring's last kCapacity in ring mode) to g_file and closes it.
void write_segment(uint64_t stop) {
    const uint32_t total = g_next.load();
    const uint32_t n = std::min(total, kCapacity);
    FILE* out = g_file;
    g_file = nullptr;
    const int threads = std::min(g_thread_count.load(), kMaxThreads);
    // (ring: `dropped` = the events overwritten; the reader sorts by time)
    const uint32_t dropped = g_ring_mode ? (total > kCapacity ? total - kCapacity : 0) : g_dropped.load();
    const double start_s = armTicksToNs(g_t0 - g_base) / 1e9; // G132: from the trace thread's start, as before
    std::fprintf(out, "TTT2NXFT1\ntick_hz %llu\nstart_s %.3f\nseconds %.3f\nevents %u\ndropped %u\nmode %s\nthreads %d\n",
                 static_cast<unsigned long long>(armGetSystemTickFreq() >> kTickShift), start_s,
                 armTicksToNs(stop - g_t0) / 1e9, n, dropped, g_ring_mode ? "ring" : "window", threads);
    for (int i = 0; i < threads; ++i) std::fprintf(out, "%d %s\n", i, i == 0 ? "?" : g_names[i]);
    std::fprintf(out, "data\n");
    std::fflush(out);
    const uint64_t w0 = armGetSystemTick();
    const size_t written = std::fwrite(g_ring, sizeof(Event), n, out); // one write
    std::fclose(out);
    unsigned arena = 0, top = 0;
    heap_free(arena, top);
    std::fprintf(stderr, "ttt2: nx: frame trace: done, %u events (%u %s) in %.1f s; "
                         "%s written in %.0f ms%s; heap free %u KiB in the arena + %u KiB unclaimed\n",
                 n, dropped, g_ring_mode ? "overwritten: the ring keeps the last ones" : "dropped: ring full",
                 armTicksToNs(stop - g_t0) / 1e9, g_path + 21, armTicksToNs(armGetSystemTick() - w0) / 1e6,
                 written == n ? "" : " (SHORT WRITE)", arena, top);
}

void ft_main(void*) {
    g_base = armGetSystemTick();
    svcSleepThread(static_cast<uint64_t>(g_start_s * 1e9));
    g_t0 = armGetSystemTick();
    g_ft_on.store(true, std::memory_order_release);
    if (!g_ring_mode) {
        std::fprintf(stderr, "ttt2: nx: frame trace: on for %.0f s\n", g_seconds);
        const uint64_t end = g_t0 + armNsToTicks(static_cast<uint64_t>(g_seconds * 1e9));
        while (armGetSystemTick() < end && g_next.load(std::memory_order_relaxed) < kCapacity) svcSleepThread(50'000'000);
        g_ft_on.store(false, std::memory_order_release);
        const uint64_t stop = armGetSystemTick();
        svcSleepThread(20'000'000); // events being written when it closed
        write_segment(stop);
        return;
    }
    // G132: every ZL + R3 + down writes the ring to a file of its own and the trace goes on (G131: only the first press
    // counted, and it came before the fight). Up to kMaxSegments files.
    std::fprintf(stderr, "ttt2: nx: frame trace: on as a ring; every ZL + R3 + down writes it (up to %d files)\n", kMaxSegments);
    uint32_t stop_seen = g_trace_stop.load(std::memory_order_relaxed);
    for (int segment = 1; segment <= kMaxSegments; ++segment) {
        while (g_trace_stop.load(std::memory_order_relaxed) == stop_seen) svcSleepThread(50'000'000);
        g_ft_on.store(false, std::memory_order_release);
        const uint64_t stop = armGetSystemTick();
        std::fprintf(stderr, "ttt2: nx: frame trace: ZL + R3 + down (%d of %d)\n", segment, kMaxSegments);
        svcSleepThread(20'000'000); // events being written when it closed
        write_segment(stop);
        if (segment == kMaxSegments) break;
        g_file = open_next_file();
        if (g_file == nullptr) {
            std::fprintf(stderr, "ttt2: nx: frame trace: cannot open %s; the trace ends\n", g_path + 21);
            return;
        }
        // A new ring from here (presses while writing count once). Writers that read g_ft_on before it went off
        // finished in the 20 ms above.
        g_next.store(0, std::memory_order_relaxed);
        g_t0 = armGetSystemTick();
        stop_seen = g_trace_stop.load(std::memory_order_relaxed);
        g_ft_on.store(true, std::memory_order_release);
    }
    std::fprintf(stderr, "ttt2: nx: frame trace: ends (%d files)\n", kMaxSegments);
    // (The ring is not freed: a writer preempted between its g_ft_on check and its store may still use it.)
}

} // namespace

// S2-V: per-thread category sums (only the command processor's thread uses them).
namespace {
constexpr int kRcDepth = 16;
thread_local uint64_t t_rc_sum[kRcCount];
thread_local uint64_t t_rc_last = 0;
thread_local uint8_t t_rc_stack[kRcDepth];
thread_local int t_rc_top = -1;   // -1: outside any scope
thread_local int t_rc_extra = 0;  // scopes past kRcDepth (not tracked)
} // namespace

void rc_enter(uint8_t cat) {
    const uint64_t now = armGetSystemTick();
    if (t_rc_top >= 0) t_rc_sum[t_rc_stack[t_rc_top]] += now - t_rc_last;
    if (t_rc_top + 1 >= kRcDepth) {
        ++t_rc_extra;
    } else {
        t_rc_stack[++t_rc_top] = cat < kRcCount ? cat : kRcCp;
    }
    t_rc_last = now;
}

void rc_leave() {
    const uint64_t now = armGetSystemTick();
    if (t_rc_extra > 0) {
        --t_rc_extra;
    } else if (t_rc_top >= 0) {
        t_rc_sum[t_rc_stack[t_rc_top]] += now - t_rc_last;
        --t_rc_top;
    }
    t_rc_last = now;
}

void rc_frame_end(bool emit) {
    const uint64_t now = armGetSystemTick();
    if (t_rc_top >= 0) t_rc_sum[t_rc_stack[t_rc_top]] += now - t_rc_last;
    t_rc_last = now;
    for (int c = 0; c < kRcCount; ++c) {
        if (emit && t_rc_sum[c] != 0) {
            const uint64_t units = std::min<uint64_t>(t_rc_sum[c] >> kTickShift, 0xFFFFFFu);
            ft(kFtRecSplit, static_cast<uint32_t>(c) << 24 | static_cast<uint32_t>(units));
        }
        t_rc_sum[c] = 0;
    }
}

void ft_record(uint16_t id, uint32_t arg) {
    uint32_t i = g_next.fetch_add(1, std::memory_order_relaxed);
    if (i >= kCapacity) {
        if (!g_ring_mode) {
            g_dropped.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        i &= kCapacity - 1;
    }
    g_ring[i] = {static_cast<uint32_t>((armGetSystemTick() - g_t0) >> kTickShift), arg, id, slot()};
}

void ft_thread_name(const char* name) {
    const uint16_t s = slot();
    if (s != 0) std::snprintf(g_names[s], sizeof g_names[s], "%s", name);
}

void ft_start_from_env() {
    const char* spec = std::getenv("TTT2_NX_FRAME_TRACE");
    char mode[8] = {};
    if (spec == nullptr || std::sscanf(spec, "%lf:%lf:%7s", &g_start_s, &g_seconds, mode) < 2) return;
    g_ring_mode = std::strcmp(mode, "ring") == 0;
    if (!g_ring_mode && g_seconds <= 0) return;
    g_ring = static_cast<Event*>(std::malloc(sizeof(Event) * kCapacity));
    if (g_ring == nullptr) {
        std::fprintf(stderr, "ttt2: nx: frame trace: no memory for the ring (%zu KiB)\n", sizeof(Event) * kCapacity / 1024);
        return;
    }
    std::memset(g_ring, 0, sizeof(Event) * kCapacity); // (touch the pages now, not while tracing)
    g_file = open_next_file();
    if (g_file == nullptr) {
        std::fprintf(stderr, "ttt2: nx: frame trace: cannot open logs/frametrace.bin\n");
        std::free(g_ring);
        g_ring = nullptr;
        return;
    }
    unsigned arena = 0, top = 0;
    heap_free(arena, top);
    std::fprintf(stderr, "ttt2: nx: frame trace: heap free after the ring: %u KiB in the arena + %u KiB unclaimed\n", arena, top);
    Result rc = threadCreate(&g_thread, ft_main, nullptr, g_stack, sizeof g_stack, 0x2C, -2);
    if (R_SUCCEEDED(rc)) rc = threadStart(&g_thread);
    std::fprintf(stderr, "ttt2: nx: frame trace armed: start at %.0f s, %s, %u events max (0x%X)\n", g_start_s,
                 g_ring_mode ? "as a ring, written at each ZL + R3 + down" : "for the window given", kCapacity, rc);
}

} // namespace cafe::host::nx
