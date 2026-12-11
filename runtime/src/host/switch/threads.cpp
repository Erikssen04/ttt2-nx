// nx: see threads.h.

#include "host/switch/threads.h"
#include "host/switch/forwarder_npdm.h"

#include <switch.h>
#include <sys/stat.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace cafe::host::nx {

uint64_t process_core_mask() {
    u64 mask = 0;
    if (R_FAILED(svcGetInfo(&mask, InfoType_CoreMask, CUR_PROCESS_HANDLE, 0)) || mask == 0) return 0x7;
    return mask;
}

namespace {

enum class Affinity { Free, Pin, Free4 };

Affinity affinity() {
    static const Affinity a = [] {
        const char* v = std::getenv("TTT2_NX_AFFINITY");
        if (v != nullptr && std::strcmp(v, "pin") == 0) return Affinity::Pin;
        if (v != nullptr && std::strcmp(v, "free") == 0) return Affinity::Free;
        if (v != nullptr && std::strcmp(v, "free4") == 0) return Affinity::Free4;
        // S3-Q: automatically use all 4 cores when granted (Sphaira forwarder + 4-core NPDM).
        return (process_core_mask() & 0x8u) ? Affinity::Free4 : Affinity::Free;
    }();
    return a;
}

bool audio_prio_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("TTT2_NX_AUDIO_PRIO");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return on;
}

// G144 b (R4 of ANALISIS-RECOMPS-NX.md, from rr6-nx): the Sofdec2 video decoders (CRI entry, Wii U prio 16) at a
// Horizon priority above the 0x3B guest threads, so a decoder that wakes does not wait for a core (RR6: 12-14 ms ->
// 3.4 ms per 720p picture). TTT2_NX_VIDEO_PRIO=<hex prio 0x2C-0x3B> (e.g. 30); unset or off = 0x3B, as before.
int32_t video_prio() {
    static const int32_t p = [] {
        const char* v = std::getenv("TTT2_NX_VIDEO_PRIO");
        if (v == nullptr || *v == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "0") == 0) return 0x3B;
        const long n = std::strtol(v, nullptr, 16);
        return (n >= 0x2C && n <= 0x3B) ? static_cast<int32_t>(n) : 0x3B;
    }();
    return p;
}

int32_t horizon_priority_for(uint32_t entry, int32_t wiiu_priority) {
    if (entry == 0x09069058u && wiiu_priority == 16) return video_prio(); // G144 b
    // CRI ADX2 server/FS/audio threads (entry 0x09069058, Wii U prio 8, 12, 20, 23, 24; excluding Sofdec2 video
    // decoders at prio 16) sleep between ticks and must preempt 0x3B guest threads to keep the 60 ms AX ring filled.
    if (audio_prio_enabled() && entry == 0x09069058u && wiiu_priority >= 0 && wiiu_priority != 16) {
        return 0x30;
    }
    return 0x3B;
}

} // namespace

uint32_t place_guest_thread(int core, uint32_t entry, int32_t wiiu_priority) {
    if (core < 0 || core > 2) core = 1;
    uint32_t mask = 0x7;
    switch (affinity()) {
    case Affinity::Pin: mask = 1u << core; break;
    case Affinity::Free4: mask = static_cast<uint32_t>(0xF & process_core_mask()); break;
    case Affinity::Free: break;
    }
    const int32_t prio = horizon_priority_for(entry, wiiu_priority);
    Result rc = svcSetThreadCoreMask(CUR_THREAD_HANDLE, core, mask);
    if (R_SUCCEEDED(rc)) rc = svcSetThreadPriority(CUR_THREAD_HANDLE, prio);
    if (R_FAILED(rc)) {
        std::fprintf(stderr, "ttt2: nx: placing a guest thread on core %d (mask 0x%X, prio 0x%X) failed: 0x%X\n",
                     core, mask, prio, rc);
    } else if (prio != 0x3B) {
        std::fprintf(stderr, "ttt2: nx: elevated CRI thread (entry 0x%08X, Wii U prio %d) to Horizon prio 0x%X\n",
                     entry, wiiu_priority, prio);
    }
    return threadGetCurHandle();
}

void place_gpu_thread() {
    s32 pref = 0;
    u64 mask = 0;
    svcGetThreadCoreMask(&pref, &mask, CUR_THREAD_HANDLE);
    const uint64_t allowed = process_core_mask();
    const char* v = std::getenv("TTT2_NX_GPU_CORE");
    std::fprintf(stderr, "ttt2: nx: S3-AB: gpu thread on core %d (preferred %d, mask 0x%llX, process 0x%llX), "
                         "TTT2_NX_GPU_CORE=%s\n",
                 svcGetCurrentProcessorNumber(), pref, static_cast<unsigned long long>(mask),
                 static_cast<unsigned long long>(allowed), v ? v : "(unset)");
    if (v == nullptr || *v == 0 || std::strcmp(v, "off") == 0) return;
    Result rc = 0;
    if (std::strcmp(v, "free") == 0) {
        rc = svcSetThreadCoreMask(CUR_THREAD_HANDLE, pref, static_cast<u32>(allowed & 0xF));
    } else if (v[0] >= '0' && v[0] <= '3' && v[1] == 0 && ((allowed >> (v[0] - '0')) & 1)) {
        const int c = v[0] - '0';
        rc = svcSetThreadCoreMask(CUR_THREAD_HANDLE, c, 1u << c);
    } else {
        std::fprintf(stderr, "ttt2: nx: S3-AB: TTT2_NX_GPU_CORE=%s not usable here: left as it was\n", v);
        return;
    }
    svcGetThreadCoreMask(&pref, &mask, CUR_THREAD_HANDLE);
    std::fprintf(stderr, "ttt2: nx: S3-AB: gpu thread now preferred %d, mask 0x%llX (rc 0x%X)\n", pref,
                 static_cast<unsigned long long>(mask), rc);
}

void update_guest_thread_priority(uint32_t handle, uint32_t entry, int32_t wiiu_priority) {
    if (handle == 0) return;
    const int32_t prio = horizon_priority_for(entry, wiiu_priority);
    Result rc = svcSetThreadPriority(handle, prio);
    if (R_SUCCEEDED(rc) && prio != 0x3B) {
        std::fprintf(stderr, "ttt2: nx: elevated CRI thread (entry 0x%08X, Wii U prio %d) to Horizon prio 0x%X\n",
                     entry, wiiu_priority, prio);
    }
}

void ensure_forwarder_npdm() {
    if (const char* v = std::getenv("TTT2_NX_AUTO_NPDM"); v != nullptr && std::strcmp(v, "0") == 0) {
        std::fprintf(stderr, "ttt2: nx: forwarder NPDM disabled (TTT2_NX_AUTO_NPDM=0)\n");
        return;
    }
    u64 program = 0;
    if (R_FAILED(svcGetInfo(&program, InfoType_ProgramId, CUR_PROCESS_HANDLE, 0)) || program == 0) {
        std::fprintf(stderr, "ttt2: nx: forwarder NPDM skipped (no program ID)\n");
        return;
    }
    // Retail titles and system programs use 01xx... IDs (e.g. title takeover): never touch them.
    if ((program >> 56) == 0x01) {
        std::fprintf(stderr, "ttt2: nx: forwarder NPDM skipped (retail/title-takeover ID %016llX)\n",
                     static_cast<unsigned long long>(program));
        return;
    }
    unsigned char npdm[sizeof(kForwarderNpdm)];
    std::memcpy(npdm, kForwarderNpdm, sizeof(npdm));
    std::memcpy(npdm + kForwarderNpdmAci0 + 0x10, &program, 8);
    std::memcpy(npdm + kForwarderNpdmAcid + 0x210, &program, 8);
    std::memcpy(npdm + kForwarderNpdmAcid + 0x218, &program, 8);

    char dir[96], path[128];
    std::snprintf(dir, sizeof dir, "sdmc:/atmosphere/contents/%016llX/exefs", static_cast<unsigned long long>(program));
    std::snprintf(path, sizeof path, "%s/main.npdm", dir);
    if (FILE* f = std::fopen(path, "rb")) {
        unsigned char have[sizeof(npdm) + 1];
        const size_t n = std::fread(have, 1, sizeof(have), f);
        std::fclose(f);
        if (n == sizeof(npdm) && std::memcmp(have, npdm, sizeof(npdm)) == 0) {
            std::fprintf(stderr, "ttt2: nx: forwarder NPDM in place (%s, core mask 0x%llX)\n", path,
                         static_cast<unsigned long long>(process_core_mask()));
            return;
        }
    }
    mkdir("sdmc:/atmosphere", 0777);
    mkdir("sdmc:/atmosphere/contents", 0777);
    char part[96];
    std::snprintf(part, sizeof part, "sdmc:/atmosphere/contents/%016llX", static_cast<unsigned long long>(program));
    mkdir(part, 0777);
    mkdir(dir, 0777);
    FILE* f = std::fopen(path, "wb");
    const bool ok = f != nullptr && std::fwrite(npdm, 1, sizeof(npdm), f) == sizeof(npdm);
    if (f) std::fclose(f);
    if (ok) fsdevCommitDevice("sdmc");
    std::fprintf(stderr, "ttt2: nx: forwarder NPDM %s (%s)\n",
                 ok ? "written — relaunch the forwarder from HOME for 4 cores" : "write FAILED", path);
}

void log_core_setup() {
    u64 priorities = 0;
    svcGetInfo(&priorities, InfoType_PriorityMask, CUR_PROCESS_HANDLE, 0);
    const char* names[] = {"free (preferred guest core, cores 0-2)", "pin (guest core only)",
                           "free4 (preferred guest core, cores 0-3 if allowed)"};
    std::fprintf(stderr, "ttt2: nx: process core mask 0x%llX, priority mask 0x%llX; guest threads: %s\n",
                 static_cast<unsigned long long>(process_core_mask()), static_cast<unsigned long long>(priorities),
                 names[static_cast<int>(affinity())]);
}

// Each core's idle ticks can only be read on that core, so the calling thread visits each allowed core in turn
// (svcSetThreadCoreMask moves it there), reads InfoType_IdleTickCount and returns to where it was.
std::string core_report() {
    static std::mutex mutex;
    static uint64_t last_idle[4] = {}, last_tick = 0;
    std::lock_guard lock(mutex);
    s32 preferred = -2;
    u64 old_mask = 0;
    svcGetThreadCoreMask(&preferred, &old_mask, CUR_THREAD_HANDLE);
    const uint64_t allowed = process_core_mask();
    const uint64_t now = armGetSystemTick();
    const double elapsed = last_tick ? static_cast<double>(now - last_tick) : 0.0;
    std::string out = "cores busy";
    for (int c = 0; c < 4; ++c) {
        char item[24];
        u64 idle = 0;
        const bool ok = ((allowed >> c) & 1) && R_SUCCEEDED(svcSetThreadCoreMask(CUR_THREAD_HANDLE, c, 1u << c)) &&
                        R_SUCCEEDED(svcGetInfo(&idle, InfoType_IdleTickCount, INVALID_HANDLE, UINT64_MAX));
        if (!ok) {
            std::snprintf(item, sizeof item, " %d:n/a", c);
        } else if (elapsed <= 0) {
            std::snprintf(item, sizeof item, " %d:-", c);
        } else {
            const double busy = 100.0 * (1.0 - static_cast<double>(idle - last_idle[c]) / elapsed);
            std::snprintf(item, sizeof item, " %d:%.0f%%", c, busy < 0 ? 0.0 : busy);
        }
        if (ok) last_idle[c] = idle;
        out += item;
    }
    last_tick = now;
    svcSetThreadCoreMask(CUR_THREAD_HANDLE, preferred, static_cast<u32>(old_mask));
    return out;
}

} // namespace cafe::host::nx
