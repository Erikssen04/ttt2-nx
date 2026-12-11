#pragma once

// nx: where Horizon runs the title's threads.
//
// Horizon shares a core between threads of equal priority only at priority 0x3B; at libnx's default 0x2C a
// thread that spins (the title's polling loops) keeps its core and the others there never run (Ryujinx,
// 2026-11-15: with every thread at 0x2C on core 0, the log thread and the title's other threads stopped
// once the title started, and a guest thread read a field another one had not written yet).

#include <cstdint>
#include <string>

namespace cafe::host::nx {

// Called by each guest thread as it starts (os/thread.cpp): its guest core (0-2) becomes its preferred
// core (any of the three allowed), at priority 0x3B, so guest threads share time as on a PC. CRI audio
// server threads (entry 0x09069058, Wii U prio <= 12) are elevated to 0x30 (below runtime 0x2C / audio 0x2A,
// above 0x3B guest threads) unless TTT2_NX_AUDIO_PRIO=0. Returns the Horizon thread handle.
// F1.7: [dev] TTT2_NX_AFFINITY chooses how: "free" (default: cores 0-2 allowed), "pin" (its guest core only)
// or "free4" (cores 0-3, if the process may use core 3).
uint32_t place_guest_thread(int core, uint32_t entry, int32_t wiiu_priority);

// Updates a running guest thread's Horizon priority when OSSetThreadPriority is called.
void update_guest_thread_priority(uint32_t handle, uint32_t entry, int32_t wiiu_priority);

// S3-AB (build 2, #9): called by the GPU (command processor) thread as it starts. Logs its core and mask; with
// [dev] TTT2_NX_GPU_CORE=n (0-3, if the process may use it) pins it to core n, with "free" lets it run on any core the
// process has (preferred core unchanged); unset or "off": left as created (libnx: the process's default core).
void place_gpu_thread();

// F1.7: logs the process's core and priority masks and the affinity mode.
void log_core_setup();

// S3-Q: returns the process's Horizon core affinity mask (0x7 on 3 cores, 0xF on 4 cores).
uint64_t process_core_mask();

// S3-Q: when launched from a Sphaira forwarder (program ID outside retail 01xx...), ensures
// sdmc:/atmosphere/contents/<id>/exefs/main.npdm exists with 4-core (0xF) + 39-bit permissions
// so the next launch gets all four CPU cores. Safe no-op under title takeover (01xx...).
void ensure_forwarder_npdm();

// F1.7: how busy each core was since the last call ("cores busy 0:93% 1:97% 2:88% 3:n/a"), from each core's
// idle ticks (the caller visits every core to read them).
std::string core_report();

} // namespace cafe::host::nx
