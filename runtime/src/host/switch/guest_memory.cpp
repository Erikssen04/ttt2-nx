// nx: see guest_memory.h.

#include "host/switch/guest_memory.h"

#include "cafe/runtime.h"

#include <switch.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace cafe::host::nx {
namespace {

constexpr uint64_t kBlock = 2u << 20; // AArch64 block mappings: fewer TLB misses for the guest's accesses
std::atomic<uint64_t> g_committed{0};

// How runs are mapped, chosen at the first commit: svcMapProcessCodeMemory with our own process handle
// (hbloader on the console), else a code memory object (svcCreateCodeMemory + svcControlCodeMemory
// MapOwner), which needs no process handle.
enum class Mode { kUnknown, kProcessCode, kCodeObject };
Mode g_mode = Mode::kUnknown;

Result map_process_code(uintptr_t address, void* backing, uint64_t size) {
    const Handle self = envGetOwnProcessHandle();
    Result rc = svcMapProcessCodeMemory(self, address, reinterpret_cast<u64>(backing), size);
    if (R_SUCCEEDED(rc)) rc = svcSetProcessMemoryPermission(self, address, size, Perm_Rw);
    return rc;
}

Result map_code_object(uintptr_t address, void* backing, uint64_t size) {
    Handle code = INVALID_HANDLE;
    Result rc = svcCreateCodeMemory(&code, backing, size);
    if (R_SUCCEEDED(rc)) {
        rc = svcControlCodeMemory(code, CodeMapOperation_MapOwner, reinterpret_cast<void*>(address), size, Perm_Rw);
    }
    return rc; // the handle stays open: the mapping lives as long as the process
}

} // namespace

void* reserve_guest_space(uint64_t size) {
    const bool process_code = envIsSyscallHinted(0x73) && envIsSyscallHinted(0x77);
    const bool code_object = envIsSyscallHinted(0x4B) && envIsSyscallHinted(0x4C);
    if (!process_code && !code_object) {
        fatal("guest memory needs the code memory syscalls: start ttt2-nx from hbmenu in title-override mode "
              "(hold R while starting a game), not from the album");
    }
    virtmemLock();
    void* found = virtmemFindCodeMemory(size + kBlock, 0x10000);
    void* window = nullptr;
    if (found) {
        const uintptr_t aligned = (reinterpret_cast<uintptr_t>(found) + kBlock - 1) & ~(kBlock - 1);
        window = reinterpret_cast<void*>(aligned);
        if (!virtmemAddReservation(window, size)) window = nullptr;
    }
    virtmemUnlock();
    if (!window) fatal("cannot reserve %llu MiB of address space for guest memory",
                       static_cast<unsigned long long>(size >> 20));
    std::fprintf(stderr, "ttt2: nx: guest window at %p (syscalls: process code %d, code objects %d)\n", window,
                 process_code, code_object);
    return window;
}

void commit_guest_range(uint8_t* at, uint64_t size) {
    const uintptr_t address = reinterpret_cast<uintptr_t>(at);
    const size_t alignment = (address % kBlock == 0 && size % kBlock == 0) ? kBlock : 0x1000;
    void* backing = std::aligned_alloc(alignment, size);
    if (!backing) {
        fatal("out of memory backing guest memory %p+0x%llX (%llu MiB committed before)", at,
              static_cast<unsigned long long>(size), static_cast<unsigned long long>(g_committed.load() >> 20));
    }
    std::memset(backing, 0, size);
    Result rc = 0;
    if (g_mode != Mode::kCodeObject) {
        rc = map_process_code(address, backing, size);
        if (g_mode == Mode::kUnknown) {
            std::fprintf(stderr, "ttt2: nx: svcMapProcessCodeMemory with process handle 0x%X: 0x%X\n",
                         envGetOwnProcessHandle(), rc);
            g_mode = R_SUCCEEDED(rc) ? Mode::kProcessCode : Mode::kCodeObject;
            if (g_mode == Mode::kCodeObject) std::fprintf(stderr, "ttt2: nx: guest memory by code memory objects\n");
        }
    }
    if (g_mode == Mode::kCodeObject) rc = map_code_object(address, backing, size);
    if (R_FAILED(rc)) fatal("cannot map guest memory %p+0x%llX: 0x%X", at, static_cast<unsigned long long>(size), rc);
    if (g_mode == Mode::kCodeObject) {
        // Ryujinx 1.3.3 (2026-11-15): the mapped range did not show the zeroed backing (.bss read
        // 0xFFFFFFFF and a guest thread crashed on it). Guest memory must start as zeros, as on a PC.
        static bool reported = false;
        if (!reported) {
            std::fprintf(stderr, "ttt2: nx: freshly mapped guest memory reads %08X before zeroing\n",
                         *reinterpret_cast<volatile uint32_t*>(at));
            reported = true;
        }
        std::memset(at, 0, size);
    }
    g_committed += size;
}

uint64_t committed_guest_bytes() { return g_committed.load(); }

} // namespace cafe::host::nx

namespace cafe::host::nx {
namespace {
std::atomic<bool> g_gpu_reads_guest{false};
} // namespace

void set_gpu_reads_guest(bool on) { g_gpu_reads_guest.store(on, std::memory_order_relaxed); }

void flush_guest_dcache(uint32_t address, uint32_t size) {
    if (!g_gpu_reads_guest.load(std::memory_order_relaxed) || size == 0) return;
    if (size == 0xFFFFFFFFu) return; // (a whole-cache request: nothing in guest memory to name; the GPU reads in place)
    if (!guest_memory_committed(address, size)) return;
    armDCacheFlush(guest_pointer(address), size);
}

} // namespace cafe::host::nx
