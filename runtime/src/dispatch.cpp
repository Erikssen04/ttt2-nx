#include "cafe/generated.h"
#include "cafe/layout.h"
#include "cafe/runtime.h"

#include <algorithm>
#include <chrono>
#include <unordered_set>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

extern "C" cafe::PPCFunc* cafe_ppc_lookup(uint32_t address);

namespace cafe {
namespace {

// S3-L (nx, 2026-11-27): compact 8-byte open-addressing slots (guest address in low 32 bits,
// signed 32-bit offset from cafe_ppc_lookup in high 32 bits; 0 offset = uncompiled, 0 address = empty).
// Shrinks g_slots from 25.2 MiB (24 B x 1M) to 4.0 MiB (8 B x 512k) so 8 probes fit per 64 B cache line.
std::vector<uint64_t> g_slots;
const uint64_t* g_slots_data = nullptr;
uint64_t g_mask = 0;
std::mutex g_host_mutex;
uint32_t g_next_host_thunk = layout::kHostThunkBase;
std::vector<std::string> g_host_names;

struct alignas(16) CacheSet {
    uint64_t w[2];
};
alignas(64) CacheSet g_cache[4096] = {};

// S3-AA (nx, build 2, #5): a direct table over the guest functions' address range, one int32 per guest word: the
// offset from cafe_ppc_lookup of the compiled function that starts there (0: none or not compiled -> the cache and
// g_slots, which also report the errors). One load and no compares; ~4 bytes per 4 bytes of guest code. Host thunks
// registered later are outside it (or 0 in it) and go the old way. [dev] TTT2_NX_DIRECT_LOOKUP=0: the old lookup only.
const int32_t* g_direct = nullptr;
uint32_t g_direct_base = 0, g_direct_words = 0; // g_direct_words 0: off
std::vector<int32_t> g_direct_storage;

void build_direct_table() {
    if (const char* v = std::getenv("TTT2_NX_DIRECT_LOOKUP"); (v && std::strcmp(v, "0") == 0) || std::getenv("TTT2_TRACE_TARGETS")) {
        std::fprintf(stderr, "ttt2: S3-AA: direct lookup table off (TTT2_NX_DIRECT_LOOKUP=0)\n");
        return;
    }
    uint32_t lo = UINT32_MAX, hi = 0;
    for (size_t i = 0; i < cafe_guest_function_count; ++i) {
        const GuestFunction& f = cafe_guest_functions[i];
        if (f.function == nullptr) continue;
        lo = std::min(lo, f.address);
        hi = std::max(hi, f.address);
    }
    if (lo > hi || (hi - lo) / 4 + 1 > (128u << 20) / 4) { // nothing, or over 128 MiB (TTT2: 0x02000000-0x0918F804 = 113 MiB): stay with the old lookup
        std::fprintf(stderr, "ttt2: S3-AA: direct lookup table not built (range 0x%08X-0x%08X)\n", lo, hi);
        return;
    }
    const uint32_t words = (hi - lo) / 4 + 1;
    g_direct_storage.assign(words, 0);
    const uintptr_t anchor = reinterpret_cast<uintptr_t>(&cafe_ppc_lookup);
    auto put = [&](uint32_t address, PPCFunc* function) {
        if (function == nullptr || address < lo || address > hi || (address & 3) != 0) return;
        const intptr_t offset = static_cast<intptr_t>(reinterpret_cast<uintptr_t>(function) - anchor);
        if (offset == 0 || offset != static_cast<int32_t>(offset)) return; // (pack_slot reports it)
        g_direct_storage[(address - lo) / 4] = static_cast<int32_t>(offset);
    };
    for (size_t i = 0; i < cafe_guest_function_count; ++i) put(cafe_guest_functions[i].address, cafe_guest_functions[i].function);
    for (size_t i = 0; i < cafe_guest_import_count; ++i) {
        const GuestImport& import = cafe_guest_imports[i];
        if (!import.is_data) put(import.stub_address, import.function);
    }
    g_direct = g_direct_storage.data();
    g_direct_base = lo;
    g_direct_words = words;
    std::fprintf(stderr, "ttt2: S3-AA: direct lookup table over 0x%08X-0x%08X: %u KiB\n", lo, hi,
                 static_cast<unsigned>(words * sizeof(int32_t) / 1024));
}

inline size_t home(uint32_t address) {
    return static_cast<size_t>(((address >> 2) * 0x9E3779B97F4A7C15ull) >> 40) & g_mask;
}

uint64_t pack_slot(uint32_t address, PPCFunc* function, bool compiled) {
    if (!compiled || function == nullptr) {
        return static_cast<uint64_t>(address);
    }
    const uintptr_t anchor = reinterpret_cast<uintptr_t>(&cafe_ppc_lookup);
    const intptr_t offset = static_cast<intptr_t>(reinterpret_cast<uintptr_t>(function) - anchor);
    if (offset == 0 || offset != static_cast<int32_t>(offset)) {
        fatal("dispatch offset for 0x%08X out of 32-bit range", address);
    }
    return (static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(offset))) << 32) | address;
}

void insert(uint32_t address, PPCFunc* function, bool compiled) {
    const uint64_t packed = pack_slot(address, function, compiled);
    for (size_t i = home(address);; i = (i + 1) & g_mask) {
        const uint32_t cur = static_cast<uint32_t>(g_slots[i]);
        if (cur == 0 || cur == address) {
            g_slots[i] = packed;
            return;
        }
    }
}

// G145 b: TTT2_TRACE_TARGETS=<s>: each guest function called indirectly, the first time (after <s> seconds), with the
// time: "target: <s> <address>". Finds the functions of one screen (Customize -> PAINT) by when they first appear.
// It turns the direct table off (every new address comes through here; cache conflicts repeat, the set drops them).
const double g_trace_targets_from = [] {
    const char* v = std::getenv("TTT2_TRACE_TARGETS");
    return v ? std::atof(v) : -1.0;
}();
const auto g_trace_targets_start = std::chrono::steady_clock::now();

[[gnu::noinline, gnu::cold]] void trace_target(uint32_t address) {
    static std::mutex mutex;
    static std::unordered_set<uint32_t> seen;
    const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - g_trace_targets_start).count();
    std::lock_guard lock(mutex);
    if (!seen.insert(address).second || t < g_trace_targets_from) return;
    std::fprintf(stderr, "target: %8.3f %08X\n", t, address);
}

[[gnu::noinline, gnu::cold]] PPCFunc* lookup_miss(uint32_t address, CacheSet* set) {
    const uintptr_t anchor = reinterpret_cast<uintptr_t>(&cafe_ppc_lookup);
    const uint64_t* const slots = g_slots_data;
    const uint64_t mask = g_mask;
    for (size_t i = home(address);; i = (i + 1) & mask) {
        const uint64_t slot = slots[i];
        const uint32_t saddr = static_cast<uint32_t>(slot);
        if (saddr == address) {
            const int32_t offset = static_cast<int32_t>(slot >> 32);
            if (offset == 0) {
                fatal("guest function 0x%08X was called indirectly but was not "
                      "compiled: static analysis judged it unreachable. Regenerate "
                      "with --all and report this address.",
                      address);
            }
            if (__builtin_expect(g_trace_targets_from >= 0.0, 0)) trace_target(address); // G145 b
            const uint64_t entry = (slot & 0xFFFFFFFF00000000ull) | ~address;
            const uint64_t prev0 = __atomic_load_n(&set->w[0], __ATOMIC_RELAXED);
            __atomic_store_n(&set->w[1], prev0, __ATOMIC_RELAXED);
            __atomic_store_n(&set->w[0], entry, __ATOMIC_RELAXED);
            return reinterpret_cast<PPCFunc*>(anchor + static_cast<intptr_t>(offset));
        }
        if (saddr == 0) {
            fatal("indirect call to 0x%08X, which is not the start of any guest "
                  "function",
                  address);
        }
    }
}

} // namespace

void build_dispatch_table() {
    const size_t wanted = (cafe_guest_function_count + cafe_guest_import_count + 0x4000) * 2;
    size_t capacity = 1;
    while (capacity < wanted) {
        capacity <<= 1;
    }
    g_slots.assign(capacity, 0ull);
    g_slots_data = g_slots.data();
    g_mask = capacity - 1;
    for (size_t i = 0; i < cafe_guest_function_count; ++i) {
        const GuestFunction& f = cafe_guest_functions[i];
        insert(f.address, f.function, f.function != nullptr);
    }
    // Code may take the address of an OS function (lis/addi on its stub).
    for (size_t i = 0; i < cafe_guest_import_count; ++i) {
        const GuestImport& import = cafe_guest_imports[i];
        if (!import.is_data) {
            insert(import.stub_address, import.function, true);
        }
    }
    build_direct_table();
}

uint32_t register_host_function(PPCFunc* function, const char* name) {
    std::lock_guard lock(g_host_mutex);
    if (g_next_host_thunk >= layout::kHostThunkLimit) {
        fatal("out of host function addresses");
    }
    const uint32_t address = g_next_host_thunk;
    g_next_host_thunk += 4;
    g_host_names.emplace_back(name);
    insert(address, function, true);
    return address;
}

const char* host_function_name(uint32_t address) {
    std::lock_guard lock(g_host_mutex);
    if (address < layout::kHostThunkBase || address >= g_next_host_thunk || (address & 3) != 0) return nullptr;
    return g_host_names[(address - layout::kHostThunkBase) / 4].c_str();
}

} // namespace cafe

extern "C" cafe::PPCFunc* cafe_ppc_lookup(uint32_t address) {
    using namespace cafe;
    // S3-L (nx, 2026-11-27): 2-way set-associative shared cache (4096 sets x 2 ways = 64 KiB,
    // 16-byte aligned sets so both ways load from one cache line via ldp) in front of the compact
    // 4 MiB g_slots table. The miss path is outlined as [[gnu::cold]] so this fast path is a
    // pure leaf function (~64 B, 0 stack frame) with a tail-call to lookup_miss.
    const uintptr_t anchor = reinterpret_cast<uintptr_t>(&cafe_ppc_lookup);
    { // S3-AA: the rotation turns a misaligned address into a huge index (out of the table)
        const uint32_t d = address - g_direct_base;
        const uint32_t i = (d >> 2) | (d << 30);
        if (__builtin_expect(i < g_direct_words, 1)) {
            const int32_t off = g_direct[i];
            if (__builtin_expect(off != 0, 1)) return reinterpret_cast<PPCFunc*>(anchor + static_cast<intptr_t>(off));
        }
    }
    const uint32_t cidx = ((address >> 2) ^ (address >> 14)) & 4095u;
    CacheSet* const set = &g_cache[cidx];
    const uint32_t key = ~address;
    const uint64_t e0 = __atomic_load_n(&set->w[0], __ATOMIC_RELAXED);
    if (__builtin_expect(static_cast<uint32_t>(e0) == key, 1)) {
        return reinterpret_cast<PPCFunc*>(anchor + static_cast<intptr_t>(static_cast<int32_t>(e0 >> 32)));
    }
    const uint64_t e1 = __atomic_load_n(&set->w[1], __ATOMIC_RELAXED);
    if (__builtin_expect(static_cast<uint32_t>(e1) == key, 1)) {
        return reinterpret_cast<PPCFunc*>(anchor + static_cast<intptr_t>(static_cast<int32_t>(e1 >> 32)));
    }
    return lookup_miss(address, set);
}
