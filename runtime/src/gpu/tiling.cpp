#include "gpu/tiling.h"

#include "gpu/latte.h"
#include "gx2/internal.h"

#include "cafe/runtime.h"

#include <addrlib/addrinterface.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <memory>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace cafe::gpu {

namespace {

struct Addressing {
    void* lib;
    ADDR_COMPUTE_SURFACE_ADDRFROMCOORD_INPUT in{};
    ADDR_COMPUTE_SURFACE_ADDRFROMCOORD_OUTPUT out{};

    explicit Addressing(const TiledLevel& level) : lib(gx2::address_library()) {
        ADDR_EXTRACT_BANKPIPE_SWIZZLE_INPUT sin{};
        ADDR_EXTRACT_BANKPIPE_SWIZZLE_OUTPUT sout{};
        sin.size = sizeof(sin);
        sout.size = sizeof(sout);
        sin.base256b = level.base256b;
        AddrExtractBankPipeSwizzle(lib, &sin, &sout);
        in.size = sizeof(in);
        out.size = sizeof(out);
        in.bpp = level.bpp;
        in.pitch = level.pitch;
        in.height = level.height;
        in.numSlices = level.slices;
        in.numSamples = level.samples;
        in.numFrags = level.samples;
        in.tileMode = static_cast<AddrTileMode>(level.tile_mode);
        in.isDepth = level.depth;
        in.tileType = level.depth ? ADDR_NON_DISPLAYABLE : ADDR_DISPLAYABLE;
        in.pipeSwizzle = sout.pipeSwizzle;
        in.bankSwizzle = sout.bankSwizzle;
    }
    uint64_t operator()(uint32_t x, uint32_t y, uint32_t slice) {
        in.x = x;
        in.y = y;
        in.slice = slice;
        AddrComputeSurfaceAddrFromCoord(lib, &in, &out);
        return out.addr;
    }
};

// Thin single-sample tile modes: every 8x8 micro tile has the same layout
// relative to its first element (within a pipe interleave group, and above
// it across the pipe and bank bits), so one address per micro tile does.
bool uniform_micro_tiles(const TiledLevel& level) {
    switch (level.tile_mode) {
    case ADDR_TM_1D_TILED_THIN1: case ADDR_TM_2D_TILED_THIN1: case ADDR_TM_2D_TILED_THIN2:
    case ADDR_TM_2D_TILED_THIN4: case ADDR_TM_2B_TILED_THIN1: case ADDR_TM_2B_TILED_THIN2:
    case ADDR_TM_2B_TILED_THIN4: case ADDR_TM_3D_TILED_THIN1: case ADDR_TM_3B_TILED_THIN1:
        return level.samples <= 1 && level.pitch % 8 == 0;
    default: return false;
    }
}

// Calls `element(tiled_offset, linear_offset, bytes)` for every element (or
// row of elements for linear surfaces).
template <typename F>
void for_each_element(const TiledLevel& level, uint32_t width, uint32_t height, uint32_t first_slice,
                      uint32_t slice_count, F element, bool fast = true) {
    const uint32_t bytes = level.bpp / 8;
    const size_t row = size_t{width} * bytes;
    // Linear general / aligned, and GX2's unaligned linear (16): rows of `pitch` elements.
    if (level.tile_mode <= 1 || level.tile_mode == 16) {
        const size_t pitch_bytes = size_t{level.pitch} * bytes;
        const size_t slice_bytes = pitch_bytes * level.height;
        for (uint32_t s = 0; s < slice_count; ++s) {
            for (uint32_t y = 0; y < height; ++y) {
                element((first_slice + s) * slice_bytes + y * pitch_bytes, (s * size_t{height} + y) * row, row);
            }
        }
        return;
    }
    Addressing address(level);
    if (uniform_micro_tiles(level) && fast) {
        // The layout of the first micro tile, relative to its first element.
        uint64_t pattern[64];
        const uint64_t origin = address(0, 0, first_slice);
        for (uint32_t i = 0; i < 64; ++i) pattern[i] = address(i % 8, i / 8, first_slice) - origin;
        for (uint32_t s = 0; s < slice_count; ++s) {
            for (uint32_t ty = 0; ty < height; ty += 8) {
                for (uint32_t tx = 0; tx < width; tx += 8) {
                    const uint64_t base = address(tx, ty, first_slice + s);
                    const uint32_t w = std::min(8u, width - tx), h = std::min(8u, height - ty);
                    for (uint32_t y = 0; y < h; ++y) {
                        const size_t linear = (s * size_t{height} + ty + y) * row + size_t{tx} * bytes;
                        for (uint32_t x = 0; x < w; ++x) element(base + pattern[y * 8 + x], linear + size_t{x} * bytes, bytes);
                    }
                }
            }
        }
        return;
    }
    for (uint32_t s = 0; s < slice_count; ++s) {
        for (uint32_t y = 0; y < height; ++y) {
            const size_t linear = (s * size_t{height} + y) * row;
            for (uint32_t x = 0; x < width; ++x) element(address(x, y, first_slice + s), linear + size_t{x} * bytes, bytes);
        }
    }
}

// nx (S2-Y): the micro tile pattern of detile_uniform() took 65 address library calls per level (in a stage's first
// frame, ~930 levels of ~38 KiB detiled at ~710 MiB/s, 53 us per level, G71). It depends only on the address
// library's inputs other than the coordinates (all in the key, plus the first slice), so a pattern computed once
// gives the same addresses. Per thread, direct-mapped; [dev] TTT2_NX_DETILE_CACHE=0 turns it off.
struct PatternKey {
    uint32_t bpp, pitch, height, slices, samples, tile_mode, depth, pipe_swizzle, bank_swizzle, first_slice;
    bool operator==(const PatternKey& o) const { return std::memcmp(this, &o, sizeof *this) == 0; }
};
struct PatternEntry {
    PatternKey key;
    bool valid;
    int8_t base_ok; // S2-Z: -1 not checked yet, 0 / 1 MicroTileBase checked against the address library
    uint64_t pattern[64];
};
constexpr uint32_t kPatternSlots = 256;
std::atomic<uint64_t> pattern_hits{0}, pattern_misses{0};

bool pattern_cache_on() {
    static const bool on = [] {
        const char* v = std::getenv("TTT2_NX_DETILE_CACHE");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return on;
}

// pattern[i]: address of element (i % 8, i / 8) of the first micro tile of `first_slice`, relative to its first element.
// `verdict` gets the cache entry's MicroTileBase check (S2-Z), or nullptr without the cache.
void micro_tile_pattern(Addressing& address, uint32_t first_slice, uint64_t pattern[64], int8_t*& verdict) {
    verdict = nullptr;
    if (!pattern_cache_on()) {
        const uint64_t origin = address(0, 0, first_slice);
        for (uint32_t i = 0; i < 64; ++i) pattern[i] = address(i % 8, i / 8, first_slice) - origin;
        return;
    }
    thread_local std::unique_ptr<PatternEntry[]> cache;
    if (!cache) cache.reset(new PatternEntry[kPatternSlots]());
    const auto& in = address.in;
    PatternKey key{};
    key.bpp = in.bpp;
    key.pitch = in.pitch;
    key.height = in.height;
    key.slices = in.numSlices;
    key.samples = in.numSamples;
    key.tile_mode = static_cast<uint32_t>(in.tileMode);
    key.depth = in.isDepth ? 1u : 0u;
    key.pipe_swizzle = in.pipeSwizzle;
    key.bank_swizzle = in.bankSwizzle;
    key.first_slice = first_slice;
    uint32_t h = 2166136261u;
    const auto* w = reinterpret_cast<const uint32_t*>(&key);
    for (size_t i = 0; i < sizeof key / 4; ++i) h = (h ^ w[i]) * 16777619u;
    PatternEntry& e = cache[(h ^ (h >> 16)) % kPatternSlots];
    if (e.valid && e.key == key) {
        pattern_hits.fetch_add(1, std::memory_order_relaxed);
        std::memcpy(pattern, e.pattern, sizeof e.pattern);
        verdict = &e.base_ok;
        return;
    }
    pattern_misses.fetch_add(1, std::memory_order_relaxed);
    const uint64_t origin = address(0, 0, first_slice);
    for (uint32_t i = 0; i < 64; ++i) pattern[i] = address(i % 8, i / 8, first_slice) - origin;
    e.key = key;
    e.valid = true;
    e.base_ok = -1;
    std::memcpy(e.pattern, pattern, sizeof e.pattern);
    verdict = &e.base_ok;
}

// nx (S2-Z): the address of a micro tile's first element without the address library. On the console, in a stage's
// first frame, 855 levels / 29 MiB went through detile_uniform() at ~920 MiB/s, 31.6 of the frame's 35.4 ms of
// texture loads, and what costs is one address library call per 8x8 micro tile (G73). This is the library's
// R600AddrLib::ComputeSurfaceAddrFromCoordMicroTiled / MacroTiled (third_party/addrlib/src/r600/r600addrlib.cpp)
// for thin modes, one sample, the element (0, 0) of a micro tile (pixel index 0, so no element offset), with the
// configuration of gx2::address_library(): gbAddrConfig 0x44902 = 2 pipes, 4 banks, 256 B pipe interleave, 2 KiB
// rows, no optimal bank swap, 256 B bank swaps. Checked against the library on the first level of each pattern
// (cache entry) and, in development, byte for byte by TTT2_NX_TEXFAST_CHECK; [dev] TTT2_NX_DETILE_BASE=0 turns it off.
constexpr uint64_t kPipes = 2, kBanks = 4, kGroupBytes = 256, kRowBytes = 2048, kSwapBytes = 256;
constexpr uint64_t kPipeBits = 1, kBankBits = 2, kGroupBits = 8;
std::atomic<uint64_t> base_levels{0}, base_failed{0};

bool base_formula_on() {
    static const bool on = [] {
        const char* v = std::getenv("TTT2_NX_DETILE_BASE");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return on;
}

struct MicroTileBase {
    bool ok = false, macro = false, swap = false;
    uint64_t micro_bytes = 0, micro_per_row = 0, slice_bytes = 0;
    uint64_t mt_pitch = 0, mt_height = 0, mt_per_row = 0, mt_bytes = 0, rotation = 0, swizzle = 0, swap_width = 0;

    explicit MicroTileBase(const ADDR_COMPUTE_SURFACE_ADDRFROMCOORD_INPUT& in) {
        const uint64_t bpp = in.bpp, pitch = in.pitch;
        if (in.numSamples > 1 || bpp == 0 || pitch == 0 || in.pipeSwizzle >= kPipes || in.bankSwizzle >= kBanks) return;
        slice_bytes = pitch * in.height * bpp / 8;
        const AddrTileMode mode = in.tileMode;
        if (mode == ADDR_TM_1D_TILED_THIN1) {
            micro_bytes = 64 * bpp / 8;
            micro_per_row = pitch / 8;
            ok = true;
            return;
        }
        uint64_t aspect = 1;
        switch (mode) {
        case ADDR_TM_2D_TILED_THIN1: case ADDR_TM_2B_TILED_THIN1: rotation = kPipes * ((kBanks >> 1) - 1); break;
        case ADDR_TM_2D_TILED_THIN2: case ADDR_TM_2B_TILED_THIN2: rotation = kPipes * ((kBanks >> 1) - 1); aspect = 2; break;
        case ADDR_TM_2D_TILED_THIN4: case ADDR_TM_2B_TILED_THIN4: rotation = kPipes * ((kBanks >> 1) - 1); aspect = 4; break;
        case ADDR_TM_3D_TILED_THIN1: case ADDR_TM_3B_TILED_THIN1: rotation = kPipes >= 4 ? (kPipes >> 1) - 1 : 1; break;
        default: return;
        }
        macro = true;
        swap = mode == ADDR_TM_2B_TILED_THIN1 || mode == ADDR_TM_2B_TILED_THIN2 || mode == ADDR_TM_2B_TILED_THIN4 ||
               mode == ADDR_TM_3B_TILED_THIN1;
        swizzle = in.pipeSwizzle + kPipes * in.bankSwizzle;
        mt_pitch = 8 * kBanks / aspect;
        mt_height = 8 * kPipes * aspect;
        mt_per_row = pitch / mt_pitch;
        mt_bytes = bpp * mt_height * mt_pitch / 8;
        if (swap) {
            // ComputeSurfaceBankSwappedWidth with one sample: one slice per tile, a tile slice of 8 * bpp bytes.
            const uint64_t swap_tiles = std::max<uint64_t>(1, (kSwapBytes >> 1) / bpp);
            const uint64_t swap_max = kPipes * kBanks * kRowBytes / (aspect * kPipes * bpp);
            const uint64_t swap_min = kGroupBytes * 8 * kBanks / (8 * bpp);
            uint64_t w = std::min<uint64_t>(swap_max, std::max<uint64_t>(swap_min, swap_tiles * 8 * kBanks));
            while (w >= 2 * pitch) w >>= 1;
            if (w == 0) return;
            swap_width = w;
        }
        ok = true;
    }

    // Address of element (x, y) of `slice`, x and y multiples of 8.
    uint64_t operator()(uint32_t x, uint32_t y, uint32_t slice) const {
        if (!macro) return micro_bytes * (x / 8 + uint64_t{y / 8} * micro_per_row) + slice_bytes * slice;
        // ComputePipeFromCoordWoRotation / ComputeBankFromCoordWoRotation for 2 pipes, 4 banks.
        const uint32_t ty = y / kPipes;
        const uint64_t pipe0 = ((y >> 3) ^ (x >> 3)) & 1;
        const uint64_t bank0 = (((ty >> 4) ^ (x >> 3)) & 1) | ((((ty >> 3) ^ (x >> 4)) & 1) << 1);
        uint64_t bank_pipe = pipe0 + kPipes * bank0;
        bank_pipe ^= swizzle + uint64_t{slice} * rotation;
        bank_pipe %= kPipes * kBanks;
        const uint64_t pipe = bank_pipe % kPipes;
        uint64_t bank = bank_pipe / kPipes;
        const uint64_t mtx = x / mt_pitch, mty = y / mt_height;
        const uint64_t mt_offset = mt_bytes * (mtx + mt_per_row * mty);
        if (swap) {
            static constexpr uint32_t kSwapOrder[] = {0, 1, 3, 2, 6, 7, 5, 4, 0, 0};
            bank ^= kSwapOrder[(mt_pitch * mtx / swap_width) & (kBanks - 1)];
        }
        constexpr uint64_t group_mask = (uint64_t{1} << kGroupBits) - 1;
        const uint64_t total = (mt_offset + slice_bytes * slice) >> (kBankBits + kPipeBits);
        return (bank << (kPipeBits + kGroupBits)) | (pipe << kGroupBits) | (total & group_mask) |
               ((total & ~group_mask) << (kBankBits + kPipeBits));
    }

    // Against the address library: the first micro tiles, across the macro tile and bank swap boundaries, the last
    // micro tile, in the first and the last slice.
    bool check(Addressing& address, uint32_t width, uint32_t height, uint32_t first_slice, uint32_t slice_count) const {
        const uint32_t lx = (width - 1) & ~7u, ly = (height - 1) & ~7u, ls = first_slice + slice_count - 1;
        const uint64_t xs[] = {0, 8, 16, 24, mt_pitch, swap_width, 2 * swap_width, lx};
        const uint64_t ys[] = {0, 8, 16, 24, mt_height, 2 * mt_height, ly};
        for (uint32_t s : {first_slice, ls}) {
            for (uint64_t y : ys) {
                if (y > ly || (y & 7)) continue;
                for (uint64_t x : xs) {
                    if (x > lx || (x & 7)) continue;
                    const uint32_t xi = static_cast<uint32_t>(x), yi = static_cast<uint32_t>(y);
                    if ((*this)(xi, yi, s) != address(xi, yi, s)) return false;
                }
            }
        }
        return true;
    }
};

// nx (S2-U): the uniform micro tile path of detile() with the element size known at compile time (a fixed-size
// copy instead of a memcpy call per element) and, for the micro tile rows whose 8 elements are contiguous in the
// tiled layout, one copy per row. Same addresses as for_each_element(), so the same bytes.
template <size_t N>
void detile_uniform(const TiledLevel& level, uint32_t width, uint32_t height, uint32_t first_slice, uint32_t slice_count,
                    uint8_t* out) {
    Addressing address(level);
    const size_t row = size_t{width} * N;
    uint64_t pattern[64];
    int8_t* verdict = nullptr;
    micro_tile_pattern(address, first_slice, pattern, verdict); // S2-Y
    // S2-Z: micro tile addresses without the address library, once checked against it.
    const MicroTileBase fast(address.in);
    bool use_fast = fast.ok && base_formula_on();
    if (use_fast) {
        if (verdict != nullptr && *verdict >= 0) {
            use_fast = *verdict != 0;
        } else {
            use_fast = fast.check(address, width, height, first_slice, slice_count);
            if (verdict != nullptr) *verdict = use_fast ? 1 : 0;
            if (!use_fast) base_failed.fetch_add(1, std::memory_order_relaxed);
        }
        if (use_fast) base_levels.fetch_add(1, std::memory_order_relaxed);
    }
    bool contiguous[8];
    for (uint32_t y = 0; y < 8; ++y) {
        contiguous[y] = true;
        for (uint32_t x = 1; x < 8; ++x) contiguous[y] &= pattern[y * 8 + x] == pattern[y * 8] + x * N;
    }
    for (uint32_t s = 0; s < slice_count; ++s) {
        for (uint32_t ty = 0; ty < height; ty += 8) {
            for (uint32_t tx = 0; tx < width; tx += 8) {
                const uint8_t* src =
                    level.data + (use_fast ? fast(tx, ty, first_slice + s) : address(tx, ty, first_slice + s));
                const uint32_t w = std::min(8u, width - tx), h = std::min(8u, height - ty);
                for (uint32_t y = 0; y < h; ++y) {
                    uint8_t* dst = out + (s * size_t{height} + ty + y) * row + size_t{tx} * N;
                    const uint64_t* p = pattern + y * 8;
                    if (w == 8 && contiguous[y]) {
                        std::memcpy(dst, src + p[0], 8 * N);
                    } else {
                        for (uint32_t x = 0; x < w; ++x) std::memcpy(dst + x * N, src + p[x], N);
                    }
                }
            }
        }
    }
}

// G159 (C1): detile_uniform() for one slice, in both directions (kTile: `lin` into the tiled level), with the linear
// side's own row pitch, so a copy between a linear and a tiled surface needs no temporary buffer. The same addresses
// as for_each_element() (the micro tile pattern and the S2-Z formula, checked against the address library once per
// pattern), so the same bytes; TTT2_NX_COPYSURF_CHECK compares them.
template <size_t N, bool kTile>
void uniform_slice(const TiledLevel& level, uint32_t width, uint32_t height, uint32_t slice, uint8_t* lin, size_t lin_row) {
    Addressing address(level);
    uint64_t pattern[64];
    int8_t* verdict = nullptr;
    micro_tile_pattern(address, slice, pattern, verdict);
    const MicroTileBase fast(address.in);
    bool use_fast = fast.ok && base_formula_on();
    if (use_fast) {
        if (verdict != nullptr && *verdict >= 0) {
            use_fast = *verdict != 0;
        } else {
            use_fast = fast.check(address, width, height, slice, 1);
            if (verdict != nullptr) *verdict = use_fast ? 1 : 0;
            if (!use_fast) base_failed.fetch_add(1, std::memory_order_relaxed);
        }
    }
    bool contiguous[8];
    for (uint32_t y = 0; y < 8; ++y) {
        contiguous[y] = true;
        for (uint32_t x = 1; x < 8; ++x) contiguous[y] &= pattern[y * 8 + x] == pattern[y * 8] + x * N;
    }
    for (uint32_t ty = 0; ty < height; ty += 8) {
        for (uint32_t tx = 0; tx < width; tx += 8) {
            uint8_t* tiled = level.data + (use_fast ? fast(tx, ty, slice) : address(tx, ty, slice));
            const uint32_t w = std::min(8u, width - tx), h = std::min(8u, height - ty);
            for (uint32_t y = 0; y < h; ++y) {
                uint8_t* row = lin + (ty + y) * lin_row + size_t{tx} * N;
                const uint64_t* p = pattern + y * 8;
                if (w == 8 && contiguous[y]) {
                    if constexpr (kTile) std::memcpy(tiled + p[0], row, 8 * N);
                    else std::memcpy(row, tiled + p[0], 8 * N);
                } else {
                    for (uint32_t x = 0; x < w; ++x) {
                        if constexpr (kTile) std::memcpy(tiled + p[x], row + x * N, N);
                        else std::memcpy(row + x * N, tiled + p[x], N);
                    }
                }
            }
        }
    }
}

template <bool kTile>
void uniform_slice_any(size_t n, const TiledLevel& level, uint32_t width, uint32_t height, uint32_t slice, uint8_t* lin,
                       size_t lin_row) {
    switch (n) {
    case 1: return uniform_slice<1, kTile>(level, width, height, slice, lin, lin_row);
    case 2: return uniform_slice<2, kTile>(level, width, height, slice, lin, lin_row);
    case 4: return uniform_slice<4, kTile>(level, width, height, slice, lin, lin_row);
    case 8: return uniform_slice<8, kTile>(level, width, height, slice, lin, lin_row);
    default: return uniform_slice<16, kTile>(level, width, height, slice, lin, lin_row);
    }
}

} // namespace

namespace {
// S2-Y: detile_fast() levels by way (0 micro tile pattern, 1 linear rows, 2 an address per element), and the tile
// modes of the last: levels, bytes, nanoseconds.
std::atomic<uint64_t> way_levels[3], way_bytes[3], way_ns[3], slow_modes[32];
} // namespace

void detile_pattern_stats(uint64_t& hits, uint64_t& misses, bool& on) {
    hits = pattern_hits.load(std::memory_order_relaxed);
    misses = pattern_misses.load(std::memory_order_relaxed);
    on = pattern_cache_on();
}

void detile_base_stats(uint64_t& levels, uint64_t& failed, bool& on) {
    levels = base_levels.load(std::memory_order_relaxed);
    failed = base_failed.load(std::memory_order_relaxed);
    on = base_formula_on();
}

void detile_way_stats(uint64_t levels[3], uint64_t bytes[3], uint64_t ns[3], uint64_t modes[32]) {
    for (int i = 0; i < 3; ++i) {
        levels[i] = way_levels[i].load(std::memory_order_relaxed);
        bytes[i] = way_bytes[i].load(std::memory_order_relaxed);
        ns[i] = way_ns[i].load(std::memory_order_relaxed);
    }
    for (int i = 0; i < 32; ++i) modes[i] = slow_modes[i].load(std::memory_order_relaxed);
}

static void detile_fast_impl(const TiledLevel& level, uint32_t width, uint32_t height, uint32_t first_slice,
                             uint32_t slice_count, uint8_t* out);

void detile_fast(const TiledLevel& level, uint32_t width, uint32_t height, uint32_t first_slice, uint32_t slice_count,
                 uint8_t* out) {
    const bool linear = level.tile_mode <= 1 || level.tile_mode == 16;
    const bool pattern = !linear && uniform_micro_tiles(level) &&
                         (level.bpp == 8 || level.bpp == 16 || level.bpp == 32 || level.bpp == 64 || level.bpp == 128);
    const int way = pattern ? 0 : linear ? 1 : 2;
    const auto t0 = std::chrono::steady_clock::now();
    detile_fast_impl(level, width, height, first_slice, slice_count, out);
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
    way_levels[way].fetch_add(1, std::memory_order_relaxed);
    way_bytes[way].fetch_add(uint64_t{width} * height * slice_count * (level.bpp / 8), std::memory_order_relaxed);
    way_ns[way].fetch_add(static_cast<uint64_t>(ns), std::memory_order_relaxed);
    if (way == 2) slow_modes[level.tile_mode & 31].fetch_add(1, std::memory_order_relaxed);
}

static void detile_fast_impl(const TiledLevel& level, uint32_t width, uint32_t height, uint32_t first_slice,
                             uint32_t slice_count, uint8_t* out) {
    if (level.tile_mode > 1 && level.tile_mode != 16 && uniform_micro_tiles(level)) {
        switch (level.bpp) {
        case 8: return detile_uniform<1>(level, width, height, first_slice, slice_count, out);
        case 16: return detile_uniform<2>(level, width, height, first_slice, slice_count, out);
        case 32: return detile_uniform<4>(level, width, height, first_slice, slice_count, out);
        case 64: return detile_uniform<8>(level, width, height, first_slice, slice_count, out);
        case 128: return detile_uniform<16>(level, width, height, first_slice, slice_count, out);
        default: break;
        }
    }
    detile(level, width, height, first_slice, slice_count, out); // linear (a copy per row already), thick, others
}

void detile(const TiledLevel& level, uint32_t width, uint32_t height, uint32_t first_slice, uint32_t slice_count,
            uint8_t* out) {
    for_each_element(level, width, height, first_slice, slice_count, [&](size_t tiled, size_t linear, size_t n) {
        std::memcpy(out + linear, level.data + tiled, n);
    });
    // TTT2_CHECK_TILING=1: compare with an address per element.
    static const bool check = std::getenv("TTT2_CHECK_TILING") != nullptr;
    if (check && uniform_micro_tiles(level)) {
        std::vector<uint8_t> slow(size_t{width} * height * slice_count * (level.bpp / 8));
        for_each_element(
            level, width, height, first_slice, slice_count,
            [&](size_t tiled, size_t linear, size_t n) { std::memcpy(slow.data() + linear, level.data + tiled, n); },
            false);
        const bool same = std::memcmp(slow.data(), out, slow.size()) == 0;
        std::fprintf(stderr, "check: detile %ux%u tile %u bpp %u pitch %u: %s\n", width, height, level.tile_mode,
                     level.bpp, level.pitch, same ? "ok" : "MISMATCH");
    }
}

void tile(const TiledLevel& level, uint32_t width, uint32_t height, uint32_t first_slice, uint32_t slice_count,
          const uint8_t* in) {
    for_each_element(level, width, height, first_slice, slice_count, [&](size_t tiled, size_t linear, size_t n) {
        std::memcpy(level.data + tiled, in + linear, n);
    });
}

TiledLevel memory_level(const gx2::Surface& s, uint32_t level, uint32_t& width, uint32_t& height, uint32_t& bytes) {
    const gx2::SurfaceInfo li = gx2::surface_info(s, level);
    const uint32_t address = level == 0 ? uint32_t{s.image} : s.mipmaps + (level > 1 ? uint32_t{s.mip_level_offset[level - 1]} : 0u);
    const bool swizzled = gx2::is_macro_tiled(li.tile_mode) && level < ((s.swizzle >> 16) & 0xFF);
    const uint32_t block = latte::fmt::is_compressed(s.format & 0x3F) ? 4 : 1;
    width = (std::max(1u, s.width >> level) + block - 1) / block;
    height = (std::max(1u, s.height >> level) + block - 1) / block;
    if (s.dim == gx2::kDim1D || s.dim == gx2::kDim1DArray) height = 1;
    TiledLevel t{};
    t.data = guest_pointer(address);
    t.base256b = (address ^ (swizzled ? s.swizzle & 0xFFFF : 0)) >> 8;
    t.tile_mode = li.tile_mode;
    t.bpp = li.bpp;
    t.pitch = li.pitch;
    t.height = li.height;
    t.slices = std::max(li.depth, 1u);
    t.samples = 1;
    t.depth = (s.use & gx2::surface_use::kDepthBuffer) != 0;
    bytes = static_cast<uint32_t>(li.size);
    return t;
}

namespace {

// G159 (C1): see tiling.h.
std::atomic<bool> g_fast_copy{false};
std::atomic<uint64_t> copy_calls[2], copy_bytes[2], copy_ns[2], copy_fallbacks, copy_check_same, copy_check_diff;
std::atomic<uint64_t> copy_kinds[3][3];

// [dev] TTT2_NX_COPYSURF_CHECK=N: one call in N (1: all) done both ways and compared; those calls are left out of the
// times, so a run can measure and check at once.
uint32_t copy_check_every() {
    static const uint32_t every = [] {
        const char* v = std::getenv("TTT2_NX_COPYSURF_CHECK");
        const long n = v != nullptr ? std::strtol(v, nullptr, 10) : 0;
        return n > 0 ? static_cast<uint32_t>(n) : 0u;
    }();
    return every;
}
std::atomic<uint32_t> copy_seq{0};

bool is_linear(const TiledLevel& l) { return l.tile_mode <= 1 || l.tile_mode == 16; }

int level_kind(const TiledLevel& l) { return is_linear(l) ? 0 : uniform_micro_tiles(l) ? 1 : 2; }

// The old way: element by element through a temporary buffer (detile() and tile()).
void copy_elements(const TiledLevel& a, uint32_t src_slice, const TiledLevel& b, uint32_t dst_slice, uint32_t w,
                   uint32_t h) {
    std::vector<uint8_t> elements(size_t{w} * h * (a.bpp / 8));
    detile(a, w, h, src_slice, 1, elements.data());
    tile(b, w, h, dst_slice, 1, elements.data());
}

// The new way; false (nothing written) where it does not apply: then the old way does the copy.
bool copy_rows(const TiledLevel& a, uint32_t src_slice, uint32_t sbytes, const TiledLevel& b, uint32_t dst_slice,
               uint32_t dbytes, uint32_t w, uint32_t h) {
    const size_t n = a.bpp / 8;
    if (n != 1 && n != 2 && n != 4 && n != 8 && n != 16) return false;
    const int ka = level_kind(a), kb = level_kind(b);
    if (ka == 2 || kb == 2) return false;
    // The old way reads the whole source before writing: with the two surfaces overlapping, keep it.
    if (a.data < b.data + dbytes && b.data < a.data + sbytes) return false;
    const size_t a_row = size_t{a.pitch} * n, b_row = size_t{b.pitch} * n;
    uint8_t* const a_lin = a.data + src_slice * a_row * a.height; // (as for_each_element(): pitch x height slices)
    uint8_t* const b_lin = b.data + dst_slice * b_row * b.height;
    if (ka == 0 && kb == 0) {
        for (uint32_t y = 0; y < h; ++y) std::memcpy(b_lin + y * b_row, a_lin + y * a_row, w * n);
    } else if (ka == 0) {
        uniform_slice_any<true>(n, b, w, h, dst_slice, a_lin, a_row);
    } else if (kb == 0) {
        uniform_slice_any<false>(n, a, w, h, src_slice, b_lin, b_row);
    } else {
        thread_local std::vector<uint8_t> elements;
        elements.resize(size_t{w} * h * n);
        uniform_slice_any<false>(n, a, w, h, src_slice, elements.data(), w * n);
        uniform_slice_any<true>(n, b, w, h, dst_slice, elements.data(), w * n);
    }
    return true;
}

} // namespace

void set_fast_surface_copy(bool on) { g_fast_copy.store(on, std::memory_order_relaxed); }

void copy_surface_stats(CopySurfaceStats& out) {
    for (int i = 0; i < 2; ++i) {
        out.calls[i] = copy_calls[i].load(std::memory_order_relaxed);
        out.bytes[i] = copy_bytes[i].load(std::memory_order_relaxed);
        out.ns[i] = copy_ns[i].load(std::memory_order_relaxed);
    }
    out.fallbacks = copy_fallbacks.load(std::memory_order_relaxed);
    out.check_same = copy_check_same.load(std::memory_order_relaxed);
    out.check_diff = copy_check_diff.load(std::memory_order_relaxed);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) out.kinds[i][j] = copy_kinds[i][j].load(std::memory_order_relaxed);
    }
}

bool copy_surface_memory(const gx2::Surface& src, uint32_t src_level, uint32_t src_slice, const gx2::Surface& dst,
                         uint32_t dst_level, uint32_t dst_slice, uint32_t& written_address, uint32_t& written_size) {
    uint32_t sw, sh, sbytes, dw, dh, dbytes;
    const TiledLevel a = memory_level(src, src_level, sw, sh, sbytes);
    const TiledLevel b = memory_level(dst, dst_level, dw, dh, dbytes);
    const uint32_t from = static_cast<uint32_t>(a.data - guest_pointer(0));
    const uint32_t to = static_cast<uint32_t>(b.data - guest_pointer(0));
    if (a.bpp != b.bpp || !guest_memory_committed(from, sbytes) || !guest_memory_committed(to, dbytes)) return false;
    const uint32_t w = std::min(sw, dw), h = std::min(sh, dh);
    const auto t0 = std::chrono::steady_clock::now();
    copy_kinds[level_kind(a)][level_kind(b)].fetch_add(1, std::memory_order_relaxed);
    int way = 0;
    bool checked = false;
    if (g_fast_copy.load(std::memory_order_relaxed)) {
        const uint32_t every = copy_check_every();
        checked = every != 0 && copy_seq.fetch_add(1, std::memory_order_relaxed) % every == 0;
        if (!checked) {
            way = copy_rows(a, src_slice, sbytes, b, dst_slice, dbytes, w, h) ? 1 : 0;
        } else {
            // C1 check: the new way, its result kept, the destination put back, the old way, then compared.
            std::vector<uint8_t> before(b.data, b.data + dbytes);
            if (copy_rows(a, src_slice, sbytes, b, dst_slice, dbytes, w, h)) {
                way = 1;
                std::vector<uint8_t> fast(b.data, b.data + dbytes);
                std::memcpy(b.data, before.data(), dbytes);
                copy_elements(a, src_slice, b, dst_slice, w, h);
                const bool same = std::memcmp(fast.data(), b.data, dbytes) == 0;
                (same ? copy_check_same : copy_check_diff).fetch_add(1, std::memory_order_relaxed);
                if (!same && copy_check_diff.load(std::memory_order_relaxed) <= 8) {
                    std::fprintf(stderr,
                                 "ttt2: copy surface check (C1): DIFFERENT %ux%u bpp %u tile %u pitch %u -> tile %u pitch %u "
                                 "(slices %u -> %u); the old way's bytes kept\n",
                                 w, h, a.bpp, a.tile_mode, a.pitch, b.tile_mode, b.pitch, src_slice, dst_slice);
                }
            }
        }
        if (way == 0) copy_fallbacks.fetch_add(1, std::memory_order_relaxed);
    }
    if (way == 0) copy_elements(a, src_slice, b, dst_slice, w, h);
    written_address = to;
    written_size = dbytes;
    if (checked) return true; // (both ways ran: not in the times)
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
    copy_calls[way].fetch_add(1, std::memory_order_relaxed);
    copy_bytes[way].fetch_add(uint64_t{w} * h * (a.bpp / 8), std::memory_order_relaxed);
    copy_ns[way].fetch_add(static_cast<uint64_t>(ns), std::memory_order_relaxed);
    return true;
}

} // namespace cafe::gpu
