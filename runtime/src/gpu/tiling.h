#pragma once

// Latte surface tiling: the element layouts of linear, micro-tiled and
// macro-tiled surfaces, through AMD's address library.

#include "gx2/types.h"

#include <cstdint>

namespace cafe::gpu {

struct TiledLevel {
    uint8_t* data;        // the level's first byte (host pointer to guest memory)
    uint32_t base256b;    // the level's address register value (address >> 8), swizzle included
    uint32_t tile_mode;   // tile mode of this level (AddrTileMode)
    uint32_t bpp;         // bits per element
    uint32_t pitch;       // in elements
    uint32_t height;      // aligned height in elements
    uint32_t slices;      // slices the level holds
    uint32_t samples;
    bool depth;           // depth buffer tiling
};

// Copies elements [0, width) x [0, height) of slices [first, first + count)
// of `level` to `out`, rows of `width` elements, slice after slice.
void detile(const TiledLevel& level, uint32_t width, uint32_t height, uint32_t first_slice, uint32_t slice_count,
            uint8_t* out);
// nx (S2-U): the same bytes as detile(), faster for the thin micro-tiled modes (fixed element size).
void detile_fast(const TiledLevel& level, uint32_t width, uint32_t height, uint32_t first_slice, uint32_t slice_count,
                 uint8_t* out);
// nx (S2-Y): micro tile patterns of detile_fast() taken from its cache / computed, and whether the cache is on.
void detile_pattern_stats(uint64_t& hits, uint64_t& misses, bool& on);
// nx (S2-Z): detile_fast() levels whose micro tile addresses were computed without the address library, levels whose
// check against it failed (the library was used for them), and whether that is on.
void detile_base_stats(uint64_t& levels, uint64_t& failed, bool& on);
// nx (S2-Y): detile_fast() levels, bytes and nanoseconds by way (0 micro tile pattern, 1 linear rows, 2 an address
// per element), and how many levels of each tile mode took the last way.
void detile_way_stats(uint64_t levels[3], uint64_t bytes[3], uint64_t ns[3], uint64_t modes[32]);
// The inverse: writes `in` (laid out as detile() produces it) into `level`.
void tile(const TiledLevel& level, uint32_t width, uint32_t height, uint32_t first_slice, uint32_t slice_count,
          const uint8_t* in);

// Level `level` of a GX2 surface in guest memory; `width` and `height` get
// its size in elements and `bytes` the level's size.
TiledLevel memory_level(const gx2::Surface& s, uint32_t level, uint32_t& width, uint32_t& height, uint32_t& bytes);

// GX2CopySurface done by the CPU, retiling; false if the surfaces are not
// compatible (element size) or not in committed memory. `written` gets the
// destination range.
bool copy_surface_memory(const gx2::Surface& src, uint32_t src_level, uint32_t src_slice, const gx2::Surface& dst,
                         uint32_t dst_level, uint32_t dst_slice, uint32_t& written_address, uint32_t& written_size);

// nx (G159, C1): copy_surface_memory() by micro tile rows (the texture path's pattern and address formula), straight
// between a linear and a tiled surface, instead of an address library call per micro tile and a memcpy call per
// element through a temporary buffer. Off by default; the Switch renderer sets it every frame from the debug menu
// (TTT2_NX_FAST_COPYSURF). [dev] TTT2_NX_COPYSURF_CHECK=N: one call in N both ways, the destinations compared (not timed).
void set_fast_surface_copy(bool on);
// Calls, bytes and nanoseconds by way (0 element by element, 1 by micro tile rows); fast calls that went the old way
// (overlap, a tile mode or element size it does not cover); checks equal / different; calls by source and
// destination kind (0 linear, 1 thin micro-tiled, 2 other).
struct CopySurfaceStats {
    uint64_t calls[2], bytes[2], ns[2], fallbacks, check_same, check_diff, kinds[3][3];
};
void copy_surface_stats(CopySurfaceStats& out);

} // namespace cafe::gpu
