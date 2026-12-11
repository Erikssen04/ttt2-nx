#pragma once

// nx F2.2c: Latte/GX2 surface formats as deko3d image formats, for render targets; F2.4: and for textures.
// GX2 surface formats: hardware data format in bits 0-5, numeric type in bits 8-11 (gx2::surface_format).
// Ported from gpu/vulkan/formats.cpp; the packed 16-bit formats (5_6_5, 1_5_5_5, 4_4_4_4, 4_4) are left out
// until their component order in deko3d is checked: as render targets they report "unsupported".

#include <deko3d.h>

#include <cstdint>

namespace cafe::gpu::dk {

struct Format {
    DkImageFormat format = DkImageFormat_None;
    uint32_t bytes = 0;   // per element
    bool depth = false;
    bool stencil = false;
    bool compressed = false; // 4x4 blocks (bytes are per block)
};

Format color_format(uint32_t gx2_format);
Format depth_format(uint32_t gx2_format);
// F2.4: a texture's format (GX2 surface format, as texture_surface_format() gives it): color_format() plus the BC
// formats and depth data read as a texture (the depth in X, as a float; k8_24 is converted when it is loaded).
Format texture_format(uint32_t gx2_format);

// GX2 surface format of a color buffer (CB_COLORn_INFO) and a depth buffer (DB_DEPTH_INFO), as in
// gpu/vulkan/formats.cpp.
uint32_t color_buffer_surface_format(uint32_t cb_color_info);
uint32_t depth_buffer_surface_format(uint32_t db_depth_info);
// GX2 surface format of a texture resource (SQ_TEX_RESOURCE words 1 and 4), as in gpu/vulkan/formats.cpp.
uint32_t texture_surface_format(uint32_t word1, uint32_t word4);

} // namespace cafe::gpu::dk
