// nx F2.2c: see formats.h.

#include "gpu/deko3d/formats.h"

#include "gpu/latte.h"
#include "gx2/types.h"

namespace cafe::gpu::dk {
namespace {

using namespace latte;
namespace sf = gx2::surface_format;

// Per numeric type: unorm, uint, snorm, sint, srgb (None: that type does not exist for the format).
DkImageFormat by_type(uint32_t type, DkImageFormat unorm, DkImageFormat uint, DkImageFormat snorm, DkImageFormat sint,
                      DkImageFormat srgb) {
    switch (type) {
    case sf::kTypeUint: return uint;
    case sf::kTypeSnorm: return snorm;
    case sf::kTypeSint: return sint;
    case sf::kTypeSrgb: return srgb != DkImageFormat_None ? srgb : unorm;
    default: return unorm;
    }
}

} // namespace

Format color_format(uint32_t gx2_format) {
    Format f;
    const uint32_t hw = gx2_format & 0x3F;
    const uint32_t type = (gx2_format >> 8) & 0xF;
    const bool is_float = type == sf::kTypeFloat;
    switch (hw) {
    case fmt::k8:
        f.format = by_type(type, DkImageFormat_R8_Unorm, DkImageFormat_R8_Uint, DkImageFormat_R8_Snorm, DkImageFormat_R8_Sint,
                           DkImageFormat_None);
        f.bytes = 1;
        break;
    case fmt::k16:
    case fmt::k16Float:
        f.format = (is_float || hw == fmt::k16Float)
                       ? DkImageFormat_R16_Float
                       : by_type(type, DkImageFormat_R16_Unorm, DkImageFormat_R16_Uint, DkImageFormat_R16_Snorm,
                                 DkImageFormat_R16_Sint, DkImageFormat_None);
        f.bytes = 2;
        break;
    case fmt::k8_8:
        f.format = by_type(type, DkImageFormat_RG8_Unorm, DkImageFormat_RG8_Uint, DkImageFormat_RG8_Snorm, DkImageFormat_RG8_Sint,
                           DkImageFormat_None);
        f.bytes = 2;
        break;
    case fmt::k32:
    case fmt::k32Float:
        f.format = (is_float || hw == fmt::k32Float) ? DkImageFormat_R32_Float
                   : type == sf::kTypeSint           ? DkImageFormat_R32_Sint
                                                     : DkImageFormat_R32_Uint;
        f.bytes = 4;
        break;
    case fmt::k16_16:
    case fmt::k16_16Float:
        f.format = (is_float || hw == fmt::k16_16Float)
                       ? DkImageFormat_RG16_Float
                       : by_type(type, DkImageFormat_RG16_Unorm, DkImageFormat_RG16_Uint, DkImageFormat_RG16_Snorm,
                                 DkImageFormat_RG16_Sint, DkImageFormat_None);
        f.bytes = 4;
        break;
    case fmt::k10_11_11Float: // R11_G11_B10: R in bits 0-10, the usual packing of an R11G11B10 float format
    case fmt::k10_11_11:
        f.format = DkImageFormat_RG11B10_Float;
        f.bytes = 4;
        break;
    case fmt::k2_10_10_10: // R10_G10_B10_A2: R in bits 0-9
        f.format = type == sf::kTypeUint ? DkImageFormat_RGB10A2_Uint : DkImageFormat_RGB10A2_Unorm;
        f.bytes = 4;
        break;
    case fmt::k8_8_8_8:
        f.format = by_type(type, DkImageFormat_RGBA8_Unorm, DkImageFormat_RGBA8_Uint, DkImageFormat_RGBA8_Snorm,
                           DkImageFormat_RGBA8_Sint, DkImageFormat_RGBA8_Unorm_sRGB);
        f.bytes = 4;
        break;
    case fmt::k32_32:
    case fmt::k32_32Float:
        f.format = (is_float || hw == fmt::k32_32Float) ? DkImageFormat_RG32_Float
                   : type == sf::kTypeSint              ? DkImageFormat_RG32_Sint
                                                        : DkImageFormat_RG32_Uint;
        f.bytes = 8;
        break;
    case fmt::k16_16_16_16:
    case fmt::k16_16_16_16Float:
        f.format = (is_float || hw == fmt::k16_16_16_16Float)
                       ? DkImageFormat_RGBA16_Float
                       : by_type(type, DkImageFormat_RGBA16_Unorm, DkImageFormat_RGBA16_Uint, DkImageFormat_RGBA16_Snorm,
                                 DkImageFormat_RGBA16_Sint, DkImageFormat_None);
        f.bytes = 8;
        break;
    case fmt::k32_32_32_32:
    case fmt::k32_32_32_32Float:
        f.format = (is_float || hw == fmt::k32_32_32_32Float) ? DkImageFormat_RGBA32_Float
                   : type == sf::kTypeSint                    ? DkImageFormat_RGBA32_Sint
                                                              : DkImageFormat_RGBA32_Uint;
        f.bytes = 16;
        break;
    default: break;
    }
    return f;
}

Format depth_format(uint32_t gx2_format) {
    Format f;
    switch (gx2_format) {
    case sf::kUnormR16:
        f.format = DkImageFormat_Z16;
        f.bytes = 2;
        f.depth = true;
        break;
    case sf::kUnormR24X8: // float, as the PC renderer does (a sampled depth buffer is copied as R32 float)
    case sf::kFloatD24S8:
    case sf::kFloatX8X24:
        f.format = DkImageFormat_ZF32_X24S8;
        f.bytes = gx2_format == sf::kFloatX8X24 ? 8 : 4;
        f.depth = f.stencil = true;
        break;
    case sf::kFloatR32:
        f.format = DkImageFormat_ZF32;
        f.bytes = 4;
        f.depth = true;
        break;
    default: break;
    }
    return f;
}

Format texture_format(uint32_t gx2_format) {
    const uint32_t hw = gx2_format & 0x3F;
    const uint32_t type = (gx2_format >> 8) & 0xF;
    const bool srgb = type == sf::kTypeSrgb, snorm = type == sf::kTypeSnorm;
    Format f;
    const auto block = [&](DkImageFormat format, uint32_t bytes) {
        f.format = format;
        f.bytes = bytes;
        f.compressed = true;
    };
    switch (hw) {
    case fmt::kBc1: block(srgb ? DkImageFormat_RGBA_BC1_sRGB : DkImageFormat_RGBA_BC1, 8); break;
    case fmt::kBc2: block(srgb ? DkImageFormat_RGBA_BC2_sRGB : DkImageFormat_RGBA_BC2, 16); break;
    case fmt::kBc3: block(srgb ? DkImageFormat_RGBA_BC3_sRGB : DkImageFormat_RGBA_BC3, 16); break;
    case fmt::kBc4: block(snorm ? DkImageFormat_R_BC4_Snorm : DkImageFormat_R_BC4_Unorm, 8); break;
    case fmt::kBc5: block(snorm ? DkImageFormat_RG_BC5_Snorm : DkImageFormat_RG_BC5_Unorm, 16); break;
    case fmt::k8_24: // depth data: 24-bit unorm in the low bits, converted to float when loaded
    case fmt::k8_24Float:
        f.format = DkImageFormat_R32_Float;
        f.bytes = 4;
        break;
    case fmt::kX24_8_32Float:
        f.format = DkImageFormat_RG32_Float;
        f.bytes = 8;
        break;
    default: f = color_format(gx2_format); break;
    }
    return f;
}

uint32_t texture_surface_format(uint32_t word1, uint32_t word4) {
    const uint32_t hw = word1 >> 26;
    uint32_t type = 0;
    switch (hw) {
    case fmt::k16Float: case fmt::k32Float: case fmt::k16_16Float: case fmt::k10_11_11Float:
    case fmt::k11_11_10Float: case fmt::k32_32Float: case fmt::k16_16_16_16Float: case fmt::k32_32_32_32Float:
    case fmt::k32_32_32Float:
        type = sf::kTypeFloat;
        break;
    default: {
        const bool is_signed = (word4 & 3) == 1;      // FORMAT_COMP_X
        const uint32_t num_format = (word4 >> 8) & 3; // NUM_FORMAT_ALL
        if (num_format == 1) type = is_signed ? sf::kTypeSint : sf::kTypeUint;
        else if ((word4 >> 11) & 1) type = sf::kTypeSrgb; // FORCE_DEGAMMA
        else type = is_signed ? sf::kTypeSnorm : sf::kTypeUnorm;
        break;
    }
    }
    return hw | (type << 8);
}

uint32_t color_buffer_surface_format(uint32_t info) {
    const uint32_t hw = (info >> 2) & 0x3F;
    uint32_t type = 0;
    switch ((info >> 12) & 7) { // NUMBER_TYPE
    case 1: type = sf::kTypeSnorm; break;
    case 4: type = sf::kTypeUint; break;
    case 5: type = sf::kTypeSint; break;
    case 6: type = sf::kTypeSrgb; break;
    case 7: type = sf::kTypeFloat; break;
    default: break;
    }
    return hw | (type << 8);
}

uint32_t depth_buffer_surface_format(uint32_t info) {
    switch (info & 7) { // DB_FORMAT
    case 1: return sf::kUnormR16;
    case 3: return sf::kUnormR24X8;
    case 5: return sf::kFloatD24S8;
    case 6: return sf::kFloatR32;
    case 7: return sf::kFloatX8X24;
    default: return 0;
    }
}

} // namespace cafe::gpu::dk
