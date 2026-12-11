#pragma once

// nx (G172, B1 + A2): the files the deko3d renderer and cafe-shader's `build` share.
//
// shadercache.bin (S2-T): "TTT2SC01", the uint64 tag (FNV-1a of "<translator_build_tag()>|v<kPersistVersion>|<ubo|ssbo>"),
// then PersistEntry records: a translation remembered (its reduced key -> its module in shaders.dkc and what the renderer
// reads of the translation). The console appends what it translates; cafe-shader build writes it whole from records.
//
// shaderrec/ (B1): what the console saw, so the user's PC can build shaders.dkc and shadercache.bin from the user's own
// game (nothing derived from the game is distributed): p_<hash>.bin, a shader program's bytes as the renderer reads them
// (hash: FNV-1a of those bytes), and draws.bin, "TTT2RC01" + RecordHeader, then DrawRecord entries appended.

#include "latte/translate.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>

namespace cafe::latte::cache {

constexpr uint32_t kPersistVersion = 2; // bump when masked_environment_key() or PersistEntry change (2: G177, no stale VS out ids)

struct PersistEntry {
    uint64_t mkey, pair, glsl;
    uint32_t texture_mask, shadow_mask, constant_bank_mask, buffer_mask;
    uint32_t constant_bank_extent[16], vb_extent[16];
    uint8_t uses_registers, stream_out_complete, ubo, pad[5];
};
static_assert(sizeof(PersistEntry) == 176);

inline uint64_t fnv1a(const void* data, size_t size, uint64_t h = 0xCBF29CE484222325ull) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < size; ++i) h = (h ^ p[i]) * 0x100000001B3ull;
    return h;
}

inline uint64_t persist_tag(const char* translator_tag, bool ubo) {
    char tag[96];
    std::snprintf(tag, sizeof tag, "%s|v%u|%s", translator_tag, kPersistVersion, ubo ? "ubo" : "ssbo");
    return fnv1a(tag, std::strlen(tag));
}

// The translation's metadata as the renderer keeps it.
inline PersistEntry persist_entry(uint64_t mkey, uint64_t pair, uint64_t glsl, const TranslatedShader& i, bool ubo) {
    PersistEntry e{};
    e.mkey = mkey;
    e.pair = pair;
    e.glsl = glsl;
    e.texture_mask = i.texture_mask;
    e.shadow_mask = i.shadow_mask;
    e.constant_bank_mask = i.constant_bank_mask;
    e.buffer_mask = i.buffer_mask;
    std::memcpy(e.constant_bank_extent, i.constant_bank_extent, sizeof e.constant_bank_extent);
    std::memcpy(e.vb_extent, i.vb_extent, sizeof e.vb_extent);
    e.uses_registers = i.uses_registers;
    e.stream_out_complete = i.stream_out_complete;
    e.ubo = ubo;
    return e;
}

// ShaderEnvironment is stored as its bytes: only 1-, 2- and 4-byte members, the same layout with GCC on aarch64 (the
// console) and x86_64 (the PC, in Docker). The header records both sizes; a reader rejects another layout.
static_assert(std::is_trivially_copyable_v<ShaderEnvironment>);
constexpr uint32_t kRecordVersion = 2; // 2 (G177): vs_out_semantic cut to VS_EXPORT_COUNT + 1

struct RecordHeader {
    char magic[8]; // "TTT2RC01"
    uint32_t version, env_size, record_size, pad;
};

struct DrawRecord {
    uint8_t stage; // Stage
    uint8_t pad[3];
    uint32_t program_size, fetch_size; // bytes; fetch 0 when none
    uint32_t texture_mask;             // the translation's (the PC translates again and checks it)
    uint64_t program_hash, fetch_hash; // FNV-1a of the bytes (p_<hash>.bin)
    ShaderEnvironment env;
};

} // namespace cafe::latte::cache
