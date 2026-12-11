// ShaderEnvironment from the register file: what the context registers,
// resources and SQ_CONFIG say about how a draw's shaders link and run.

#include "latte/translate.h"

#include "gpu/latte.h"

#include <algorithm>
#include <cstring>

namespace cafe::latte {

void build_environment(const uint32_t* regs, Stage stage, ShaderEnvironment& env) {
    const auto r = [&](uint32_t address) { return regs[address >> 2]; };
    env.stage = stage;
    env.uniform_registers = (r(reg::SQ_CONFIG) >> 2) & 1; // DX9_CONSTS
    env.num_gprs = static_cast<uint8_t>(r(stage == Stage::kVertex ? reg::SQ_PGM_RESOURCES_VS : reg::SQ_PGM_RESOURCES_PS));

    const uint32_t texture_base = stage == Stage::kVertex ? resource::kVsTexture : resource::kPsTexture;
    for (uint32_t slot = 0; slot < 18; ++slot) {
        const uint32_t base = kResourceBase + (texture_base + slot) * resource::kWords * 4;
        ShaderEnvironment::Texture& t = env.textures[slot];
        if ((r(base + 24) >> 30) != (resource::kTypeValidTexture >> 30)) {
            t.dim = 1;
            t.kind = TextureKind::kFloat;
            continue; // unbound: 2D float
        }
        t.dim = static_cast<uint8_t>(r(base) & 7);
        const uint32_t word4 = r(base + 16);
        if (((word4 >> 8) & 3) == 1) { // NUM_FORMAT_ALL: integer
            t.kind = (word4 & 3) == 1 ? TextureKind::kSint : TextureKind::kUint;
        } else {
            t.kind = TextureKind::kFloat;
        }
    }

    // SPI_VS_OUT_ID_0..7 pack 32 semantic bytes in little-endian order.
    std::memcpy(env.vs_out_semantic, &regs[reg::SPI_VS_OUT_ID_0 >> 2], 32);
    // G177: only SPI_VS_OUT_CONFIG.VS_EXPORT_COUNT + 1 of them are the vertex shader's; GX2SetVertexShader writes just the
    // shader's own SPI_VS_OUT_ID registers, so the rest hold an earlier shader's ids. The hardware ignores them (a pixel
    // shader input that matched one got 0 here instead of its default value) and they split one translation into many
    // S2-T keys (g172-2b: 348 of 931).
    const uint32_t exports = ((r(reg::SPI_VS_OUT_CONFIG) >> 1) & 0x1F) + 1;
    for (uint32_t p = exports; p < 32; ++p) env.vs_out_semantic[p] = 0xFF;

    const uint32_t in0 = r(reg::SPI_PS_IN_CONTROL_0);
    env.ps_input_count = static_cast<uint8_t>(std::min<uint32_t>(in0 & 0x3F, 32));
    env.ps_position_input = ((in0 >> 8) & 1) ? static_cast<int8_t>((in0 >> 10) & 0x1F) : -1;
    for (int k = 0; k < env.ps_input_count; ++k) {
        const uint32_t c = r(reg::SPI_PS_INPUT_CNTL_0 + k * 4);
        ShaderEnvironment::PsInput& in = env.ps_inputs[k];
        in.semantic = static_cast<uint8_t>(c);
        in.default_value = static_cast<uint8_t>((c >> 8) & 3);
        in.flat = (c >> 10) & 1;
        in.centroid = (c >> 11) & 1;
        in.linear = (c >> 12) & 1;
        in.point_sprite = (c >> 17) & 1;
    }

    // Both VS and PS translation inspect env_.stream_out_mask (gstore/m2o declarations in translate.cpp),
    // so stream-out state must be populated regardless of stage to match shaders.dkc keys.
    if (r(reg::VGT_STRMOUT_EN) & 1) {
        env.stream_out_mask = static_cast<uint8_t>(r(reg::VGT_STRMOUT_BUFFER_EN) & 0xF);
        for (int i = 0; i < 4; ++i) {
            env.stream_out_stride[i] = static_cast<uint16_t>(r(reg::VGT_STRMOUT_VTX_STRIDE_0 + i * 16) * 4);
        }
    } else {
        env.stream_out_mask = 0;
        std::memset(env.stream_out_stride, 0, sizeof env.stream_out_stride);
    }

    if (stage == Stage::kVertex) {
        // SQ_VTX_SEMANTIC_CLEAR marks the entries the vertex shader does not use.
        const uint32_t cleared = r(reg::SQ_VTX_SEMANTIC_CLEAR);
        for (int n = 0; n < 32; ++n) {
            env.vtx_semantic[n] = (cleared >> n) & 1 ? 0xFF : static_cast<uint8_t>(r(reg::SQ_VTX_SEMANTIC_0 + n * 4));
        }
        env.clip_space_dx = (r(reg::PA_CL_CLIP_CNTL) >> 19) & 1;
        env.point_size_export = (r(reg::PA_CL_VS_OUT_CNTL) >> 24) & 1;
    } else {
        const uint32_t in1 = r(reg::SPI_PS_IN_CONTROL_0 + 4);
        env.ps_param_gen_gpr = ((in0 >> 15) & 0xF) ? static_cast<int8_t>((in0 >> 19) & 0x7F) : -1;
        const uint32_t interp = r(reg::SPI_INTERP_CONTROL_0);
        for (int i = 0; i < 4; ++i) env.point_sprite_override[i] = static_cast<uint8_t>((interp >> (2 + 3 * i)) & 7);
        env.point_sprite_top_1 = (interp >> 14) & 1;
        env.ps_front_face = (in1 >> 8) & 1;
        env.ps_front_face_chan = static_cast<uint8_t>((in1 >> 9) & 3);
        env.ps_front_face_all_bits = (in1 >> 11) & 1;
        env.ps_front_face_gpr = static_cast<uint8_t>((in1 >> 12) & 0x1F);

        env.cb_shader_mask = r(reg::CB_SHADER_MASK);
        env.multiwrite = (r(reg::CB_COLOR_CONTROL) >> 1) & 1;
        for (int t = 0; t < 8; ++t) {
            switch ((r(reg::CB_COLOR0_INFO + t * 4) >> 12) & 7) { // NUMBER_TYPE
            case 4: env.color_kind[t] = TextureKind::kUint; break;
            case 5: env.color_kind[t] = TextureKind::kSint; break;
            default: env.color_kind[t] = TextureKind::kFloat; break;
            }
        }
        const uint32_t alpha = r(reg::SX_ALPHA_TEST_CONTROL);
        env.alpha_func = (alpha >> 3) & 1 ? static_cast<uint8_t>(alpha & 7) : 7;
        env.fighter_look = 0;
    }
}

namespace {

struct Hasher {
    uint64_t h = 0x9E3779B97F4A7C15ull;
    inline void add(uint64_t v) {
        h = (h ^ (v * 0xBF58476D1CE4E5B9ull)) * 0x94D049BB133111EBull;
        h ^= h >> 29;
    }
    inline void add_bytes32(const void* p) {
        uint64_t w[4];
        std::memcpy(w, p, 32);
        add(w[0]);
        add(w[1]);
        add(w[2]);
        add(w[3]);
    }
};

} // namespace

uint64_t environment_key(const ShaderEnvironment& env) {
    Hasher h;
    h.add(static_cast<uint64_t>(env.stage) | (uint64_t{env.uniform_registers} << 8) |
          (uint64_t{env.ps_input_count} << 16) | (uint64_t{static_cast<uint8_t>(env.ps_position_input)} << 24));
    // 18 textures * 2 bytes = 36 bytes (packed as 4x u64 + 1x u32)
    static_assert(sizeof(env.textures) == 36);
    h.add_bytes32(env.textures);
    uint32_t tail = 0;
    std::memcpy(&tail, reinterpret_cast<const uint8_t*>(env.textures) + 32, 4);
    h.add(tail);
    // The linkage between the stages matters to both.
    h.add_bytes32(env.vs_out_semantic);
    for (int k = 0; k < env.ps_input_count; ++k) {
        const auto& in = env.ps_inputs[k];
        h.add(in.semantic | (uint32_t{in.default_value} << 8) | (uint32_t{in.flat} << 16) |
              (uint32_t{in.linear} << 17) | (uint32_t{in.centroid} << 18) | (uint32_t{in.point_sprite} << 19));
    }
    if (env.stage == Stage::kVertex) {
        h.add_bytes32(env.vtx_semantic);
        uint64_t strides = 0;
        std::memcpy(&strides, env.stream_out_stride, 8);
        h.add(uint64_t{env.clip_space_dx} | (uint64_t{env.point_size_export} << 1) |
              (uint64_t{env.stream_out_mask} << 2));
        h.add(strides);
    } else {
        uint64_t ps_meta = uint64_t{env.ps_front_face} | (uint64_t{env.ps_front_face_all_bits} << 1) |
                           (uint64_t{env.ps_front_face_gpr} << 2) | (uint64_t{env.ps_front_face_chan} << 10) |
                           (uint64_t{static_cast<uint8_t>(env.ps_param_gen_gpr)} << 16) |
                           (uint64_t{env.point_sprite_top_1} << 24) |
                           (uint64_t{env.point_sprite_override[0]} << 25) |
                           (uint64_t{env.point_sprite_override[1]} << 28) |
                           (uint64_t{env.point_sprite_override[2]} << 31) |
                           (uint64_t{env.point_sprite_override[3]} << 34) |
                           (uint64_t{env.multiwrite} << 40) | (uint64_t{env.alpha_func} << 44) |
                           (uint64_t{env.fighter_look} << 52) | (uint64_t{env.stream_out_mask} << 56);
        h.add(ps_meta);
        uint64_t ck = 0;
        std::memcpy(&ck, env.color_kind, 8);
        h.add((uint64_t{env.cb_shader_mask} << 32) ^ ck);
    }
    return h.h;
}

namespace {
uint64_t fnv1a(const void* data, size_t size) {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = 0xCBF29CE484222325ull;
    for (size_t i = 0; i < size; ++i) h = (h ^ p[i]) * 0x100000001B3ull;
    return h;
}
} // namespace

uint64_t masked_environment_key(uint64_t pair, const ShaderEnvironment& env, uint32_t texture_mask) {
    ShaderEnvironment m = env;
    for (uint32_t slot = 0; slot < 18; ++slot)
        if (!(texture_mask & (1u << slot))) m.textures[slot] = ShaderEnvironment::Texture{};
    // The translation reads vs_out_semantic only as which pixel shader inputs (k < ps_input_count, not the position
    // one) take parameter export p (the vertex shader) and whether input k is exported at all (both): that instead.
    uint32_t links[33] = {};
    for (int p = 0; p < 32; ++p) {
        const uint8_t s = env.vs_out_semantic[p];
        if (s == 0xFF) continue;
        for (int k = 0; k < env.ps_input_count && k < 32; ++k)
            if (k != env.ps_position_input && env.ps_inputs[k].semantic == s) links[p] |= 1u << k;
        links[32] |= links[p];
    }
    if (env.stage != Stage::kVertex) std::memset(links, 0, 32 * sizeof(uint32_t));
    std::memset(m.vs_out_semantic, 0xFF, sizeof m.vs_out_semantic);
    // G177: the inputs' semantic ids reach the translation only through those links (the same matching), so the ids
    // themselves stay out of the key (g172-2b: pixel shaders whose partner's ids differed, same GLSL).
    for (auto& in : m.ps_inputs) in.semantic = 0;
    const uint64_t k[3] = {pair, environment_key(m), fnv1a(links, sizeof(links))};
    return fnv1a(k, sizeof(k));
}

} // namespace cafe::latte
