// P6 / P6b: Native ARM64 C++/NEON overrides for the hottest pure-math/DSP guest
// functions identified in local/prof/f1.7-free-report.txt:
//   - sub_09185384 (31.25% of thread 1084F6A0): voice resampler + panner + 2-stage filter
//   - sub_09186360 (10.45% of thread 1084F6A0): float SAXPY (dst += alpha * src)
//   - sub_091846D4 ( 7.15% of thread 1084F6A0): strided copy + cascade biquad IIR filter
//   - sub_0918699C ( 2.93% of thread 1084F6A0): matrix gain-accumulate + zero source
// Together these cover 51.78% of thread 1084F6A0.
// Every function here overrides its weak alias in local/gen/shard_*.cpp.

#include "cafe/ppc_ops.h"
#include "host/switch/stats_log.h" // nx: the eval/site 10 s report only with TTT2_NX_STATS=1
#ifdef __SWITCH__
#include "host/switch/debug_menu.h"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

extern "C" void sub_09185384_orig(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);
extern "C" void sub_0913A604_orig(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);
extern "C" void sub_0913B22C_orig(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);
extern "C" void sub_0913C98C_orig(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);
extern "C" void sub_03883DCC(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);
extern "C" void sub_03888864(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);
extern "C" void sub_03887B78(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);

namespace {

inline uint32_t load_be_u32(const uint8_t* p) {
    uint32_t u;
    std::memcpy(&u, p, 4);
    return __builtin_bswap32(u);
}

inline int16_t load_be_i16(const uint8_t* p) {
    uint16_t u;
    std::memcpy(&u, p, 2);
    return static_cast<int16_t>(__builtin_bswap16(u));
}

inline float load_be_f32(const uint8_t* p) {
    uint32_t u = load_be_u32(p);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline void store_be_f32(uint8_t* p, float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u = __builtin_bswap32(u);
    std::memcpy(p, &u, 4);
}

inline void store_be_u32(uint8_t* p, uint32_t u) {
    u = __builtin_bswap32(u);
    std::memcpy(p, &u, 4);
}

inline void store_be_i16(uint8_t* p, int16_t v) {
    uint16_t u = __builtin_bswap16(static_cast<uint16_t>(v));
    std::memcpy(p, &u, 2);
}

} // namespace

// sub_09186360 (10.45% of thread 1084F6A0):
//   r3 = dst (BE float*), r4 = src (BE float*), r5*r6 = count (even, step 2), f1.ps0 = alpha.
//   dst[i] = alpha * src[i] + dst[i]  for i = 0 .. (r5*r6)-1; returns r3 = 0.
PPC_FUNC(sub_09186360) {
    const uint32_t n = ctx.r[5] * ctx.r[6];
    if (n == 0) {
        ctx.r[3] = 0;
        return;
    }
    uint8_t* dst = base + ctx.r[3];
    const uint8_t* src = base + ctx.r[4];
    const float alpha = static_cast<float>(ctx.f[1].ps0);

    uint32_t i = 0;
#if defined(__aarch64__)
    const float32x4_t va = vdupq_n_f32(alpha);
    for (; i + 4 <= n; i += 4) {
        const uint8x16_t s_be = vld1q_u8(src + i * 4);
        const uint8x16_t d_be = vld1q_u8(dst + i * 4);
        const float32x4_t s = vreinterpretq_f32_u8(vrev32q_u8(s_be));
        const float32x4_t d = vreinterpretq_f32_u8(vrev32q_u8(d_be));
        const float32x4_t r = vfmaq_f32(d, va, s);
        vst1q_u8(dst + i * 4, vrev32q_u8(vreinterpretq_u8_f32(r)));
    }
#endif
    for (; i < n; ++i) {
        const float s = load_be_f32(src + i * 4);
        const float d = load_be_f32(dst + i * 4);
        store_be_f32(dst + i * 4, alpha * s + d);
    }

    ctx.r[3] = 0;
}

// sub_0918699C (2.93% of thread 1084F6A0):
//   r3 = dst (BE float*), r4 = src (BE float*), r5 = rows, r6 = cols (even), r7 = gain (BE float[cols]).
//   For each row and col j: dst[row*cols + j] += src[row*cols + j] * gain[j]; src[row*cols + j] = 0.0f.
//   Returns r3 = 0.
PPC_FUNC(sub_0918699C) {
    const uint32_t rows = ctx.r[5];
    const uint32_t cols = ctx.r[6];
    if (rows == 0 || cols == 0) {
        ctx.r[3] = 0;
        return;
    }
    uint8_t* dst = base + ctx.r[3];
    uint8_t* src = base + ctx.r[4];
    const uint8_t* gain_be = base + ctx.r[7];

    // Cache gain row in native endian when small (typical audio channel count <= 16).
    float gain_local[32];
    const bool use_local = cols <= 32;
    if (use_local) {
        for (uint32_t j = 0; j < cols; ++j) gain_local[j] = load_be_f32(gain_be + j * 4);
    }

    const uint32_t row_bytes = cols * 4;
    for (uint32_t r = 0; r < rows; ++r) {
        uint8_t* drow = dst + r * row_bytes;
        uint8_t* srow = src + r * row_bytes;
        uint32_t j = 0;
#if defined(__aarch64__)
        const uint8x16_t zero = vdupq_n_u8(0);
        for (; j + 4 <= cols; j += 4) {
            const float32x4_t s = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(srow + j * 4)));
            const float32x4_t d = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(drow + j * 4)));
            const float32x4_t g = use_local
                                      ? vld1q_f32(gain_local + j)
                                      : vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(gain_be + j * 4)));
            const float32x4_t res = vfmaq_f32(d, s, g);
            vst1q_u8(drow + j * 4, vrev32q_u8(vreinterpretq_u8_f32(res)));
            vst1q_u8(srow + j * 4, zero);
        }
#endif
        for (; j < cols; ++j) {
            const float s = load_be_f32(srow + j * 4);
            const float d = load_be_f32(drow + j * 4);
            const float g = use_local ? gain_local[j] : load_be_f32(gain_be + j * 4);
            store_be_f32(drow + j * 4, d + s * g);
            store_be_f32(srow + j * 4, 0.0f);
        }
    }

    ctx.r[3] = 0;
}

// sub_091846D4 (7.15% of thread 1084F6A0):
//   r3 = z1[sections], r4 = z2[sections], r5 = order (sections = int32(r5) / 2),
//   r6 = coeffs (stride 24 B, starting at +4: a1, a2, b0, b1, b2),
//   r7 = src, r8 = dst, r9 = n (int32), r10 = stride_elems (int32).
//   1) dst[i * stride] = src[i * stride] for i = 0..n-1
//   2) Cascade of Direct Form II biquad sections on dst[i * stride].
//   Returns r3 = 0.
PPC_FUNC(sub_091846D4) {
    const int32_t n = static_cast<int32_t>(ctx.r[9]);
    const int32_t stride_bytes = static_cast<int32_t>(ctx.r[10]) * 4;
    const uint32_t z1_addr = ctx.r[3];
    const uint32_t z2_addr = ctx.r[4];
    const int32_t sections = static_cast<int32_t>(ctx.r[5]) / 2;
    const uint32_t coeffs_addr = ctx.r[6];
    const uint8_t* src = base + ctx.r[7];
    uint8_t* dst = base + ctx.r[8];

    if (n > 0) {
        if (stride_bytes == 4) {
            std::memcpy(dst, src, static_cast<size_t>(n) * 4);
        } else {
            for (int32_t i = 0; i < n; ++i) {
                const ptrdiff_t off = static_cast<ptrdiff_t>(i) * stride_bytes;
                std::memcpy(dst + off, src + off, 4);
            }
        }
    }

    for (int32_t k = 0; k < sections; ++k) {
        const uint8_t* cb = base + coeffs_addr + 4 + static_cast<uint32_t>(k) * 24;
        const float a1 = load_be_f32(cb + 0);
        const float a2 = load_be_f32(cb + 4);
        const float b0 = load_be_f32(cb + 8);
        const float b1 = load_be_f32(cb + 12);
        const float b2 = load_be_f32(cb + 16);
        if (n <= 0) continue;

        uint8_t* z1_ptr = base + z1_addr + static_cast<uint32_t>(k) * 4;
        uint8_t* z2_ptr = base + z2_addr + static_cast<uint32_t>(k) * 4;
        float z1 = load_be_f32(z1_ptr);
        float z2 = load_be_f32(z2_ptr);

        uint8_t* p = dst;
        for (int32_t i = 0; i < n; ++i) {
            const float x = load_be_f32(p);
            const float w = (x - a1 * z1) - a2 * z2;
            const float y = b0 * w + b1 * z1 + b2 * z2;
            store_be_f32(p, y);
            z2 = z1;
            z1 = w;
            p += stride_bytes;
        }

        store_be_f32(z1_ptr, z1);
        store_be_f32(z2_ptr, z2);
    }

    ctx.r[3] = 0;
}

// sub_09185384 (31.25% of thread 1084F6A0 — #1 hot function on that thread):
//   Voice resampler + channel mix-matrix ramp + 2-stage 1-pole filter.
//   r3 = out_buf (BE float[num_samples * out_ch]), r4 = in_ptrs (BE u32[in_ch] -> BE i16*),
//   r5 = num_samples, r6 = in_ch, r7 = out_ch (even, <= 6), r8 = pitch_inc, r9 = pitch_base, r10 = phase.
//   Stack [r1+8..24]: in_gains, mix_matrix, mix_delta, lp_state1, lp_state2.
//   f1..f4: filter coeffs (f1,f2 stage1; f3,f4 stage2); f5 = vol, f6 = vol_delta.
//   Returns final phase in r3 (0 when pitch_inc == pitch_base).
PPC_FUNC(sub_09185384) {
    const uint32_t out_addr = ctx.r[3];
    const uint32_t in_ptrs_addr = ctx.r[4];
    const uint32_t num_samples = ctx.r[5];
    const uint32_t in_ch = ctx.r[6];
    const uint32_t out_ch = ctx.r[7];
    const int32_t pitch_inc = static_cast<int32_t>(ctx.r[8]);
    const int32_t pitch_base = static_cast<int32_t>(ctx.r[9]);
    int32_t phase = static_cast<int32_t>(ctx.r[10]);

    if (out_ch == 0 || out_ch > 6 || (out_ch & 1u) != 0 || in_ch > 8) {
        sub_09185384_orig(ctx, base);
        return;
    }

    const uint32_t sp = ctx.r[1];
    const uint32_t in_gains_addr = load_be_u32(base + sp + 8);
    const uint32_t mix_addr = load_be_u32(base + sp + 12);
    const uint32_t delta_addr = load_be_u32(base + sp + 16);
    const uint32_t st1_addr = load_be_u32(base + sp + 20);
    const uint32_t st2_addr = load_be_u32(base + sp + 24);

    const float f1 = static_cast<float>(ctx.f[1].ps0);
    const float f2 = static_cast<float>(ctx.f[2].ps0);
    const float f3 = static_cast<float>(ctx.f[3].ps0);
    const float f4 = static_cast<float>(ctx.f[4].ps0);
    float vol = static_cast<float>(ctx.f[5].ps0);
    const float vol_delta = static_cast<float>(ctx.f[6].ps0);

    uint8_t* out = base + out_addr;
    if (num_samples == 0) {
        ctx.r[3] = (pitch_inc == pitch_base) ? 0u : static_cast<uint32_t>(phase);
        return;
    }
    if (out_ch == 0) {
        ctx.r[3] = (pitch_inc == pitch_base) ? 0u : static_cast<uint32_t>(phase);
        return;
    }

    float s1[6] = {};
    float s2[6] = {};
    for (uint32_t oc = 0; oc < out_ch; ++oc) {
        s1[oc] = load_be_f32(base + st1_addr + oc * 4);
        s2[oc] = load_be_f32(base + st2_addr + oc * 4);
    }

    const uint8_t* in_pcm[8] = {};
    float in_gain[8] = {};
    float mix[48] = {};
    float delta[48] = {};
    for (uint32_t ic = 0; ic < in_ch; ++ic) {
        in_pcm[ic] = base + load_be_u32(base + in_ptrs_addr + ic * 4);
        in_gain[ic] = load_be_f32(base + in_gains_addr + ic * 4);
        for (uint32_t oc = 0; oc < out_ch; ++oc) {
            const uint32_t idx = ic * out_ch + oc;
            mix[idx] = load_be_f32(base + mix_addr + idx * 4);
            delta[idx] = load_be_f32(base + delta_addr + idx * 4);
        }
    }

    const uint32_t out_stride = out_ch * 4;
    if (pitch_inc == pitch_base) {
        if (in_ch == 1) {
            const uint8_t* pcm0 = in_pcm[0];
            const float g0 = in_gain[0];
            for (uint32_t s = 0; s < num_samples; ++s) {
                vol += vol_delta;
                const int32_t raw = static_cast<int32_t>(load_be_i16(pcm0 + s * 2)) * pitch_base;
                const float val = static_cast<float>(raw) * vol * g0;
                uint8_t* o = out + s * out_stride;
                for (uint32_t oc = 0; oc < out_ch; ++oc) {
                    mix[oc] += delta[oc];
                    const float acc = mix[oc] * val;
                    const float ns1 = acc * f1 - s1[oc] * f2;
                    s1[oc] = ns1;
                    const float ns2 = ns1 * f3 - s2[oc] * f4;
                    s2[oc] = ns2;
                    store_be_f32(o + oc * 4, ns1 - ns2);
                }
            }
        } else {
            for (uint32_t s = 0; s < num_samples; ++s) {
                vol += vol_delta;
                float acc[6] = {};
                for (uint32_t ic = 0; ic < in_ch; ++ic) {
                    const int32_t raw = static_cast<int32_t>(load_be_i16(in_pcm[ic] + s * 2)) * pitch_base;
                    const float val = static_cast<float>(raw) * vol * in_gain[ic];
                    float* m = mix + ic * out_ch;
                    const float* d = delta + ic * out_ch;
                    for (uint32_t oc = 0; oc < out_ch; ++oc) {
                        m[oc] += d[oc];
                        acc[oc] += m[oc] * val;
                    }
                }
                uint8_t* o = out + s * out_stride;
                for (uint32_t oc = 0; oc < out_ch; ++oc) {
                    const float ns1 = acc[oc] * f1 - s1[oc] * f2;
                    s1[oc] = ns1;
                    const float ns2 = ns1 * f3 - s2[oc] * f4;
                    s2[oc] = ns2;
                    store_be_f32(o + oc * 4, ns1 - ns2);
                }
            }
        }
        phase = 0;
    } else {
        uint32_t src_idx = 0;
        if (in_ch == 1) {
            const uint8_t* pcm0 = in_pcm[0];
            const float g0 = in_gain[0];
            for (uint32_t s = 0; s < num_samples; ++s) {
                vol += vol_delta;
                while (phase >= pitch_base) {
                    phase -= pitch_base;
                    ++src_idx;
                }
                const int32_t p0 = static_cast<int32_t>(load_be_i16(pcm0 + src_idx * 2));
                const int32_t p1 = static_cast<int32_t>(load_be_i16(pcm0 + (src_idx + 1) * 2));
                const int32_t interp = p0 * (pitch_base - phase) + p1 * phase;
                const float val = static_cast<float>(interp) * vol * g0;
                uint8_t* o = out + s * out_stride;
                for (uint32_t oc = 0; oc < out_ch; ++oc) {
                    mix[oc] += delta[oc];
                    const float acc = mix[oc] * val;
                    const float ns1 = acc * f1 - s1[oc] * f2;
                    s1[oc] = ns1;
                    const float ns2 = ns1 * f3 - s2[oc] * f4;
                    s2[oc] = ns2;
                    store_be_f32(o + oc * 4, ns1 - ns2);
                }
                phase += pitch_inc;
            }
        } else {
            for (uint32_t s = 0; s < num_samples; ++s) {
                vol += vol_delta;
                while (phase >= pitch_base) {
                    phase -= pitch_base;
                    ++src_idx;
                }
                const int32_t w0 = pitch_base - phase;
                const int32_t w1 = phase;
                float acc[6] = {};
                for (uint32_t ic = 0; ic < in_ch; ++ic) {
                    const int32_t p0 = static_cast<int32_t>(load_be_i16(in_pcm[ic] + src_idx * 2));
                    const int32_t p1 = static_cast<int32_t>(load_be_i16(in_pcm[ic] + (src_idx + 1) * 2));
                    const float val = static_cast<float>(p0 * w0 + p1 * w1) * vol * in_gain[ic];
                    float* m = mix + ic * out_ch;
                    const float* d = delta + ic * out_ch;
                    for (uint32_t oc = 0; oc < out_ch; ++oc) {
                        m[oc] += d[oc];
                        acc[oc] += m[oc] * val;
                    }
                }
                uint8_t* o = out + s * out_stride;
                for (uint32_t oc = 0; oc < out_ch; ++oc) {
                    const float ns1 = acc[oc] * f1 - s1[oc] * f2;
                    s1[oc] = ns1;
                    const float ns2 = ns1 * f3 - s2[oc] * f4;
                    s2[oc] = ns2;
                    store_be_f32(o + oc * 4, ns1 - ns2);
                }
                phase += pitch_inc;
            }
        }
    }

    for (uint32_t ic = 0; ic < in_ch; ++ic) {
        for (uint32_t oc = 0; oc < out_ch; ++oc) {
            const uint32_t idx = ic * out_ch + oc;
            store_be_f32(base + mix_addr + idx * 4, mix[idx]);
        }
    }
    for (uint32_t oc = 0; oc < out_ch; ++oc) {
        store_be_f32(base + st1_addr + oc * 4, s1[oc]);
        store_be_f32(base + st2_addr + oc * 4, s2[oc]);
    }

    ctx.r[3] = static_cast<uint32_t>(phase);
}

// P6c: sub_09176E88 (1.90% of thread 1084F6A0) — GC/Wii U DSP-ADPCM 8-byte block -> 14 BE int16 samples.
//   r3 = src (8 bytes), r4 = dst (BE int16[14]), r5 = hist (BE int16[2]: hist1, hist2), r6 = coefs (BE int16[16][2]).
PPC_FUNC(sub_09176E88) {
    const uint8_t* src = base + ctx.r[3];
    uint8_t* dst = base + ctx.r[4];
    uint8_t* hist = base + ctx.r[5];
    const uint8_t* coefs = base + ctx.r[6];

    const uint8_t header = src[0];
    const int32_t scale = 1 << (header & 0x0Fu);
    const uint32_t pred = (header >> 4) & 0x0Fu;
    const int32_t c0 = static_cast<int32_t>(load_be_i16(coefs + pred * 4 + 0));
    const int32_t c1 = static_cast<int32_t>(load_be_i16(coefs + pred * 4 + 2));

    int32_t h1 = static_cast<int32_t>(load_be_i16(hist + 0));
    int32_t h2 = static_cast<int32_t>(load_be_i16(hist + 2));

    for (uint32_t i = 0; i < 7; ++i) {
        const uint8_t b = src[1 + i];
        int32_t n0 = static_cast<int32_t>(b >> 4);
        int32_t n1 = static_cast<int32_t>(b & 0x0Fu);
        if (n0 >= 8) n0 -= 16;
        if (n1 >= 8) n1 -= 16;

        int32_t s0 = (((n0 * scale) << 11) + h1 * c0 + h2 * c1 + 1024) >> 11;
        s0 = std::clamp(s0, -32768, 32767);
        store_be_i16(dst + i * 4 + 0, static_cast<int16_t>(s0));
        h2 = h1;
        h1 = s0;

        int32_t s1 = (((n1 * scale) << 11) + h1 * c0 + h2 * c1 + 1024) >> 11;
        s1 = std::clamp(s1, -32768, 32767);
        store_be_i16(dst + i * 4 + 2, static_cast<int16_t>(s1));
        h2 = h1;
        h1 = s1;
    }

    store_be_i16(hist + 0, static_cast<int16_t>(h1));
    store_be_i16(hist + 2, static_cast<int16_t>(h2));
}

// P6c: sub_091753CC (6.20-6.61% of thread 1084F6A0) — Criware Freeverb/Schroeder stereo reverb.
//   r3 = state, r4 = in_L, r5 = in_R, r6 = out_L, r7 = out_R, r8 = num_samples, r9 = stride_elems.
PPC_FUNC(sub_091753CC) {
    const uint32_t st_addr = ctx.r[3];
    uint8_t* st = base + st_addr;
    uint32_t in_l_addr = ctx.r[4];
    uint32_t in_r_addr = ctx.r[5];
    uint32_t out_l_addr = ctx.r[6];
    uint32_t out_r_addr = ctx.r[7];
    const int32_t num_samples = static_cast<int32_t>(ctx.r[8]);
    const uint32_t stride_bytes = ctx.r[9] * 4;

    const float c_half = load_be_f32(base + 0x107AF34Cu);
    const float c_zero = load_be_f32(base + 0x107AF328u);
    const float c_one = load_be_f32(base + 0x107AF348u);
    const float c_gain = load_be_f32(base + 0x107AF350u);

    constexpr uint32_t kOffParams = 0x224CCu;
    constexpr uint32_t kOffBufs = 0x18E6Cu;
    constexpr uint32_t kOffPreDelay = 0x18ECCu;

    if (st[45] != 0) {
        const float width = load_be_f32(st + 36);
        const float wet = load_be_f32(st + 12);
        const float w1 = wet * (width * c_half + c_half);
        const float w2 = wet * ((c_one - width) * c_half);
        store_be_f32(st + 16, w1);
        store_be_f32(st + 20, w1);
        store_be_f32(st + 24, w2);
        store_be_f32(st + 28, w2);

        if (st[44] != 0) {
            store_be_f32(st + 0, c_zero);
            const float d1 = c_zero;
            const float d2 = c_one - c_zero;
            store_be_f32(st + kOffParams + 0, d1);
            store_be_f32(st + kOffParams + 4, d1);
            store_be_f32(st + kOffParams + 8, d2);
            store_be_f32(st + kOffParams + 12, d2);
            store_be_f32(st + kOffParams + 16, c_one);
            store_be_f32(st + kOffParams + 20, c_one);
        } else {
            const float damp = load_be_f32(st + 8);
            const float fb = load_be_f32(st + 4);
            store_be_f32(st + 0, c_gain);
            const float d2 = c_one - damp;
            store_be_f32(st + kOffParams + 0, damp);
            store_be_f32(st + kOffParams + 4, damp);
            store_be_f32(st + kOffParams + 8, d2);
            store_be_f32(st + kOffParams + 12, d2);
            store_be_f32(st + kOffParams + 16, fb);
            store_be_f32(st + kOffParams + 20, fb);
        }
        st[45] = 0;
    }

    if (num_samples <= 0) return;

    const float dry = load_be_f32(st + 32);
    const float in_gain = load_be_f32(st + 0);
    const float wet1 = load_be_f32(st + 16);
    const float wet2 = load_be_f32(st + 24);
    const float damp_l = load_be_f32(st + kOffParams + 0);
    const float damp_r = load_be_f32(st + kOffParams + 4);
    const float damp2_l = load_be_f32(st + kOffParams + 8);
    const float damp2_r = load_be_f32(st + kOffParams + 12);
    const float fb_l = load_be_f32(st + kOffParams + 16);
    const float fb_r = load_be_f32(st + kOffParams + 20);

    const int32_t pre_len = static_cast<int32_t>(load_be_u32(st + 72));
    int32_t pre_idx = static_cast<int32_t>(load_be_u32(st + 68));
    uint8_t* pre_buf = st + kOffPreDelay;

    const uint32_t bq_ptr = load_be_u32(st + 64);
    float bq_b0 = 0.0f, bq_b1 = 0.0f, bq_b2 = 0.0f, bq_a1 = 0.0f, bq_a2 = 0.0f;
    float bq_x1 = 0.0f, bq_x2 = 0.0f, bq_y1 = 0.0f, bq_y2 = 0.0f;
    if (bq_ptr != 0) {
        const uint8_t* bq = base + bq_ptr;
        bq_b0 = load_be_f32(bq + 0);
        bq_b1 = load_be_f32(bq + 4);
        bq_b2 = load_be_f32(bq + 8);
        bq_a1 = load_be_f32(bq + 12);
        bq_a2 = load_be_f32(bq + 16);
        bq_x1 = load_be_f32(st + 48);
        bq_x2 = load_be_f32(st + 52);
        bq_y1 = load_be_f32(st + 56);
        bq_y2 = load_be_f32(st + 60);
    }

    uint8_t* comb_buf_l[8];
    uint8_t* comb_buf_r[8];
    int32_t comb_idx_l[8];
    int32_t comb_idx_r[8];
    int32_t comb_len_l[8];
    int32_t comb_len_r[8];
    float comb_st_l[8];
    float comb_st_r[8];
    for (uint32_t i = 0; i < 8; ++i) {
        comb_buf_l[i] = base + load_be_u32(st + kOffBufs + i * 4);
        comb_buf_r[i] = base + load_be_u32(st + kOffBufs + 32 + i * 4);
        comb_idx_l[i] = static_cast<int32_t>(load_be_u32(st + kOffParams + 24 + i * 4));
        comb_idx_r[i] = static_cast<int32_t>(load_be_u32(st + kOffParams + 56 + i * 4));
        comb_len_l[i] = static_cast<int32_t>(load_be_u32(base + 0x107AF388u + i * 4));
        comb_len_r[i] = static_cast<int32_t>(load_be_u32(base + 0x107AF3A8u + i * 4));
        comb_st_l[i] = load_be_f32(st + kOffParams + 120 + i * 8 + 0);
        comb_st_r[i] = load_be_f32(st + kOffParams + 120 + i * 8 + 4);
    }

    uint8_t* ap_buf_l[4];
    uint8_t* ap_buf_r[4];
    int32_t ap_idx_l[4];
    int32_t ap_idx_r[4];
    int32_t ap_len_l[4];
    int32_t ap_len_r[4];
    for (uint32_t i = 0; i < 4; ++i) {
        ap_buf_l[i] = base + load_be_u32(st + kOffBufs + 64 + i * 4);
        ap_buf_r[i] = base + load_be_u32(st + kOffBufs + 80 + i * 4);
        ap_idx_l[i] = static_cast<int32_t>(load_be_u32(st + kOffParams + 88 + i * 4));
        ap_idx_r[i] = static_cast<int32_t>(load_be_u32(st + kOffParams + 104 + i * 4));
        ap_len_l[i] = static_cast<int32_t>(load_be_u32(base + 0x107AF3C8u + i * 4));
        ap_len_r[i] = static_cast<int32_t>(load_be_u32(base + 0x107AF3D8u + i * 4));
    }

    for (int32_t s = 0; s < num_samples; ++s) {
        const float in_l = load_be_f32(base + in_l_addr);
        const float in_r = load_be_f32(base + in_r_addr);
        float mono = (in_l + in_r) * in_gain;

        if (pre_len > 0) {
            const float delayed = load_be_f32(pre_buf + static_cast<uint32_t>(pre_idx) * 4);
            store_be_f32(pre_buf + static_cast<uint32_t>(pre_idx) * 4, mono);
            if (++pre_idx >= pre_len) pre_idx = 0;
            mono = delayed;
        }

        if (bq_ptr != 0) {
            const float y = bq_b0 * mono + (bq_b1 * bq_x1 - bq_a1 * bq_y1) + (bq_b2 * bq_x2 - bq_a2 * bq_y2);
            bq_x2 = bq_x1;
            bq_x1 = mono;
            bq_y2 = bq_y1;
            bq_y1 = y;
            mono = y;
        }

        float acc_l = c_zero;
        float acc_r = c_zero;
        for (uint32_t i = 0; i < 8; ++i) {
            const uint32_t il = static_cast<uint32_t>(comb_idx_l[i]);
            const uint32_t ir = static_cast<uint32_t>(comb_idx_r[i]);
            const float vl = load_be_f32(comb_buf_l[i] + il * 4);
            const float vr = load_be_f32(comb_buf_r[i] + ir * 4);
            const float sl = vl * damp2_l + comb_st_l[i] * damp_l;
            const float sr = vr * damp2_r + comb_st_r[i] * damp_r;
            comb_st_l[i] = sl;
            comb_st_r[i] = sr;
            store_be_f32(comb_buf_l[i] + il * 4, sl * fb_l + mono);
            store_be_f32(comb_buf_r[i] + ir * 4, sr * fb_r + mono);
            int32_t nl = comb_idx_l[i] + 1;
            if (nl >= comb_len_l[i]) nl = 0;
            comb_idx_l[i] = nl;
            int32_t nr = comb_idx_r[i] + 1;
            if (nr >= comb_len_r[i]) nr = 0;
            comb_idx_r[i] = nr;
            acc_l += vl;
            acc_r += vr;
        }

        for (uint32_t i = 0; i < 4; ++i) {
            const uint32_t il = static_cast<uint32_t>(ap_idx_l[i]);
            const uint32_t ir = static_cast<uint32_t>(ap_idx_r[i]);
            const float vl = load_be_f32(ap_buf_l[i] + il * 4);
            const float vr = load_be_f32(ap_buf_r[i] + ir * 4);
            store_be_f32(ap_buf_l[i] + il * 4, acc_l + vl * c_half);
            store_be_f32(ap_buf_r[i] + ir * 4, acc_r + vr * c_half);
            int32_t nl = ap_idx_l[i] + 1;
            if (nl >= ap_len_l[i]) nl = 0;
            ap_idx_l[i] = nl;
            int32_t nr = ap_idx_r[i] + 1;
            if (nr >= ap_len_r[i]) nr = 0;
            ap_idx_r[i] = nr;
            acc_l = vl - acc_l;
            acc_r = vr - acc_r;
        }

        const float out_l = (acc_l * wet1 + acc_l * wet2) + in_l * dry;
        const float out_r = (acc_r * wet1 + acc_r * wet2) + in_r * dry;
        store_be_f32(base + out_l_addr, out_l);
        store_be_f32(base + out_r_addr, out_r);

        in_l_addr += stride_bytes;
        in_r_addr += stride_bytes;
        out_l_addr += stride_bytes;
        out_r_addr += stride_bytes;
    }

    if (pre_len > 0) store_be_u32(st + 68, static_cast<uint32_t>(pre_idx));
    if (bq_ptr != 0) {
        store_be_f32(st + 48, bq_x1);
        store_be_f32(st + 52, bq_x2);
        store_be_f32(st + 56, bq_y1);
        store_be_f32(st + 60, bq_y2);
    }
    for (uint32_t i = 0; i < 8; ++i) {
        store_be_u32(st + kOffParams + 24 + i * 4, static_cast<uint32_t>(comb_idx_l[i]));
        store_be_u32(st + kOffParams + 56 + i * 4, static_cast<uint32_t>(comb_idx_r[i]));
        store_be_f32(st + kOffParams + 120 + i * 8 + 0, comb_st_l[i]);
        store_be_f32(st + kOffParams + 120 + i * 8 + 4, comb_st_r[i]);
    }
    for (uint32_t i = 0; i < 4; ++i) {
        store_be_u32(st + kOffParams + 88 + i * 4, static_cast<uint32_t>(ap_idx_l[i]));
        store_be_u32(st + kOffParams + 104 + i * 4, static_cast<uint32_t>(ap_idx_r[i]));
    }
}

// P6c: sub_04432DE8 (1.21% of main thread 010106D0/1) — 2D XZ rotated ellipse signed distance.
//   r3 = vec3* pos (x,y,z), r4 = collider* (center at +256, a at +36, b at +40, yaw at +44).
//   Returns signed distance in f1.ps0.
PPC_FUNC(sub_04432DE8) {
    const uint8_t* pos = base + ctx.r[3];
    const uint8_t* obj = base + ctx.r[4];

    const float dx = load_be_f32(pos + 0) - load_be_f32(obj + 256);
    const float dz = load_be_f32(pos + 8) - load_be_f32(obj + 264);
    const float b = load_be_f32(obj + 40);
    if (b == 0.0f) {
        const float def = load_be_f32(base + 0x10261584u);
        ctx.f[1].ps0 = static_cast<double>(def);
        return;
    }

    const double neg_yaw = -static_cast<double>(load_be_f32(obj + 44));
    const float s = static_cast<float>(std::sin(neg_yaw));
    const float c = static_cast<float>(std::cos(neg_yaw));
    const float a = load_be_f32(obj + 36);

    const float rx = c * dx + s * dz;
    const float rz = (-s * dx + c * dz) * a / b;
    const float dist2 = rx * rx + rz * rz;
    const float res = (dist2 == 0.0f) ? (-a) : (std::sqrt(dist2) - a);
    ctx.f[1].ps0 = static_cast<double>(res);
}

// P9: Native ARM64 sinf / cosf overrides for GHS libm functions (shard_0253) and their
// indirect jump thunks (shard_0077). Called heavily across main thread 010106D0/1
// (e.g. 6x each inside sub_08C171E4, 4.96% of 010106D0/1; 322 direct call sites total).
PPC_FUNC(sub_0913A678) {
    (void)base;
    ctx.f[1].ps0 = static_cast<double>(std::sin(static_cast<float>(ctx.f[1].ps0)));
}
PPC_FUNC(sub_041CDE40) {
    (void)base;
    ctx.f[1].ps0 = static_cast<double>(std::sin(static_cast<float>(ctx.f[1].ps0)));
}
PPC_FUNC(sub_0913AE60) {
    (void)base;
    ctx.f[1].ps0 = static_cast<double>(std::cos(static_cast<float>(ctx.f[1].ps0)));
}
PPC_FUNC(sub_041CDE60) {
    (void)base;
    ctx.f[1].ps0 = static_cast<double>(std::cos(static_cast<float>(ctx.f[1].ps0)));
}

// P12: Native ARM64 hardware sqrtf override for GHS libm sub_0913A604 (348 call sites,
// called 5x inside sub_08C171E4 which is 4.96% of main thread 010106D0/1).
PPC_FUNC(sub_0913A604) {
    const float x = static_cast<float>(ctx.f[1].ps0);
    if (__builtin_expect(x > 0.0f, 1)) {
        ctx.f[1].ps0 = static_cast<double>(std::sqrt(x));
        return;
    }
    if (x == 0.0f) {
        ctx.f[1].ps0 = 0.0;
        return;
    }
    sub_0913A604_orig(ctx, base);
}

// P12: Native memset(0) override for sub_0913C884 (964 call sites, zeroes r4 32-bit words at r3).
PPC_FUNC(sub_0913C884) {
    const uint32_t words = ctx.r[4];
    if (words > 0) {
        std::memset(base + ctx.r[3], 0, size_t{words} * 4);
        ctx.r[3] += (words & 7u) ? (words * 4u - 4u) : (words * 4u);
    }
    ctx.r[10] = words & 7u;
    ctx.r[11] = 0;
    ctx.r[12] = words >> 3;
}

namespace {

inline void load_be_mat4(const uint8_t* p, float m[4][4]) {
#if defined(__aarch64__)
    for (int r = 0; r < 4; ++r) {
        const float32x4_t v = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(p + r * 16)));
        vst1q_f32(m[r], v);
    }
#else
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) m[r][c] = load_be_f32(p + r * 16 + c * 4);
    }
#endif
}

inline void store_be_mat4(uint8_t* p, const float m[4][4]) {
#if defined(__aarch64__)
    for (int r = 0; r < 4; ++r) {
        const uint8x16_t be = vrev32q_u8(vreinterpretq_u8_f32(vld1q_f32(m[r])));
        vst1q_u8(p + r * 16, be);
    }
#else
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) store_be_f32(p + r * 16 + c * 4, m[r][c]);
    }
#endif
}

inline void mul_be_mat4_neon(const uint8_t* a_be, const uint8_t* b_be, float out[4][4]) {
#if defined(__aarch64__)
    const float32x4_t b0 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(b_be + 0)));
    const float32x4_t b1 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(b_be + 16)));
    const float32x4_t b2 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(b_be + 32)));
    const float32x4_t b3 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(b_be + 48)));
    for (int r = 0; r < 4; ++r) {
        const float32x4_t ar = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(a_be + r * 16)));
        float32x4_t acc = vmulq_laneq_f32(b0, ar, 0);
        acc = vfmaq_laneq_f32(acc, b1, ar, 1);
        acc = vfmaq_laneq_f32(acc, b2, ar, 2);
        acc = vfmaq_laneq_f32(acc, b3, ar, 3);
        vst1q_f32(out[r], acc);
    }
#else
    float a[4][4], b[4][4];
    load_be_mat4(a_be, a);
    load_be_mat4(b_be, b);
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c] + a[r][3] * b[3][c];
        }
    }
#endif
}

} // namespace

// P12: Native ARM64 NEON override for sub_038845C8 (4.97% of main thread 010106D0/1 — #1 hotspot!).
//   Bone hierarchy world-matrix update: for each bone (stride 144 B), computes
//   world = local * (parent ? parent->world : root_mtx), optionally scaling rows 0..2 by the global
//   3-float scale vector at 0x101A8B20 (with parent) or 0x101A8B30 (root) when (flags & 0x8) != 0.
PPC_FUNC(sub_038845C8) {
    const uint32_t skel = ctx.r[3];
    const uint32_t root_mtx = ctx.r[4];
    const uint32_t mode = ctx.r[5];
    if (static_cast<int8_t>(base[skel + 68]) == 0) {
        return;
    }

    // Prepare bone locals (sub_03883DCC(skel, skel)).
    ctx.r[3] = skel;
    ctx.r[4] = skel;
    sub_03883DCC(ctx, base);

    if (mode > 1u) {
        return;
    }

    const uint32_t meta = load_be_u32(base + skel + 20);
    const int32_t bone_count = static_cast<int32_t>(load_be_u32(base + meta + 16));
    const int32_t mid_count = static_cast<int32_t>(load_be_u32(base + skel + 24));
    const int32_t tail_count = static_cast<int32_t>(load_be_u32(base + skel + 28));
    const int32_t loop_end = (mode == 0u) ? bone_count : (bone_count - mid_count - tail_count);

    const bool active = static_cast<int8_t>(base[skel + 68]) != 0;
    const uint32_t bones_base = (active && bone_count > 0) ? load_be_u32(base + skel + 32) : 0u;

    for (int32_t i = 0; i < loop_end; ++i) {
        const uint32_t bone = bones_base + static_cast<uint32_t>(i) * 144u;
        const uint32_t flags = load_be_u32(base + bone + 140);
        if ((flags & 0x2u) != 0u) {
            continue;
        }
        const uint32_t parent = load_be_u32(base + bone + 136);
        float w[4][4];
        if (parent != 0u) {
            mul_be_mat4_neon(base + bone, base + parent + 64, w);
        } else if (root_mtx != 0u) {
            mul_be_mat4_neon(base + bone, base + root_mtx, w);
        } else {
            load_be_mat4(base + bone, w);
        }

        if ((flags & 0x8u) != 0u) {
            const uint32_t saddr = (parent != 0u) ? 0x101A8B20u : 0x101A8B30u;
            const float sx = load_be_f32(base + saddr + 0);
            const float sy = load_be_f32(base + saddr + 4);
            const float sz = load_be_f32(base + saddr + 8);
            for (int c = 0; c < 4; ++c) {
                w[0][c] *= sx;
                w[1][c] *= sy;
                w[2][c] *= sz;
            }
        }
        store_be_mat4(base + bone + 64, w);
    }

    if (mode == 1u) {
        const int32_t tail_start = bone_count - tail_count;
        if (tail_start < bone_count) {
            ctx.r[3] = skel;
            ctx.r[4] = static_cast<uint32_t>(tail_start);
            sub_03888864(ctx, base);
            uint32_t tb = ctx.r[3];
            for (int32_t j = tail_start; j < bone_count; ++j, tb += 144u) {
                ctx.r[3] = root_mtx;
                ctx.r[4] = tb;
                sub_03887B78(ctx, base);
            }
        }
    }
}

// P13: Native ARM64 overrides for GHS libm / compiler-rt hot functions:
//   - sub_0913C98C (__udivdi3, 51 call sites): 64-bit unsigned division (replaces 64-iter PPC bit-loop with 1 udiv).
//   - sub_0913AFA8 (atan2f, 48 call sites): std::atan2(float, float).
//   - sub_0913B044 (atanf): std::atan(float).
//   - sub_0913B22C (acosf, 25 call sites): std::acos(float) with fallback to _orig outside [-1, 1] to preserve errno.
PPC_FUNC(sub_0913C98C) {
    const uint64_t num = (static_cast<uint64_t>(ctx.r[3]) << 32) | ctx.r[4];
    const uint64_t den = (static_cast<uint64_t>(ctx.r[5]) << 32) | ctx.r[6];
    if (den == 0u) {
        sub_0913C98C_orig(ctx, base);
        return;
    }
    const uint64_t q = num / den;
    ctx.r[3] = static_cast<uint32_t>(q >> 32);
    ctx.r[4] = static_cast<uint32_t>(q);
}

PPC_FUNC(sub_0913AFA8) {
    const float y = static_cast<float>(ctx.f[1].ps0);
    const float x = static_cast<float>(ctx.f[2].ps0);
    const double r = static_cast<double>(std::atan2(y, x));
    ctx.f[1].ps0 = r;
    ctx.f[1].ps1 = r;
}

PPC_FUNC(sub_0913B044) {
    const float x = static_cast<float>(ctx.f[1].ps0);
    const double r = static_cast<double>(std::atan(x));
    ctx.f[1].ps0 = r;
    ctx.f[1].ps1 = r;
}

PPC_FUNC(sub_0913B22C) {
    const float x = static_cast<float>(ctx.f[1].ps0);
    if (!(x >= -1.0f && x <= 1.0f)) {
        sub_0913B22C_orig(ctx, base);
        return;
    }
    const double r = static_cast<double>(std::acos(x));
    ctx.f[1].ps0 = r;
    ctx.f[1].ps1 = r;
}

// S2-F: Native overrides for the bit reader and value decoder of the animation decompressor
// (0358xxxx family, ~6 % of the main thread 010106D0 in Barcelona, local/prof/s2e-bcn-consola/).
//   - sub_0358592C: MSB-first bit reader. r3 = state {+0 byte ptr, +4 bit buffer, +8 bit count (s32)},
//     r4 = n. Refills whole bytes while count < n, then count -= n; returns (buf >> count) & 0xFFFF
//     and keeps only the low `count` bits in buf. Leaf; the native leaves r0, r3, r8..r12 exactly as
//     the original (r11 only when it refilled) and cr0 aside (volatile; callers never read it).
//   - sub_03585988: run-length value decoder. r3 = bit state, r4 = u16 repeat counter, r5 = u32 nbits,
//     r6 = s32 offset. A 4-bit code selects (nbits, offset) from a fixed table, repeats the last pair
//     (code 14, with a 4-bit count) or ends the stream (code 15 / nbits 99 -> 0xF0000000).
//     Returns (s16)read(nbits) + offset, 0 for nbits 0. Its only caller (sub_03585C8C) reads r3 alone.
// Validation: with TTT2_NX_HOTCHECK=K (in [dev]) one call in K of each function also runs `_orig` on a
// copy of the context and of the memory it touches, and logs any difference ("ttt2: hotcheck").
extern "C" void sub_0358592C_orig(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);
extern "C" void sub_03585988_orig(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);

namespace {

struct HotCheckStats {
    const char* name;
    std::atomic<uint64_t> calls{0};
    std::atomic<uint64_t> checked{0};
    std::atomic<uint64_t> bad{0};
};

HotCheckStats g_hc_0358592C{"0358592C"};
HotCheckStats g_hc_03585988{"03585988"};
std::atomic<int32_t> g_hotcheck_every{-1};

[[gnu::cold, gnu::noinline]] int32_t hotcheck_init() {
    const char* e = std::getenv("TTT2_NX_HOTCHECK");
    int32_t v = e ? std::atoi(e) : 0;
    if (v < 0) v = 0;
    g_hotcheck_every.store(v, std::memory_order_relaxed);
    if (v > 0) {
        std::fprintf(stderr, "ttt2: hotcheck: comparing 1 of every %d calls of 0358592C/03585988/03585C8C/035866BC/0358ED04/08C171E4/08BDE41C/08C2ECA0/08C343B4 with _orig\n",
                     static_cast<int>(v));
    }
    return v;
}

inline int32_t hotcheck_every() {
    const int32_t v = g_hotcheck_every.load(std::memory_order_relaxed);
    return __builtin_expect(v >= 0, 1) ? v : hotcheck_init();
}

inline bool hotcheck_pick(HotCheckStats& s, int32_t every) {
    return s.calls.fetch_add(1, std::memory_order_relaxed) % static_cast<uint64_t>(every) == 0;
}

void hotcheck_result(HotCheckStats& s, bool ok) {
    const uint64_t n = s.checked.fetch_add(1, std::memory_order_relaxed) + 1;
    const uint64_t b = ok ? s.bad.load(std::memory_order_relaxed)
                          : s.bad.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n == 10 || n == 100 || n == 1000 || n == 10000 || n == 100000 || n % 1000000 == 0) {
        std::fprintf(stderr, "ttt2: hotcheck %s: %llu checked, %llu bad (%llu calls)\n", s.name,
                     static_cast<unsigned long long>(n), static_cast<unsigned long long>(b),
                     static_cast<unsigned long long>(s.calls.load(std::memory_order_relaxed)));
    }
}

// Bit reader of sub_0358592C. kRegs also leaves r0, r8..r12 as the original does.
template <bool kRegs>
[[gnu::always_inline]] inline uint32_t bs_read(::cafe::PPCContext& ctx, uint8_t* base, uint32_t st, uint32_t n) {
    uint32_t cnt = PPC_LOAD_U32(st + 8);
    uint32_t buf = PPC_LOAD_U32(st + 4);
    if (static_cast<int32_t>(cnt) < static_cast<int32_t>(n)) {
        uint32_t p = PPC_LOAD_U32(st);
        do {
            buf = (buf << 8) | PPC_LOAD_U8(p);
            ++p;
            cnt += 8;
        } while (static_cast<int32_t>(cnt) < static_cast<int32_t>(n));
        PPC_STORE_U32(st, p);
        if constexpr (kRegs) ctx.r[11] = p - 1;
    }
    cnt -= n;
    PPC_STORE_U32(st + 8, cnt);
    const uint32_t mask = (cnt & 0x20) ? 0u : 0xFFFFFFFFu << (cnt & 31);
    const uint32_t val = ((cnt & 0x20) ? 0u : buf >> (cnt & 31)) & 0xFFFFu;
    buf &= ~mask;
    PPC_STORE_U32(st + 4, buf);
    if constexpr (kRegs) {
        ctx.r[0] = val;
        ctx.r[8] = mask;
        ctx.r[9] = 0xFFFFFFFFu;
        ctx.r[10] = cnt;
        ctx.r[12] = buf;
    }
    return val;
}

[[gnu::always_inline]] inline void native_0358592C(::cafe::PPCContext& ctx, uint8_t* base) {
    ctx.r[3] = bs_read<true>(ctx, base, ctx.r[3], ctx.r[4]);
}

inline uint32_t sext16(uint32_t v) { return static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(v))); }

[[gnu::always_inline]] inline void native_03585988(::cafe::PPCContext& ctx, uint8_t* base) {
    // (nbits, offset) for codes 1..13; index 0 unused.
    static constexpr uint8_t kBits[14] = {0, 2, 2, 4, 4, 6, 6, 8, 8, 10, 10, 12, 12, 16};
    static constexpr int16_t kOff[14] = {0, 1, -4, 5, -20, 21, -84, 85, -340, 341, -1364, 1365, -5460, 0};
    const uint32_t st = ctx.r[3];
    const uint32_t rep = ctx.r[4];
    const uint32_t pnb = ctx.r[5];
    const uint32_t poff = ctx.r[6];
    uint32_t nb;
    uint32_t off;
    uint32_t res;
    const uint32_t cnt = PPC_LOAD_U16(rep);
    if (cnt != 0) {
        nb = PPC_LOAD_U32(pnb);
        off = PPC_LOAD_U32(poff);
        PPC_STORE_U16(rep, static_cast<uint16_t>(cnt - 1));
    } else {
        const uint32_t code = bs_read<false>(ctx, base, st, 4);
        if (code >= 1 && code <= 13) {
            nb = kBits[code];
            off = static_cast<uint32_t>(static_cast<int32_t>(kOff[code]));
            res = sext16(bs_read<false>(ctx, base, st, nb)) + off;
            goto done;
        }
        if (code == 15) {
            nb = 99;
            off = 0;
            res = 0xF0000000u;
            goto done;
        }
        if (code != 14) { // 0 (and > 15, which a 4-bit read cannot give)
            nb = 0;
            off = 0;
            res = 0;
            goto done;
        }
        const uint32_t c = bs_read<false>(ctx, base, st, 4);
        PPC_STORE_U16(rep, static_cast<uint16_t>(c - 1));
        nb = PPC_LOAD_U32(pnb);
        off = PPC_LOAD_U32(poff);
    }
    if (nb == 0) {
        res = 0;
    } else if (nb == 99) {
        res = 0xF0000000u;
    } else {
        res = sext16(bs_read<false>(ctx, base, st, nb)) + off;
    }
done:
    PPC_STORE_U32(pnb, nb);
    PPC_STORE_U32(poff, off);
    ctx.r[0] = ctx.lr; // the original reloads its saved LR into r0
    ctx.r[3] = res;
    ctx.r[7] = off;
}

struct MemSlot {
    uint32_t ea;
    uint32_t len;
    uint8_t before[12];
    uint8_t ref[12];
};

void log_regs_diff(const char* name, uint64_t call, const ::cafe::PPCContext& ref, const ::cafe::PPCContext& got,
                   const MemSlot* slots, int nslots) {
    std::fprintf(stderr, "ttt2: hotcheck %s MISMATCH at call %llu:", name, static_cast<unsigned long long>(call));
    for (int i = 0; i < 32; ++i) {
        if (ref.r[i] != got.r[i]) std::fprintf(stderr, " r%d orig=%08X nat=%08X", i, ref.r[i], got.r[i]);
    }
    if (ref.lr != got.lr) std::fprintf(stderr, " lr orig=%08X nat=%08X", ref.lr, got.lr);
    std::fprintf(stderr, "\n");
    for (int k = 0; k < nslots; ++k) {
        std::fprintf(stderr, "ttt2: hotcheck   mem %08X before/orig:", slots[k].ea);
        for (uint32_t i = 0; i < slots[k].len; ++i) std::fprintf(stderr, " %02X", slots[k].before[i]);
        std::fprintf(stderr, " /");
        for (uint32_t i = 0; i < slots[k].len; ++i) std::fprintf(stderr, " %02X", slots[k].ref[i]);
        std::fprintf(stderr, "\n");
    }
}

// Runs `orig` on a copy of ctx, records the memory it leaves, restores memory, runs `native` on ctx and
// compares the registers in `reg_mask` (bit i = r[i]), LR and every memory slot.
template <typename Native>
[[gnu::cold, gnu::noinline]] void hotcheck_run(HotCheckStats& s, ::cafe::PPCContext& ctx, uint8_t* base,
                                               void (*orig)(::cafe::PPCContext&, uint8_t*), Native native,
                                               MemSlot* slots, int nslots, uint32_t reg_mask) {
    for (int k = 0; k < nslots; ++k) std::memcpy(slots[k].before, base + slots[k].ea, slots[k].len);
    ::cafe::PPCContext ref = ctx;
    orig(ref, base);
    for (int k = 0; k < nslots; ++k) std::memcpy(slots[k].ref, base + slots[k].ea, slots[k].len);
    for (int k = 0; k < nslots; ++k) std::memcpy(base + slots[k].ea, slots[k].before, slots[k].len);
    native(ctx, base);
    bool ok = ref.lr == ctx.lr;
    for (int i = 0; i < 32; ++i) {
        if ((reg_mask >> i) & 1u) ok = ok && ref.r[i] == ctx.r[i];
    }
    for (int k = 0; k < nslots; ++k) ok = ok && std::memcmp(slots[k].ref, base + slots[k].ea, slots[k].len) == 0;
    if (!ok && s.bad.load(std::memory_order_relaxed) < 16) {
        log_regs_diff(s.name, s.calls.load(std::memory_order_relaxed), ref, ctx, slots, nslots);
    }
    hotcheck_result(s, ok);
}

} // namespace

PPC_FUNC(sub_0358592C) {
    const int32_t every = hotcheck_every();
    if (__builtin_expect(every != 0, 0) && hotcheck_pick(g_hc_0358592C, every)) {
        MemSlot slots[1] = {{ctx.r[3], 12, {}, {}}};
        hotcheck_run(g_hc_0358592C, ctx, base, sub_0358592C_orig,
                     [](::cafe::PPCContext& c, uint8_t* b) { native_0358592C(c, b); }, slots, 1, 0xFFFFFFFFu);
        return;
    }
    native_0358592C(ctx, base);
}

PPC_FUNC(sub_03585988) {
    const int32_t every = hotcheck_every();
    if (__builtin_expect(every != 0, 0) && hotcheck_pick(g_hc_03585988, every)) {
        MemSlot slots[4] = {{ctx.r[3], 12, {}, {}}, {ctx.r[4], 2, {}, {}}, {ctx.r[5], 4, {}, {}}, {ctx.r[6], 4, {}, {}}};
        // r0, r1, r3, r5, r6, r7 and the non-volatile r13..r31.
        const uint32_t mask = 0xFFFFE000u | (1u << 0) | (1u << 1) | (1u << 3) | (1u << 5) | (1u << 6) | (1u << 7);
        hotcheck_run(g_hc_03585988, ctx, base, sub_03585988_orig,
                     [](::cafe::PPCContext& c, uint8_t* b) { native_03585988(c, b); }, slots, 4, mask);
        return;
    }
    native_03585988(ctx, base);
}

// S2-G: native sub_03585C8C, the per-track loop of the animation decompressor (2.8 % incl. of the main
// thread in Barcelona, local/prof/s2f-bcn-consola/). r3 = out (3 floats per track), r4 = header
// {u16 frames, u8 shift (low 7 bits), u8 shift2, u16 nbase, f32 base[nbase], streams...}, r5 = u8 flag
// per track, r6 = frame, r7 = size word (>= 256 -> returns -1), r8 = track count.
//   1. Zeroes the cache lines inside out (DCZeroRange) and copies base[] (OSBlockMove), as the original.
//   2. Per track: flagged -> three s16 from the stream, out = (float)v * K, state = v >> shift;
//      else out = 12 raw bytes from the stream, state = 0.
//   3. Frame > 0: block (frame-1)/16 of an offset table; per component a 6-bit byte length, then a
//      first delta and up to (frame-1)&15 second-order deltas (decoder 03585988, stop at 0xF0000000);
//      flagged -> out = (float)(state << shift) * K, else out = (float)(state << shift2) * base[k] + out.
// The guest stack frame (state array, base copy, bit reader and decoder state) lives in host locals:
// the six callers read only r3, and f31 is left as the original's save/restore leaves it. Float ops are
// the same ppc:: helpers the recompiled code uses. Falls back to _orig for more than 256 tracks or base
// values, or more unflagged tracks than base values (the original would read stale stack).
extern "C" void sub_03585C8C_orig(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);

namespace {

HotCheckStats g_hc_03585C8C{"03585C8C"};

struct BitState {
    uint32_t p;
    uint32_t buf;
    int32_t cnt;
};

[[gnu::always_inline]] inline uint32_t bits_get(const uint8_t* base, BitState& s, uint32_t n) {
    if (s.cnt < static_cast<int32_t>(n)) {
        do {
            s.buf = (s.buf << 8) | PPC_LOAD_U8(s.p);
            ++s.p;
            s.cnt += 8;
        } while (s.cnt < static_cast<int32_t>(n));
    }
    s.cnt -= static_cast<int32_t>(n);
    const uint32_t c = static_cast<uint32_t>(s.cnt);
    const uint32_t mask = (c & 0x20) ? 0u : 0xFFFFFFFFu << (c & 31);
    const uint32_t val = ((c & 0x20) ? 0u : s.buf >> (c & 31)) & 0xFFFFu;
    s.buf &= ~mask;
    return val;
}

struct DecState {
    uint32_t nb;
    uint32_t off;
    uint16_t rep;
};

// sub_03585988 on host state.
[[gnu::always_inline]] inline uint32_t dec_get(const uint8_t* base, BitState& s, DecState& d) {
    static constexpr uint8_t kBits[14] = {0, 2, 2, 4, 4, 6, 6, 8, 8, 10, 10, 12, 12, 16};
    static constexpr int16_t kOff[14] = {0, 1, -4, 5, -20, 21, -84, 85, -340, 341, -1364, 1365, -5460, 0};
    if (d.rep != 0) {
        d.rep = static_cast<uint16_t>(d.rep - 1);
    } else {
        const uint32_t code = bits_get(base, s, 4);
        if (code >= 1 && code <= 13) {
            d.nb = kBits[code];
            d.off = static_cast<uint32_t>(static_cast<int32_t>(kOff[code]));
            return sext16(bits_get(base, s, d.nb)) + d.off;
        }
        if (code == 15) {
            d.nb = 99;
            d.off = 0;
            return 0xF0000000u;
        }
        if (code != 14) {
            d.nb = 0;
            d.off = 0;
            return 0;
        }
        d.rep = static_cast<uint16_t>(bits_get(base, s, 4) - 1);
    }
    if (d.nb == 0) return 0;
    if (d.nb == 99) return 0xF0000000u;
    return sext16(bits_get(base, s, d.nb)) + d.off;
}

// (double)(int32_t)v the way the guest does it: (0x43300000:v^0x80000000) - the double at 10179F20.
[[gnu::always_inline]] inline double s32_to_double(uint32_t v, double magic) {
    return ::cafe::ppc::sub(::cafe::ppc::from_bits((uint64_t{0x43300000u} << 32) | (v ^ 0x80000000u)), magic);
}

inline uint32_t slw6(uint32_t v, uint32_t sh) { return (sh & 0x20) ? 0u : v << (sh & 31); }
inline uint32_t sraw6(uint32_t v, uint32_t sh) {
    sh &= 0x3F;
    return sh >= 32 ? static_cast<uint32_t>(static_cast<int32_t>(v) >> 31)
                    : static_cast<uint32_t>(static_cast<int32_t>(v) >> sh);
}

// f31 after the original's prologue/epilogue: ps0 saved and restored as a double, ps1 as a single.
[[gnu::always_inline]] inline void f31_as_orig(::cafe::PPCContext& ctx) {
    ctx.f[31].ps1 = ::cafe::ppc::load_single(::cafe::ppc::store_single(ctx.f[31].ps1));
}

// Returns false (having written nothing) when the original must run instead.
[[gnu::always_inline]] inline bool native_03585C8C(::cafe::PPCContext& ctx, uint8_t* base) {
    namespace ppc = ::cafe::ppc;
    const uint32_t out = ctx.r[3];
    const uint32_t hdr = ctx.r[4];
    const uint32_t flags = ctx.r[5];
    int32_t frame = static_cast<int32_t>(ctx.r[6]);
    const uint32_t size = ctx.r[7];
    const int32_t ntracks = static_cast<int32_t>(ctx.r[8]);
    if (static_cast<int32_t>(size) >= 256) {
        f31_as_orig(ctx);
        ctx.r[0] = ctx.lr;
        ctx.r[3] = 0xFFFFFFFFu;
        return true;
    }
    const uint32_t nbase = PPC_LOAD_U16(hdr + 4);
    if (ntracks < 0 || ntracks > 256 || nbase > 256) return false;
    const uint32_t T = static_cast<uint32_t>(ntracks);
    uint32_t nunflagged = 0;
    for (uint32_t i = 0; i < T; ++i) nunflagged += PPC_LOAD_U8(flags + i) == 0;
    if (frame != 0 && nunflagged > nbase) {
        // Only matters if the frame clamp below leaves it non-zero; let the original decide.
        const int32_t nf = static_cast<int32_t>(PPC_LOAD_U16(hdr));
        int32_t fr = frame < 0 ? 0 : frame;
        if (!(fr < nf)) fr = nf - 1;
        if (fr != 0) return false;
    }

    // DCZeroRange over the whole cache lines inside out.
    {
        const uint32_t z0 = (out + 31) & ~31u;
        const uint32_t z1 = (out + T * 12) & ~31u;
        if (z0 < z1) std::memset(base + z0, 0, z1 - z0);
    }
    if (frame < 0) frame = 0;
    const int32_t nframes = static_cast<int32_t>(PPC_LOAD_U16(hdr));
    if (!(frame < nframes)) frame = nframes - 1;
    const uint32_t sh1 = PPC_LOAD_U8(hdr + 2) & 0x7F;
    const uint32_t sh2 = PPC_LOAD_U8(hdr + 3);
    uint32_t basev[256];
    std::memcpy(basev, base + hdr + 6, nbase * 4); // OSBlockMove; big-endian words
    const double magic = ppc::from_bits(PPC_LOAD_U64(0x10179F20u));
    const double k25 = ppc::round_25bit(ppc::load_single(PPC_LOAD_U32(0x10179F18u)));

    int16_t st[256 * 3];
    uint32_t p = hdr + 6 + nbase * 4;
    for (uint32_t i = 0; i < T; ++i) {
        const uint32_t o = out + i * 12;
        if (PPC_LOAD_U8(flags + i) != 0) {
            for (uint32_t k = 0; k < 3; ++k) {
                const uint32_t v = sext16(PPC_LOAD_U16(p + 2 * k));
                const double f = ppc::round_single(s32_to_double(v, magic));
                PPC_STORE_U32(o + 4 * k, ppc::store_single(ppc::round_single(ppc::mul(f, k25))));
                st[i * 3 + k] = static_cast<int16_t>(sraw6(v, sh1));
            }
            p += 6;
        } else {
            std::memcpy(base + o, base + p, 12);
            st[i * 3 + 0] = st[i * 3 + 1] = st[i * 3 + 2] = 0;
            p += 12;
        }
    }
    if (frame != 0) {
        const uint32_t f1 = static_cast<uint32_t>(frame - 1);
        const int32_t block = static_cast<int32_t>(f1) / 16; // srawi + addze
        const uint32_t nsteps = f1 & 15;
        p = hdr + 6 + nbase * 4 + nbase * 12 + (size - nbase) * 6;
        p += PPC_LOAD_U32(p + static_cast<uint32_t>(block) * 4);
        DecState d{0, 0, 0};
        uint32_t bi = 0;
        for (uint32_t i = 0; i < T; ++i) {
            const bool flagged = PPC_LOAD_U8(flags + i) != 0;
            for (uint32_t k = 0; k < 3; ++k) {
                BitState s{p, 0, 0};
                const uint32_t len = bits_get(base, s, 6);
                d.rep = 0;
                const uint32_t idx = i * 3 + k;
                uint32_t a = static_cast<uint32_t>(static_cast<int32_t>(st[idx])) + dec_get(base, s, d);
                uint32_t acc = 0;
                for (uint32_t n = 0; n < nsteps; ++n) {
                    const uint32_t r = dec_get(base, s, d);
                    if (r == 0xF0000000u) break;
                    acc += r;
                    a = sext16(a) + acc;
                }
                st[idx] = static_cast<int16_t>(a);
                const uint32_t v = sext16(a);
                const uint32_t o = out + idx * 4;
                if (flagged) {
                    const double f = ppc::round_single(s32_to_double(slw6(v, sh1), magic));
                    PPC_STORE_U32(o, ppc::store_single(ppc::round_single(ppc::mul(f, k25))));
                } else {
                    const double f = ppc::round_single(s32_to_double(slw6(v, sh2), magic));
                    const double raw = ppc::load_single(PPC_LOAD_U32(o));
                    const double bv = ppc::load_single(__builtin_bswap32(basev[bi]));
                    PPC_STORE_U32(o, ppc::store_single(ppc::round_single(ppc::madd<true, false>(f, bv, raw))));
                }
                p += len;
            }
            if (!flagged) ++bi;
        }
    }
    f31_as_orig(ctx);
    ctx.r[0] = ctx.lr;
    ctx.r[3] = 0;
    return true;
}

// The original on a copy of ctx, then the native; compares r0, r1, r3, r13..r31, LR, f14..f31 and out.
[[gnu::cold, gnu::noinline]] void hotcheck_03585C8C(::cafe::PPCContext& ctx, uint8_t* base) {
    HotCheckStats& s = g_hc_03585C8C;
    const int32_t nt = static_cast<int32_t>(ctx.r[8]);
    const bool runs = nt > 0 && nt <= 256 && static_cast<int32_t>(ctx.r[7]) < 256;
    const uint32_t len = runs ? static_cast<uint32_t>(nt) * 12 : 0;
    const uint32_t out = ctx.r[3];
    const uint32_t frame_in = ctx.r[6];
    std::unique_ptr<uint8_t[]> before(new uint8_t[len + 1]);
    std::unique_ptr<uint8_t[]> ref(new uint8_t[len + 1]);
    std::memcpy(before.get(), base + out, len);
    ::cafe::PPCContext rc = ctx;
    sub_03585C8C_orig(rc, base);
    std::memcpy(ref.get(), base + out, len);
    std::memcpy(base + out, before.get(), len);
    if (!native_03585C8C(ctx, base)) sub_03585C8C_orig(ctx, base);
    bool ok = rc.lr == ctx.lr && rc.r[0] == ctx.r[0] && rc.r[1] == ctx.r[1] && rc.r[3] == ctx.r[3];
    for (int i = 13; i < 32; ++i) ok = ok && rc.r[i] == ctx.r[i];
    for (int i = 14; i < 32; ++i) {
        ok = ok && ::cafe::ppc::bits(rc.f[i].ps0) == ::cafe::ppc::bits(ctx.f[i].ps0) &&
             ::cafe::ppc::bits(rc.f[i].ps1) == ::cafe::ppc::bits(ctx.f[i].ps1);
    }
    uint32_t first_bad = len;
    for (uint32_t i = 0; i < len; ++i) {
        if (ref[i] != base[out + i]) {
            first_bad = i;
            ok = false;
            break;
        }
    }
    if (!ok && s.bad.load(std::memory_order_relaxed) < 16) {
        log_regs_diff(s.name, s.calls.load(std::memory_order_relaxed), rc, ctx, nullptr, 0);
        std::fprintf(stderr, "ttt2: hotcheck   out %08X tracks %d frame %d size %u: ", out, nt,
                     static_cast<int>(frame_in), ctx.r[7]);
        if (first_bad < len) {
            const uint32_t w = first_bad & ~3u;
            std::fprintf(stderr, "first diff at +%u: orig %02X%02X%02X%02X nat %02X%02X%02X%02X\n", first_bad, ref[w],
                         ref[w + 1], ref[w + 2], ref[w + 3], base[out + w], base[out + w + 1], base[out + w + 2],
                         base[out + w + 3]);
        } else {
            std::fprintf(stderr, "out equal; f31 orig %016llX/%016llX nat %016llX/%016llX\n",
                         static_cast<unsigned long long>(::cafe::ppc::bits(rc.f[31].ps0)),
                         static_cast<unsigned long long>(::cafe::ppc::bits(rc.f[31].ps1)),
                         static_cast<unsigned long long>(::cafe::ppc::bits(ctx.f[31].ps0)),
                         static_cast<unsigned long long>(::cafe::ppc::bits(ctx.f[31].ps1)));
        }
    }
    hotcheck_result(s, ok);
}

} // namespace

PPC_FUNC(sub_03585C8C) {
    const int32_t every = hotcheck_every();
    if (__builtin_expect(every != 0, 0) && hotcheck_pick(g_hc_03585C8C, every)) {
        hotcheck_03585C8C(ctx, base);
        return;
    }
    if (!native_03585C8C(ctx, base)) sub_03585C8C_orig(ctx, base);
}

// S2-H: native sub_035866BC, the animation sampler around the decompressor (1.33 % self of the main
// thread in Barcelona, local/prof/s2g-bcn-consola/). r3 = anim {u8, u8 type, u16 count, u16 kind[count],
// then the 03585C8C header}, r4 = out (16 B per track), r5 = negate flag, f1 = time; returns count in r3.
// Only type 100 (else, count >= 256 or a non-float GQR0: _orig, before writing anything):
//   1. time = min(time, frames - 1); flag[i] = kind[i] in 4..7; modff (03583310); decode the frame with
//      03585C8C. The guest stack frame the callees read (flags, modff result, the two decode buffers)
//      is the original one, at the same r1.
//   2. frac >= K (10179F28): decode frame + 1 and interpolate with 0358A90C, as the original.
//   3. Else per track: unflagged -> {x, y, z, 1}; flagged -> axis = row 2 of Rx(x) * Ry(y), out =
//      {axis * sin(z * K2), cos(z * K2)} (K2 at 10179F0C). Same ppc:: ops, and the same stfs, psq_st
//      (ftz) and psq_l round trips as the stack traffic of the original; sin/cos are the P9 natives
//      that 030F8B28/030F8B48 jump to. The DCZeroRange of out is skipped: every byte it zeroes is
//      rewritten by the loop.
//   4. Negate flag: out[2] and out[6] change sign. f23..f31 are left as the save/restore of the
//      original leaves them (ps0 kept, ps1 rounded to single); the six callers read only r3.
extern "C" void sub_035866BC_orig(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);
extern "C" void sub_03583310(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);
extern "C" void sub_0358A90C(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);

namespace {

HotCheckStats g_hc_035866BC{"035866BC"};

// A psq_st then psq_l through GQR0 (float).
[[gnu::always_inline]] inline double ps_rt(double d) {
    return ::cafe::ppc::load_single(::cafe::ppc::store_single_ftz(d));
}

[[gnu::always_inline]] inline uint32_t neg_single_word(double d) {
    return ::cafe::ppc::store_single(::cafe::ppc::from_bits(::cafe::ppc::bits(d) ^ ::cafe::ppc::kSign));
}

// Returns false (having written nothing) when the original must run instead.
[[gnu::always_inline]] inline bool native_035866BC(::cafe::PPCContext& ctx, uint8_t* base) {
    namespace ppc = ::cafe::ppc;
    const uint32_t anim = ctx.r[3];
    const uint32_t out = ctx.r[4];
    const uint32_t neg = ctx.r[5];
    if (PPC_LOAD_U8(anim + 1) != 100) return false;
    if ((ctx.gqr[0] & 0x00040004u) != 0) return false;
    const uint32_t count = PPC_LOAD_U16(anim + 2);
    if (count >= 256) return false;

    const uint32_t sp = ctx.r[1];
    const uint32_t lr = ctx.lr;
    double e0[9], e1[9];
    for (int i = 0; i < 9; ++i) {
        e0[i] = ctx.f[23 + i].ps0;
        e1[i] = ctx.f[23 + i].ps1;
    }

    const uint32_t hdr = anim + 4 + count * 2;
    const double magic = ppc::from_bits(PPC_LOAD_U64(0x10179F20u));
    const double one = ppc::load_single(PPC_LOAD_U32(0x10179F04u)); // f29
    double t = ctx.f[1].ps0;
    {
        const double nf = ppc::round_single(s32_to_double(PPC_LOAD_U16(hdr), magic));
        const double last = ppc::round_single(ppc::sub(nf, one));
        if (t > last) t = last;
    }

    const uint32_t r1f = (sp - 7480u) & ~15u;
    const uint32_t flags = r1f + 832;
    uint8_t fl[256];
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t k = PPC_LOAD_U16(anim + 4 + i * 2);
        fl[i] = (k >= 4 && k <= 7) ? 1 : 0;
        PPC_STORE_U8(flags + i, fl[i]);
    }
    ctx.r[1] = r1f;
    ctx.f[1].ps0 = t;
    ctx.r[3] = r1f + 144;
    ctx.lr = 0x03586988u;
    sub_03583310(ctx, base);
    PPC_CHECK_RETURN(0x03586988u);
    const uint32_t frame =
        static_cast<uint32_t>(ppc::bits(ppc::fcti(ppc::load_single(PPC_LOAD_U32(r1f + 144)), true)));
    const double frac = ctx.f[1].ps0;
    const uint32_t tmp = (r1f + 1119) & ~31u;
    ctx.r[3] = tmp;
    ctx.r[4] = hdr;
    ctx.r[5] = flags;
    ctx.r[6] = frame;
    ctx.r[7] = count;
    ctx.r[8] = count;
    ctx.lr = 0x035869CCu;
    sub_03585C8C(ctx, base);
    PPC_CHECK_RETURN(0x035869CCu);

    if (!(frac < ppc::load_single(PPC_LOAD_U32(0x10179F28u)))) {
        ctx.r[3] = tmp + 3072;
        ctx.r[4] = hdr;
        ctx.r[5] = flags;
        ctx.r[6] = frame + 1;
        ctx.r[7] = count;
        ctx.r[8] = count;
        ctx.lr = 0x03586E30u;
        sub_03585C8C(ctx, base);
        PPC_CHECK_RETURN(0x03586E30u);
        ctx.f[1].ps0 = frac;
        ctx.r[3] = out;
        ctx.r[4] = tmp;
        ctx.r[5] = tmp + 3072;
        ctx.r[6] = flags;
        ctx.r[7] = count;
        ctx.lr = 0x03586E4Cu;
        sub_0358A90C(ctx, base);
        PPC_CHECK_RETURN(0x03586E4Cu);
    } else {
        const uint32_t zb = ppc::store_single(ppc::load_single(PPC_LOAD_U32(0x10179F08u))); // stfs f30
        const uint32_t ob = ppc::store_single(one);                                          // stfs f29
        const double k2 = ppc::round_25bit(ppc::load_single(PPC_LOAD_U32(0x10179F0Cu)));
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t src = tmp + i * 12;
            const uint32_t dst = out + i * 16;
            const double x = ppc::load_single(PPC_LOAD_U32(src));
            if (!fl[i]) {
                PPC_STORE_U32(dst, ppc::store_single(x));
                PPC_STORE_U32(dst + 4, ppc::store_single(ppc::load_single(PPC_LOAD_U32(src + 4))));
                PPC_STORE_U32(dst + 8, ppc::store_single(ppc::load_single(PPC_LOAD_U32(src + 8))));
                PPC_STORE_U32(dst + 12, ob);
                continue;
            }
            // 030F8B28 -> a, 030F8B48 -> b, each on f1.ps0.
            ctx.f[1].ps0 = x;
            sub_0913A678(ctx, base);
            const double ax = ctx.f[1].ps0;
            ctx.f[1].ps0 = x;
            sub_0913AE60(ctx, base);
            const double bx = ctx.f[1].ps0;
            const double y = ppc::load_single(PPC_LOAD_U32(src + 4));
            ctx.f[1].ps0 = y;
            sub_0913A678(ctx, base);
            const double ay = ctx.f[1].ps0;
            ctx.f[1].ps0 = y;
            sub_0913AE60(ctx, base);
            const double by = ctx.f[1].ps0;
            // The two 4x4 matrices as the words the original stores (identity from K08/K04).
            const uint32_t A[16] = {ob, zb, zb, zb, zb, ppc::store_single(bx), ppc::store_single(ax), zb,
                                    zb, neg_single_word(ax), ppc::store_single(bx), zb, zb, zb, zb, ob};
            const uint32_t B[16] = {ppc::store_single(by), zb, neg_single_word(ay), zb, zb, ob, zb, zb,
                                    ppc::store_single(ay), zb, ppc::store_single(by), zb, zb, zb, zb, ob};
            // Row 2 of the product, lane by lane as the ps_muls0/ps_madds1/ps_madds0 chain computes it.
            const double a8 = ppc::round_25bit(ppc::load_single(A[8]));
            const double a9 = ppc::load_single(A[9]);
            const double a10 = ppc::load_single(A[10]);
            const double a11 = ppc::load_single(A[11]);
            double c2[4];
            for (int j = 0; j < 4; ++j) {
                double v = ppc::round_single(ppc::mul(ppc::load_single(B[j]), a8));
                v = ppc::round_single(ppc::madd<true, false>(ppc::load_single(B[4 + j]), a9, v));
                v = ppc::round_single(ppc::madd<true, false>(ppc::load_single(B[8 + j]), a10, v));
                v = ppc::round_single(ppc::madd<true, false>(ppc::load_single(B[12 + j]), a11, v));
                c2[j] = ps_rt(v); // psq_st into the product, psq_l back
            }
            const double z = ppc::load_single(PPC_LOAD_U32(src + 8));
            const double zh = ppc::round_single(ppc::mul(z, k2));
            ctx.f[1].ps1 = ppc::load_single(B[3]); // psq_l f1 left this in ps1
            ctx.f[1].ps0 = zh;
            sub_0913A678(ctx, base);
            const double s25 = ppc::round_25bit(ctx.f[1].ps0);
            ctx.f[1].ps0 = zh;
            sub_0913AE60(ctx, base);
            const double cz = ctx.f[1].ps0;
            for (int j = 0; j < 3; ++j) {
                const double q = ppc::round_single(ppc::mul(c2[j], s25));
                PPC_STORE_U32(dst + 4 * j, ppc::store_single_ftz(ps_rt(q)));
            }
            PPC_STORE_U32(dst + 12, ppc::store_single(cz));
        }
    }
    if (neg != 0) {
        const double v8 = ppc::load_single(PPC_LOAD_U32(out + 8));
        const double v24 = ppc::load_single(PPC_LOAD_U32(out + 24));
        PPC_STORE_U32(out + 8, neg_single_word(v8));
        PPC_STORE_U32(out + 24, neg_single_word(v24));
    }
    for (int i = 0; i < 9; ++i) {
        ctx.f[23 + i].ps0 = e0[i];
        ctx.f[23 + i].ps1 = ppc::load_single(ppc::store_single(e1[i]));
    }
    ctx.r[1] = sp;
    ctx.r[11] = sp;
    ctx.r[0] = lr;
    ctx.lr = lr;
    ctx.r[3] = count;
    return true;
}

// The original on a copy of ctx, then the native; compares r0, r1, r3, r11, r13..r31, LR, f14..f31 and out.
[[gnu::cold, gnu::noinline]] void hotcheck_035866BC(::cafe::PPCContext& ctx, uint8_t* base) {
    HotCheckStats& s = g_hc_035866BC;
    const uint32_t out = ctx.r[4];
    const uint32_t type = PPC_LOAD_U8(ctx.r[3] + 1);
    const uint32_t cnt = PPC_LOAD_U16(ctx.r[3] + 2);
    uint32_t len = (type == 100 && cnt < 256) ? cnt * 16 : 0;
    if (len < 28) len = 28; // the negate flag writes out+8 and out+24
    const uint32_t neg_in = ctx.r[5];
    const double t_in = ctx.f[1].ps0;
    std::unique_ptr<uint8_t[]> before(new uint8_t[len]);
    std::unique_ptr<uint8_t[]> ref(new uint8_t[len]);
    std::memcpy(before.get(), base + out, len);
    ::cafe::PPCContext rc = ctx;
    sub_035866BC_orig(rc, base);
    std::memcpy(ref.get(), base + out, len);
    std::memcpy(base + out, before.get(), len);
    if (!native_035866BC(ctx, base)) sub_035866BC_orig(ctx, base);
    bool ok = rc.lr == ctx.lr && rc.r[0] == ctx.r[0] && rc.r[1] == ctx.r[1] && rc.r[3] == ctx.r[3] &&
              rc.r[11] == ctx.r[11];
    for (int i = 13; i < 32; ++i) ok = ok && rc.r[i] == ctx.r[i];
    int bad_f = -1;
    for (int i = 14; i < 32; ++i) {
        if (::cafe::ppc::bits(rc.f[i].ps0) != ::cafe::ppc::bits(ctx.f[i].ps0) ||
            ::cafe::ppc::bits(rc.f[i].ps1) != ::cafe::ppc::bits(ctx.f[i].ps1)) {
            if (bad_f < 0) bad_f = i;
            ok = false;
        }
    }
    uint32_t first_bad = len;
    for (uint32_t i = 0; i < len; ++i) {
        if (ref[i] != base[out + i]) {
            first_bad = i;
            ok = false;
            break;
        }
    }
    if (!ok && s.bad.load(std::memory_order_relaxed) < 16) {
        log_regs_diff(s.name, s.calls.load(std::memory_order_relaxed), rc, ctx, nullptr, 0);
        std::fprintf(stderr, "ttt2: hotcheck   out %08X type %u tracks %u neg %u t %a: ", out, type, cnt, neg_in,
                     t_in);
        if (first_bad < len) {
            const uint32_t w = first_bad & ~3u;
            std::fprintf(stderr, "first diff at +%u: orig %02X%02X%02X%02X nat %02X%02X%02X%02X\n", first_bad, ref[w],
                         ref[w + 1], ref[w + 2], ref[w + 3], base[out + w], base[out + w + 1], base[out + w + 2],
                         base[out + w + 3]);
        } else if (bad_f >= 0) {
            std::fprintf(stderr, "out equal; f%d orig %016llX/%016llX nat %016llX/%016llX\n", bad_f,
                         static_cast<unsigned long long>(::cafe::ppc::bits(rc.f[bad_f].ps0)),
                         static_cast<unsigned long long>(::cafe::ppc::bits(rc.f[bad_f].ps1)),
                         static_cast<unsigned long long>(::cafe::ppc::bits(ctx.f[bad_f].ps0)),
                         static_cast<unsigned long long>(::cafe::ppc::bits(ctx.f[bad_f].ps1)));
        } else {
            std::fprintf(stderr, "out and fprs equal\n");
        }
    }
    hotcheck_result(s, ok);
}

} // namespace

PPC_FUNC(sub_035866BC) {
    const int32_t every = hotcheck_every();
    if (__builtin_expect(every != 0, 0) && hotcheck_pick(g_hc_035866BC, every)) {
        hotcheck_035866BC(ctx, base);
        return;
    }
    if (!native_035866BC(ctx, base)) sub_035866BC_orig(ctx, base);
}

// Helpers of the natives that nx/tools/gen_local_stack.py generates (S2-I, S3-A, S3-C, S3-D, S3-F).
#if __has_include("nx_gen_0358ED04.inc") || __has_include("nx_gen_08C171E4.inc") || \
    __has_include("nx_gen_08BDE41C.inc") || __has_include("nx_gen_08C2ECA0.inc") || \
    __has_include("nx_gen_08C343B4.inc")
namespace {

// The local stack window: one host-order uint32_t per guest word; 64-bit values as two big-endian words.
[[gnu::always_inline]] inline uint32_t ls_ld16(const uint32_t* ls, int w, int off) {
    return (ls[w] >> ((2 - off) * 8)) & 0xFFFFu;
}
[[gnu::always_inline]] inline uint64_t ls_ld64(const uint32_t* ls, int w) {
    return (static_cast<uint64_t>(ls[w]) << 32) | ls[w + 1];
}
[[gnu::always_inline]] inline void ls_st64(uint32_t* ls, int w, uint64_t v) {
    ls[w] = static_cast<uint32_t>(v >> 32);
    ls[w + 1] = static_cast<uint32_t>(v);
}
[[gnu::always_inline]] inline void ls_st32(uint32_t* ls, int w, uint32_t v) { ls[w] = v; }
// psq_l / psq_st with W = 0 through a float GQR0 (checked before the body runs).
[[gnu::always_inline]] inline void ls_psq_load(::cafe::PPCContext& c, const uint32_t* ls, int f, int w) {
    c.f[f].ps0 = ::cafe::ppc::load_single(ls[w]);
    c.f[f].ps1 = ::cafe::ppc::load_single(ls[w + 1]);
}
[[gnu::always_inline]] inline void ls_psq_store(const ::cafe::PPCContext& c, uint32_t* ls, int f, int w) {
    ls[w] = ::cafe::ppc::store_single_ftz(c.f[f].ps0);
    ls[w + 1] = ::cafe::ppc::store_single_ftz(c.f[f].ps1);
}
// S3-A: W = 1 (ps0 only; a load sets ps1 to 1.0).
[[gnu::always_inline]] inline void ls_psq_load1(::cafe::PPCContext& c, const uint32_t* ls, int f, int w) {
    c.f[f].ps0 = ::cafe::ppc::load_single(ls[w]);
    c.f[f].ps1 = 1.0;
}
[[gnu::always_inline]] inline void ls_psq_store1(const ::cafe::PPCContext& c, uint32_t* ls, int f, int w) {
    ls[w] = ::cafe::ppc::store_single_ftz(c.f[f].ps0);
}
// S3-H: guest-memory psq_l / psq_st with float GQR0 (verified at entry; 0 writes to gqr[0] in the title).
// Avoids the cold branch + noinline psq_*_quantized(L, ...) call at every guest psq access.
[[gnu::always_inline]] inline void ls_guest_psq_load(::cafe::PPCContext& c, const uint8_t* base, int f, uint32_t ea) {
    c.f[f].ps0 = ::cafe::ppc::load_single(::cafe::ppc::ld32(base, ea));
    c.f[f].ps1 = ::cafe::ppc::load_single(::cafe::ppc::ld32(base, ea + 4));
}
[[gnu::always_inline]] inline void ls_guest_psq_store(const ::cafe::PPCContext& c, uint8_t* base, int f, uint32_t ea) {
    ::cafe::ppc::st32(base, ea, ::cafe::ppc::store_single_ftz(c.f[f].ps0));
    ::cafe::ppc::st32(base, ea + 4, ::cafe::ppc::store_single_ftz(c.f[f].ps1));
}
[[gnu::always_inline]] inline void ls_guest_psq_load1(::cafe::PPCContext& c, const uint8_t* base, int f, uint32_t ea) {
    c.f[f].ps0 = ::cafe::ppc::load_single(::cafe::ppc::ld32(base, ea));
    c.f[f].ps1 = 1.0;
}
[[gnu::always_inline]] inline void ls_guest_psq_store1(const ::cafe::PPCContext& c, uint8_t* base, int f, uint32_t ea) {
    ::cafe::ppc::st32(base, ea, ::cafe::ppc::store_single_ftz(c.f[f].ps0));
}

} // namespace
#endif

// S2-I: native sub_0358ED04, the other animation sampler (0.57 % self / 0.86 % incl. of the main thread in
// Barcelona, local/prof/s2h-bcn-consola/). r3 = out (16 B per track), r4 = anim {.., u16 count at +4, ..},
// r5, f1 = time. It decodes one or two frames with 0358E8FC and, per track, builds Rx, Ry and Rz on the
// stack, multiplies them with paired singles and interpolates the quaternions (nlerp with frsqrte and
// three Newton steps); ~300 stack accesses per track, which is where its self time goes.
// The body is NOT written here: nx/tools/gen_local_stack.py translates the generated sub_0358ED04_orig
// mechanically into local/gen/nx_gen_0358ED04.inc (game-derived, never in git) with the same ppc:: ops,
// the registers in a local copy of the context, the first 2736 B of its frame in a local array (except the
// words a callee or a read-before-write could see, which stay in guest memory), the lfdu/stfdu copy loops
// unrolled and 030F8B28/030F8B48 replaced by the P9 sin/cos they jump to. Without the .inc (or with a
// quantized GQR0) the original runs.
#if __has_include("nx_gen_0358ED04.inc")
extern "C" void sub_0358ED04_orig(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);
extern "C" void sub_0358E8FC(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);

namespace {

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-variable"
#pragma GCC diagnostic ignored "-Wunused-label"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#include "nx_gen_0358ED04.inc"
#pragma GCC diagnostic pop

HotCheckStats g_hc_0358ED04{"0358ED04"};

[[gnu::always_inline]] inline void native_0358ED04(::cafe::PPCContext& ctx, uint8_t* base) {
    if (__builtin_expect((ctx.gqr[0] & 0x00040004u) != 0, 0)) {
        sub_0358ED04_orig(ctx, base);
        return;
    }
    gen_0358ED04(ctx, base);
}

// The original on a copy of ctx, then the native; compares every GPR, both halves of every FPR, CR, LR,
// CTR, XER and the output (16 B per track).
[[gnu::cold, gnu::noinline]] void hotcheck_0358ED04(::cafe::PPCContext& ctx, uint8_t* base) {
    HotCheckStats& s = g_hc_0358ED04;
    const uint32_t out = ctx.r[3];
    const uint32_t cnt = PPC_LOAD_U16(ctx.r[4] + 4);
    const uint32_t len = cnt <= 4096 ? cnt * 16 : 0;
    const double t_in = ctx.f[1].ps0;
    std::unique_ptr<uint8_t[]> before(new uint8_t[len + 1]);
    std::unique_ptr<uint8_t[]> ref(new uint8_t[len + 1]);
    std::memcpy(before.get(), base + out, len);
    ::cafe::PPCContext rc = ctx;
    sub_0358ED04_orig(rc, base);
    std::memcpy(ref.get(), base + out, len);
    std::memcpy(base + out, before.get(), len);
    native_0358ED04(ctx, base);
    // R1 (G165): with the register diet, _orig leaves CR0/CR1, CTR and XER[CA] in locals (dead at return by the
    // whole-program liveness), so only CR2-CR7 and XER[SO/OV] are still compared.
    bool ok = rc.lr == ctx.lr && rc.xer_so == ctx.xer_so && rc.xer_ov == ctx.xer_ov &&
              std::memcmp(rc.cr + 2, ctx.cr + 2, sizeof rc.cr - 2 * sizeof rc.cr[0]) == 0;
    for (int i = 0; i < 32; ++i) ok = ok && rc.r[i] == ctx.r[i];
    int bad_f = -1;
    for (int i = 0; i < 32; ++i) {
        if (::cafe::ppc::bits(rc.f[i].ps0) != ::cafe::ppc::bits(ctx.f[i].ps0) ||
            ::cafe::ppc::bits(rc.f[i].ps1) != ::cafe::ppc::bits(ctx.f[i].ps1)) {
            if (bad_f < 0) bad_f = i;
            ok = false;
        }
    }
    uint32_t first_bad = len;
    for (uint32_t i = 0; i < len; ++i) {
        if (ref[i] != base[out + i]) {
            first_bad = i;
            ok = false;
            break;
        }
    }
    if (!ok && s.bad.load(std::memory_order_relaxed) < 16) {
        log_regs_diff(s.name, s.calls.load(std::memory_order_relaxed), rc, ctx, nullptr, 0);
        std::fprintf(stderr, "ttt2: hotcheck   out %08X tracks %u t %a ctr %08X/%08X cr %s: ", out, cnt, t_in, rc.ctr,
                     ctx.ctr, std::memcmp(rc.cr, ctx.cr, sizeof rc.cr) == 0 ? "eq" : "DIFF");
        if (first_bad < len) {
            const uint32_t w = first_bad & ~3u;
            std::fprintf(stderr, "first diff at +%u: orig %02X%02X%02X%02X nat %02X%02X%02X%02X\n", first_bad, ref[w],
                         ref[w + 1], ref[w + 2], ref[w + 3], base[out + w], base[out + w + 1], base[out + w + 2],
                         base[out + w + 3]);
        } else if (bad_f >= 0) {
            std::fprintf(stderr, "out equal; f%d orig %016llX/%016llX nat %016llX/%016llX\n", bad_f,
                         static_cast<unsigned long long>(::cafe::ppc::bits(rc.f[bad_f].ps0)),
                         static_cast<unsigned long long>(::cafe::ppc::bits(rc.f[bad_f].ps1)),
                         static_cast<unsigned long long>(::cafe::ppc::bits(ctx.f[bad_f].ps0)),
                         static_cast<unsigned long long>(::cafe::ppc::bits(ctx.f[bad_f].ps1)));
        } else {
            std::fprintf(stderr, "out and fprs equal\n");
        }
    }
    hotcheck_result(s, ok);
}

} // namespace

PPC_FUNC(sub_0358ED04) {
    const int32_t every = hotcheck_every();
    if (__builtin_expect(every != 0, 0) && hotcheck_pick(g_hc_0358ED04, every)) {
        hotcheck_0358ED04(ctx, base);
        return;
    }
    native_0358ED04(ctx, base);
}
#endif

// S3-B: the direct calls of sin/cos/sqrtf (P9/P12 natives) are inlined by the generator (no context copies).
// S3-A: native sub_08C171E4 (G76/G77: 10.1 % self of the main thread in Heavenly Garden, 2-3 % in Barcelona).
// Called from 08C1CE4C (the per-object update) when bit 0x100 of obj+708 is set; r3 = obj. 2716 instructions
// with 20 branches, a 4976 B frame and ~1300 psq_l/psq_st: paired-single matrix work on the stack, plus
// sin/cos/sqrtf and one call of 08C15D78. Outside the stack it writes only obj+8..+708.
// Generated like 0358ED04: nx/tools/gen_local_stack.py local/gen 08C171E4 local/gen --win 4600 (now also
// psq with W = 1) -> local/gen/nx_gen_08C171E4.inc (game-derived, never in git); 1233 accesses to the local
// window, 366 to guest memory (the object and the 48 stack words a callee or a read-before-write sees).
#if __has_include("nx_gen_08C171E4.inc")
extern "C" void sub_08C171E4_orig(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);
extern "C" void sub_08C15D78(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);
extern "C" void sub_0913A604(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);
extern "C" void sub_0913A678(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);
extern "C" void sub_0913AE60(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);

namespace {

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-variable"
#pragma GCC diagnostic ignored "-Wunused-label"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#include "nx_gen_08C171E4.inc"
#pragma GCC diagnostic pop

HotCheckStats g_hc_08C171E4{"08C171E4"};

[[gnu::always_inline]] inline void native_08C171E4(::cafe::PPCContext& ctx, uint8_t* base) {
    if (__builtin_expect((ctx.gqr[0] & 0x00040004u) != 0, 0)) {
        sub_08C171E4_orig(ctx, base);
        return;
    }
    gen_08C171E4(ctx, base);
}

// The original on a copy of ctx, then the native on the object as it was; compares every GPR, both halves of
// every FPR, CR, LR, CTR, XER and obj+0..+1024. (08C15D78 runs twice; the check is for [dev] runs only.)
[[gnu::cold, gnu::noinline]] void hotcheck_08C171E4(::cafe::PPCContext& ctx, uint8_t* base) {
    HotCheckStats& s = g_hc_08C171E4;
    constexpr uint32_t kLen = 1024;
    const uint32_t obj = ctx.r[3];
    std::unique_ptr<uint8_t[]> before(new uint8_t[kLen]);
    std::unique_ptr<uint8_t[]> ref(new uint8_t[kLen]);
    std::memcpy(before.get(), base + obj, kLen);
    ::cafe::PPCContext rc = ctx;
    sub_08C171E4_orig(rc, base);
    std::memcpy(ref.get(), base + obj, kLen);
    std::memcpy(base + obj, before.get(), kLen);
    native_08C171E4(ctx, base);
    // R1 (G165): with the register diet, _orig leaves CR0/CR1, CTR and XER[CA] in locals (dead at return by the
    // whole-program liveness), so only CR2-CR7 and XER[SO/OV] are still compared.
    bool ok = rc.lr == ctx.lr && rc.xer_so == ctx.xer_so && rc.xer_ov == ctx.xer_ov &&
              std::memcmp(rc.cr + 2, ctx.cr + 2, sizeof rc.cr - 2 * sizeof rc.cr[0]) == 0;
    for (int i = 0; i < 32; ++i) ok = ok && rc.r[i] == ctx.r[i];
    int bad_f = -1;
    for (int i = 0; i < 32; ++i) {
        if (::cafe::ppc::bits(rc.f[i].ps0) != ::cafe::ppc::bits(ctx.f[i].ps0) ||
            ::cafe::ppc::bits(rc.f[i].ps1) != ::cafe::ppc::bits(ctx.f[i].ps1)) {
            if (bad_f < 0) bad_f = i;
            ok = false;
        }
    }
    uint32_t first_bad = kLen;
    for (uint32_t i = 0; i < kLen; ++i) {
        if (ref[i] != base[obj + i]) {
            first_bad = i;
            ok = false;
            break;
        }
    }
    if (!ok && s.bad.load(std::memory_order_relaxed) < 16) {
        log_regs_diff(s.name, s.calls.load(std::memory_order_relaxed), rc, ctx, nullptr, 0);
        std::fprintf(stderr, "ttt2: hotcheck   obj %08X cr %s: ", obj,
                     std::memcmp(rc.cr, ctx.cr, sizeof rc.cr) == 0 ? "eq" : "DIFF");
        if (first_bad < kLen) {
            const uint32_t w = first_bad & ~3u;
            std::fprintf(stderr, "first diff at obj+%u: orig %02X%02X%02X%02X nat %02X%02X%02X%02X\n", first_bad, ref[w],
                         ref[w + 1], ref[w + 2], ref[w + 3], base[obj + w], base[obj + w + 1], base[obj + w + 2],
                         base[obj + w + 3]);
        } else if (bad_f >= 0) {
            std::fprintf(stderr, "object equal; f%d orig %016llX/%016llX nat %016llX/%016llX\n", bad_f,
                         static_cast<unsigned long long>(::cafe::ppc::bits(rc.f[bad_f].ps0)),
                         static_cast<unsigned long long>(::cafe::ppc::bits(rc.f[bad_f].ps1)),
                         static_cast<unsigned long long>(::cafe::ppc::bits(ctx.f[bad_f].ps0)),
                         static_cast<unsigned long long>(::cafe::ppc::bits(ctx.f[bad_f].ps1)));
        } else {
            std::fprintf(stderr, "object and fprs equal\n");
        }
    }
    hotcheck_result(s, ok);
}

} // namespace

PPC_FUNC(sub_08C171E4) {
    const int32_t every = hotcheck_every();
    if (__builtin_expect(every != 0, 0) && hotcheck_pick(g_hc_08C171E4, every)) {
        hotcheck_08C171E4(ctx, base);
        return;
    }
    native_08C171E4(ctx, base);
}
#endif

// S3-C: native sub_08BDE41C (G79/G81: 0.92-0.98 % self of the main thread in Heavenly Garden).
// r3 = obj (saved in r31); 837 instructions, 2416 B frame, paired-single matrix work on the stack plus 6x sin
// and 6x cos (all inlined by gen_local_stack.py S3-B: 0 external calls, 0 context copies). Outside the stack it
// writes only obj+428..+512 (stw +428/+432/+436 and 8x psq_st +448..+504).
// Generated with: python -I nx/tools/gen_local_stack.py local/gen 08BDE41C local/gen --win 2256
// -> local/gen/nx_gen_08BDE41C.inc (game-derived, never in git); 482 accesses to the local window, 87 to guest
// memory (0 words of the window left in guest memory).
#if __has_include("nx_gen_08BDE41C.inc")
extern "C" void sub_08BDE41C_orig(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);

namespace {

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-variable"
#pragma GCC diagnostic ignored "-Wunused-label"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#include "nx_gen_08BDE41C.inc"
#pragma GCC diagnostic pop

HotCheckStats g_hc_08BDE41C{"08BDE41C"};

[[gnu::always_inline]] inline void native_08BDE41C(::cafe::PPCContext& ctx, uint8_t* base) {
    if (__builtin_expect((ctx.gqr[0] & 0x00040004u) != 0, 0)) {
        sub_08BDE41C_orig(ctx, base);
        return;
    }
    gen_08BDE41C(ctx, base);
}

// The original on a copy of ctx, then the native on the object as it was; compares every GPR, both halves of
// every FPR, CR, LR, CTR, XER and obj+0..+512 (writes are in obj+428..+512).
[[gnu::cold, gnu::noinline]] void hotcheck_08BDE41C(::cafe::PPCContext& ctx, uint8_t* base) {
    HotCheckStats& s = g_hc_08BDE41C;
    constexpr uint32_t kLen = 512;
    const uint32_t obj = ctx.r[3];
    std::unique_ptr<uint8_t[]> before(new uint8_t[kLen]);
    std::unique_ptr<uint8_t[]> ref(new uint8_t[kLen]);
    std::memcpy(before.get(), base + obj, kLen);
    ::cafe::PPCContext rc = ctx;
    sub_08BDE41C_orig(rc, base);
    std::memcpy(ref.get(), base + obj, kLen);
    std::memcpy(base + obj, before.get(), kLen);
    native_08BDE41C(ctx, base);
    // R1 (G165): with the register diet, _orig leaves CR0/CR1, CTR and XER[CA] in locals (dead at return by the
    // whole-program liveness), so only CR2-CR7 and XER[SO/OV] are still compared.
    bool ok = rc.lr == ctx.lr && rc.xer_so == ctx.xer_so && rc.xer_ov == ctx.xer_ov &&
              std::memcmp(rc.cr + 2, ctx.cr + 2, sizeof rc.cr - 2 * sizeof rc.cr[0]) == 0;
    for (int i = 0; i < 32; ++i) ok = ok && rc.r[i] == ctx.r[i];
    int bad_f = -1;
    for (int i = 0; i < 32; ++i) {
        if (::cafe::ppc::bits(rc.f[i].ps0) != ::cafe::ppc::bits(ctx.f[i].ps0) ||
            ::cafe::ppc::bits(rc.f[i].ps1) != ::cafe::ppc::bits(ctx.f[i].ps1)) {
            if (bad_f < 0) bad_f = i;
            ok = false;
        }
    }
    uint32_t first_bad = kLen;
    for (uint32_t i = 0; i < kLen; ++i) {
        if (ref[i] != base[obj + i]) {
            first_bad = i;
            ok = false;
            break;
        }
    }
    if (!ok && s.bad.load(std::memory_order_relaxed) < 16) {
        log_regs_diff(s.name, s.calls.load(std::memory_order_relaxed), rc, ctx, nullptr, 0);
        std::fprintf(stderr, "ttt2: hotcheck   obj %08X cr %s: ", obj,
                     std::memcmp(rc.cr, ctx.cr, sizeof rc.cr) == 0 ? "eq" : "DIFF");
        if (first_bad < kLen) {
            const uint32_t w = first_bad & ~3u;
            std::fprintf(stderr, "first diff at obj+%u: orig %02X%02X%02X%02X nat %02X%02X%02X%02X\n", first_bad, ref[w],
                         ref[w + 1], ref[w + 2], ref[w + 3], base[obj + w], base[obj + w + 1], base[obj + w + 2],
                         base[obj + w + 3]);
        } else if (bad_f >= 0) {
            std::fprintf(stderr, "object equal; f%d orig %016llX/%016llX nat %016llX/%016llX\n", bad_f,
                         static_cast<unsigned long long>(::cafe::ppc::bits(rc.f[bad_f].ps0)),
                         static_cast<unsigned long long>(::cafe::ppc::bits(rc.f[bad_f].ps1)),
                         static_cast<unsigned long long>(::cafe::ppc::bits(ctx.f[bad_f].ps0)),
                         static_cast<unsigned long long>(::cafe::ppc::bits(ctx.f[bad_f].ps1)));
        } else {
            std::fprintf(stderr, "object and fprs equal\n");
        }
    }
    hotcheck_result(s, ok);
}

} // namespace

PPC_FUNC(sub_08BDE41C) {
    const int32_t every = hotcheck_every();
    if (__builtin_expect(every != 0, 0) && hotcheck_pick(g_hc_08BDE41C, every)) {
        hotcheck_08BDE41C(ctx, base);
        return;
    }
    native_08BDE41C(ctx, base);
}
#endif

// S3-D: native sub_08C2ECA0 (G83: 2.92 % self / 3.83 % incl. of the main thread in Heavenly Garden — #3 hotspot).
// r3 = obj (saved in r27), r4..r6 = inputs; 3397 instructions, 4496 B frame, ~1196 psq_l/psq_st (all GQR0),
// plus sin/cos/sqrtf/atan2f (all inlined by gen_local_stack.py S3-B/S3-D) and 7 callees. Outside the stack it
// writes only obj+0..+568 (r27).
// Generated with: python -I nx/tools/gen_local_stack.py local/gen 08C2ECA0 local/gen --win 4160
// -> local/gen/nx_gen_08C2ECA0.inc (game-derived, never in git); 1197 accesses to the local window, 512 to guest
// memory (win=4160 keeps 08C28F94's stack matrix args at +4176/+4192 in guest memory).
#if __has_include("nx_gen_08C2ECA0.inc")
extern "C" void sub_08C2ECA0_orig(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);
extern "C" void sub_08BE7C18(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);
extern "C" void sub_08C24D00(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);
extern "C" void sub_08C250E8(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);
extern "C" void sub_08C25794(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);
extern "C" void sub_08C25B7C(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);
extern "C" void sub_08C28E6C(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);
extern "C" void sub_08C28F94(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);

namespace {

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-variable"
#pragma GCC diagnostic ignored "-Wunused-label"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#include "nx_gen_08C2ECA0.inc"
#pragma GCC diagnostic pop

HotCheckStats g_hc_08C2ECA0{"08C2ECA0"};

[[gnu::always_inline]] inline void native_08C2ECA0(::cafe::PPCContext& ctx, uint8_t* base) {
    if (__builtin_expect((ctx.gqr[0] & 0x00040004u) != 0, 0)) {
        sub_08C2ECA0_orig(ctx, base);
        return;
    }
    gen_08C2ECA0(ctx, base);
}

// The original on a copy of ctx, then the native on the object as it was; compares every GPR, both halves of
// every FPR, CR, LR, CTR, XER and obj+0..+1024 (writes are in obj+0..+568). For [dev] runs only.
[[gnu::cold, gnu::noinline]] void hotcheck_08C2ECA0(::cafe::PPCContext& ctx, uint8_t* base) {
    HotCheckStats& s = g_hc_08C2ECA0;
    constexpr uint32_t kLen = 1024;
    const uint32_t obj = ctx.r[3];
    std::unique_ptr<uint8_t[]> before(new uint8_t[kLen]);
    std::unique_ptr<uint8_t[]> ref(new uint8_t[kLen]);
    std::memcpy(before.get(), base + obj, kLen);
    ::cafe::PPCContext rc = ctx;
    sub_08C2ECA0_orig(rc, base);
    std::memcpy(ref.get(), base + obj, kLen);
    std::memcpy(base + obj, before.get(), kLen);
    native_08C2ECA0(ctx, base);
    // R1 (G165): with the register diet, _orig leaves CR0/CR1, CTR and XER[CA] in locals (dead at return by the
    // whole-program liveness), so only CR2-CR7 and XER[SO/OV] are still compared.
    bool ok = rc.lr == ctx.lr && rc.xer_so == ctx.xer_so && rc.xer_ov == ctx.xer_ov &&
              std::memcmp(rc.cr + 2, ctx.cr + 2, sizeof rc.cr - 2 * sizeof rc.cr[0]) == 0;
    for (int i = 0; i < 32; ++i) ok = ok && rc.r[i] == ctx.r[i];
    int bad_f = -1;
    for (int i = 0; i < 32; ++i) {
        if (::cafe::ppc::bits(rc.f[i].ps0) != ::cafe::ppc::bits(ctx.f[i].ps0) ||
            ::cafe::ppc::bits(rc.f[i].ps1) != ::cafe::ppc::bits(ctx.f[i].ps1)) {
            if (bad_f < 0) bad_f = i;
            ok = false;
        }
    }
    uint32_t first_bad = kLen;
    for (uint32_t i = 0; i < kLen; ++i) {
        if (ref[i] != base[obj + i]) {
            first_bad = i;
            ok = false;
            break;
        }
    }
    if (!ok && s.bad.load(std::memory_order_relaxed) < 16) {
        log_regs_diff(s.name, s.calls.load(std::memory_order_relaxed), rc, ctx, nullptr, 0);
        std::fprintf(stderr, "ttt2: hotcheck   obj %08X cr %s: ", obj,
                     std::memcmp(rc.cr, ctx.cr, sizeof rc.cr) == 0 ? "eq" : "DIFF");
        if (first_bad < kLen) {
            const uint32_t w = first_bad & ~3u;
            std::fprintf(stderr, "first diff at obj+%u: orig %02X%02X%02X%02X nat %02X%02X%02X%02X\n", first_bad, ref[w],
                         ref[w + 1], ref[w + 2], ref[w + 3], base[obj + w], base[obj + w + 1], base[obj + w + 2],
                         base[obj + w + 3]);
        } else if (bad_f >= 0) {
            std::fprintf(stderr, "object equal; f%d orig %016llX/%016llX nat %016llX/%016llX\n", bad_f,
                         static_cast<unsigned long long>(::cafe::ppc::bits(rc.f[bad_f].ps0)),
                         static_cast<unsigned long long>(::cafe::ppc::bits(rc.f[bad_f].ps1)),
                         static_cast<unsigned long long>(::cafe::ppc::bits(ctx.f[bad_f].ps0)),
                         static_cast<unsigned long long>(::cafe::ppc::bits(ctx.f[bad_f].ps1)));
        } else {
            std::fprintf(stderr, "object and fprs equal\n");
        }
    }
    hotcheck_result(s, ok);
}

} // namespace

PPC_FUNC(sub_08C2ECA0) {
    const int32_t every = hotcheck_every();
    if (__builtin_expect(every != 0, 0) && hotcheck_pick(g_hc_08C2ECA0, every)) {
        hotcheck_08C2ECA0(ctx, base);
        return;
    }
    native_08C2ECA0(ctx, base);
}
#endif

// S3-F: native sub_08C343B4 (G87: 1.46 % self / 2.03 % incl. of the main thread in Heavenly Garden).
// 2162 instructions, 3944-byte frame, writes only obj+0..+498 outside the stack; 6 math/bone callees.
// Generated with: python -I nx/tools/gen_local_stack.py local/gen 08C343B4 local/gen --win 3680
// -> local/gen/nx_gen_08C343B4.inc (game-derived, never in git); 1065 accesses to the local window, 237 to guest
// memory (win=3680 keeps 08C28F94's output matrix at +3680..+3743 in guest memory).
#if __has_include("nx_gen_08C343B4.inc")
extern "C" void sub_08C343B4_orig(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);
extern "C" void sub_08C24D00(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);
extern "C" void sub_08C250E8(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);
extern "C" void sub_08C25794(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);
extern "C" void sub_08C25B7C(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);
extern "C" void sub_08C28E6C(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);
extern "C" void sub_08C28F94(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);

namespace {

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-variable"
#pragma GCC diagnostic ignored "-Wunused-label"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#include "nx_gen_08C343B4.inc"
#pragma GCC diagnostic pop

HotCheckStats g_hc_08C343B4{"08C343B4"};

[[gnu::always_inline]] inline void native_08C343B4(::cafe::PPCContext& ctx, uint8_t* base) {
    if (__builtin_expect((ctx.gqr[0] & 0x00040004u) != 0, 0)) {
        sub_08C343B4_orig(ctx, base);
        return;
    }
    gen_08C343B4(ctx, base);
}

// The original on a copy of ctx, then the native on the object as it was; compares every GPR, both halves of
// every FPR, CR, LR, CTR, XER and obj+0..+1024 (writes are in obj+0..+498). For [dev] runs only.
[[gnu::cold, gnu::noinline]] void hotcheck_08C343B4(::cafe::PPCContext& ctx, uint8_t* base) {
    HotCheckStats& s = g_hc_08C343B4;
    constexpr uint32_t kLen = 1024;
    const uint32_t obj = ctx.r[3];
    std::unique_ptr<uint8_t[]> before(new uint8_t[kLen]);
    std::unique_ptr<uint8_t[]> ref(new uint8_t[kLen]);
    std::memcpy(before.get(), base + obj, kLen);
    ::cafe::PPCContext rc = ctx;
    sub_08C343B4_orig(rc, base);
    std::memcpy(ref.get(), base + obj, kLen);
    std::memcpy(base + obj, before.get(), kLen);
    native_08C343B4(ctx, base);
    // R1 (G165): with the register diet, _orig leaves CR0/CR1, CTR and XER[CA] in locals (dead at return by the
    // whole-program liveness), so only CR2-CR7 and XER[SO/OV] are still compared.
    bool ok = rc.lr == ctx.lr && rc.xer_so == ctx.xer_so && rc.xer_ov == ctx.xer_ov &&
              std::memcmp(rc.cr + 2, ctx.cr + 2, sizeof rc.cr - 2 * sizeof rc.cr[0]) == 0;
    for (int i = 0; i < 32; ++i) ok = ok && rc.r[i] == ctx.r[i];
    int bad_f = -1;
    for (int i = 0; i < 32; ++i) {
        if (::cafe::ppc::bits(rc.f[i].ps0) != ::cafe::ppc::bits(ctx.f[i].ps0) ||
            ::cafe::ppc::bits(rc.f[i].ps1) != ::cafe::ppc::bits(ctx.f[i].ps1)) {
            if (bad_f < 0) bad_f = i;
            ok = false;
        }
    }
    uint32_t first_bad = kLen;
    for (uint32_t i = 0; i < kLen; ++i) {
        if (ref[i] != base[obj + i]) {
            first_bad = i;
            ok = false;
            break;
        }
    }
    if (!ok && s.bad.load(std::memory_order_relaxed) < 16) {
        log_regs_diff(s.name, s.calls.load(std::memory_order_relaxed), rc, ctx, nullptr, 0);
        std::fprintf(stderr, "ttt2: hotcheck   obj %08X cr %s: ", obj,
                     std::memcmp(rc.cr, ctx.cr, sizeof rc.cr) == 0 ? "eq" : "DIFF");
        if (first_bad < kLen) {
            const uint32_t w = first_bad & ~3u;
            std::fprintf(stderr, "first diff at obj+%u: orig %02X%02X%02X%02X nat %02X%02X%02X%02X\n", first_bad, ref[w],
                         ref[w + 1], ref[w + 2], ref[w + 3], base[obj + w], base[obj + w + 1], base[obj + w + 2],
                         base[obj + w + 3]);
        } else if (bad_f >= 0) {
            std::fprintf(stderr, "object equal; f%d orig %016llX/%016llX nat %016llX/%016llX\n", bad_f,
                         static_cast<unsigned long long>(::cafe::ppc::bits(rc.f[bad_f].ps0)),
                         static_cast<unsigned long long>(::cafe::ppc::bits(rc.f[bad_f].ps1)),
                         static_cast<unsigned long long>(::cafe::ppc::bits(ctx.f[bad_f].ps0)),
                         static_cast<unsigned long long>(::cafe::ppc::bits(ctx.f[bad_f].ps1)));
        } else {
            std::fprintf(stderr, "object and fprs equal\n");
        }
    }
    hotcheck_result(s, ok);
}

} // namespace

PPC_FUNC(sub_08C343B4) {
    const int32_t every = hotcheck_every();
    if (__builtin_expect(every != 0, 0) && hotcheck_pick(g_hc_08C343B4, every)) {
        hotcheck_08C343B4(ctx, base);
        return;
    }
    native_08C343B4(ctx, base);
}
#endif

// S2-J: frame trace marks around NU::CommandManager's fence (G40/G41), for TTT2_NX_FRAME_TRACE. Each wrapper
// calls the original unchanged; with the variable unset, the cost is one relaxed load per call.
//   - sub_089C4020 (vtable+140): the main thread waits for the worker to free the fence.
//   - sub_089C4010 (vtable+132): the main thread launches the worker.
//   - sub_089F0840 called from 089C474C (LR 089C4750): the worker waits for work, then wakes.
//   - sub_089F07BC called from 089C4784 (LR 089C4788): the worker frees the fence.
// Event numbers as in runtime/src/host/switch/frametrace.h.
extern "C" void sub_089C4020_orig(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);
extern "C" void sub_089C4010_orig(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);
extern "C" void sub_089F0840_orig(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);
extern "C" void sub_089F07BC_orig(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);

namespace cafe::host::nx {
extern std::atomic<bool> g_ft_on;
void ft_record(uint16_t id, uint32_t arg);
} // namespace cafe::host::nx

namespace {
inline void nx_ft(uint16_t id, uint32_t arg) {
    if (::cafe::host::nx::g_ft_on.load(std::memory_order_relaxed)) [[unlikely]] ::cafe::host::nx::ft_record(id, arg);
}
} // namespace

PPC_FUNC(sub_089C4020) {
    nx_ft(1, ctx.r[3]); // kFtMainFenceBegin
    sub_089C4020_orig(ctx, base);
    nx_ft(2, 0); // kFtMainFenceEnd
}

PPC_FUNC(sub_089C4010) {
    nx_ft(3, ctx.r[3]); // kFtMainKick
    sub_089C4010_orig(ctx, base);
}

PPC_FUNC(sub_089F0840) {
    const bool worker = ctx.lr == 0x089C4750u;
    if (worker) nx_ft(4, ctx.r[5]); // kFtWorkerWaitBegin
    sub_089F0840_orig(ctx, base);
    if (worker) nx_ft(5, 0); // kFtWorkerWake
}

PPC_FUNC(sub_089F07BC) {
    if (ctx.lr == 0x089C4788u) nx_ft(6, ctx.r[5]); // kFtWorkerRelease
    sub_089F07BC_orig(ctx, base);
}

#ifdef __SWITCH__
// S3-R: native PostFilter mask (Wii U equivalent of X360 sub_8239A968 from tekken-tag-tournament-2-pc).
// sub_04E944B0(obj, r4 = effects asked for) returns in r3 the effects that are active; the dispatcher after
// 0x04E94704 runs one pass per bit and also picks its render-target chain from bit 0x04 (G117).
// Bits: 0x01 DoF, 0x02 HeatHaze, 0x04 Glare/Bloom, 0x08 SNN, 0x10 SunShafts.
// S3-W: 0x04 is never cleared: without it the title composes the 3D scene black in most stages (G116, G119).
// S3-U: the NearPower/FarPower scaling hooks (sub_04F0E2D4 / sub_04F0E40C) are gone: they only changed the
// blur strength, never what is drawn (G115: same FPS and draws at every level).
extern "C" void sub_04E944B0_orig(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);

PPC_FUNC(sub_04E944B0) {
    sub_04E944B0_orig(ctx, base);
    const auto& st = ::cafe::host::nx::debug_state();
    if (!st.light_shafts_enabled.load(std::memory_order_relaxed)) ctx.r[3] &= ~0x10u;
    if (!st.heat_haze_enabled.load(std::memory_order_relaxed)) ctx.r[3] &= ~0x02u;
    if (!st.dof_enabled.load(std::memory_order_relaxed)) ctx.r[3] &= ~0x01u;
}

// S3-R: StageParticleMT weather/stage emitter jobs (Wii U equivalents of X360 sub_823E6B38/B80/BC8
// from tekken-tag-tournament-2-pc). When weather_enabled is false, skip only per-frame updates
// (*(work + 552) == 1) and mark job done (*(job + 20) = 1), preserving stage-load warm-up so
// toggling Weather back ON mid-match works cleanly.
extern "C" void sub_05503FBC_orig(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);
extern "C" void sub_05504048_orig(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);
extern "C" void sub_055040D4_orig(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);

namespace {
inline bool skip_stage_particle_update(uint8_t* base, uint32_t job) {
    if (::cafe::host::nx::debug_state().weather_enabled.load(std::memory_order_relaxed)) return false;
    const uint32_t work = load_be_u32(base + job + 16);
    return work != 0 && load_be_u32(base + work + 552) == 1u;
}
} // namespace

PPC_FUNC(sub_05503FBC) {
    if (skip_stage_particle_update(base, ctx.r[3])) {
        store_be_u32(base + ctx.r[3] + 20, 1u);
        return;
    }
    sub_05503FBC_orig(ctx, base);
}

PPC_FUNC(sub_05504048) {
    if (skip_stage_particle_update(base, ctx.r[3])) {
        store_be_u32(base + ctx.r[3] + 20, 1u);
        return;
    }
    sub_05504048_orig(ctx, base);
}

PPC_FUNC(sub_055040D4) {
    if (skip_stage_particle_update(base, ctx.r[3])) {
        store_be_u32(base + ctx.r[3] + 20, 1u);
        return;
    }
    sub_055040D4_orig(ctx, base);
}
#endif

#ifdef __SWITCH__
// G163 (build 24a): leaf-virtual inliner and per-site statistics (nx_eval_native.h). Used by the natives of
// sub_08D27390 (G161) and of sub_089BA02C / sub_089B9EA4 (below). Live: "Inline leaf virtuals" (TTT2_NX_LEAF_INLINE=1).
// TTT2_NX_LEAF_CHECK=K: one in-line run in K also makes the real call on a copy of the context and compares every
// GPR, LR, CTR and XER[CA] (safe: the leaves it inlines only load or compute r3).
#include "title/nx_eval_native.h"

namespace {

constexpr uint32_t kOverridden[] = {
#include "nx_overrides.inc"
    0xFFFFFFFFu};

std::atomic<uint64_t> g_leaf_cache[2048]; // (kind << 48) | (imm << 32) | address; 0: empty

[[gnu::cold, gnu::noinline]] uint64_t leaf_classify(uint8_t* base, uint32_t fn, std::atomic<uint64_t>& slot) {
    (void)cafe_ppc_lookup(fn); // what the call would do with a bad address (stop loudly), it does here too
    int16_t imm = 0;
    uint8_t kind = nxeval::kLeafCall;
    if (fn >= 0x02000000u && fn < 0x0FF80000u && (fn & 3u) == 0 &&
        !std::binary_search(std::begin(kOverridden), std::end(kOverridden), fn)) {
        kind = nxeval::classify_leaf(PPC_LOAD_U32(fn), PPC_LOAD_U32(fn + 4u), imm);
    }
    const uint64_t v = (uint64_t{kind} << 48) | (uint64_t{static_cast<uint16_t>(imm)} << 32) | fn;
    slot.store(v, std::memory_order_relaxed);
    return v;
}

inline uint64_t leaf_info(uint8_t* base, uint32_t fn) {
    std::atomic<uint64_t>& slot = g_leaf_cache[(fn >> 2) & 2047u];
    const uint64_t v = slot.load(std::memory_order_relaxed);
    if (__builtin_expect(v != 0 && static_cast<uint32_t>(v) == fn, 1)) return v;
    return leaf_classify(base, fn, slot);
}

struct SiteStats {
    std::atomic<uint64_t> calls{0}, inlined{0};
    std::atomic<uint32_t> fn[6] = {};
    std::atomic<uint64_t> n[6] = {};
};
SiteStats g_site[nxeval::kSites];
std::atomic<uint32_t> g_site_tick[nxeval::kSites];
std::atomic<int32_t> g_leaf_check_every{-1};
std::atomic<uint64_t> g_leaf_checked{0}, g_leaf_bad{0};

[[gnu::cold, gnu::noinline]] void site_sample(int site, uint32_t fn, uint64_t weight) {
    SiteStats& s = g_site[site];
    for (int i = 0; i < 6; ++i) {
        uint32_t cur = s.fn[i].load(std::memory_order_relaxed);
        if (cur == 0 && s.fn[i].compare_exchange_strong(cur, fn)) cur = fn;
        if (cur == fn) {
            s.n[i].fetch_add(weight, std::memory_order_relaxed);
            return;
        }
    }
}

[[gnu::cold, gnu::noinline]] int32_t leaf_check_init() {
    const char* e = std::getenv("TTT2_NX_LEAF_CHECK");
    int32_t v = e ? std::atoi(e) : 0;
    if (v < 0) v = 0;
    g_leaf_check_every.store(v, std::memory_order_relaxed);
    if (v > 0) std::fprintf(stderr, "ttt2: leaf inline (G163): checking 1 of every %d in-line runs with the real call\n", static_cast<int>(v));
    return v;
}

[[gnu::cold, gnu::noinline]] void leaf_check(::cafe::PPCContext& ctx, uint8_t* base, uint32_t fn, uint32_t ret,
                                             const ::cafe::PPCContext& before) {
    ::cafe::PPCContext ref = before;
    ref.ctr = fn;
    ref.lr = ret;
    cafe_ppc_lookup(fn)(ref, base);
    bool ok = ref.lr == ctx.lr && ref.ctr == ctx.ctr && ref.xer_ca == ctx.xer_ca;
    for (int i = 0; i < 32; ++i) ok = ok && ref.r[i] == ctx.r[i];
    const uint64_t n = g_leaf_checked.fetch_add(1, std::memory_order_relaxed) + 1;
    const uint64_t b = ok ? g_leaf_bad.load(std::memory_order_relaxed) : g_leaf_bad.fetch_add(1, std::memory_order_relaxed) + 1;
    if (!ok && b <= 16) {
        std::fprintf(stderr, "ttt2: leaf inline MISMATCH at %08X: r3 real=%08X inline=%08X lr %08X/%08X ctr %08X/%08X\n", fn,
                     ref.r[3], ctx.r[3], ref.lr, ctx.lr, ref.ctr, ctx.ctr);
    }
    if (n == 10 || n == 100 || n == 1000 || n == 10000 || n % 100000 == 0) {
        std::fprintf(stderr, "ttt2: leaf inline check: %llu checked, %llu bad\n", static_cast<unsigned long long>(n),
                     static_cast<unsigned long long>(b));
    }
}

// The guest call `fn` from a native, returning to `ret`; with `leaf`, a one-instruction callee runs in line.
struct VirtualCaller {
    bool leaf = false;
    bool stats = false;
    uint64_t calls[nxeval::kSites] = {};
    uint64_t inlined[nxeval::kSites] = {};
    [[gnu::always_inline]] inline void call(::cafe::PPCContext& ctx, uint8_t* base, uint32_t fn, uint32_t ret, int site) {
        ctx.ctr = fn;
        ctx.lr = ret;
        if (__builtin_expect(stats, 0)) {
            ++calls[site];
            // One call in 64 per site (a shared tick: plain load and store, a lost update only shifts the sample).
            const uint32_t tick = g_site_tick[site].load(std::memory_order_relaxed) + 1u;
            g_site_tick[site].store(tick, std::memory_order_relaxed);
            if (__builtin_expect((tick & 63u) == 0, 0)) site_sample(site, fn, 64);
        }
        if (leaf) {
            const uint64_t v = leaf_info(base, fn);
            const uint8_t kind = static_cast<uint8_t>(v >> 48);
            if (kind != nxeval::kLeafCall) {
                if (__builtin_expect(stats, 0)) ++inlined[site];
                int32_t every = g_leaf_check_every.load(std::memory_order_relaxed);
                if (__builtin_expect(every < 0, 0)) every = leaf_check_init();
                if (__builtin_expect(every > 0, 0) && (inlined[site] % static_cast<uint64_t>(every)) == 0) {
                    const ::cafe::PPCContext before = ctx;
                    nxeval::apply_leaf(ctx, base, kind, static_cast<int16_t>(static_cast<uint16_t>(v >> 32)));
                    leaf_check(ctx, base, fn, ret, before);
                    return;
                }
                nxeval::apply_leaf(ctx, base, kind, static_cast<int16_t>(static_cast<uint16_t>(v >> 32)));
                return;
            }
        }
        PPC_CALL_INDIRECT(fn);
        PPC_CHECK_RETURN(ret);
    }
    void flush() {
        if (!stats) return;
        for (int i = 0; i < nxeval::kSites; ++i) {
            if (calls[i]) g_site[i].calls.fetch_add(calls[i], std::memory_order_relaxed);
            if (inlined[i]) g_site[i].inlined.fetch_add(inlined[i], std::memory_order_relaxed);
        }
    }
};

// Every ~10 s from the eval wrappers: calls per site, how many ran in line, and the sampled targets with their kind
// and first two guest words (what a non-leaf target looks like, for the next step).
[[gnu::cold, gnu::noinline]] void sites_report(uint8_t* base, double secs) {
    for (int i = 0; i < nxeval::kSites; ++i) {
        SiteStats& s = g_site[i];
        const uint64_t c = s.calls.exchange(0, std::memory_order_relaxed);
        const uint64_t in = s.inlined.exchange(0, std::memory_order_relaxed);
        if (c == 0) continue;
        std::fprintf(stderr, "ttt2: site %s (G163): %.0f calls/s, %.1f%% in line; targets:", nxeval::kSiteNames[i], c / secs,
                     100.0 * static_cast<double>(in) / static_cast<double>(c));
        for (int k = 0; k < 6; ++k) {
            const uint32_t fn = s.fn[k].load(std::memory_order_relaxed);
            if (fn == 0) break;
            const uint8_t kind = static_cast<uint8_t>(leaf_info(base, fn) >> 48);
            std::fprintf(stderr, " %08X %s %llu [%08X %08X]", fn, nxeval::kLeafNames[kind < 8 ? kind : 0],
                         static_cast<unsigned long long>(s.n[k].exchange(0, std::memory_order_relaxed)), PPC_LOAD_U32(fn),
                         PPC_LOAD_U32(fn + 4u));
        }
        std::fprintf(stderr, "\n");
    }
}

} // namespace

// G161 (build 23): sub_08D27390 in native. b22-2 (Customize, console): 14.3 % of the main thread's own time (selector
// ~2 %). It finds, in a tree of hash tables, the object whose u32 at +28 equals r4 (r3 = table: +68 bucket array,
// +72 bucket count; node: +4 object, +8 next). For every object that does not match it calls the virtual at
// vtable(+208)+20; when that returns 3 the object is a group and the search goes into its own table at +216 (through
// sub_08C5A6E8, which tail-calls back here). Returns the object or 0.
// Same walk, same virtual calls in the same order with the same registers, same guest stack frame (back chain, LR
// and r30/r31 saved), so the title sees no difference; what goes is the iterator calls (sub_08D2FD30), the flag
// updates and the per-step stack traffic. Live in the debug menu ("Native find 08D27390", TTT2_NX_NATIVE_FIND=1).
// TTT2_NX_HOTCHECK=K: one top-level call in K also runs _orig (with _orig all the way down) and compares r0, r1, r3,
// r30, r31 and LR. A line every ~10 s: calls, nodes visited and virtual calls.
extern "C" void sub_08D27390_orig(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);

namespace {

HotCheckStats g_hc_08D27390{"08D27390"};
// No thread_local here (G161: the first version with four thread_local variables hung the NRO before main in Ryujinx).
std::atomic<int> g_find_orig_only{0}; // hotchecks running _orig: while > 0 every call takes _orig (correct, slower)
struct FindCounts {
    uint64_t nodes = 0;
    uint64_t virtual_calls = 0;
    VirtualCaller vc; // G163: the virtual call, with the leaf inliner when it is on
};
std::atomic<uint64_t> g_find_calls{0}, g_find_native{0}, g_find_nodes_sum{0}, g_find_virtual_sum{0};
std::atomic<int64_t> g_find_report_ns{0};

uint32_t find_08D27390(::cafe::PPCContext& ctx, uint8_t* base, uint32_t table, uint32_t id, FindCounts& n) {
    const uint32_t sp = ctx.r[1];
    const uint32_t lr = ctx.lr;
    const uint32_t r30 = ctx.r[30];
    const uint32_t r31 = ctx.r[31];
    const uint32_t fp = sp - 40;
    PPC_STORE_U32(fp, sp);
    PPC_STORE_U32(fp + 32, r30);
    PPC_STORE_U32(fp + 36, r31);
    PPC_STORE_U32(sp + 4, lr);
    ctx.r[1] = fp;
    const uint32_t first = PPC_LOAD_U32(table + 68);
    const uint32_t end = first + (PPC_LOAD_U32(table + 72) << 2);
    uint32_t found = 0;
    for (uint32_t p = first; p != end; p += 4) {
        for (uint32_t node = PPC_LOAD_U32(p); node != 0; node = PPC_LOAD_U32(node + 8)) {
            const uint32_t obj = PPC_LOAD_U32(node + 4);
            ++n.nodes;
            if (PPC_LOAD_U32(obj + 28) == id) {
                found = obj;
                goto done;
            }
            {
                const uint32_t vtbl = PPC_LOAD_U32(obj + 208);
                const uint32_t fn = PPC_LOAD_U32(vtbl + 20);
                ctx.r[0] = fn;
                ctx.r[3] = obj;
                ctx.r[11] = node;
                ctx.r[12] = vtbl;
                ctx.r[30] = id;
                ctx.r[31] = obj;
                ++n.virtual_calls;
                if (__builtin_expect(n.vc.leaf && !n.vc.stats &&
                                        g_leaf_check_every.load(std::memory_order_relaxed) == 0 &&
                                        (fn == 0x08C69078u || fn == 0x08C68FBCu), 1)) {
                    ctx.ctr = fn;
                    ctx.lr = 0x08D27414u;
                    ctx.r[3] = (fn == 0x08C69078u ? 3u : 4u);
                } else {
                    n.vc.call(ctx, base, fn, 0x08D27414u, nxeval::kSiteFind); // sets CTR and LR as before
                }
            }
            if (ctx.r[3] == 3u) {
                ctx.r[3] = obj + 216; // sub_08C5A6E8
                ctx.r[4] = id;
                ctx.lr = 0x08D27428u;
                const uint32_t r = find_08D27390(ctx, base, obj + 216, id, n);
                if (r != 0) {
                    found = r;
                    goto done;
                }
            }
        }
    }
done:
    ctx.r[0] = lr;
    ctx.r[1] = sp;
    ctx.r[3] = found;
    ctx.r[30] = r30;
    ctx.r[31] = r31;
    ctx.lr = lr;
    return found;
}

void native_08D27390(::cafe::PPCContext& ctx, uint8_t* base, FindCounts& n) {
    find_08D27390(ctx, base, ctx.r[3], ctx.r[4], n);
}

[[gnu::cold, gnu::noinline]] void find_report(int64_t now) {
    const int64_t last = g_find_report_ns.load(std::memory_order_relaxed);
    if (last == 0) {
        g_find_report_ns.store(now, std::memory_order_relaxed);
        return;
    }
    if (now - last < 10'000'000'000LL) return;
    int64_t expected = last;
    if (!g_find_report_ns.compare_exchange_strong(expected, now)) return;
    const uint64_t calls = g_find_calls.exchange(0, std::memory_order_relaxed);
    const uint64_t nat = g_find_native.exchange(0, std::memory_order_relaxed);
    const uint64_t nodes = g_find_nodes_sum.exchange(0, std::memory_order_relaxed);
    const uint64_t virt = g_find_virtual_sum.exchange(0, std::memory_order_relaxed);
    const double s = static_cast<double>(now - last) / 1e9;
    std::fprintf(stderr, "ttt2: find 08D27390 (G161): last %.1f s: %llu calls (%llu native), %.0f calls/s, %.1f nodes and %.1f virtual calls per call\n",
                 s, static_cast<unsigned long long>(calls), static_cast<unsigned long long>(nat), calls / s,
                 calls ? static_cast<double>(nodes) / calls : 0.0, calls ? static_cast<double>(virt) / calls : 0.0);
}

} // namespace

PPC_FUNC(sub_08D27390) {
    // The original's own recursion comes back here through sub_08C5A6E8 (a tail call: LR = 0x08D27428). Those calls,
    // and every call while a hotcheck runs _orig, take _orig; the native walk recurses inside itself.
    const bool on = ::cafe::host::nx::debug_state().native_find.load(std::memory_order_relaxed);
    const bool stats = ::cafe::host::nx::stats_log_enabled();
    if (!on || ctx.lr == 0x08D27428u || g_find_orig_only.load(std::memory_order_relaxed) != 0) {
        sub_08D27390_orig(ctx, base);
        if (stats && !on && ctx.lr != 0x08D27428u) g_find_calls.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (__builtin_expect(g_leaf_check_every.load(std::memory_order_relaxed) < 0, 0)) leaf_check_init();
    FindCounts n;
    n.vc.leaf = ::cafe::host::nx::debug_state().leaf_inline.load(std::memory_order_relaxed);
    n.vc.stats = stats;
    const int32_t every = hotcheck_every();
    if (__builtin_expect(every != 0, 0) && hotcheck_pick(g_hc_08D27390, every)) {
        hotcheck_run(g_hc_08D27390, ctx, base,
                     [](::cafe::PPCContext& c, uint8_t* b) {
                         g_find_orig_only.fetch_add(1, std::memory_order_relaxed);
                         sub_08D27390_orig(c, b);
                         g_find_orig_only.fetch_sub(1, std::memory_order_relaxed);
                     },
                     [&n](::cafe::PPCContext& c, uint8_t* b) { native_08D27390(c, b, n); }, nullptr, 0,
                     (1u << 0) | (1u << 1) | (1u << 3) | (1u << 30) | (1u << 31));
    } else {
        native_08D27390(ctx, base, n);
    }
    if (__builtin_expect(stats, 0)) {
        const uint64_t c = g_find_calls.fetch_add(1, std::memory_order_relaxed) + 1;
        g_find_native.fetch_add(1, std::memory_order_relaxed);
        g_find_nodes_sum.fetch_add(n.nodes, std::memory_order_relaxed);
        g_find_virtual_sum.fetch_add(n.virtual_calls, std::memory_order_relaxed);
        n.vc.flush();
        if ((c & 1023u) == 0) {
            find_report(std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now().time_since_epoch()).count());
        }
    }
}

// G163 (build 24a): sub_089BA02C / sub_089B9EA4 in native (nx_eval_native.h; verified by nx/tests/eval_089BA02C).
// Live: "Native eval 089BA02C" (TTT2_NX_NATIVE_EVAL=1). Off: the originals, counted. The native recursion stays
// native (the natives call each other directly); these wrappers are what other callers reach.
extern "C" void sub_089BA02C_orig(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);
extern "C" void sub_089B9EA4_orig(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);

namespace {

std::atomic<uint64_t> g_eval_top{0}, g_eval_native{0}, g_eval_fast{0};
std::atomic<uint64_t> g_eval_chk_tick{0}, g_eval_checked{0}, g_eval_check_bad{0};
std::atomic<int64_t> g_eval_report_ns{0};

inline bool fast_eval_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("TTT2_NX_FAST_EVAL");
        return !v || std::atoi(v) != 0;
    }();
    return on;
}

inline int32_t eval_check_every() {
    static const int32_t every = [] {
        const char* v = std::getenv("TTT2_NX_EVAL_CHECK");
        const int32_t n = v ? std::atoi(v) : 0;
        return n > 0 ? n : 0;
    }();
    return every;
}

[[gnu::cold, gnu::noinline]] void eval_report(uint8_t* base) {
    const int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now().time_since_epoch()).count();
    const int64_t last = g_eval_report_ns.load(std::memory_order_relaxed);
    if (last == 0) {
        g_eval_report_ns.store(now, std::memory_order_relaxed);
        return;
    }
    if (now - last < 10'000'000'000LL) return;
    int64_t expected = last;
    if (!g_eval_report_ns.compare_exchange_strong(expected, now)) return;
    if (!::cafe::host::nx::stats_log_enabled()) return; // nx: only with [dev] TTT2_NX_STATS=1
    const double s = static_cast<double>(now - last) / 1e9;
    const uint64_t top = g_eval_top.exchange(0, std::memory_order_relaxed);
    const uint64_t nat = g_eval_native.exchange(0, std::memory_order_relaxed);
    const uint64_t fast = g_eval_fast.exchange(0, std::memory_order_relaxed);
    std::fprintf(stderr, "ttt2: eval 089BA02C/089B9EA4 (G163): last %.1f s: %llu entries (%llu native, %llu fast), %.0f/s\n", s,
                 static_cast<unsigned long long>(top), static_cast<unsigned long long>(nat),
                 static_cast<unsigned long long>(fast), top / s);
    sites_report(base, s);
}

template <bool kBA02C>
[[gnu::always_inline]] inline void eval_entry(::cafe::PPCContext& ctx, uint8_t* base) {
    const auto& st = ::cafe::host::nx::debug_state();
    const bool stats = ::cafe::host::nx::stats_log_enabled();
    bool fast_hit = false;
    if (!st.native_eval.load(std::memory_order_relaxed)) {
        if constexpr (kBA02C) sub_089BA02C_orig(ctx, base);
        else sub_089B9EA4_orig(ctx, base);
    } else if constexpr (kBA02C) {
        if (fast_eval_enabled()) {
            const int32_t check_every = eval_check_every();
            if (__builtin_expect(check_every > 0, 0) &&
                (g_eval_chk_tick.fetch_add(1, std::memory_order_relaxed) % static_cast<uint64_t>(check_every)) == 0) {
                const uint32_t tok = PPC_LOAD_U32(ctx.r[4]);
                const uint32_t node = ctx.r[6];
                const bool is_op = tok >= 0x80BE0000u && tok <= 0x80BE0003u && node != 0u;
                const uint32_t orig_mask = PPC_LOAD_U32(ctx.r[7]);
                const uint32_t orig_cur = is_op ? PPC_LOAD_U32(node + 176u) : 0u;
                const ::cafe::PPCContext before = ctx;
                if (nxeval::try_fast_089BA02C(ctx, base)) {
                    const uint32_t fast_r3 = ctx.r[3];
                    const uint32_t fast_mask = PPC_LOAD_U32(before.r[7]);
                    const uint32_t fast_cur = is_op ? PPC_LOAD_U32(node + 176u) : 0u;
                    ctx = before;
                    PPC_STORE_U32(before.r[7], orig_mask);
                    if (is_op) PPC_STORE_U32(node + 176u, orig_cur);
                    VirtualCaller vc;
                    vc.leaf = st.leaf_inline.load(std::memory_order_relaxed);
                    vc.stats = stats;
                    nxeval::nat_089BA02C(ctx, base, vc);
                    vc.flush();
                    const uint32_t ref_r3 = ctx.r[3];
                    const uint32_t ref_mask = PPC_LOAD_U32(before.r[7]);
                    const uint32_t ref_cur = is_op ? PPC_LOAD_U32(node + 176u) : 0u;
                    const bool ok = (fast_r3 == ref_r3) && (fast_mask == ref_mask) && (fast_cur == ref_cur);
                    const uint64_t n = g_eval_checked.fetch_add(1, std::memory_order_relaxed) + 1;
                    const uint64_t b = ok ? g_eval_check_bad.load(std::memory_order_relaxed)
                                          : g_eval_check_bad.fetch_add(1, std::memory_order_relaxed) + 1;
                    if (!ok && b <= 16) {
                        std::fprintf(stderr, "ttt2: fast eval MISMATCH tok=%08X r3 fast=%08X ref=%08X mask fast=%08X ref=%08X cur fast=%08X ref=%08X\n",
                                     tok, fast_r3, ref_r3, fast_mask, ref_mask, fast_cur, ref_cur);
                    }
                    if (n == 10 || n == 100 || n == 1000 || n == 10000 || n % 100000 == 0) {
                        std::fprintf(stderr, "ttt2: fast eval check: %llu checked, %llu bad\n",
                                     static_cast<unsigned long long>(n), static_cast<unsigned long long>(b));
                    }
                    fast_hit = true;
                } else {
                    VirtualCaller vc;
                    vc.leaf = st.leaf_inline.load(std::memory_order_relaxed);
                    vc.stats = stats;
                    nxeval::nat_089BA02C(ctx, base, vc);
                    vc.flush();
                }
            } else if (nxeval::try_fast_089BA02C(ctx, base)) {
                fast_hit = true;
            } else {
                VirtualCaller vc;
                vc.leaf = st.leaf_inline.load(std::memory_order_relaxed);
                vc.stats = stats;
                nxeval::nat_089BA02C(ctx, base, vc);
                vc.flush();
            }
        } else {
            VirtualCaller vc;
            vc.leaf = st.leaf_inline.load(std::memory_order_relaxed);
            vc.stats = stats;
            nxeval::nat_089BA02C(ctx, base, vc);
            vc.flush();
        }
        if (__builtin_expect(stats, 0)) g_eval_native.fetch_add(1, std::memory_order_relaxed);
    } else {
        VirtualCaller vc;
        vc.leaf = st.leaf_inline.load(std::memory_order_relaxed);
        vc.stats = stats;
        nxeval::nat_089B9EA4(ctx, base, vc);
        vc.flush();
        if (__builtin_expect(stats, 0)) g_eval_native.fetch_add(1, std::memory_order_relaxed);
    }
    if (__builtin_expect(stats, 0)) {
        const uint64_t c = g_eval_top.fetch_add(1, std::memory_order_relaxed) + 1;
        if (fast_hit) g_eval_fast.fetch_add(1, std::memory_order_relaxed);
        if ((c & 1023u) == 0) eval_report(base);
    }
}

} // namespace

PPC_FUNC(sub_089BA02C) { eval_entry<true>(ctx, base); }
PPC_FUNC(sub_089B9EA4) { eval_entry<false>(ctx, base); }
#endif
