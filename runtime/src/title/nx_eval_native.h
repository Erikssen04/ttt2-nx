#pragma once
// G163 (build 24a): sub_089BA02C and sub_089B9EA4 in native, and the leaf-virtual inliner.
//
// What they are (b23-1 profile, Customize): two mutually recursive functions on the critical path of the model
// reload (thread 2FC55700, 11.4 + 7.0 ms of the ~75 ms hitch, plus 5.3 ms of cafe_ppc_lookup for their virtual
// calls). They evaluate a token stream into bit masks:
//   - sub_089B9EA4(r3 = ctx, r4 = &first token, r5 = set, r6 = node, r7 = &mask, r8 = &count mask) reads tokens with
//     node->vtable[+260]() until 0x81ED0000 (end), evaluates each with sub_089BA02C, sets bit i of *r7 for every
//     token that evaluates to 0 and finally sets bits 0..n-2 of *r8.
//   - sub_089BA02C(r3, r4 = &token, r5 = set, r6 = node, r7, r8): 0x80BE0000..3 are operators over a sub-list
//     (recursion into sub_089B9EA4, then xor/and of the two masks it left in its frame); 0x81ED0000 returns 3;
//     anything else is a key: it iterates the set (vtable[+108] begin, [+116] end, iterator vtable[+100] next) and
//     sets bit *r8 of *r7 for every element equal to the key, then returns 4.
// The native versions do the same loads, stores, guest stack frames and virtual calls, in the same order, and leave
// every GPR, LR, CTR and XER[CA] as the original does (CR is not kept: it is volatile across these calls and the
// recompiled callers never read it after them). What goes is the per-instruction condition-register and
// stack-spill traffic of the recompiled code. Verified against the generated originals by nx/tests/eval_089BA02C
// (same register file at every virtual call, same final state, same memory) because the usual HOTCHECK (run the
// original, then the native) is unsafe here: node->vtable[+260] is a stream read and would be consumed twice.
//
// Leaf inliner: a virtual callee whose guest code is one instruction and blr (lwz/lhz/lbz rD=r3 from r3, li r3,
// addi r3,r3, or a bare blr) is run in line from that instruction, if the runtime does not replace the function
// (nx_overrides.inc). Its effect is the instruction's: r3 changes, nothing else (LR and CTR are set as by the call).
#include "cafe/ppc_ops.h"

#include <cstdint>
#include <cstring>

namespace nxeval {

using ::cafe::PPCContext;

constexpr uint32_t kEndToken = 0x81ED0000u;

enum Site : int { kSite100 = 0, kSite108, kSite116, kSite260, kSiteFind, kSites };
constexpr const char* kSiteNames[kSites] = {"089BA02C next +100", "089BA02C begin +108", "089BA02C end +116",
                                             "089B9EA4 token +260", "08D27390 kind +20"};

enum LeafKind : uint8_t { kLeafCall = 1, kLeafBlr, kLeafLwz, kLeafLhz, kLeafLbz, kLeafLi, kLeafAddi };
constexpr const char* kLeafNames[] = {"?", "call", "blr", "lwz", "lhz", "lbz", "li", "addi"};

inline uint8_t classify_leaf(uint32_t i0, uint32_t i1, int16_t& imm) {
    constexpr uint32_t kBlr = 0x4E800020u;
    imm = 0;
    if (i0 == kBlr) return kLeafBlr;
    if (i1 != kBlr) return kLeafCall;
    const uint32_t op = i0 >> 26, rd = (i0 >> 21) & 31u, ra = (i0 >> 16) & 31u;
    if (rd != 3u) return kLeafCall;
    imm = static_cast<int16_t>(i0 & 0xFFFFu);
    if (op == 32u && ra == 3u) return kLeafLwz;
    if (op == 40u && ra == 3u) return kLeafLhz;
    if (op == 34u && ra == 3u) return kLeafLbz;
    if (op == 14u && ra == 0u) return kLeafLi;
    if (op == 14u && ra == 3u) return kLeafAddi;
    imm = 0;
    return kLeafCall;
}

// The callee's effect; LR and CTR are the caller's business (it sets them as the call would).
inline void apply_leaf(PPCContext& ctx, uint8_t* base, uint8_t kind, int16_t imm) {
    const uint32_t d = static_cast<uint32_t>(static_cast<int32_t>(imm));
    switch (kind) {
    case kLeafLwz: ctx.r[3] = PPC_LOAD_U32(ctx.r[3] + d); break;
    case kLeafLhz: ctx.r[3] = PPC_LOAD_U16(ctx.r[3] + d); break;
    case kLeafLbz: ctx.r[3] = PPC_LOAD_U8(ctx.r[3] + d); break;
    case kLeafLi: ctx.r[3] = d; break;
    case kLeafAddi: ctx.r[3] += d; break;
    default: break; // kLeafBlr
    }
}

inline uint32_t slw(uint32_t v, uint32_t sh) { return (sh & 0x20u) ? 0u : v << (sh & 31u); }
inline uint32_t rotl32(uint32_t v, uint32_t n) {
    n &= 31u;
    return n ? (v << n) | (v >> (32u - n)) : v;
}
inline uint32_t clz32(uint32_t v) { return v ? static_cast<uint32_t>(__builtin_clz(v)) : 32u; }

// H: void call(PPCContext&, uint8_t*, uint32_t fn, uint32_t ret, int site) — sets CTR = fn and LR = ret and makes
// the guest call (or runs a leaf in line); it must leave LR as the callee's blr does (= ret).
template <class H> void nat_089B9EA4(PPCContext& ctx, uint8_t* base, H& h);

template <class H>
void nat_089BA02C(PPCContext& ctx, uint8_t* base, H& h) {
    const uint32_t lr = ctx.lr;
    const uint32_t sp0 = ctx.r[1];
    const uint32_t sp = sp0 - 56u;
    const uint32_t a4 = ctx.r[4], a5 = ctx.r[5], a7 = ctx.r[7], a8 = ctx.r[8];
    PPC_STORE_U32(sp, sp0);
    PPC_STORE_U32(sp + 48u, ctx.r[30]);
    PPC_STORE_U32(sp + 40u, ctx.r[28]);
    PPC_STORE_U32(sp + 52u, ctx.r[31]);
    PPC_STORE_U32(sp + 44u, ctx.r[29]);
    PPC_STORE_U32(sp + 60u, lr);
    ctx.r[1] = sp;
    ctx.r[31] = a8;
    ctx.r[30] = a7;
    ctx.r[28] = a4;
    ctx.r[29] = a5;
    const uint32_t tok = PPC_LOAD_U32(a4);
    PPC_STORE_U32(sp + 20u, 0u);
    PPC_STORE_U32(sp + 24u, 0u);
    ctx.r[9] = 0x80BE0002u;
    ctx.r[0] = 0u;
    ctx.r[8] = tok;
    uint32_t ra, rb, op_lr;
    if (tok < 0x80BE0002u) {
        ctx.r[10] = 0x80BE0000u;
        if (tok > 0x80BE0000u) {
            op_lr = 0x089BA1E0u; // 0x80BE0001
            goto op;
        }
        if (tok == 0x80BE0000u) {
            op_lr = 0x089BA150u;
            goto op;
        }
        ra = 0x089BA0A0u;
        rb = 0x089BA0B8u;
    } else {
        ctx.r[11] = kEndToken;
        if (tok == kEndToken) {
            ctx.r[3] = 3u;
            goto epilogue;
        }
        ctx.r[12] = 0x80BE0003u;
        if (tok == 0x80BE0003u) {
            op_lr = 0x089BA228u;
            goto op;
        }
        ctx.r[0] = 0x80BE0002u;
        if (tok == 0x80BE0002u) {
            op_lr = 0x089BA198u;
            goto op;
        }
        ra = 0x089BA110u;
        rb = 0x089BA128u;
    }
    { // a key: iterate the set
        uint32_t vt = PPC_LOAD_U32(a5);
        ctx.r[12] = vt;
        uint32_t fn = PPC_LOAD_U32(vt + 108u);
        ctx.r[0] = fn;
        ctx.r[3] = a5;
        ctx.r[4] = sp + 8u;
        h.call(ctx, base, fn, ra, kSite108);
        vt = PPC_LOAD_U32(a5);
        ctx.r[6] = vt;
        fn = PPC_LOAD_U32(vt + 116u);
        ctx.r[7] = fn;
        ctx.r[3] = a5;
        ctx.r[4] = sp + 28u;
        h.call(ctx, base, fn, rb, kSite116);
        uint32_t idx = PPC_LOAD_U32(sp + 16u);
        const uint32_t lim = PPC_LOAD_U32(sp + 36u);
        ctx.r[11] = idx;
        ctx.r[8] = lim;
        if (idx != lim) {
            ctx.r[29] = 1u;
            uint32_t elem = PPC_LOAD_U32(sp + 12u);
            ctx.r[12] = elem;
            for (;;) {
                const uint32_t e = PPC_LOAD_U32(elem);
                const uint32_t it = PPC_LOAD_U32(sp + 8u);
                const uint32_t key = PPC_LOAD_U32(a4);
                const uint32_t itvt = PPC_LOAD_U32(it);
                ctx.r[3] = it;
                ctx.r[10] = key;
                ctx.r[8] = itvt;
                const uint32_t next = PPC_LOAD_U32(itvt + 100u);
                if (e == key) {
                    const uint32_t sh = PPC_LOAD_U32(a8);
                    const uint32_t bit = slw(1u, sh);
                    const uint32_t m = PPC_LOAD_U32(a7) | bit;
                    ctx.r[6] = sh;
                    ctx.r[0] = bit;
                    ctx.r[7] = m;
                    PPC_STORE_U32(a7, m);
                }
                ctx.r[9] = next;
                ctx.r[4] = idx + 1u;
                PPC_STORE_U32(sp + 16u, idx + 1u);
                h.call(ctx, base, next, 0x089BA2C8u, kSite100);
                idx = PPC_LOAD_U32(sp + 16u);
                elem = ctx.r[3];
                const uint32_t lim2 = PPC_LOAD_U32(sp + 36u);
                ctx.r[11] = idx;
                ctx.r[12] = elem;
                ctx.r[0] = lim2;
                PPC_STORE_U32(sp + 12u, elem);
                if (idx == lim2) break;
            }
        }
        ctx.r[3] = 4u;
        goto epilogue;
    }
op: { // an operator: evaluate the sub-list into the two masks of this frame, then combine them
    ctx.r[8] = sp + 24u;
    ctx.r[7] = sp + 20u;
    ctx.r[5] = a5;
    ctx.r[4] = a4;
    ctx.lr = op_lr;
    nat_089B9EA4(ctx, base, h);
    PPC_CHECK_RETURN(op_lr);
    const uint32_t v24 = PPC_LOAD_U32(sp + 24u);
    const uint32_t v20 = PPC_LOAD_U32(sp + 20u);
    switch (op_lr) {
    case 0x089BA150u: { // 0x80BE0000: r3 = (v24 ^ v20) != 0, by addic/subfe
        const uint32_t x = v24 ^ v20;
        const uint32_t m1 = x - 1u;
        const uint8_t ca1 = m1 < x ? 1u : 0u;
        const uint64_t t = uint64_t{~m1} + x + ca1;
        ctx.r[7] = v24;
        ctx.r[8] = v20;
        ctx.r[9] = x;
        ctx.r[10] = m1;
        ctx.r[3] = static_cast<uint32_t>(t);
        ctx.xer_ca = static_cast<uint8_t>(t >> 32);
        break;
    }
    case 0x089BA198u: { // 0x80BE0002: r3 = (v24 ^ v20) == 0
        const uint32_t z = clz32(v24 ^ v20);
        ctx.r[11] = v24;
        ctx.r[12] = v20;
        ctx.r[6] = z;
        ctx.r[3] = rotl32(z, 27) & 0x07FFFFFFu;
        break;
    }
    case 0x089BA1E0u: { // 0x80BE0001: r3 = (v24 & v20) == 0
        const uint32_t x = v24 & v20;
        const uint32_t z = clz32(x);
        ctx.r[8] = v24;
        ctx.r[9] = v20;
        ctx.r[7] = x;
        ctx.r[10] = z;
        ctx.r[3] = rotl32(z, 27) & 0x07FFFFFFu;
        break;
    }
    default: { // 0x089BA228, 0x80BE0003: r3 = (v24 & v20) != 0
        const uint32_t x = v24 & v20;
        const uint32_t m1 = x - 1u;
        const uint8_t ca1 = m1 < x ? 1u : 0u;
        const uint64_t t = uint64_t{~m1} + x + ca1;
        ctx.r[12] = v24;
        ctx.r[11] = x;
        ctx.r[10] = m1;
        ctx.r[3] = static_cast<uint32_t>(t);
        ctx.xer_ca = static_cast<uint8_t>(t >> 32);
        break;
    }
    }
}
epilogue:
    ctx.r[28] = PPC_LOAD_U32(sp + 40u);
    ctx.r[29] = PPC_LOAD_U32(sp + 44u);
    ctx.r[0] = PPC_LOAD_U32(sp + 60u);
    ctx.r[30] = PPC_LOAD_U32(sp + 48u);
    ctx.lr = ctx.r[0];
    ctx.r[31] = PPC_LOAD_U32(sp + 52u);
    ctx.r[1] = sp + 56u;
}

template <class H>
void nat_089B9EA4(PPCContext& ctx, uint8_t* base, H& h) {
    const uint32_t lr = ctx.lr;
    const uint32_t sp0 = ctx.r[1];
    const uint32_t sp = sp0 - 56u;
    PPC_STORE_U32(sp, sp0);
    for (uint32_t i = 24; i < 32; ++i) PPC_STORE_U32(sp + 24u + 4u * (i - 24u), ctx.r[i]); // stmw r24
    ctx.r[1] = sp;
    const uint32_t a3 = ctx.r[3], a5 = ctx.r[5], a6 = ctx.r[6], a7 = ctx.r[7], a8 = ctx.r[8];
    ctx.r[26] = a3;
    ctx.r[28] = a5;
    ctx.r[30] = a7;
    ctx.r[31] = a8;
    PPC_STORE_U32(sp + 60u, lr);
    ctx.r[29] = a6;
    ctx.r[0] = kEndToken;
    ctx.r[12] = PPC_LOAD_U32(ctx.r[4]);
    ctx.r[11] = 0u;
    PPC_STORE_U32(sp + 8u, 0u);
    if (ctx.r[12] != kEndToken) {
        ctx.r[25] = 1u;
        ctx.r[24] = kEndToken;
        for (;;) {
            const uint32_t vt = PPC_LOAD_U32(a6);
            const uint32_t fn = PPC_LOAD_U32(vt + 260u);
            ctx.r[5] = vt;
            ctx.r[6] = fn;
            ctx.r[3] = a6;
            h.call(ctx, base, fn, 0x089B9EFCu, kSite260);
            const uint32_t t = ctx.r[3];
            PPC_STORE_U32(sp + 16u, t);
            ctx.r[27] = sp + 12u;
            ctx.r[7] = a7;
            PPC_STORE_U32(sp + 12u, t);
            ctx.r[5] = a5;
            ctx.r[6] = a6;
            ctx.r[3] = a3;
            ctx.r[4] = sp + 12u;
            ctx.r[8] = sp + 8u;
            ctx.lr = 0x089B9F24u;
            nat_089BA02C(ctx, base, h);
            PPC_CHECK_RETURN(0x089B9F24u);
            const uint32_t res = ctx.r[3];
            uint32_t idx = PPC_LOAD_U32(sp + 8u);
            ctx.r[11] = idx;
            if (res == 0u) {
                const uint32_t bit = slw(1u, idx);
                const uint32_t m = PPC_LOAD_U32(a7) | bit;
                ctx.r[7] = bit;
                ctx.r[8] = m;
                PPC_STORE_U32(a7, m);
            }
            const uint32_t cur = PPC_LOAD_U32(sp + 12u);
            ctx.r[9] = cur;
            ++idx;
            ctx.r[11] = idx;
            PPC_STORE_U32(sp + 8u, idx);
            if (cur == kEndToken) break;
        }
    }
    // loc_089B9F54: bits 0..n-2 of *r8, as the original (unrolled by 8, then the rest), with its registers.
    {
        const uint32_t x = ctx.r[11];
        ctx.r[0] = x + 0xFFFFFFFFu;
        ctx.xer_ca = ctx.r[0] < x;
    }
    ctx.r[30] = 0u;
    if (ctx.r[0] != 0u) {
        ctx.r[3] = ctx.r[11] - 1u;
        ctx.r[11] = rotl32(ctx.r[3], 29) & 0x1FFFFFFFu;
        if (ctx.r[11] != 0u) {
            ctx.r[4] = PPC_LOAD_U32(ctx.r[31]);
            ctx.r[5] = 1u;
            ctx.ctr = ctx.r[11];
            ctx.r[7] = 2u;
            ctx.r[8] = 3u;
            ctx.r[6] = ctx.r[5];
            ctx.r[9] = 4u;
            do {
                ctx.r[10] = slw(ctx.r[5], ctx.r[30]);
                ctx.r[11] = slw(ctx.r[5], ctx.r[6]);
                ctx.r[4] |= ctx.r[10];
                ctx.r[12] = slw(ctx.r[5], ctx.r[7]);
                ctx.r[0] = slw(ctx.r[5], ctx.r[8]);
                ctx.r[4] |= ctx.r[11];
                ctx.r[11] = ctx.r[6] + 4u;
                ctx.r[29] = slw(ctx.r[5], ctx.r[9]);
                ctx.r[4] |= ctx.r[12];
                ctx.r[12] = ctx.r[8] + 4u;
                ctx.r[6] += 8u;
                ctx.r[4] |= ctx.r[0];
                ctx.r[0] = ctx.r[7] + 4u;
                ctx.r[10] = slw(ctx.r[5], ctx.r[11]);
                ctx.r[4] |= ctx.r[29];
                ctx.r[11] = slw(ctx.r[5], ctx.r[0]);
                ctx.r[7] += 8u;
                ctx.r[4] |= ctx.r[10];
                ctx.r[0] = slw(ctx.r[5], ctx.r[12]);
                ctx.r[9] += 8u;
                ctx.r[4] |= ctx.r[11];
                ctx.r[8] += 8u;
                ctx.r[30] += 8u;
                ctx.r[4] |= ctx.r[0];
            } while (--ctx.ctr != 0u);
            PPC_STORE_U32(ctx.r[31], ctx.r[4]);
        }
        ctx.r[10] = ctx.r[3] & 7u;
        if (ctx.r[10] != 0u) {
            ctx.r[12] = PPC_LOAD_U32(ctx.r[31]);
            ctx.ctr = ctx.r[10];
            ctx.r[0] = 1u;
            do {
                ctx.r[8] = slw(ctx.r[0], ctx.r[30]);
                ctx.r[30] += 1u;
                ctx.r[12] |= ctx.r[8];
            } while (--ctx.ctr != 0u);
            PPC_STORE_U32(ctx.r[31], ctx.r[12]);
        }
    }
    for (uint32_t i = 24; i < 32; ++i) ctx.r[i] = PPC_LOAD_U32(sp + 24u + 4u * (i - 24u)); // lmw r24
    ctx.r[0] = PPC_LOAD_U32(sp + 60u);
    ctx.lr = ctx.r[0];
    ctx.r[1] = sp + 56u;
}

// Fast-path for the 7 hot virtual callees observed in 2-day Switch hardware logs (~3.8M calls/sec in Character Select):
//   - sub_089B3F90: token stream next()
//   - sub_089DECBC / sub_089DECCC / sub_089DECE4: FlatArraySet next / begin / end
//   - sub_089B316C / sub_089B31A4 / sub_089B3234: ConcatSet next / begin / end
// Falls back cleanly to nat_089BA02C for any unrecognized vtable or unexpected shape.
struct SetSlice {
    const uint8_t* data;
    uint32_t count;
};

inline uint32_t fast_next_token(uint8_t* base, uint32_t node) {
    if (PPC_LOAD_U32(node + 160u) == 0u) return 0xFEFE0000u;
    const uint32_t sent = node + 148u;
    uint32_t cur = PPC_LOAD_U32(node + 176u);
    if (cur == sent) return 0xFEFE0000u;
    cur = PPC_LOAD_U32(cur + 4u);
    PPC_STORE_U32(node + 176u, cur);
    if (cur == sent) return 0xFEFE0000u;
    return PPC_LOAD_U32(cur + 8u);
}

inline bool flatten_slice(const uint8_t* base, uint32_t set, uint32_t count, SetSlice* out, int& n, int depth) {
    if (count == 0u) return true;
    if (depth > 8 || set == 0u) return false;
    const uint32_t vt = PPC_LOAD_U32(set);
    const uint32_t fn_next = PPC_LOAD_U32(vt + 100u);
    if (fn_next == 0x089DECBCu) { // FlatArraySet
        if (n >= 16) return false;
        out[n++] = {base + PPC_LOAD_U32(set + 60u), count};
        return true;
    }
    if (fn_next == 0x089B316Cu) { // ConcatSet
        const uint32_t left = PPC_LOAD_U32(set + 40u);
        const uint32_t right = PPC_LOAD_U32(set + 44u);
        const uint32_t left_count = PPC_LOAD_U32(set + 48u);
        const uint32_t n_left = count < left_count ? count : left_count;
        if (n_left > 0u && !flatten_slice(base, left, n_left, out, n, depth + 1)) return false;
        if (count > left_count && !flatten_slice(base, right, count - left_count, out, n, depth + 1)) return false;
        return true;
    }
    return false;
}

inline bool flatten_set(const uint8_t* base, uint32_t set, SetSlice* out, int& n) {
    n = 0;
    if (set == 0u) return false;
    const uint32_t vt = PPC_LOAD_U32(set);
    const uint32_t fn_next = PPC_LOAD_U32(vt + 100u);
    const uint32_t fn_begin = PPC_LOAD_U32(vt + 108u);
    const uint32_t fn_end = PPC_LOAD_U32(vt + 116u);
    if (fn_begin == 0x089DECCCu && fn_end == 0x089DECE4u && fn_next == 0x089DECBCu) {
        return flatten_slice(base, set, PPC_LOAD_U32(set + 52u), out, n, 0);
    }
    if (fn_begin == 0x089B31A4u && fn_end == 0x089B3234u && fn_next == 0x089B316Cu) {
        const uint32_t right = PPC_LOAD_U32(set + 44u);
        if (right == 0u) return false;
        const uint32_t right_next = PPC_LOAD_U32(PPC_LOAD_U32(right) + 100u);
        if (right_next != 0x089DECBCu && right_next != 0x089B316Cu) return false;
        return flatten_slice(base, set, PPC_LOAD_U32(set + 56u), out, n, 0);
    }
    return false;
}

inline bool fast_scan_slices(const SetSlice* slices, int n, uint32_t key_be) {
    for (int s = 0; s < n; ++s) {
        const uint8_t* p = slices[s].data;
        const uint32_t count = slices[s].count;
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t w;
            std::memcpy(&w, p + (i << 2), 4);
            if (w == key_be) return true;
        }
    }
    return false;
}

inline uint32_t fast_eval_089BA02C(uint8_t* base, uint32_t tok, const SetSlice* slices, int n,
                                   uint32_t node, uint32_t& out_mask, uint32_t idx);

inline void fast_eval_089B9EA4(uint8_t* base, uint32_t tok_init, const SetSlice* slices, int n,
                               uint32_t node, uint32_t& out_mask, uint32_t& out_count_mask) {
    uint32_t idx = 0u;
    if (tok_init != kEndToken) {
        for (;;) {
            const uint32_t t = fast_next_token(base, node);
            const uint32_t res = fast_eval_089BA02C(base, t, slices, n, node, out_mask, idx);
            if (res == 0u) out_mask |= slw(1u, idx);
            ++idx;
            if (t == kEndToken) break;
        }
    }
    if (idx > 1u) {
        const uint32_t bits = idx - 1u;
        out_count_mask |= (bits >= 32u ? 0xFFFFFFFFu : ((1u << bits) - 1u));
    }
}

inline uint32_t fast_eval_089BA02C(uint8_t* base, uint32_t tok, const SetSlice* slices, int n,
                                   uint32_t node, uint32_t& out_mask, uint32_t idx) {
    if (tok == kEndToken) return 3u;
    if (tok >= 0x80BE0000u && tok <= 0x80BE0003u) {
        uint32_t v20 = 0u;
        uint32_t v24 = 0u;
        fast_eval_089B9EA4(base, tok, slices, n, node, v20, v24);
        switch (tok) {
        case 0x80BE0000u: return (v24 ^ v20) != 0u ? 1u : 0u;
        case 0x80BE0001u: return (v24 & v20) == 0u ? 1u : 0u;
        case 0x80BE0002u: return (v24 ^ v20) == 0u ? 1u : 0u;
        default: return (v24 & v20) != 0u ? 1u : 0u;
        }
    }
    if (fast_scan_slices(slices, n, __builtin_bswap32(tok))) out_mask |= slw(1u, idx);
    return 4u;
}

inline bool try_fast_089BA02C(PPCContext& ctx, uint8_t* base) {
    const uint32_t tok = PPC_LOAD_U32(ctx.r[4]);
    if (tok == kEndToken) {
        ctx.r[3] = 3u;
        return true;
    }
    const uint32_t node = ctx.r[6];
    if (tok >= 0x80BE0000u && tok <= 0x80BE0003u) {
        if (node == 0u || PPC_LOAD_U32(PPC_LOAD_U32(node) + 260u) != 0x089B3F90u) return false;
    }
    SetSlice slices[16];
    int n = 0;
    if (!flatten_set(base, ctx.r[5], slices, n)) return false;
    uint32_t mask = PPC_LOAD_U32(ctx.r[7]);
    const uint32_t idx = PPC_LOAD_U32(ctx.r[8]);
    const uint32_t res = fast_eval_089BA02C(base, tok, slices, n, node, mask, idx);
    PPC_STORE_U32(ctx.r[7], mask);
    ctx.r[3] = res;
    return true;
}

} // namespace nxeval
