#!/usr/bin/env python3
"""S2-L: rewrite the translator's vertex/buffer fetches in harvested GLSL before uam compiles them.

The translator (runtime/src/latte/translate.cpp) reads each vec4 of a vertex or buffer fetch with four separate
`gload(b, off + k, 4u)` calls (k = 0, 4, 8, 12): each has its own bounds check, its own unaligned branch and its own
buffer select, so nouveau (uam) cannot merge them into one 128-bit load. This script replaces two, three or four such
consecutive calls with `gload2/3/4(b, off + k)`, which take one 128-bit (or 4 x 32-bit) load when the whole range is in
bounds and word-aligned, and otherwise fall back to the original per-word `gload` calls. The result is the same bit for
bit (same word index arithmetic as `gload`; m2v/m1v are the same memory as m2w/m1w, bound twice).

Like the `mul_ni` rewrite of dkc35-fastmul, it only changes the text that uam compiles: the shader keeps its key (the
FNV-1a of the GLSL the console generates), so the nro stays the same and only shaders.dkc changes.

Also applies the `mul_ni -> a * b` rewrite (dkc35-fastmul) unless --no-fastmul, and with it (unless --no-infclamp, G138)
clamps the RECIP_IEEE / RECIPSQRT_IEEE results to +-FLT_MAX, so that 0 * (1/0) is still 0 as on Latte, not NaN.

S2-N (--no-faststore turns it off): the stream-out stores of the skinning vertex shaders are four consecutive
`gstore(dc.so[N], E + k, uint(R[n].x/.y/.z/.w))` (k, k+4, k+8, k+12) for every vec4 they write. They become one
`gstore4(dc.so[N], E + k, uvec4(R[n]))`: one 128-bit store when the 16 bytes are in bounds and the word index is a multiple
of 4, four unchecked word stores when only in bounds, and the four original `gstore` calls otherwise. Same words written
(in bounds, word k goes to index i + k exactly as gstore computes it). The vec4 view is a second block with the same
binding as the word one (m2o/m1o): uam assigns the storage slot by binding (checked: a uvec4 block at binding 4 compiles
to the same DKSH whether or not the uint block at binding 4 is also declared; at binding 5 it differs).

S2-P (--no-bufidx turns it off): every guest-memory access chose MEM2 or MEM1 with a branch or a select on the region
(`b.y == 0u ? m2.. : m1..`, `r == 0u ? ..`), which doubles the loads/stores or the blocks nouveau emits for each one. The
renderer binds the same memory at 0/1 (MEM2), 2/3 (MEM1), 4 (MEM2) and 5 (MEM1), and b.y is always 0 or 1
(DkRenderer::buffer_descriptor; size 0 reads zeros before any access), so bindings 1-2 are [MEM2, MEM1] and 4-5 too.
A block array there (`mw[2]`/`mv[2]` read, `mow[2]`/`mov[2]` write) indexed by b.y is the same memory access: uam reads
the address of element k from the driver constbuf at the entry of binding base + k (checked: `mw[1]` compiles to the same
DKSH as a block at binding 2; the IR of `mw[dc.b.y]` loads c17[idx*16 + 0xc0], binding 1 + idx). Only the helper
functions in the header change. Note: uam segfaults on an indexed block array when binding 0 is not declared; the
translator always declares 0-5.

Step 1A (--no-a16 turns it off): see rewrite_a16().

G157 (--bool01 turns it on; an A/B, off by default): see rewrite_bool01().

usage: glsl_fastload.py <in_dir> <out_dir> [--no-fastmul] [--no-fastload] [--no-faststore] [--no-bufidx] [--no-a16]
       [--bool01]
"""
import glob
import os
import re
import sys

HELPERS = r"""
uvec4 gload4(uvec4 b, uint off) {
    uint a = off + (b.x & 3u);
    uint i = (b.x >> 2u) + (a >> 2u);
    if (b.z >= 16u && off <= b.z - 16u && (a & 3u) == 0u) {
        if ((i & 3u) == 0u) return b.y == 0u ? m2v.v[i >> 2u] : m1v.v[i >> 2u];
        return uvec4(gword(b.y, i), gword(b.y, i + 1u), gword(b.y, i + 2u), gword(b.y, i + 3u));
    }
    return uvec4(gload(b, off, 4u), gload(b, off + 4u, 4u), gload(b, off + 8u, 4u), gload(b, off + 12u, 4u));
}
uvec3 gload3(uvec4 b, uint off) {
    uint a = off + (b.x & 3u);
    uint i = (b.x >> 2u) + (a >> 2u);
    if (b.z >= 12u && off <= b.z - 12u && (a & 3u) == 0u) {
        if ((i & 3u) == 0u) return (b.y == 0u ? m2v.v[i >> 2u] : m1v.v[i >> 2u]).xyz;
        return uvec3(gword(b.y, i), gword(b.y, i + 1u), gword(b.y, i + 2u));
    }
    return uvec3(gload(b, off, 4u), gload(b, off + 4u, 4u), gload(b, off + 8u, 4u));
}
uvec2 gload2(uvec4 b, uint off) {
    uint a = off + (b.x & 3u);
    uint i = (b.x >> 2u) + (a >> 2u);
    if (b.z >= 8u && off <= b.z - 8u && (a & 3u) == 0u) return uvec2(gword(b.y, i), gword(b.y, i + 1u));
    return uvec2(gload(b, off, 4u), gload(b, off + 4u, 4u));
}
"""

STORE_HELPERS = r"""
void gstore4(uvec4 b, uint off, uvec4 v) {
    if (b.z >= 16u && off <= b.z - 16u) {
        uint i = (b.x >> 2u) + ((off + (b.x & 3u)) >> 2u);
        if ((i & 3u) == 0u) {
            if (b.y == 0u) m2ov.v[i >> 2u] = v; else m1ov.v[i >> 2u] = v;
        } else if (b.y == 0u) {
            m2o.w[i] = v.x; m2o.w[i + 1u] = v.y; m2o.w[i + 2u] = v.z; m2o.w[i + 3u] = v.w;
        } else {
            m1o.w[i] = v.x; m1o.w[i + 1u] = v.y; m1o.w[i + 2u] = v.z; m1o.w[i + 3u] = v.w;
        }
        return;
    }
    gstore(b, off, v.x); gstore(b, off + 4u, v.y); gstore(b, off + 8u, v.z); gstore(b, off + 12u, v.w);
}
"""
GSTORE_END = re.compile(r"(void gstore\(uvec4 b, uint off, uint v\) \{.*?\n\}\n)", re.S)
OUT_DECL = re.compile(r"layout\(std430, binding = (\d+)\) writeonly buffer GuestMem([12])Out \{ uint w\[\]; \} m[12]o;\n")
STORE4 = re.compile(
    r"gstore\((dc\.so\[\d+\]), ([^\n;]+?) \+ (\d+)u, uint\((R\[\d+\])\.x\)\);\n(\s*)"
    r"gstore\(\1, \2 \+ (\d+)u, uint\(\4\.y\)\);\n\5"
    r"gstore\(\1, \2 \+ (\d+)u, uint\(\4\.z\)\);\n\5"
    r"gstore\(\1, \2 \+ (\d+)u, uint\(\4\.w\)\);")


def rewrite_stores(s, stats):
    if "void gstore(" not in s:
        return s
    decls = OUT_DECL.findall(s)
    if sorted(m for _, m in decls) != ["1", "2"]:
        return s
    def sub(m):
        ks = [int(m.group(g)) for g in (3, 6, 7, 8)]
        if ks != [ks[0], ks[0] + 4, ks[0] + 8, ks[0] + 12]:
            return m.group(0)
        stats["gstore4"] += 1
        return "gstore4(%s, %s + %du, uvec4(%s));" % (m.group(1), m.group(2), ks[0], m.group(4))
    s = STORE4.sub(sub, s)
    if not stats["gstore4"]:
        return s
    def decl(m):
        return m.group(0) + "layout(std430, binding = %s) writeonly buffer GuestMem%sOutV { uvec4 v[]; } m%sov;\n" % (
            m.group(1), m.group(2), m.group(2))
    s, c = OUT_DECL.subn(decl, s)
    if c != 2:
        raise RuntimeError("stream-out declarations not found")
    s, c = GSTORE_END.subn(lambda m: m.group(1) + STORE_HELPERS.lstrip("\n"), s, count=1)
    if c != 1:
        raise RuntimeError("gstore() definition not found")
    return s


# The end of the translator's gload() definition (helpers go right after it).
GLOAD_END = re.compile(r"(uint gload\(uvec4 b, uint off, uint n\) \{.*?\n\}\n)", re.S)
MUL_NI = re.compile(r"float mul_ni\(float a, float b\) \{[^}]*\}")
# G138: the translator's RECIPSQRT_IEEE / RECIP_IEEE results (whole statements, see translate.cpp kRecip*Ieee).
RSQ_IEEE = re.compile(r"floatBitsToInt\((inversesqrt\([^;]*\))\);")
RCP_IEEE = re.compile(r"floatBitsToInt\((1\.0 / [^;]*)\);")
B = r"(dc\.[a-z_]+\[\d+\])"


def chain(n):
    first = r"gload\(" + B + r", off \+ (\d+)u, 4u\)"
    rest = r"".join(r", gload\(\1, off \+ (\d+)u, 4u\)" for _ in range(n - 1))
    return re.compile(first + rest)


CHAINS = [(4, chain(4)), (3, chain(3)), (2, chain(2))]


BUFIDX_READ_AT = "layout(std430, binding = 3) readonly buffer GuestMem1Vec4s { uvec4 v[]; } m1v;\n"
BUFIDX_READ = ("layout(std430, binding = 1) readonly buffer GuestMemW { uint w[]; } mw[2];\n"
               "layout(std430, binding = 1) readonly buffer GuestMemV { uvec4 v[]; } mv[2];\n")
# After the last stream-out declaration: the uvec4 view when faststore added it, else the word one.
BUFIDX_WRITE_AT = re.compile(
    r"layout\(std430, binding = 5\) writeonly buffer GuestMem1Out(?:V \{ uvec4 v\[\]; \} m1ov;\n|"
    r" \{ uint w\[\]; \} m1o;\n(?!layout\(std430, binding = 5\) writeonly buffer GuestMem1OutV))")
BUFIDX_WRITE = ("layout(std430, binding = 4) writeonly buffer GuestMemOW { uint w[]; } mow[2];\n"
                "layout(std430, binding = 4) writeonly buffer GuestMemOV { uvec4 v[]; } mov[2];\n")
BUFIDX = [
    ("uint gword(uint r, uint i) { return r == 0u ? m2w.w[i] : m1w.w[i]; }",
     "uint gword(uint r, uint i) { return mw[r].w[i]; }"),
    ("return b.y == 0u ? m2v.v[i >> 2u] : m1v.v[i >> 2u];", "return mv[b.y].v[i >> 2u];"),
    ("return (b.y == 0u ? m2v.v[i >> 2u] : m1v.v[i >> 2u]).xyz;", "return mv[b.y].v[i >> 2u].xyz;"),
    ("return ivec4(b.y == 0u ? m2v.v[i] : m1v.v[i]);", "return ivec4(mv[b.y].v[i]);"),
    ("if (b.y == 0u) m2o.w[i] = v; else m1o.w[i] = v;", "mow[b.y].w[i] = v;"),
    ("""        if ((i & 3u) == 0u) {
            if (b.y == 0u) m2ov.v[i >> 2u] = v; else m1ov.v[i >> 2u] = v;
        } else if (b.y == 0u) {
            m2o.w[i] = v.x; m2o.w[i + 1u] = v.y; m2o.w[i + 2u] = v.z; m2o.w[i + 3u] = v.w;
        } else {
            m1o.w[i] = v.x; m1o.w[i + 1u] = v.y; m1o.w[i + 2u] = v.z; m1o.w[i + 3u] = v.w;
        }""",
     """        if ((i & 3u) == 0u) mov[b.y].v[i >> 2u] = v;
        else { mow[b.y].w[i] = v.x; mow[b.y].w[i + 1u] = v.y; mow[b.y].w[i + 2u] = v.z; mow[b.y].w[i + 3u] = v.w; }"""),
]


def rewrite_bufidx(s, stats):
    if BUFIDX_READ_AT not in s or "layout(std430, binding = 0) readonly buffer GuestMem2Words" not in s:
        return s
    for a, b in BUFIDX:
        stats["bufidx"] += s.count(a)
        s = s.replace(a, b)
    if "b.y == 0u" in s or "r == 0u ?" in s:
        raise RuntimeError("buffer select left after the bufidx rewrite")
    s = s.replace(BUFIDX_READ_AT, BUFIDX_READ_AT + BUFIDX_READ, 1)
    if "mow[" in s or "mov[" in s:
        s, c = BUFIDX_WRITE_AT.subn(lambda m: m.group(0) + BUFIDX_WRITE, s, count=1)
        if c != 1:
            raise RuntimeError("stream-out declarations not found (bufidx)")
    return s


# Step 1A (--no-a16 turns it off; needs bufidx). gload4/3/2 and gstore4 stay generic: they test bounds and word alignment
# per call, which nouveau cannot fold, and in the skinning VS that is most of the code (7,617 instructions, 2,361 without).
# In a VS every fetch offset is `(…) * dc.X[k].w + C0` or `uint(gl_VertexID) * N + C0` with constant C0/N, so when the
# buffer bases (`.x`) and strides (`.w`) used are multiples of 16, the 16-byte (or 8-byte) alignment of each access is
# known at compile time. main() becomes a uniform branch between a copy of the body with the aligned helpers (one 128-bit
# or 64-bit access, the same per-word bounds tests as gload/gstore) and the original body. Calls whose alignment cannot be
# proven keep the original helper in the copy too. Exact: with base and stride multiples of 16, the original helpers take
# their aligned path, which reads/writes the same words (index (b.x >> 2) + (off >> 2) + k) under the same per-word
# conditions (`off + 4(k+1) > b.z` -> 0 / no store; the 128-bit path when `off <= b.z - 16`, which implies all four).
# The vector is read only when off < b.z (implied by any word in bounds), so b.x + off stays below the end of the guest
# buffer and (b.x + off) >> 4 is the same index. Not exact only if off + 4(k+1) wraps past 2^32 (an offset within 16 bytes
# of 4 GiB), where the original reads a word at a wrapped index and this returns 0.
A16_HELPERS = r"""
uvec4 gload4a(uvec4 b, uint off) {
    bool k0 = !(off + 4u > b.z), k1 = !(off + 8u > b.z), k2 = !(off + 12u > b.z), k3 = !(off + 16u > b.z);
    uvec4 v = off < b.z ? mv[b.y].v[(b.x + off) >> 4u] : uvec4(0u);
    return uvec4(k0 ? v.x : 0u, k1 ? v.y : 0u, k2 ? v.z : 0u, k3 ? v.w : 0u);
}
uvec3 gload3a(uvec4 b, uint off) {
    bool k0 = !(off + 4u > b.z), k1 = !(off + 8u > b.z), k2 = !(off + 12u > b.z);
    uvec4 v = off < b.z ? mv[b.y].v[(b.x + off) >> 4u] : uvec4(0u);
    return uvec3(k0 ? v.x : 0u, k1 ? v.y : 0u, k2 ? v.z : 0u);
}
uvec2 gload2a(uvec4 b, uint off) {
    bool k0 = !(off + 4u > b.z), k1 = !(off + 8u > b.z);
    uvec2 v = off < b.z ? mv2[b.y].v[(b.x + off) >> 3u] : uvec2(0u);
    return uvec2(k0 ? v.x : 0u, k1 ? v.y : 0u);
}
"""
# S3-R (a16z): when b.z is also included in the uniform `((...) & 15u) == 0u` guard,
# both `off` and `b.z` are multiples of 16 (or 8 for gload2a), so `off < b.z` implies all
# words of the vector are in bounds and `off >= b.z` implies none are — cutting 4 bounds checks
# + 4 conditional selects per gload4a/3a/2a and 4 fallback scalar stores per gstore4a.
A16Z_HELPERS = r"""
uvec4 gload4a(uvec4 b, uint off) {
    return off < b.z ? mv[b.y].v[(b.x + off) >> 4u] : uvec4(0u);
}
uvec3 gload3a(uvec4 b, uint off) {
    return off < b.z ? mv[b.y].v[(b.x + off) >> 4u].xyz : uvec3(0u);
}
uvec2 gload2a(uvec4 b, uint off) {
    return off < b.z ? mv2[b.y].v[(b.x + off) >> 3u] : uvec2(0u);
}
"""
A16_STORE_HELPERS = r"""
void gstore4a(uvec4 b, uint off, uvec4 v) {
    uint i = (b.x + off) >> 2u;
    if (b.z >= 16u && off <= b.z - 16u) { mov[b.y].v[i >> 2u] = v; return; }
    if (!(off + 4u > b.z)) mow[b.y].w[i] = v.x;
    if (!(off + 8u > b.z)) mow[b.y].w[i + 1u] = v.y;
    if (!(off + 12u > b.z)) mow[b.y].w[i + 2u] = v.z;
    if (!(off + 16u > b.z)) mow[b.y].w[i + 3u] = v.w;
}
"""
A16Z_STORE_HELPERS = r"""
void gstore4a(uvec4 b, uint off, uvec4 v) {
    if (off < b.z) mov[b.y].v[(b.x + off) >> 4u] = v;
}
"""
BSWAP_OLD = "uint bswap(uint x) { return (x << 24) | ((x << 8) & 0xFF0000u) | ((x >> 8) & 0xFF00u) | (x >> 24); }"
BSWAP_NEW = "uint bswap(uint x) { uint lo = bitfieldInsert(x >> 24u, x >> 16u, 8, 8); uint hi = bitfieldInsert(x >> 8u, x, 8, 8); return bitfieldInsert(lo, hi, 16, 16); }"
A16_MV2 = "layout(std430, binding = 1) readonly buffer GuestMemV2 { uvec2 v[]; } mv2[2];\n"
A16_OFF = re.compile(r"^\s*uint off = (\(uint\(R\[\d+\]\.[xyzw]\) \+ dc\.vtx\.[xyzw]\)|uint\(R\[\d+\]\.[xyzw]\)) \* "
                     r"(dc\.[a-z_]+\[\d+\])\.w \+ (\d+)u;\s*$")
A16_LOAD = re.compile(r"gload([234])\((dc\.[a-z_]+\[\d+\]), off \+ (\d+)u\)")
A16_STORE = re.compile(r"gstore4\((dc\.so\[\d+\]), uint\(gl_VertexID\) \* (\d+)u \+ (\d+)u, ")


def rewrite_a16(s, stats, a16z=True):
    if "mv[b.y]" not in s or not ("gload4(" in s or "gload3(" in s or "gload2(" in s or "gstore4(" in s):
        return s
    m = re.search(r"\nvoid main\(\) \{\n", s)
    if not m or s.count("void main()") != 1 or not s.rstrip().endswith("}"):
        raise RuntimeError("main() not found (a16)")
    head, body = s[:m.start() + 1], s[m.end():]
    out, conds, depth, cur, n = [], set(), 0, None, {"2": 0, "3": 0, "4": 0, "s": 0}
    for line in body.split("\n"):
        mo = A16_OFF.match(line)
        if "uint off =" in line:
            cur = (depth, mo.group(2), int(mo.group(3))) if mo else (depth, None, 0)
        def load(ml):
            if cur is None or cur[1] is None:
                return ml.group(0)
            a = 16 if ml.group(1) in "34" else 8
            if (cur[2] + int(ml.group(3))) % a:
                return ml.group(0)
            conds.add(ml.group(2) + ".x"); conds.add(cur[1] + ".w")
            if a16z:
                conds.add(ml.group(2) + ".z")
            n[ml.group(1)] += 1
            return "gload%sa(%s, off + %su)" % ml.group(1, 2, 3)
        def store(ms):
            if int(ms.group(2)) % 16 or int(ms.group(3)) % 16:
                return ms.group(0)
            conds.add(ms.group(1) + ".x")
            if a16z:
                conds.add(ms.group(1) + ".z")
            n["s"] += 1
            return "gstore4a(%s, uint(gl_VertexID) * %su + %su, " % ms.group(1, 2, 3)
        line = A16_LOAD.sub(load, line)
        line = A16_STORE.sub(store, line)
        if "gload4(" in line and "off + " not in line:
            raise RuntimeError("unexpected gload4 form (a16)")
        depth += line.count("{") - line.count("}")
        if cur is not None and depth < cur[0]:
            cur = None
        out.append(line)
    if not conds:
        return s
    helpers = A16Z_HELPERS if a16z else A16_HELPERS
    if n["2"]:
        if "mv[2];\n" not in head:
            raise RuntimeError("mv[2] declaration not found (a16)")
        head = head.replace("} mv[2];\n", "} mv[2];\n" + A16_MV2, 1)
    else:
        helpers = helpers[:helpers.index("uvec2 gload2a(")]
    if n["s"]:
        if "void gstore4(" not in head or "mov[2];\n" not in head:
            raise RuntimeError("gstore4/mov not found (a16)")
        helpers += (A16Z_STORE_HELPERS if a16z else A16_STORE_HELPERS)
    # helpers after the last translator helper that they need (gstore4 if any, else gload2), before the constant banks
    anchor = "void gstore4(" if "void gstore4(" in head else "uvec2 gload2("
    i = head.index(anchor)
    j = head.index("\n}\n", i) + 3
    head = head[:j] + helpers.lstrip("\n") + head[j:]
    cond = " | ".join(sorted(conds))
    # Both bodies inline in main(): as separate functions mesa keeps R[] as a global array and the fast copy compiles
    # to 4,737 instructions instead of 2,361 (20632AE9). `return;` in a body still ends the shader.
    fast, slow = "\n".join(out).rstrip(), body.rstrip()
    if not fast.endswith("}") or not slow.endswith("}"):
        raise RuntimeError("end of main() not found (a16)")
    new_main = "void main() {\nif (((%s) & 15u) == 0u) {\n%s\n} else {\n%s\n}\n}\n" % (cond, fast[:-1], slow[:-1])
    for k in ("2", "3", "4"):
        stats["a16_gload" + k] += n[k]
    stats["a16_gstore4"] += n["s"]
    stats["a16"] += 1
    return head + new_main


# G157 (renut-nx 2.9, `bool01`): the translator writes Latte's SET* results as `((cond) ? T : F)`, the whole right-hand
# side of an `int tN = ...;` or the argument of a floatBitsToInt(...). A select of the constants 1/0 is a conversion of
# the bool, the same bits: 0x3F800000/0 is floatBitsToInt(float(c)) (1.0 and 0.0), -1/0 is -int(c), 1/0 is int(c),
# 1.0/0.0 is float(c), and 0/0x3F800000 is the first with !c. Only a condition with balanced parentheses and no ?, ; or
# comma, between the opening parenthesis of the ternary and its own, is taken, so the ternary is exactly that text.
BOOL01 = re.compile(r"\(\((?P<c>[^?;,{}]+)\) \? (?P<t>0x3F800000|-1|1|1\.0|0) : (?P<f>0|0\.0|int\(0x3F800000u\))\)")
BOOL01_FORMS = {
    ("0x3F800000", "0"): "floatBitsToInt(float({c}))",
    ("-1", "0"): "(-int({c}))",
    ("1", "0"): "int({c})",
    ("1.0", "0.0"): "float({c})",
    ("0", "int(0x3F800000u)"): "floatBitsToInt(float(!({c})))",
}


def balanced(text):
    depth = 0
    for ch in text:
        depth += ch == "("
        depth -= ch == ")"
        if depth < 0:
            return False
    return depth == 0


def rewrite_bool01(s, stats):
    def sub(m):
        form = BOOL01_FORMS.get((m.group("t"), m.group("f")))
        if form is None or not balanced(m.group("c")):
            return m.group(0)
        stats["bool01"] += 1
        return "(" + form.format(c="(" + m.group("c") + ")") + ")"
    return BOOL01.sub(sub, s)


def rewrite(s, fastmul=True, fastload=True, faststore=True, bufidx=True, a16=True, a16z=True, fastbswap=True, infclamp=True,
            bool01=False):
    stats = {"gload4": 0, "gload3": 0, "gload2": 0, "gstore4": 0, "fastmul": 0, "infclamp": 0, "fastbswap": 0, "bufidx": 0,
             "a16": 0, "a16_gload4": 0, "a16_gload3": 0, "a16_gload2": 0, "a16_gstore4": 0, "bool01": 0}
    if fastmul:
        s, c = MUL_NI.subn("float mul_ni(float a, float b) { return a * b; }", s)
        stats["fastmul"] = c
        if infclamp and c:
            # G138: the game's RECIP_IEEE / RECIPSQRT_IEEE give +-inf for 0; Latte's MUL/MULADD turn 0 * inf into 0, a plain
            # a * b into NaN (white cloth, missing hair). Clamping them to +-FLT_MAX keeps 0 * x = 0 at the cost of a min.
            s, c1 = RSQ_IEEE.subn(r"floatBitsToInt(min(\1, 3.40282347e38));", s)
            s, c2 = RCP_IEEE.subn(r"floatBitsToInt(clamp(\1, -3.40282347e38, 3.40282347e38));", s)
            stats["infclamp"] = c1 + c2
    if fastbswap and BSWAP_OLD in s:
        s = s.replace(BSWAP_OLD, BSWAP_NEW, 1)
        stats["fastbswap"] = 1
    if fastload and "uint gload(" in s and "m2v" in s and "uint gword(" in s:
        for n, pat in CHAINS:
            def sub(m, n=n):
                ks = [int(m.group(2 + j)) for j in range(n)]
                if any(ks[j] != ks[0] + 4 * j for j in range(n)):
                    return m.group(0)
                stats["gload%d" % n] += 1
                return "gload%d(%s, off + %du)" % (n, m.group(1), ks[0])
            s = pat.sub(sub, s)
        if stats["gload4"] or stats["gload3"] or stats["gload2"]:
            s, c = GLOAD_END.subn(lambda m: m.group(1) + HELPERS.lstrip("\n"), s, count=1)
            if c != 1:
                raise RuntimeError("gload() definition not found")
    if faststore:
        s = rewrite_stores(s, stats)
    if bufidx:
        s = rewrite_bufidx(s, stats)
        if a16:
            s = rewrite_a16(s, stats, a16z=a16z)
    if bool01:
        s = rewrite_bool01(s, stats)
    return s, stats


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    fastmul = "--no-fastmul" not in sys.argv
    fastload = "--no-fastload" not in sys.argv
    faststore = "--no-faststore" not in sys.argv
    bufidx = "--no-bufidx" not in sys.argv
    a16 = "--no-a16" not in sys.argv
    a16z = "--no-a16z" not in sys.argv
    fastbswap = "--no-fastbswap" not in sys.argv
    infclamp = "--no-infclamp" not in sys.argv
    bool01 = "--bool01" in sys.argv
    src, dst = args
    os.makedirs(dst, exist_ok=True)
    keys = ("gload4", "gload3", "gload2", "gstore4", "fastmul", "infclamp", "fastbswap", "bufidx", "a16", "a16_gload4", "a16_gload3", "a16_gload2",
            "a16_gstore4", "bool01")
    tot = dict({"files": 0, "changed": 0}, **{k: 0 for k in keys})
    for p in sorted(glob.glob(os.path.join(src, "*.glsl"))):
        with open(p, "rb") as f:
            s = f.read().decode("utf-8")
        s2, st = rewrite(s, fastmul, fastload, faststore, bufidx, a16, a16z, fastbswap, infclamp, bool01)
        tot["files"] += 1
        if st["gload4"] or st["gload3"] or st["gload2"] or st["gstore4"] or st["bufidx"] or st["fastbswap"] or st["bool01"]:
            tot["changed"] += 1
        for k in keys:
            tot[k] += st[k]
        with open(os.path.join(dst, os.path.basename(p)), "wb") as f:
            f.write(s2.encode("utf-8"))
    print(" ".join("%s=%d" % kv for kv in tot.items()))


if __name__ == "__main__":
    main()
