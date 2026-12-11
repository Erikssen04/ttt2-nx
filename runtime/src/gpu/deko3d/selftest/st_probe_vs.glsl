#version 460
// nx F2.3g (g): what the translated shaders see, with their own bindings (the replayed draw's DrawConstants
// uniform buffer and the guest memory storage buffers, latte/translate.cpp, deko dialect), written raw into a
// storage buffer of the readback block (binding 6) by vertex 0 and compared there with what the CPU sees.
// Layout of pr.v: 0-86 DrawConstants as uvec4s; 87-90 vertices 0-3 of vb[0] (16 raw bytes from each, no swap);
// 91-106 VS banks 0-3, vec4s 0-3; 107-114 PS banks 0-1, vec4s 0-3; 115 the end marker.
layout(std430, binding = 0) readonly buffer GuestMem2Words { uint w[]; } m2w;
layout(std430, binding = 1) readonly buffer GuestMem2Vec4s { uvec4 v[]; } m2v;
layout(std430, binding = 2) readonly buffer GuestMem1Words { uint w[]; } m1w;
layout(std430, binding = 3) readonly buffer GuestMem1Vec4s { uvec4 v[]; } m1v;
layout(std430, binding = 6) writeonly buffer Probe { uvec4 v[]; } pr;
layout(binding = 0, std140) uniform DrawConstants {
    uvec4 vs_cb[16];
    uvec4 ps_cb[16];
    uvec4 vs_buf[16];
    uvec4 ps_buf[16];
    uvec4 vb[16];
    uvec4 so[4];
    uvec4 vtx;
    vec4 params;
    uvec4 scaled;
} dc;

uint gword(uint r, uint i) { return r == 0u ? m2w.w[i] : m1w.w[i]; }
uint gload(uvec4 b, uint off, uint n) {
    if (off + n > b.z) return 0u;
    uint a = off + (b.x & 3u);
    uint i = (b.x >> 2u) + (a >> 2u), s = (a & 3u) * 8u;
    uint v = gword(b.y, i);
    if (s != 0u) v = (v >> s) | (gword(b.y, i + 1u) << (32u - s));
    return v;
}
uvec4 kcv(uvec4 b, uint index) {
    if (index * 16u + 16u > b.z) return uvec4(0xDEADBEEFu);
    uint i = (b.x >> 4u) + index;
    return b.y == 0u ? m2v.v[i] : m1v.v[i];
}

void main() {
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
    if (gl_VertexID != 0) return;
    for (int i = 0; i < 16; ++i) {
        pr.v[i] = dc.vs_cb[i];
        pr.v[16 + i] = dc.ps_cb[i];
        pr.v[32 + i] = dc.vs_buf[i];
        pr.v[48 + i] = dc.ps_buf[i];
        pr.v[64 + i] = dc.vb[i];
    }
    for (int i = 0; i < 4; ++i) pr.v[80 + i] = dc.so[i];
    pr.v[84] = dc.vtx;
    pr.v[85] = floatBitsToUint(dc.params);
    pr.v[86] = dc.scaled;
    for (uint v = 0u; v < 4u; ++v) {
        uint off = (v + dc.vtx.x) * dc.vb[0].w;
        pr.v[87u + v] = uvec4(gload(dc.vb[0], off, 4u), gload(dc.vb[0], off + 4u, 4u), gload(dc.vb[0], off + 8u, 4u),
                              gload(dc.vb[0], off + 12u, 4u));
    }
    for (uint b = 0u; b < 4u; ++b)
        for (uint k = 0u; k < 4u; ++k) pr.v[91u + b * 4u + k] = kcv(dc.vs_cb[b], k);
    for (uint b = 0u; b < 2u; ++b)
        for (uint k = 0u; k < 4u; ++k) pr.v[107u + b * 4u + k] = kcv(dc.ps_cb[b], k);
    pr.v[115] = uvec4(0x600DF00Du, 0x600DF00Du, 0x600DF00Du, 0x600DF00Du);
}
