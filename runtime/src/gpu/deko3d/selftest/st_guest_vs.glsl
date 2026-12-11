#version 460
// nx F2.3e (b): the same triangle, its position scaled by a word read from MEM2 through the 1 GiB storage buffer
// (as the translated shaders read guest memory) and compared with what the CPU read there (uniform buffer).
layout(std430, binding = 0) readonly buffer GuestMem2Words { uint w[]; } m2w;
layout(std430, binding = 1) readonly buffer GuestMem2Vec4s { uvec4 v[]; } m2v;
layout(binding = 0, std140) uniform Test {
    uvec4 probe;   // x: word index, y: the word, z: vec4 index, w: the vec4's first word
    vec4 ok, vs_bad, ps_bad, both_bad;
} t;
layout(location = 0) flat out uint vs_ok;
void main() {
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
    vs_ok = (m2w.w[t.probe.x] == t.probe.y && m2v.v[t.probe.z].x == t.probe.w) ? 1u : 0u;
}
