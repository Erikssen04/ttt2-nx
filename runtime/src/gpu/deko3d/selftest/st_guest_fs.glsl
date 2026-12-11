#version 460
// nx F2.3e (b): the pixel shader reads MEM2 too, and the colours come from the uniform buffer.
layout(std430, binding = 1) readonly buffer GuestMem2Vec4s { uvec4 v[]; } m2v;
layout(binding = 0, std140) uniform Test {
    uvec4 probe;
    vec4 ok, vs_bad, ps_bad, both_bad;
} t;
layout(location = 0) flat in uint vs_ok;
layout(location = 0) out vec4 color;
void main() {
    bool ps_ok = m2v.v[t.probe.z].x == t.probe.w;
    color = vs_ok != 0u ? (ps_ok ? t.ok : t.ps_bad) : (ps_ok ? t.vs_bad : t.both_bad);
}
