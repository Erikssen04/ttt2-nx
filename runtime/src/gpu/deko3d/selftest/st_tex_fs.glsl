#version 460
// nx F2.3g (h): only a texture read, as the title's PS does (o0 = v0 * texture(tex0, v1.xy)), through the
// renderer's descriptor sets and the handle the translated shaders get (image 0, sampler 0): the grey texture.
layout(binding = 0) uniform sampler2D tex0;
layout(location = 0) out vec4 o0;
void main() { o0 = texture(tex0, vec2(0.5)); }
