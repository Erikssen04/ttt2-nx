#version 460
// Fast FXAA 3.11 Console-style pass for present() (single-pass edge AA on Maxwell GM20B).
layout(binding = 0) uniform sampler2D tex0;
layout(std140, binding = 0) uniform FxaaParams {
    vec4 inv_src_dst; // xy = 1/src_img_wh, zw = 1/dst_wh
    vec4 src_rect;    // xy = uv offset, zw = uv scale
};
layout(location = 0) out vec4 o0;

float luma(vec3 c) {
    return dot(c, vec3(0.299, 0.587, 0.114));
}

void main() {
    vec2 uv = src_rect.xy + (gl_FragCoord.xy * inv_src_dst.zw) * src_rect.zw;
    vec2 rcp = inv_src_dst.xy;
    vec2 uv_min = src_rect.xy + 0.5 * rcp;
    vec2 uv_max = src_rect.xy + src_rect.zw - 0.5 * rcp;

    vec4 center = texture(tex0, clamp(uv, uv_min, uv_max));
    vec3 rgbM  = center.rgb;
    vec3 rgbNW = texture(tex0, clamp(uv + vec2(-0.5, -0.5) * rcp, uv_min, uv_max)).rgb;
    vec3 rgbNE = texture(tex0, clamp(uv + vec2( 0.5, -0.5) * rcp, uv_min, uv_max)).rgb;
    vec3 rgbSW = texture(tex0, clamp(uv + vec2(-0.5,  0.5) * rcp, uv_min, uv_max)).rgb;
    vec3 rgbSE = texture(tex0, clamp(uv + vec2( 0.5,  0.5) * rcp, uv_min, uv_max)).rgb;

    float lM  = luma(rgbM);
    float lNW = luma(rgbNW);
    float lNE = luma(rgbNE);
    float lSW = luma(rgbSW);
    float lSE = luma(rgbSE);

    float lMin = min(lM, min(min(lNW, lNE), min(lSW, lSE)));
    float lMax = max(lM, max(max(lNW, lNE), max(lSW, lSE)));
    float lRange = lMax - lMin;

    if (lRange < max(0.05, lMax * 0.125)) {
        o0 = vec4(rgbM, center.a);
        return;
    }

    vec2 dir;
    dir.x = -((lNW + lNE) - (lSW + lSE));
    dir.y =  ((lNW + lSW) - (lNE + lSE));

    float dirReduce = max((lNW + lNE + lSW + lSE) * (0.25 * 0.125), 1.0 / 128.0);
    float rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);
    dir = clamp(dir * rcpDirMin, vec2(-8.0), vec2(8.0)) * rcp;

    vec3 rgbA = 0.5 * (
        texture(tex0, clamp(uv + dir * (1.0 / 3.0 - 0.5), uv_min, uv_max)).rgb +
        texture(tex0, clamp(uv + dir * (2.0 / 3.0 - 0.5), uv_min, uv_max)).rgb);
    vec3 rgbB = rgbA * 0.5 + 0.25 * (
        texture(tex0, clamp(uv + dir * -0.5, uv_min, uv_max)).rgb +
        texture(tex0, clamp(uv + dir *  0.5, uv_min, uv_max)).rgb);

    float lB = luma(rgbB);
    o0 = vec4((lB < lMin || lB > lMax) ? rgbA : rgbB, center.a);
}
