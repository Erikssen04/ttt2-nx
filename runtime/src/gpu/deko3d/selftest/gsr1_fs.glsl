#version 460
//============================================================================================================
//
//                  Copyright (c) 2025, Qualcomm Innovation Center, Inc. All rights reserved.
//                              SPDX-License-Identifier: BSD-3-Clause
//
// Adapted from Snapdragon Game Super Resolution v1 (sgsr1_shader_mobile_edge_direction.frag)
// for deko3d single-pass present() upscaling on Switch (Maxwell GM20B).
//============================================================================================================

layout(binding = 0) uniform sampler2D tex0;
layout(std140, binding = 0) uniform Gsr1Params {
    vec4 inv_src_dst; // xy = 1/src_img_wh, zw = 1/dst_wh
    vec4 src_rect;    // xy = uv offset, zw = uv scale
    vec4 src_size;    // xy = src_img_wh, zw = unused
};
layout(location = 0) out vec4 o0;

#define OperationMode 1
#define EdgeThreshold (8.0 / 255.0)
#define EdgeSharpness 2.0

float fastLanczos2(float x) {
    float wA = x - 4.0;
    float wB = x * wA - wA;
    wA *= wA;
    return wB * wA;
}

vec2 weightY(float dx, float dy, float c, vec3 data) {
    float std = data.x;
    vec2 dir = data.yz;
    float edgeDis = (dx * dir.y) + (dy * dir.x);
    float x = ((dx * dx) + (dy * dy)) + ((edgeDis * edgeDis) * ((clamp((c * c) * std, 0.0, 1.0) * 0.7) - 1.0));
    float w = fastLanczos2(x);
    return vec2(w, w * c);
}

vec2 edgeDirection(vec4 left, vec4 right) {
    float RxLz = right.x - left.z;
    float RwLy = right.w - left.y;
    vec2 delta = vec2(RxLz + RwLy, RxLz - RwLy);
    float lengthInv = inversesqrt((delta.x * delta.x + 6.2e-05) + (delta.y * delta.y));
    return delta * lengthInv;
}

void main() {
    vec2 rcp = inv_src_dst.xy;
    vec2 uv_min = src_rect.xy + 0.5 * rcp;
    vec2 uv_max = src_rect.xy + src_rect.zw - 0.5 * rcp;
    vec2 uv = src_rect.xy + (gl_FragCoord.xy * inv_src_dst.zw) * src_rect.zw;
    vec2 clamped_uv = clamp(uv, uv_min, uv_max);

    vec4 color;
    color.rgb = textureLod(tex0, clamped_uv, 0.0).rgb;

    vec2 imgCoord = uv * src_size.xy + vec2(-0.5, 0.5);
    vec2 imgCoordPixel = floor(imgCoord);
    vec2 coord = imgCoordPixel * rcp;
    vec2 pl = imgCoord - imgCoordPixel;

    vec4 left = textureGather(tex0, clamp(coord, uv_min, uv_max), OperationMode);
    float edgeVote = abs(left.z - left.y) + abs(color.g - left.y) + abs(color.g - left.z);
    if (edgeVote > EdgeThreshold) {
        coord.x += rcp.x;
        vec4 right = textureGather(tex0, clamp(coord + vec2(rcp.x, 0.0), uv_min, uv_max), OperationMode);
        vec4 upDown;
        upDown.xy = textureGather(tex0, clamp(coord + vec2(0.0, -rcp.y), uv_min, uv_max), OperationMode).wz;
        upDown.zw = textureGather(tex0, clamp(coord + vec2(0.0,  rcp.y), uv_min, uv_max), OperationMode).yx;

        float mean = (left.y + left.z + right.x + right.w) * 0.25;
        left -= vec4(mean);
        right -= vec4(mean);
        upDown -= vec4(mean);
        color.a = color.g - mean;

        float sum = (abs(left.x) + abs(left.y) + abs(left.z) + abs(left.w)) +
                    (abs(right.x) + abs(right.y) + abs(right.z) + abs(right.w)) +
                    (abs(upDown.x) + abs(upDown.y) + abs(upDown.z) + abs(upDown.w));
        float sumMean = min(1.014185e+01 / max(sum, 1e-6), 255.0);
        float std = sumMean * sumMean;

        vec3 data = vec3(std, edgeDirection(left, right));

        vec2 aWY = weightY(pl.x, pl.y + 1.0, upDown.x, data);
        aWY += weightY(pl.x - 1.0, pl.y + 1.0, upDown.y, data);
        aWY += weightY(pl.x - 1.0, pl.y - 2.0, upDown.z, data);
        aWY += weightY(pl.x, pl.y - 2.0, upDown.w, data);
        aWY += weightY(pl.x + 1.0, pl.y - 1.0, left.x, data);
        aWY += weightY(pl.x, pl.y - 1.0, left.y, data);
        aWY += weightY(pl.x, pl.y, left.z, data);
        aWY += weightY(pl.x + 1.0, pl.y, left.w, data);
        aWY += weightY(pl.x - 1.0, pl.y - 1.0, right.x, data);
        aWY += weightY(pl.x - 2.0, pl.y - 1.0, right.y, data);
        aWY += weightY(pl.x - 2.0, pl.y, right.z, data);
        aWY += weightY(pl.x - 1.0, pl.y, right.w, data);

        float finalY = aWY.y / max(aWY.x, 1e-6);
        float maxY = max(max(left.y, left.z), max(right.x, right.w));
        float minY = min(min(left.y, left.z), min(right.x, right.w));
        float deltaY = clamp(EdgeSharpness * finalY, minY, maxY) - color.a;
        deltaY = clamp(deltaY, -23.0 / 255.0, 23.0 / 255.0);

        color.rgb = clamp(color.rgb + deltaY, 0.0, 1.0);
    }

    o0 = vec4(color.rgb, 1.0);
}
