#version 450
/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_demote_to_helper_invocation : require

// The impostor LOD of RenderScene (S27c, docs/engine_design.md §10.4, H13): the camera ray through the card point in mesh
// space, the reconstructed surface of the three frames (impostorReconstruct: albedo, coverage, object-space normal,
// roughness, metalness, the depth's parallax step), its depth written (never in front of the card: depth_less in
// reversed-Z) and lit with shadeSurface as every surface (no baked light: any time of day; the shadows received at the
// reconstructed position), the material's emissive as a constant. Coverage: alpha to coverage with MSAA, else the alpha
// test 0.5 (as the foliage). FarFrame farC.x: the debug tint by the frame of the largest weight.

#define IMPOSTOR_FRAGMENT
#include "instance_common.glsl"
#include "impostor_common.glsl"
#include "lighting/lighting.glsl"

layout(std430, set = 0, binding = 11) readonly buffer Materials
{
    Material materials[];
};

layout(push_constant) uniform Push
{
    mat4 viewProj;
    float alpha;
    float preExposure;
    uint linear;
    uint pad;
}
pc;

layout(location = 0) in vec3 inCardPos;
layout(location = 1) flat in uint inMesh;
layout(location = 2) flat in vec4 inRotation;
layout(location = 3) flat in vec4 inOriginScale;
layout(location = 4) flat in uvec3 inFrames;
layout(location = 5) flat in vec3 inWeights;
layout(location = 6) flat in vec3 inViewObject;

layout(location = 0) out vec4 outColor;
layout(depth_less) out float gl_FragDepth;

// A colour per frame index (the debug tint)
vec3 frameTint(uint k)
{
    uint h = k * 2654435761u;
    return vec3(float(h & 255u), float((h >> 8) & 255u), float((h >> 16) & 255u)) / 255.0 * 0.7 + 0.3;
}

void main()
{
    uint mi = inMesh;
    float scale  = max(inOriginScale.w, 1e-20);
    // The camera (the origin) and the ray in mesh space
    vec3 o = rotateQuatInverse(inRotation, -inOriginScale.xyz) / scale;
    vec3 w = rotateQuatInverse(inRotation, normalize(inCardPos));
    ImpostorSurface s;
    if (!impostorReconstruct(mi, o, w, inFrames, inWeights, inViewObject, s)) discard;
    // The coverage sharpened to about one pixel around the alpha test (alpha to coverage; as the foliage's cards): the
    // frames' blend is translucent where they disagree
    float a = clamp((s.coverage - 0.5) / max(fwidth(s.coverage), 1e-4) + 0.5, 0.0, 1.0);
    if (a <= 0.0 || (lighting.camera.w < 1.5 && s.coverage < 0.5)) discard;
    // S27f: the last derivative is above; helper and demoted lanes (discard is a demote) stop here instead of shading.
    // Every later sample takes an explicit LOD, except the shadow comparisons, whose textures have one mip and equal
    // min / mag filters (their implicit LOD cannot change the result)
    if (helperInvocationEXT()) return;

    vec3 p        = inOriginScale.xyz + rotateQuat(inRotation, (o + s.t * w) * scale);
    vec4 clip     = pc.viewProj * vec4(p, 1.0);
    gl_FragDepth  = min(clip.z / clip.w, gl_FragCoord.z);

    Material mat    = materials[meshes[mi].material];
    vec3 n          = normalize(rotateQuat(inRotation, s.normal));
    vec3 albedo     = impostorFoliage(mi) ? prototypeAlbedo(s.albedo) : s.albedo;
    SurfaceInput si = surfaceInput(albedo, n, p);
    si.roughness    = s.material.x;
    si.metalness    = s.material.y;
    si.emissive     = mat.emissiveRoughness.xyz;
    if (farC.x > 0.5) si.tint = frameTint(s.frame);
    vec3 lit = shadeSurface(si);
    if (debugViewActive())
        outColor = vec4(lit, a);
    else if (pc.linear != 0u)
        outColor = vec4(max(lit, vec3(0.0)) * pc.preExposure, a);
    else
        outColor = vec4(linearToSrgb(clamp(lit, vec3(0.0), vec3(1.0))), a);
}
