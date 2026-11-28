#version 450
/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */
#extension GL_GOOGLE_include_directive : require

// The impostor bake (S27c, H14; ImpostorBaker): LOD 0 of a mesh in mesh space through a frame's orthographic camera
// (viewProj: mesh space -> clip, the sphere's front at depth 0), with the varyings of the class's fragment shader in
// its IMPOSTOR_BAKE variant: flat.frag (material 0 of the bake's material buffer, the colour word, the normal, uv, the
// position relative to the sphere centre) or, BAKE_FOLIAGE, prototype_foliage.frag (the position, the normal, the
// foliage texture layer and uv, the AO; no wind). Normals stay in mesh space (the impostor's object-space normals).

layout(location = 0) in vec3 inPosition;
layout(location = 1) in uint inNormal;
layout(location = 2) in uint inColor;
layout(location = 3) in vec2 inUv;

layout(push_constant) uniform BakePush
{
    mat4 viewProj;
    vec4 dirRadius;  // xyz the frame direction (towards the capture camera), w the sphere radius
    vec4 centre;     // xyz the sphere centre
}
bake;

vec3 bakeDecodeOct(uint v)
{
    vec2 e = unpackSnorm2x16(v);
    vec3 n = vec3(e, 1.0 - abs(e.x) - abs(e.y));
    if (n.z < 0.0) n.xy = (1.0 - abs(n.yx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
    return normalize(n);
}

#ifdef BAKE_FOLIAGE
layout(location = 0) out vec3 outPos;
layout(location = 1) out vec3 outNormal;
layout(location = 2) out vec3 outUvLayer;
layout(location = 3) out float outAo;
layout(location = 4) flat out float outLod;
#else
layout(location = 0) flat out uint outMaterial;
layout(location = 1) flat out uint outColor;
layout(location = 2) out vec3 outNormal;
layout(location = 3) out vec2 outUv;
layout(location = 4) out vec3 outRelPos;
#endif

void main()
{
    vec3 rel = inPosition - bake.centre.xyz;
#ifdef BAKE_FOLIAGE
    uint layerBits = inColor & 0xFFu;
    outPos         = rel;
    outNormal      = bakeDecodeOct(inNormal);
    outUvLayer     = vec3(inUv, layerBits == 0xFFu ? -1.0 : float(layerBits));
    outAo          = float((inColor >> 8) & 0xFFu) / 255.0;
    outLod         = 0.0;
#else
    outMaterial = 0u;
    outColor    = inColor;
    outNormal   = bakeDecodeOct(inNormal);
    outUv       = inUv;
    outRelPos   = rel;
#endif
    gl_Position = bake.viewProj * vec4(inPosition, 1.0);
}
