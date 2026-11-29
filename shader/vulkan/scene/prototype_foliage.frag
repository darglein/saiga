#version 450
/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_demote_to_helper_invocation : require

// The PrototypeFoliage pipeline class of RenderScene (S19a): the prototype's foliage.frag with the lighting block. The
// opaque parts (layer < 0) and the alpha tested leaf cards (alpha to coverage with MSAA, the alpha cutoff of the
// block); the LOD tint from the compacted entry's LOD bits, the prototype's output. The foliage texture is binding 1 of
// set 1 (scene_block.glsl). Lit by shadeSurface (S36) with the leaves' and the bark's colours (wrapped diffuse for the
// cards) and the AO in the physical path, the studio environment's clay albedo in clay mode. S27c, IMPOSTOR_BAKE
// (ImpostorBaker with impostor_bake.vert's BAKE_FOLIAGE): the impostor bake's variant: the leaves' and the bark's
// physical albedo times the AO (linear into the sRGB target), the hard coverage of the cutoff, the mesh-space normal
// and the depth along the frame direction, the roughness (no lighting, no LOD tint).

#ifdef IMPOSTOR_BAKE
#    include "lighting/scene_block.glsl"

#    include "../world/prototype_shading.glsl"
layout(push_constant) uniform BakePush
{
    mat4 viewProj;
    vec4 dirRadius;  // xyz the frame direction, w the sphere radius
    vec4 centre;
}
bake;
#else
#    include "lighting/lighting.glsl"

layout(push_constant) uniform Push
{
    mat4 viewProj;
    float alpha;
    float preExposure;
    uint linear;
    uint pad;
}
pc;
#endif

// Position relative to the camera
layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec3 inUvLayer;
layout(location = 3) in float inAo;
layout(location = 4) flat in float inLod;

#ifdef IMPOSTOR_BAKE
layout(location = 0) out vec4 outAlbedo;
layout(location = 1) out vec4 outNormalDepth;
layout(location = 2) out vec2 outMaterial;

void main()
{
    bool card = inUvLayer.z >= 0.0;
    if (card && texture(foliage, inUvLayer).r < lighting.foliageParams.x) discard;
    vec3 N = normalize(inNormal);
    if (!gl_FrontFacing) N = -N;
    vec3 albedo    = (card ? lighting.albedoLeaves.rgb : lighting.albedoBark.rgb) * inAo;
    float depth    = clamp(dot(inPos, bake.dirRadius.xyz) / bake.dirRadius.w * 0.5 + 0.5, 0.0, 1.0);
    outAlbedo      = vec4(albedo, 1.0);
    outNormalDepth = vec4(N * 0.5 + 0.5, depth);
    outMaterial    = vec2(card ? 0.6 : 0.9, 0.0);
}
#else
layout(location = 0) out vec4 outColor;

void main()
{
    float alpha = 1.0;
    if (inUvLayer.z >= 0.0)
    {
        alpha = foliageCoverage(foliage, inUvLayer, lighting.foliageParams.x);
        if (alpha <= 0.0 || (lighting.camera.w < 1.5 && alpha < 0.5)) discard;
    }
    // S27f: helper and demoted lanes stop after the last derivative (later samples: an explicit LOD, or one mip with
    // equal min / mag filters, see impostor.frag)
    if (helperInvocationEXT()) return;

    vec3 N = normalize(inNormal);
    bool card       = inUvLayer.z >= 0.0;
    SurfaceInput si = surfaceInput(prototypeAlbedo(card ? lighting.albedoLeaves.rgb : lighting.albedoBark.rgb), N, inPos);
    si.ao           = inAo;
    si.roughness    = card ? 0.6 : 0.9;
    if (card) si.flags |= surfaceFoliage;
    if (lighting.debug.x > 0.5) si.tint = lodTint(inLod);
    vec3 c = shadeSurface(si);
    if (debugViewActive())
    {
        outColor = vec4(c, clamp(alpha, 0.0, 1.0));
        return;
    }
    outColor = protoFinalColor(c, clamp(alpha, 0.0, 1.0), pc.linear != 0u ? pc.preExposure : 0.0);
}
#endif
