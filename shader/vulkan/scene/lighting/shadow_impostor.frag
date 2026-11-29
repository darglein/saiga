#version 450
/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */
#extension GL_GOOGLE_include_directive : require

// The impostor casters (S27c, H15): the ray from the light through the card point (a cascade: parallel to the light's
// direction from the card point; ATLAS_DEPTH: from the light's position), the reconstructed surface of impostor.frag
// with the coverage's alpha test 0.5; its depth: a cascade's projected depth of the point moved away from the light by
// the impostor bias (the push constant, m: RenderSceneParameters::impostorShadowBias texels of the cascade; the 8-bit
// depth would shadow the impostor's own surface), pancaked as the other casters; the atlas the linear depth
// distance(light, p) / range.

#define IMPOSTOR_FRAGMENT
#include "../instance_common.glsl"
#include "../impostor_common.glsl"
#include "scene_block.glsl"

layout(push_constant) uniform Push
{
    mat4 viewProj;
    float alpha;
    float bias, pad1, pad2;
    vec4 light;
}
pc;

layout(location = 0) in vec3 inCardPos;
layout(location = 1) flat in uint inMesh;
layout(location = 2) flat in vec4 inRotation;
layout(location = 3) flat in vec4 inOriginScale;
layout(location = 4) flat in uvec3 inFrames;
layout(location = 5) flat in vec3 inWeights;
layout(location = 6) flat in vec3 inViewObject;
#if !defined(ATLAS_DEPTH) && !defined(IMPOSTOR_CARD)
// S27f: the reconstructed depth is never in front of the card (the vertex shader biases the card like the surface)
layout(depth_greater) out float gl_FragDepth;
#endif

void main()
{
    uint mi = inMesh;
    float scale  = max(inOriginScale.w, 1e-20);
#ifdef ATLAS_DEPTH
    vec3 o = rotateQuatInverse(inRotation, pc.light.xyz - inOriginScale.xyz) / scale;
    vec3 w = rotateQuatInverse(inRotation, normalize(inCardPos - pc.light.xyz));
#else
    // The light the cascades were fitted to (in steps; the shading's light moves every frame)
    vec3 L = normalize(lighting.shadowFitLight.xyz);
    vec3 o = rotateQuatInverse(inRotation, inCardPos - inOriginScale.xyz) / scale;
    vec3 w = rotateQuatInverse(inRotation, -L);
#endif
#ifdef IMPOSTOR_CARD
    // S27f: the cheap caster: the dominant frame's coverage on the card, the card's own depth (no gl_FragDepth: early
    // depth)
    uint a = inWeights.x >= inWeights.y ? (inWeights.x >= inWeights.z ? 0u : 2u) : (inWeights.y >= inWeights.z ? 1u : 2u);
    // A dominant frame nearly edge-on to the light (e.g. a one-view billboard at 0 degrees capture elevation under a
    // light along its plane) has almost no coverage on the card: the reconstruction's coverage instead, still with the
    // card's depth (CodeRabbit). w and the frames are the instance's (an orthographic light): the branch is uniform per
    // primitive, the helpers' derivatives stay defined
    if (abs(dot(w, impostorFrameDirection(mi, inFrames[a]))) < 0.25)
    {
        ImpostorSurface s;
        if (!impostorReconstruct(mi, o, w, inFrames, inWeights, inViewObject, s) || s.coverage < 0.5) discard;
    }
    else if (impostorCardCoverage(mi, o, w, inFrames[a]) < 0.5)
        discard;
#else
    ImpostorSurface s;
    if (!impostorReconstruct(mi, o, w, inFrames, inWeights, inViewObject, s) || s.coverage < 0.5) discard;
    vec3 p = inOriginScale.xyz + rotateQuat(inRotation, (o + s.t * w) * scale);
#ifdef ATLAS_DEPTH
    gl_FragDepth = clamp(length(p - pc.light.xyz) * pc.light.w, 0.0, 1.0);
#else
    vec4 clip    = pc.viewProj * vec4(p - L * pc.bias, 1.0);
    // Never in front of the (biased) card: max with its depth keeps the depth_greater promise (rounding only)
    gl_FragDepth = clamp(max(max(clip.z / clip.w, 0.0), gl_FragCoord.z), 0.0, 1.0);
#endif
#endif
}
