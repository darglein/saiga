#version 450
/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */
#extension GL_GOOGLE_include_directive : require

// The impostor casters (S27c, H15; ShadowPipelineTable's impostor entries): the card of impostor.vert facing the shadow
// light instead of the camera. A cascade: the orthographic light of the lighting block (shadowLight.xyz, towards the
// light), the card's half size the radius, the instance with the far rules of the main camera (as shadow_depth.vert);
// ATLAS_DEPTH (a face of the shadow atlas): the perspective light of the push constant, no far rule (a cached face does
// not depend on the camera). The frames of the light's direction; the fragment shader reconstructs the caster's depth.

#include "../instance_common.glsl"
#include "../impostor_common.glsl"
#include "scene_block.glsl"

layout(std430, set = 0, binding = 10) readonly buffer Compacted
{
    uvec2 compacted[];
};

layout(location = 0) in vec3 inPosition;

layout(push_constant) uniform Push
{
    mat4 viewProj;
    float alpha;
    float bias, pad1, pad2;
    // ATLAS_DEPTH: xyz the light (camera-relative), w 1 / range
    vec4 light;
}
pc;

layout(location = 0) out vec3 outCardPos;
layout(location = 1) flat out uint outMesh;
layout(location = 2) flat out vec4 outRotation;
layout(location = 3) flat out vec4 outOriginScale;
layout(location = 4) flat out uvec3 outFrames;
layout(location = 5) flat out vec3 outWeights;
layout(location = 6) flat out vec3 outViewObject;

void main()
{
#ifdef ATLAS_DEPTH
    ImpostorInstance inst = impostorInstance(compacted[gl_InstanceIndex], pc.alpha, false);
#else
    ImpostorInstance inst = impostorInstance(compacted[gl_InstanceIndex], pc.alpha, true);
#endif
    uint mi = inst.mesh;
    vec3 viewObject;
#ifdef ATLAS_DEPTH
    vec3 p = impostorCard(mi, inst, pc.light.xyz, false, vec3(0.0), inPosition.xy, viewObject);
#else
    vec3 p = impostorCard(mi, inst, vec3(0.0), true, normalize(lighting.shadowFitLight.xyz), inPosition.xy,
                          viewObject);
#endif
    uvec3 frames;
    vec3 weights;
    impostorFrames(mi, viewObject, frames, weights);
    outCardPos     = p;
    outMesh        = inst.mesh;
    outRotation    = inst.rotation;
    outOriginScale = vec4(inst.origin, inst.scale);
    outFrames      = frames;
    outWeights     = weights;
    outViewObject  = viewObject;
#ifdef ATLAS_DEPTH
    gl_Position = pc.viewProj * vec4(p, 1.0);
#else
    // S27f: the card moved by the fragment shader's bias (away from the light, as the surface), so the reconstructed
    // depth (never in front of the card) is >= the card's: the fragment shader declares depth_greater and keeps early
    // depth (the impostor casters' pipelines have no rasterizer depth bias)
    float back = pc.bias;
#ifdef IMPOSTOR_CARD
    // S27f, the cheap caster: the card's depth is the caster's; the card (at the front of the sphere) moved back to the
    // sphere's centre plane, the boundary of a round canopy's lit half (at the front, the impostor's lit faces behind it
    // were shadowed by its own card)
    back += meshes[mi].sphere.w * inst.scale;
#endif
    gl_Position   = pc.viewProj * vec4(p - normalize(lighting.shadowFitLight.xyz) * back, 1.0);
    gl_Position.z = max(gl_Position.z, 0.0);
#endif
}
