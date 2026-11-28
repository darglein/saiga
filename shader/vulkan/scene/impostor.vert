#version 450
/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */
#extension GL_GOOGLE_include_directive : require

// The impostor LOD of RenderScene (S27c, docs/engine_design.md §10.4, H13): one card per instance (the pool's quad, four
// vertices), compacted[gl_InstanceIndex] -> the instance (pose with the far rules' fade and compensation, as
// instance.vert) -> the camera-facing card on the front tangent plane of its bounding sphere (impostorCard) and the
// three frames of the view direction with their weights (per instance, flat). The fragment shader reconstructs the
// surface along the camera ray through the card point.

#include "instance_common.glsl"
#include "impostor_common.glsl"

layout(std430, set = 0, binding = 10) readonly buffer Compacted
{
    uvec2 compacted[];
};

layout(location = 0) in vec3 inPosition;

layout(push_constant) uniform Push
{
    mat4 viewProj;
    float alpha;
    float preExposure;
    uint linear;
    uint pad;
}
pc;

// The card point relative to the camera
layout(location = 0) out vec3 outCardPos;
layout(location = 1) flat out uint outMesh;
layout(location = 2) flat out vec4 outRotation;
layout(location = 3) flat out vec4 outOriginScale;  // xyz the camera-relative origin, w the scale
layout(location = 4) flat out uvec3 outFrames;
layout(location = 5) flat out vec3 outWeights;
layout(location = 6) flat out vec3 outViewObject;

void main()
{
    ImpostorInstance inst = impostorInstance(compacted[gl_InstanceIndex], pc.alpha, true);
    MeshRecord m          = meshes[inst.mesh];
    vec3 viewObject;
    vec3 p = impostorCard(m, inst, vec3(0.0), false, vec3(0.0), inPosition.xy, viewObject);
    uvec3 frames;
    vec3 weights;
    impostorFrames(m, viewObject, frames, weights);
    outCardPos     = p;
    outMesh        = inst.mesh;
    outRotation    = inst.rotation;
    outOriginScale = vec4(inst.origin, inst.scale);
    outFrames      = frames;
    outWeights     = weights;
    outViewObject  = viewObject;
    gl_Position    = pc.viewProj * vec4(p, 1.0);
}
