/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "saiga/core/math/math.h"

namespace Saiga
{
namespace Vulkan
{
/**
 * The lighting block of the scene draws (std140, shader/vulkan/scene/lighting/scene_block.glsl; S19a, v2 in S36a1b):
 * binding 0 of set 1 (SceneLightingSet), read by the instance, terrain, water, grass and sky pipelines.
 *
 * The foliage's alpha cutoff, the camera, the trees' wind and the debug mode, then S36's light (shadeSurface of
 * lighting.glsl): the sun and moon in lux, the shadow light, the exposure, the studio environment of clay mode, the
 * active fog, the ambient floor, the enclosed space, the cloud layer, the stars, the prototype albedo colours (D21),
 * the debug view and the atmosphere's camera height; S36a2 the cascades. Camera-relative or float render data only.
 */
struct SceneLighting
{
    // x: the foliage's alpha cutoff (trees and grass; PrototypeSettings::alphaCutoff), yzw: unused
    vec4 foliageParams = vec4(0.45f, 0, 0, 0);
    // xyz: the camera position (float, the space's coordinates: the foliage's wind phase), w: the MSAA samples
    vec4 camera = vec4(0, 0, 0, 1);
    // xyz: the tree wind phases (EnvironmentState::phases 0-2, computed in double; 0 without an environment), w: the
    // wind strength
    vec4 wind = vec4(0, 0, 0, 0);
    // x: debug mode (1: tint by LOD)
    vec4 debug = vec4(0, 0, 0, 0);

    // xyz: towards the sun, w: its illuminance (lux at the top of the atmosphere; a1c: the transmittance LUT per pixel)
    vec4 sun = vec4(0, 0.70710678f, 0.70710678f, 120000);
    // xyz: towards the moon, w: its illuminance (lux, the phase's lit fraction applied)
    vec4 moon = vec4(0, -0.70710678f, -0.70710678f, 0);
    // xyz: towards the shadow light (A5), w: 0 none, 1 the sun, 2 the moon
    vec4 shadowLight = vec4(0, 1, 0, 0);
    // x: the effective exposure of the frame, y: the pre-exposure, z: EV100, w: 1 the scene writes linear values
    vec4 exposure = vec4(1, 1, 15, 0);
    // x: 0 studio (clay, or no environment), 1 physical (an environment and a tone map); y: 1 an enclosed space; z: the
    // debug view (LightingDebugView); w: the overlay flags
    uvec4 mode = uvec4(0, 0, 0, 0);
    // The studio environment (clay mode, A3): xyz towards the studio sun (normalized), w: its intensity
    vec4 studioSun = vec4(0.3113996f, 0.7784989f, 0.5449493f, 0.8f);
    // x: ambient, y: 1 hemisphere ambient, z: the clay albedo of the prototype's surfaces, w: unused
    vec4 studioShading = vec4(0.35f, 0, 0.55f, 0);
    // The active fog (studio or physical): x density, y height falloff, z enabled, w: the camera height above the fog
    // base (m, computed in double)
    vec4 fogParams   = vec4(0, 0, 0, 0);
    vec4 fogColorLin = vec4(0.42f, 0.42f, 0.42f, 1);
    // xyz: the ambient floor (lux-equivalent), w: the ambient scale
    vec4 minAmbient = vec4(0.002f, 0.002f, 0.002f, 1);
    // xyz: an enclosed space's ambient (lux-equivalent), w: unused
    vec4 enclosedAmbient = vec4(0, 0, 0, 0);
    // The cloud layer (a1c): x altitude, y radius, z cloudiness, w the shadow fade distance (m)
    vec4 clouds = vec4(2000, 40000, 0.3f, 8000);
    // xy: the coverage texture's position of the camera (camera xz + the cloud offset, wrapped to the tile in double;
    // m), z: the mean coverage at the cloudiness, w: 1 the cloud layer and its shadows are on (S36a1c)
    vec4 cloudMotion = vec4(0, 0, 0, 0);
    // The stars' rotation (rows of a mat3 in xyz)
    vec4 starRotation[3] = {vec4(1, 0, 0, 0), vec4(0, 1, 0, 0), vec4(0, 0, 1, 0)};
    // The prototype albedo colours (D21, linear; the physical path only): rgb, w of albedoGround: the rock slope (n.y)
    vec4 albedoGround = vec4(0.26f, 0.30f, 0.16f, 0.75f);
    vec4 albedoRock   = vec4(0.36f, 0.34f, 0.31f, 0);
    vec4 albedoShore  = vec4(0.50f, 0.46f, 0.36f, 0);
    vec4 albedoWater  = vec4(0.03f, 0.06f, 0.07f, 0);
    vec4 albedoGrass  = vec4(0.20f, 0.30f, 0.10f, 0);
    vec4 albedoLeaves = vec4(0.11f, 0.20f, 0.07f, 0);
    vec4 albedoBark   = vec4(0.25f, 0.19f, 0.14f, 0);
    // EnvironmentState::phases
    vec4 phases[2] = {vec4(0, 0, 0, 0), vec4(0, 0, 0, 0)};
    // x: the camera height above the sea level (m, double; the shore band), y: 1 a sea level exists
    vec4 sea = vec4(0, 0, 0, 0);
    // The debug views (A8): x: the Exposure view's centre (EV100), y: its range (EV), z: 1 the radiance views write raw
    // values (the probe frames), w: their scale (the probe's pre-exposure)
    vec4 debugParams = vec4(0, 8, 0, 1);
    // S36a1c: x the camera height above the sea level (m; the atmosphere's LUTs), y: 1 the environment cube (binding 4)
    // is valid (else the specular environment is the SH), z: its last mip, w: the sky-view LUT's horizon elevation
    // (rad, of the radius the LUT was computed at; Atmosphere::skyViewHorizonElevation)
    vec4 atmosphere = vec4(0, 0, 0, 0);
    // S36a2: the cascades (A5). Per cascade the camera-relative light view-projection (xy: NDC over its rectangle, z:
    // depth 0 at the shared range's near end, 1 at its far end), params (x: texel size in m, y: the blend band in NDC,
    // z: 1 valid, w: the edge margin in NDC: the cascade's weight is 0 beyond 1 - w; CascadedShadows::blendBand,
    // edgeMargin)
    mat4 cascadeMatrix[4] = {mat4::Identity(), mat4::Identity(), mat4::Identity(), mat4::Identity()};
    vec4 cascadeParams[4] = {vec4(0, 0, 0, 0), vec4(0, 0, 0, 0), vec4(0, 0, 0, 0), vec4(0, 0, 0, 0)};
    // x: the cascade count (0: no cascade shadows), y: the depth bias (texels), z: the normal offset (texels), w: 1 the
    // comparison sampler filters linearly (else nearest compares with manual bilinear weights)
    vec4 shadowParams = vec4(0, 1, 1, 1);
    // xyz: towards the light the cascades were fitted to (CascadedShadows::fittedLight: the shadow light in steps of
    // LightingParameters::shadowLightStepDeg; the impostor casters' card and depth), w: unused
    vec4 shadowFitLight = vec4(0, 1, 0, 0);
    // S36a2: the horizon map (A6). Previous and front map: xy their corner relative to the camera (m), z 1 / texel (m),
    // w the layer (-1: none); horizonRef: x, y the previous and front map's reference height relative to the camera
    // (m), z the blend previous -> front, w the resolution; horizonParams: x 1 on, y tan(elevation) of the shadow
    // light, z 1 receivers inside a cascade use G, w 1 the format filters linearly
    vec4 horizonPrev   = vec4(0, 0, 0, -1);
    vec4 horizonFront  = vec4(0, 0, 0, -1);
    vec4 horizonRef    = vec4(0, 0, 1, 0);
    vec4 horizonParams = vec4(0, 0, 0, 0);
    // S36b: the local lights (B2-B4). lightCounts: x the frame's lights (the light buffer's count), y 1 clustered (else
    // the brute-force loop over every light), z the highlighted light's buffer index + 1 (0: none), w the shadow atlas
    // is bound (1)
    uvec4 lightCounts = uvec4(0, 0, 0, 0);
    // The cluster grid: x, y, z the clusters per axis, w the slots per cluster (maxLightsPerCluster)
    uvec4 clusterGrid = uvec4(16, 9, 24, 128);
    // x: the near plane, y: clusterNear (the end of slice 0), z: clusterFar, w: (clusterZ - 1) / log(far / near)
    vec4 clusterDepth = vec4(0.1f, 2, 1000, 1);
    // xyz: the camera's forward (camera-relative world), w: unused; viewport: xy the frame's size in pixels
    vec4 viewForward = vec4(0, 0, -1, 0);
    vec4 viewport    = vec4(1, 1, 0, 0);
    // The shadow atlas: x the atlas resolution (texels), y the depth bias (D16 steps), z the normal offset (texels), w
    // the debug heat map's scale (lights per cluster at the top of the colour map)
    vec4 atlasParams = vec4(4096, 1, 1, 16);
};
static_assert(sizeof(SceneLighting) == 64 * 16, "SceneLighting of shader/vulkan/scene/lighting/scene_block.glsl");

}  // namespace Vulkan
}  // namespace Saiga
