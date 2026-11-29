/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The scene content of RenderScene (S18, docs/engine_design.md §10.1, §10.2): the buffers shared by the culling passes
// (instance_count.comp, bucket_scan.comp, instance_write.comp) and the instance draws (instance.vert, flat.frag), one
// descriptor set with every binding (vulkan/scene/SceneCulling.cpp), and the placement functions that the count pass
// and the vertex shader share.

// A work chunk of the count and write passes: up to 256 instances [first, first + count) of the instance buffer with
// their offset slot, or of the dynamics (slot = dynamicChunk: each dynamic carries its chunk's slot); viewMask (S36a2):
// bits 0..15, the views the chunk is culled for (0: the main camera, 1..: the shadow cascades)
struct WorkChunk
{
    uint first;
    uint count;
    uint slot;
    uint viewMask;
};

// A view of the culling (S36a2; SceneCulling.cpp GpuCullView): six planes (camera-relative, inward: dot(n, p) + w >=
// -radius is inside), the light-space x and y axes of a shadow view (w: the de-duplication's light depth interval,
// axisX.w its minimum, axisY.w its maximum; the light-space z axis is planes[4].xyz), the de-duplication rectangle (xy
// min, zw max) and params (x: 1 de-duplication on, y: the small-caster radius, z: the LOD bias, w: 1 a shadow view);
// S36b, an atlas face (no de-duplication): dedup.x its dynamic filter, dedup.y 1 when axisX.xyz is the origin of the
// LOD and the end distance (its light)
struct CullView
{
    vec4 planes[8];  // S27f: a cascade's 2 receiver-footprint planes after the volume's 6
    vec4 axisX;
    vec4 axisY;
    vec4 dedup;
    vec4 params;
};
const uint maxCullViews = 16u;
const uint dynamicChunk = 0xFFFFFFFFu;

// Saiga::Vulkan::StaticInstance (32 bytes; region-relative position, quaternion as snorm16 pairs)
struct StaticInstance
{
    float px, py, pz;
    uint rot01, rot23;
    float scale;
    uint meshFlags;
    uint key;
};

// A dynamic instance (80 bytes): prev and curr pose relative to its chunk, scale in w
struct DynamicInstance
{
    vec4 prevPos;
    vec4 currPos;
    vec4 prevRot;
    vec4 currRot;
    uint mesh;
    uint slot;
    uint boneOffset;
    uint pad;
};

struct MeshLodRecord
{
    uint firstIndex;
    uint indexCount;
    int vertexOffset;
    float endDistance;
};

// S27c: the impostor of a mesh (MeshPool.cpp GpuImpostorRecord): its bucket (in a view), its atlas layer (noImpostorLayer
// until RenderScene::setImpostor: the last geometric LOD is drawn up to the impostor's end), kindGrid (bits 0-7 the kind:
// 0 none, 1 billboard, 2 octahedral; 8-15 the grid or view count; 16 hemisphere; 17 top view; 18 PrototypeFoliage albedo;
// 19-23 the tiles per side; 31 MeshLods::farCompensate) and its end distance
struct ImpostorRecord
{
    uint bucket;
    uint layer;
    uint kindGrid;
    float endDistance;
};
const uint noImpostorLayer = 0xFFFFFFFFu;
const uint impostorLod     = 4u;

// The GPU record of a mesh (128 bytes); a zeroed record (lodCount 0: mesh 0, unregistered IDs) is rejected
struct MeshRecord
{
    uint material;
    uint lodCount;
    uint bucketBase;
    uint pipelineClass;
    vec4 sphere;   // xyz centre, w radius (mesh space)
    vec4 padding;  // x: boundsPadding, z: the billboard's capture elevation (rad), w: a frame's side in layer uv (S27c)
    MeshLodRecord lods[4];
    ImpostorRecord impostor;
};
uint impostorKind(MeshRecord m)
{
    return m.impostor.kindGrid & 0xFFu;
}

// Saiga::Vulkan::MaterialData (48 bytes)
struct Material
{
    vec4 baseColor;
    vec4 emissiveRoughness;
    uint model;  // 0: flat color, 1: smooth textured
    uint flags;  // materialUsePalette | materialAlphaMask | materialTwoSided
    float metalness;
    uint pad;
};
const uint materialUsePalette = 1u;
const uint materialAlphaMask  = 2u;
const uint materialTwoSided   = 4u;

// The offset of a region or chunk: origin - cameraPosition (double on the CPU) split into float hi + lo; hi.w = 1 valid
struct OffsetEntry
{
    vec4 hi;
    vec4 lo;
};

layout(std430, set = 0, binding = 0) readonly buffer WorkChunks
{
    WorkChunk chunks[];
};
layout(std430, set = 0, binding = 1) readonly buffer Instances
{
    StaticInstance instances[];
};
layout(std430, set = 0, binding = 2) readonly buffer Dynamics
{
    DynamicInstance dynamics[];
};
layout(std430, set = 0, binding = 3) readonly buffer Meshes
{
    MeshRecord meshes[];
};
layout(std430, set = 0, binding = 4) readonly buffer Offsets
{
    OffsetEntry offsets[];
};

// The fields of mesh record i read in place (the count pass and the vertex shaders read a few fields of a record per
// instance: a copy of the whole 128-byte record cost the count pass 13 %, S27c)
// S27a: the far size compensation of the mesh (S27c: bit 31 of the impostor word)
bool meshCompensates(uint i)
{
    return (meshes[i].impostor.kindGrid & 0x80000000u) != 0u;
}
// S27c: the distance up to which an instance is drawn: the impostor's end, else the last LOD's
float meshCullEnd(uint i, uint lodCount)
{
    return (meshes[i].impostor.kindGrid & 0xFFu) != 0u ? meshes[i].impostor.endDistance
                                                       : meshes[i].lods[lodCount - 1u].endDistance;
}
// The LOD at the distance d (the first with d <= endDistance); S27c: beyond the last geometric LOD the impostor
// (impostorLod) once its layer is set, before that the last geometric LOD
uint meshSelectLod(uint i, uint lodCount, float d)
{
    uint lod = 0u;
    while (lod + 1u < lodCount && d > meshes[i].lods[lod].endDistance) lod++;
    if (d > meshes[i].lods[lodCount - 1u].endDistance && (meshes[i].impostor.kindGrid & 0xFFu) != 0u &&
        meshes[i].impostor.layer != noImpostorLayer)
        lod = impostorLod;
    return lod;
}
// Binding 5: the bucket counts, 6: the scratch entries, 7: the indirect commands, 8: the LOD of each bucket, 9: the
// statistics, 10: the compacted entries, 11: the materials, 12: the palette, 13: the views (uniform), 14: the work
// chunks' scratch bases (declared by the shaders that use them), 15: the far rules (uniform, below)

// S27a (docs/engine_design.md §10.2, §10.4): the far rules of RenderScene::setFarParameters (SceneCulling.cpp
// GpuFarFrame), applied to far-managed static instances (StaticInstance flags bit 4) by the count pass (main view and
// cascades) and the vertex shaders (not in the shadow atlas's faces: ATLAS_DEPTH). V(λ) = D0 * exp2(λ * farB.w); λ 14
// (the top level) and 15 (always) are limited by the view distance only
layout(std140, set = 0, binding = 15) uniform FarFrame
{
    vec4 farA;  // x: D0 (0: far rules off), y: fadeBand, z: gamma, w: maxScale
    vec4 farB;  // x: minPixels, y: pixelsPerRadian of the main camera, z: viewDistance, w: log2(levelRatio)
    vec4 farC;  // S27c: x 1 the impostors' debug tint per frame (RenderScene::setImpostorDebug)
};
const uint farManagedFlag = 16u;

// The scratch entry of an instance that is not visible
const uint notVisible = 0xFFFFFFFFu;
// The high bit of a compacted entry's instance index: a dynamic instance
const uint dynamicBit = 0x80000000u;

// Octahedral decoding (Saiga::Vulkan::packNormalOct)
vec3 decodeOct(uint v)
{
    vec2 e = unpackSnorm2x16(v);
    vec3 n = vec3(e, 1.0 - abs(e.x) - abs(e.y));
    if (n.z < 0.0) n.xy = (1.0 - abs(n.yx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
    return normalize(n);
}

// Rotates v by the unit quaternion q (x, y, z, w)
vec3 rotateQuat(vec4 q, vec3 v)
{
    vec3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

// The quaternion of a static instance (unpackSnorm2x16 + normalize)
vec4 instanceRotation(StaticInstance s)
{
    return normalize(vec4(unpackSnorm2x16(s.rot01), unpackSnorm2x16(s.rot23)));
}

// The interpolation of the dynamic rotations: the shorter arc (curr negated if dot < 0), slerp, nlerp near dot = 1. The
// CPU reference is interpolatePose of src/saiga/vulkan/scene/RenderSceneTypes.h (keep both in sync).
vec4 interpolateRotation(vec4 a, vec4 b, float t)
{
    float d = dot(a, b);
    if (d < 0.0)
    {
        b = -b;
        d = -d;
    }
    if (d > 0.9995) return normalize(mix(a, b, t));
    float theta = acos(d);
    float s     = sin(theta);
    return normalize((sin((1.0 - t) * theta) / s) * a + (sin(t * theta) / s) * b);
}

struct Pose
{
    vec3 position;
    vec4 rotation;
    float scale;
};

Pose staticPose(StaticInstance s)
{
    Pose p;
    p.position = vec3(s.px, s.py, s.pz);
    p.rotation = instanceRotation(s);
    p.scale    = s.scale;
    return p;
}

// The pose of a dynamic instance at alpha between prev (0) and curr (1)
Pose dynamicPose(DynamicInstance d, float alpha)
{
    Pose p;
    p.position = mix(d.prevPos.xyz, d.currPos.xyz, alpha);
    p.scale    = mix(d.prevPos.w, d.currPos.w, alpha);
    p.rotation = interpolateRotation(d.prevRot, d.currRot, alpha);
    return p;
}

// S27a: an instance's flags (StaticInstance::flags, meshFlags >> 16) are far-managed and the far rules are on
bool farManaged(uint flags)
{
    return (flags & farManagedFlag) != 0u && farA.x > 0.0;
}
// The size compensation at the origin distance d (compensated meshes, λ < 15)
float farCompensation(uint flags, bool compensate, float d)
{
    if (!compensate || (flags & 15u) == 15u || d <= farA.x) return 1.0;
    return clamp(pow(d / farA.x, farA.z), 1.0, farA.w);
}
// The distance limit min(V(λ), viewDistance)
float farLimit(uint flags)
{
    uint l = flags & 15u;
    if (l >= 14u) return farB.z;
    return min(farA.x * exp2(float(l) * farB.w), farB.z);
}
// The fade of both rules in [0, 1]: the distance over the last fadeBand of the limit, the projected diameter (radius:
// the bounding radius times the instance scale, times the compensation) over minPixels .. 2 minPixels; 0: culled
float farFade(uint flags, float d, float radius, float compensation)
{
    float limit = farLimit(flags);
    float f     = clamp((limit - d) / max(farA.y * limit, 1e-6), 0.0, 1.0);
    if (farB.x > 0.0)
    {
        float px = 2.0 * radius * compensation * farB.y / max(d, 1e-6);
        f *= clamp(px / farB.x - 1.0, 0.0, 1.0);
    }
    return f;
}

// A point relative to the camera: ((position + hi) + lo) + local, without reassociation (precise): position and hi
// nearly cancel, so the sum keeps the precision of the local position (§9.1)
vec3 placePoint(vec3 position, OffsetEntry o, vec3 local)
{
    precise vec3 a = position + o.hi.xyz;
    precise vec3 b = a + o.lo.xyz;
    precise vec3 r = b + local;
    return r;
}

// S27a: the scale factor of a static instance by the far rules (compensation times fade; 1 when not far-managed), from
// its origin's distance to the main camera (every view but the atlas faces)
float farInstanceScale(StaticInstance s, Pose pose, OffsetEntry o)
{
    uint flags = s.meshFlags >> 16;
    if (!farManaged(flags)) return 1.0;
    uint mi = s.meshFlags & 0xFFFFu;
    float d = length(placePoint(pose.position, o, vec3(0.0)));
    float c = farCompensation(flags, meshCompensates(mi), d);
    return c * farFade(flags, d, meshes[mi].sphere.w * pose.scale, c);
}
