/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The impostors of RenderScene (S27c, docs/engine_design.md §10.4, H13-H15 of docs/stages/S27_far_content.plan.md,
// "Impostor capture and shading"): the frame set of a mesh record (octahedral grid or billboard views), the frame
// choice of a view direction, the card of an instance and the per-fragment reconstruction (a ray against the frame
// planes, one parallax step by the baked depth). The CPU references are in src/saiga/vulkan/scene/ImpostorFile.{h,cpp}
// (keep both in sync). Included after instance_common.glsl (the mesh records, the poses).

#ifndef IMPOSTOR_COMMON_GLSL
#define IMPOSTOR_COMMON_GLSL

const float impostorPi = 3.14159265358979;

uint impostorGrid(uint mi)
{
    return (meshes[mi].impostor.kindGrid >> 8) & 0xFFu;
}
bool impostorHemisphere(uint mi)
{
    return (meshes[mi].impostor.kindGrid & (1u << 16)) != 0u;
}
bool impostorTopView(uint mi)
{
    return (meshes[mi].impostor.kindGrid & (1u << 17)) != 0u;
}
// The mesh's material is of the PrototypeFoliage class (clay mode shows prototypeAlbedo)
bool impostorFoliage(uint mi)
{
    return (meshes[mi].impostor.kindGrid & (1u << 18)) != 0u;
}
uint impostorTiles(uint mi)
{
    return (meshes[mi].impostor.kindGrid >> 19) & 31u;
}
bool impostorBillboard(uint mi)
{
    return (meshes[mi].impostor.kindGrid & 0xFFu) == 1u;
}

// The inverse rotation of the unit quaternion q
vec3 rotateQuatInverse(vec4 q, vec3 v)
{
    return rotateQuat(vec4(-q.xyz, q.w), v);
}

// The octahedral maps: the hemisphere p = d / |d|_1, g = (p.x + p.z, p.z - p.x); the full sphere with +y up and the
// fold for y < 0 (ImpostorFile.cpp impostorOctEncode / impostorOctDecode)
vec2 impostorOctEncode(vec3 d, bool hemisphere)
{
    vec3 p = d / max(abs(d.x) + abs(d.y) + abs(d.z), 1e-20);
    if (hemisphere) return vec2(p.x + p.z, p.z - p.x);
    if (p.y < 0.0) return (1.0 - abs(p.zx)) * vec2(p.x >= 0.0 ? 1.0 : -1.0, p.z >= 0.0 ? 1.0 : -1.0);
    return p.xz;
}
vec3 impostorOctDecode(vec2 g, bool hemisphere)
{
    if (hemisphere)
    {
        float x = (g.x - g.y) * 0.5, z = (g.x + g.y) * 0.5;
        return normalize(vec3(x, 1.0 - abs(x) - abs(z), z));
    }
    vec3 n = vec3(g.x, 1.0 - abs(g.x) - abs(g.y), g.y);
    if (n.y < 0.0) n.xz = (1.0 - abs(n.zx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0, n.z >= 0.0 ? 1.0 : -1.0);
    return normalize(n);
}

// The direction of frame k (mesh space, from the sphere centre towards the capture camera)
vec3 impostorFrameDirection(uint mi, uint k)
{
    uint n = impostorGrid(mi);
    if (impostorBillboard(mi))
    {
        if (k >= n) return vec3(0.0, 1.0, 0.0);
        float a = 2.0 * impostorPi * float(k) / float(n);
        float e = meshes[mi].padding.z;
        return vec3(cos(e) * cos(a), sin(e), cos(e) * sin(a));
    }
    vec2 g = vec2(float(k % n), float(k / n)) / float(n - 1u) * 2.0 - 1.0;
    return impostorOctDecode(g, impostorHemisphere(mi));
}

// The basis of a frame: X = normalize(cross(ref, d)), Y = cross(d, X), ref = +y (|d.y| < 0.999) or -z
void impostorFrameBasis(vec3 d, out vec3 X, out vec3 Y)
{
    vec3 ref = abs(d.y) < 0.999 ? vec3(0.0, 1.0, 0.0) : vec3(0.0, 0.0, -1.0);
    X        = normalize(cross(ref, d));
    Y        = cross(d, X);
}

// The three frames of the view direction v (mesh space, from the centre towards the viewer) and their weights (sum 1)
void impostorFrames(uint mi, vec3 v, out uvec3 frames, out vec3 weights)
{
    uint n = impostorGrid(mi);
    if (impostorBillboard(mi))
    {
        // atan(0, 0) is undefined (a view straight along +-y): azimuth 0
        float az = length(v.xz) > 1e-12 ? atan(v.z, v.x) : 0.0;
        if (az < 0.0) az += 2.0 * impostorPi;
        float s  = az / (2.0 * impostorPi / float(n));
        uint k0  = uint(floor(s)) % n;
        float w1 = s - floor(s);
        float el = asin(clamp(v.y / max(length(v), 1e-20), -1.0, 1.0));
        bool top = impostorTopView(mi);
        float wt = top ? smoothstep(radians(45.0), radians(80.0), el) : 0.0;
        frames   = uvec3(k0, (k0 + 1u) % n, top ? n : k0);
        weights  = vec3((1.0 - wt) * (1.0 - w1), (1.0 - wt) * w1, wt);
        return;
    }
    bool hemisphere = impostorHemisphere(mi);
    if (hemisphere) v.y = max(v.y, 0.0);
    v       = length(v) > 1e-12 ? normalize(v) : vec3(0.0, 1.0, 0.0);
    vec2 g  = (impostorOctEncode(v, hemisphere) * 0.5 + 0.5) * float(n - 1u);
    ivec2 c = clamp(ivec2(floor(g)), ivec2(0), ivec2(int(n) - 2));
    vec2 f  = clamp(g - vec2(c), 0.0, 1.0);
    uint i = uint(c.x), j = uint(c.y);
    if (f.x + f.y < 1.0)
    {
        frames  = uvec3(j * n + i, j * n + i + 1u, (j + 1u) * n + i);
        weights = vec3(1.0 - f.x - f.y, f.x, f.y);
    }
    else
    {
        frames  = uvec3((j + 1u) * n + i + 1u, j * n + i + 1u, (j + 1u) * n + i);
        weights = vec3(f.x + f.y - 1.0, 1.0 - f.y, 1.0 - f.x);
    }
}

// An instance of a compacted entry as the impostor shaders see it: its rotation, the camera-relative origin, the scale
// (with the far rules unless farRules is false: the shadow atlas's faces) and the mesh
struct ImpostorInstance
{
    vec4 rotation;
    vec3 origin;
    float scale;
    uint mesh;
};
ImpostorInstance impostorInstance(uvec2 e, float alpha, bool farRules)
{
    ImpostorInstance r;
    Pose pose;
    OffsetEntry o = offsets[e.y & 0xFFFFFFu];
    if ((e.x & dynamicBit) != 0u)
    {
        DynamicInstance d = dynamics[e.x & ~dynamicBit];
        pose              = dynamicPose(d, alpha);
        r.mesh            = d.mesh;
    }
    else
    {
        StaticInstance s = instances[e.x];
        pose             = staticPose(s);
        r.mesh           = s.meshFlags & 0xFFFFu;
        if (farRules && (s.meshFlags & (farManagedFlag << 16)) != 0u) pose.scale *= farInstanceScale(s, pose, o);
    }
    r.rotation = pose.rotation;
    r.origin   = placePoint(pose.position, o, vec3(0.0));
    r.scale    = pose.scale;
    return r;
}

// The card of an instance (H13): a quad on the front tangent plane of the placed sphere facing the viewer, the
// perspective viewer at eye (camera-relative; half size R' sqrt((dist - R') / (dist + R'))) or, with ortho, a viewer
// along the direction toViewer (half size R'). corner in [-1, 1]^2. Returns the card point; viewObject: the direction
// from the centre towards the viewer in mesh space
vec3 impostorCard(uint mi, ImpostorInstance inst, vec3 eye, bool ortho, vec3 toViewer, vec2 corner,
                  out vec3 viewObject)
{
    float r  = meshes[mi].sphere.w * inst.scale;
    vec3 c   = inst.origin + rotateQuat(inst.rotation, meshes[mi].sphere.xyz * inst.scale);
    vec3 n   = toViewer;
    float h  = r;
    if (!ortho)
    {
        vec3 toEye = eye - c;
        float dist = max(length(toEye), r * 1.001);
        n          = length(toEye) > 0.0 ? toEye / length(toEye) : vec3(0.0, 1.0, 0.0);
        h          = r * sqrt((dist - r) / (dist + r));
    }
    vec3 ref   = abs(n.y) < 0.999 ? vec3(0.0, 1.0, 0.0) : vec3(0.0, 0.0, 1.0);
    vec3 right = normalize(cross(ref, n));
    vec3 up    = cross(n, right);
    viewObject = rotateQuatInverse(inst.rotation, n);
    return c + n * r + (corner.x * right + corner.y * up) * h;
}

#ifdef IMPOSTOR_FRAGMENT
layout(set = 2, binding = 0) uniform sampler2DArray impostorAlbedo;
layout(set = 2, binding = 1) uniform sampler2DArray impostorNormalDepth;
layout(set = 2, binding = 2) uniform sampler2DArray impostorMaterial;

// The reconstructed surface of a ray (mesh space: origin o, unit direction w; viewObject the card's direction)
struct ImpostorSurface
{
    float coverage;  // sum of the weights times the frames' coverage
    vec3 albedo;     // linear
    vec3 normal;     // mesh space
    vec2 material;   // roughness, metalness
    float t;         // the ray parameter of the reconstructed point
    uint frame;      // the frame of the largest weight (the debug tint)
};

// The layer coordinate of a frame's uv (clamped to the frame's texel-inset tile)
vec3 impostorLayerUv(uint mi, uint k, vec2 uv, float inset)
{
    uint tiles  = max(impostorTiles(mi), 1u);
    vec2 origin = vec2(float(k % tiles), float(k / tiles)) * meshes[mi].padding.w;
    return vec3(origin + clamp(uv, vec2(inset), vec2(1.0 - inset)) * meshes[mi].padding.w, float(meshes[mi].impostor.layer));
}

// A point h (relative to the centre) of a billboard view k is inside the baked shell: covered at its uv, below the front
// surface and above its mirror behind the frame plane
bool impostorInShell(uint mi, uint k, vec3 h, vec3 X, vec3 Y, vec3 d, float R, float inset, vec2 gx, vec2 gy)
{
    vec2 uv = vec2(dot(h, X), dot(h, Y)) / (2.0 * R) + 0.5;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) return false;
    vec3 luv     = impostorLayerUv(mi, k, uv, inset);
    float cov    = textureGrad(impostorAlbedo, luv, gx, gy).a;
    // S27f: no depth fetch where the coverage already fails (explicit gradients: no uniform control flow needed)
    if (cov < 0.5) return false;
    float depth  = textureGrad(impostorNormalDepth, luv, gx, gy).a * 2.0 - 1.0;
    float height = dot(h, d) / R;
    return height <= depth && height >= -depth;
}

// S27f: the cheap caster's coverage: the ray against frame k's plane through the centre, its uv, one coverage fetch (no
// parallax step, no other frame; the card's own depth is the caster's). Gradients taken in uniform control flow
float impostorCardCoverage(uint mi, vec3 o, vec3 w, uint k)
{
    vec3 c  = meshes[mi].sphere.xyz;
    float R = meshes[mi].sphere.w;
    vec3 d  = impostorFrameDirection(mi, k);
    vec3 X, Y;
    impostorFrameBasis(d, X, Y);
    // The signed ray-plane intersection (CodeRabbit: the front-facing clamp of the reconstruction reversed t for a frame
    // the light reaches from behind, e.g. a billboard's view opposite a low sun, and the card cast nothing)
    float dd          = dot(w, d);
    float t           = dot(c - o, d) / (abs(dd) < 1e-4 ? (dd < 0.0 ? -1e-4 : 1e-4) : dd);
    vec3 h            = o + t * w - c;
    vec2 uv           = vec2(dot(h, X), dot(h, Y)) / (2.0 * R) + 0.5;
    vec2 gx           = dFdx(uv) * meshes[mi].padding.w;
    vec2 gy           = dFdy(uv) * meshes[mi].padding.w;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) return 0.0;
    // The mip limited to frames of at least 4 texels and the inset of the selected mip, as impostorReconstruct (a
    // coarser mip blends the neighbouring frames: the far cascade's texels cover whole frames)
    float texels      = float(textureSize(impostorAlbedo, 0).x);
    float frameTexels = max(meshes[mi].padding.w * texels, 1.0);
    float maxLod      = max(log2(frameTexels) - 2.0, 0.0);
    float lod         = log2(max(max(length(gx), length(gy)) * texels, 1e-8));
    if (lod > maxLod)
    {
        float sc = exp2(maxLod - lod);
        gx *= sc;
        gy *= sc;
        lod = maxLod;
    }
    float inset = 0.5 * exp2(ceil(max(lod, 0.0))) / frameTexels;
    return textureGrad(impostorAlbedo, impostorLayerUv(mi, k, uv, inset), gx, gy).a;
}

// Per frame a: the ray against the frame plane through the centre (t_a, uv_a), the baked depth there, one parallax step
// t'_a = t_a + depth R / dot(w, d_a) (dot(w, d_a) < 0 clamped to <= -0.25: a positive height moves the point towards
// the viewer), the frame's values at uv'_a with the screen gradients of uv_a (explicit: uv'_a depends on a texture
// read); a frame whose uv'_a leaves it contributes nothing. Blended by weight times coverage; t clamped to the ray's
// interval inside the sphere and never in front of the card. False: nothing (zero coverage, the ray misses the sphere)
bool impostorReconstruct(uint mi, vec3 o, vec3 w, uvec3 frames, vec3 weights, vec3 viewObject,
                         out ImpostorSurface s)
{
    vec3 c       = meshes[mi].sphere.xyz;
    float R      = meshes[mi].sphere.w;
    vec3 dirs[3];
    vec3 xs[3];
    vec3 ys[3];
    float ts[3];
    float dds[3];
    vec2 uvs[3];
    for (int a = 0; a < 3; ++a)
    {
        vec3 d = impostorFrameDirection(mi, frames[a]);
        impostorFrameBasis(d, xs[a], ys[a]);
        dirs[a]  = d;
        dds[a]   = dot(w, d);
        ts[a]    = dot(c - o, d) / min(dds[a], -1e-4);
        vec3 h   = o + ts[a] * w - c;
        uvs[a]   = vec2(dot(h, xs[a]), dot(h, ys[a])) / (2.0 * R) + 0.5;
    }
    // The gradients in uniform control flow
    vec2 gx[3], gy[3];
    for (int a = 0; a < 3; ++a)
    {
        gx[a] = dFdx(uvs[a]) * meshes[mi].padding.w;
        gy[a] = dFdy(uvs[a]) * meshes[mi].padding.w;
    }
    // The frame's uv inset per frame: half a texel of the mip the gradients select (a level-0 inset let the coarser
    // mips sample the neighbouring frame); the mip is limited to frames of at least 4 texels (the gradients scaled)
    float texels      = float(textureSize(impostorAlbedo, 0).x);
    float frameTexels = max(meshes[mi].padding.w * texels, 1.0);
    float maxLod      = max(log2(frameTexels) - 2.0, 0.0);
    float insets[3];
    for (int a = 0; a < 3; ++a)
    {
        float lod = log2(max(max(length(gx[a]), length(gy[a])) * texels, 1e-8));
        if (lod > maxLod)
        {
            float sc = exp2(maxLod - lod);
            gx[a] *= sc;
            gy[a] *= sc;
            lod = maxLod;
        }
        // Half a texel of the coarser of the two mips the trilinear filter blends (CodeRabbit)
        insets[a] = 0.5 * exp2(ceil(max(lod, 0.0))) / frameTexels;
    }
    s.coverage   = 0.0;
    s.albedo     = vec3(0.0);
    s.normal     = vec3(0.0);
    s.material   = vec2(0.0);
    s.t          = 0.0;
    s.frame      = frames[0];
    // The ray misses the sphere (about a fifth of the card): nothing, before the frames' fetches (S27f; after the
    // gradients, which need every lane)
    vec3 oc    = o - c;
    float b    = dot(oc, w);
    // From the perpendicular offset (CodeRabbit: b * b - dot(oc, oc) cancelled at kilometres and lost the interval)
    vec3 perp  = oc - b * w;
    float disc = R * R - dot(perp, perp);
    if (disc < 0.0) return false;
    float best   = -1.0;
    bool billboard = impostorBillboard(mi);
    for (int a = 0; a < 3; ++a)
    {
        if (weights[a] <= 0.0) continue;
        uint k    = frames[a];
        float den = min(dds[a], -0.25);
        float tp;
        // The billboard's views about +y (not its top view)
        if (billboard && k < impostorGrid(mi))
        {
            // A billboard's views are seen up to 45 degrees off their direction (the top view takes over above): a
            // linear search of the ray's slab of the frame (height +R .. -R along d) for the first sample inside the
            // baked shell with coverage, refined by bisection (the parallax step alone misses surfaces far in front of
            // the frame plane). The shell: between the baked front surface and its mirror behind the frame plane (a
            // billboard's mesh is rotationally symmetric about +y: the shell is its cross-section)
            const int steps = 16;
            float t0 = ts[a] + R / den, t1 = ts[a] - R / den;
            if (dds[a] >= 0.0)
            {
                // A ray along the frame (seen from below a low capture elevation: dot(w, d) > 0; CodeRabbit): the slab
                // by the signed dot, searched forward (the forced negative dot put it behind the viewer)
                float sd = max(dds[a], 0.25);
                float tc = dot(c - o, dirs[a]) / sd;
                t0       = tc - R / sd;
                t1       = tc + R / sd;
            }
            float tOut = t0, tIn = -1.0;
            for (int i = 0; i <= steps; ++i)
            {
                float t = mix(t0, t1, float(i) / float(steps));
                if (impostorInShell(mi, k, o + t * w - c, xs[a], ys[a], dirs[a], R, insets[a], gx[a], gy[a]))
                {
                    tIn = t;
                    break;
                }
                tOut = t;
            }
            if (tIn < 0.0) continue;
            for (int i = 0; i < 4 && tIn != tOut; ++i)
            {
                float t = 0.5 * (tOut + tIn);
                if (impostorInShell(mi, k, o + t * w - c, xs[a], ys[a], dirs[a], R, insets[a], gx[a], gy[a]))
                    tIn = t;
                else
                    tOut = t;
            }
            tp = tIn;
        }
        else
        {
            float depth = textureGrad(impostorNormalDepth, impostorLayerUv(mi, k, uvs[a], insets[a]), gx[a], gy[a]).a;
            tp          = ts[a] + (depth * 2.0 - 1.0) * R / den;
        }
        vec3 h  = o + tp * w - c;
        vec2 uv = vec2(dot(h, xs[a]), dot(h, ys[a])) / (2.0 * R) + 0.5;
        if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) continue;
        vec3 luv     = impostorLayerUv(mi, k, uv, insets[a]);
        vec4 albedo  = textureGrad(impostorAlbedo, luv, gx[a], gy[a]);
        vec4 nd      = textureGrad(impostorNormalDepth, luv, gx[a], gy[a]);
        vec2 mat     = textureGrad(impostorMaterial, luv, gx[a], gy[a]).rg;
        float wa     = weights[a] * albedo.a;
        s.coverage += wa;
        s.albedo += wa * albedo.rgb;
        s.normal += wa * (nd.rgb * 2.0 - 1.0);
        s.material += wa * mat;
        s.t += wa * tp;
        if (weights[a] > best)
        {
            best    = weights[a];
            s.frame = k;
        }
    }
    if (s.coverage <= 0.0) return false;
    s.albedo /= s.coverage;
    s.material /= s.coverage;
    s.t /= s.coverage;
    s.normal = length(s.normal) > 1e-6 ? normalize(s.normal) : viewObject;
    // The interval of the ray inside the sphere, not in front of the card
    float root  = sqrt(disc);
    float nv    = dot(w, viewObject);
    float tCard = nv < -1e-6 ? (dot(oc, viewObject) - R) / -nv : 0.0;
    s.t         = clamp(s.t, max(-b - root, tCard), -b + root);
    return true;
}
#endif

#endif
