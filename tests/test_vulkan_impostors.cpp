/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The impostors of RenderScene (S27c of docs/stages/S27_far_content.plan.md; docs/engine_design.md §10.4, H13-H15):
// the frame math against its CPU reference, the bake (frames, dilation), the .impostor file, the impostor LOD in the
// culling and its statistics, the comparison of the mesh with its billboard and octahedral impostors, relighting, the
// reconstructed depth, the capacity, the impostor casters (cascade, shadow atlas) and the golden impostor_kinds. A
// scene per test (RenderSceneTest at 128 x 128), skipped without a Vulkan 1.3 device. Test speed (about 1.5 s on
// lavapipe): the bakes of the test meshes are shared by the tests of the process (bakedOnce: pure data of the bake of a
// mesh definition; the bake tests bake themselves), the frames are small (the comparison's five directions are 10
// frames of 128 x 128, the golden 384 x 128, the shadow scenes 192 x 192 with 1024 cascades).

#include "saiga/vulkan/scene/ImpostorAtlas.h"
#include "saiga/vulkan/scene/ImpostorFile.h"
#include "saiga/vulkan/scene/PrototypeWorld.h"
#include "saiga/vulkan/scene/RenderScene.h"
#include "saiga/vulkan/scene/ShadowPipelineTable.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <map>
#include <random>

#include "golden_image.h"
#include "render_scene_test_context.h"

using namespace Saiga;
using namespace Saiga::Vulkan;

namespace
{
constexpr double kPi = 3.14159265358979323846;

Quat lookRotation(const Vec3& forward)
{
    const Vec3 back  = -forward.normalized();
    const Vec3 right = (std::abs(back(1)) > 0.999 ? Vec3(0, 0, -1) : Vec3(0, 1, 0)).cross(back).normalized();
    const Vec3 up    = back.cross(right);
    Mat3 R;
    for (int i = 0; i < 3; ++i)
    {
        R(i, 0) = right(i);
        R(i, 1) = up(i);
        R(i, 2) = back(i);
    }
    return Quat(R).normalized();
}

// A box of the half extents around the centre; faceColor: per face (+y, -y, +x, -x, +z, -z)
void addBox(MeshLod& lod, const vec3& centre, const vec3& half, const std::array<ucvec4, 6>& faceColor)
{
    struct Face
    {
        vec3 n;
        std::array<vec3, 4> c;
    };
    const std::array<Face, 6> faces = {
        Face{vec3(0, 1, 0), {vec3(-1, 1, 1), vec3(1, 1, 1), vec3(1, 1, -1), vec3(-1, 1, -1)}},
        Face{vec3(0, -1, 0), {vec3(-1, -1, -1), vec3(1, -1, -1), vec3(1, -1, 1), vec3(-1, -1, 1)}},
        Face{vec3(1, 0, 0), {vec3(1, -1, 1), vec3(1, -1, -1), vec3(1, 1, -1), vec3(1, 1, 1)}},
        Face{vec3(-1, 0, 0), {vec3(-1, -1, -1), vec3(-1, -1, 1), vec3(-1, 1, 1), vec3(-1, 1, -1)}},
        Face{vec3(0, 0, 1), {vec3(-1, -1, 1), vec3(1, -1, 1), vec3(1, 1, 1), vec3(-1, 1, 1)}},
        Face{vec3(0, 0, -1), {vec3(1, -1, -1), vec3(-1, -1, -1), vec3(-1, 1, -1), vec3(1, 1, -1)}}};
    for (size_t f = 0; f < 6; ++f)
    {
        const uint32_t base = uint32_t(lod.vertices.size());
        for (const vec3& c : faces[f].c)
        {
            MeshVertex v;
            v.position = centre + c.cwiseProduct(half);
            v.normal   = packNormalOct(faces[f].n);
            v.color    = packColor(faceColor[f]);
            lod.vertices.push_back(v);
        }
        for (uint32_t i : {0u, 1u, 2u, 0u, 2u, 3u}) lod.indices.push_back(base + i);
    }
}
void addBox(MeshLod& lod, const vec3& centre, const vec3& half, const ucvec4& color)
{
    addBox(lod, centre, half, {color, color, color, color, color, color});
}

// A cone on the base point (radius r, height h) with smooth side normals and a bottom disk
void addCone(MeshLod& lod, const vec3& base, float r, float h, int segments, const ucvec4& color)
{
    const float slope = r / h;
    for (int k = 0; k < segments; ++k)
    {
        const float a0 = float(2 * kPi * k / segments), a1 = float(2 * kPi * (k + 1) / segments);
        const uint32_t b = uint32_t(lod.vertices.size());
        for (float a : {a0, a1})
        {
            MeshVertex v;
            v.position = base + vec3(r * std::cos(a), 0, r * std::sin(a));
            v.normal   = packNormalOct(vec3(std::cos(a), slope, std::sin(a)).normalized());
            v.color    = packColor(color);
            lod.vertices.push_back(v);
        }
        MeshVertex tip;
        const float am = 0.5f * (a0 + a1);
        tip.position   = base + vec3(0, h, 0);
        tip.normal     = packNormalOct(vec3(std::cos(am), slope, std::sin(am)).normalized());
        tip.color      = packColor(color);
        lod.vertices.push_back(tip);
        for (uint32_t i : {b + 0, b + 2, b + 1}) lod.indices.push_back(i);
        // The bottom
        MeshVertex c;
        c.position        = base;
        c.normal          = packNormalOct(vec3(0, -1, 0));
        c.color           = packColor(color);
        const uint32_t cb = uint32_t(lod.vertices.size());
        lod.vertices.push_back(c);
        for (float a : {a0, a1})
        {
            MeshVertex v = c;
            v.position   = base + vec3(r * std::cos(a), 0, r * std::sin(a));
            lod.vertices.push_back(v);
        }
        for (uint32_t i : {cb, cb + 1, cb + 2}) lod.indices.push_back(i);
    }
}

// The test tree: a brown trunk (0..3 m) and a green crown (two cones, 2..9 m), one LOD up to lodEnd, the impostor
MeshLods treeMesh(float lodEnd, const ImpostorOptions& impostor)
{
    MeshLod lod;
    lod.endDistance = lodEnd;
    addBox(lod, vec3(0, 1.5f, 0), vec3(0.35f, 1.5f, 0.35f), ucvec4(110, 78, 48, 255));
    addCone(lod, vec3(0, 2, 0), 2.6f, 4.5f, 12, ucvec4(56, 132, 58, 255));
    addCone(lod, vec3(0, 4.5f, 0), 1.9f, 4.5f, 12, ucvec4(70, 150, 66, 255));
    MeshLods m;
    m.lods.push_back(lod);
    m.sphereCenter = vec3(0, 4.5f, 0);
    m.sphereRadius = 4.6f;
    m.impostor     = impostor;
    return m;
}

// A box with a marked (red) +x side, the others white
MeshLods markedBox(float lodEnd, const ImpostorOptions& impostor)
{
    MeshLod lod;
    lod.endDistance = lodEnd;
    const ucvec4 w(230, 230, 230, 255), red(230, 20, 20, 255);
    addBox(lod, vec3(0, 0, 0), vec3(1, 1, 1), {w, w, red, w, w, w});
    MeshLods m;
    m.lods.push_back(lod);
    m.sphereRadius = 1.8f;
    m.impostor     = impostor;
    return m;
}

MeshLods boxLods(const vec3& centre, const vec3& half, const ucvec4& color, float lodEnd,
                 const ImpostorOptions& impostor = ImpostorOptions())
{
    MeshLod lod;
    lod.endDistance = lodEnd;
    addBox(lod, centre, half, color);
    MeshLods m;
    m.lods.push_back(lod);
    m.sphereCenter = centre;
    m.sphereRadius = half.norm() * 1.02f;
    m.impostor     = impostor;
    return m;
}

StaticInstance instanceAt(const vec3& position, MeshId mesh, float scale = 1, const quat& rotation = quat::Identity())
{
    StaticInstance s;
    s.setPosition(position);
    s.setRotation(rotation);
    s.scale = scale;
    s.mesh  = mesh;
    return s;
}

// The impostor bakes of the process by source hash (pure data of the bake of a mesh definition; S27c test speed)
std::map<uint64_t, ImpostorAtlasData>& bakeCache()
{
    static std::map<uint64_t, ImpostorAtlasData> c;
    return c;
}

// The mesh pixels against the clear colour (pure blue)
bool covered(const ucvec4& p)
{
    return p(2) < 200 || p(0) > 40 || p(1) > 40;
}

struct MaskStats
{
    int count = 0;
    vec3 mean = vec3(0, 0, 0);
};

class ImpostorTest : public RenderSceneTest
{
   protected:
    ivec2 Size() const override { return ivec2(128, 128); }
    bool Shadows() const override { return false; }
    void SetUp() override
    {
        RenderSceneTest::SetUp();
        if (!scene || IsSkipped()) return;
        Recreate(Size()(0), Size()(1));
    }
    // A scene with the clear colour pure blue (the mask) and the parameters' impostor settings
    void Recreate(int w, int h, RenderSceneParameters p = RenderSceneParameters())
    {
        p.clearColor = vec4(0, 0, 1, 1);
        Create(w, h, Samples(), p);
        scene->addMaterial(1, "impostor_flat", MaterialData());
    }
    // The impostor of a registered mesh from the process's bakes (baked once per definition)
    void BakeOnce(MeshId mesh)
    {
        const uint64_t hash = scene->impostorSourceHash(mesh);
        auto it             = bakeCache().find(hash);
        if (it == bakeCache().end())
        {
            ImpostorAtlasData d;
            std::string error;
            ASSERT_TRUE(scene->bakeImpostor(mesh, d, error)) << error;
            it = bakeCache().emplace(hash, std::move(d)).first;
        }
        scene->setImpostor(mesh, it->second);
    }
    // The camera at the target + dir * distance looking at it
    void LookAt(const Vec3& target, const Vec3& dir, double distance, double fovy)
    {
        SetCamera(0, target + dir.normalized() * distance, lookRotation(-dir), fovy);
    }
    static MaskStats Mask(const TemplatedImage<ucvec4>& img, std::vector<uint8_t>* mask = nullptr, int x0 = 0,
                          int x1 = -1)
    {
        if (x1 < 0) x1 = img.w;
        MaskStats s;
        if (mask) mask->assign(size_t(img.w * img.h), 0);
        for (int y = 0; y < img.h; ++y)
            for (int x = x0; x < x1; ++x)
                if (covered(img(y, x)))
                {
                    s.count++;
                    for (int i = 0; i < 3; ++i) s.mean(i) += img(y, x)(i) / 255.0f;
                    if (mask) (*mask)[size_t(y * img.w + x)] = 1;
                }
        if (s.count > 0) s.mean /= float(s.count);
        return s;
    }
    // The mean colour of the pixels covered in both masks and not next to an uncovered one (the surface, not its edge
    // with the background)
    static vec3 InteriorMean(const TemplatedImage<ucvec4>& img, const std::vector<uint8_t>& a,
                             const std::vector<uint8_t>& b)
    {
        vec3 sum(0, 0, 0);
        int n = 0;
        for (int y = 1; y < img.h - 1; ++y)
            for (int x = 1; x < img.w - 1; ++x)
            {
                bool inside = true;
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx)
                    {
                        const size_t k = size_t((y + dy) * img.w + x + dx);
                        inside         = inside && a[k] && b[k];
                    }
                if (!inside) continue;
                for (int c = 0; c < 3; ++c) sum(c) += img(y, x)(c) / 255.0f;
                n++;
            }
        return n > 0 ? vec3(sum / float(n)) : sum;
    }
    static double IoU(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b)
    {
        int i = 0, u = 0;
        for (size_t k = 0; k < a.size(); ++k)
        {
            i += a[k] && b[k];
            u += a[k] || b[k];
        }
        return u > 0 ? double(i) / u : 0;
    }
    // One instance of the mesh at the origin in a set of its own (removed after the capture)
    TemplatedImage<ucvec4> CaptureOne(MeshId mesh, int frames = 2)
    {
        const InstanceSetHandle s = scene->addInstanceSet(RegionId(), {instanceAt(vec3(0, 0, 0), mesh)});
        auto img                  = Capture(frames);
        scene->removeInstanceSet(s);
        return img;
    }
};

// The suites of the plan's test list (one fixture)
class ImpostorBake : public ImpostorTest
{
};
class ImpostorFile : public ImpostorTest
{
};
class ImpostorRender : public ImpostorTest
{
};

// The frames' render statistics of the newest frame (waits for it)
RenderStatistics newestStatistics(RenderScene& scene)
{
    scene.waitIdle();
    return scene.statistics();
}
}  // namespace

// The octahedral maps of both kinds round-trip (CPU copies of impostor_common.glsl), and a frame's direction encodes to
// its grid vertex
TEST(ImpostorMath, OctahedralEncodeDecode)
{
    std::mt19937 rng(27);
    std::normal_distribution<float> n(0, 1);
    for (bool hemisphere : {true, false})
    {
        for (int i = 0; i < 2000; ++i)
        {
            vec3 d(n(rng), n(rng), n(rng));
            if (hemisphere) d(1) = std::abs(d(1));
            d.normalize();
            const vec2 g = impostorOctEncode(d, hemisphere);
            EXPECT_LE(std::abs(g(0)), 1.0001f);
            EXPECT_LE(std::abs(g(1)), 1.0001f);
            EXPECT_LT((impostorOctDecode(g, hemisphere) - d).norm(), 1e-4f) << d.transpose();
        }
        ImpostorLayout l;
        l.kind       = ImpostorKind::Octahedral;
        l.grid       = 8;
        l.hemisphere = hemisphere;
        for (int k = 0; k < l.frameCount(); ++k)
        {
            const vec3 d = l.direction(k);
            EXPECT_NEAR(d.norm(), 1.0f, 1e-5f);
            const vec2 g = impostorOctEncode(d, hemisphere);
            const vec2 want(float(k % 8) / 7 * 2 - 1, float(k / 8) / 7 * 2 - 1);
            EXPECT_LT((impostorOctDecode(g, hemisphere) - d).norm(), 1e-4f) << k;
            // The full sphere's lower half: the map's border edges are mirrored (a direction has two vertices)
            if (!hemisphere && d(1) < 1e-6f) continue;
            EXPECT_LT((g - want).norm(), 1e-4f) << k;
        }
    }
}

// The frame weights: three frames with non-negative weights summing to 1, the largest weight's frame among the nearest
// frames of the direction, the hemisphere's clamp (below the horizon: the horizon's frames), the billboard's azimuth
// neighbours and its top view
TEST(ImpostorMath, FrameWeights)
{
    std::mt19937 rng(28);
    std::normal_distribution<float> n(0, 1);
    for (ImpostorKind kind : {ImpostorKind::Octahedral, ImpostorKind::Billboard})
        for (bool hemisphere : {true, false})
        {
            ImpostorLayout l;
            l.kind       = kind;
            l.grid       = 8;
            l.hemisphere = hemisphere;
            l.topView    = true;
            for (int i = 0; i < 1000; ++i)
            {
                const vec3 v                 = vec3(n(rng), n(rng), n(rng)).normalized();
                const ImpostorFrameWeights w = impostorFrameWeights(l, v);
                float sum                    = 0;
                int best                     = 0;
                for (int a = 0; a < 3; ++a)
                {
                    EXPECT_GE(w.weight[size_t(a)], -1e-6f);
                    EXPECT_LT(w.frame[size_t(a)], l.frameCount());
                    sum += w.weight[size_t(a)];
                    if (w.weight[size_t(a)] > w.weight[size_t(best)]) best = a;
                }
                EXPECT_NEAR(sum, 1.0f, 1e-5f);
                if (kind != ImpostorKind::Octahedral) continue;
                // The best frame is within the grid's cell diagonal of the (clamped) direction
                vec3 c = v;
                if (hemisphere) c(1) = std::max(c(1), 0.0f);
                c.normalize();
                const float angle = std::acos(std::clamp(c.dot(l.direction(w.frame[size_t(best)])), -1.0f, 1.0f));
                EXPECT_LT(angle, float(kPi) / 7 * 1.6f) << v.transpose();
            }
        }
    ImpostorLayout o;
    o.kind = ImpostorKind::Octahedral;
    o.grid = 8;
    // The hemisphere clamps v.y >= 0: a direction below the horizon weighs like its horizontal projection
    const auto below = impostorFrameWeights(o, vec3(0.6f, -0.5f, 0.2f));
    const auto level = impostorFrameWeights(o, vec3(0.6f, 0.0f, 0.2f));
    EXPECT_EQ(below.frame, level.frame);
    for (int a = 0; a < 3; ++a) EXPECT_NEAR(below.weight[size_t(a)], level.weight[size_t(a)], 1e-5f);
    // Straight up: the centre vertex region of the hemisphere's map (g = 0)
    const auto up = impostorFrameWeights(o, vec3(0, 1, 0));
    for (int a = 0; a < 3; ++a)
    {
        if (up.weight[size_t(a)] > 0.5f)
        {
            EXPECT_GT(o.direction(up.frame[size_t(a)])(1), 0.9f);
        }
    }

    ImpostorLayout b;
    b.kind    = ImpostorKind::Billboard;
    b.grid    = 8;
    b.topView = true;
    // Between views 1 and 2 at the horizon: no top view
    const float a = float(2 * kPi * 1.25 / 8);
    auto w        = impostorFrameWeights(b, vec3(std::cos(a), 0, std::sin(a)));
    EXPECT_EQ(w.frame[0], 1);
    EXPECT_EQ(w.frame[1], 2);
    EXPECT_NEAR(w.weight[0], 0.75f, 1e-4f);
    EXPECT_NEAR(w.weight[1], 0.25f, 1e-4f);
    EXPECT_NEAR(w.weight[2], 0.0f, 1e-6f);
    // From above: the top view (frame 8) alone
    w = impostorFrameWeights(b, vec3(0.01f, 1, 0));
    EXPECT_EQ(w.frame[2], 8);
    EXPECT_NEAR(w.weight[2], 1.0f, 1e-4f);
    // The layout: 9 views in 3 x 3 tiles of 128 texels in a 512 layer, the octahedral 8 x 8 of 64
    ImpostorLayout lb, lo;
    std::string error;
    ASSERT_TRUE(impostorLayout(billboardImpostor(), 512, lb, error)) << error;
    EXPECT_EQ(lb.tilesPerSide(), 3);
    EXPECT_EQ(lb.frameSize, 128);
    ASSERT_TRUE(impostorLayout(octahedralImpostor(), 512, lo, error)) << error;
    EXPECT_EQ(lo.tilesPerSide(), 8);
    EXPECT_EQ(lo.frameSize, 64);
    EXPECT_EQ(lb.tile(8), ivec2(2, 2));
    // Regression (CodeRabbit): a frame of 5 texels passed and the mips averaged texels of two frames; a huge frame size
    // overflowed the product with the tiles
    ImpostorOptions odd = octahedralImpostor();
    odd.frameSize       = 5;
    EXPECT_FALSE(impostorLayout(odd, 512, lo, error));
    odd.frameSize = 1 << 29;
    EXPECT_FALSE(impostorLayout(odd, 512, lo, error));
    odd.frameSize = 32;
    EXPECT_TRUE(impostorLayout(odd, 512, lo, error)) << error;
}

// The bake's frames: a box with a red +x side; every frame shows the box centred (the coverage's centroid at the
// tile's centre), the red side exactly in the frames whose direction sees it, with the object-space normal +x there
TEST_F(ImpostorBake, FramesMatchDirections)
{
    scene->addMesh(10, "impostor_marked", markedBox(20, octahedralImpostor(8, false)), 1);
    ImpostorAtlasData d;
    std::string error;
    ASSERT_TRUE(scene->bakeImpostor(10, d, error)) << error;
    EXPECT_EQ(d.sourceHash, scene->impostorSourceHash(10));
    const ImpostorLayout& l = d.layout;
    const int n             = l.layerSize;
    for (int k = 0; k < l.frameCount(); ++k)
    {
        const vec3 dir = l.direction(k);
        const ivec2 t  = l.tile(k);
        double cx = 0, cy = 0;
        int count = 0, red = 0;
        vec3 redNormal(0, 0, 0);
        for (int y = t(1) * l.frameSize; y < (t(1) + 1) * l.frameSize; ++y)
            for (int x = t(0) * l.frameSize; x < (t(0) + 1) * l.frameSize; ++x)
            {
                const size_t i = size_t(y * n + x);
                if (d.albedo[i * 4 + 3] < 128) continue;
                count++;
                cx += x + 0.5 - t(0) * l.frameSize;
                cy += y + 0.5 - t(1) * l.frameSize;
                if (d.albedo[i * 4] > 150 && d.albedo[i * 4 + 1] < 100)
                {
                    red++;
                    for (int c = 0; c < 3; ++c) redNormal(c) += d.normalDepth[i * 4 + size_t(c)] / 255.0f * 2 - 1;
                }
            }
        ASSERT_GT(count, 0) << k;
        EXPECT_NEAR(cx / count, l.frameSize * 0.5, 2.0) << k;
        EXPECT_NEAR(cy / count, l.frameSize * 0.5, 2.0) << k;
        if (dir(0) > 0.25f)
        {
            EXPECT_GT(red, 0) << "frame " << k << " sees +x";
            if (red > 0)
            {
                EXPECT_GT(redNormal.normalized()(0), 0.95f) << k;
            }
        }
        if (dir(0) < -0.05f)
        {
            EXPECT_EQ(red, 0) << "frame " << k << " does not see +x";
        }
    }
}

// The PrototypeFoliage class bakes with its fragment shader's IMPOSTOR_BAKE variant: a leaf card (layer 0 of the
// foliage texture) is perforated by the texture's cutoff (less coverage than the opaque card of the same size) and has
// the leaves' green albedo; the opaque card (layer -1) the bark's
TEST_F(ImpostorBake, FoliageClassBakes)
{
    scene->setFoliageTexture(3);
    MaterialData m;
    m.pipelineClass = uint8_t(PipelineClass::PrototypeFoliage);
    scene->addMaterial(2, "impostor_leaf", m);
    auto card = [](int layer)
    {
        MeshLod lod;
        lod.endDistance       = 30;
        const vec3 corners[4] = {vec3(-2, 0, -2), vec3(2, 0, -2), vec3(2, 0, 2), vec3(-2, 0, 2)};
        const vec2 uvs[4]     = {vec2(0, 0), vec2(1, 0), vec2(1, 1), vec2(0, 1)};
        for (int i = 0; i < 4; ++i)
        {
            MeshVertex v;
            v.position = corners[i];
            v.normal   = packNormalOct(vec3(0, 1, 0));
            v.color    = packPrototypeFoliageColor(layer, 1, 0);
            v.uv       = uvs[i];
            lod.vertices.push_back(v);
        }
        for (uint32_t i : {0u, 2u, 1u, 0u, 3u, 2u}) lod.indices.push_back(i);
        MeshLods ml;
        ml.lods.push_back(lod);
        ml.sphereRadius = 3;
        ml.impostor     = octahedralImpostor(4);
        return ml;
    };
    scene->addMesh(14, "impostor_leaf_card", card(0), 2);
    scene->addMesh(15, "impostor_bark_card", card(-1), 2);
    auto bake = [&](MeshId id, double& coverage, vec3& albedo)
    {
        ImpostorAtlasData d;
        std::string error;
        ASSERT_TRUE(scene->bakeImpostor(id, d, error)) << error;
        int covered = 0;
        albedo      = vec3(0, 0, 0);
        for (size_t i = 0; i < d.albedo.size() / 4; ++i)
            if (d.albedo[i * 4 + 3] >= 128)
            {
                covered++;
                for (int c = 0; c < 3; ++c) albedo(c) += d.albedo[i * 4 + size_t(c)];
            }
        coverage = covered;
        if (covered > 0) albedo /= float(covered);
    };
    double leaf = 0, bark = 0;
    vec3 leafAlbedo, barkAlbedo;
    bake(14, leaf, leafAlbedo);
    bake(15, bark, barkAlbedo);
    ASSERT_GT(bark, 1000);
    EXPECT_GT(leaf, 0.05 * bark);
    EXPECT_LT(leaf, 0.95 * bark) << "perforated by the foliage texture";
    EXPECT_GT(leafAlbedo(1), leafAlbedo(0)) << "the leaves' green";
    EXPECT_GT(barkAlbedo(0), barkAlbedo(2)) << "the bark's brown";
    EXPECT_NE(scene->impostorSourceHash(14), 0u);
}

// The dilation fills the texels around the silhouette with the neighbouring colours: no empty texel of a frame next to
// a covered one is darker than half of its covered neighbours' colour (bilinear filtering at the edge does not darken
// the impostor)
TEST_F(ImpostorBake, DilationLeavesNoDarkFringe)
{
    scene->addMesh(11, "impostor_tree_dilate", treeMesh(40, octahedralImpostor()), 1);
    ImpostorAtlasData d;
    std::string error;
    ASSERT_TRUE(scene->bakeImpostor(11, d, error)) << error;
    const ImpostorLayout& l = d.layout;
    const int n             = l.layerSize;
    int fringe = 0, dark = 0;
    for (int y = 1; y < n - 1; ++y)
        for (int x = 1; x < n - 1; ++x)
        {
            const size_t i = size_t(y * n + x);
            if (d.albedo[i * 4 + 3] > 0) continue;
            // Inside one frame tile
            if (x / l.frameSize != (x + 1) / l.frameSize || x / l.frameSize != (x - 1) / l.frameSize) continue;
            if (y / l.frameSize != (y + 1) / l.frameSize || y / l.frameSize != (y - 1) / l.frameSize) continue;
            int neighbours = 0;
            float sum      = 0;
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx)
                {
                    const size_t j = size_t((y + dy) * n + x + dx);
                    if (d.albedo[j * 4 + 3] == 0) continue;
                    neighbours++;
                    sum += float(d.albedo[j * 4] + d.albedo[j * 4 + 1] + d.albedo[j * 4 + 2]);
                }
            if (neighbours == 0) continue;
            fringe++;
            const float own = float(d.albedo[i * 4] + d.albedo[i * 4 + 1] + d.albedo[i * 4 + 2]);
            if (own < 0.5f * sum / float(neighbours)) dark++;
        }
    EXPECT_GT(fringe, 100);
    EXPECT_EQ(dark, 0);
    // The empty texels far from the silhouette are filled too (the tile's mean): none is black
    int black = 0;
    for (size_t i = 0; i < size_t(n * n); ++i)
    {
        const int x = int(i) % n, y = int(i) / n;
        if (x >= l.tilesPerSide() * l.frameSize || y >= l.tilesPerSide() * l.frameSize) continue;
        black += d.albedo[i * 4] + d.albedo[i * 4 + 1] + d.albedo[i * 4 + 2] == 0;
    }
    EXPECT_EQ(black, 0);
}

// The file round-trips; a corrupt, truncated or foreign file is refused; the source hash covers the generating inputs
// (the options, the asset version, the material, the palette when used) and not the mesh's float geometry
TEST_F(ImpostorFile, RoundTripAndStaleness)
{
    scene->addMesh(12, "impostor_tree_file", treeMesh(40, billboardImpostor()), 1);
    ImpostorAtlasData d;
    std::string error;
    ASSERT_TRUE(scene->bakeImpostor(12, d, error)) << error;
    std::vector<uint8_t> bytes;
    encodeImpostorFile(d, bytes);
    ImpostorAtlasData back;
    ASSERT_TRUE(decodeImpostorFile(bytes.data(), bytes.size(), back, error)) << error;
    EXPECT_EQ(back.sourceHash, d.sourceHash);
    EXPECT_TRUE(back.layout == d.layout);
    EXPECT_EQ(back.sphereCenter, d.sphereCenter);
    EXPECT_EQ(back.radius, d.radius);
    EXPECT_EQ(back.albedo, d.albedo);
    EXPECT_EQ(back.normalDepth, d.normalDepth);
    EXPECT_EQ(back.material, d.material);
    // A flipped byte (the checksum), a truncated file, another magic
    std::vector<uint8_t> bad = bytes;
    bad[bad.size() / 2] ^= 1;
    EXPECT_FALSE(decodeImpostorFile(bad.data(), bad.size(), back, error));
    EXPECT_FALSE(decodeImpostorFile(bytes.data(), bytes.size() - 9, back, error));
    EXPECT_FALSE(decodeImpostorFile(bytes.data(), 20, back, error));
    // Regression (S27 review): a header with a valid checksum but a layout impostorLayout refuses (octahedral with a
    // grid of 1: the frame lookup's clamp(.., 0, n - 2) was undefined) was accepted
    {
        std::vector<uint8_t> h = bytes;
        h[16]                  = uint8_t(ImpostorKind::Octahedral);  // after magic, format and the source hash
        h[20]                  = 1;                                  // grid (u16)
        h[21]                  = 0;
        uint64_t sum           = 14695981039346656037ULL;  // FNV-1a 64 of everything before the checksum
        for (size_t i = 0; i + 8 < h.size(); ++i) sum = (sum ^ h[i]) * 1099511628211ULL;
        std::memcpy(h.data() + h.size() - 8, &sum, 8);
        EXPECT_FALSE(decodeImpostorFile(h.data(), h.size(), back, error));
        EXPECT_NE(error.find("layout"), std::string::npos) << error;
    }
    EXPECT_EQ(impostorFileName("flight/spruce", ImpostorKind::Octahedral), "flight_spruce.octahedral.impostor");
    EXPECT_EQ(impostorFileName("flight/ruin_wall", ImpostorKind::Octahedral), "flight_ruin-_wall.octahedral.impostor");
    EXPECT_NE(impostorFileName("a/b", ImpostorKind::Billboard), impostorFileName("a_b", ImpostorKind::Billboard));
    // Regression (CodeRabbit): doubling '_' mapped "a/_b" and "a_/b" to "a___b"
    EXPECT_NE(impostorFileName("a/_b", ImpostorKind::Billboard), impostorFileName("a_/b", ImpostorKind::Billboard));
    EXPECT_NE(impostorFileName("a/-b", ImpostorKind::Billboard), impostorFileName("a_b", ImpostorKind::Billboard));
    EXPECT_NE(impostorFileName("a-_b", ImpostorKind::Billboard), impostorFileName("a_-b", ImpostorKind::Billboard));

    // The source hash: the inputs, not the geometry's floats
    MeshLods moved = treeMesh(40, billboardImpostor());
    moved.lods[0].vertices[0].position += vec3(0.001f, 0, 0);
    scene->addMesh(13, "impostor_tree_file2", moved, 1);
    ImpostorSourceInputs in;
    in.meshName = "impostor_tree_file";
    ASSERT_TRUE(impostorLayout(billboardImpostor(), 512, in.layout, error));
    const uint64_t h0 = impostorSourceHash(in);
    EXPECT_EQ(h0, scene->impostorSourceHash(12)) << "the hash of the inputs";
    in.assetVersion = 1;
    EXPECT_NE(impostorSourceHash(in), h0);
    in.assetVersion          = 0;
    in.material.baseColor(0) = 0.5f;
    EXPECT_NE(impostorSourceHash(in), h0);
    in.material = MaterialData();
    ImpostorLayout other;
    ASSERT_TRUE(impostorLayout(billboardImpostor(6), 512, other, error));
    std::swap(in.layout, other);
    EXPECT_NE(impostorSourceHash(in), h0);
    std::swap(in.layout, other);
    in.palette.push_back(PaletteEntry());
    EXPECT_NE(impostorSourceHash(in), h0) << "a palette (when the material reads it)";
    // The scene's palette enters only for a material with usePalette
    scene->setPalette({PaletteEntry()});
    EXPECT_EQ(scene->impostorSourceHash(12), h0);
}

// Regression (S27 review): a material change after the upload kept the old atlas. The source hash is recorded at the
// upload; setMaterial (also setPalette, setFoliageTexture, setPrototypeSettings) queues a re-bake of a changed mesh
TEST_F(ImpostorRender, SourceChangeRebakes)
{
    scene->addMesh(21, "impostor_tree_rebake", treeMesh(40, octahedralImpostor()), 1);
    Capture(1);
    ASSERT_TRUE(scene->impostorReady(21));
    const uint64_t before = scene->impostorStatistics().bakes;
    const uint64_t hash   = scene->impostorSourceHash(21);
    MaterialData m;
    m.baseColor = vec4(0.2f, 0.6f, 0.3f, 1.0f);
    scene->setMaterial(1, m);
    EXPECT_NE(scene->impostorSourceHash(21), hash);
    Capture(1);
    EXPECT_EQ(scene->impostorStatistics().rebakes, 1u);
    EXPECT_EQ(scene->impostorStatistics().bakes, before + 1);
    EXPECT_EQ(scene->impostorStatistics().layers, 1u) << "the layer is replaced in place";
    // An unchanged source (the same palette, unused by the material) bakes nothing
    scene->setPalette({});
    Capture(1);
    EXPECT_EQ(scene->impostorStatistics().bakes, before + 1);
}

// The impostor LOD: beyond the last LOD's end the culling selects the impostor bucket (statistics entry 4, also of the
// tracked meshes) once the atlas is set; before (a deferred bake) the last geometric LOD up to the impostor's end;
// beyond the impostor's end nothing
TEST_F(ImpostorRender, LodSelectsImpostorBeyondLastLod)
{
    ImpostorOptions o = octahedralImpostor();
    o.endDistance     = 100;
    scene->addMesh(20, "impostor_tree_lod", treeMesh(40, o), 1);
    scene->deferImpostorBake(20, true);
    std::vector<StaticInstance> v;
    for (float d : {20.f, 30.f, 50.f, 60.f, 80.f, 120.f}) v.push_back(instanceAt(vec3(0, -4.5f, -d), 20));
    AddSet(v);
    SetCamera(0, Vec3(0, 0, 0), Quat::Identity(), 1.0);
    scene->trackMeshStatistics({20});
    Capture(2);
    RenderStatistics st = newestStatistics(*scene);
    EXPECT_EQ(st.instancesPerLod[0], 5u) << "the last LOD up to the impostor's end";
    EXPECT_EQ(st.instancesPerLod[kImpostorLod], 0u);
    EXPECT_FALSE(scene->impostorReady(20));
    EXPECT_EQ(scene->impostorStatistics().deferred, 1u);

    scene->deferImpostorBake(20, false);
    Capture(2);  // the run-time bake at the frame's start
    EXPECT_TRUE(scene->impostorReady(20));
    Capture(1);
    st = newestStatistics(*scene);
    EXPECT_EQ(st.instancesPerLod[0], 2u);
    EXPECT_EQ(st.instancesPerLod[kImpostorLod], 3u);
    ASSERT_EQ(st.trackedMeshes.size(), 1u);
    EXPECT_EQ(st.trackedMeshes[0].instancesPerLod[0], 2u);
    EXPECT_EQ(st.trackedMeshes[0].instancesPerLod[kImpostorLod], 3u);
    const ImpostorStatistics& is = scene->impostorStatistics();
    EXPECT_EQ(is.meshes, 1u);
    EXPECT_EQ(is.ready, 1u);
    EXPECT_EQ(is.layers, 1u);
    EXPECT_GE(is.layerCapacity, 1u);
    EXPECT_EQ(is.bakes, 1u);
}

// The comparison (H13): the test tree drawn as the mesh, as its billboard and as its octahedral impostor just beyond
// the switch distance (40 m) from five directions (side, 30 and 60 degrees, the top, an oblique one): the coverage's
// IoU with the mesh's at least 0.85 (octahedral) and 0.7 (billboard), the mean colour of the covered pixels within 0.04
TEST_F(ImpostorRender, KindsMatchMesh)
{
    scene->addMesh(30, "impostor_tree_mesh", treeMesh(1e5f, ImpostorOptions()), 1);
    scene->addMesh(31, "impostor_tree_bb", treeMesh(40, billboardImpostor()), 1);
    scene->addMesh(32, "impostor_tree_oct", treeMesh(40, octahedralImpostor()), 1);
    BakeOnce(31);
    BakeOnce(32);
    const Vec3 centre(0, 4.5, 0);
    struct View
    {
        double azimuth, elevation;
    };
    for (const View& v : {View{0, 0}, View{20, 30}, View{50, 60}, View{0, 89.5}, View{37, 15}})
    {
        const double az = v.azimuth * kPi / 180, el = v.elevation * kPi / 180;
        const Vec3 dir(std::cos(el) * std::cos(az), std::sin(el), std::cos(el) * std::sin(az));
        LookAt(centre, dir, 41, 0.42);
        std::vector<uint8_t> mesh, bb, oct;
        const auto mi = CaptureOne(30), bi = CaptureOne(31), oi = CaptureOne(32);
        ASSERT_GT(Mask(mi, &mesh).count, 400) << v.elevation;
        Mask(bi, &bb);
        Mask(oi, &oct);
        std::cout << "elevation " << v.elevation << ", azimuth " << v.azimuth << ": IoU octahedral " << IoU(mesh, oct)
                  << ", billboard " << IoU(mesh, bb) << std::endl;
        EXPECT_GE(IoU(mesh, oct), 0.85) << "octahedral, elevation " << v.elevation << " azimuth " << v.azimuth;
        EXPECT_GE(IoU(mesh, bb), 0.7) << "billboard, elevation " << v.elevation << " azimuth " << v.azimuth;
        const vec3 mo = InteriorMean(mi, mesh, oct), o = InteriorMean(oi, mesh, oct);
        const vec3 mb = InteriorMean(mi, mesh, bb), b = InteriorMean(bi, mesh, bb);
        for (int c = 0; c < 3; ++c)
        {
            EXPECT_NEAR(o(c), mo(c), 0.04f) << "octahedral, channel " << c << ", elevation " << v.elevation;
            EXPECT_NEAR(b(c), mb(c), 0.04f) << "billboard, channel " << c << ", elevation " << v.elevation;
        }
    }
}

// Relighting (no baked light): with the studio sun from +x the right half of the tree (the camera looks along -z) is
// brighter than the left, with the sun from -x the left; the impostor follows the sun like the mesh
TEST_F(ImpostorRender, Relightable)
{
    scene->addMesh(40, "impostor_tree_mesh_l", treeMesh(1e5f, ImpostorOptions()), 1);
    scene->addMesh(41, "impostor_tree_oct_l", treeMesh(40, octahedralImpostor()), 1);
    BakeOnce(41);
    LookAt(Vec3(0, 4.5, 0), Vec3(0, 0.1, 1), 41, 0.42);
    for (float side : {1.0f, -1.0f})
    {
        StudioEnvironment studio;
        studio.sunDir       = vec3(side * 0.95f, 0.3f, 0.1f).normalized();
        studio.sunIntensity = 1.0f;
        studio.ambient      = 0.15f;
        scene->setStudioEnvironment(studio);
        for (MeshId mesh : {MeshId(40), MeshId(41)})
        {
            const auto img        = CaptureOne(mesh);
            const MaskStats left  = Mask(img, nullptr, 0, img.w / 2);
            const MaskStats right = Mask(img, nullptr, img.w / 2, img.w);
            ASSERT_GT(left.count, 100);
            ASSERT_GT(right.count, 100);
            const float l = left.mean.sum(), r = right.mean.sum();
            if (side > 0)
            {
                EXPECT_GT(r, l * 1.3f) << "mesh " << mesh;
            }
            else
            {
                EXPECT_GT(l, r * 1.3f) << "mesh " << mesh;
            }
        }
    }
}

// The reconstructed depth: a red box sunk halfway into a gray ground plate shows above the ground as the mesh does (the
// card's flat depth in front of the box would show its buried half): the IoU of the red pixels with the mesh's at least
// 0.85 and their lowest row within 2 rows
TEST_F(ImpostorRender, DepthIntersectsGround)
{
    scene->addMaterial(2, "impostor_ground", MaterialData());
    scene->addMesh(50, "impostor_ground", boxLods(vec3(0, -0.5f, 0), vec3(30, 0.5f, 30), ucvec4(30, 30, 30, 255), 1e5f),
                   2);
    const ucvec4 red(220, 30, 30, 255);
    scene->addMesh(51, "impostor_sunk_mesh", boxLods(vec3(0, 0, 0), vec3(1.5f, 3, 1.5f), red, 1e5f), 1);
    scene->addMesh(52, "impostor_sunk_oct", boxLods(vec3(0, 0, 0), vec3(1.5f, 3, 1.5f), red, 20, octahedralImpostor()),
                   1);
    BakeOnce(52);
    AddSet({instanceAt(vec3(0, 0, 0), 50)});
    const double el = 12 * kPi / 180;
    LookAt(Vec3(0, 0, 0), Vec3(0.3, std::sin(el), 1), 30, 0.35);
    auto redMask = [](const TemplatedImage<ucvec4>& img, std::vector<uint8_t>& mask, int& lowest)
    {
        mask.assign(size_t(img.w * img.h), 0);
        lowest = -1;
        for (int y = 0; y < img.h; ++y)
            for (int x = 0; x < img.w; ++x)
            {
                const ucvec4& p = img(y, x);
                if (p(0) > 60 && p(0) > 2 * p(1) && p(0) > 2 * p(2))
                {
                    mask[size_t(y * img.w + x)] = 1;
                    lowest                      = std::max(lowest, y);
                }
            }
    };
    std::vector<uint8_t> mesh, oct;
    int meshLowest = 0, octLowest = 0;
    redMask(CaptureOne(51), mesh, meshLowest);
    redMask(CaptureOne(52), oct, octLowest);
    ASSERT_GT(meshLowest, 0);
    EXPECT_GE(IoU(mesh, oct), 0.85);
    EXPECT_NEAR(octLowest, meshLowest, 2);
}

// More meshes with impostors than RenderSceneParameters::impostorCapacity is fatal, naming the parameter
TEST_F(ImpostorRender, CapacityIsFatal)
{
    RenderSceneParameters p;
    p.impostorCapacity = 1;
    Recreate(Size()(0), Size()(1), p);
    scene->addMesh(60, "impostor_cap_a", markedBox(20, octahedralImpostor()), 1);
    scene->addMesh(61, "impostor_cap_b", treeMesh(40, octahedralImpostor()), 1);
    BakeOnce(60);
    ImpostorAtlasData d;
    std::string error;
    ASSERT_TRUE(scene->bakeImpostor(61, d, error)) << error;
    EXPECT_EQ(scene->impostorAtlas().layerCapacity(), 1u);
    EXPECT_DEATH(scene->setImpostor(61, d), "impostorCapacity");
}

namespace
{
// The cascades of a far caster (S36a2's Shadows fixture): the ShadowFactor view, the studio sun
class ImpostorShadows : public ImpostorTest
{
   protected:
    ivec2 Size() const override { return ivec2(192, 192); }
    int Samples() const override { return 1; }
    bool Shadows() const override { return true; }
    void SetUp() override
    {
        ImpostorTest::SetUp();
        if (!scene || IsSkipped()) return;
        // Regression: the far cascade's fit followed the wall clock (433 or 445 shadowed pixels after a build)
        fixedFrameTime = 1.0 / 60;
        LightingParameters p;
        p.sunShadows        = true;
        p.cascadeResolution = 1024;
        p.shadowDistance    = 200;
        p.horizonShadows    = false;
        scene->setLightingParameters(p);
        StudioEnvironment s;
        s.sunDir = vec3(0.5f, 0.8f, 0.3f).normalized();
        s.fog    = false;
        scene->setStudioEnvironment(s);
    }
    // The shadowed pixels (factor below 0.5) of the ShadowFactor view
    int ShadowedPixels(const TemplatedImage<ucvec4>& img)
    {
        int n = 0;
        for (int y = 0; y < img.h; ++y)
            for (int x = 0; x < img.w; ++x) n += img(y, x)(0) < 128;
        return n;
    }
};
}  // namespace

// The far cascade (H15): a tower 160 m from the camera, beyond its impostor's switch distance, casts into cascade 3 as
// its impostor (the card faces the sun, the reconstructed depth): the shadowed pixels within 10 % of the mesh's
TEST_F(ImpostorShadows, CasterInFarCascade)
{
    scene->addMaterial(2, "impostor_shadow_ground", MaterialData());
    scene->addMesh(70, "impostor_shadow_ground",
                   boxLods(vec3(0, -0.5f, 0), vec3(120, 0.5f, 120), ucvec4(200, 200, 200, 255), 1e5f), 2);
    const ucvec4 c(200, 200, 200, 255);
    scene->addMesh(71, "impostor_tower_mesh", boxLods(vec3(0, 6, 0), vec3(2, 6, 2), c, 1e5f), 1);
    scene->addMesh(72, "impostor_tower_oct", boxLods(vec3(0, 6, 0), vec3(2, 6, 2), c, 60, octahedralImpostor()), 1);
    BakeOnce(72);
    AddSet({instanceAt(vec3(0, 0, 0), 70)});
    // 160 m away, 90 m up, looking at the shadow
    LookAt(Vec3(-5, 0, -3), Vec3(0.2, 0.5, 1).normalized(), 185, 0.2);
    scene->setLightingDebug({LightingDebugView::ShadowFactor, 0});
    const auto mesh              = CaptureOne(71, 3);
    const LightingStatistics& st = scene->lightingStatistics();
    ASSERT_TRUE(st.shadows);
    const double distance = (cameraEye - Vec3(0, 6, 0)).norm();
    EXPECT_GT(distance, st.cascades[2].splitFar) << "the caster is in cascade 3";
    const auto oct            = CaptureOne(72, 3);
    const RenderStatistics rs = newestStatistics(*scene);
    EXPECT_EQ(rs.instancesPerLod[kImpostorLod], 1u);
    const int a = ShadowedPixels(mesh), b = ShadowedPixels(oct);
    std::cout << "far cascade: shadowed pixels mesh " << a << ", impostor " << b << std::endl;
    ASSERT_GT(a, 30);
    EXPECT_NEAR(double(b), double(a), 0.1 * a) << "mesh " << a << ", impostor " << b;
}

// S27f: the cheap impostor casters (cheapImpostorCastersFrom): the far cascade's tower casts as the card with the
// dominant frame's coverage and the card's depth (the sphere's centre plane). The cast shadow is there (at least 90 %
// of the mesh's shadowed pixels); the excess is bounded: the tower's lit faces behind the centre plane shadow
// themselves (a 2 x 12 m box is the worst case of the centre plane; 516 against 403 pixels; with the card at the
// sphere's front it was 1448)
TEST_F(ImpostorShadows, CheapCasterInFarCascade)
{
    scene->addMaterial(2, "impostor_shadow_ground", MaterialData());
    scene->addMesh(70, "impostor_shadow_ground",
                   boxLods(vec3(0, -0.5f, 0), vec3(120, 0.5f, 120), ucvec4(200, 200, 200, 255), 1e5f), 2);
    const ucvec4 c(200, 200, 200, 255);
    scene->addMesh(71, "impostor_tower_mesh", boxLods(vec3(0, 6, 0), vec3(2, 6, 2), c, 1e5f), 1);
    scene->addMesh(72, "impostor_tower_oct", boxLods(vec3(0, 6, 0), vec3(2, 6, 2), c, 60, octahedralImpostor()), 1);
    BakeOnce(72);
    AddSet({instanceAt(vec3(0, 0, 0), 70)});
    LookAt(Vec3(-5, 0, -3), Vec3(0.2, 0.5, 1).normalized(), 185, 0.2);
    scene->setLightingDebug({LightingDebugView::ShadowFactor, 0});
    const auto mesh            = CaptureOne(71, 3);
    LightingParameters p       = scene->lightingParameters();
    p.cheapImpostorCastersFrom = 0;
    scene->setLightingParameters(p);
    const auto card = CaptureOne(72, 3);
    EXPECT_EQ(newestStatistics(*scene).instancesPerLod[kImpostorLod], 1u);
    const int a = ShadowedPixels(mesh), b = ShadowedPixels(card);
    std::cout << "far cascade, cheap caster: shadowed pixels mesh " << a << ", card " << b << std::endl;
    ASSERT_GT(a, 30);
    EXPECT_GE(b, 0.9 * a) << "mesh " << a << ", card " << b;
    EXPECT_LE(b, 1.35 * a) << "mesh " << a << ", card " << b;
}

// The shadow atlas (H15): a point light 12 m from a tower, beyond its impostor's switch distance (8 m by the light's
// distance; the atlas faces apply no far rule), casts its impostor into the atlas: the pixels it darkens within 15 % of
// the mesh's; without the impostor class's shadow entry the shadow is gone
TEST_F(ImpostorShadows, AtlasFaceCaster)
{
    LightingParameters p = scene->lightingParameters();
    p.sunShadows         = false;
    p.localLights        = true;
    p.clusteredLights    = false;
    p.clouds             = false;
    scene->setLightingParameters(p);
    EnvironmentState e;
    e.sunIlluminance  = 0;
    e.moonIlluminance = 0;
    e.fogDensity      = 0;
    e.minAmbient      = vec3(0, 0, 0);
    e.ambientScale    = 0;
    e.starIntensity   = 0;
    e.cloudiness      = 0;
    e.ev100           = 2;
    scene->setEnvironment(e);
    scene->setToneMap(ToneMap::Aces);
    scene->addMaterial(2, "impostor_atlas_floor", MaterialData());
    scene->addMesh(80, "impostor_atlas_floor",
                   boxLods(vec3(0, -0.05f, 0), vec3(40, 0.05f, 40), ucvec4(160, 160, 160, 255), 1e5f), 2);
    const ucvec4 c(160, 160, 160, 255);
    scene->addMesh(81, "impostor_atlas_mesh", boxLods(vec3(0, 2, 0), vec3(1, 2, 1), c, 1e5f), 1);
    scene->addMesh(82, "impostor_atlas_oct", boxLods(vec3(0, 2, 0), vec3(1, 2, 1), c, 8, octahedralImpostor()), 1);
    BakeOnce(82);
    AddSet({instanceAt(vec3(0, 0, 0), 80)});
    LightData light;
    light.kind        = LightKind::Point;
    light.position    = vec3(-11, 5, 0);
    light.lumen       = 20000;
    light.range       = 40;
    light.color       = vec3(1, 1, 1);
    light.castShadows = true;
    scene->addLight(ChunkId(), light);
    LookAt(Vec3(4, 0, 0), Vec3(0, 1, 0.001), 30, 1.0);
    // The pixels darkened by the caster: darker than in the frame without it by a third
    const TemplatedImage<ucvec4> none = Capture(3);
    auto shadowed                     = [&](const TemplatedImage<ucvec4>& img)
    {
        int n = 0;
        for (int y = 0; y < img.h; ++y)
            for (int x = 0; x < img.w; ++x)
            {
                const int lit = int(none(y, x)(0)) + none(y, x)(1) + none(y, x)(2);
                const int v   = int(img(y, x)(0)) + img(y, x)(1) + img(y, x)(2);
                n += lit > 60 && v * 3 < lit * 2;
            }
        return n;
    };
    const int a = shadowed(CaptureOne(81, 3));
    const int b = shadowed(CaptureOne(82, 3));
    std::cout << "atlas face: shadowed pixels mesh " << a << ", impostor " << b << std::endl;
    ASSERT_GT(a, 50);
    EXPECT_NEAR(double(b), double(a), 0.15 * a) << "mesh " << a << ", impostor " << b;
    // The shadow is the impostor's: without its class's entry nothing casts (the instance is the impostor LOD); the
    // tower's own pixels remain (about a fifth of the count)
    scene->shadowPipelines().setEntry(impostorOctahedralClass, std::nullopt);
    EXPECT_LT(shadowed(CaptureOne(82, 3)), a / 4);
}

namespace
{
class ImpostorGolden : public ImpostorTest
{
   protected:
    ivec2 Size() const override { return ivec2(384, 128); }
};
}  // namespace

// The golden impostor_kinds (§17.6; ACES at a fixed EV100, noon, golden mode): the test tree as the mesh | its
// billboard | its octahedral impostor, side by side just beyond the switch distance
TEST_F(ImpostorGolden, Kinds)
{
    Recreate(384, 128, goldenSceneParameters());
    scene->addMaterial(2, "impostor_golden_ground", MaterialData());
    scene->addMesh(90, "impostor_golden_ground",
                   boxLods(vec3(0, -0.5f, 0), vec3(60, 0.5f, 60), ucvec4(120, 110, 90, 255), 1e5f), 2);
    scene->addMesh(91, "impostor_golden_mesh", treeMesh(1e5f, ImpostorOptions()), 1);
    scene->addMesh(92, "impostor_golden_bb", treeMesh(40, billboardImpostor()), 1);
    scene->addMesh(93, "impostor_golden_oct", treeMesh(40, octahedralImpostor()), 1);
    BakeOnce(92);
    BakeOnce(93);
    AddSet({instanceAt(vec3(0, 0, 0), 90), instanceAt(vec3(-10, 0, 0), 91), instanceAt(vec3(0, 0, 0), 92),
            instanceAt(vec3(10, 0, 0), 93)});
    EnvironmentState noon;
    noon.ev100          = 14;
    noon.exposureSource = ExposureSource::Fixed;
    scene->setEnvironment(noon);
    scene->setToneMap(ToneMap::Aces);
    LookAt(Vec3(0, 4.5, 0), Vec3(0, 0.15, 1), 44, 0.27);
    const RenderStatistics st = (Capture(3), newestStatistics(*scene));
    EXPECT_EQ(st.instancesPerLod[kImpostorLod], 2u);
    compareGolden(Capture(3), "impostor_kinds", deviceName());
}
