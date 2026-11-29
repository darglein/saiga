/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The far rules of RenderScene (docs/engine_design.md §10.2, §10.4; S27a of docs/stages/S27_far_content.plan.md):
// far-managed static instances (StaticInstance flags bit 4 with the importance level λ) are culled beyond min(V(λ),
// viewDistance) of the main camera and below minPixels, faded over the bands, and compensated meshes grow with the
// distance (count pass and vertex shaders); flags 0 draw as before; the cascades take the main camera's distance (the
// shadow atlas's faces apply no far rule: test_vulkan_local_lights' AtlasTest.FarInstancesIgnoreTheCamera, which uses
// that file's atlas fixture). A scene per test (RenderSceneTest, 96 x 64), skipped without a Vulkan 1.3 device.

#include "saiga/vulkan/scene/RenderScene.h"

#include <algorithm>
#include <cmath>
#include <random>

#include "render_scene_test_context.h"

using namespace Saiga;
using namespace Saiga::Vulkan;

namespace
{
// A box of the half size with its bottom at the origin (one LOD up to 100 km), its bounding sphere around it
MeshLods boxMesh(const vec3& half, bool compensate)
{
    MeshLod lod;
    lod.endDistance = 100000;
    const vec3 c(0, half(1), 0);
    const std::array<std::pair<vec3, std::array<vec3, 4>>, 6> faces = {
        std::make_pair(vec3(0, 1, 0),
                       std::array<vec3, 4>{vec3(-1, 1, 1), vec3(1, 1, 1), vec3(1, 1, -1), vec3(-1, 1, -1)}),
        std::make_pair(vec3(0, -1, 0),
                       std::array<vec3, 4>{vec3(-1, -1, -1), vec3(1, -1, -1), vec3(1, -1, 1), vec3(-1, -1, 1)}),
        std::make_pair(vec3(1, 0, 0),
                       std::array<vec3, 4>{vec3(1, -1, 1), vec3(1, -1, -1), vec3(1, 1, -1), vec3(1, 1, 1)}),
        std::make_pair(vec3(-1, 0, 0),
                       std::array<vec3, 4>{vec3(-1, -1, -1), vec3(-1, -1, 1), vec3(-1, 1, 1), vec3(-1, 1, -1)}),
        std::make_pair(vec3(0, 0, 1),
                       std::array<vec3, 4>{vec3(-1, -1, 1), vec3(1, -1, 1), vec3(1, 1, 1), vec3(-1, 1, 1)}),
        std::make_pair(vec3(0, 0, -1),
                       std::array<vec3, 4>{vec3(1, -1, -1), vec3(-1, -1, -1), vec3(-1, 1, -1), vec3(1, 1, -1)})};
    for (const auto& f : faces)
    {
        const uint32_t base = uint32_t(lod.vertices.size());
        for (const vec3& corner : f.second)
        {
            MeshVertex v;
            v.position = c + corner.cwiseProduct(half);
            v.normal   = packNormalOct(f.first);
            v.color    = packColor(ucvec4(255, 255, 255, 255));
            lod.vertices.push_back(v);
        }
        for (uint32_t i : {0u, 1u, 2u, 0u, 2u, 3u}) lod.indices.push_back(base + i);
    }
    MeshLods m;
    m.lods.push_back(lod);
    m.sphereCenter  = c;
    m.sphereRadius  = half.norm();
    m.farCompensate = compensate;
    return m;
}

StaticInstance instance(const vec3& position, MeshId mesh, uint16_t flags)
{
    StaticInstance s;
    s.setPosition(position);
    s.setRotation(quat::Identity());
    s.scale = 1;
    s.mesh  = mesh;
    s.flags = flags;
    return s;
}

uint16_t farFlags(int lambda)
{
    return uint16_t(kFarManagedFlag | lambda);
}

int coveredPixels(const TemplatedImage<ucvec4>& img, int x0 = 0, int x1 = -1)
{
    if (x1 < 0) x1 = img.w;
    int n = 0;
    for (int y = 0; y < img.h; ++y)
        for (int x = x0; x < x1; ++x) n += img(y, x)(0) > 128 ? 1 : 0;
    return n;
}

// The rows with a covered pixel
int coveredRows(const TemplatedImage<ucvec4>& img)
{
    int top = img.h, bottom = -1;
    for (int y = 0; y < img.h; ++y)
        for (int x = 0; x < img.w; ++x)
            if (img(y, x)(0) > 128)
            {
                top    = std::min(top, y);
                bottom = std::max(bottom, y);
            }
    return bottom < top ? 0 : bottom - top + 1;
}

class FarRender : public RenderSceneTest
{
   protected:
    bool Shadows() const override { return shadows; }
    void SetUp() override
    {
        RenderSceneTest::SetUp();
        if (!scene || IsSkipped()) return;
        // Emissive white on black: a covered pixel is 255 (clay mode)
        MaterialData m;
        m.baseColor = vec4(0, 0, 0, 1);
        m.emissive  = vec3(1, 1, 1);
        scene->addMaterial(1, "far_marker", m);
        scene->addMesh(1, "far_box", boxMesh(vec3(1, 1, 1), false), 1);
        // Thin boards (their projected height does not depend on their depth)
        scene->addMesh(2, "far_compensated", boxMesh(vec3(6, 6, 0.2f), true), 1);
        scene->addMesh(3, "far_plain", boxMesh(vec3(6, 6, 0.2f), false), 1);
        SetCamera(0, Vec3(0, 1, 0), Quat::Identity(), 1.0);
    }
    FarRenderParameters Far(float d0, float view = 1000)
    {
        FarRenderParameters p;
        p.fullDistance         = d0;
        p.viewDistance         = view;
        p.minPixels            = 0;
        p.compensationStrength = 0;
        return p;
    }
    RenderStatistics Stats()
    {
        Capture(2);
        return scene->statistics();
    }
    bool shadows = false;
};

// The CPU rule of a far-managed instance at the origin distance d: drawn below its limit, faded in the last band
struct FarRule
{
    float d0 = 50, ratio = 2, view = 600, band = 0.15f;
    float limit(int lambda) const
    {
        if (lambda >= 14) return view;
        return std::min(d0 * std::pow(ratio, float(lambda)), view);
    }
};
}  // namespace

// Per λ and distance the drawn far instances and those in the fade band equal the CPU rule (instances away from the
// band edges by 1 %; every instance inside the frustum)
TEST_F(FarRender, FadeAndCullMatchCpuReference)
{
    FarRule rule;
    FarRenderParameters p = Far(rule.d0, rule.view);
    p.levelRatio          = rule.ratio;
    p.fadeBand            = rule.band;
    scene->setFarParameters(p);
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(3, 700), side(-0.25f, 0.25f);
    const int levels[] = {0, 1, 2, 3, 14, 15};
    std::vector<StaticInstance> v;
    int drawn = 0, faded = 0, plain = 0;
    while (v.size() < 300)
    {
        const int lambda = levels[v.size() % 6];
        const float d    = dist(rng);
        const float l    = rule.limit(lambda);
        if (std::abs(d - l) < 0.01f * l || std::abs(d - l * (1 - rule.band)) < 0.01f * l) continue;
        // Along -z inside the frustum (the origin at the camera's height)
        const float x = side(rng) * d * 0.5f;
        const vec3 at(x, 1, -std::sqrt(d * d - x * x));
        const float actual = (at - vec3(0, 1, 0)).norm();
        if (std::abs(actual - l) < 0.01f * l || std::abs(actual - l * (1 - rule.band)) < 0.01f * l) continue;
        v.push_back(instance(at, 1, farFlags(lambda)));
        if (actual < l)
        {
            drawn++;
            if (actual > l * (1 - rule.band)) faded++;
        }
    }
    // Unflagged instances are drawn regardless of the far rules
    for (int i = 0; i < 20; ++i)
    {
        v.push_back(instance(vec3(0, 1, -800 - 10.0f * i), 1, 0));
        plain++;
    }
    AddSet(v);
    const RenderStatistics s = Stats();
    EXPECT_EQ(int(s.farInstances), drawn);
    EXPECT_EQ(int(s.farFaded), faded);
    EXPECT_EQ(int(s.instancesPerLod[0]), drawn + plain);
    EXPECT_GT(drawn, 50);
    EXPECT_GT(faded, 5);
    EXPECT_LT(drawn, 280);
}

// A compensated box at 4 D0 is drawn 2x larger (γ 0.5, maxScale 2: its projected height); a box whose unscaled sphere
// lies outside the left frustum plane, but whose enlarged box reaches into it, stays drawn (the enlarged radius in the
// CPU set bounds and the count pass); an unflagged or uncompensated mesh and static parts (λ 15) are never scaled
TEST_F(FarRender, CompensationScalesInstanceAndBounds)
{
    SetCamera(0, Vec3(0, 6, 0), Quat::Identity(), 1.0);
    FarRenderParameters p = Far(10);
    // γ = strength * -log_2(0.85) / 2 = 0.5: (40 / 10)^0.5 = 2
    p.compensationStrength    = 0.5f / (-std::log(0.85f) / std::log(2.0f) * 0.5f);
    p.compensationMax         = 2;
    const InstanceSetHandle h = AddSet({instance(vec3(0, 0, -40), 2, farFlags(14))});
    scene->setFarParameters(Far(10));
    const int plainRows = coveredRows(Capture(2));
    scene->setFarParameters(p);
    const int scaledRows = coveredRows(Capture(2));
    EXPECT_NEAR(double(scaledRows) / double(plainRows), 2.0, 0.15) << plainRows << " -> " << scaledRows;
    // Never scaled: static parts (λ 15) of a compensated mesh, an uncompensated mesh, an unflagged instance
    for (const StaticInstance& si : {instance(vec3(0, 0, -40), 2, farFlags(15)),
                                     instance(vec3(0, 0, -40), 3, farFlags(14)), instance(vec3(0, 0, -40), 2, 0)})
    {
        scene->updateInstances(h, 0, {si});
        EXPECT_EQ(coveredRows(Capture(2)), plainRows);
    }
    scene->removeInstanceSet(h);
    sets.clear();

    // The left frustum plane at the camera (camera-relative, inward): a wide board's sphere centre 7.5 m outside (the
    // unscaled sphere's radius is 6.3; its half width 6, enlarged 12, reaches 9.3 m along the plane's normal)
    scene->addMesh(5, "far_wide", boxMesh(vec3(6, 2, 0.2f), true), 1);
    const double tanX = std::tan(0.5) * double(width) / double(height);
    const Vec3 inward = Vec3(1, 0, -tanX).normalized();
    const Vec3 onPlane(-40 * tanX, 0, -40);
    const Vec3 centre = onPlane - inward * 7.5;
    AddSet({instance(vec3(float(centre(0)), 0, float(centre(2))), 5, farFlags(14))});
    scene->setFarParameters(Far(10));
    EXPECT_EQ(coveredPixels(Capture(2)), 0) << "the unscaled box is outside";
    EXPECT_EQ(scene->statistics().farInstances, 0u);
    scene->setFarParameters(p);
    EXPECT_GT(coveredPixels(Capture(2), 0, width / 4), 0) << "the enlarged box reaches into the frustum";
    EXPECT_EQ(scene->statistics().farInstances, 1u);
}

// Below minPixels of projected diameter a far-managed instance is culled (the main camera's pixel scale)
TEST_F(FarRender, MinPixelsCull)
{
    FarRenderParameters p = Far(10);
    p.minPixels           = 4;
    scene->setFarParameters(p);
    // pixels per radian 64 / (2 tan(0.5)) = 58.6; the box's sphere radius 1.73: 4 px at about 50.7 m
    AddSet({instance(vec3(0, 1, -30), 1, farFlags(14)), instance(vec3(2, 1, -80), 1, farFlags(14)),
            instance(vec3(-2, 1, -80), 1, 0)});
    const RenderStatistics s = Stats();
    EXPECT_EQ(s.farInstances, 1u);
    EXPECT_EQ(s.farFaded, 1u) << "6.8 px: in the band minPixels .. 2 minPixels";
    EXPECT_EQ(s.instancesPerLod[0], 2u) << "the unflagged far box is drawn";
    p.minPixels = 0;
    scene->setFarParameters(p);
    EXPECT_EQ(Stats().farInstances, 2u);
}

// Flags 0: the image is bit-identical with and without far parameters (every existing golden unchanged)
TEST_F(FarRender, FlagsZeroUnchanged)
{
    std::vector<StaticInstance> v;
    for (int i = 0; i < 12; ++i) v.push_back(instance(vec3(float(i % 4) * 3 - 4.5f, 0, -8.0f - 4.0f * float(i)), 1, 0));
    v.push_back(instance(vec3(-6, 0, -40), 2, 0));
    AddSet(v);
    GoldenMode();
    const TemplatedImage<ucvec4> before = Capture(2);
    FarRenderParameters p               = Far(5, 20);
    p.minPixels                         = 30;
    p.compensationStrength              = 3;
    scene->setFarParameters(p);
    const TemplatedImage<ucvec4> after = Capture(2);
    ASSERT_EQ(before.w, after.w);
    int differ = 0;
    for (int y = 0; y < before.h; ++y)
        for (int x = 0; x < before.w; ++x) differ += before(y, x) != after(y, x) ? 1 : 0;
    EXPECT_EQ(differ, 0);
    EXPECT_GT(coveredPixels(after), 100);
    EXPECT_EQ(scene->statistics().farInstances, 0u);
}

// λ 14 (the top level) is drawn up to the view distance, whatever V(λ) is
TEST_F(FarRender, TopLevelToViewDistance)
{
    AddSet({instance(vec3(0, 1, -500), 2, farFlags(14)), instance(vec3(0, 1, -500), 2, farFlags(3))});
    scene->setFarParameters(Far(10, 600));
    EXPECT_EQ(Stats().farInstances, 1u) << "λ 14 within the view distance; λ 3 beyond V(3) = 80";
    scene->setFarParameters(Far(10, 400));
    EXPECT_EQ(Stats().farInstances, 0u);
    scene->setFarParameters(Far(100, 600));
    EXPECT_EQ(Stats().farInstances, 2u) << "V(3) = 800";
}

namespace
{
class FarShadows : public FarRender
{
   protected:
    FarShadows() { shadows = true; }
};
}  // namespace

// A cascade caster fades with the main camera's distance: beyond its V(λ) it leaves the cascades with the main view
TEST_F(FarShadows, ShadowCastersFadeWithTheMainCamera)
{
    // A floor under the camera (unflagged) and a far-managed caster 20 m away
    scene->addMesh(4, "far_floor", boxMesh(vec3(60, 0.1f, 60), false), 1);
    AddSet({instance(vec3(0, -0.2f, -20), 4, 0), instance(vec3(0, 0, -20), 1, farFlags(0))});
    SetCamera(0, Vec3(0, 8, 0), Quat::Identity(), 1.0);
    GoldenMode();
    auto cascadeCasters = [&]()
    {
        const RenderStatistics s = Stats();
        uint32_t n               = 0;
        for (uint32_t c : s.cascadeInstances) n += c;
        return n;
    };
    scene->setFarParameters(Far(100));
    const uint32_t within = cascadeCasters();
    scene->setFarParameters(Far(10));
    const uint32_t beyond = cascadeCasters();
    EXPECT_GT(within, beyond) << "the caster beyond V(0) = 10 m of the main camera is not in the cascades";
    EXPECT_GT(beyond, 0u) << "the floor still casts";
}
