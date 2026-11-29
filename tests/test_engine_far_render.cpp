/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// Far content with impostors through the real render path (S27c of docs/stages/S27_far_content.plan.md; §10.4,
// §17.6): the far test world (far_test_setup.h) through a VulkanRenderSink on a RenderScene with impostor meshes
// (the golden far_forest: far nodes as impostors with their shadows), and the sink's impostor files (read on its pool,
// stale and missing files baked at run time). Test speed (about 1.4 s on lavapipe; the golden 1.25 s: the far nodes'
// builds about 0.3 s, the first frame with the pipelines, the impostor bakes and the environment 0.4 s, a 512 x 512
// frame of about 25 k impostors with the terrain and the cascades 0.27 s): the golden's camera sees 2.5 km of the 8 km
// world (only the far nodes within the view distance are built: about 100 chunks of the test generator v3, whose
// density is about 5x flight's), the far bases shared by the process (sharedFarCache), the cascades to 800 m (the
// impostor casters of 1500 m doubled the frame), one frame after the first (golden mode); the impostors baked at run
// time in the first frame (no committed test assets).

#include "saiga/engine/core/Log.h"
#include "saiga/engine/sync/VulkanRenderSink.h"
#include "saiga/engine/terrain/TerrainSystem.h"
#include "saiga/vulkan/scene/ImpostorFile.h"

#include "gtest/gtest.h"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>

#include "far_test_setup.h"
#include "golden_image.h"
#include "render_scene_test_context.h"
#include "terrain_test_hooks.h"

using namespace Saiga;
using namespace Saiga::Engine;

namespace
{
const bool g_noEcho  = (setLogEcho(false), true);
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

using Vulkan::MeshLod;
using Vulkan::MeshLods;
using Vulkan::MeshVertex;

void addBox(MeshLod& lod, const vec3& centre, const vec3& half, const ucvec4& color)
{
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
        for (const vec3& c : f.second)
        {
            MeshVertex v;
            v.position = centre + c.cwiseProduct(half);
            v.normal   = Vulkan::packNormalOct(f.first);
            v.color    = Vulkan::packColor(color);
            lod.vertices.push_back(v);
        }
        for (uint32_t i : {0u, 1u, 2u, 0u, 2u, 3u}) lod.indices.push_back(base + i);
    }
}

void addCone(MeshLod& lod, const vec3& base, float r, float h, const ucvec4& color)
{
    const int segments = 10;
    const float slope  = r / h;
    for (int k = 0; k < segments; ++k)
    {
        const float a0 = float(2 * kPi * k / segments), a1 = float(2 * kPi * (k + 1) / segments);
        const uint32_t b = uint32_t(lod.vertices.size());
        for (float a : {a0, a1, 0.5f * (a0 + a1)})
        {
            MeshVertex v;
            const bool tip = a != a0 && a != a1;
            v.position     = tip ? vec3(base + vec3(0, h, 0)) : vec3(base + vec3(r * std::cos(a), 0, r * std::sin(a)));
            v.normal       = Vulkan::packNormalOct(vec3(std::cos(a), slope, std::sin(a)).normalized());
            v.color        = Vulkan::packColor(color);
            lod.vertices.push_back(v);
        }
        for (uint32_t i : {b, b + 2, b + 1}) lod.indices.push_back(i);
    }
}

// A tree of the height h (trunk and two cones), one LOD up to lodEnd, the octahedral impostor beyond
std::shared_ptr<const MeshLods> farTree(float h, const ucvec4& leaves, float lodEnd)
{
    auto m = std::make_shared<MeshLods>();
    MeshLod lod;
    lod.endDistance = lodEnd;
    addBox(lod, vec3(0, 0.2f * h, 0), vec3(0.04f * h, 0.2f * h, 0.04f * h), ucvec4(100, 72, 46, 255));
    addCone(lod, vec3(0, 0.25f * h, 0), 0.3f * h, 0.5f * h, leaves);
    addCone(lod, vec3(0, 0.5f * h, 0), 0.22f * h, 0.5f * h, leaves);
    m->lods.push_back(lod);
    m->sphereCenter  = vec3(0, 0.5f * h, 0);
    m->sphereRadius  = 0.52f * h;
    m->farCompensate = true;
    m->impostor      = Vulkan::octahedralImpostor();
    return m;
}
std::shared_ptr<const MeshLods> farBox(const vec3& half, const ucvec4& color, float lodEnd,
                                       const Vulkan::ImpostorOptions& impostor)
{
    auto m = std::make_shared<MeshLods>();
    MeshLod lod;
    lod.endDistance = lodEnd;
    addBox(lod, vec3(0, half(1), 0), half, color);
    m->lods.push_back(lod);
    m->sphereCenter = vec3(0, half(1), 0);
    m->sphereRadius = half.norm() * 1.02f;
    m->impostor     = impostor;
    return m;
}

// The content test generator's meshes (test/tree_a, tree_b, rock, pillar, chest) with impostors: the trees and the
// rock octahedral, the pillar a billboard (rotationally symmetric), the chest none (a static part: culled beyond 150 m)
void farRenderAssets(World& w)
{
    static const auto treeA = farTree(7, ucvec4(46, 112, 50, 255), 120);
    static const auto treeB = farTree(10, ucvec4(34, 92, 40, 255), 120);
    static const auto rock =
        farBox(vec3(0.8f, 0.4f, 0.6f), ucvec4(120, 118, 112, 255), 80, Vulkan::octahedralImpostor());
    static const auto pillar =
        farBox(vec3(0.5f, 2.0f, 0.5f), ucvec4(188, 170, 164, 255), 120, Vulkan::billboardImpostor());
    static const auto chest = farBox(vec3(0.6f, 0.4f, 0.4f), ucvec4(141, 110, 99, 255), 150, Vulkan::ImpostorOptions());
    const Vulkan::MaterialId m = w.registerMaterial("test/content_flat", Vulkan::MaterialData());
    w.registerMesh("test/tree_a", treeA, m);
    w.registerMesh("test/tree_b", treeB, m);
    w.registerMesh("test/rock", rock, m);
    w.registerMesh("test/pillar", pillar, m);
    w.registerMesh("test/chest", chest, m);
}

// RenderSceneTest with the far test world on a VulkanRenderSink (constructed after the scene, destroyed before it)
class FarRenderTest : public RenderSceneTest
{
   protected:
    void MakeWorld(const WorldSetup& setup)
    {
        DestroyWorld();
        world = std::make_unique<World>(setup);
        sink  = std::make_unique<VulkanRenderSink>(*scene);
        world->setRenderSink(sink.get());
        ContentRenderSettings c;
        c.centres = ContentCentres::View;
        world->setContentRenderSettings(c);
    }
    void DestroyWorld()
    {
        if (world) world->setRenderSink(nullptr);
        sink.reset();
        world.reset();
    }
    void Destroy() override
    {
        DestroyWorld();
        RenderSceneTest::Destroy();
    }
    std::unique_ptr<World> world;
    std::unique_ptr<VulkanRenderSink> sink;
};
class FarGolden : public FarRenderTest
{
};
class ImpostorFiles : public FarRenderTest
{
};
}  // namespace

// The golden far_forest (§17.6; golden mode: the cascades at 1024 to 800 m, the horizon map; ACES at a fixed EV100,
// noon): the far test world from 400 m above its corner, looking across it: the far nodes of levels 0..4 (D0 150 m, the
// view distance 2.5 km) drawn as octahedral impostors (the trees, the rocks) and billboards (the site pillars) beyond
// their last LOD, with their shadows in the far cascades; the impostors are drawn and cast (statistics)
TEST_F(FarGolden, Forest)
{
    Vulkan::RenderSceneParameters p = goldenSceneParameters();
    p.impostorBakesPerFrame         = 8;
    p.lighting.shadowDistance       = 800;
    Create(512, 512, 4, p);
    WorldSetup setup   = FarTest::farTestSetup(3, 4, 150);
    setup.renderAssets = farRenderAssets;
    MakeWorld(setup);
    FarContentSettings f = world->farContent().settings();
    f.fullDistance       = 150;
    f.viewDistance       = 2500;
    world->setFarContentSettings(f);
    Vulkan::EnvironmentState noon;
    noon.ev100          = 14;
    noon.exposureSource = Vulkan::ExposureSource::Fixed;
    noon.cloudiness     = 0.2f;
    scene->setEnvironment(noon);
    scene->setToneMap(Vulkan::ToneMap::Aces);

    const Vec3 ground(400, 0, 400);
    const Vec3 eye(ground(0), world->terrainHeight(0, ground(0), ground(2)) + 400, ground(2));
    const Vec3 target(2200, world->terrainHeight(0, 2200, 2200), 2200);
    ASSERT_TRUE(world->terrain().completeView(0, eye));
    SetCamera(0, eye, lookRotation(target - eye), 50 * kPi / 180);
    // The first frame bakes the impostors (before its recording) and draws them; golden mode: one frame after it
    if (TerrainTestHooks::renderUntilUploaded(*scene, 256) == 0) RenderFrame();
    const Vulkan::ImpostorStatistics& is = scene->impostorStatistics();
    EXPECT_EQ(is.meshes, 4u);
    EXPECT_EQ(is.ready, 4u) << "baked at run time";
    const auto img                    = Capture(1);
    const Vulkan::RenderStatistics st = scene->statistics();
    EXPECT_GT(st.instancesPerLod[Vulkan::kImpostorLod], 1000u);
    EXPECT_GT(st.farInstances, 1000u);
    uint32_t cascades = 0;
    for (uint32_t c : st.cascadeInstances) cascades += c;
    EXPECT_GT(cascades, 100u) << "the impostors cast";
    std::cout << "far_forest: " << st.instancesPerLod[Vulkan::kImpostorLod] << " impostors, " << st.farInstances
              << " far instances, " << cascades << " cascade casters, far nodes "
              << world->farContent().installedNodes().size() << std::endl;
    compareGolden(img, "far_forest", deviceName());
}

// The sink's impostor files (H14): a mesh registered with its baked file in the directory takes the file (no run-time
// bake); a file of another source hash (stale) and a missing one are baked at run time; strict mode lists them as
// errors (the benchmark's refusal)
TEST_F(ImpostorFiles, SinkReadsImpostorFiles)
{
    Create(64, 48, 1);
    namespace fs = std::filesystem;
    const fs::path dir =
        fs::temp_directory_path() /
        ("saiga_impostor_files_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(dir);
    scene->addMaterial(1, "flat", Vulkan::MaterialData());
    // A bake of the tree (the files' content: the same geometry, layout and material as the registered meshes)
    scene->addMesh(1, "files/a", *farTree(7, ucvec4(40, 120, 40, 255), 50), 1);
    Vulkan::ImpostorAtlasData data;
    std::string error;
    ASSERT_TRUE(scene->bakeImpostor(1, data, error)) << error;
    scene->setImpostor(1, data);
    // The source hash of "files/b" (its generating inputs), written as --bake-impostors does: b's file is b's, c's file
    // is b's too (stale for c), d has none
    Vulkan::ImpostorSourceInputs in;
    in.meshName = "files/b";
    ASSERT_TRUE(Vulkan::impostorLayout(Vulkan::octahedralImpostor(), 512, in.layout, error)) << error;
    data.sourceHash = Vulkan::impostorSourceHash(in);
    std::vector<uint8_t> bytes;
    Vulkan::encodeImpostorFile(data, bytes);
    for (const char* name : {"files/b", "files/c"})
    {
        std::ofstream out(dir / Vulkan::impostorFileName(name, Vulkan::ImpostorKind::Octahedral), std::ios::binary);
        out.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
    }
    const uint64_t bakesBefore = scene->impostorStatistics().bakes;
    {
        VulkanRenderSink fileSink(*scene);
        fileSink.setImpostorLoading(dir.string(), true);
        for (const char* name : {"files/b", "files/c", "files/d"})
            fileSink.registerMesh(Vulkan::MeshId(2 + (name[6] - 'b')), name, farTree(7, ucvec4(40, 120, 40, 255), 50),
                                  1);
        EXPECT_EQ(scene->impostorStatistics().deferred, 3u) << "no run-time bake while the files are read";
        fileSink.finishImpostorLoads();
        const ImpostorLoadStats& ls = fileSink.impostorLoads();
        EXPECT_EQ(ls.requested, 3u);
        EXPECT_EQ(ls.loaded, 1u);
        EXPECT_EQ(ls.stale, 1u);
        EXPECT_EQ(ls.missing, 1u);
        EXPECT_EQ(ls.pending, 0u);
        EXPECT_EQ(fileSink.impostorErrors().size(), 2u);
        EXPECT_TRUE(scene->impostorReady(2)) << "b from its file";
        EXPECT_EQ(scene->impostorStatistics().deferred, 0u);
    }
    // The scene bakes the stale and the missing one at run time
    SetCamera(0, Vec3(0, 0, 0), Quat::Identity(), 1.0);
    for (int i = 0; i < 2; ++i) RenderFrame();
    const Vulkan::ImpostorStatistics& is = scene->impostorStatistics();
    EXPECT_EQ(is.ready, 4u);
    EXPECT_EQ(is.bakes - bakesBefore, 2u) << "only the stale and the missing file are baked";
    scene->waitIdle();
    fs::remove_all(dir);
}
