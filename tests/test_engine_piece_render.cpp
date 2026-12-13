/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The piece render path (docs/engine_design.md §10.1, §12.5; S30a): a World with a VulkanRenderSink over a RenderScene
// (RenderSceneTest). The golden pieces_wall (clay, 128 x 96: a wall of blocks and slabs on a floor of slabs with one
// removed block, the View centres) and the torch lights of a piece light list in RenderScene::localLights (counts and
// chunk-relative positions right after addLights; no frame).

#include "saiga/engine/pieces/PieceRenderSystem.h"
#include "saiga/engine/sync/VulkanRenderSink.h"
#include "saiga/engine/terrain/TerrainSystem.h"
#include "saiga/engine/world/World.h"
#include "saiga/vulkan/scene/LocalLights.h"

#include "gtest/gtest.h"

#include <cmath>
#include <memory>

#include "golden_image.h"
#include "piece_test_setup.h"
#include "render_scene_test_context.h"
#include "terrain_test_hooks.h"

using namespace Saiga;
using namespace Saiga::Engine;
using namespace PieceTest;

namespace
{
// The camera rotation looking along the direction (y up)
Quat lookRotation(const Vec3& forward)
{
    const Vec3 f = forward.normalized();
    const Vec3 r = f.cross(Vec3(0, 1, 0)).normalized();
    const Vec3 u = r.cross(f);
    Mat3 m;
    for (int i = 0; i < 3; ++i)
    {
        m(i, 0) = r(i);
        m(i, 1) = u(i);
        m(i, 2) = -f(i);
    }
    return Quat(m).normalized();
}
}  // namespace

// A World of the piece setup whose sink is a VulkanRenderSink on the scene (constructed after the scene, destroyed
// before it), with the View centres
class PieceRenderTest : public RenderSceneTest
{
   protected:
    // Not about shadows outside the golden (the golden's golden mode keeps them)
    bool Shadows() const override { return false; }
    void MakeWorld()
    {
        DestroyWorld();
        world = std::make_unique<World>(pieceTestSetup());
        sink  = std::make_unique<VulkanRenderSink>(*scene);
        world->setRenderSink(sink.get());
        ContentRenderSettings view;
        view.centres = ContentCentres::View;
        world->setContentRenderSettings(view);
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

// The golden pieces_wall: a floor of 6 x 4 slabs, on it a 5 x 2 wall of blocks with slabs on top and one removed block
// (the hole shows the floor behind); the View centres build the chunk's piece set
TEST_F(PieceRenderTest, PiecesWallGolden)
{
    Create(128, 96, 4, goldenSceneParameters());
    MakeWorld();
    const Vec3 o(40, 0, 40);
    for (int z = 0; z < 6; ++z)
        for (int x = 0; x < 4; ++x)
            world->placePiece(0, kSlab, o + Vec3(-3 + 2 * x, 0, -2 + double(z)), Quat::Identity(), 1);
    PieceKey hole;
    for (int y = 0; y < 2; ++y)
        for (int x = 0; x < 5; ++x)
        {
            const PieceKey k =
                world->placePiece(0, kBlock, o + Vec3(-2 + double(x), 0.1 + double(y), 1.5), Quat::Identity(), 1);
            if (x == 2 && y == 0) hole = k;
        }
    for (int x = 0; x < 3; ++x)
        world->placePiece(0, kSlab, o + Vec3(-2 + 2 * double(x), 2.1, 1.5), PieceTest::yawDeg(15.0 * x), 1);
    world->removePiece(hole);
    const Vec3 eye    = o + Vec3(-3, 3.5, -5);
    const Quat rot    = lookRotation(o + Vec3(0, 1, 1.5) - eye);
    const double fovy = 60.0 * TerrainTestHooks::kPi / 180;
    world->terrain().updateView(0, eye);
    const PieceRenderSystem::ChunkEntry* e = world->pieceRender().setOf(world->chunkAt(0, o.x(), o.z()));
    ASSERT_TRUE(e && e->live);
    EXPECT_EQ(e->instances, 24u + 9u + 3u);
    SetCamera(0, eye, rot, fovy);
    TerrainTestHooks::renderUntilUploaded(*scene, 64);
    const auto img = Capture(3);
    compareGolden(img, "pieces_wall", deviceName());
}

// The torch lights of a chunk's piece light list reach the scene's light table at once (chunk relative, the type's
// offset applied); a switched-off torch leaves the list, the list goes with the last lit torch
TEST_F(PieceRenderTest, TorchLightsInTheScene)
{
    MakeWorld();
    world->placePiece(0, kTorch, Vec3(10, 0, 20), Quat::Identity(), 1);
    const PieceKey b = world->placePiece(0, kTorch, Vec3(300, 2, 20), Quat::Identity(), 1);
    world->placePiece(0, kTorch, Vec3(12, 0, 20), Quat::Identity(), 1);
    world->terrain().updateView(0, Vec3(150, 5, 20));
    const Vulkan::LocalLights& lights = scene->localLights();
    EXPECT_EQ(lights.size(), 3u);
    EXPECT_EQ(lights.listCount(), 2u);
    bool found = false;
    for (const Vulkan::LocalLights::Light& l : lights.lights())
        if (l.chunk == chunkAt(0, 1, 0))
        {
            found = true;
            EXPECT_NEAR(l.data.position(0), 44.0f, 1e-4f);
            EXPECT_NEAR(l.data.position(1), 3.1f, 1e-4f);
            EXPECT_NEAR(l.data.position(2), 20.0f, 1e-4f);
            EXPECT_NEAR(l.worldPosition().x(), 300.0, 1e-4);
        }
    EXPECT_TRUE(found);
    world->setPieceLight(b, false);
    EXPECT_EQ(lights.size(), 2u);
    EXPECT_EQ(lights.listCount(), 1u);
}
