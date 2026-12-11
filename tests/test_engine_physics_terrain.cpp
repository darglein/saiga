/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The terrain colliders (docs/engine_design.md §11, §12.2; S28a P11-P13): one height field per chunk with the surface
// rule's diagonal, its accuracy, the synchronous patches of terrain edits (corner, border, beyond the margin,
// repeated), on clients too, the resets of loads / Resync / replaceGeneration, the residency part of streaming worlds,
// the collision sets of worlds without streaming and the floor plane of terrain-less spaces. 2 m hook worlds of 16
// chunks (terrain_test_hooks.h) and one 1 m world: small chunks keep the builds cheap.

#include "saiga/engine/components/Player.h"
#include "saiga/engine/core/StreamingPool.h"
#include "saiga/engine/net/LoopbackTransport.h"
#include "saiga/engine/physics/PhysicsWorld.h"
#include "saiga/engine/streaming/ChunkResidency.h"
#include "saiga/engine/terrain/TerrainBrush.h"
#include "saiga/engine/terrain/TerrainEditStore.h"
#include "saiga/engine/terrain/TerrainSystem.h"
#include "saiga/engine/world/World.h"

#include "gtest/gtest.h"

#include <cmath>
#include <functional>
#include <memory>
#include <vector>

#include "physics_test_setup.h"
#include "terrain_test_hooks.h"
#include "world_net_test_setup.h"

using namespace Saiga;
using namespace Saiga::Engine;
using namespace PhysicsTest;
using namespace TerrainTestHooks;

namespace
{
// A saddle in every cell at 2 m: the samples alternate 0 / 1 m (a checkerboard), so the two diagonals of a cell give
// surfaces 1 m apart
int32_t checkerHook(uint64_t, int64_t x, int64_t z)
{
    return int32_t((((x >> 1) + (z >> 1)) & 1) * 1024);
}

WorldSetup hookSetup(TerrainHeightHook hook, int spacing = 2, int32_t chunks = 16)
{
    WorldSetup s = flatPhysicsSetup();
    s.config.spaceTemplates.clear();
    s.config.spaceTemplates.push_back(testSpaceTemplate(chunks, spacing, hook));
    s.generators = registerTestHookGenerators;
    return s;
}

// The quantization bound of P11 for a chunk whose heights span range metres: the block's range at 16 bits, the
// shape's 16-bit step over the range with the margins, plus float error
double quantizationBound(double range, double margin = 64)
{
    return range / 65535.0 + (range + 2 * margin) / 65534.0 + 1e-4;
}

// The ray's height at (x, z) (from 50 m above the surface: below the marker bodies); NaN without a terrain hit
double colliderHeight(const World& w, double x, double z, SpaceId space = 0)
{
    RayHit hit;
    const double h = w.terrainHeight(space, x, z);
    if (!w.physics().raycast(space, Vec3(x, h + 50, z), Vec3(x, h - 50, z), hit)) return std::nan("");
    if (hit.kind != HitKind::Terrain && hit.kind != HitKind::Floor) return std::nan("");
    return hit.point.y();
}

// A kinematic marker body: a collision-set centre (worlds without streaming build the colliders around it)
Entity marker(World& w, double x, double z, SpaceId space = 0)
{
    return spawnBox(w, Vec3(x, w.terrainHeight(space, x, z) + 100, z), Vec3(0.5, 0.5, 0.5), MotionType::Kinematic, 1,
                    space);
}

TerrainBrush brush(TerrainBrush::Op op, double x, double z, double radius, double strength, double y = 0)
{
    TerrainBrush b;
    b.op       = op;
    b.center   = Vec3(x, y, z);
    b.radius   = radius;
    b.strength = strength;
    return b;
}

// The worst difference of the collider from terrainHeight over a grid of points around (x, z) (skip: not within this
// distance of the centre, where a body lies)
double worstError(const World& w, double x, double z, double half, double step, double skip = -1)
{
    double worst = 0;
    for (double dz = -half; dz <= half; dz += step)
        for (double dx = -half; dx <= half; dx += step)
        {
            if (std::abs(dx) < skip && std::abs(dz) < skip) continue;
            const double c = colliderHeight(w, x + dx, z + dz);
            if (std::isnan(c)) return 1e9;
            worst = std::max(worst, std::abs(c - w.terrainHeight(0, x + dx, z + dz)));
        }
    return worst;
}
}  // namespace

// P17: Jolt splits a height-field cell along (x, z)-(x+1, z+1), the diagonal of the terrain surface rule (§12.2): on
// saddle cells, points on both sides of the diagonal match terrainHeight
TEST(PhysicsTerrain, DiagonalMatchesSurfaceRule)
{
    World w(hookSetup(checkerHook));
    w.setStreamingSynchronous(true);
    marker(w, 1000, 1000);
    w.step();
    ASSERT_TRUE(w.physics().colliderBuilt(w.chunkAt(0, 1000, 1000)));
    const double bound = quantizationBound(1.0);
    int checked        = 0;
    for (int cell = 0; cell < 8; ++cell)
        for (const auto& f : std::vector<std::pair<double, double>>{{0.75, 0.25}, {0.25, 0.75}, {0.9, 0.6}, {0.4, 0.1}})
        {
            const double x = 992 + 2 * cell + 2 * f.first, z = 1000 + 2 * f.second;
            const double expected = w.terrainHeight(0, x, z);
            EXPECT_NEAR(colliderHeight(w, x, z), expected, bound) << "x " << x << " z " << z;
            checked++;
        }
    // The other diagonal ((x+1, z)-(x, z+1)) would give 1 m at (0.75, 0.25) of a saddle cell, the surface rule 0.5 m
    EXPECT_NEAR(w.terrainHeight(0, 992 + 1.5, 1000 + 0.5), 0.5, 1e-9);
    EXPECT_NEAR(colliderHeight(w, 992 + 1.5, 1000 + 0.5), 0.5, bound);
    EXPECT_EQ(checked, 32);
}

// 1000 seeded points (cell interiors, diagonals, chunk borders) of a steep terrain at 2 m and of a 1 m chunk: the
// collider equals terrainHeight within P11's bound
TEST(PhysicsTerrain, AccuracyWithinQuantization)
{
    for (int spacing : {2, 1})
    {
        World w(hookSetup(highFrequencyHook, spacing));
        w.setStreamingSynchronous(true);
        // The chunks (3..4, 3..4): their shared borders at 1024 m
        marker(w, 1024, 1024);
        w.step();
        const double bound = quantizationBound(6.0);
        Rng rng(7);
        double worst = 0;
        for (int i = 0; i < (spacing == 2 ? 600 : 400); ++i)
        {
            double x = 900 + rng.uniform() * 240, z = 900 + rng.uniform() * 240;
            if (i % 5 == 1)
                z = std::floor(z / spacing) * spacing + (x - std::floor(x / spacing) * spacing);  // diagonal
            if (i % 5 == 2) x = 1024;                                                             // border
            if (i % 5 == 3) z = 1024;
            const double c = colliderHeight(w, x, z);
            ASSERT_FALSE(std::isnan(c)) << x << " " << z;
            worst = std::max(worst, std::abs(c - w.terrainHeight(0, x, z)));
        }
        EXPECT_LE(worst, bound) << "spacing " << spacing;
    }
}

// P17: an edit on a chunk corner patches the four chunks (the shared border samples in each) and rebuilds none; a box
// resting on the corner wakes and settles into the crater
TEST(PhysicsTerrain, CornerEditPatchesWithoutRebuild)
{
    World w(hookSetup(periodic4096Hook));
    w.setStreamingSynchronous(true);
    const double c   = 2048;
    const Entity box = spawnBox(w, Vec3(c, w.terrainHeight(0, c, c) + 1, c));
    w.step(120);
    ASSERT_FALSE(w.physics().bodyActive(box));
    const double y0           = positionOf(w, box).y();
    const PhysicsStats before = w.physics().stats();
    w.editTerrain(0, brush(TerrainBrush::Subtract, c, c, 6, 3));
    EXPECT_EQ(w.physics().stats().patches - before.patches, 4u);
    EXPECT_EQ(w.physics().stats().rebuilds, before.rebuilds);
    // The four chunks around the corner (2 m grid points and cell interiors; not under the box)
    EXPECT_LE(worstError(w, c, c, 8, 0.7, 1.5), quantizationBound(60));
    EXPECT_TRUE(w.physics().bodyActive(box));
    w.step(150);
    // In the crater (on its walls or bottom), not through it
    EXPECT_LT(positionOf(w, box).y(), y0 - 1.5);
    EXPECT_GT(positionOf(w, box).y(), w.terrainHeight(0, c, c));
    EXPECT_LT(w.read<RigidBody>(box).linearVelocity.norm(), 0.1);
}

// An edit across a chunk border patches both chunks: the border samples agree
TEST(PhysicsTerrain, BorderSamplesPatched)
{
    World w(hookSetup(periodic4096Hook));
    w.setStreamingSynchronous(true);
    marker(w, 2048, 2100);
    w.step();
    const PhysicsStats before = w.physics().stats();
    w.editTerrain(0, brush(TerrainBrush::Add, 2048, 2100, 6, 2));
    EXPECT_EQ(w.physics().stats().patches - before.patches, 2u);
    for (double z = 2094; z <= 2106; z += 0.5)
    {
        EXPECT_NEAR(colliderHeight(w, 2048, z), w.terrainHeight(0, 2048, z), quantizationBound(60)) << z;
        EXPECT_NEAR(colliderHeight(w, 2047.9, z), w.terrainHeight(0, 2047.9, z), quantizationBound(60)) << z;
        EXPECT_NEAR(colliderHeight(w, 2048.1, z), w.terrainHeight(0, 2048.1, z), quantizationBound(60)) << z;
    }
}

// A value beyond the shape's height range (the edit margin exhausted) rebuilds the chunk's shape synchronously
TEST(PhysicsTerrain, EditBeyondMarginRebuilds)
{
    World w(hookSetup(periodic4096Hook));
    w.setStreamingSynchronous(true);
    const double x = 1920, z = 1920;  // the middle of chunk (7, 7)
    marker(w, x, z);
    w.step();
    const PhysicsStats before = w.physics().stats();
    w.editTerrain(0, brush(TerrainBrush::Subtract, x, z, 10, 50));
    EXPECT_EQ(w.physics().stats().rebuilds, before.rebuilds);
    w.editTerrain(0, brush(TerrainBrush::Subtract, x, z, 10, 50));
    EXPECT_EQ(w.physics().stats().rebuilds - before.rebuilds, 1u);
    EXPECT_LE(worstError(w, x, z, 12, 0.9), quantizationBound(160));
    // The rebuilt shape is patched again afterwards
    const uint64_t patches = w.physics().stats().patches;
    w.editTerrain(0, brush(TerrainBrush::Add, x, z, 4, 1));
    EXPECT_GT(w.physics().stats().patches, patches);
    EXPECT_LE(worstError(w, x, z, 12, 0.9), quantizationBound(160));
}

// 600 corner edits of the terraforming benchmark's schedule (its eight brushes orbiting one corner, at 2 m): Jolt's
// re-quantization of the ring around each patch does not drift at 16 bits (P11; 8 bits drifted to 18 cm)
namespace
{
// 600 edits of the terraforming benchmark's schedule around (2048, 2048); the worst collider error after them
double driftAfterEdits(int bitsPerSample, uint64_t& rebuilds, uint64_t& patches)
{
    WorldSetup setup                          = hookSetup(periodic4096Hook);
    setup.config.physics.terrainBitsPerSample = bitsPerSample;
    World w(setup);
    w.setStreamingSynchronous(true);
    const double c = 2048;
    marker(w, c, c);
    w.step();
    struct Spec
    {
        TerrainBrush::Op op;
        double radius;
    };
    const Spec specs[8] = {
        {TerrainBrush::Add, 4},  {TerrainBrush::Flatten, 12}, {TerrainBrush::Subtract, 8},  {TerrainBrush::Smooth, 16},
        {TerrainBrush::Add, 16}, {TerrainBrush::Flatten, 8},  {TerrainBrush::Subtract, 12}, {TerrainBrush::Smooth, 4},
    };
    const double target = w.terrainHeight(0, c, c);
    for (int e = 0; e < 600; ++e)
    {
        const int b = e % 8, j = b % 2, n = e / 8;
        const Spec s       = specs[b];
        const double orbit = 0.5 * s.radius;
        const double angle = j * 3.14159265358979323846 + double(n) / orbit;
        const bool step    = s.op == TerrainBrush::Add || s.op == TerrainBrush::Subtract;
        w.editTerrain(0, brush(s.op, c + orbit * std::cos(angle), c + orbit * std::sin(angle), s.radius,
                               step ? 0.25 : 0.5, target));
    }
    rebuilds = w.physics().stats().rebuilds;
    patches  = w.physics().stats().patches;
    return worstError(w, c, c, 20, 0.7);
}
}  // namespace

TEST(PhysicsTerrain, RepeatedEditsDoNotDrift)
{
    uint64_t rebuilds = 0, patches = 0;
    const double error = driftAfterEdits(16, rebuilds, patches);
    EXPECT_EQ(rebuilds, 0u);
    EXPECT_GE(patches, 600u);
    EXPECT_LE(error, quantizationBound(80));
}

// Regression: below 16 bits the patch reads the ring exactly (CodeRabbit: the read-back ring drifted with every
// re-quantization)
TEST(PhysicsTerrain, RepeatedEditsDoNotDriftAt8Bits)
{
    uint64_t rebuilds = 0, patches = 0;
    const double error = driftAfterEdits(8, rebuilds, patches);
    EXPECT_EQ(rebuilds, 0u);
    EXPECT_GE(patches, 600u);
    // Measured: 8 mm with the exact ring, 37 cm with the read-back ring
    EXPECT_LE(error, 0.05);
}

// A client's colliders follow the host's edits through its messages (P13: every peer patches), with and without
// streaming
TEST(PhysicsTerrain, ClientMessagePatches)
{
    using namespace WorldNetTest;
    // Without streaming: the client centres its collision set on its own player (S29b C13: no longer on every
    // replicated body)
    {
        WorldSetup s = hookSetup(periodic4096Hook);
        NetPeers net(s, 1);
        ASSERT_TRUE(net.stepUntil([&] { return net.allJoined(); }));
        const Entity own = net.host->createIn(0);
        net.host->get<Transform>(own).teleport(Vec3(2050, net.host->terrainHeight(0, 2050, 2048), 2048),
                                               Quat::Identity());
        Player owner;
        owner.peer = 1;
        net.host->add<Player>(own, owner);
        net.host->setOwner(own, 1);
        net.step(3);
        World& client = net.client();
        ASSERT_TRUE(client.physics().colliderBuilt(client.chunkAt(0, 2048, 2048)));
        const uint64_t patches = client.physics().stats().patches;
        net.host->editTerrain(0, brush(TerrainBrush::Subtract, 2052, 2052, 5, 2));
        net.step(3);
        EXPECT_GT(client.physics().stats().patches, patches);
        EXPECT_LE(worstError(client, 2052, 2052, 6, 0.7), quantizationBound(60));
        EXPECT_LT(client.terrainHeight(0, 2052, 2052), net.host->terrainHeight(0, 2052, 2052) + 1e-9);
    }
    // Streaming: the colliders are a residency part of the client's own player's chunks
    {
        WorldSetup s = worldNetTestSetup(true);
        NetPeers net(s, 1);
        ASSERT_TRUE(net.stepUntil([&] { return net.allJoined(); }));
        const Vec3 p(1100, 0, 1100);
        const Entity player = net.host->createIn(0);
        net.host->get<Transform>(player).teleport(p, Quat::Identity());
        Player pl;
        pl.peer = 1;
        net.host->add<Player>(player, pl);
        net.host->setOwner(player, 1);
        World& client = net.client();
        ASSERT_TRUE(net.stepUntil([&] { return client.chunkReady(0, p.x(), p.z()); }, 200));
        ASSERT_TRUE(client.physics().colliderBuilt(client.chunkAt(0, p.x(), p.z())));
        const uint64_t patches = client.physics().stats().patches;
        net.host->editTerrain(0, brush(TerrainBrush::Add, 1104, 1104, 6, 2));
        net.step(4);
        EXPECT_GT(client.physics().stats().patches, patches);
        EXPECT_LE(worstError(client, 1104, 1104, 8, 0.7), quantizationBound(80));
    }
}

// A load replaces the colliders: the loaded deltas are in the rebuilt colliders (P12's reset before the terrain
// changes)
TEST(PhysicsTerrain, LoadRebuildsColliders)
{
    World a(hookSetup(periodic4096Hook));
    a.setStreamingSynchronous(true);
    marker(a, 2048, 2048);
    a.step();
    a.editTerrain(0, brush(TerrainBrush::Subtract, 2050, 2050, 6, 3));
    const std::vector<uint8_t> blob = a.save();
    World b(hookSetup(periodic4096Hook));
    b.setStreamingSynchronous(true);
    marker(b, 2048, 2048);
    b.step();
    const uint64_t resets = b.physics().stats().resets;
    b.load(blob);
    EXPECT_EQ(b.physics().stats().resets, resets + 1);
    EXPECT_FALSE(b.physics().colliderBuilt(b.chunkAt(0, 2048, 2048)));
    b.step();
    ASSERT_TRUE(b.physics().colliderBuilt(b.chunkAt(0, 2048, 2048)));
    EXPECT_EQ(b.physics().stats().patches, 0u);
    EXPECT_LE(worstError(b, 2050, 2050, 8, 0.7), quantizationBound(60));
}

// replaceGeneration and a client's Resync reset the colliders (rebuilt afterwards), streaming and not
TEST(PhysicsTerrain, ResyncAndReplaceGenerationResetColliders)
{
    using namespace WorldNetTest;
    {
        World w(hookSetup(periodic4096Hook));
        w.setStreamingSynchronous(true);
        marker(w, 2048, 2048);
        w.step();
        ASSERT_TRUE(w.physics().colliderBuilt(w.chunkAt(0, 2048, 2048)));
        GenerationPlans plans = w.generation().plans();
        w.replaceGeneration(std::move(plans));
        EXPECT_FALSE(w.physics().colliderBuilt(w.chunkAt(0, 2048, 2048)));
        w.step();
        EXPECT_TRUE(w.physics().colliderBuilt(w.chunkAt(0, 2048, 2048)));
    }
    for (bool streaming : {false, true})
    {
        NetPeers net(worldNetTestSetup(streaming), 1);
        ASSERT_TRUE(net.stepUntil([&] { return net.allJoined(); }));
        const Vec3 p(1100, 0, 1100);
        const Entity player = net.host->createIn(0);
        net.host->get<Transform>(player).teleport(p, Quat::Identity());
        Player pl;
        pl.peer = 1;
        net.host->add<Player>(player, pl);
        net.host->setOwner(player, 1);
        net.host->add<Collider>(player, boxCollider(Vec3(0.5, 1, 0.5)));
        World& client       = net.client();
        const ChunkId chunk = client.chunkAt(0, p.x(), p.z());
        ASSERT_TRUE(net.stepUntil([&] { return client.physics().colliderBuilt(chunk); }, 200)) << streaming;
        const uint64_t resets = client.physics().stats().resets;
        // A host load starts a new epoch: the client resyncs
        net.host->load(net.host->save());
        ASSERT_TRUE(net.stepUntil([&] { return client.physics().stats().resets > resets; }, 100)) << streaming;
        EXPECT_TRUE(net.stepUntil([&] { return client.physics().colliderBuilt(chunk); }, 200)) << streaming;
    }
}

namespace
{
WorldSetup streamingHookSetup(TerrainHeightHook hook)
{
    WorldSetup s       = hookSetup(hook);
    s.config.streaming = true;
    for (SpaceTemplate& t : s.config.spaceTemplates)
    {
        t.fullRadius       = 128;
        t.simulationRadius = 64;
        t.prefetchMargin   = 0;
        t.unloadMargin     = 64;
    }
    return s;
}
Entity streamingPlayer(World& w, const Vec3& p)
{
    const Entity e = w.createIn(0);
    w.get<Transform>(e).teleport(p, Quat::Identity());
    w.add<Player>(e);
    return e;
}
}  // namespace

// Streaming worlds (synchronous mode): a chunk is resident only with its colliders; unloading drops them
TEST(PhysicsTerrain, StreamingPartColliders)
{
    World w(streamingHookSetup(periodic4096Hook));
    w.setStreamingSynchronous(true);
    const Vec3 p(1000, 0, 1000);
    const Entity player = streamingPlayer(w, p);
    w.step();
    const ChunkId c = w.chunkAt(0, p.x(), p.z());
    ASSERT_TRUE(w.residency().ready(c));
    EXPECT_TRUE(w.physics().colliderBuilt(c));
    EXPECT_TRUE(w.residency().partsReady(c) & PartColliders);
    EXPECT_TRUE(w.physics().collisionReady(0, p.x(), p.z()));
    EXPECT_NEAR(colliderHeight(w, p.x(), p.z()), w.terrainHeight(0, p.x(), p.z()), quantizationBound(60));
    // 3 km away: the chunk unloads with its colliders
    w.get<Transform>(player).teleport(Vec3(3500, 0, 3500), Quat::Identity());
    w.step(2);
    EXPECT_EQ(w.residency().state(c), ChunkState::None);
    EXPECT_FALSE(w.physics().colliderBuilt(c));
    EXPECT_FALSE(w.physics().collisionReady(0, p.x(), p.z()));
}

// Regression (review round 3): a world whose Update never runs (no bodies here; clients) added and removed chunk
// colliders without a broad-phase rebuild; Jolt's quad tree frees nodes only in Update / OptimizeBroadPhase, so the
// churn grew the tree until "QuadTree: Out of nodes!" aborted (after ~8k collider adds at maxBodies 2048). The physics
// system now rebuilds the broad phase of such a space after kBroadPhaseChurn adds / removes
TEST(PhysicsTerrain, ColliderChurnWithoutUpdate)
{
    WorldSetup s               = streamingHookSetup(flatHook);
    s.config.physics.maxBodies = 64;
    World w(s);
    w.setStreamingSynchronous(true);
    const Entity player = streamingPlayer(w, Vec3(1000, 0, 1000));
    // Back and forth between two areas: each move unloads and loads the resident chunks' colliders
    for (int i = 0; i < 40; ++i)
    {
        const double x = (i % 2) ? 3500 : 1000;
        w.get<Transform>(player).teleport(Vec3(x, 0, x), Quat::Identity());
        w.step(2);
    }
    EXPECT_GT(w.physics().stats().terrainColliders, 0u);
    EXPECT_EQ(w.physics().stats().overflows, 0u);
    // The tree's exhaustion itself needs thousands of adds (too slow for the test); the rebuild is what prevents it
    EXPECT_GT(w.physics().stats().broadPhaseRebuilds, 0u);
    RayHit hit;
    EXPECT_TRUE(w.physics().raycast(0, Vec3(3500, 100, 3500), Vec3(3500, -100, 3500), hit));
}

// Streaming: the colliders part is requested after the chunk's base and placement (afterCore: built from them); a body
// on a chunk whose colliders are not built is held meanwhile, an edit while the chunk is pending is in the colliders
// (P12: appliedAfterModification); a chunk edited, unloaded and requested again gets its deltas from the job (no
// patch, no rebuild)
TEST(PhysicsTerrain, DeliveredWithPriorDeltas)
{
    World w(streamingHookSetup(latchedHook));
    const Vec3 p(1000, 0, 1000);
    const ChunkId c = w.chunkAt(0, p.x(), p.z());
    Entity body;
    {
        ScopedLatch latch;
        const Entity player = streamingPlayer(w, p);
        // A body on the chunk whose colliders are pending: held (static) until they are built (§12.3)
        body = spawnBox(w, Vec3(p.x() - 40, w.terrainHeight(0, p.x() - 40, p.z()) + 0.6, p.z()));
        w.step();
        EXPECT_FALSE(w.residency().ready(c));
        EXPECT_FALSE(w.physics().colliderBuilt(c));
        EXPECT_EQ(w.physics().bodyMotionType(body), MotionType::Static);
        EXPECT_EQ(w.physics().stats().held, 1u);
        // The edit while the chunk is pending
        w.editTerrain(0, brush(TerrainBrush::Subtract, p.x(), p.z(), 5, 2));
        (void)player;
    }
    for (int i = 0; i < 400 && !w.residency().ready(c); ++i)
    {
        w.terrain().streamingPool().waitIdleFor(0.01);
        w.step();
    }
    ASSERT_TRUE(w.residency().ready(c));
    ASSERT_TRUE(w.physics().colliderBuilt(c));
    EXPECT_GE(w.residency().stats().appliedAfterModification, 1u);
    // The held body resumes on the built collider
    w.step();
    EXPECT_EQ(w.physics().bodyMotionType(body), MotionType::Dynamic);
    EXPECT_EQ(w.physics().stats().held, 0u);
    EXPECT_LE(worstError(w, p.x(), p.z(), 6, 0.7), quantizationBound(80));
    // Away (unloaded) and back: the job builds from the base and the delta snapshot
    Entity player;
    w.registry().view<const Player>().each([&](Entity e, const Player&) { player = e; });
    w.get<Transform>(player).teleport(Vec3(3500, 0, 3500), Quat::Identity());
    w.step(2);
    ASSERT_FALSE(w.physics().colliderBuilt(c));
    const PhysicsStats before = w.physics().stats();
    w.get<Transform>(player).teleport(p, Quat::Identity());
    for (int i = 0; i < 400 && !w.residency().ready(c); ++i)
    {
        w.terrain().streamingPool().waitIdleFor(0.01);
        w.step();
    }
    ASSERT_TRUE(w.physics().colliderBuilt(c));
    EXPECT_EQ(w.physics().stats().patches, before.patches);
    EXPECT_EQ(w.physics().stats().rebuilds, before.rebuilds);
    EXPECT_LE(worstError(w, p.x(), p.z(), 6, 0.7), quantizationBound(80));
}

// A terrain change while a chunk's colliders are built on the pool is patched into the result when it is applied (P12;
// the collision sets' prefetch with a latched height hook: the job blocks in the base generation)
TEST(PhysicsTerrain, PendingEditPatchedOnDelivery)
{
    World w(hookSetup(latchedHook));
    // The box in chunk (4, 4): required only that chunk, prefetched (192 m) chunk (5, 4) among others
    const ChunkId far = w.chunkAt(0, 1400, 1100);
    {
        ScopedLatch latch;
        // Required chunks are built on the main thread (it passes the latch), the prefetch ones block on the pool
        spawnBox(w, Vec3(1100, w.terrainHeight(0, 1100, 1100) + 5, 1100));
        w.step();
        ASSERT_TRUE(w.physics().colliderPending(far));
        w.editTerrain(0, brush(TerrainBrush::Add, 1400, 1100, 5, 2));
    }
    for (int i = 0; i < 400 && !w.physics().colliderBuilt(far); ++i)
    {
        w.terrain().streamingPool().waitIdleFor(0.01);
        w.step();
    }
    ASSERT_TRUE(w.physics().colliderBuilt(far));
    EXPECT_GE(w.physics().stats().patches, 1u);
    EXPECT_EQ(w.physics().stats().rebuilds, 0u);
    EXPECT_LE(worstError(w, 1400, 1100, 6, 0.7), quantizationBound(80));
}

// Worlds without streaming: no colliders without a non-static body; the required chunks of a body are built
// synchronously, the prefetch ones on the pool, and they are dropped beyond the radius
TEST(PhysicsTerrain, CollisionSetWithoutStreaming)
{
    World w(hookSetup(periodic4096Hook));
    const ChunkId c = w.chunkAt(0, 1000, 1000);
    spawnBox(w, Vec3(1000, w.terrainHeight(0, 1000, 1000) + 5, 1000), Vec3(0.5, 0.5, 0.5), MotionType::Static);
    w.step();
    EXPECT_EQ(w.physics().stats().terrainColliders, 0u);
    const Entity box = spawnBox(w, Vec3(1000, w.terrainHeight(0, 1000, 1000) + 5, 1000));
    w.step();
    EXPECT_TRUE(w.physics().colliderBuilt(c));  // required: synchronous
    // Prefetch (192 m): the neighbours within it on the pool
    const ChunkId far = w.chunkAt(0, 1000 + 180, 1000);
    EXPECT_TRUE(w.physics().colliderBuilt(far) || w.physics().colliderPending(far));
    for (int i = 0; i < 200 && !w.physics().colliderBuilt(far); ++i)
    {
        w.terrain().streamingPool().waitIdleFor(0.01);
        w.step();
    }
    EXPECT_TRUE(w.physics().colliderBuilt(far));
    // The box rests on the terrain
    w.step(120);
    EXPECT_NEAR(positionOf(w, box).y(), w.terrainHeight(0, 1000, 1000) + 0.5, 0.3);
    // Moved 1.5 km: the old chunks are dropped
    w.get<Transform>(box).teleport(Vec3(2500, w.terrainHeight(0, 2500, 2500) + 2, 2500), Quat::Identity());
    w.step();
    EXPECT_FALSE(w.physics().colliderBuilt(c));
    EXPECT_TRUE(w.physics().colliderBuilt(w.chunkAt(0, 2500, 2500)));
}

// Terrain-less spaces (flat and enclosed) collide with their floor plane at terrainHeight (0)
TEST(PhysicsTerrain, FloorPlaneOfTerrainlessSpaces)
{
    WorldSetup s = flatPhysicsSetup();
    s.config.spaceTemplates.push_back(SpaceTemplate::enclosed("room", 4));
    World w(s);
    const Entity a = spawnBox(w, Vec3(100, 3, 100));
    const Entity b = spawnBox(w, Vec3(600, 3, 600), Vec3(0.5, 0.5, 0.5), MotionType::Dynamic, 1, 1);
    w.step(120);
    for (SpaceId sp : {SpaceId(0), SpaceId(1)})
    {
        RayHit hit;
        ASSERT_TRUE(w.physics().raycast(sp, Vec3(300, 10, 300), Vec3(300, -10, 300), hit));
        EXPECT_EQ(hit.kind, HitKind::Floor);
        EXPECT_NEAR(hit.point.y(), w.terrainHeight(sp, 300, 300), 1e-6);
        EXPECT_TRUE(w.physics().collisionReady(sp, 300, 300));
    }
    EXPECT_NEAR(positionOf(w, a).y(), 0.5, 0.021);
    EXPECT_NEAR(positionOf(w, b).y(), 0.5, 0.021);
}
