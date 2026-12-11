/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The physics benchmark (docs/engine_design.md §11, §17.7; S28a), non-gating: it prints its numbers. The quick form
// runs in CI (a few repetitions); SAIGA_PHYSICS_BENCHMARK=full is the local form (a release build without asserts,
// §17.10):
// - the terrain collider build per chunk at 1 m and 2 m;
// - the terrain edit with and without collider patches per brush radius (the patch cost);
// - P14's measurement: StaticCompoundShape vs MutableCompoundShape cells of 10^4 boxes per chunk: ray and sphere query
//   cost and the cell rebuild of a tombstone;
// - the step of 10^3 dynamic boxes on a height field;
// - S29a: the character mover with 10, 100 and 1000 characters (CharacterStep).
// - S29b: a client with 100 and 1000 moving proxies (ProxyStep: their placement and the broad-phase rebuilds) and the
//   encoded size of a walking character's CharacterBody.

#include "saiga/core/util/env.h"
#include "saiga/engine/content/Generator.h"
#include "saiga/engine/content/GeneratorList.h"
#include "saiga/engine/content/gen/FlatGenerator.h"
#include "saiga/engine/net/Replication.h"
#include "saiga/engine/physics/CollisionAssets.h"
#include "saiga/engine/physics/PhysicsWorld.h"
#include "saiga/engine/terrain/TerrainBrush.h"
#include "saiga/engine/world/World.h"

#include "gtest/gtest.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

#include "character_test_setup.h"
#include "physics_test_setup.h"
#include "terrain_test_hooks.h"
#include "world_net_test_setup.h"

using namespace Saiga;
using namespace Saiga::Engine;
using namespace PhysicsTest;
using namespace CharacterTest;
using namespace TerrainTestHooks;

namespace
{
bool fullBenchmark()
{
    const auto v = GetEnvIfSet("SAIGA_PHYSICS_BENCHMARK");
    return v && *v == "full";
}

double nowMs()
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// 10^4 boxes per chunk on a 100 x 100 grid (2.56 m), every candidate accepted; no terrain (the floor plane)
class BoxFieldGenerator final : public Generator
{
   public:
    static constexpr uint32_t kPerChunk = 10000;
    const char* name() const override { return "bench_boxes"; }
    uint16_t version() const override { return 1; }
    std::vector<GeneratorSlot> slots() const override { return {{"box", TombstoneOnEdit, {"bench/box"}}}; }
    bool hasTerrain() const override { return false; }
    void plan(uint16_t, WorldPlan&) const override {}
    int32_t height(uint16_t, const WorldPlan&, int64_t, int64_t) const override { return 0; }
    bool candidate(uint16_t, const WorldPlan&, ChunkId, uint32_t, uint32_t counter, Candidate& out) const override
    {
        out.meshSlot = 0;
        out.x        = int32_t(counter % 100) * 655 + 300;
        out.z        = int32_t(counter / 100) * 655 + 300;
        out.yaw      = uint16_t((counter * 977u) & 0xffffu);
        out.scale    = 1024;
        return true;
    }
    uint32_t candidatesPerChunk(uint32_t) const override { return kPerChunk; }
    uint32_t keptCount(uint16_t, uint32_t, int) const override { return kPerChunk; }
    void grassMask(uint16_t, const WorldPlan& plan, ChunkId, GrassMask& out) const override
    {
        zeroGrassMask(plan, out);
    }
};

void boxFieldGenerators(GeneratorList& l)
{
    l.add(1, std::make_shared<BoxFieldGenerator>());
}

void boxAssets(CollisionAssetList& l, const World&)
{
    CollisionMeshData d;
    CollisionPart p;
    p.kind    = CollisionPart::Kind::Box;
    p.extents = {512, 512, 512};
    p.centre  = {0, 512, 0};
    d.parts.push_back(p);
    l.add("bench/box", d);
}

void reportCells(bool mutableCells, int rays)
{
    WorldSetup s                         = flatPhysicsSetup();
    s.config.spaceTemplates[0].generator = 1;
    s.generators                         = boxFieldGenerators;
    s.collisionAssets                    = boxAssets;
    s.config.physics.mutableCells        = mutableCells;
    // Only the marker's chunk
    s.config.physics.requiredMargin = 1;
    s.config.physics.prefetchRadius = 1;
    World w(s);
    w.setStreamingSynchronous(true);
    spawnBox(w, Vec3(128, 50, 128), Vec3(0.5, 0.5, 0.5), MotionType::Kinematic);
    const double t0 = nowMs();
    w.step();
    const double buildMs = nowMs() - t0;
    const ChunkId c      = w.chunkAt(0, 128, 128);
    ASSERT_EQ(w.physics().cellMembers(c), BoxFieldGenerator::kPerChunk);
    Rng rng(3);
    int hits        = 0;
    const double t1 = nowMs();
    for (int i = 0; i < rays; ++i)
    {
        const double x = 2 + rng.uniform() * 252, z = 2 + rng.uniform() * 252;
        RayHit hit;
        if (w.physics().raycast(0, Vec3(x, 5, z), Vec3(x, -1, z), hit) && hit.kind == HitKind::Cell) hits++;
    }
    const double rayUs = (nowMs() - t1) * 1000 / rays;
    // Overlaps against the cells: entity bodies only in the result, the cells are traversed anyway
    const double t2 = nowMs();
    size_t found    = 0;
    for (int i = 0; i < rays; ++i)
        found += w.physics().overlapSphere(0, Vec3(2 + rng.uniform() * 252, 1, 2 + rng.uniform() * 252), 2).size();
    const double sphereUs = (nowMs() - t2) * 1000 / rays;
    // The rebuild of one cell after a tombstone
    const int tombstones = 20;
    const double t3      = nowMs();
    for (int i = 0; i < tombstones; ++i)
    {
        InstanceKey k;
        k.generatorSlot = 0;
        k.counter       = uint32_t(i * 487) % BoxFieldGenerator::kPerChunk;
        w.tombstone(c, k);
    }
    const double rebuildMs = (nowMs() - t3) / tombstones;
    std::printf(
        "  cells %s: chunk build %.2f ms (10^4 boxes, %u cells), ray %.2f us (%d of %d hit a cell), "
        "sphere %.2f us, cell rebuild %.3f ms\n",
        mutableCells ? "mutable" : "static", buildMs, unsigned(w.physics().stats().cells), rayUs, hits, rays, sphereUs,
        rebuildMs);
    (void)found;
}
}  // namespace

// P14's measurement: queries and rebuilds of static vs mutable compound cells (the faster for queries is the default)
TEST(PhysicsBenchmark, CompoundCells)
{
    const int rays = fullBenchmark() ? 100000 : 2000;
    for (bool m : {false, true}) reportCells(m, rays);
}

// The terrain collider build per chunk (1 m and 2 m) and the edit time with and without collider patches
TEST(PhysicsBenchmark, TerrainColliders)
{
    for (int spacing : {2, 1})
    {
        WorldSetup s = flatPhysicsSetup();
        s.config.spaceTemplates.clear();
        s.config.spaceTemplates.push_back(testSpaceTemplate(16, spacing, periodic4096Hook));
        s.generators                    = registerTestHookGenerators;
        s.config.physics.prefetchRadius = fullBenchmark() ? 600 : 300;
        World w(s);
        w.setStreamingSynchronous(true);
        const double c = 2048;
        spawnBox(w, Vec3(c, w.terrainHeight(0, c, c) + 100, c), Vec3(0.5, 0.5, 0.5), MotionType::Kinematic);
        const double t0 = nowMs();
        w.step();
        const double perChunk = (nowMs() - t0) / std::max(1u, w.physics().stats().terrainColliders);
        std::printf("  terrain colliders %d m: %u chunks, %.3f ms per chunk build (step incl.)\n", spacing,
                    unsigned(w.physics().stats().terrainColliders), perChunk);
        // Edits on the chunk corner (four patches) with colliders, and the same edits in a world without them
        World bare(s);
        for (double radius : {4.0, 8.0, 16.0, 32.0})
        {
            const int edits = fullBenchmark() ? 200 : 20;
            auto run        = [&](World& x)
            {
                const double t = nowMs();
                for (int i = 0; i < edits; ++i)
                {
                    TerrainBrush b;
                    b.op       = (i % 2) ? TerrainBrush::Add : TerrainBrush::Subtract;
                    b.center   = Vec3(c + 0.37 * i, 0, c - 0.29 * i);
                    b.radius   = radius;
                    b.strength = 0.25;
                    x.editTerrain(0, b);
                }
                return (nowMs() - t) / edits;
            };
            const uint64_t patches = w.physics().stats().patches;
            const double with      = run(w);
            const double without   = run(bare);
            std::printf(
                "    radius %4.0f m: edit %.3f ms with colliders, %.3f ms without: patch %.3f ms (%.1f patches "
                "per edit, %llu rebuilds)\n",
                radius, with, without, with - without, double(w.physics().stats().patches - patches) / edits,
                (unsigned long long)w.physics().stats().rebuilds);
        }
    }
}

// The step of 10^3 dynamic boxes falling onto a height field (2 m) and resting
TEST(PhysicsBenchmark, ThousandBoxes)
{
    WorldSetup s = flatPhysicsSetup();
    s.config.spaceTemplates.clear();
    s.config.spaceTemplates.push_back(testSpaceTemplate(16, 2, periodic4096Hook));
    s.generators    = registerTestHookGenerators;
    s.workerThreads = fullBenchmark() ? 4 : 2;
    World w(s);
    w.setStreamingSynchronous(true);
    for (int i = 0; i < 1000; ++i)
    {
        const double x = 2000 + (i % 32) * 3.0, z = 2000 + (i / 32) * 3.0;
        spawnBox(w, Vec3(x, w.terrainHeight(0, x, z) + 2 + (i % 7) * 0.3, z));
    }
    w.step();  // bodies and colliders
    const int steps = fullBenchmark() ? 600 : 60;
    const double t0 = nowMs();
    w.step(steps);
    const double ms = (nowMs() - t0) / steps;
    std::printf("  1000 boxes on a height field, %d threads: %.3f ms per step (%d steps), %u active at the end\n",
                w.workerThreads(), ms, steps, unsigned(w.physics().stats().active));
    EXPECT_EQ(w.physics().stats().overflows, 0u);
}

// S29a: the character mover (character_physics): 10, 100 and (full) 1000 characters walking on circles over a 2 m
// height field among 100 boxes, then idle; per-character cost of the physics/characters scope (median over the steps)
// and the whole physics update. The O(n^2) of CharacterVsCharacterCollisionSimple shows at 1000
TEST(PhysicsBenchmark, CharacterStep)
{
    std::vector<int> counts = {10, 100};
    if (fullBenchmark()) counts.push_back(1000);
    for (int n : counts)
    {
        WorldSetup s = flatPhysicsSetup();
        s.config.spaceTemplates.clear();
        s.config.spaceTemplates.push_back(testSpaceTemplate(16, 2, periodic4096Hook));
        s.generators    = registerTestHookGenerators;
        s.workerThreads = fullBenchmark() ? 4 : 2;
        s.profiling     = true;
        World w(s);
        w.setStreamingSynchronous(true);
        for (int i = 0; i < 100; ++i)
        {
            const double x = 2000 + (i % 10) * 6.0, z = 2000 + (i / 10) * 6.0;
            spawnBox(w, Vec3(x, w.terrainHeight(0, x, z) + 1, z));
        }
        std::vector<Entity> characters;
        const int side = int(std::ceil(std::sqrt(double(n))));
        for (int i = 0; i < n; ++i)
        {
            const double x = 1990 + (i % side) * 2.5, z = 1990 + (i / side) * 2.5;
            characters.push_back(spawnCharacter(w, Vec3(x, w.terrainHeight(0, x, z) + 0.1, z)));
        }
        w.step(10);
        const int steps = fullBenchmark() ? 300 : 30;
        auto measure    = [&](bool walking)
        {
            w.profiler().reset();
            for (int k = 0; k < steps; ++k)
            {
                if (walking)
                    for (size_t i = 0; i < characters.size(); ++i)
                    {
                        const double a = 0.05 * k + 0.7 * double(i);
                        walk(w, characters[i], Vec3(2 * std::cos(a), 0, 2 * std::sin(a)));
                    }
                w.step();
            }
            const double mover  = w.profiler().scopeStats(w.profiler().scope("physics/characters")).p50;
            const double update = w.profiler().scopeStats(w.profiler().scope("physics/update")).p50;
            std::printf(
                "  %4d characters %s: mover %.3f ms per step (%.1f us per character), physics update %.3f ms, %llu "
                "holds\n",
                n, walking ? "walking" : "idle   ", mover, 1000 * mover / n, update,
                (unsigned long long)w.physics().stats().characterHolds);
        };
        measure(true);
        for (Entity e : characters) walk(w, e, Vec3::Zero());
        w.step(30);
        measure(false);
        EXPECT_EQ(w.physics().stats().overflows, 0u);
        EXPECT_EQ(w.physics().stats().characters, uint32_t(n));
    }
}

// S29b (C13): a client whose character stands among n host bodies that move every step: the client's physics step
// (the proxies placed on the interpolation timeline, the churn rebuilds of its broad phase) per step
TEST(PhysicsBenchmark, ProxyStep)
{
    std::vector<int> counts = {100};
    if (fullBenchmark()) counts.push_back(1000);
    for (int n : counts)
    {
        WorldSetup s    = characterSetup();
        s.workerThreads = fullBenchmark() ? 4 : 2;
        s.profiling     = true;
        WorldNetTest::NetPeers peers(s);
        ASSERT_TRUE(peers.stepUntil([&]() { return peers.allJoined(); }, 200));
        World& host    = *peers.host;
        World& client  = peers.client(1);
        const Entity c = host.createIn(0);
        host.get<Transform>(c).teleport(Vec3(100, 0, 100), Quat::Identity());
        Player player;
        player.peer = 1;
        host.add<Player>(c, player);
        host.add<PlayerInput>(c);
        host.setOwner(c, 1);
        makeCharacter(host, c);
        std::vector<Entity> bodies;
        const int side = int(std::ceil(std::sqrt(double(n))));
        for (int i = 0; i < n; ++i)
            bodies.push_back(spawnBox(host, Vec3(110 + (i % side) * 2.0, 0.5, 80 + (i / side) * 2.0),
                                      Vec3(0.4, 0.4, 0.4), MotionType::Kinematic));
        auto move = [&](int k)
        {
            for (size_t i = 0; i < bodies.size(); ++i)
            {
                const double a = 0.05 * k + 0.3 * double(i);
                const Vec3 p0(110 + (i % side) * 2.0, 0.5, 80 + (i / side) * 2.0);
                host.get<Transform>(bodies[i]).setPosition(p0 + Vec3(0.5 * std::cos(a), 0, 0.5 * std::sin(a)));
            }
        };
        for (int k = 0; k < 20; ++k)
        {
            move(k);
            peers.step();
        }
        const int steps          = fullBenchmark() ? 300 : 30;
        const uint64_t rebuilds0 = client.physics().stats().broadPhaseRebuilds;
        double clientMs = 0, clientSync = 0;
        client.profiler().reset();
        for (int k = 0; k < steps; ++k)
        {
            move(20 + k);
            peers.step();
            clientMs += client.physics().stats().stepMs;
        }
        clientSync = client.profiler().scopeStats(client.profiler().scope("physics/sync")).p50;
        std::printf(
            "  %4d proxies: client physics step %.3f ms mean (sync incl. the proxies %.3f ms median), %.2f "
            "broad-phase rebuilds per step\n",
            int(client.physics().stats().proxies), clientMs / steps, clientSync,
            double(client.physics().stats().broadPhaseRebuilds - rebuilds0) / steps);
        EXPECT_EQ(client.physics().stats().proxies, uint32_t(n));
        EXPECT_EQ(client.physics().stats().overflows, 0u);
        // The encoded CharacterBody of the client's walking character (its owner state carries it every step it
        // changes)
        const Entity cc = client.replication().entityOfNetId(host.replication().netIdOf(c));
        ASSERT_TRUE(cc.valid());
        client.get<PlayerInput>(cc).move = Vec3(0.3, 0, 0);
        peers.step(5);
        std::vector<uint8_t> bytes, transform;
        client.replication().encodeComponent(cc, CharacterBody::id, bytes);
        client.replication().encodeComponent(cc, Transform::id, transform);
        std::printf("  a walking character's CharacterBody: %zu bytes encoded (Transform %zu bytes)\n", bytes.size(),
                    transform.size());
    }
}
