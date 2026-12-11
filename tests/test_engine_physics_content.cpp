/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The compound cells of generated content (docs/engine_design.md §11, §12.1; S28a P14): tier-1 instances and prefab
// static parts whose mesh has a collision asset of the same name, their rebuilds after tombstones, placement version
// changes and re-snaps, the authored geometry of enclosed spaces, setup statics in every World and the collision hash
// of the handshake. The content test setup (one shared ContentCache) with collision assets for test/tree_a, test/rock
// and test/pillar (test/tree_b has none).

#include "saiga/engine/content/ChunkContent.h"
#include "saiga/engine/content/ChunkRecords.h"
#include "saiga/engine/content/ContentConvert.h"
#include "saiga/engine/content/GenerationPipeline.h"
#include "saiga/engine/content/GeneratorList.h"
#include "saiga/engine/net/JoinMessages.h"
#include "saiga/engine/net/LoopbackTransport.h"
#include "saiga/engine/physics/CollisionAssets.h"
#include "saiga/engine/physics/PhysicsWorld.h"
#include "saiga/engine/terrain/TerrainBrush.h"
#include "saiga/engine/world/World.h"

#include "gtest/gtest.h"

#include <cmath>
#include <memory>
#include <set>

#include "physics_test_setup.h"
#include "world_net_test_setup.h"

using namespace Saiga;
using namespace Saiga::Engine;
using namespace PhysicsTest;

namespace
{
CollisionPart boxPart(int32_t hx, int32_t hy, int32_t hz, int32_t cy = 0)
{
    CollisionPart p;
    p.kind    = CollisionPart::Kind::Box;
    p.extents = {hx, hy, hz};
    p.centre  = {0, cy, 0};
    return p;
}

// test/tree_a: a trunk (cylinder r 0.3 m, 6 m) standing on its origin; test/rock: a 1 m box; test/pillar: 1 x 4 x 1 m
void contentAssets(CollisionAssetList& l, const World&)
{
    CollisionMeshData tree;
    CollisionPart trunk;
    trunk.kind    = CollisionPart::Kind::Cylinder;
    trunk.extents = {307, 3072, 0};
    trunk.centre  = {0, 3072, 0};
    tree.parts.push_back(trunk);
    l.add("test/tree_a", tree);
    l.add("test/rock", CollisionMeshData{{boxPart(512, 512, 512, 512)}});
    l.add("test/pillar", CollisionMeshData{{boxPart(512, 2048, 512, 2048)}});
}

std::shared_ptr<ContentCache> sharedCache()
{
    static std::shared_ptr<ContentCache> c = std::make_shared<ContentCache>();
    return c;
}

WorldSetup contentPhysicsSetup()
{
    WorldSetup s      = WorldNetTest::worldNetTestSetup(false, 2, sharedCache());
    s.collisionAssets = contentAssets;
    return s;
}

// The sub-shapes a chunk's cells must hold: the instances of non-cosmetic slots with an asset (not tombstoned) and the
// static parts with an asset
uint32_t expectedMembers(const World& w, const ChunkId& c)
{
    const ChunkRecord record = w.effectiveRecord(c);
    const auto placement     = w.generation().chunkPlacement(c, record.placementVersion);
    const auto& slots        = w.generators().find(w.generation().space(c.space).generatorId)->slots;
    uint32_t n               = 0;
    for (const TierOneInstance& t : placement->instances)
    {
        const GeneratorSlot& s = slots[t.key.generatorSlot];
        if ((s.flags & Cosmetic) || t.meshSlot >= s.meshes.size() || !w.collisionAssets().find(s.meshes[t.meshSlot]))
            continue;
        if (record.tombstoned(t.key)) continue;
        n++;
    }
    for (const StaticPart& p : w.generation().staticList(c))
        if (w.collisionAssets().find(p.mesh)) n++;
    return n;
}

Entity markerAt(World& w, SpaceId space, double x, double z)
{
    return spawnBox(w, Vec3(x, w.terrainHeight(space, x, z) + 200, z), Vec3(0.5, 0.5, 0.5), MotionType::Kinematic, 1,
                    space);
}

// The first instance of a slot with an asset in the chunk (tree_a: slot 0, mesh slot 0; rock: slot 1)
const TierOneInstance* findInstance(const World& w, const ChunkId& c, uint32_t slot, uint16_t meshSlot)
{
    const auto placement = w.generation().chunkPlacement(c, w.effectivePlacementVersion(c));
    for (const TierOneInstance& t : placement->instances)
        if (t.key.generatorSlot == slot && t.meshSlot == meshSlot && !w.isTombstoned(c, t.key)) return &t;
    return nullptr;
}

RayHit rayDown(const World& w, SpaceId space, const Vec3& p)
{
    RayHit hit;
    w.physics().raycast(space, p + Vec3(0, 30, 0), p - Vec3(0, 30, 0), hit);
    return hit;
}
}  // namespace

// The cells of a chunk hold every non-cosmetic tier-1 instance with an asset (tree_a and rocks; tree_b has none) and
// the static parts with an asset
TEST(PhysicsContent, TierOneCellsFromPlacement)
{
    World w(contentPhysicsSetup());
    w.setStreamingSynchronous(true);
    const ChunkId c = w.chunkAt(0, 1000, 1000);
    markerAt(w, 0, 1000, 1000);
    w.step();
    ASSERT_TRUE(w.physics().colliderBuilt(c));
    const uint32_t expected = expectedMembers(w, c);
    EXPECT_GT(expected, 100u);
    EXPECT_EQ(w.physics().cellMembers(c), expected);
    EXPECT_GT(w.physics().stats().cells, 1u);
    // A tree trunk is hit by a ray at its position (the cell, above the terrain)
    const TierOneInstance* tree = findInstance(w, c, 0, 0);
    ASSERT_NE(tree, nullptr);
    const Vec3 p    = *w.tierOnePosition(c, tree->key);
    const RayHit hh = rayDown(w, 0, p + Vec3(0.05, 0, 0.05));
    EXPECT_EQ(hh.kind, HitKind::Cell);
    EXPECT_EQ(hh.chunk, c);
    EXPECT_NEAR(hh.point.y(), p.y() + 6 * contentScale(tree->scale), 0.05);
}

// A tombstone rebuilds the cell that held the instance: the trunk is gone
TEST(PhysicsContent, TombstoneRebuildsItsCell)
{
    World w(contentPhysicsSetup());
    w.setStreamingSynchronous(true);
    const ChunkId c = w.chunkAt(0, 1000, 1000);
    markerAt(w, 0, 1000, 1000);
    w.step();
    const TierOneInstance* tree = findInstance(w, c, 0, 0);
    ASSERT_NE(tree, nullptr);
    const InstanceKey key  = tree->key;
    const Vec3 p           = *w.tierOnePosition(c, key);
    const uint32_t members = w.physics().cellMembers(c);
    const uint64_t rebuilt = w.physics().stats().cellRebuilds;
    ASSERT_EQ(rayDown(w, 0, p + Vec3(0.05, 0, 0.05)).kind, HitKind::Cell);
    w.tombstone(c, key);
    EXPECT_EQ(w.physics().cellMembers(c), members - 1);
    EXPECT_EQ(w.physics().stats().cellRebuilds, rebuilt + 1);
    EXPECT_NE(rayDown(w, 0, p + Vec3(0.05, 0, 0.05)).kind, HitKind::Cell);
    EXPECT_EQ(w.physics().cellMembers(c), expectedMembers(w, c));
}

// Another effective placement version (a record of an older version: a client record message, a load) rebuilds every
// cell of the chunk at that version; a load of such a record too
TEST(PhysicsContent, PlacementVersionChangeRebuildsCells)
{
    // A v2 world with the v1 pins of a loaded v1 save (pinned 1, current 2: a record can name version 1); test_terrain
    // v1 has another generator identity: its own cache
    static std::shared_ptr<ContentCache> v1Cache = std::make_shared<ContentCache>();
    WorldSetup v1s                               = WorldNetTest::worldNetTestSetup(false, 1, v1Cache);
    v1s.collisionAssets                          = contentAssets;
    std::vector<uint8_t> v1Save;
    {
        World v1(v1s);
        v1Save = v1.save();
    }
    World w(contentPhysicsSetup());
    w.setStreamingSynchronous(true);
    ASSERT_TRUE(w.tryLoad(v1Save).ok());
    const ChunkId c = w.chunkAt(0, 1000, 1000);
    markerAt(w, 0, 1000, 1000);
    w.step();
    ASSERT_EQ(w.effectivePlacementVersion(c), 2);
    const uint32_t v2 = w.physics().cellMembers(c);
    EXPECT_EQ(v2, expectedMembers(w, c));
    w.contentRecordsForUpdate().injectForTests(c, 1, {});
    w.onRecordChanged(c);
    ASSERT_EQ(w.effectivePlacementVersion(c), 1);
    const uint32_t v1 = w.physics().cellMembers(c);
    EXPECT_EQ(v1, expectedMembers(w, c));
    EXPECT_NE(v1, v2);
    // A load of the v1 record: the cells are rebuilt at v1
    World b(contentPhysicsSetup());
    b.setStreamingSynchronous(true);
    b.load(w.save());
    b.step();
    ASSERT_EQ(b.effectivePlacementVersion(c), 1);
    ASSERT_TRUE(b.physics().colliderBuilt(c));
    EXPECT_EQ(b.physics().cellMembers(c), v1);
}

// A terrain edit under a re-snapped rock (ReSnapOnEdit) rebuilds its cell at the new surface (P13)
TEST(PhysicsContent, ReSnapRebuildsCells)
{
    World w(contentPhysicsSetup());
    w.setStreamingSynchronous(true);
    const ChunkId c = w.chunkAt(0, 1000, 1000);
    markerAt(w, 0, 1000, 1000);
    w.step();
    const TierOneInstance* rock = findInstance(w, c, 1, 0);
    ASSERT_NE(rock, nullptr);
    const InstanceKey key  = rock->key;
    const Vec3 before      = *w.tierOnePosition(c, key);
    const uint64_t rebuilt = w.physics().stats().cellRebuilds;
    TerrainBrush b;
    b.op       = TerrainBrush::Add;
    b.center   = Vec3(before.x(), 0, before.z());
    b.radius   = 6;
    b.strength = 2;
    w.editTerrain(0, b);
    const Vec3 after = *w.tierOnePosition(c, key);
    EXPECT_GT(after.y(), before.y() + 1);
    EXPECT_GT(w.physics().stats().cellRebuilds, rebuilt);
    const RayHit hit = rayDown(w, 0, after + Vec3(0.1, 0, 0.1));
    EXPECT_EQ(hit.kind, HitKind::Cell);
    EXPECT_NEAR(hit.point.y(), after.y() + contentScale(rock->scale), 0.05);
}

// The static parts of the plan's prefabs collide: a ray hits the shrine's pillar (site 1 at (1536, 1536))
TEST(PhysicsContent, StaticPartsCollide)
{
    World w(contentPhysicsSetup());
    w.setStreamingSynchronous(true);
    markerAt(w, 0, 1536, 1536);
    w.step();
    const ChunkId c = w.chunkAt(0, 1536.5, 1536.5);
    bool pillar     = false;
    for (const StaticPart& p : w.generation().staticList(c)) pillar = pillar || p.mesh == "test/pillar";
    ASSERT_TRUE(pillar);
    for (const StaticPart& p : w.generation().staticList(c))
    {
        const Vec3 at    = contentPosition(p.x, p.y, p.z);
        const RayHit hit = rayDown(w, 0, at + Vec3(0, 10, 0));
        EXPECT_EQ(hit.kind, HitKind::Cell);
        EXPECT_NEAR(hit.point.y(), at.y() + 4, 0.05);
    }
}

// An enclosed space collides with its authored geometry (the dungeon rooms' pillars) and its floor plane
TEST(PhysicsContent, EnclosedSpaceCollides)
{
    World w(contentPhysicsSetup());
    w.setStreamingSynchronous(true);
    const SpaceId dungeon = 2;
    ASSERT_EQ(w.spaceTemplate(dungeon).name, "test_dungeon");
    const double o = double(SpaceTemplate::enclosedOrigin(16));
    markerAt(w, dungeon, o, o);
    w.step();
    int pillars              = 0;
    std::set<ChunkId> chunks = {w.chunkAt(dungeon, o - 20, o - 20), w.chunkAt(dungeon, o + 20, o + 20)};
    for (const ChunkId& c : chunks)
        for (const StaticPart& p : w.generation().staticList(c))
        {
            const Vec3 at    = contentPosition(p.x, p.y, p.z);
            const RayHit hit = rayDown(w, dungeon, at);
            EXPECT_EQ(hit.kind, HitKind::Cell);
            EXPECT_NEAR(hit.point.y(), at.y() + 4, 0.05);
            pillars++;
        }
    EXPECT_EQ(pillars, 2);
    const RayHit floor = rayDown(w, dungeon, Vec3(o + 50, 0, o + 50));
    EXPECT_EQ(floor.kind, HitKind::Floor);
    EXPECT_NEAR(floor.point.y(), 0, 1e-6);
}

// The setup statics (addStatic) are in every World of the setup
TEST(PhysicsContent, SetupStaticsInEveryWorld)
{
    WorldSetup s      = flatPhysicsSetup(2);
    s.collisionAssets = [](CollisionAssetList& l, const World&)
    {
        l.add("ramp", CollisionMeshData{{boxPart(4096, 512, 4096)}});
        l.addStatic(1, "ramp", Vec3(100, 2, 100), Quat::Identity());
    };
    for (int i = 0; i < 2; ++i)
    {
        World w(s);
        // The space's system (with its statics) exists with its first body
        spawnBox(w, Vec3(300, 1, 300), Vec3(0.5, 0.5, 0.5), MotionType::Dynamic, 1, 1);
        w.step();
        RayHit hit;
        ASSERT_TRUE(w.physics().raycast(1, Vec3(101, 10, 101), Vec3(101, -1, 101), hit));
        EXPECT_EQ(hit.kind, HitKind::SetupStatic);
        EXPECT_NEAR(hit.point.y(), 2.5, 1e-4);
        EXPECT_FALSE(w.physics().raycast(0, Vec3(101, 10, 101), Vec3(101, 1, 101), hit));
    }
}

// P14: a client with another collision asset list is refused (JoinReject CollisionMismatch, since protocol 4)
TEST(PhysicsContent, CollisionHashMismatchRejected)
{
    using namespace WorldNetTest;
    EXPECT_GE(kProtocolVersion, 4u);
    NetPeers n(contentPhysicsSetup(), 1, {},
               [](WorldSetup& s, int peer)
               {
                   if (peer == 1)
                       s.collisionAssets = [](CollisionAssetList& l, const World& w)
                       {
                           contentAssets(l, w);
                           l.add("test/tree_b", CollisionMeshData{{boxPart(512, 512, 512)}});
                       };
               });
    n.step(6);
    World& c = n.client();
    EXPECT_EQ(n.host->netStats().joinsRejected, 1u);
    EXPECT_EQ(c.joinState(), JoinState::Rejected);
    EXPECT_NE(c.joinRejection().find("collision"), std::string::npos) << c.joinRejection();
    EXPECT_NE(collisionHash(*n.host), collisionHash(c));
    // CodeRabbit round 2: another asset for a mesh used only by prefab static parts (test/pillar) is refused too (the
    // prefab collision hash of the generation info, compared over the client's plans)
    NetPeers pillar(contentPhysicsSetup(), 1, {},
                    [](WorldSetup& s, int peer)
                    {
                        if (peer == 1)
                            s.collisionAssets = [](CollisionAssetList& l, const World&)
                            {
                                CollisionMeshData tree;
                                CollisionPart trunk;
                                trunk.kind    = CollisionPart::Kind::Cylinder;
                                trunk.extents = {307, 3072, 0};
                                trunk.centre  = {0, 3072, 0};
                                tree.parts.push_back(trunk);
                                l.add("test/tree_a", tree);
                                l.add("test/rock", CollisionMeshData{{boxPart(512, 512, 512, 512)}});
                                l.add("test/pillar", CollisionMeshData{{boxPart(1024, 2048, 1024, 2048)}});
                            };
                    });
    pillar.step(6);
    EXPECT_NE(pillar.client().joinState(), JoinState::Joined);
    EXPECT_NE(pillar.client().joinRejection().find("prefab"), std::string::npos) << pillar.client().joinRejection();
    // The same assets join
    NetPeers same(contentPhysicsSetup(), 1);
    ASSERT_TRUE(same.stepUntil([&] { return same.allJoined(); }));
    EXPECT_EQ(collisionHash(*same.host), collisionHash(same.client()));
}
