/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// Characters (docs/engine_design.md §11; S29a): CharacterBody on Jolt's CharacterVirtual, created on the owner, moved
// by character_physics in phase 5 from CharacterIntent; the layers, holds, save/load, unloading, space moves, character
// vs character, pushing, contacts and the floor-plane opt-out.

#include "saiga/engine/components/LocalTransform.h"
#include "saiga/engine/components/Parent.h"
#include "saiga/engine/components/SpaceLink.h"
#include "saiga/engine/core/Profiler.h"
#include "saiga/engine/core/StreamingPool.h"
#include "saiga/engine/net/LoopbackTransport.h"
#include "saiga/engine/net/Replication.h"
#include "saiga/engine/physics/PhysicsWorld.h"
#include "saiga/engine/streaming/ChunkResidency.h"
#include "saiga/engine/terrain/TerrainBrush.h"
#include "saiga/engine/terrain/TerrainSystem.h"
#include "saiga/engine/world/World.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>

#include "character_test_setup.h"
#include "terrain_test_hooks.h"
#include "world_net_test_setup.h"

using namespace Saiga;
using namespace Saiga::Engine;
using namespace PhysicsTest;
using namespace CharacterTest;
using namespace TerrainTestHooks;

namespace
{
constexpr double kDt       = 1.0 / 60;
constexpr double kHalfTurn = 3.14159265358979323846;

const Vec3& pos(const World& w, Entity e)
{
    return w.read<Transform>(e).position();
}
const CharacterBody& body(const World& w, Entity e)
{
    return w.read<CharacterBody>(e);
}

// A static box (a wall, a ceiling, a platform)
Entity staticBox(World& w, const Vec3& centre, const Vec3& half, MotionType type = MotionType::Static)
{
    return spawnBox(w, centre, half, type);
}

WorldSetup hookSetup(TerrainHeightHook hook)
{
    WorldSetup s = characterSetup();
    s.config.spaceTemplates.clear();
    s.config.spaceTemplates.push_back(testSpaceTemplate(16, 2, hook));
    s.generators      = registerTestHookGenerators;
    s.collisionAssets = nullptr;
    return s;
}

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

// A host + client pair on the character setup, the client joined
struct Pair
{
    WorldNetTest::NetPeers peers;
    Pair() : peers(characterSetup())
    {
        peers.stepUntil([&]() { return peers.allJoined(); }, 200);
    }
    World& host() { return *peers.host; }
    World& client() { return peers.client(1); }
    Entity onClient(Entity hostEntity)
    {
        const NetId id = host().replication().netIdOf(hostEntity);
        return client().replication().entityOfNetId(id);
    }
};

// A client-owned character player of peer 1 (spawned on the host)
Entity clientCharacter(World& host, const Vec3& p, const CharacterBody& b = CharacterBody{})
{
    const Entity e = host.createIn(0);
    host.get<Transform>(e).teleport(p, Quat::Identity());
    Player player;
    player.peer = 1;
    host.add<Player>(e, player);
    host.add<PlayerInput>(e);
    host.setOwner(e, 1);
    makeCharacter(host, e, b);
    return e;
}
}  // namespace

// A host-owned character has a CharacterVirtual and no S28 body; a client-owned one has the forced-kinematic body on
// the host and a CharacterVirtual on its owning client, whose presence RigidBody is Dynamic (C2: the type is checked on
// the host only)
TEST(CharacterBody, CreatedOnTheOwner)
{
    {
        World w(characterSetup());
        const Entity e = spawnCharacter(w, Vec3(100, 0, 100));
        EXPECT_FALSE(w.physics().hasCharacter(e));
        w.step();
        EXPECT_TRUE(w.physics().hasCharacter(e));
        EXPECT_FALSE(w.physics().hasBody(e));
        EXPECT_EQ(w.physics().stats().characters, 1u);
        EXPECT_EQ(w.physics().stats().bodies, 0u);
        // Found by rays and overlaps (the inner body carries the entity)
        RayHit hit;
        ASSERT_TRUE(w.physics().raycast(0, Vec3(100, 1, 95), Vec3(100, 1, 105), hit));
        EXPECT_EQ(hit.kind, HitKind::Body);
        EXPECT_EQ(hit.entity, e);
        EXPECT_EQ(w.physics().overlapSphere(0, Vec3(100, 1, 100), 0.5), std::vector<Entity>{e});
        // Removed with its components, created again with them
        w.remove<CharacterBody>(e);
        w.step();
        EXPECT_FALSE(w.physics().hasCharacter(e));
        // Without CharacterBody it is a plain kinematic body
        EXPECT_TRUE(w.physics().hasBody(e));
        w.add<CharacterBody>(e);
        w.step();
        EXPECT_TRUE(w.physics().hasCharacter(e));
        EXPECT_FALSE(w.physics().hasBody(e));
        w.destroy(e);
        w.step();
        EXPECT_FALSE(w.physics().hasCharacter(e));
        EXPECT_EQ(w.physics().stats().characters, 0u);
    }
    {
        Pair p;
        const Entity e = clientCharacter(p.host(), Vec3(100, 0, 100));
        ASSERT_TRUE(p.peers.stepUntil([&]() { return p.onClient(e).valid(); }));
        p.peers.step(2);
        const Entity c = p.onClient(e);
        EXPECT_TRUE(p.host().physics().hasBody(e));
        EXPECT_FALSE(p.host().physics().hasCharacter(e));
        EXPECT_EQ(p.host().physics().bodyMotionType(e), MotionType::Kinematic);
        EXPECT_TRUE(p.client().physics().hasCharacter(c));
        EXPECT_FALSE(p.client().physics().hasBody(c));
        EXPECT_EQ(p.client().read<RigidBody>(c).type, MotionType::Dynamic);
    }
}

// C2, both roles (review): a client-owned character whose RigidBody is not Kinematic gets no forced body on the host
// (a data error the host logs; its owning client cannot tell and still moves its CharacterVirtual)
TEST(CharacterBody, RefusedClientOwnedType)
{
    Pair p;
    const Entity e                  = clientCharacter(p.host(), Vec3(100, 0, 100));
    p.host().get<RigidBody>(e).type = MotionType::Dynamic;
    ASSERT_TRUE(p.peers.stepUntil([&]() { return p.onClient(e).valid(); }));
    p.peers.step(2);
    EXPECT_FALSE(p.host().physics().hasBody(e));
    EXPECT_FALSE(p.host().physics().hasCharacter(e));
    EXPECT_TRUE(p.client().physics().hasCharacter(p.onClient(e)));
}

// C6b (review): Collider::layer Character on an entity without CharacterBody is not a character body: a static box with
// it is world geometry that a pass-through character (collideWithCharacters false) still collides with
TEST(CharacterBody, CharacterLayerWithoutCharacterBody)
{
    World w(characterSetup());
    const Entity box           = staticBox(w, Vec3(102, 1, 100), Vec3(0.5, 1, 2));
    w.get<Collider>(box).layer = CollisionLayer::Character;
    CharacterBody b;
    b.collideWithCharacters = false;
    const Entity e          = spawnCharacter(w, Vec3(100, 0, 100), b);
    walk(w, e, Vec3(2, 0, 0));
    w.step(90);
    EXPECT_LT(pos(w, e).x(), 101.5 - kRadius + 0.05);
}

// C2: a child, a Dynamic RigidBody, a triangle mesh, a trigger and invalid settings give no character (and no body)
TEST(CharacterBody, RefusedSetups)
{
    WorldSetup s      = characterSetup();
    s.collisionAssets = [](CollisionAssetList& l, const World& world)
    {
        characterAssets(l, world);
        CollisionMeshData tri;
        CollisionPart p;
        p.kind     = CollisionPart::Kind::TriangleMesh;
        p.vertices = {{0, 0, 0}, {1024, 0, 0}, {0, 0, 1024}};
        p.indices  = {0, 1, 2};
        tri.parts.push_back(p);
        l.add("test/triangle", tri);
    };
    World w(s);
    const Entity good   = spawnCharacter(w, Vec3(100, 0, 100));
    const Entity child  = spawnCharacter(w, Vec3(104, 0, 100));
    const Entity parent = spawnBox(w, Vec3(104, 5, 100), Vec3(0.5, 0.5, 0.5), MotionType::Kinematic);
    w.add<Parent>(child, Parent{parent});
    const Entity dynamic           = spawnCharacter(w, Vec3(108, 0, 100));
    w.get<RigidBody>(dynamic).type = MotionType::Dynamic;
    Collider mesh;
    mesh.shape            = ShapeType::Mesh;
    mesh.mesh             = "test/triangle";
    const Entity triangle = spawnCharacter(w, Vec3(112, 0, 100), CharacterBody{}, mesh);
    Collider trigger      = testCapsule();
    trigger.layer         = CollisionLayer::Trigger;
    const Entity sensor   = spawnCharacter(w, Vec3(116, 0, 100), CharacterBody{}, trigger);
    std::vector<Entity> invalid;
    for (int i = 0; i < 6; ++i)
    {
        CharacterBody b;
        switch (i)
        {
            case 0:
                b.mass = 0;
                break;
            case 1:
                b.maxStrength = -1;
                break;
            case 2:
                b.maxSlope = 2;
                break;
            case 3:
                b.stepHeight = std::nan("");
                break;
            case 4:
                b.stickDown = -0.1;
                break;
            default:
                b.velocity = Vec3(std::numeric_limits<double>::infinity(), 0, 0);
                break;
        }
        invalid.push_back(spawnCharacter(w, Vec3(120 + 4 * i, 0, 100), b));
    }
    w.step(2);
    EXPECT_TRUE(w.physics().hasCharacter(good));
    for (Entity e : std::vector<Entity>{child, dynamic, triangle, sensor})
    {
        EXPECT_FALSE(w.physics().hasCharacter(e));
        EXPECT_FALSE(w.physics().hasBody(e));
    }
    for (Entity e : invalid) EXPECT_FALSE(w.physics().hasCharacter(e));
    EXPECT_EQ(w.physics().stats().characters, 1u);
    // A refused character is not moved by the kinematic mover either
    walk(w, dynamic, Vec3(2, 0, 0));
    const Vec3 before = pos(w, dynamic);
    w.step();
    EXPECT_EQ(pos(w, dynamic), before);
}

// C5: the desired horizontal velocity is reached in one step on flat ground (y ignored), a jump's apex is the discrete
// v^2 / 2g - v dt / 2 within 2 %, gravityFactor scales gravity
TEST(CharacterBody, IntentToVelocity)
{
    World w(characterSetup());
    const Entity e = spawnCharacter(w, Vec3(100, 0, 100));
    w.step(10);
    EXPECT_EQ(body(w, e).ground, GroundState::OnGround);
    EXPECT_NEAR(pos(w, e).y(), 0, 0.03);
    walk(w, e, Vec3(3, 5, 0));
    const Vec3 p0 = pos(w, e);
    w.step();
    EXPECT_NEAR(body(w, e).velocity.x(), 3, 0.03);
    EXPECT_NEAR(body(w, e).velocity.y(), 0, 1e-3);
    EXPECT_NEAR(pos(w, e).x() - p0.x(), 3 * kDt, 1e-3);
    EXPECT_NEAR(pos(w, e).y(), p0.y(), 1e-3);
    walk(w, e, Vec3::Zero());
    w.step(5);
    for (double factor : {1.0, 0.5})
    {
        w.get<CharacterBody>(e).gravityFactor = factor;
        const double y0                       = pos(w, e).y();
        w.get<CharacterIntent>(e).jumpSpeed   = 5;
        double apex                           = y0;
        for (int i = 0; i < 200; ++i)
        {
            w.step();
            apex = std::max(apex, pos(w, e).y());
            EXPECT_EQ(w.read<CharacterIntent>(e).jumpSpeed, 0);  // consumed
        }
        const double g        = 9.81 * factor;
        const double expected = 25 / (2 * g) - 5 * kDt / 2;
        EXPECT_NEAR(apex - y0, expected, 0.02 * expected) << "gravityFactor " << factor;
        EXPECT_EQ(body(w, e).ground, GroundState::OnGround);
    }
}

// Ground state and ground entity: in the air, on the floor, on a 60-degree ramp (OnSteepGround), on a kinematic
// platform
TEST(CharacterBody, GroundStateWrittenBack)
{
    World w(characterSetup());
    const Entity air      = spawnCharacter(w, Vec3(100, 5, 100));
    const Entity platform = staticBox(w, Vec3(110, 0.5, 100), Vec3(2, 0.5, 2), MotionType::Kinematic);
    const Entity onTop    = spawnCharacter(w, Vec3(110, 1.0, 100));
    // On the 60-degree ramp's surface, 1 m into it (the surface height at x: (x - kObstacleX) tan 60): it slides down,
    // on steep ground, never on walkable ground while on the ramp
    const double rx    = kObstacleX + 1;
    const Entity steep = spawnCharacter(w, Vec3(rx, (rx - kObstacleX) * std::tan(kHalfTurn / 3) + 0.05, kRamp60Z));
    int steepSteps = 0, onGroundOnRamp = 0;
    w.addStepListener(
        [&]()
        {
            const GroundState g = body(w, steep).ground;
            if (g == GroundState::OnSteepGround) steepSteps++;
            if (g == GroundState::OnGround && pos(w, steep).x() > kObstacleX + 0.1) onGroundOnRamp++;
            return true;
        });
    w.step();
    EXPECT_EQ(body(w, air).ground, GroundState::InAir);
    EXPECT_LT(body(w, air).velocity.y(), 0);
    w.step(90);
    EXPECT_EQ(body(w, air).ground, GroundState::OnGround);
    EXPECT_NEAR(body(w, air).groundNormal.y(), 1, 1e-3);
    EXPECT_FALSE(body(w, air).groundEntity.valid());  // the floor plane is a world collider
    EXPECT_EQ(body(w, onTop).ground, GroundState::OnGround);
    EXPECT_EQ(body(w, onTop).groundEntity, platform);
    EXPECT_NEAR(pos(w, onTop).y(), 1.0, 0.03);
    EXPECT_GT(steepSteps, 3);
    EXPECT_EQ(onGroundOnRamp, 0);
    EXPECT_LT(pos(w, steep).x(), kObstacleX + 0.1);  // slid off
}

// Stairs and slopes: 0.3 m steps with stepHeight 0.4 are climbed, a 0.6 m block blocks, a 40-degree ramp is walked up,
// a 60-degree one is not
TEST(CharacterBody, StairsAndSlopes)
{
    World w(characterSetup());
    const Vec3 v(2, 0, 0);
    const Entity stairs = spawnCharacter(w, Vec3(kObstacleX - 1, 0, kStairsZ));
    const Entity block  = spawnCharacter(w, Vec3(kObstacleX - 1, 0, kBlockZ));
    const Entity ramp40 = spawnCharacter(w, Vec3(kObstacleX - 1, 0, kRamp40Z));
    const Entity ramp60 = spawnCharacter(w, Vec3(kObstacleX - 1, 0, kRamp60Z));
    for (Entity e : {stairs, block, ramp40, ramp60}) walk(w, e, v);
    w.step(120);  // 4 m (slower on the slopes)
    const double top = kStepRise * kSteps;
    EXPECT_NEAR(pos(w, stairs).y(), top, 0.05) << "x " << pos(w, stairs).x();
    EXPECT_GT(pos(w, stairs).x(), kObstacleX + kStepRun * kSteps);
    EXPECT_LT(pos(w, block).x(), kObstacleX - kRadius + 0.05);
    EXPECT_LT(pos(w, block).y(), 0.05);
    EXPECT_GT(pos(w, ramp40).y(), 1.0);
    EXPECT_LT(pos(w, ramp60).y(), 0.5);
}

// A character standing on a kinematic platform that the game moves along +x is carried with it (within 1 cm over 60
// steps)
TEST(CharacterBody, RidesKinematicPlatform)
{
    World w(characterSetup());
    const Entity platform = staticBox(w, Vec3(100, 0.5, 100), Vec3(2, 0.5, 2), MotionType::Kinematic);
    const Entity e        = spawnCharacter(w, Vec3(100, 1.0, 100));
    w.step(10);
    ASSERT_EQ(body(w, e).groundEntity, platform);
    const double x0 = pos(w, e).x(), p0 = pos(w, platform).x();
    for (int i = 1; i <= 60; ++i)
    {
        w.get<Transform>(platform).setPosition(Vec3(p0 + i * kDt, 0.5, 100));
        w.step();
    }
    EXPECT_NEAR(pos(w, e).x() - x0, pos(w, platform).x() - p0, 0.01);
    EXPECT_EQ(body(w, e).ground, GroundState::OnGround);
    EXPECT_NEAR(body(w, e).groundVelocity.x(), 1, 0.01);
}

// C10: a game move or teleport sets the character's position (the velocity stays unless the game clears it); a
// rotation-only write does not move it
TEST(CharacterBody, GameMoveAndTeleport)
{
    World w(characterSetup());
    const Entity e = spawnCharacter(w, Vec3(100, 0, 100));
    w.step(10);
    w.get<Transform>(e).teleport(Vec3(150, 3, 150), Quat::Identity());
    w.step();
    EXPECT_NEAR(pos(w, e).x(), 150, 1e-6);
    EXPECT_LT(pos(w, e).y(), 3);
    w.step(90);
    EXPECT_NEAR(pos(w, e).y(), 0, 0.03);
    EXPECT_EQ(body(w, e).ground, GroundState::OnGround);
    // The game's rotation is kept and does not move the character
    const Vec3 p = pos(w, e);
    w.get<Transform>(e).setRotation(Quat(AngleAxis(1.0, Vec3(0, 1, 0))));
    w.step();
    EXPECT_EQ(pos(w, e), p);
    EXPECT_NEAR(w.read<Transform>(e).rotation().angularDistance(Quat(AngleAxis(1.0, Vec3(0, 1, 0)))), 0, 1e-9);
    // A plain setPosition is a game move too
    w.get<Transform>(e).setPosition(Vec3(160, 0, 150));
    w.step();
    EXPECT_NEAR(pos(w, e).x(), 160, 1e-6);
}

// C5: a horizontal externalVelocity moves the character and decays by exp(-externalDamping t)
TEST(CharacterBody, ExternalVelocityDecays)
{
    World w(characterSetup());
    const Entity e = spawnCharacter(w, Vec3(100, 0, 100));
    w.step(10);
    w.get<CharacterBody>(e).externalVelocity = Vec3(4, 0, 0);
    const double x0                          = pos(w, e).x();
    w.step();
    EXPECT_NEAR(pos(w, e).x() - x0, 4 * kDt, 1e-3);
    EXPECT_NEAR(body(w, e).externalVelocity.x(), 4 * std::exp(-4 * kDt), 1e-9);
    EXPECT_NEAR(body(w, e).velocity.x(), 0, 1e-3);  // without the external part
    EXPECT_NEAR(w.physics().velocity(e).x(), 4 * std::exp(-4 * kDt), 1e-3);
    w.step(119);
    // The geometric sum of 4 dt e^(-4 dt k) over the 120 steps
    const double expected = 4 * kDt * (1 - std::exp(-4 * kDt * 120)) / (1 - std::exp(-4 * kDt));
    EXPECT_NEAR(pos(w, e).x() - x0, expected, 0.005);
    EXPECT_LT(body(w, e).externalVelocity.x(), 4 * std::exp(-7.9));
}

// C5b: a jump into a ceiling stops rising at once; a wall stops the speed into it
TEST(CharacterBody, CeilingStopsJump)
{
    World w(characterSetup());
    const Entity e = spawnCharacter(w, Vec3(100, 0, 100));
    staticBox(w, Vec3(100, 2.5 + 0.25, 100), Vec3(2, 0.25, 2));  // bottom at 2.5 m: 0.7 m above the head
    w.step(10);
    w.get<CharacterIntent>(e).jumpSpeed = 6;
    double top                          = 0;
    bool stopped                        = false;
    for (int i = 0; i < 60; ++i)
    {
        w.step();
        top = std::max(top, pos(w, e).y());
        if (pos(w, e).y() > 0.6 && body(w, e).velocity.y() <= 0) stopped = true;
        if (stopped) break;
    }
    EXPECT_TRUE(stopped);
    EXPECT_LT(top, 0.7 + 0.03);
    EXPECT_GT(top, 0.6);
}

TEST(CharacterBody, WallBlocksVelocity)
{
    World w(characterSetup());
    const Entity e = spawnCharacter(w, Vec3(100, 0, 100));
    staticBox(w, Vec3(102, 1.5, 100), Vec3(0.5, 1.5, 2));
    w.step(5);
    walk(w, e, Vec3(3, 0, 0));
    w.step(60);
    EXPECT_LT(pos(w, e).x(), 101.5 - kRadius + 0.03);
    EXPECT_NEAR(body(w, e).velocity.x(), 0, 0.05);
    EXPECT_NEAR(body(w, e).velocity.z(), 0, 0.05);
    EXPECT_EQ(body(w, e).ground, GroundState::OnGround);
}

// C4: the supporting plane is derived from the shape: a centred sphere pressed against a wall is not OnGround
TEST(CharacterBody, CentredShapeSupport)
{
    World w(characterSetup());
    Collider sphere;
    sphere.shape       = ShapeType::Sphere;
    sphere.halfExtents = Vec3(0.5, 0.5, 0.5);
    CharacterBody b;
    b.gravityFactor = 0;
    const Entity e  = spawnCharacter(w, Vec3(100, 3, 100), b, sphere);
    staticBox(w, Vec3(101.5, 3, 100), Vec3(0.5, 2, 2));
    walk(w, e, Vec3(2, 0, 0));
    w.step(30);
    EXPECT_GT(pos(w, e).x(), 100.4);
    EXPECT_NE(body(w, e).ground, GroundState::OnGround);
    EXPECT_NEAR(pos(w, e).y(), 3, 0.05);
    // On the floor it stands
    w.get<CharacterBody>(e).gravityFactor = 1;
    walk(w, e, Vec3::Zero());
    w.step(90);
    EXPECT_EQ(body(w, e).ground, GroundState::OnGround);
    EXPECT_NEAR(pos(w, e).y(), 0.5, 0.03);
}

// C6: collideWithCharacters flipped at run time: two host characters block, then pass; the host's forced body of a
// client-owned character follows the flag (Character / CharacterPassThrough)
TEST(CharacterBody, CollideWithCharactersChanged)
{
    {
        World w(characterSetup());
        const Entity a = spawnCharacter(w, Vec3(100, 0, 100));
        const Entity b = spawnCharacter(w, Vec3(103, 0, 100));
        w.step(5);
        walk(w, a, Vec3(2, 0, 0));
        w.step(60);
        EXPECT_LT(pos(w, a).x(), pos(w, b).x() - 2 * kRadius + 0.05);
        w.get<CharacterBody>(b).collideWithCharacters = false;
        w.step(90);
        EXPECT_GT(pos(w, a).x(), pos(w, b).x() + 1);
    }
    {
        Pair p;
        const Entity c = clientCharacter(p.host(), Vec3(103, 0, 100));
        const Entity a = spawnCharacter(p.host(), Vec3(100, 0, 100));
        ASSERT_TRUE(p.peers.stepUntil([&]() { return p.onClient(c).valid(); }));
        p.peers.step(5);
        walk(p.host(), a, Vec3(2, 0, 0));
        p.peers.step(60);
        EXPECT_LT(pos(p.host(), a).x(), 103 - 2 * kRadius + 0.05);
        // The owner clears the flag; the host's body of it follows
        p.client().get<CharacterBody>(p.onClient(c)).collideWithCharacters = false;
        p.peers.step(90);
        EXPECT_GT(pos(p.host(), a).x(), 104);
    }
}

// C8: a resting character marks no Transform and does not change CharacterBody over 60 steps
namespace
{
// C8: a resting character marks no Transform and keeps its CharacterBody over 60 steps
void expectIdle(World& w, Entity e, const char* where)
{
    w.step(30);
    const CharacterBody before = body(w, e);
    const Vec3 p               = pos(w, e);
    for (int i = 0; i < 60; ++i)
    {
        w.step();
        const std::vector<uint32_t>& changed = w.changedTransforms();
        EXPECT_EQ(std::count(changed.begin(), changed.end(), e.index), 0) << where << ", step " << i;
    }
    EXPECT_EQ(pos(w, e), p) << where;
    EXPECT_EQ(body(w, e).velocity, before.velocity) << where;
    EXPECT_EQ(body(w, e).groundNormal, before.groundNormal) << where;
    EXPECT_EQ(body(w, e).ground, before.ground) << where;
}
}  // namespace

// Regression (review): an idle character crept down every walkable slope (Jolt projects gravity onto the ground; the
// mover had no sample listener), so C8 held only on flat ground: flat, a 30-degree ramp and sloped height-field terrain
TEST(CharacterBody, IdleWritesNothing)
{
    {
        World w(characterSetup());
        expectIdle(w, spawnCharacter(w, Vec3(100, 0, 100)), "flat");
    }
    {
        World w(characterSetup());
        const double x = kObstacleX + 2;
        expectIdle(w, spawnCharacter(w, Vec3(x, 2 * std::tan(3.14159265358979323846 / 6) + 0.05, kRamp30Z)), "ramp30");
    }
    {
        World w(hookSetup(periodic4096Hook));
        const double x = 37, z = 53;
        expectIdle(w, spawnCharacter(w, Vec3(x, w.terrainHeight(0, x, z) + 0.05, z)), "terrain");
    }
    {
        // Regression (review): a knockback's exponential decay never reached zero, so after one the idle character slid
        // down the ramp (the listener allows sliding while there is external velocity) and wrote every step
        World w(characterSetup());
        const double x = kObstacleX + 2;
        const Entity e = spawnCharacter(w, Vec3(x, 2 * std::tan(3.14159265358979323846 / 6) + 0.05, kRamp30Z));
        w.step(30);
        w.ownerImpulse(e, Vec3(0, 0, 70 * 0.5));
        w.step(600);
        expectIdle(w, e, "ramp30 after a knockback");
    }
}

// Regression (review): a character collided with the solid kinematic child bodies of its own subtree (re-placed only
// after the mover), and an overlapping child propelled it (22 m in 120 steps)
TEST(CharacterBody, IgnoresOwnChildBodies)
{
    World w(characterSetup());
    const Entity e     = spawnCharacter(w, Vec3(100, 0, 100));
    const Entity child = spawnBox(w, Vec3(100, 1, 100), Vec3(0.3, 0.3, 0.3), MotionType::Kinematic);
    w.add<Parent>(child, Parent{e});
    LocalTransform local;
    local.position = Vec3(0.2, 1, 0);
    w.add<LocalTransform>(child, local);
    w.step(120);
    EXPECT_LT((pos(w, e) - Vec3(100, 0, 100)).norm(), 0.01);
}

// Regression (review): Collider + RigidBody + CharacterBody without a CharacterIntent created a character that never
// moved, without a log line: a missing intent is a zero intent (it falls and lands)
TEST(CharacterBody, MovesWithoutIntent)
{
    World w(characterSetup());
    const Entity e = spawnCharacter(w, Vec3(100, 2, 100));
    w.remove<CharacterIntent>(e);
    w.step(90);
    EXPECT_NEAR(pos(w, e).y(), 0, 0.02);
    EXPECT_EQ(body(w, e).ground, GroundState::OnGround);
}

// C9: a character on a chunk whose colliders are not built (an asynchronous streaming world, the hook latched) is held:
// no movement and no gravity until the chunk is delivered (moverHolds counted); then it lands on the terrain
TEST(CharacterBody, HeldOnMissingColliders)
{
    World w(streamingHookSetup(latchedHook));
    const Vec3 p(1000, 0, 1000);
    const ChunkId c = w.chunkAt(0, p.x(), p.z());
    Entity e;
    Vec3 start;
    {
        ScopedLatch latch;
        e = w.createIn(0);
        w.get<Transform>(e).teleport(Vec3(p.x(), w.terrainHeight(0, p.x(), p.z()) + 2, p.z()), Quat::Identity());
        w.add<Player>(e);
        makeCharacter(w, e);
        start = pos(w, e);
        for (int i = 0; i < 5; ++i) w.step();
        EXPECT_FALSE(w.residency().ready(c));
        EXPECT_TRUE(w.physics().hasCharacter(e));
        EXPECT_EQ(pos(w, e), start);
        EXPECT_GE(w.physics().stats().characterHolds, 5u);
        EXPECT_GE(w.residency().stats().moverHolds, 5u);
    }
    for (int i = 0; i < 400 && !w.residency().ready(c); ++i)
    {
        w.terrain().streamingPool().waitIdleFor(0.01);
        w.step();
    }
    ASSERT_TRUE(w.residency().ready(c));
    const uint64_t holds = w.physics().stats().characterHolds;
    w.step(60);
    EXPECT_EQ(w.physics().stats().characterHolds, holds);
    const double h = w.terrainHeight(0, pos(w, e).x(), pos(w, e).z());
    EXPECT_NEAR(pos(w, e).y(), h, 0.1);
    EXPECT_EQ(body(w, e).ground, GroundState::OnGround);
}

// S24 arrival of a character player (an asynchronous streaming world): held while its island loads, then placed at the
// target, where it lands on the terrain (never below it)
TEST(CharacterBody, ArrivalHoldsCharacter)
{
    World w(streamingHookSetup(periodic4096Hook));
    const Entity e = w.createIn(0);
    w.get<Transform>(e).teleport(Vec3(1000, w.terrainHeight(0, 1000, 1000), 1000), Quat::Identity());
    w.add<Player>(e);
    makeCharacter(w, e);
    ASSERT_TRUE(w.completeResidency());
    w.step(5);
    ASSERT_TRUE(w.physics().hasCharacter(e));
    const Vec3 target(3000, w.terrainHeight(0, 3000, 3000) + 1, 3000);
    ASSERT_TRUE(w.requestArrival(e, 0, target));
    int held = 0;
    for (int i = 0; i < 600 && w.has<PendingTransition>(e); ++i)
    {
        if (w.heldRoot(e)) held++;
        w.terrain().streamingPool().waitIdleFor(0.01);
        w.step();
    }
    ASSERT_FALSE(w.has<PendingTransition>(e));
    EXPECT_GT(held, 0);
    EXPECT_NEAR(pos(w, e).x(), 3000, 0.5);
    double lowest = 1e9;
    for (int i = 0; i < 60; ++i)
    {
        w.step();
        lowest = std::min(lowest, pos(w, e).y() - w.terrainHeight(0, pos(w, e).x(), pos(w, e).z()));
    }
    EXPECT_GT(lowest, -0.05);
    EXPECT_EQ(body(w, e).ground, GroundState::OnGround);
}

// C11: a save right after the load equals the loaded bytes (the character is created in the first phase 5); the walk
// continues within tolerance
TEST(CharacterBody, SaveLoadRecreates)
{
    World a(characterSetup());
    const Entity e = spawnCharacter(a, Vec3(100, 3, 100));
    walk(a, e, Vec3(2, 0, 0));
    a.step(20);
    const std::vector<uint8_t> blob = a.save();
    World b(characterSetup());
    b.load(blob);
    EXPECT_EQ(b.save(), blob);
    Entity loaded;
    b.registry().view<const CharacterBody>().each([&](Entity x, const CharacterBody&) { loaded = x; });
    ASSERT_TRUE(loaded.valid());
    EXPECT_FALSE(b.physics().hasCharacter(loaded));
    EXPECT_EQ(body(b, loaded).velocity, body(a, e).velocity);
    a.step(60);
    b.step(60);
    EXPECT_TRUE(b.physics().hasCharacter(loaded));
    EXPECT_NEAR(pos(b, loaded).x(), pos(a, e).x(), 0.01);
    EXPECT_NEAR(pos(b, loaded).y(), pos(a, e).y(), 0.01);
    EXPECT_EQ(body(b, loaded).ground, body(a, e).ground);
}

// Unloaded into its chunk's group: the character goes; reloaded: it comes back
TEST(CharacterBody, UnloadAndReload)
{
    World w(characterSetup());
    const Entity e = spawnCharacter(w, Vec3(100, 0, 100));
    w.step(2);
    ASSERT_TRUE(w.physics().hasCharacter(e));
    const ChunkId chunk = w.chunkAt(0, 100, 100);
    w.unloadNow(e, chunk);
    w.step();
    EXPECT_FALSE(w.physics().hasCharacter(e));
    EXPECT_EQ(w.physics().stats().characters, 0u);
    w.reloadChunkNow(chunk);
    Entity r;
    w.registry().view<const CharacterBody>().each([&](Entity x, const CharacterBody&) { r = x; });
    ASSERT_TRUE(r.valid());
    w.step();
    EXPECT_TRUE(w.physics().hasCharacter(r));
}

// C4: moveToSpace recreates the character in the other space's system; it lands on that floor
TEST(CharacterBody, MovesBetweenSpaces)
{
    World w(characterSetup(2));
    const Entity e = spawnCharacter(w, Vec3(100, 0, 100));
    w.step(5);
    EXPECT_FALSE(w.physics().spaceCreated(1));
    w.moveToSpace(e, 1, Vec3(20, 2, 20), Quat::Identity());
    w.step();
    EXPECT_TRUE(w.physics().spaceCreated(1));
    EXPECT_TRUE(w.physics().hasCharacter(e));
    RayHit hit;
    EXPECT_FALSE(w.physics().raycast(0, Vec3(100, 1, 95), Vec3(100, 1, 105), hit));
    w.step(90);
    EXPECT_NEAR(pos(w, e).y(), 0, 0.03);
    EXPECT_EQ(body(w, e).ground, GroundState::OnGround);
    ASSERT_TRUE(w.physics().raycast(1, Vec3(20, 1, 15), Vec3(20, 1, 25), hit));
    EXPECT_EQ(hit.entity, e);
}

// Regression (CodeRabbit): a space transfer recreated the character before its settings were checked, so a zero mass
// reached Jolt; it waits in the old space and transfers in the step the settings are valid again
TEST(CharacterBody, TransferWaitsForValidSettings)
{
    World w(characterSetup(2));
    const Entity e = spawnCharacter(w, Vec3(100, 0, 100));
    w.step(5);
    w.get<CharacterBody>(e).mass = 0;
    w.moveToSpace(e, 1, Vec3(20, 2, 20), Quat::Identity());
    w.step(3);
    EXPECT_FALSE(w.physics().spaceCreated(1));
    w.get<CharacterBody>(e).mass = 70;
    w.step();
    EXPECT_TRUE(w.physics().spaceCreated(1));
    EXPECT_TRUE(w.physics().hasCharacter(e));
}

// Regression (CodeRabbit): a space transfer to a non-finite position removed the character and never created it again;
// it waits until the position is finite
TEST(CharacterBody, TransferWaitsForFinitePosition)
{
    World w(characterSetup(2));
    const Entity e = spawnCharacter(w, Vec3(100, 0, 100));
    w.step(5);
    w.moveToSpace(e, 1, Vec3(std::nan(""), 2, 20), Quat::Identity());
    w.step(2);
    EXPECT_TRUE(w.physics().hasCharacter(e));
    w.get<Transform>(e).setPosition(Vec3(20, 2, 20));
    w.step();
    EXPECT_TRUE(w.physics().hasCharacter(e));
    EXPECT_TRUE(w.physics().spaceCreated(1));
}

// Regression (CodeRabbit): a NaN written into the Transform was kept as the last written pose (the holds then checked
// no chunks and the Transform stayed NaN); the last accepted pose is restored
TEST(CharacterBody, NonFinitePositionRestored)
{
    World w(characterSetup());
    const Entity e = spawnCharacter(w, Vec3(100, 0, 100));
    w.step(10);
    const Vec3 p = pos(w, e);
    w.get<Transform>(e).setPosition(Vec3(std::nan(""), 0, 100));
    w.step(2);
    EXPECT_TRUE(pos(w, e).allFinite());
    EXPECT_NEAR((pos(w, e) - p).norm(), 0, 1e-6);
}

// Regression (CodeRabbit): Jolt keeps the cached ground velocity when the ground body is gone, so an idle character was
// carried one more step by a destroyed moving platform
TEST(CharacterBody, RemovedPlatformCarriesNothing)
{
    World w(characterSetup());
    const Entity platform = staticBox(w, Vec3(100, 0.5, 100), Vec3(2, 0.5, 2), MotionType::Kinematic);
    const Entity e        = spawnCharacter(w, Vec3(100, 1.0, 100));
    w.step(10);
    for (int i = 1; i <= 30; ++i)
    {
        w.get<Transform>(platform).setPosition(Vec3(100 + i * 5 * kDt, 0.5, 100));
        w.step();
    }
    ASSERT_NEAR(body(w, e).groundVelocity.x(), 5, 0.05);
    const double x = pos(w, e).x();
    w.destroy(platform);
    w.step();
    EXPECT_NEAR(pos(w, e).x(), x, 1e-6);
}

// Regression (CodeRabbit): a finite desired velocity of 1e24 gave an endpoint whose chunk index overflowed; the
// commanded velocity is clamped to kMaxCharacterSpeed
TEST(CharacterBody, HugeIntentClamped)
{
    World w(characterSetup());
    const Entity e = spawnCharacter(w, Vec3(100, 0, 100));
    w.step(5);
    for (double x : {1e24, 1e200})
    {
        walk(w, e, Vec3(x, 0, 0));
        const Vec3 p = pos(w, e);
        w.step();
        EXPECT_TRUE(pos(w, e).allFinite()) << x;
        EXPECT_LE((pos(w, e) - p).norm(), kMaxCharacterSpeed * kDt + 1e-6) << x;
        // Regression (CodeRabbit): the norm of 1e200 overflowed and the clamp zeroed the velocity: it still moves
        EXPECT_GT(pos(w, e).x() - p.x(), 0.01) << x;
        walk(w, e, Vec3::Zero());
        w.get<Transform>(e).setPosition(Vec3(100, 0, 100));
        w.step(5);
    }
}

// Regression (CodeRabbit): ownerImpulse stored an infinite velocity (DBL_MAX / 0.5 kg) and the mover refused the
// character from then on; an impulse whose result exceeds kMaxCharacterSpeed changes nothing
TEST(CharacterBody, OwnerImpulseRefusesOverflow)
{
    World w(characterSetup());
    CharacterBody b;
    b.mass         = 0.5;
    const Entity e = spawnCharacter(w, Vec3(100, 0, 100), b);
    w.step(5);
    const CharacterBody before = body(w, e);
    w.ownerImpulse(e, Vec3(0, std::numeric_limits<double>::max(), 0));
    EXPECT_EQ(body(w, e).velocity, before.velocity);
    EXPECT_EQ(body(w, e).externalVelocity, before.externalVelocity);
    w.step();
    EXPECT_TRUE(w.physics().hasCharacter(e));
}

// Regression (CodeRabbit): the impulse check tested the vertical part alone, so 400 m/s up on a character already at
// 400 m/s sideways was stored and the mover refused the whole velocity from then on; the complete result is checked
TEST(CharacterBody, ImpulseBeyondTheLimit)
{
    World w(characterSetup());
    const Entity e = spawnCharacter(w, Vec3(100, 0, 100));
    w.step(5);
    CharacterBody b = body(w, e);
    b.velocity      = Vec3(400, 0, 0);
    EXPECT_FALSE(addCharacterImpulse(b, Vec3(0, 70 * 400, 0)));
    EXPECT_EQ(b.velocity, Vec3(400, 0, 0));
    EXPECT_TRUE(addCharacterImpulse(b, Vec3(0, 70 * 10, 0)));
}

// Regression (CodeRabbit): a client reported no active characters (the inner bodies were counted on the host only)
TEST(CharacterBody, ClientCountsActiveCharacters)
{
    Pair p;
    const Entity e = clientCharacter(p.host(), Vec3(100, 0, 100));
    ASSERT_TRUE(p.peers.stepUntil([&]() { return p.onClient(e).valid(); }));
    p.peers.step(3);
    EXPECT_EQ(p.client().physics().stats().active, 1u);
}

// C6: two NPCs walking into each other stop (or push) and stay apart; with collideWithCharacters false they pass
TEST(CharacterBody, CharacterVsCharacter)
{
    for (bool collide : {true, false})
    {
        World w(characterSetup());
        CharacterBody b;
        b.collideWithCharacters = collide;
        const Entity l          = spawnCharacter(w, Vec3(100, 0, 100), b);
        const Entity r          = spawnCharacter(w, Vec3(104, 0, 100), b);
        w.step(5);
        walk(w, l, Vec3(2, 0, 0));
        walk(w, r, Vec3(-2, 0, 0));
        double closest = 1e9;
        for (int i = 0; i < 120; ++i)
        {
            w.step();
            closest = std::min(closest, std::abs(pos(w, r).x() - pos(w, l).x()));
        }
        if (collide)
        {
            EXPECT_GT(closest, 2 * kRadius - 0.05);
            EXPECT_LT(pos(w, l).x(), pos(w, r).x());
        }
        else
            EXPECT_GT(pos(w, l).x(), pos(w, r).x() + 2);
    }
}

// The host's character pushes a 20 kg box with Jolt's impulses (clamped to maxStrength * dt per contact solve, several
// per update: within 4 maxStrength * dt per step); with maxStrength 0 it cannot (its inner body never penetrates)
TEST(CharacterBody, PushesDynamicBox)
{
    for (double strength : {100.0, 0.0})
    {
        World w(characterSetup());
        CharacterBody b;
        b.maxStrength    = strength;
        const Entity e   = spawnCharacter(w, Vec3(100, 0, 100), b);
        const Entity box = spawnBox(w, Vec3(101.5, 0.5, 100), Vec3(0.5, 0.5, 0.5), MotionType::Dynamic, 20);
        w.step(20);
        const double x0 = pos(w, box).x();
        walk(w, e, Vec3(1.5, 0, 0));
        double previous = 0, worst = 0;
        for (int i = 0; i < 90; ++i)
        {
            w.step();
            const double v = w.read<RigidBody>(box).linearVelocity.x();
            worst          = std::max(worst, v - previous);
            previous       = v;
        }
        if (strength > 0)
        {
            EXPECT_GT(pos(w, box).x(), x0 + 0.5);
            EXPECT_LE(worst, 4 * strength * kDt / 20);
            EXPECT_GT(pos(w, e).x(), 100.8);
        }
        else
        {
            EXPECT_NEAR(pos(w, box).x(), x0, 0.01);
            EXPECT_LT(pos(w, e).x(), 101 - kRadius + 0.05);
        }
    }
}

// A heavy box dropped onto a standing character lands on its inner body; ContactEvent {character, box} reaches both
// game objects (a light or slow box is stopped by the character's own impulses before it touches the inner body)
TEST(CharacterBody, BoxHitsCharacter)
{
    World w(characterSetup());
    const Entity chr = w.spawn<Toucher>(Vec3(100, 0, 100), testCapsule(), rigidBody(MotionType::Kinematic, 70),
                                        CharacterBody{}, CharacterIntent{});
    const Entity box =
        w.spawn<Toucher>(Vec3(100, 4, 100), boxCollider(Vec3(0.25, 0.25, 0.25)), rigidBody(MotionType::Dynamic, 50));
    w.step(60);
    ASSERT_TRUE(w.physics().hasCharacter(chr));
    EXPECT_GE(w.read<ContactCount>(chr).contacts, 1u);
    EXPECT_GE(w.read<ContactCount>(box).contacts - w.read<ContactCount>(box).worldContacts, 1u);
    // On the character's head or slid off it, never through it
    EXPECT_TRUE(pos(w, box).y() > kHeight || std::abs(pos(w, box).x() - 100) > kRadius) << pos(w, box).transpose();
    EXPECT_NEAR(pos(w, chr).y(), 0, 0.03);
}

// A host-owned character's inner body and a client-owned character's forced body enter a Trigger sensor: ContactEvent
// on the host
TEST(CharacterBody, EntersTrigger)
{
    Pair p;
    World& w             = p.host();
    Collider zone        = boxCollider(Vec3(1, 1, 1));
    zone.layer           = CollisionLayer::Trigger;
    const Entity sensor  = w.spawn<Toucher>(Vec3(103, 1, 100), zone, rigidBody(MotionType::Static));
    const Entity npc     = spawnCharacter(w, Vec3(100, 0, 100));
    const Entity remote  = clientCharacter(w, Vec3(100, 0, 110));
    const Entity sensor2 = w.spawn<Toucher>(Vec3(103, 1, 110), zone, rigidBody(MotionType::Static));
    ASSERT_TRUE(p.peers.stepUntil([&]() { return p.onClient(remote).valid(); }));
    p.peers.step(2);
    walk(w, npc, Vec3(3, 0, 0));
    // player_control writes the player's intent from PlayerInput (moveSpeed 5)
    p.client().get<PlayerInput>(p.onClient(remote)).move = Vec3(0.6, 0, 0);
    p.peers.step(90);
    EXPECT_GE(w.read<ContactCount>(sensor).contacts, 1u);
    EXPECT_GE(w.read<ContactCount>(sensor2).contacts, 1u);
}

// S22: a terrain edit raises the ground under a standing character: it ends on top, never below
TEST(CharacterBody, TerrainRaisedUnderCharacter)
{
    World w(hookSetup(periodic4096Hook));
    w.setStreamingSynchronous(true);
    const double x = 1000, z = 1000;
    const Entity e = spawnCharacter(w, Vec3(x, w.terrainHeight(0, x, z) + 0.5, z));
    w.step(60);
    EXPECT_EQ(body(w, e).ground, GroundState::OnGround);
    TerrainBrush b;
    b.op       = TerrainBrush::Add;
    b.center   = Vec3(x, 0, z);
    b.radius   = 6;
    b.strength = 1.5;
    w.editTerrain(0, b);
    double lowest = 1e9;
    for (int i = 0; i < 60; ++i)
    {
        w.step();
        lowest = std::min(lowest, pos(w, e).y() - w.terrainHeight(0, pos(w, e).x(), pos(w, e).z()));
    }
    EXPECT_GT(lowest, -0.05);
    EXPECT_NEAR(pos(w, e).y(), w.terrainHeight(0, pos(w, e).x(), pos(w, e).z()), 0.05);
}

// Regression (review): any edit of the space lifted every character whose feet were below the height field onto it;
// only characters over the edited samples are checked. A character 1 m below the surface (held there by a static box,
// as inside a site asset) stays when an edit far away is applied
TEST(CharacterBody, TerrainLiftOnlyUnderTheEdit)
{
    World w(hookSetup(periodic4096Hook));
    w.setStreamingSynchronous(true);
    const double x = 1000, z = 1000, h = w.terrainHeight(0, x, z);
    spawnBox(w, Vec3(x, h - 1.5, z), Vec3(2, 0.5, 2), MotionType::Static);
    const Entity e = spawnCharacter(w, Vec3(x, h - 1, z));
    w.step(30);
    const double y = pos(w, e).y();
    EXPECT_LT(y, h - 0.9);
    TerrainBrush b;
    b.op       = TerrainBrush::Add;
    b.center   = Vec3(x + 100, 0, z);
    b.radius   = 6;
    b.strength = 1.5;
    w.editTerrain(0, b);
    w.step(30);
    EXPECT_NEAR(pos(w, e).y(), y, 0.01);
}

// C4b: a world whose only physics entities are characters still runs Jolt's update (sensors and contacts of characters)
TEST(CharacterBody, OnlyCharactersUpdate)
{
    WorldSetup s = characterSetup();
    s.profiling  = true;
    World w(s);
    spawnCharacter(w, Vec3(100, 0, 100));
    w.step(3);
    EXPECT_EQ(w.physics().stats().bodies, 0u);
    double ms = 0;
    ASSERT_TRUE(w.profiler().lastSample(w.profiler().scope("physics/update"), ms));
    EXPECT_GT(ms, 0);
    EXPECT_EQ(w.physics().stats().active, 1u);
}

// C4b: maxBodies full: no character (counted in overflows), created after a body is removed
TEST(CharacterBody, InnerBodyOverflow)
{
    WorldSetup s               = characterSetup();
    s.collisionAssets          = nullptr;
    s.config.physics.maxBodies = 3;  // the floor plane and two boxes
    World w(s);
    spawnBox(w, Vec3(110, 0.5, 100), Vec3(0.5, 0.5, 0.5), MotionType::Static);
    const Entity box = spawnBox(w, Vec3(120, 0.5, 100), Vec3(0.5, 0.5, 0.5), MotionType::Static);
    w.step();
    const Entity e = spawnCharacter(w, Vec3(100, 0, 100));
    const Entity f = spawnCharacter(w, Vec3(104, 0, 100));
    w.step(3);
    EXPECT_FALSE(w.physics().hasCharacter(e));
    EXPECT_FALSE(w.physics().hasCharacter(f));
    EXPECT_GE(w.physics().stats().overflows, 1u);
    // One freed body: the first character (by index) is created, the second still does not fit
    w.destroy(box);
    w.step(2);
    EXPECT_TRUE(w.physics().hasCharacter(e));
    EXPECT_FALSE(w.physics().hasCharacter(f));
    // Regression (review): after a removal the second character was retried (and counted) in every step, because the
    // freed flag was only cleared while a chunk was incomplete
    const uint64_t overflows = w.physics().stats().overflows;
    w.step(20);
    EXPECT_EQ(w.physics().stats().overflows, overflows);
}

// character_move (the kinematic mover) skips entities with CharacterBody
TEST(CharacterBody, KinematicMoverSkipsCharacterBody)
{
    World w(characterSetup());
    const Entity plain = w.createIn(0);
    w.add<CharacterIntent>(plain);
    const Entity tagged = w.createIn(0);
    w.add<CharacterIntent>(tagged);
    w.add<CharacterBody>(tagged);  // no Collider: no character either
    for (Entity e : {plain, tagged})
    {
        w.get<Transform>(e).teleport(Vec3(100, 0, 100), Quat::Identity());
        walk(w, e, Vec3(2, 0, 0));
    }
    w.step(30);
    EXPECT_NEAR(pos(w, plain).x(), 101, 1e-6);
    EXPECT_EQ(pos(w, tagged).x(), 100);
}

// C7: 120 steps of 10 characters among 30 boxes give the same world with 1 and 3 threads
namespace
{
uint64_t crowdHash(int threads)
{
    WorldSetup s    = characterSetup();
    s.workerThreads = threads;
    World w(s);
    for (int i = 0; i < 30; ++i) spawnBox(w, Vec3(100 + (i % 6) * 1.3, 0.5, 100 + (i / 6) * 1.3));
    for (int i = 0; i < 10; ++i)
    {
        const double a = 0.628 * i;
        const Entity e = spawnCharacter(w, Vec3(103 + 6 * std::cos(a), 0, 103 + 6 * std::sin(a)));
        walk(w, e, Vec3(-2 * std::cos(a), 0, -2 * std::sin(a)));
    }
    w.step(120);
    return w.hash();
}
}  // namespace

TEST(CharacterDeterminism, ThreadCountIndependent)
{
    EXPECT_EQ(crowdHash(1), crowdHash(3));
}

// C12: a template with floorPlane false has no collision plane: a character falls below 0 (its terrainHeight stays 0)
TEST(CharacterBody, FloorPlaneOff)
{
    WorldSetup s                          = characterSetup(2);
    s.config.spaceTemplates[1].floorPlane = false;
    World w(s);
    const Entity on  = spawnCharacter(w, Vec3(100, 1, 100));
    const Entity off = spawnCharacter(w, Vec3(100, 1, 100), CharacterBody{}, testCapsule(), 1);
    w.step(60);
    EXPECT_NEAR(pos(w, on).y(), 0, 0.03);
    EXPECT_LT(pos(w, off).y(), -2);
    EXPECT_EQ(body(w, off).ground, GroundState::InAir);
    EXPECT_EQ(w.terrainHeight(1, 100, 100), 0);
    RayHit hit;
    EXPECT_FALSE(w.physics().raycast(1, Vec3(50, 1, 50), Vec3(50, -1, 50), hit));
    // Host and clients agree through the collision hash
    WorldSetup plain = characterSetup(2);
    World other(plain);
    EXPECT_NE(collisionHash(w), collisionHash(other));
}

// C15 (host half): ownerImpulse on a host-owned character: the vertical part lifts it, the horizontal part moves it
// sideways over several steps through externalVelocity
TEST(CharacterBody, OwnerImpulseHostCharacter)
{
    World w(characterSetup());
    const Entity e = spawnCharacter(w, Vec3(100, 0, 100));
    w.step(10);
    w.ownerImpulse(e, Vec3(70 * 3, 70 * 4, 0));  // 70 kg: 3 m/s sideways, 4 m/s up
    EXPECT_NEAR(body(w, e).velocity.y(), 4, 1e-9);
    EXPECT_NEAR(body(w, e).externalVelocity.x(), 3, 1e-9);
    double apex = 0;
    for (int i = 0; i < 20; ++i)
    {
        w.step();
        apex = std::max(apex, pos(w, e).y());
    }
    EXPECT_GT(apex, 0.6);
    w.step(100);
    EXPECT_GT(pos(w, e).x(), 100.5);
    EXPECT_NEAR(pos(w, e).y(), 0, 0.03);
    EXPECT_EQ(body(w, e).ground, GroundState::OnGround);
}
