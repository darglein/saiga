/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// Characters over the network (docs/engine_design.md §11 "Clients" and "Pushing"; S29b): the client's proxies of the
// replicated bodies around its players and characters (C13), PushImpulse (C14) and ownerImpulse on client-owned
// characters through OwnerCommand kImpulse (C15). A host and a client over loopback on the character setup.

#include "saiga/engine/components/Parent.h"
#include "saiga/engine/components/RenderPose.h"
#include "saiga/engine/net/EngineMessages.h"
#include "saiga/engine/net/InterpolationSystem.h"
#include "saiga/engine/net/LoopbackTransport.h"
#include "saiga/engine/net/Replication.h"
#include "saiga/engine/physics/PhysicsWorld.h"
#include "saiga/engine/world/World.h"

#include "gtest/gtest.h"

#include <cmath>
#include <functional>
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
const Vec3& pos(const World& w, Entity e)
{
    return w.read<Transform>(e).position();
}

// The character setup with the client physics radius of every template
WorldSetup netSetup(double clientPhysicsRadius = 50, int spaces = 1)
{
    WorldSetup s = characterSetup(spaces);
    for (SpaceTemplate& t : s.config.spaceTemplates) t.clientPhysicsRadius = clientPhysicsRadius;
    return s;
}

// A host + client pair, the client joined
struct Pair
{
    WorldNetTest::NetPeers peers;
    explicit Pair(const WorldSetup& setup = netSetup()) : peers(setup)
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
    // Steps until the entity exists on the client
    Entity arrive(Entity hostEntity)
    {
        EXPECT_TRUE(peers.stepUntil([&]() { return onClient(hostEntity).valid(); }));
        return onClient(hostEntity);
    }
};

// A client-owned character player of peer 1 (spawned on the host)
Entity clientCharacter(World& host, const Vec3& p, const CharacterBody& b = CharacterBody{}, SpaceId space = 0)
{
    const Entity e = host.createIn(space);
    host.get<Transform>(e).teleport(p, Quat::Identity());
    Player player;
    player.peer = 1;
    host.add<Player>(e, player);
    host.add<PlayerInput>(e);
    host.setOwner(e, 1);
    makeCharacter(host, e, b);
    return e;
}

// On the owning client: the player's input (player_control writes the intent: move * Player::moveSpeed, 5 m/s)
void steer(World& client, Entity e, const Vec3& move)
{
    client.get<PlayerInput>(e).move = move;
}
}  // namespace

// ---- proxies (C13)

// A proxy is created inside clientPhysicsRadius of the client's player, kept within the 16 m hysteresis, removed beyond
TEST(Proxy, WithinRadius)
{
    Pair p;
    const Entity c   = clientCharacter(p.host(), Vec3(100, 0, 100));
    const Entity box = spawnBox(p.host(), Vec3(140, 0.5, 100), Vec3(0.5, 0.5, 0.5), MotionType::Kinematic);
    const Entity cb  = p.arrive(box);
    p.arrive(c);
    p.peers.step(12);
    EXPECT_TRUE(p.client().physics().hasProxy(cb));
    EXPECT_FALSE(p.client().physics().hasProxy(p.onClient(c)));  // its own character: a CharacterVirtual
    EXPECT_FALSE(p.host().physics().hasProxy(box));              // the host simulates its bodies
    EXPECT_EQ(p.client().physics().stats().proxies, 1u);
    // 60 m: beyond the radius, within the hysteresis
    p.host().get<Transform>(box).setPosition(Vec3(160, 0.5, 100));
    p.peers.step(12);
    EXPECT_TRUE(p.client().physics().hasProxy(cb));
    // 70 m: removed
    p.host().get<Transform>(box).setPosition(Vec3(170, 0.5, 100));
    p.peers.step(12);
    EXPECT_FALSE(p.client().physics().hasProxy(cb));
    // 55 m: not created again (beyond the radius)
    p.host().get<Transform>(box).setPosition(Vec3(155, 0.5, 100));
    p.peers.step(12);
    EXPECT_FALSE(p.client().physics().hasProxy(cb));
    p.host().get<Transform>(box).setPosition(Vec3(145, 0.5, 100));
    p.peers.step(12);
    EXPECT_TRUE(p.client().physics().hasProxy(cb));
    // The client's rays find it (the proxy carries the entity)
    RayHit hit;
    ASSERT_TRUE(p.client().physics().raycast(0, Vec3(145, 3, 100), Vec3(145, -1, 100), hit));
    EXPECT_EQ(hit.kind, HitKind::Body);
    EXPECT_EQ(hit.entity, cb);
}

// The proxy's pose is the entity's RenderPose of the same step; its velocity the forward difference of two peeks; a
// snap (a host teleport) gives zero velocity
TEST(Proxy, OnRenderPoseTimeline)
{
    Pair p;
    p.arrive(clientCharacter(p.host(), Vec3(100, 0, 100)));
    const Entity box = spawnBox(p.host(), Vec3(110, 0.5, 100), Vec3(0.5, 0.5, 0.5), MotionType::Kinematic);
    const Entity cb  = p.arrive(box);
    int compared = 0, moving = 0, snaps = 0;
    Vec3 previous = Vec3::Zero();
    for (int i = 0; i < 60; ++i)
    {
        if (i == 40)
            p.host().get<Transform>(box).teleport(Vec3(110, 0.5, 120), Quat::Identity());
        else
            p.host().get<Transform>(box).setPosition(pos(p.host(), box) + Vec3(0.05, 0, 0));
        p.peers.step();
        Vec3 position, linear, angular;
        Quat rotation;
        if (!p.client().physics().proxyPose(cb, position, rotation, linear, angular)) continue;
        const RenderPose* rp = p.client().tryRead<RenderPose>(cb);
        ASSERT_TRUE(rp);
        EXPECT_NEAR((rp->position - position).norm(), 0, 1e-5) << i;
        compared++;
        if (compared > 1 && (position - previous).norm() > 5)
        {
            snaps++;
            EXPECT_EQ(linear, Vec3::Zero()) << i;
        }
        else if (i > 20 && i < 40)
        {
            EXPECT_NEAR(linear.x(), 3, 0.01) << i;
            moving++;
        }
        EXPECT_LT(linear.norm(), 10) << i;
        EXPECT_NEAR(angular.norm(), 0, 1e-9);
        previous = position;
    }
    EXPECT_GT(compared, 40);
    EXPECT_GT(moving, 10);
    EXPECT_EQ(snaps, 1);
}

// A root that never moved has no interpolation sample: its proxy is at its Transform, at rest
TEST(Proxy, OfStillBody)
{
    Pair p;
    p.arrive(clientCharacter(p.host(), Vec3(100, 0, 100)));
    const Entity box = spawnBox(p.host(), Vec3(105, 1, 100), Vec3(0.5, 1, 0.5), MotionType::Static);
    const Entity cb  = p.arrive(box);
    p.peers.step(10);
    Vec3 position, linear, angular;
    Quat rotation;
    ASSERT_TRUE(p.client().physics().proxyPose(cb, position, rotation, linear, angular));
    EXPECT_NEAR((position - Vec3(105, 1, 100)).norm(), 0, 1e-9);
    EXPECT_EQ(linear, Vec3::Zero());
    EXPECT_EQ(angular, Vec3::Zero());
}

// The remote entity changes space: the proxy goes; it comes back in the new space once the client's character is there
TEST(Proxy, FollowsSpaceChange)
{
    Pair p(netSetup(50, 2));
    const Entity c   = clientCharacter(p.host(), Vec3(100, 0, 100));
    const Entity box = spawnBox(p.host(), Vec3(104, 0.5, 100), Vec3(0.5, 0.5, 0.5), MotionType::Kinematic);
    const Entity cb  = p.arrive(box);
    p.arrive(c);
    p.peers.step(10);
    ASSERT_TRUE(p.client().physics().hasProxy(cb));
    p.host().moveToSpace(box, 1, Vec3(20, 0.5, 20), Quat::Identity());
    p.peers.step(15);
    EXPECT_FALSE(p.client().physics().hasProxy(cb));
    p.host().moveToSpace(c, 1, Vec3(24, 0, 20), Quat::Identity());
    p.peers.step(15);
    EXPECT_EQ(p.client().read<Transform>(p.onClient(c)).space(), 1);
    EXPECT_TRUE(p.client().physics().hasProxy(cb));
    RayHit hit;
    ASSERT_TRUE(p.client().physics().raycast(1, Vec3(20, 3, 20), Vec3(20, -1, 20), hit));
    EXPECT_EQ(hit.entity, cb);
    EXPECT_FALSE(p.client().physics().raycast(0, Vec3(104, 3, 100), Vec3(104, 0.6, 100), hit));
}

// A host Collider change (remove + add, S28's rule) reaches the owning client's character and the client's proxies
TEST(Proxy, ColliderChangeReachesClient)
{
    Pair p;
    const Entity c   = clientCharacter(p.host(), Vec3(100, 0, 100));
    const Entity box = spawnBox(p.host(), Vec3(106, 0.5, 100), Vec3(0.5, 0.5, 0.5), MotionType::Static);
    const Entity cb  = p.arrive(box);
    const Entity cc  = p.arrive(c);
    p.peers.step(10);
    RayHit hit;
    // Before: a ray 0.7 m beside the character's axis and 1.2 m beside the box's centre misses both
    EXPECT_FALSE(p.client().physics().raycast(0, Vec3(100.7, 1, 98), Vec3(100.7, 1, 102), hit));
    EXPECT_FALSE(p.client().physics().raycast(0, Vec3(107.2, 3, 100), Vec3(107.2, 0.6, 100), hit));
    p.host().remove<Collider>(c);
    p.host().add<Collider>(c, characterCapsule(0.8, kHeight));
    p.host().remove<Collider>(box);
    p.host().add<Collider>(box, boxCollider(Vec3(1.5, 0.5, 0.5)));
    p.peers.step(10);
    EXPECT_TRUE(p.client().physics().hasCharacter(cc));
    ASSERT_TRUE(p.client().physics().raycast(0, Vec3(100.7, 1, 98), Vec3(100.7, 1, 102), hit));
    EXPECT_EQ(hit.entity, cc);
    ASSERT_TRUE(p.client().physics().raycast(0, Vec3(107.2, 3, 100), Vec3(107.2, 0.6, 100), hit));
    EXPECT_EQ(hit.entity, cb);
}

// A host load (Resync): the client's character and proxies go with the replicated entities and are created again
TEST(Proxy, ClientDropsOnResync)
{
    Pair p;
    const Entity c   = clientCharacter(p.host(), Vec3(100, 0, 100));
    const Entity box = spawnBox(p.host(), Vec3(104, 0.5, 100), Vec3(0.5, 0.5, 0.5), MotionType::Static);
    p.arrive(box);
    p.arrive(c);
    p.peers.step(10);
    ASSERT_EQ(p.client().physics().stats().proxies, 1u);
    ASSERT_EQ(p.client().physics().stats().characters, 1u);
    const std::vector<uint8_t> blob = p.host().save();
    ASSERT_TRUE(p.host().tryLoad(blob).ok());
    Entity hc, hb;
    p.host().registry().view<const CharacterBody>().each([&](Entity x, const CharacterBody&) { hc = x; });
    p.host().registry().view<const Collider>().each(
        [&](Entity x, const Collider&)
        {
            if (x != hc) hb = x;
        });
    ASSERT_TRUE(hc.valid() && hb.valid());
    ASSERT_TRUE(p.peers.stepUntil([&]() { return p.onClient(hc).valid() && p.onClient(hb).valid(); }));
    p.peers.step(10);
    EXPECT_TRUE(p.client().physics().hasCharacter(p.onClient(hc)));
    EXPECT_TRUE(p.client().physics().hasProxy(p.onClient(hb)));
    EXPECT_EQ(p.client().physics().stats().proxies, 1u);
    EXPECT_EQ(p.client().physics().stats().characters, 1u);
}

// Sensors are the host's gameplay: no proxy for a Trigger collider (nor for a child body)
TEST(Proxy, TriggerHasNoProxy)
{
    Pair p;
    p.arrive(clientCharacter(p.host(), Vec3(100, 0, 100)));
    const Entity trigger                  = spawnBox(p.host(), Vec3(104, 0.5, 100), Vec3(1, 1, 1), MotionType::Static);
    p.host().get<Collider>(trigger).layer = CollisionLayer::Trigger;
    const Entity parent = spawnBox(p.host(), Vec3(110, 0.5, 100), Vec3(0.5, 0.5, 0.5), MotionType::Kinematic);
    const Entity child  = spawnBox(p.host(), Vec3(110, 2, 100), Vec3(0.5, 0.5, 0.5), MotionType::Kinematic);
    Parent link;
    link.entity = parent;
    p.host().add<Parent>(child, link);
    const Entity ct = p.arrive(trigger);
    const Entity cc = p.arrive(child);
    p.peers.step(10);
    EXPECT_FALSE(p.client().physics().hasProxy(ct));
    EXPECT_FALSE(p.client().physics().hasProxy(cc));
    EXPECT_TRUE(p.client().physics().hasProxy(p.onClient(parent)));
}

// peek is const: peek then sample equals sample alone (no sample dropped, the snap state unchanged)
TEST(Proxy, PeekHasNoSideEffects)
{
    InterpolationBuffer a, b;
    for (int i = 0; i < 10; ++i)
    {
        const uint8_t counter = i < 6 ? 0 : 1;
        a.push(double(i), 0, Vec3(i, 0, 0), Quat::Identity(), counter);
        b.push(double(i), 0, Vec3(i, 0, 0), Quat::Identity(), counter);
    }
    for (double t : {2.5, 4.0, 6.5, 9.5})
    {
        SpaceId s1 = 0, s2 = 0;
        Vec3 p1, p2, p3;
        Quat q1, q2, q3;
        uint8_t counter = 0;
        ASSERT_TRUE(a.peek(t, s1, p1, q1, &counter));
        ASSERT_TRUE(a.peek(t + 1, s1, p3, q3));
        bool snapA = false, snapB = false;
        ASSERT_TRUE(a.sample(t, s1, p1, q1, snapA));
        ASSERT_TRUE(b.sample(t, s2, p2, q2, snapB));
        EXPECT_EQ(p1, p2) << t;
        EXPECT_EQ(snapA, snapB) << t;
        EXPECT_EQ(a.size(), b.size()) << t;
        EXPECT_EQ(counter, t < 6 ? 0 : 1);
    }
    InterpolationBuffer empty;
    SpaceId s;
    Vec3 p;
    Quat q;
    EXPECT_FALSE(empty.peek(1, s, p, q));
}

// The client's collision sets are centred on its players and characters: no colliders around a replicated body beyond
// its physics radius, and (regression, review) none around a proxied body either: proxies are kinematic and never touch
// world colliders, but a client near many remote bodies built colliders around each of them
TEST(Proxy, ClientCentresNarrowed)
{
    WorldSetup s = characterSetup();
    s.config.spaceTemplates.clear();
    s.config.spaceTemplates.push_back(testSpaceTemplate(16, 2, flatHook));
    s.config.spaceTemplates[0].clientPhysicsRadius = 50;
    s.generators                                   = registerTestHookGenerators;
    s.collisionAssets                              = nullptr;
    Pair p(s);
    const Entity c   = clientCharacter(p.host(), Vec3(1000, 0.1, 1000));
    const Entity far = spawnBox(p.host(), Vec3(3000, 0.5, 3000), Vec3(0.5, 0.5, 0.5), MotionType::Kinematic);
    const Entity cf  = p.arrive(far);
    p.arrive(c);
    p.peers.step(10);
    // The host builds both (its bodies and characters are centres)
    EXPECT_TRUE(p.host().physics().colliderBuilt(p.host().chunkAt(0, 3000, 3000)));
    EXPECT_TRUE(p.host().physics().colliderBuilt(p.host().chunkAt(0, 1000, 1000)));
    // The client only around its character
    EXPECT_TRUE(p.client().physics().colliderBuilt(p.client().chunkAt(0, 1000, 1000)));
    EXPECT_FALSE(p.client().physics().colliderBuilt(p.client().chunkAt(0, 3000, 3000)));
    EXPECT_FALSE(p.client().physics().hasProxy(cf));
}

// Regression (review): proxies were collision-set centres on clients. A proxied body 290 m away (a physics radius of
// 300 m) in chunk 5 (from 1280 m), beyond the character's prefetch radius (192 m): a proxy, no colliders there
TEST(Proxy, ProxiesAreNotCentres)
{
    WorldSetup s = characterSetup();
    s.config.spaceTemplates.clear();
    s.config.spaceTemplates.push_back(testSpaceTemplate(16, 2, flatHook));
    s.config.spaceTemplates[0].clientPhysicsRadius = 300;
    s.generators                                   = registerTestHookGenerators;
    s.collisionAssets                              = nullptr;
    Pair p(s);
    const Entity c    = clientCharacter(p.host(), Vec3(1000, 0.1, 1000));
    const Entity near = spawnBox(p.host(), Vec3(1290, 0.5, 1000), Vec3(0.5, 0.5, 0.5), MotionType::Kinematic);
    const Entity cn   = p.arrive(near);
    p.arrive(c);
    p.peers.step(10);
    EXPECT_TRUE(p.client().physics().hasProxy(cn));
    EXPECT_TRUE(p.client().physics().colliderBuilt(p.client().chunkAt(0, 1000, 1000)));
    EXPECT_FALSE(p.client().physics().colliderBuilt(p.client().chunkAt(0, 1290, 1000)));
}

// Regression (review): the proxy range was measured to the body's origin, so a 60 m deck whose origin lay beyond the
// physics radius got no proxy while the client's character stood on its near end (it fell through on the client)
TEST(Proxy, RangeToTheBodysBounds)
{
    // Without the floor plane: only the deck's proxy can hold the character up (CodeRabbit: the plane at y = 0 did too)
    WorldSetup s = netSetup(20);
    for (SpaceTemplate& t : s.config.spaceTemplates) t.floorPlane = false;
    Pair p(s);
    const Entity deck = spawnBox(p.host(), Vec3(128, -0.5, 100), Vec3(30, 0.5, 2), MotionType::Kinematic);
    const Entity c    = clientCharacter(p.host(), Vec3(100, 0, 100));
    const Entity cd   = p.arrive(deck);
    const Entity cc   = p.arrive(c);
    p.peers.step(10);
    EXPECT_TRUE(p.client().physics().hasProxy(cd));
    EXPECT_NEAR(pos(p.client(), cc).y(), 0, 0.05);
}

// ---- pushes (C14)

namespace
{
// A crafted PushImpulse from the client, received by the host in the next step
void sendPush(Pair& p, Entity character, Entity body, const Vec3& localPoint, const Vec3& normal, const Vec3& velocity)
{
    PushImpulseMessage m;
    m.character         = p.host().replication().netIdOf(character);
    m.body              = p.host().replication().netIdOf(body);
    m.localPoint        = localPoint;
    m.normal            = normal;
    m.characterVelocity = velocity;
    p.client().send(0, m);
}
struct PushCounts
{
    uint64_t applied = 0, ignored = 0, rejected = 0;
    explicit PushCounts(const World& host)
    {
        const PhysicsStats& s = host.physics().stats();
        applied               = s.pushesApplied;
        ignored               = s.pushesIgnored;
        rejected              = s.pushesRejected;
    }
};
}  // namespace

// The host validates every PushImpulse: a push from a non-owner, for a character body, a point outside the body, a
// point far from the character, a long normal, a velocity far above the character's, an owner CharacterBody with a NaN
// maxStrength, NaN values: rejected and counted; a static or kinematic target: ignored; a valid one is applied with
// Jolt's clamp against the present body; repeated pushes of one host step collapse to one
TEST(Push, Validated)
{
    Pair p;
    const Entity c   = clientCharacter(p.host(), Vec3(100, 0, 100));
    const Entity npc = spawnCharacter(p.host(), Vec3(100, 0, 110));
    // Without friction: the box keeps the push's velocity change
    const Entity box = spawnBox(p.host(), Vec3(102.5, 0.5, 100), Vec3(0.5, 0.5, 0.5), MotionType::Dynamic, 20);
    p.host().get<Collider>(box).friction = 0;
    const Entity faraway = spawnBox(p.host(), Vec3(110, 0.5, 100), Vec3(0.5, 0.5, 0.5), MotionType::Dynamic, 20);
    const Entity wall    = spawnBox(p.host(), Vec3(100, 0.5, 97.5), Vec3(0.5, 0.5, 0.5), MotionType::Static);
    const Entity lift    = spawnBox(p.host(), Vec3(97.5, 0.5, 100), Vec3(0.5, 0.5, 0.5), MotionType::Kinematic);
    const Entity cc      = p.arrive(c);
    p.arrive(faraway);
    p.arrive(wall);
    p.arrive(lift);
    p.peers.step(30);
    ASSERT_TRUE(p.client().replication().clientPush());
    const Vec3 face(-0.5, 0, 0), towards(-1, 0, 0), slow(1, 0, 0);
    auto expectRejected = [&](const char* what, Entity character, Entity body, const Vec3& point, const Vec3& normal,
                              const Vec3& velocity)
    {
        const PushCounts before(p.host());
        sendPush(p, character, body, point, normal, velocity);
        p.peers.step();
        const PushCounts after(p.host());
        EXPECT_EQ(after.rejected, before.rejected + 1) << what;
        EXPECT_EQ(after.applied, before.applied) << what;
    };
    const double nan = std::nan("");
    expectRejected("non-owner", npc, box, face, towards, slow);
    expectRejected("character body", c, npc, Vec3(0, 0.9, -0.35), Vec3(0, 0, 1), slow);
    expectRejected("point outside the body", c, box, Vec3(-5, 0, 0), towards, slow);
    expectRejected("point far from the character", c, faraway, face, towards, slow);
    expectRejected("long normal", c, box, face, towards * 1000, slow);
    expectRejected("fast velocity", c, box, face, towards, Vec3(50, 0, 0));
    expectRejected("NaN", c, box, Vec3(nan, 0, 0), towards, slow);
    // Regression (review): any unit normal passed, so a client could pull a body towards its character or lift it
    expectRejected("normal away from the character", c, box, face, -towards, slow);
    expectRejected("normal from below", c, box, Vec3(-0.4, -0.5, 0), Vec3(0, -1, 0), Vec3(0, 0.5, 0));
    // Regression (review): a downward normal at the top of a box beside the character (above its centre) lifted the box
    expectRejected("upward push from beside", c, box, Vec3(-0.4, 0.5, 0), Vec3(0, -1, 0), Vec3(0, 0.5, 0));
    // The owner's CharacterBody with a NaN maxStrength reaches the host's copy (owner state)
    p.client().get<CharacterBody>(cc).maxStrength = nan;
    p.peers.step(3);
    expectRejected("NaN maxStrength", c, box, face, towards, slow);
    p.client().get<CharacterBody>(cc).maxStrength = 100;
    p.peers.step(3);
    // Static and kinematic targets: valid, ignored
    for (Entity target : {wall, lift})
    {
        const PushCounts before(p.host());
        const Vec3 n = (pos(p.host(), c) - pos(p.host(), target)).normalized();
        sendPush(p, c, target, Vec3(n.x() * 0.5, 0, n.z() * 0.5), Vec3(n.x(), 0, n.z()).normalized(), slow);
        p.peers.step();
        EXPECT_EQ(PushCounts(p.host()).ignored, before.ignored + 1);
        EXPECT_EQ(PushCounts(p.host()).rejected, before.rejected);
    }
    // A valid push, three times in one client step: one impulse, clamped to maxStrength * dt
    EXPECT_EQ(p.host().read<RigidBody>(box).linearVelocity, Vec3::Zero());
    const PushCounts before(p.host());
    for (int i = 0; i < 3; ++i) sendPush(p, c, box, face, towards, slow);
    p.peers.step();
    EXPECT_EQ(PushCounts(p.host()).applied, before.applied + 1);
    EXPECT_EQ(PushCounts(p.host()).rejected, before.rejected);
    const double vx = p.host().read<RigidBody>(box).linearVelocity.x();
    EXPECT_NEAR(vx, 100.0 / 60 / 20, 1e-4);
    // Regression (review): the owner's maxStrength is untrusted (1e6 launched a 20 kg box at Jolt's maximum speed): the
    // host caps it at 1000 N
    p.client().get<CharacterBody>(cc).maxStrength = 1e6;
    p.peers.step(3);
    p.host().get<RigidBody>(box).linearVelocity = Vec3::Zero();
    p.peers.step();
    const PushCounts strong(p.host());
    sendPush(p, c, box, face, towards, slow);
    p.peers.step();
    EXPECT_EQ(PushCounts(p.host()).applied, strong.applied + 1);
    EXPECT_LE(p.host().read<RigidBody>(box).linearVelocity.x(), 1000.0 / 60 / 20 + 1e-4);
    p.client().get<CharacterBody>(cc).maxStrength = 100;
    p.peers.step(3);
    // A box that moves away faster than the character gets none (the relative speed)
    p.host().get<RigidBody>(box).linearVelocity = Vec3(3, 0, 0);
    p.peers.step();
    const PushCounts fast(p.host());
    sendPush(p, c, box, face, towards, slow);
    p.peers.step();
    EXPECT_EQ(PushCounts(p.host()).applied, fast.applied);
}

// A client's character walks into a 1 kg box for 60 steps: the box moves, never faster than the character + 1 m/s (the
// impulse is computed against the present body's velocity at the contact point, so the push limits itself). Measured:
// 3.94 m/s at 3 m/s (the box tips: its centre of mass outruns the contact point); a host-owned character's own Jolt
// pushes 2.90 m/s. The host's kinematic body of the client's character never touches the box here (the client's
// character is blocked by the box's proxy): without PushImpulse the box does not move
TEST(Push, OnLightBody)
{
    Pair p;
    const Entity c   = clientCharacter(p.host(), Vec3(100, 0, 100));
    const Entity box = spawnBox(p.host(), Vec3(101.5, 0.5, 100), Vec3(0.4, 0.4, 0.4), MotionType::Dynamic, 1);
    const Entity cc  = p.arrive(c);
    p.arrive(box);
    p.peers.step(20);
    const double speed = 3;
    steer(p.client(), cc, Vec3(speed / 5, 0, 0));
    double fastest = 0;
    for (int i = 0; i < 60; ++i)
    {
        p.peers.step();
        fastest = std::max(fastest, p.host().read<RigidBody>(box).linearVelocity.norm());
    }
    EXPECT_GT(p.client().physics().stats().pushesSent, 0u);
    EXPECT_GT(p.host().physics().stats().pushesApplied, 0u);
    EXPECT_EQ(p.host().physics().stats().pushesRejected, 0u);
    EXPECT_GT(pos(p.host(), box).x(), 102.5);
    EXPECT_LT(fastest, speed + 1);
}

// clientPush off on the host: the client learns it in JoinAccept and sends none; a crafted one is rejected
TEST(Push, ClientPushOff)
{
    WorldNetTest::NetPeers peers(netSetup(), 1, {},
                                 [](WorldSetup& s, int peer)
                                 {
                                     if (peer == 0) s.config.clientPush = false;
                                 });
    peers.stepUntil([&]() { return peers.allJoined(); }, 200);
    World& host   = *peers.host;
    World& client = peers.client(1);
    EXPECT_FALSE(client.replication().clientPush());
    const Entity c   = clientCharacter(host, Vec3(100, 0, 100));
    const Entity box = spawnBox(host, Vec3(101.5, 0.5, 100), Vec3(0.5, 0.5, 0.5), MotionType::Dynamic, 20);
    peers.stepUntil([&]() { return client.replication().entityOfNetId(host.replication().netIdOf(c)).valid(); });
    const Entity cc = client.replication().entityOfNetId(host.replication().netIdOf(c));
    peers.step(10);
    steer(client, cc, Vec3(0.4, 0, 0));
    peers.step(40);
    EXPECT_EQ(client.physics().stats().pushesSent, 0u);
    PushImpulseMessage m;
    m.character             = host.replication().netIdOf(c);
    m.body                  = host.replication().netIdOf(box);
    m.localPoint            = Vec3(-0.5, 0, 0);
    m.normal                = Vec3(-1, 0, 0);
    m.characterVelocity     = Vec3(1, 0, 0);
    const uint64_t rejected = host.physics().stats().pushesRejected;
    client.send(0, m);
    peers.step();
    EXPECT_EQ(host.physics().stats().pushesRejected, rejected + 1);
    EXPECT_EQ(host.physics().stats().pushesApplied, 0u);
}

// ---- ownerImpulse (C15)

// World::ownerImpulse on a client-owned character after an ownerTeleport (command counter 1): OwnerCommand kImpulse,
// applied by the owner (the vertical part into velocity, the horizontal part into externalVelocity); the counter is
// unchanged and the host keeps accepting the owner's states
TEST(OwnerImpulse, ClientCharacter)
{
    Pair p;
    const Entity c  = clientCharacter(p.host(), Vec3(100, 0, 100));
    const Entity cc = p.arrive(c);
    p.peers.step(10);
    p.host().ownerTeleport(c, Vec3(120, 0, 100), Quat::Identity());
    p.peers.step(10);
    ASSERT_EQ(p.client().replication().commandCounter(cc), 1);
    ASSERT_NEAR(pos(p.client(), cc).x(), 120, 1e-9);
    const uint64_t dropped = p.host().replication().stats().ownerStatesDropped;
    // 70 kg: 4 m/s sideways, 5 m/s up
    p.host().ownerImpulse(c, Vec3(70 * 4, 70 * 5, 0));
    p.peers.step(2);
    const CharacterBody& b = p.client().read<CharacterBody>(cc);
    EXPECT_GT(b.externalVelocity.x(), 3);
    EXPECT_GT(pos(p.client(), cc).y(), 0.05);
    EXPECT_EQ(p.client().replication().commandCounter(cc), 1);
    // About 1 s in the air
    p.peers.step(70);
    EXPECT_GT(pos(p.client(), cc).x(), 120.5);
    EXPECT_EQ(p.client().read<CharacterBody>(cc).ground, GroundState::OnGround);
    // The host follows the owner (its states carry the unchanged counter)
    EXPECT_EQ(p.host().replication().stats().ownerStatesDropped, dropped);
    EXPECT_NEAR(pos(p.host(), c).x(), pos(p.client(), cc).x(), 0.2);
}

// Regression (CodeRabbit): an oblique normal from beside the body (normal.y -0.6) passed the top-contact check and its
// upward part lifted the body; only a contact at the character's top may lift
TEST(Push, FromBesideDoesNotLift)
{
    Pair p;
    const Entity c   = clientCharacter(p.host(), Vec3(100, 0, 100));
    const Entity box = spawnBox(p.host(), Vec3(101.5, 0.5, 100), Vec3(0.5, 0.5, 0.5), MotionType::Dynamic, 20);
    p.host().get<Collider>(box).friction = 0;
    const Entity cc                      = p.arrive(c);
    // The host's cap (1000 N): the upward part per step exceeds gravity's, so the old code lifted the box
    p.client().get<CharacterBody>(cc).maxStrength = 1000;
    p.peers.step(30);
    double maxUp = 0;
    for (int i = 0; i < 20; ++i)
    {
        sendPush(p, c, box, Vec3(-0.5, 0, 0), Vec3(-0.8, -0.6, 0), Vec3(1, 0, 0));
        p.peers.step();
        maxUp = std::max(maxUp, p.host().read<RigidBody>(box).linearVelocity.y());
    }
    EXPECT_GT(p.host().physics().stats().pushesApplied, 0u);
    EXPECT_LT(maxUp, 1e-3);
}

// Regression (CodeRabbit): a kImpulse for a client character whose CharacterBody was added after its spawn could arrive
// before the component (Control overtakes State) and was rejected; it waits for the component
TEST(OwnerImpulse, WaitsForCharacterBody)
{
    Pair p;
    const Entity c = p.host().createIn(0);
    p.host().get<Transform>(c).teleport(Vec3(100, 0, 100), Quat::Identity());
    Player player;
    player.peer = 1;
    p.host().add<Player>(c, player);
    p.host().add<PlayerInput>(c);
    p.host().setOwner(c, 1);
    const Entity cc = p.arrive(c);
    p.peers.step(5);
    makeCharacter(p.host(), c);
    p.host().ownerImpulse(c, Vec3(0, 70 * 4, 0));
    p.peers.step(10);
    ASSERT_TRUE(p.client().has<CharacterBody>(cc));
    EXPECT_GT(pos(p.client(), cc).y(), 0.05);
}

// Regression (CodeRabbit): an impulse waiting for a CharacterBody that never came (removed before it replicated) held a
// later teleport of the root back for 600 steps; the teleport applies at once and drops the impulse
TEST(OwnerImpulse, DoesNotBlockATeleport)
{
    Pair p;
    const Entity c = p.host().createIn(0);
    p.host().get<Transform>(c).teleport(Vec3(100, 0, 100), Quat::Identity());
    Player player;
    player.peer = 1;
    p.host().add<Player>(c, player);
    p.host().add<PlayerInput>(c);
    p.host().setOwner(c, 1);
    const Entity cc = p.arrive(c);
    p.peers.step(5);
    OwnerCommandMessage m;
    m.netId   = p.host().replication().netIdOf(c);
    m.kind    = OwnerCommandMessage::kImpulse;
    m.impulse = Vec3(0, 100, 0);
    p.host().send(1, m);
    p.peers.step(2);
    p.host().ownerTeleport(c, Vec3(120, 0, 100), Quat::Identity());
    p.peers.step(3);
    EXPECT_EQ(p.client().replication().commandCounter(cc), 1);
    EXPECT_NEAR(pos(p.client(), cc).x(), 120, 1e-9);
}

// Regression (CodeRabbit): a push with maxStrength 0 computed no impulse but was counted as applied
TEST(Push, ZeroStrengthIsNotApplied)
{
    Pair p;
    CharacterBody b;
    b.maxStrength    = 0;
    const Entity c   = clientCharacter(p.host(), Vec3(100, 0, 100), b);
    const Entity box = spawnBox(p.host(), Vec3(102.5, 0.5, 100), Vec3(0.5, 0.5, 0.5), MotionType::Dynamic, 20);
    p.arrive(c);
    p.peers.step(30);
    const uint64_t applied = p.host().physics().stats().pushesApplied;
    sendPush(p, c, box, Vec3(-0.5, 0, 0), Vec3(-1, 0, 0), Vec3(1, 0, 0));
    p.peers.step();
    EXPECT_EQ(p.host().physics().stats().pushesApplied, applied);
    EXPECT_EQ(p.host().read<RigidBody>(box).linearVelocity, Vec3::Zero());
}

// Regression (review): a client's CharacterBody::moveVelocity of 1e300 (finite as double, inf as float) reached Jolt's
// SetLinearVelocity on the host's kinematic body and aborted the host; the owner's mover leaves an invalid body alone,
// so the bytes are sent as they are. The host validates them at use (no velocity) and rejects pushes of that character
TEST(Push, HugeMoveVelocity)
{
    Pair p;
    const Entity c   = clientCharacter(p.host(), Vec3(100, 0, 100));
    const Entity box = spawnBox(p.host(), Vec3(102.5, 0.5, 100), Vec3(0.5, 0.5, 0.5), MotionType::Dynamic, 20);
    const Entity cc  = p.arrive(c);
    p.peers.step(10);
    p.client().get<CharacterBody>(cc).moveVelocity = Vec3(1e300, 0, 0);
    p.peers.step(10);
    EXPECT_EQ(p.host().read<CharacterBody>(c).moveVelocity.x(), 1e300);
    EXPECT_TRUE(p.host().physics().hasBody(c));
    const PushCounts before(p.host());
    sendPush(p, c, box, Vec3(-0.5, 0, 0), Vec3(-1, 0, 0), Vec3(1e6, 0, 0));
    p.peers.step();
    EXPECT_EQ(PushCounts(p.host()).rejected, before.rejected + 1);
    EXPECT_EQ(PushCounts(p.host()).applied, before.applied);
}

// Regression (review): an idle client character's moveVelocity carried the step's gravity, (0, -g dt, 0), so its body
// on the host never slept and kept its space updating every step
TEST(Push, IdleClientCharacterSleeps)
{
    Pair p;
    const Entity c = clientCharacter(p.host(), Vec3(100, 0, 100));
    p.arrive(c);
    p.peers.step(600);
    EXPECT_EQ(p.host().read<CharacterBody>(c).moveVelocity, Vec3::Zero());
    EXPECT_FALSE(p.host().physics().bodyActive(c));
}

// Regression (review): a kImpulse took the command's counter like a teleport, so an impulse sent with another counter
// reset the owner's counter and the host dropped every later owner state as stale. Sent here with counter 0 after a
// teleport (counter 1): the owner keeps 1 and its states are accepted
TEST(OwnerImpulse, KeepsTheCounter)
{
    Pair p;
    const Entity c  = clientCharacter(p.host(), Vec3(100, 0, 100));
    const Entity cc = p.arrive(c);
    p.peers.step(10);
    p.host().ownerTeleport(c, Vec3(120, 0, 100), Quat::Identity());
    p.peers.step(10);
    ASSERT_EQ(p.client().replication().commandCounter(cc), 1);
    const uint64_t dropped = p.host().replication().stats().ownerStatesDropped;
    OwnerCommandMessage m;
    m.netId   = p.host().replication().netIdOf(c);
    m.kind    = OwnerCommandMessage::kImpulse;
    m.counter = 0;
    m.impulse = Vec3(0, 70 * 3, 0);
    p.host().send(1, m);
    p.peers.step(30);
    EXPECT_EQ(p.client().replication().commandCounter(cc), 1);
    EXPECT_EQ(p.host().replication().stats().ownerStatesDropped, dropped);
}

// A client-owned root without CharacterBody is refused (owners simulate no other bodies; replaces S28's death test)
TEST(OwnerImpulse, RefusesOtherClientRoots)
{
#ifdef SAIGA_ASSERTS
    World w(netSetup());
    const Entity e = spawnBox(w, Vec3(10, 3, 10));
    w.setOwner(e, 1);
    w.step(2);
    EXPECT_DEATH(w.ownerImpulse(e, Vec3(1, 0, 0)), "client-owned root without CharacterBody");
#else
    GTEST_SKIP() << "needs SAIGA_ASSERTS";
#endif
}
