/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The physics core (docs/engine_design.md §11; S28a): the Jolt runtime, the lint, the collision assets, the bodies,
// contacts and queries.

#include "saiga/engine/components/LocalTransform.h"
#include "saiga/engine/components/Parent.h"
#include "saiga/engine/components/Player.h"
#include "saiga/engine/physics/CollisionAssets.h"
#include "saiga/engine/physics/CpuCheck.h"
#include "saiga/engine/physics/PhysicsWorld.h"
#include "saiga/engine/world/World.h"
#include "saiga/saiga_buildconfig.h"

#include "gtest/gtest.h"

#include <filesystem>
#include <fstream>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "physics_test_setup.h"

using namespace Saiga;
using namespace Saiga::Engine;

// The Jolt process state is up, Jolt is built with double precision and (x86-64) AVX2, and the CPU check passes on this
// CPU (S28 P2: the CI runners must qualify)
TEST(Jolt, ProcessStateAndDoublePrecision)
{
    const PhysicsBuildInfo info = physicsBuildInfo();
    EXPECT_TRUE(info.processStateUp);
    EXPECT_TRUE(info.doublePrecision);
    EXPECT_EQ(info.joltVersion, "5.7.0");
    EXPECT_TRUE(info.cpuSupported);
    EXPECT_TRUE(physicsCpuSupported());
    checkPhysicsCpu();  // a no-op after the load-time check
#if defined(_M_X64) || defined(__x86_64__)
    EXPECT_TRUE(info.avx2);
#endif
#ifdef SAIGA_ASSERTS
    EXPECT_TRUE(info.joltAsserts);
#else
    EXPECT_FALSE(info.joltAsserts);
#endif
}

// S28 P4: Jolt headers and the private glue (physics/internal/) are included only by the physics sources
TEST(PhysicsLint, JoltOnlyInPhysics)
{
    namespace fs           = std::filesystem;
    const std::string root = SAIGA_PROJECT_SOURCE_DIR;
    ASSERT_FALSE(root.empty()) << "the lint needs SAIGA_WRITE_PROJECT_DIR_TO_HEADER=ON";
    const fs::path base(root);
    ASSERT_TRUE(fs::exists(base / "src/saiga/engine/physics"));
    // Built by concatenation, so this file does not match itself
    const std::string joltInclude     = std::string("#include <") + "Jolt/";
    const std::string joltInclude2    = std::string("#include \"") + "Jolt/";
    const std::string internalInclude = std::string("physics/") + "internal/";
    const fs::path allowed            = fs::weakly_canonical(base / "src/saiga/engine/physics");

    std::vector<std::string> violations;
    int scanned = 0;
    for (const char* dir : {"src", "samples/games", "tests"})
    {
        const fs::path d = base / dir;
        if (!fs::exists(d)) continue;
        for (const auto& e : fs::recursive_directory_iterator(d))
        {
            if (!e.is_regular_file()) continue;
            const std::string ext = e.path().extension().string();
            if (ext != ".h" && ext != ".hpp" && ext != ".cpp" && ext != ".inl") continue;
            const fs::path p     = fs::weakly_canonical(e.path());
            const fs::path rel   = p.lexically_relative(allowed);
            const bool inPhysics = !rel.empty() && rel.native()[0] != '.';
            if (inPhysics) continue;
            scanned++;
            std::ifstream in(p);
            std::string line;
            int n = 0;
            while (std::getline(in, line))
            {
                n++;
                // A preprocessor include with optional whitespace ("#  include" too; CodeRabbit)
                static const std::regex directive(R"(^\s*#\s*include\b)");
                if (!std::regex_search(line, directive)) continue;
                if (line.find(joltInclude) != std::string::npos || line.find(joltInclude2) != std::string::npos ||
                    line.find(internalInclude) != std::string::npos)
                    violations.push_back(p.string() + ":" + std::to_string(n) + ": " + line);
            }
        }
    }
    EXPECT_GT(scanned, 100);
    std::string list;
    for (const auto& v : violations) list += "  " + v + "\n";
    EXPECT_TRUE(violations.empty()) << "Jolt or physics/internal/ included outside src/saiga/engine/physics/:\n"
                                    << list;
}

namespace
{
CollisionMeshData boxAsset(int32_t half)
{
    CollisionMeshData d;
    CollisionPart p;
    p.kind    = CollisionPart::Kind::Box;
    p.extents = {half, half, half};
    d.parts.push_back(p);
    return d;
}

WorldSetup assetSetup(void (*assets)(CollisionAssetList&, const World&))
{
    WorldSetup s;
    s.collisionAssets = assets;
    return s;
}
}  // namespace

// S28 P15: the collision assets are validated at the World's construction, fatal in every build, naming the asset
TEST(PhysicsAssets, CollisionAssetValidation)
{
    {
        World ok(assetSetup(
            [](CollisionAssetList& l, const World&)
            {
                l.add("crate", boxAsset(512));
                l.addStatic(0, "crate", Vec3(1, 2, 3), Quat::Identity());
            }));
        ASSERT_NE(ok.collisionAssets().find("crate"), nullptr);
        EXPECT_EQ(ok.collisionAssets().statics().size(), 1u);
        EXPECT_EQ(ok.collisionAssets().index("missing"), -1);
    }
    EXPECT_DEATH(World w(assetSetup(
                     [](CollisionAssetList& l, const World&)
                     {
                         l.add("crate", boxAsset(512));
                         l.add("crate", boxAsset(256));
                     })),
                 "'crate' is added twice");
    EXPECT_DEATH(World w(assetSetup([](CollisionAssetList& l, const World&) { l.add("", boxAsset(512)); })),
                 "empty name");
    EXPECT_DEATH(World w(assetSetup([](CollisionAssetList& l, const World&) { l.add("flat", boxAsset(0)); })),
                 "asset 'flat': part 0: the box half extents must be positive");
    EXPECT_DEATH(World w(assetSetup([](CollisionAssetList& l, const World&) { l.add("none", CollisionMeshData()); })),
                 "asset 'none': no parts");
    EXPECT_DEATH(World w(assetSetup(
                     [](CollisionAssetList& l, const World&)
                     {
                         CollisionMeshData d;
                         CollisionPart p;
                         p.kind     = CollisionPart::Kind::TriangleMesh;
                         p.vertices = {{0, 0, 0}, {1024, 0, 0}, {0, 0, 1024}};
                         p.indices  = {0, 1, 3};
                         d.parts.push_back(p);
                         l.add("mesh", d);
                     })),
                 "an index beyond the vertices");
    EXPECT_DEATH(World w(assetSetup([](CollisionAssetList& l, const World&)
                                    { l.addStatic(0, "track", Vec3::Zero(), Quat::Identity()); })),
                 "'track'\\): an unknown asset");
    EXPECT_DEATH(World w(assetSetup(
                     [](CollisionAssetList& l, const World&)
                     {
                         l.add("crate", boxAsset(512));
                         l.addStatic(3, "crate", Vec3::Zero(), Quat::Identity());
                     })),
                 "an unknown space 3");
}

// ---- bodies (S28 P7, P8)
// ---------------------------------------------------------------------------------------------

using namespace PhysicsTest;

namespace
{
// The S28a step count of a falling box to rest (2 s)
constexpr int kSettleSteps = 120;
// Jolt's penetration slop (PhysicsSettings::mPenetrationSlop, 2 cm): a resting box sinks up to this into its support
// (the plan's 1 mm assumed none; Jolt's tuned default is kept)
constexpr double kSlop = 0.02 + 1e-3;

Entity reloadEntity(World& w, const ChunkId& chunk)
{
    w.reloadChunkNow(chunk);
    Entity found;
    w.registry().view<const RigidBody>().each([&](Entity e, const RigidBody&) { found = e; });
    return found;
}
}  // namespace

// Bodies follow the structural log: created in the first phase 5 after the components exist, removed with a component
// or the entity, recreated after remove + add and after an unload / reload of the entity's chunk
TEST(PhysicsBodies, CreatedFromTheLog)
{
    World w(flatPhysicsSetup());
    const Entity e = spawnBox(w, Vec3(100, 5, 100));
    EXPECT_FALSE(w.physics().hasBody(e));  // before the first phase 5
    w.step();
    EXPECT_TRUE(w.physics().hasBody(e));
    EXPECT_EQ(w.physics().stats().bodies, 1u);
    EXPECT_TRUE(w.physics().spaceCreated(0));
    w.remove<Collider>(e);
    w.step();
    EXPECT_FALSE(w.physics().hasBody(e));
    w.add<Collider>(e, boxCollider(Vec3(0.5, 0.5, 0.5)));
    w.step();
    EXPECT_TRUE(w.physics().hasBody(e));
    // Unloaded into its chunk's group (no onDestroy), reloaded with a new entity: the body follows
    const ChunkId chunk = w.chunkAt(0, 100, 100);
    w.unloadNow(e, chunk);
    w.step();
    EXPECT_FALSE(w.physics().hasBody(e));
    EXPECT_EQ(w.physics().stats().bodies, 0u);
    const Entity r = reloadEntity(w, chunk);
    ASSERT_TRUE(r.valid());
    w.step();
    EXPECT_TRUE(w.physics().hasBody(r));
    w.destroy(r);
    w.step();
    EXPECT_FALSE(w.physics().hasBody(r));
    EXPECT_EQ(w.physics().stats().bodies, 0u);
}

// Static bodies never move, kinematic ones only where the game moves them, dynamic ones fall
TEST(PhysicsBodies, MotionTypes)
{
    World w(flatPhysicsSetup());
    const Entity s = spawnBox(w, Vec3(10, 5, 10), Vec3(0.5, 0.5, 0.5), MotionType::Static);
    const Entity k = spawnBox(w, Vec3(20, 5, 10), Vec3(0.5, 0.5, 0.5), MotionType::Kinematic);
    const Entity d = spawnBox(w, Vec3(30, 5, 10));
    w.step(10);
    EXPECT_EQ(w.physics().bodyMotionType(s), MotionType::Static);
    EXPECT_EQ(w.physics().bodyMotionType(k), MotionType::Kinematic);
    EXPECT_EQ(w.physics().bodyMotionType(d), MotionType::Dynamic);
    EXPECT_EQ(positionOf(w, s), Vec3(10, 5, 10));
    EXPECT_EQ(positionOf(w, k), Vec3(20, 5, 10));
    EXPECT_LT(positionOf(w, d).y(), 4.9);
    EXPECT_LT(w.read<RigidBody>(d).linearVelocity.y(), -1.0);
}

// The box falls onto the floor plane of the terrain-less space and rests on it
TEST(PhysicsBodies, FallsOntoTheFloorPlane)
{
    World w(flatPhysicsSetup());
    const Entity e = spawnBox(w, Vec3(100, 3, 100));
    w.step(kSettleSteps);
    EXPECT_NEAR(positionOf(w, e).y(), 0.5 - 0.5 * kSlop, 0.5 * kSlop);
    EXPECT_NEAR(positionOf(w, e).x(), 100, 1e-3);
    EXPECT_LT(w.read<RigidBody>(e).linearVelocity.norm(), 0.05);
}

// A child body must be Kinematic (no body otherwise); it follows its root's pose composed with LocalTransform
TEST(PhysicsBodies, ChildMustBeKinematic)
{
    World w(flatPhysicsSetup());
    const Entity root = spawnBox(w, Vec3(50, 4, 50));
    const Entity bad  = spawnBox(w, Vec3(50, 4, 50));
    w.add<Parent>(bad, Parent{root});
    const Entity child = spawnBox(w, Vec3(50, 4, 50), Vec3(0.2, 0.2, 0.2), MotionType::Kinematic);
    w.add<Parent>(child, Parent{root});
    LocalTransform local;
    local.position = Vec3(2, 0, 0);
    w.add<LocalTransform>(child, local);
    w.step(30);
    EXPECT_FALSE(w.physics().hasBody(bad));
    ASSERT_TRUE(w.physics().hasBody(child));
    EXPECT_EQ(w.physics().bodyMotionType(child), MotionType::Kinematic);
    // The child's body is where phase 6 put the child: a ray down hits it 2 m beside the root
    const Vec3 c = positionOf(w, root) + Vec3(2, 0, 0);
    RayHit hit;
    ASSERT_TRUE(w.physics().raycast(0, c + Vec3(0, 3, 0), c - Vec3(0, 3, 0), hit));
    EXPECT_EQ(hit.kind, HitKind::Body);
    EXPECT_EQ(hit.entity, child);
}

// A game move of a dynamic body sets the body there; a kinematic body follows its Transform over the step
TEST(PhysicsBodies, GameMoveTeleportsAndKinematicMoves)
{
    World w(flatPhysicsSetup());
    const Entity d = spawnBox(w, Vec3(10, 0.5, 10));
    const Entity k = spawnBox(w, Vec3(40, 0.5, 10), Vec3(0.5, 0.5, 0.5), MotionType::Kinematic);
    w.step(kSettleSteps);
    w.get<Transform>(d).setPosition(Vec3(20, 0.5, 20));
    for (int i = 1; i <= 10; ++i)
    {
        w.get<Transform>(k).setPosition(Vec3(40 + 0.1 * i, 0.5, 10));
        w.step();
    }
    EXPECT_NEAR(positionOf(w, d).x(), 20, 1e-3);
    EXPECT_NEAR(positionOf(w, d).z(), 20, 1e-3);
    RayHit hit;
    ASSERT_TRUE(w.physics().raycast(0, Vec3(41, 3, 10), Vec3(41, -1, 10), hit));
    EXPECT_EQ(hit.entity, k);
    EXPECT_EQ(positionOf(w, k).x(), 41);  // kinematic bodies write no pose back
    // Held at one pose: the kinematic body stops and sleeps
    w.step(kSettleSteps);
    EXPECT_FALSE(w.physics().bodyActive(k));
    EXPECT_FALSE(w.physics().bodyActive(d));
}

// The velocities of active dynamic bodies are written back into RigidBody; a write is pushed to the body
TEST(PhysicsBodies, VelocitiesWrittenBack)
{
    World w(flatPhysicsSetup());
    const Entity e                     = spawnBox(w, Vec3(10, 50, 10));
    w.get<RigidBody>(e).gravityFactor  = 0;
    w.get<RigidBody>(e).linearDamping  = 0;
    w.get<RigidBody>(e).linearVelocity = Vec3(3, 0, 0);
    w.step(60);
    EXPECT_NEAR(w.read<RigidBody>(e).linearVelocity.x(), 3, 1e-4);
    EXPECT_NEAR(positionOf(w, e).x(), 13, 0.06);
    w.physics().setVelocity(e, Vec3(0, 0, -2));
    EXPECT_EQ(w.physics().velocity(e), Vec3(0, 0, -2));
    w.step(30);
    EXPECT_NEAR(w.read<RigidBody>(e).linearVelocity.z(), -2, 1e-4);
    EXPECT_NEAR(w.read<RigidBody>(e).linearVelocity.x(), 0, 1e-4);
}

// RigidBody fields change the body in place: type, gravity factor, damping, mass, continuous
TEST(PhysicsBodies, RigidBodyFieldChangesApplied)
{
    World w(flatPhysicsSetup());
    const Entity e = spawnBox(w, Vec3(10, 50, 10));
    w.step();
    w.get<RigidBody>(e).type = MotionType::Kinematic;
    w.step();
    EXPECT_EQ(w.physics().bodyMotionType(e), MotionType::Kinematic);
    const double y = positionOf(w, e).y();
    w.step(10);
    EXPECT_EQ(positionOf(w, e).y(), y);
    w.get<RigidBody>(e).type           = MotionType::Dynamic;
    w.get<RigidBody>(e).linearVelocity = Vec3::Zero();
    w.get<RigidBody>(e).gravityFactor  = 0;
    w.get<RigidBody>(e).mass           = 5;
    w.get<RigidBody>(e).continuous     = true;
    w.get<RigidBody>(e).linearDamping  = 0;
    w.get<RigidBody>(e).linearVelocity = Vec3(1, 0, 0);
    w.step(30);
    EXPECT_EQ(w.physics().bodyMotionType(e), MotionType::Dynamic);
    EXPECT_NEAR(positionOf(w, e).y(), y, 1e-6);  // no gravity
    EXPECT_NEAR(w.read<RigidBody>(e).linearVelocity.x(), 1, 1e-4);
    // Strong damping slows it down
    w.get<RigidBody>(e).linearDamping = 5;
    w.step(30);
    EXPECT_LT(w.read<RigidBody>(e).linearVelocity.x(), 0.2);
}

// Jolt takes the mass as float: a mass that is positive as double but 0 or infinite as float gives no body and is not
// applied to an existing one (CodeRabbit: a mass of 1e-46 became 0 and hit Jolt's positive-mass assert)
TEST(PhysicsBodies, MassValidAsFloat)
{
    World w(flatPhysicsSetup());
    const Entity tiny           = spawnBox(w, Vec3(10, 5, 10));
    const Entity huge           = spawnBox(w, Vec3(20, 5, 10));
    const Entity ok             = spawnBox(w, Vec3(30, 5, 10));
    w.get<RigidBody>(tiny).mass = 1e-46;
    w.get<RigidBody>(huge).mass = 1e300;
    w.step();
    EXPECT_FALSE(w.physics().hasBody(tiny));
    EXPECT_FALSE(w.physics().hasBody(huge));
    ASSERT_TRUE(w.physics().hasBody(ok));
    w.get<RigidBody>(ok).mass = 1e-46;
    w.step(10);
    EXPECT_TRUE(w.physics().hasBody(ok));
    EXPECT_LT(positionOf(w, ok).y(), 5.0);  // still simulated with its old mass
}

// Bodies of entities outside the simulation are static (frozen) and keep their velocity in RigidBody; they resume with
// it when they are simulated again
TEST(PhysicsBodies, FrozenWhenNotSimulated)
{
    WorldSetup s       = flatPhysicsSetup();
    s.config.streaming = true;
    for (SpaceTemplate& t : s.config.spaceTemplates)
    {
        t.fullRadius       = 128;
        t.simulationRadius = 64;
        t.prefetchMargin   = 0;
        t.unloadMargin     = 64;
    }
    World w(s);
    w.setStreamingSynchronous(true);
    const Entity player = w.createIn(0);
    w.get<Transform>(player).teleport(Vec3(100, 0, 100), Quat::Identity());
    w.add<Player>(player);
    // Within the kept distance (no unload, S25) and beyond the simulation radius
    const Entity e                     = spawnBox(w, Vec3(250, 20, 100));
    w.get<RigidBody>(e).gravityFactor  = 0;
    w.get<RigidBody>(e).linearDamping  = 0;
    w.get<RigidBody>(e).linearVelocity = Vec3(2, 0, 0);
    w.step(5);
    EXPECT_FALSE(w.simulated(e));
    EXPECT_EQ(w.physics().bodyMotionType(e), MotionType::Static);
    EXPECT_EQ(positionOf(w, e), Vec3(250, 20, 100));
    EXPECT_EQ(w.read<RigidBody>(e).linearVelocity, Vec3(2, 0, 0));
    EXPECT_EQ(w.physics().stats().frozen, 1u);
    w.get<Transform>(player).teleport(Vec3(250, 0, 100), Quat::Identity());
    w.step(31);
    EXPECT_TRUE(w.simulated(e));
    EXPECT_EQ(w.physics().bodyMotionType(e), MotionType::Dynamic);
    EXPECT_GT(positionOf(w, e).x(), 250.5);
    EXPECT_NEAR(w.read<RigidBody>(e).linearVelocity.x(), 2, 1e-4);
}

// A body follows its entity into another space (its velocity kept)
TEST(PhysicsBodies, MovesBetweenSpaces)
{
    World w(flatPhysicsSetup(2));
    const Entity e = spawnBox(w, Vec3(10, 0.5, 10));
    w.step(5);
    EXPECT_FALSE(w.physics().spaceCreated(1));
    w.moveToSpace(e, 1, Vec3(20, 5, 20), Quat::Identity());
    w.step();
    EXPECT_TRUE(w.physics().spaceCreated(1));
    EXPECT_TRUE(w.physics().hasBody(e));
    RayHit hit;
    EXPECT_FALSE(w.physics().raycast(0, Vec3(10, 3, 10), Vec3(10, 0.9, 10), hit));
    w.step(kSettleSteps);
    EXPECT_NEAR(positionOf(w, e).y(), 0.5, kSlop);
    ASSERT_TRUE(w.physics().raycast(1, Vec3(20, 3, 20), Vec3(20, -1, 20), hit));
    EXPECT_EQ(hit.entity, e);
}

// The host gives a client-owned root a kinematic body moved to its Transform (the owner's pose, §13.3); no pose is
// written back
TEST(PhysicsBodies, ClientOwnedRootIsKinematic)
{
    World w(flatPhysicsSetup());
    const Entity e = spawnBox(w, Vec3(10, 3, 10));
    w.setOwner(e, 1);
    w.step(10);
    EXPECT_EQ(w.physics().bodyMotionType(e), MotionType::Kinematic);
    EXPECT_EQ(positionOf(w, e), Vec3(10, 3, 10));
    w.get<Transform>(e).setPosition(Vec3(11, 3, 10));
    w.step();
    RayHit hit;
    ASSERT_TRUE(w.physics().raycast(0, Vec3(11.3, 6, 10), Vec3(11.3, 0, 10), hit));
    EXPECT_EQ(hit.entity, e);
    // ownerImpulse refuses a client-owned root (S29)
#ifdef SAIGA_ASSERTS
    EXPECT_DEATH(w.ownerImpulse(e, Vec3(1, 0, 0)), "client-owned root");
#endif
}

// World::ownerImpulse on a host-owned root: the velocity change J / m, applied in the next phase 5
TEST(PhysicsBodies, OwnerImpulseHost)
{
    World w(flatPhysicsSetup());
    const Entity e = spawnBox(w, Vec3(10, 0.5, 10), Vec3(0.5, 0.5, 0.5), MotionType::Dynamic, 2);
    w.step(kSettleSteps);
    w.ownerImpulse(e, Vec3(10, 0, 0));
    EXPECT_NEAR(w.read<RigidBody>(e).linearVelocity.x(), 5, 1e-3);
    w.step(10);
    EXPECT_GT(positionOf(w, e).x(), 10.5);
}

// Mesh colliders: an unknown asset or a triangle mesh on a dynamic body gives no body (a log line), a known one does
TEST(PhysicsBodies, UnknownAssetGivesNoBody)
{
    WorldSetup s      = flatPhysicsSetup();
    s.collisionAssets = [](CollisionAssetList& l, const World&)
    {
        CollisionMeshData crate;
        CollisionPart p;
        p.kind    = CollisionPart::Kind::Box;
        p.extents = {512, 512, 512};
        crate.parts.push_back(p);
        l.add("crate", crate);
        CollisionMeshData ramp;
        CollisionPart m;
        m.kind     = CollisionPart::Kind::TriangleMesh;
        m.vertices = {{0, 0, 0}, {4096, 0, 0}, {0, 1024, 4096}, {4096, 1024, 4096}};
        m.indices  = {0, 2, 1, 1, 2, 3};
        ramp.parts.push_back(m);
        l.add("ramp", ramp);
    };
    World w(s);
    auto meshBox = [&](const char* name, MotionType type, const Vec3& p)
    {
        Collider c;
        c.shape        = ShapeType::Mesh;
        c.mesh         = name;
        const Entity e = w.createIn(0);
        w.get<Transform>(e).teleport(p, Quat::Identity());
        w.add<Collider>(e, c);
        w.add<RigidBody>(e, rigidBody(type));
        return e;
    };
    const Entity unknown     = meshBox("nope", MotionType::Dynamic, Vec3(10, 2, 10));
    const Entity crate       = meshBox("crate", MotionType::Dynamic, Vec3(20, 2, 10));
    const Entity rampDynamic = meshBox("ramp", MotionType::Dynamic, Vec3(30, 2, 10));
    const Entity ramp        = meshBox("ramp", MotionType::Kinematic, Vec3(40, 2, 10));
    w.step(kSettleSteps);
    EXPECT_FALSE(w.physics().hasBody(unknown));
    EXPECT_TRUE(w.physics().hasBody(crate));
    EXPECT_NEAR(positionOf(w, crate).y(), 0.5, kSlop);
    EXPECT_FALSE(w.physics().hasBody(rampDynamic));
    EXPECT_TRUE(w.physics().hasBody(ramp));
    RayHit hit;
    ASSERT_TRUE(w.physics().raycast(0, Vec3(42, 5, 12), Vec3(42, -1, 12), hit));
    EXPECT_EQ(hit.entity, ramp);
    EXPECT_NEAR(hit.point.y(), 2.5, 1e-3);
}

// ---- contacts (S28 P9)
// -----------------------------------------------------------------------------------------------

namespace
{
std::vector<RecordedContact> contactRun()
{
    recordedContacts().clear();
    World w(flatPhysicsSetup());
    // Two Touchers fall onto each other and the floor; a plain box beside them
    spawnToucher(w, Vec3(10, 1, 10));
    spawnToucher(w, Vec3(10.2, 3, 10));
    spawnBox(w, Vec3(14, 2, 10));
    w.step(kSettleSteps);
    return recordedContacts();
}
}  // namespace

// ContactEvents: one per touching pair, sorted by the pair (entity a < b, world colliders after entities), delivered to
// both game objects; the same in a second run
namespace
{
int g_abortsLeft = 0;
// Phase 6 (after the physics step): throws in the steps from the one whose physics emitted the first contact on, until
// g_abortsLeft is used up
void abortAfterContactSystem(World& w, double)
{
    if (g_abortsLeft > 0 && w.physics().stats().contacts > 0)
    {
        g_abortsLeft--;
        throw std::runtime_error("abort after the contact");
    }
}
void abortingSystems(SystemList& l)
{
    registerPhysicsTestSystems(l);
    l.add(Phase::Transform, "abort_after_contact", abortAfterContactSystem, RunOn::Host);
}
}  // namespace

// Regression (CodeRabbit): a step aborted after the physics phase drops its emitted events while the pair stays
// touching; the next physics step emits the begin again, so the handler receives it exactly once, also after two
// consecutive aborts of the same step (round 2)
TEST(PhysicsContacts, BeginSurvivesAnAbortedStep)
{
    for (int abortsWanted : {1, 2})
    {
        recordedContacts().clear();
        WorldSetup s = flatPhysicsSetup();
        s.systems    = abortingSystems;
        World w(s);
        const Entity a = spawnToucher(w, Vec3(10, 1, 10));
        g_abortsLeft   = abortsWanted;
        int aborts     = 0;
        for (int i = 0; i < kSettleSteps; ++i)
        {
            try
            {
                w.step();
            }
            catch (const std::runtime_error&)
            {
                aborts++;
            }
        }
        EXPECT_EQ(aborts, abortsWanted);
        int aFloor = 0;
        for (const RecordedContact& r : recordedContacts())
            if (r.a == a && !r.b.valid()) aFloor++;
        EXPECT_EQ(aFloor, 1) << abortsWanted << " aborts";
    }
}

TEST(PhysicsContacts, ContactEventsSortedAndDelivered)
{
    recordedContacts().clear();
    World w(flatPhysicsSetup());
    const Entity a = spawnToucher(w, Vec3(10, 1, 10));
    const Entity b = spawnToucher(w, Vec3(10.2, 3, 10));
    const Entity c = spawnBox(w, Vec3(14, 2, 10));
    w.step(kSettleSteps);
    const std::vector<RecordedContact> list = recordedContacts();
    int ab = 0, aFloor = 0, bFloor = 0, cFloor = 0;
    for (size_t i = 0; i < list.size(); ++i)
    {
        const RecordedContact& r = list[i];
        if (r.a == a && r.b == b) ab++;
        if (r.a == a && !r.b.valid()) aFloor++;
        if (r.a == b && !r.b.valid()) bFloor++;
        if (r.a == c && !r.b.valid()) cFloor++;
        if (r.b.valid())
        {
            EXPECT_LT(r.a.index, r.b.index);
        }
        // Sorted by (a, b) within a step: entities before world colliders
        if (i > 0 && list[i - 1].step == r.step)
        {
            const auto key = [](const RecordedContact& x)
            { return std::make_tuple(x.a.index, !x.b.valid(), x.b.index); };
            EXPECT_LE(key(list[i - 1]), key(r));
        }
    }
    EXPECT_EQ(ab, 1);
    EXPECT_EQ(aFloor, 1);
    EXPECT_EQ(cFloor, 1);
    EXPECT_LE(bFloor, 1);
    // The floor contact of c: the normal points from the box to the floor (down), the point on the floor
    for (const RecordedContact& r : list)
        if (r.a == c)
        {
            EXPECT_LT(r.normal.y(), -0.9);
            EXPECT_NEAR(r.point.y(), 0, 0.05);
        }
    // onContact of both game objects: a has its floor contact and the pair with b
    EXPECT_EQ(w.read<ContactCount>(a).contacts, uint32_t(ab + aFloor));
    EXPECT_EQ(w.read<ContactCount>(a).worldContacts, uint32_t(aFloor));
    EXPECT_EQ(w.read<ContactCount>(b).contacts, uint32_t(ab + bFloor));
    // Reproducible
    EXPECT_EQ(contactRun(), contactRun());
}

// A sensor (CollisionLayer::Trigger) reports contacts and does not stop the box
TEST(PhysicsContacts, TriggerReportsContacts)
{
    recordedContacts().clear();
    World w(flatPhysicsSetup());
    Collider zone  = boxCollider(Vec3(2, 1, 2));
    zone.layer     = CollisionLayer::Trigger;
    const Entity t = w.createIn(0);
    w.get<Transform>(t).teleport(Vec3(10, 2, 10), Quat::Identity());
    w.add<Collider>(t, zone);
    w.add<RigidBody>(t, rigidBody(MotionType::Static));
    const Entity box = spawnBox(w, Vec3(10, 5, 10));
    w.step(kSettleSteps);
    EXPECT_NEAR(positionOf(w, box).y(), 0.5, kSlop);  // fell through the sensor onto the floor
    int sensor = 0;
    for (const RecordedContact& r : recordedContacts())
        if ((r.a == t && r.b == box) || (r.a == box && r.b == t)) sensor++;
    EXPECT_EQ(sensor, 1);
    // Queries ignore sensors
    RayHit hit;
    ASSERT_TRUE(w.physics().raycast(0, Vec3(11, 4, 11), Vec3(11, -1, 11), hit));
    EXPECT_EQ(hit.kind, HitKind::Floor);
}

// The events are per pair, not per Jolt sub-shape pair: a box sliding over the four parts of a compound static emits
// one event; falling asleep and waking emit nothing; a bounce (leave, land again) emits a second one
TEST(PhysicsContacts, ContactPairsNotSubShapes)
{
    recordedContacts().clear();
    WorldSetup s      = flatPhysicsSetup();
    s.collisionAssets = [](CollisionAssetList& l, const World&)
    {
        // A 16 x 16 m slab of four 8 x 8 m tiles (1 m thick)
        CollisionMeshData slab;
        for (int i = 0; i < 4; ++i)
        {
            CollisionPart p;
            p.kind    = CollisionPart::Kind::Box;
            p.extents = {4 * 1024, 512, 4 * 1024};
            p.centre  = {(i % 2) * 8 * 1024 - 4 * 1024, 0, (i / 2) * 8 * 1024 - 4 * 1024};
            slab.parts.push_back(p);
        }
        l.add("slab", slab);
        l.addStatic(0, "slab", Vec3(100, 0.5, 100), Quat::Identity());
    };
    World w(s);
    const Entity e                    = spawnToucher(w, Vec3(95, 1.6, 95));
    w.get<RigidBody>(e).linearDamping = 0;
    w.step(30);
    // Slides across the tile seams in x and z
    w.get<RigidBody>(e).linearVelocity = Vec3(8, 0, 8);
    w.step(kSettleSteps);
    int slab = 0;
    for (const RecordedContact& r : recordedContacts())
        if (r.a == e) slab++;
    EXPECT_EQ(slab, 1);
    EXPECT_GT(positionOf(w, e).x(), 100.5);
    EXPECT_GT(positionOf(w, e).z(), 100.5);
    EXPECT_NEAR(positionOf(w, e).y(), 1.5, kSlop);
    // Asleep, then woken by an impulse along the slab: no new event
    w.step(3 * kSettleSteps);
    EXPECT_FALSE(w.physics().bodyActive(e));
    w.physics().setVelocity(e, Vec3(-1, 0, 0));
    w.step(30);
    slab = 0;
    for (const RecordedContact& r : recordedContacts())
        if (r.a == e) slab++;
    EXPECT_EQ(slab, 1);
    // A bounce: up and down again
    w.physics().setVelocity(e, Vec3(0, 4, 0));
    w.step(kSettleSteps);
    slab = 0;
    for (const RecordedContact& r : recordedContacts())
        if (r.a == e) slab++;
    EXPECT_EQ(slab, 2);
    EXPECT_EQ(w.read<ContactCount>(e).worldContacts, 2u);
}

// ---- queries (S28 P16)
// -----------------------------------------------------------------------------------------------

// The first hit along a ray (bodies, the floor) and the overlap set, sorted by index
TEST(PhysicsQueries, RaycastAndOverlapSorted)
{
    World w(flatPhysicsSetup());
    const Entity low  = spawnBox(w, Vec3(10, 0.5, 10), Vec3(0.5, 0.5, 0.5), MotionType::Static);
    const Entity high = spawnBox(w, Vec3(10, 2.5, 10), Vec3(0.5, 0.5, 0.5), MotionType::Static);
    const Entity side = spawnBox(w, Vec3(12, 0.5, 10), Vec3(0.5, 0.5, 0.5), MotionType::Static);
    RayHit hit;
    EXPECT_FALSE(w.physics().raycast(0, Vec3(10, 10, 10), Vec3(10, -1, 10), hit));  // before the first phase 5
    w.step();
    ASSERT_TRUE(w.physics().raycast(0, Vec3(10, 10, 10), Vec3(10, -1, 10), hit));
    EXPECT_EQ(hit.kind, HitKind::Body);
    EXPECT_EQ(hit.entity, high);
    EXPECT_NEAR(hit.point.y(), 3, 1e-4);
    EXPECT_NEAR(hit.distance, 7, 1e-4);
    EXPECT_NEAR(hit.normal.y(), 1, 1e-4);
    ASSERT_TRUE(w.physics().raycast(0, Vec3(30, 10, 30), Vec3(30, -1, 30), hit));
    EXPECT_EQ(hit.kind, HitKind::Floor);
    EXPECT_FALSE(hit.entity.valid());
    EXPECT_NEAR(hit.point.y(), 0, 1e-6);
    EXPECT_FALSE(w.physics().raycast(0, Vec3(30, 10, 30), Vec3(30, 5, 30), hit));
    EXPECT_FALSE(w.physics().raycast(3, Vec3(30, 10, 30), Vec3(30, -1, 30), hit));  // no such system
    const std::vector<Entity> all = w.physics().overlapSphere(0, Vec3(11, 1, 10), 2.0);
    ASSERT_EQ(all.size(), 3u);
    EXPECT_EQ(all[0], low);
    EXPECT_EQ(all[1], high);
    EXPECT_EQ(all[2], side);
    EXPECT_EQ(w.physics().overlapSphere(0, Vec3(10, 0.5, 10), 0.2), std::vector<Entity>{low});
}

namespace
{
Entity g_queryBox;
int g_queryHits = 0;
// Declared with reads(Physics) and writes<RigidBody>: raycasts and an impulse
void declaredQuerySystem(World& w, double)
{
    w.view<const Collider>().each([&](Entity, const Collider&) {});
    RayHit hit;
    if (w.physics().raycast(0, Vec3(10, 5, 10), Vec3(10, -1, 10), hit)) g_queryHits++;
    if (w.stepIndex() == 40) w.physics().addImpulse(g_queryBox, Vec3(0, 5, 0));
}
#ifdef SAIGA_ASSERTS
// Declared without the physics resource: the query is refused in the validation mode (only used by the death test:
// guarded with it, CodeRabbit: unused without asserts)
void undeclaredQuerySystem(World& w, double)
{
    w.view<const Collider>().each([&](Entity, const Collider&) {});
    RayHit hit;
    w.physics().raycast(0, Vec3(10, 5, 10), Vec3(10, -1, 10), hit);
}
#endif
void declaredSystems(SystemList& l)
{
    registerPhysicsTestSystems(l);
    l.add(Phase::Gameplay, "declared_query", declaredQuerySystem, RunOn::Host,
          SystemAccess().view<const Collider>().writes<RigidBody>().reads(SystemResource::Physics));
}
#ifdef SAIGA_ASSERTS
void undeclaredSystems(SystemList& l)
{
    l.add(Phase::Gameplay, "undeclared_query", undeclaredQuerySystem, RunOn::Host,
          SystemAccess().view<const Collider>());
}
#endif
}  // namespace

// Queries and impulses from a declared system (S26c): reads(SystemResource::Physics) and writes<RigidBody>(); without
// the resource the validation mode stops the program with the S26c message
TEST(PhysicsQueries, DeclaredSystemQueriesAndImpulses)
{
    WorldSetup s = flatPhysicsSetup();
    s.systems    = declaredSystems;
    World w(s);
    g_queryBox  = spawnBox(w, Vec3(10, 0.5, 10));
    g_queryHits = 0;
    w.step(41);
    EXPECT_EQ(g_queryHits, 40);
    EXPECT_GT(w.read<RigidBody>(g_queryBox).linearVelocity.y(), 1);
    w.step(5);
    EXPECT_GT(positionOf(w, g_queryBox).y(), 0.6);
#ifdef SAIGA_ASSERTS
    auto undeclared = []()
    {
        WorldSetup u = flatPhysicsSetup();
        u.systems    = undeclaredSystems;
        World x(u);
        x.step();
    };
    EXPECT_DEATH(undeclared(),
                 "undeclared_query: physics\\(\\).raycast reads Physics, not declared "
                 "\\(SystemAccess::reads\\(SystemResource::Physics\\)\\)");
#endif
}

// ---- saves and determinism (S28 P7, P10)
// -----------------------------------------------------------------------------

// A loaded world creates its bodies in the first phase 5 from Collider, RigidBody (the saved velocities) and Transform;
// the load creates none, so a save right after the load equals the loaded bytes
TEST(PhysicsSaves, SaveLoadRecreatesBodies)
{
    World a(flatPhysicsSetup());
    const Entity e                     = spawnBox(a, Vec3(10, 20, 10));
    a.get<RigidBody>(e).linearVelocity = Vec3(1, 0, 0);
    a.step(20);
    const std::vector<uint8_t> blob = a.save();
    const Vec3 velocity             = a.read<RigidBody>(e).linearVelocity;
    World b(flatPhysicsSetup());
    b.load(blob);
    EXPECT_EQ(b.save(), blob);
    Entity loaded;
    b.registry().view<const RigidBody>().each([&](Entity x, const RigidBody&) { loaded = x; });
    ASSERT_TRUE(loaded.valid());
    EXPECT_FALSE(b.physics().hasBody(loaded));
    EXPECT_EQ(b.read<RigidBody>(loaded).linearVelocity, velocity);
    a.step(30);
    b.step(30);
    EXPECT_TRUE(b.physics().hasBody(loaded));
    // Equivalent, not bit-identical (§11): the same fall within a millimetre
    EXPECT_NEAR(positionOf(b, loaded).x(), positionOf(a, e).x(), 1e-3);
    EXPECT_NEAR(positionOf(b, loaded).y(), positionOf(a, e).y(), 1e-3);
}

namespace
{
uint64_t pileHash(int threads)
{
    WorldSetup s    = flatPhysicsSetup();
    s.workerThreads = threads;
    World w(s);
    // 50 boxes: a 5 x 5 pile of two layers, slightly offset, rotated by the step index
    for (int i = 0; i < 50; ++i)
    {
        const int layer = i / 25, x = i % 5, z = (i / 5) % 5;
        const Entity e = spawnBox(w, Vec3(100 + x * 1.05 + 0.1 * layer, 0.6 + layer * 1.2 + 0.01 * z, 100 + z * 1.05));
        w.get<Transform>(e).setRotation(Quat(AngleAxis(0.05 * i, Vec3(0, 1, 0))));
    }
    w.step(120);
    return w.hash();
}
}  // namespace

// Jolt with 1 and 3 threads gives the same world (review round 1 measured it; S28 P10)
TEST(PhysicsSaves, ThreadCountIndependent)
{
    EXPECT_EQ(pileHash(1), pileHash(3));
}
