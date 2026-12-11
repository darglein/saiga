/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The character test setup (docs/engine_design.md §11; S29a): shared by test_engine_character,
// test_engine_character_scenarios and the physics and host_step benchmarks. The physics test setup's flat world with
// the test collision assets as setup statics of space 0 (a staircase of four 0.3 m steps, a 0.6 m block, ramps of 30,
// 40 and 60 degrees), spawnCharacter (an entity with characterCapsule, RigidBody Kinematic, CharacterBody and
// CharacterIntent) and spawnCharacterPlayer (a ScenarioWorld player as a character). Not a generator file (not linted).

#pragma once

#include "saiga/engine/components/CharacterBody.h"
#include "saiga/engine/components/CharacterIntent.h"
#include "saiga/engine/components/Player.h"
#include "saiga/engine/components/PlayerInput.h"
#include "saiga/engine/physics/CollisionAssets.h"
#include "saiga/engine/tools/ScenarioWorld.h"

#include <cmath>
#include <optional>

#include "physics_test_setup.h"

namespace CharacterTest
{
using namespace Saiga;
using namespace Saiga::Engine;
using namespace PhysicsTest;

// The test character: a capsule of radius 0.35 m and height 1.8 m (the platformer's hero)
constexpr double kRadius = 0.35, kHeight = 1.8;

// The test statics of space 0 (x: the start of the obstacle, every obstacle 2 m wide in z around its z, rising along
// +x from x = kObstacleX)
constexpr double kObstacleX = 200;
constexpr double kStairsZ = 100, kBlockZ = 110, kRamp40Z = 120, kRamp60Z = 130, kRamp30Z = 140;
constexpr double kStepRise = 0.3, kStepRun = 0.4;
constexpr int kSteps         = 4;
constexpr double kRampLength = 4;

inline int32_t units(double metres)
{
    return int32_t(std::lround(metres * 1024));
}

inline CollisionPart boxPart(const Vec3& centre, const Vec3& half)
{
    CollisionPart p;
    p.kind    = CollisionPart::Kind::Box;
    p.centre  = {units(centre.x()), units(centre.y()), units(centre.z())};
    p.extents = {units(half.x()), units(half.y()), units(half.z())};
    return p;
}

// A wedge rising along +x from (0, 0) to (length, length * tan(angle)), 2 m wide in z
inline CollisionPart rampPart(double degrees)
{
    const double h = kRampLength * std::tan(degrees * 3.14159265358979323846 / 180);
    CollisionPart p;
    p.kind = CollisionPart::Kind::ConvexHull;
    for (double z : {-1.0, 1.0})
    {
        p.vertices.push_back({0, 0, units(z)});
        p.vertices.push_back({units(kRampLength), 0, units(z)});
        p.vertices.push_back({units(kRampLength), units(h), units(z)});
    }
    return p;
}

inline void characterAssets(CollisionAssetList& l, const World&)
{
    CollisionMeshData stairs;
    for (int i = 0; i < kSteps; ++i)
    {
        const double top = kStepRise * (i + 1);
        stairs.parts.push_back(boxPart(Vec3(kStepRun * (i + 0.5), 0.5 * top, 0), Vec3(0.5 * kStepRun, 0.5 * top, 1)));
    }
    // The landing after the last step (2 m deep)
    stairs.parts.push_back(
        boxPart(Vec3(kStepRun * kSteps + 1, 0.5 * kStepRise * kSteps, 0), Vec3(1, 0.5 * kStepRise * kSteps, 1)));
    l.add("test/stairs", stairs);
    CollisionMeshData block;
    block.parts.push_back(boxPart(Vec3(1, 0.3, 0), Vec3(1, 0.3, 1)));
    l.add("test/block06", block);
    for (double degrees : {30.0, 40.0, 60.0})
    {
        CollisionMeshData ramp;
        ramp.parts.push_back(rampPart(degrees));
        l.add(degrees == 30 ? "test/ramp30" : degrees == 40 ? "test/ramp40" : "test/ramp60", ramp);
    }
    l.addStatic(0, "test/stairs", Vec3(kObstacleX, 0, kStairsZ), Quat::Identity());
    l.addStatic(0, "test/block06", Vec3(kObstacleX, 0, kBlockZ), Quat::Identity());
    l.addStatic(0, "test/ramp40", Vec3(kObstacleX, 0, kRamp40Z), Quat::Identity());
    l.addStatic(0, "test/ramp60", Vec3(kObstacleX, 0, kRamp60Z), Quat::Identity());
    l.addStatic(0, "test/ramp30", Vec3(kObstacleX, 0, kRamp30Z), Quat::Identity());
}

// The flat physics setup (spaces of 16 chunks with the floor plane) with the test statics in space 0
inline WorldSetup characterSetup(int spaces = 1)
{
    WorldSetup s      = flatPhysicsSetup(spaces);
    s.collisionAssets = characterAssets;
    return s;
}

inline Collider testCapsule()
{
    return characterCapsule(kRadius, kHeight);
}

// The components of a character on an entity that exists (between steps; the CharacterVirtual follows in the next
// phase 5 on the owner)
inline void makeCharacter(World& w, Entity e, const CharacterBody& body = CharacterBody{},
                          const Collider& collider = testCapsule())
{
    w.add<Collider>(e, collider);
    w.add<RigidBody>(e, rigidBody(MotionType::Kinematic, body.mass));
    w.add<CharacterBody>(e, body);
    if (!w.has<CharacterIntent>(e)) w.add<CharacterIntent>(e);
}

// A host-owned character (an NPC) with its feet at position
inline Entity spawnCharacter(World& w, const Vec3& position, const CharacterBody& body = CharacterBody{},
                             const Collider& collider = testCapsule(), SpaceId space = 0)
{
    const Entity e = w.createIn(space);
    w.get<Transform>(e).teleport(position, Quat::Identity());
    makeCharacter(w, e, body, collider);
    return e;
}

// The desired horizontal velocity of a character, written on the owner
inline void walk(World& w, Entity e, const Vec3& velocity)
{
    w.get<CharacterIntent>(e).desiredVelocity = velocity;
}

// A ScenarioWorld player (Player, PlayerInput, CharacterIntent; owned by the default peer in the host + client
// variants) as a character: player_control writes its intent from PlayerInput.move * Player::moveSpeed
inline Entity spawnCharacterPlayer(ScenarioWorld& w, const Vec3& position, std::optional<uint8_t> peer = std::nullopt,
                                   const CharacterBody& body = CharacterBody{})
{
    const Entity e = w.spawnPlayer(position, peer);
    makeCharacter(w.world(), e, body);
    return e;
}

}  // namespace CharacterTest
