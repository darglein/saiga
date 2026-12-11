/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The Jolt side of a character (S29a): the CharacterVirtual of an entity with Collider + RigidBody + CharacterBody that
// this peer owns, with its inner body. Physics sources only (S28 P4).

#pragma once

#include "saiga/core/math/ChunkId.h"
#include "saiga/core/math/Quaternion.h"
#include "saiga/core/math/Types.h"
#include "saiga/engine/ecs/Entity.h"
#include "saiga/engine/physics/internal/JoltIncludes.h"

#include <string>
#include <vector>

namespace Saiga
{
namespace Engine
{
struct CharacterBody;

namespace PhysicsDetail
{
// The mover writes Transform only when the position moved more than this from the last written one (C8)
constexpr double kCharacterWriteEpsilon = 1e-6;

struct CharacterEntry
{
    Entity entity;
    SpaceId space = 0;
    JPH::Ref<JPH::CharacterVirtual> character;
    // The last written (or game-set) pose: a different Transform position is a game move (C10)
    Vec3 lastPos  = Vec3::Zero();
    Quat lastRot  = Quat::Identity();
    double radius = 1;  // a bounding radius of the collider around the entity (collision sets, holds)
    // The settings applied to the CharacterVirtual
    double mass = 70, maxStrength = 100, maxSlope = 0.872664626;
    bool collideWithCharacters = true;
    // Contacts are refreshed before the next update (created, moved by the game)
    bool refresh = true;
    // The terrain of its space changed: feet below the new surface are lifted onto it before the next update (a raise
    // under a standing character would otherwise leave it inside the height field, which it falls out of)
    bool terrainCheck = false;
    // The xz rectangles (metres: min x, min z, max x, max z) of the edits since the last check (a lift happens only
    // over one of them; CodeRabbit: their union also covered unedited terrain)
    std::vector<Vec4> edits;
};

// The settings of a CharacterBody are usable (finite, mass > 0 also as float, maxStrength >= 0, maxSlope in (0, pi/2],
// stepHeight and stickDown >= 0, externalDamping >= 0, finite state); false: error names the problem
bool validCharacterBody(const CharacterBody& b, std::string& error);
// (the velocities: at most kMaxCharacterSpeed, CharacterBody.h)

}  // namespace PhysicsDetail
}  // namespace Engine
}  // namespace Saiga
