/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The client's proxies (S29b C13): kinematic bodies of the replicated roots with Collider + RigidBody that the client
// does not own, around its own players and characters, placed on the interpolation timeline. And the host's queue of
// PushImpulse messages (C14). Physics sources only (S28 P4).

#pragma once

#include "saiga/core/math/ChunkId.h"
#include "saiga/core/math/Quaternion.h"
#include "saiga/core/math/Types.h"
#include "saiga/engine/ecs/Entity.h"
#include "saiga/engine/physics/internal/JoltIncludes.h"

#include <cstdint>
#include <tuple>

namespace Saiga
{
namespace Engine
{
namespace PhysicsDetail
{
// A proxy is removed beyond SpaceTemplate::clientPhysicsRadius + this of every centre (hysteresis)
constexpr double kProxyHysteresis = 16;

struct ProxyEntry
{
    Entity entity;
    SpaceId space = 0;
    JPH::BodyID id;
    JPH::ObjectLayer layer = 0;
    // The pose and velocities set last, and the teleport counter of the pose's sample
    Vec3 lastPos = Vec3::Zero();
    Quat lastRot = Quat::Identity();
    Vec3 lastLin = Vec3::Zero(), lastAng = Vec3::Zero();
    uint8_t counter = 0;
    double radius   = 1;  // a bounding radius of the collider around the entity
    // The shape's centre of mass in the entity's frame (Jolt's reference point of the linear velocity; CodeRabbit)
    Vec3 com     = Vec3::Zero();
    bool visited = false;
};

// A push of a client's character on a host body (C14), validated by the handler, applied before the next update
struct QueuedPush
{
    Entity character, body;
    Vec3 localPoint = Vec3::Zero(), normal = Vec3::Zero(), characterVelocity = Vec3::Zero();
    // The contact is at the character's top: the push may lift the body (else its upward part is removed)
    bool fromTop = false;
};
// (peer, character index, body index): the newest message per key and host step
using PushKey = std::tuple<uint8_t, uint32_t, uint32_t>;

}  // namespace PhysicsDetail
}  // namespace Engine
}  // namespace Saiga
