/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The physics systems (docs/engine_design.md §8.1, §11; S28a).

#pragma once

#include "saiga/export.h"

namespace Saiga
{
namespace Engine
{
class World;

// Phase 5, both roles, exclusive, after owner_pose: World::physics().step (the log, the motion sync, Jolt's update per
// space, the write-back, the contacts). Reads Collider, RigidBody, Parent, LocalTransform, NetOwner; writes Transform
// and RigidBody of active dynamic bodies; emits ContactEvent
SAIGA_ENGINE_API void physicsSystem(World& world, double dt);

// S29a: phase 5, both roles, exclusive (it mutates Jolt), after physics: the characters this peer owns (Collider +
// RigidBody + CharacterBody), in entity order, move with Jolt's CharacterVirtual from their CharacterIntent (C5; held
// where the colliders are missing, C9). Reads Transform, CharacterIntent, CharacterBody settings; writes Transform
// position, CharacterBody state, CharacterIntent::jumpSpeed (consumed)
SAIGA_ENGINE_API void characterPhysicsSystem(World& world, double dt);

}  // namespace Engine
}  // namespace Saiga
