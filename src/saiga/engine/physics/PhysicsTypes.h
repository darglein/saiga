/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The value types of the physics API (docs/engine_design.md §11; S28a): motion types, collider shapes and layers, ray
// hits and the statistics. No Jolt type (S28 P4).

#pragma once

#include "saiga/core/math/ChunkId.h"
#include "saiga/core/math/Types.h"
#include "saiga/engine/ecs/Entity.h"
#include "saiga/engine/pieces/PieceTypes.h"

#include <cstdint>

namespace Saiga
{
namespace Engine
{
// Count: visit's EnumNames convention
enum class MotionType : uint8_t
{
    Static,
    Kinematic,
    Dynamic,
    Count
};

// Mesh: a collision asset by name (Collider::mesh, WorldSetup::collisionAssets)
enum class ShapeType : uint8_t
{
    Box,
    Sphere,
    Capsule,
    Cylinder,
    Mesh,
    Count
};

// Auto: Jolt's NonMoving layer for static bodies, Moving otherwise; Character: Auto for a body without CharacterBody
// (the layer of a character's body follows its CharacterBody, S29a); Trigger: a sensor (contacts only, no response)
enum class CollisionLayer : uint8_t
{
    Auto,
    Character,
    Trigger,
    Count
};

// What a ray hit: an entity's body, or a world collider (the terrain height field of a chunk, the floor plane of a
// terrain-less space, a compound cell of a chunk, a setup static of WorldSetup::collisionAssets)
enum class HitKind : uint8_t
{
    None,
    Body,
    Terrain,
    Floor,
    Cell,
    SetupStatic
};

struct RayHit
{
    Entity entity;  // only for HitKind::Body
    HitKind kind    = HitKind::None;
    Vec3 point      = Vec3::Zero();
    Vec3 normal     = Vec3::Zero();
    double distance = 0;  // from the ray's start
    ChunkId chunk;        // Terrain and Cell: the chunk
    // S30 (Q12): a hit on a piece member of a cell (kind Cell): its key
    PieceKey piece;
    bool hasPiece = false;
};

// The physics of a World (World::physics().stats(); world_status.physics, the Engine tab)
struct PhysicsStats
{
    uint32_t spaces           = 0;                         // spaces with a Jolt system
    uint32_t bodies           = 0;                         // entity bodies
    uint32_t active           = 0;                         // active entity bodies after the last update
    uint32_t frozen           = 0;                         // bodies of not Simulated entities (switched to static)
    uint32_t held             = 0;                         // bodies held on chunks without a built collider (streaming)
    uint32_t terrainColliders = 0;                         // chunk height fields
    uint32_t cells            = 0;                         // compound cells (tier 1, static parts)
    uint64_t patches = 0, rebuilds = 0, cellRebuilds = 0;  // terrain patches, terrain rebuilds, cell rebuilds
    uint64_t patchSamples       = 0;  // height-field samples written by the patches (S28b, the terraforming benchmark)
    uint64_t resets             = 0;  // resetColliders (loads, replaceGeneration, Resync)
    uint64_t contacts           = 0;  // ContactEvents emitted
    uint64_t overflows          = 0;  // Update errors (buffers full) and refused bodies
    uint64_t broadPhaseRebuilds = 0;  // OptimizeBroadPhase of spaces whose Update did not run (collider churn)
    uint32_t characters         = 0;  // S29a: CharacterVirtuals of the characters this peer owns
    uint64_t characterHolds     = 0;  // S29a: character updates skipped on chunks without colliders (C9)
    uint32_t proxies            = 0;  // S29b: client proxies of replicated bodies (C13)
    // S29b (C14): PushImpulse messages sent (client); applied, ignored (the body is not dynamic on the host) and
    // rejected (validation, clientPush off) on the host
    uint64_t pushesSent = 0, pushesApplied = 0, pushesIgnored = 0, pushesRejected = 0;
    double stepMs = 0;  // the last physics system (wall clock; not state)
};

}  // namespace Engine
}  // namespace Saiga
