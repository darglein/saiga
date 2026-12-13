/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// PhysicsWorld (docs/engine_design.md §11; S28a), owned by the World (World::physics()): the rigid bodies of entities
// with Collider + RigidBody on Jolt Physics, one Jolt system per space (created on first use), queries and contacts. No
// Jolt type in this header (pimpl; S28 P4).
//
// Bodies are derived state (R-STATE-1): created from the structural log at the start of phase 5 (the exclusive physics
// system, host only), their motion written back into Transform and RigidBody after Jolt's update, recreated from the
// components after a load or a chunk reload. Game writes to Transform, RigidBody velocities and the other RigidBody
// fields are applied in the next phase 5 (P8). Bodies of entities that are not Simulated are switched to static
// (frozen) and back. Contacts become ContactEvents: one event when an entity pair (or an entity and a world collider)
// starts touching, sorted by the pair (P9), readable in the next step. Before the first phase 5 after a spawn the new
// body does not exist yet.

#pragma once

#include "saiga/core/math/Quaternion.h"
#include "saiga/core/math/Types.h"
#include "saiga/engine/ecs/Entity.h"
#include "saiga/engine/physics/PhysicsTypes.h"
#include "saiga/export.h"

#include <memory>
#include <string>
#include <vector>

namespace Saiga
{
namespace Engine
{
class World;
struct SampleRect;
struct PushImpulseMessage;

// What the physics code was built with (tests cannot include Jolt, S28 P4)
struct PhysicsBuildInfo
{
    bool doublePrecision = false;  // JPH_DOUBLE_PRECISION
    bool avx2            = false;  // JPH_USE_AVX2 (x86-64)
    bool joltAsserts     = false;  // JPH_ENABLE_ASSERTS (follows SAIGA_ASSERTS)
    std::string joltVersion;
    bool cpuSupported   = false;  // the CPU check (physicsCpuSupported)
    bool processStateUp = false;  // the Jolt process state is initialized (Factory, types)
};
// Initializes the Jolt process state if needed
SAIGA_ENGINE_API PhysicsBuildInfo physicsBuildInfo();

class SAIGA_ENGINE_API PhysicsWorld
{
   public:
    explicit PhysicsWorld(World& world);
    ~PhysicsWorld();
    PhysicsWorld(const PhysicsWorld&)            = delete;
    PhysicsWorld& operator=(const PhysicsWorld&) = delete;

    // ---- queries (P16): const, allowed in any phase; in a declared system with reads(SystemResource::Physics)

    // The first hit of the segment from -> to in the space (bodies, terrain, floor, cells, setup statics; sensors are
    // ignored); hits sorted by (distance, kind, entity index, sub-shape), so the result does not depend on Jolt's order
    bool raycast(SpaceId space, const Vec3& from, const Vec3& to, RayHit& hit) const;
    // The entities whose bodies overlap the sphere (no world colliders, no sensors), sorted by index
    std::vector<Entity> overlapSphere(SpaceId space, const Vec3& center, double radius) const;
    // The chunk's colliders at (x, z) are built (true in a space without terrain colliders)
    bool collisionReady(SpaceId space, double x, double z) const;

    // ---- motion through RigidBody (P8): a declared system needs writes<RigidBody>() (no physics resource)

    // Dynamic bodies: RigidBody::linearVelocity += impulse / mass (Jolt's centre-of-mass impulse); applied to the body
    // in the next phase 5. Characters (CharacterBody) are refused by both (they move by intent and ownerImpulse)
    void addImpulse(Entity e, const Vec3& impulse);
    void setVelocity(Entity e, const Vec3& v);
    // RigidBody::linearVelocity; a character's CharacterBody::velocity + externalVelocity
    Vec3 velocity(Entity e) const;

    const PhysicsStats& stats() const;

    // ---- tests and tools

    // The entity has a Jolt body now (created in phase 5; false for a character this peer simulates)
    bool hasBody(Entity e) const;
    // S29a: a CharacterVirtual exists for e on this peer (a character it owns; created in phase 5)
    bool hasCharacter(Entity e) const;
    // S29b (C13): a client has a proxy body for e (a replicated root it does not own, within clientPhysicsRadius of its
    // players and characters); its pose and velocities as set in the last phase 5 (false: no proxy)
    bool hasProxy(Entity e) const;
    bool proxyPose(Entity e, Vec3& position, Quat& rotation, Vec3& linear, Vec3& angular) const;
    // The body's motion type in Jolt (a frozen or held body is Static); Count: no body
    MotionType bodyMotionType(Entity e) const;
    // The body is active (not sleeping) in Jolt
    bool bodyActive(Entity e) const;
    // The Jolt system of the space exists
    bool spaceCreated(SpaceId space) const;
    // S28b: the entity's body has a vehicle constraint; it is enabled (the body is dynamic: not frozen or held)
    bool hasVehicle(Entity e) const;
    bool vehicleEnabled(Entity e) const;

    // ---- engine-internal

    // The physics system (phase 5, exclusive; both roles: a client consumes the log only)
    void step(double dt);
    // S29a: the character mover (characterPhysicsSystem, phase 5 after step, exclusive, both roles)
    void stepCharacters(double dt);
    // S29b (C14), the PushImpulse handler (host, phase 1): validated (rejected and counted: not the sender's character,
    // not a host-owned non-character body in its space, non-finite values, not a unit normal, a velocity or a point
    // beyond the bounds), then queued (the newest per peer, character and body); applied before the next update
    void queuePush(uint8_t peer, const PushImpulseMessage& m);
    // The pushes received in a World::stepNetworkOnly pass are dropped (no physics consumes them; CodeRabbit: they were
    // applied at a much later step, after the character had moved away)
    void dropQueuedPushes();
    // S29a (C4): a client received an in-place Collider change of e (no structural record): its character is recreated
    void colliderChanged(Entity e);
    // World::setWorkerThreads (between steps): Jolt's job system follows the world's worker count (P5)
    void setWorkerThreads(int n);
    // World::onTerrainChanged (every applied change, both roles): the built chunk colliders the box touches are patched
    // now (P13); a pending build applies it with its result
    void terrainChanged(SpaceId space, const SampleRect& box);
    // A load, replaceGeneration and a client Resync (before they change the terrain state; P12): every chunk collider
    // and pending request goes, the collision sets and the contact sets are cleared
    void resetColliders();
    // A load: every entity body goes (recreated from the loaded components in the next phase 5)
    void dropAllBodies();
    // The end of the World's construction: the residency part PartColliders of a streaming world
    void attachResidency();
    // World::onRecordChanged (S28a P14): the chunk's cells follow its placement version and tombstones
    void recordChanged(const ChunkId& chunk);
    // S30 (Q12, engine-internal: World::onPiecesChanged): Placed / Removed rebuild the cell of position (the chunk's
    // built cells; a pending build is rebuilt after it applies), Replaced every cell; the bodies within
    // kMaxPieceRadius of the chunk wake
    void piecesChanged(const ChunkId& chunk, PieceChange kind, const Vec3& position);
    // Tests and tools: the chunk's colliders are built / requested on the pool; the sub-shapes of its cells
    bool colliderBuilt(const ChunkId& chunk) const;
    bool colliderPending(const ChunkId& chunk) const;
    uint32_t cellMembers(const ChunkId& chunk) const;

   private:
    struct Impl;
    std::unique_ptr<Impl> impl;
    friend struct PhysicsAccess;
};

}  // namespace Engine
}  // namespace Saiga
