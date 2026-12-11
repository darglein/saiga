/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// One Jolt PhysicsSystem per space (S28 P6): the object and broad-phase layers, their filters, the contact recorder
// (P9: Jolt's callbacks are recorded, the events are made after the update) and the space's world colliders. Physics
// sources only (P4).

#pragma once

#include "saiga/core/math/ChunkId.h"
#include "saiga/engine/physics/PhysicsConfig.h"
#include "saiga/engine/physics/PhysicsTypes.h"
#include "saiga/engine/physics/internal/JoltIncludes.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <tuple>
#include <vector>

namespace Saiga
{
namespace Engine
{
struct CharacterBody;

namespace PhysicsDetail
{
// Object layers (P6): static and frozen bodies and every world collider; dynamic and kinematic bodies; the bodies of
// characters this peer does not simulate (S29a C6: the host's forced-kinematic body of a client-owned character,
// S29b's proxies); sensors (contacts only); the inner bodies of the characters this peer simulates (they meet each
// other through the space's character list, so a mover never sees them: collides with Moving and Trigger only); the
// same as Character for characters with collideWithCharacters false (no mover collides with them)
namespace Layer
{
constexpr JPH::ObjectLayer NonMoving            = 0;
constexpr JPH::ObjectLayer Moving               = 1;
constexpr JPH::ObjectLayer Character            = 2;
constexpr JPH::ObjectLayer Trigger              = 3;
constexpr JPH::ObjectLayer CharacterInner       = 4;
constexpr JPH::ObjectLayer CharacterPassThrough = 5;
constexpr JPH::ObjectLayer Count                = 6;
}  // namespace Layer

// The object layer of a body (S29a C6b, one function for every peer): a Trigger collider is a sensor; a body of a
// character (CharacterBody: the host's forced body of a client-owned character, S29b's proxies) is Character or
// CharacterPassThrough by its collideWithCharacters; otherwise by the requested type (NonMoving for a static body that
// is not forced kinematic, else Moving; Collider::layer Character without CharacterBody counts as Auto). The inner
// bodies of simulated characters are CharacterInner (set at their creation)
JPH::ObjectLayer objectLayerOf(CollisionLayer layer, MotionType type, bool forcedKinematic,
                               const CharacterBody* character);

const JPH::BroadPhaseLayerInterface& broadPhaseLayers();
const JPH::ObjectVsBroadPhaseLayerFilter& objectVsBroadPhaseFilter();
const JPH::ObjectLayerPairFilter& objectLayerPairFilter();

// The user data of a body: an entity body holds (generation << 32 | index) with bit 63 clear; a world collider holds
// bit 63 and its slot in the collider table (PhysicsWorld::Impl::colliderSlots)
constexpr uint64_t kColliderTag = uint64_t(1) << 63;
inline uint64_t entityUserData(uint32_t index, uint32_t generation)
{
    return (uint64_t(generation & 0x7fffffffu) << 32) | index;
}

// A Jolt sub-shape pair of a space as a sortable key (the space: body IDs are per system)
struct SubKey
{
    uint32_t space = 0, body1 = 0, sub1 = 0, body2 = 0, sub2 = 0;
    static SubKey of(uint32_t space, const JPH::SubShapeIDPair& p)
    {
        return SubKey{space, p.GetBody1ID().GetIndexAndSequenceNumber(), p.GetSubShapeID1().GetValue(),
                      p.GetBody2ID().GetIndexAndSequenceNumber(), p.GetSubShapeID2().GetValue()};
    }
    bool operator<(const SubKey& o) const
    {
        return std::tie(space, body1, sub1, body2, sub2) < std::tie(o.space, o.body1, o.sub1, o.body2, o.sub2);
    }
    bool operator==(const SubKey& o) const
    {
        return space == o.space && body1 == o.body1 && sub1 == o.sub1 && body2 == o.body2 && sub2 == o.sub2;
    }
};

struct ContactAdded
{
    SubKey key;
    JPH::BodyID body1, body2;
    uint64_t user1 = 0, user2 = 0;
    JPH::RVec3 point;  // the first manifold point on body 1
    JPH::Vec3 normal;  // from body 1 to body 2
};

// Records Jolt's contact callbacks (called from Jolt's jobs: mutex-protected)
class ContactRecorder final : public JPH::ContactListener
{
   public:
    void OnContactAdded(const JPH::Body& b1, const JPH::Body& b2, const JPH::ContactManifold& m,
                        JPH::ContactSettings&) override
    {
        ContactAdded a;
        a.key    = SubKey::of(space, JPH::SubShapeIDPair(b1.GetID(), m.mSubShapeID1, b2.GetID(), m.mSubShapeID2));
        a.body1  = b1.GetID();
        a.body2  = b2.GetID();
        a.user1  = b1.GetUserData();
        a.user2  = b2.GetUserData();
        a.point  = m.mRelativeContactPointsOn1.empty() ? m.mBaseOffset : m.GetWorldSpaceContactPointOn1(0);
        a.normal = m.mWorldSpaceNormal;
        std::lock_guard<std::mutex> lock(mutex);
        added.push_back(a);
    }
    void OnContactRemoved(const JPH::SubShapeIDPair& pair) override
    {
        std::lock_guard<std::mutex> lock(mutex);
        removed.push_back(SubKey::of(space, pair));
    }

    uint32_t space = 0;
    std::mutex mutex;
    std::vector<ContactAdded> added;
    std::vector<SubKey> removed;
};

// The Jolt system of one space and its world colliders without chunk (the floor plane, the setup statics)
struct SpaceSystem
{
    SpaceId space = 0;
    std::unique_ptr<JPH::PhysicsSystem> system;
    ContactRecorder contacts;
    JPH::BodyID floor;
    std::vector<JPH::BodyID> setupStatics;
    // Bodies added or removed since the broad phase was last rebuilt (by Update or OptimizeBroadPhase): Jolt's quad
    // tree frees nodes only there, so a space whose Update does not run (clients, no active bodies) rebuilds it
    // after kBroadPhaseChurn changes (review round 3: collider churn exhausted the tree's nodes and aborted)
    uint32_t broadPhaseChurn = 0;
    // S29a (C6): the characters of this space that this peer simulates and that collide with characters, in entity
    // order (CharacterVsCharacterCollisionSimple: they push each other); rebuilt when one is added, removed or changes
    // collideWithCharacters
    JPH::CharacterVsCharacterCollisionSimple characterList;
    bool characterListDirty = false;
};

// Body adds / removes of a space after which the physics system rebuilds a broad phase that Update did not rebuild
constexpr uint32_t kBroadPhaseChurn = 64;

// A new space system with the config's capacities and gravity, the recorder as its contact listener
std::unique_ptr<SpaceSystem> makeSpaceSystem(SpaceId space, const PhysicsConfig& config);

}  // namespace PhysicsDetail
}  // namespace Engine
}  // namespace Saiga
