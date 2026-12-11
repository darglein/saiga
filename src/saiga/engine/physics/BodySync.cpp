/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The entity bodies (S28 P7, P8): created and removed from the structural log (S29a: a locally owned character gets a
// CharacterVirtual instead, CharacterBodies.cpp), the motion state synchronized with the
// components before Jolt's update (space, frozen state, game moves, kinematic targets, velocity pushes, RigidBody field
// changes) and written back after it. Reads Transform, Collider, RigidBody, Parent, LocalTransform, NetOwner; writes
// Transform (setters) and RigidBody of active dynamic bodies.

#include "saiga/engine/physics/internal/JoltIncludes.h"
#ifndef JPH_DOUBLE_PRECISION
#    error "the physics sources need JPH_DOUBLE_PRECISION"
#endif

#include "saiga/engine/components/CharacterBody.h"
#include "saiga/engine/components/Collider.h"
#include "saiga/engine/components/LocalTransform.h"
#include "saiga/engine/components/Parent.h"
#include "saiga/engine/components/RigidBody.h"
#include "saiga/engine/components/Transform.h"
#include "saiga/engine/components/WheeledVehicle.h"
#include "saiga/engine/net/NetOwner.h"
#include "saiga/engine/physics/internal/Convert.h"
#include "saiga/engine/physics/internal/PhysicsWorldImpl.h"
#include "saiga/engine/world/World.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace Saiga
{
namespace Engine
{
using namespace PhysicsDetail;

namespace
{
JPH::EMotionType joltMotion(MotionType t)
{
    switch (t)
    {
        case MotionType::Static:
            return JPH::EMotionType::Static;
        case MotionType::Kinematic:
            return JPH::EMotionType::Kinematic;
        default:
            return JPH::EMotionType::Dynamic;
    }
}

// The object layer of a body (P6, S29a C6b): sensors by their layer, the body of a character by its
// collideWithCharacters; Auto by the requested type (a frozen or held body keeps the layer of its type, so it still
// collides with moving bodies)
JPH::ObjectLayer objectLayer(const BodyEntry& b, const Registry& reg)
{
    const CharacterBody* c = b.character ? reg.tryRead<CharacterBody>(b.entity) : nullptr;
    return objectLayerOf(b.layer, b.type, b.forcedKinematic, c);
}

bool finite(const Vec3& v)
{
    return v.allFinite();
}

// Jolt takes the mass as float: it must stay finite and positive after the conversion (CodeRabbit: a mass of 1e-46
// became 0 and hit Jolt's positive-mass assert)
bool validMass(double m)
{
    return std::isfinite(m) && std::isfinite(float(m)) && float(m) > 0;
}

struct Pose
{
    Vec3 position = Vec3::Zero();
    Quat rotation = Quat::Identity();
    Vec3 scale    = Vec3::Ones();
};

// The pose transformSystem will write for e in phase 6: the root's Transform composed with the LocalTransform chain
// (walked iteratively over the whole chain, bounded by the slot count as transformSystem's depth; CodeRabbit: a
// recursion bound of 64 links stopped short of the root)
Pose worldPose(const Registry& reg, Entity e)
{
    std::vector<Entity> chain;
    const size_t max = reg.slotCount();
    Entity root      = e;
    while (const Parent* p = reg.tryRead<Parent>(root))
    {
        if (chain.size() >= max || !reg.alive(p->entity)) break;
        chain.push_back(root);
        root = p->entity;
    }
    const Transform& t = reg.read<Transform>(root);
    Pose out{t.position(), t.rotation(), t.scale()};
    LocalTransform identity;
    for (size_t k = chain.size(); k-- > 0;)
    {
        const LocalTransform* local = reg.tryRead<LocalTransform>(chain[k]);
        if (!local) local = &identity;
        Pose next;
        next.position = out.position + out.rotation * out.scale.cwiseProduct(local->position);
        next.rotation = out.rotation * local->rotation;
        next.scale    = out.scale.cwiseProduct(local->scale);
        out           = next;
    }
    return out;
}

// Bitwise, as Transform's setters compare (an untouched body compares equal and can sleep)
bool sameBits(double a, double b)
{
    return std::memcmp(&a, &b, sizeof(double)) == 0;
}
bool sameBits(const Vec3& a, const Vec3& b)
{
    return sameBits(a.x(), b.x()) && sameBits(a.y(), b.y()) && sameBits(a.z(), b.z());
}
bool sameBits(const Quat& a, const Quat& b)
{
    return sameBits(a.w(), b.w()) && sameBits(a.x(), b.x()) && sameBits(a.y(), b.y()) && sameBits(a.z(), b.z());
}
}  // namespace

void PhysicsWorld::Impl::markForCreation(Entity e)
{
    if (!markedSet.insert(e).second) return;
    marked.push_back(e);
}

void PhysicsWorld::Impl::consumeLog()
{
    w.structuralLog().consume(
        consumer,
        [&](const StructuralLog::Record& r)
        {
            const ComponentId c = r.component;
            if (!r.added)
            {
                // A destroyed or unloaded entity, a removed Collider or RigidBody: the body goes
                // at once; a removed Parent or NetOwner changes the motion type, a removed
                // WheeledVehicle the body (S28b): recreated
                if (c == Transform::id || c == Collider::id || c == RigidBody::id)
                {
                    auto it = bodies.find(r.entity.index);
                    if (it != bodies.end() && it->second.entity == r.entity) removeBody(r.entity.index);
                    // S29a: the character goes the same way (C4)
                    auto ct = characters.find(r.entity.index);
                    if (ct != characters.end() && ct->second.entity == r.entity) removeCharacter(r.entity.index);
                    characterOverflow.erase(r.entity);
                    // S29b: a client's proxy too
                    auto pt = proxies.find(r.entity.index);
                    if (pt != proxies.end() && pt->second.entity == r.entity) removeProxy(r.entity.index);
                }
                else if (c == Parent::id || c == NetOwner::id || c == WheeledVehicle::id || c == CharacterBody::id)
                    markForCreation(r.entity);
                return;
            }
            if (c == Collider::id || c == RigidBody::id || c == Parent::id || c == NetOwner::id ||
                c == WheeledVehicle::id || c == CharacterBody::id)
                markForCreation(r.entity);
        });
}

void PhysicsWorld::Impl::createMarked()
{
    std::vector<Entity> list;
    list.swap(marked);
    markedSet.clear();
    const bool host = w.isHost();
    for (Entity e : list)
    {
        auto it = bodies.find(e.index);
        if (it != bodies.end()) removeBody(e.index);
        if (characters.count(e.index)) removeCharacter(e.index);
        // S29b: a client's proxy is created again by updateProxies (shape, layer, owner)
        if (proxies.count(e.index)) removeProxy(e.index);
        characterOverflow.erase(e);
        const Registry& reg = w.registry();
        if (!reg.alive(e) || !reg.has<Collider>(e) || !reg.has<RigidBody>(e)) continue;
        // S29a (C2, C4): a character this peer owns gets its CharacterVirtual (on a client only the presence of
        // RigidBody counts: it is not replicated); the host gives a client-owned character its forced-kinematic body
        // (layer Character, C6); a client creates no other bodies (S29b: its proxies are updateProxies')
        if (reg.has<CharacterBody>(e))
        {
            if (w.ownerOf(e) == w.localPeer())
            {
                if (characterSetupValid(e, host)) createCharacter(e);
            }
            else if (host && characterSetupValid(e, true))
                createBody(e);
            continue;
        }
        if (host) createBody(e);
    }
}

JPH::RefConst<JPH::Shape> PhysicsWorld::Impl::colliderShape(Entity e, bool dynamic, bool& triangleMesh)
{
    const Collider& c = w.registry().read<Collider>(e);
    triangleMesh      = false;
    if (!finite(c.halfExtents) || !finite(c.offset) || !std::isfinite(c.friction) || !std::isfinite(c.restitution))
    {
        logOnce(e, "a Collider with non-finite values (no body)");
        return nullptr;
    }
    const Vec3& h = c.halfExtents;
    JPH::RefConst<JPH::Shape> shape;
    switch (c.shape)
    {
        case ShapeType::Box:
            if (!(h.minCoeff() > 0))
            {
                logOnce(e, "a box Collider needs positive halfExtents (no body)");
                return nullptr;
            }
            {
                const float minHalf = float(h.minCoeff());
                shape               = new JPH::BoxShape(toF(h), std::min(JPH::cDefaultConvexRadius, 0.5f * minHalf));
            }
            break;
        case ShapeType::Sphere:
            if (!(h.x() > 0))
            {
                logOnce(e, "a sphere Collider needs halfExtents.x > 0 (no body)");
                return nullptr;
            }
            shape = new JPH::SphereShape(float(h.x()));
            break;
        case ShapeType::Capsule:
            if (!(h.x() > 0) || !(h.y() > 0))
            {
                logOnce(e, "a capsule Collider needs halfExtents.x (radius) and .y (half height) > 0 (no body)");
                return nullptr;
            }
            shape = new JPH::CapsuleShape(float(h.y()), float(h.x()));
            break;
        case ShapeType::Cylinder:
            if (!(h.x() > 0) || !(h.y() > 0))
            {
                logOnce(e, "a cylinder Collider needs halfExtents.x (radius) and .y (half height) > 0 (no body)");
                return nullptr;
            }
            {
                const float r = std::min(JPH::cDefaultConvexRadius, 0.5f * float(std::min(h.x(), h.y())));
                shape         = new JPH::CylinderShape(float(h.y()), float(h.x()), r);
            }
            break;
        case ShapeType::Mesh:
        {
            const int index = w.collisionAssets().index(c.mesh);
            if (index < 0)
            {
                logOnce(e, "the Collider names the unknown collision asset '" + c.mesh + "' (no body)");
                return nullptr;
            }
            triangleMesh = w.collisionAssets().assets()[size_t(index)].hasTriangleMesh;
            if (triangleMesh && dynamic)
            {
                logOnce(e, "the collision asset '" + c.mesh + "' has a triangle mesh: not on a dynamic body (no body)");
                return nullptr;
            }
            shape = assetShape(index);
            if (!shape)
            {
                logOnce(e, "the collision asset '" + c.mesh + "' has no valid shape (no body)");
                return nullptr;
            }
            break;
        }
        default:
            logOnce(e, "an unknown Collider shape (no body)");
            return nullptr;
    }
    if (c.offset != Vec3::Zero()) shape = new JPH::RotatedTranslatedShape(toF(c.offset), JPH::Quat::sIdentity(), shape);
    return shape;
}

void PhysicsWorld::Impl::createBody(Entity e)
{
    const Registry& reg = w.registry();
    const Collider& col = reg.read<Collider>(e);
    const RigidBody& rb = reg.read<RigidBody>(e);
    const Transform& t  = reg.read<Transform>(e);
    BodyEntry b;
    b.entity          = e;
    b.space           = t.space();
    b.child           = reg.has<Parent>(e);
    b.type            = rb.type;
    b.layer           = col.layer;
    b.sensor          = col.layer == CollisionLayer::Trigger;
    b.forcedKinematic = !b.child && w.ownerOf(e) != 0;
    b.character       = !b.child && reg.has<CharacterBody>(e);
    b.radius          = colliderRadius(col, w.collisionAssets());
    if (b.child && rb.type != MotionType::Kinematic)
    {
        logOnce(e, "a child body must be Kinematic (no body)");
        return;
    }
    if (int(rb.type) >= int(MotionType::Count) || !validMass(rb.mass) || !finite(rb.linearVelocity) ||
        !finite(rb.angularVelocity) || !(rb.linearDamping >= 0) || !(rb.angularDamping >= 0) ||
        !std::isfinite(rb.gravityFactor))
    {
        logOnce(e, "a RigidBody with invalid values (mass > 0 as float, finite velocities, damping >= 0; no body)");
        return;
    }
    const bool dynamic              = rb.type == MotionType::Dynamic && !b.forcedKinematic;
    JPH::RefConst<JPH::Shape> shape = colliderShape(e, dynamic, b.triangleMesh);
    if (!shape) return;
    // S28b: a wheeled vehicle's body carries its centre of mass offset
    const WheeledVehicle* vehicle = vehicleOf(e, b);
    if (vehicle) shape = vehicleShape(*vehicle, shape);
    const Pose pose = b.child ? worldPose(reg, e) : Pose{t.position(), t.rotation(), t.scale()};
    if (!finite(pose.position))
    {
        logOnce(e, "a non-finite position (no body)");
        return;
    }
    b.frozen = !(reg.flags(e) & Registry::kSimulated);
    // Held from its first step: a body created (or recreated by a space change) on a chunk without colliders must not
    // be simulated for one Update (review round 3)
    b.held               = heldOnColliders(b, pose.position);
    const MotionType eff = b.effectiveType();
    JPH::BodyCreationSettings s(shape, toR(pose.position), toQ(pose.rotation), joltMotion(eff), objectLayer(b, reg));
    s.mAllowDynamicOrKinematic = true;
    s.mUserData                = entityUserData(e.index, e.generation);
    s.mIsSensor                = b.sensor;
    s.mFriction                = float(col.friction);
    s.mRestitution             = float(col.restitution);
    s.mLinearDamping           = float(rb.linearDamping);
    s.mAngularDamping          = float(rb.angularDamping);
    s.mGravityFactor           = float(rb.gravityFactor);
    s.mMotionQuality           = rb.continuous ? JPH::EMotionQuality::LinearCast : JPH::EMotionQuality::Discrete;
    // No ghost bumps on the internal edges of one compound or mesh (tile seams of a cell, a track); between two bodies
    // (chunk borders) it does not apply (S28 Risk 4)
    s.mEnhancedInternalEdgeRemoval = true;
    if (b.triangleMesh)
    {
        // Jolt computes no mass for a triangle mesh: a kinematic or static body gets a nominal one
        s.mOverrideMassProperties          = JPH::EOverrideMassProperties::MassAndInertiaProvided;
        s.mMassPropertiesOverride.mMass    = float(rb.mass);
        s.mMassPropertiesOverride.mInertia = JPH::Mat44::sScale(float(rb.mass));
    }
    else
    {
        s.mOverrideMassProperties       = JPH::EOverrideMassProperties::CalculateInertia;
        s.mMassPropertiesOverride.mMass = float(rb.mass);
    }
    if (eff == MotionType::Dynamic)
    {
        s.mLinearVelocity  = toF(rb.linearVelocity);
        s.mAngularVelocity = toF(rb.angularVelocity);
    }
    SpaceSystem& sp        = ensureSpace(b.space);
    JPH::BodyInterface& bi = sp.system->GetBodyInterfaceNoLock();
    JPH::Body* body        = bi.CreateBody(s);
    if (!body)
    {
        countOverflow(16, "maxBodies (an entity body)");
        return;
    }
    b.id = body->GetID();
    bi.AddBody(b.id, eff == MotionType::Static ? JPH::EActivation::DontActivate : JPH::EActivation::Activate);
    sp.broadPhaseChurn++;
    b.joltType        = joltMotion(eff);
    b.lastPos         = pose.position;
    b.lastRot         = pose.rotation;
    b.lastLin         = rb.linearVelocity;
    b.lastAng         = rb.angularVelocity;
    b.mass            = rb.mass;
    b.linearDamping   = rb.linearDamping;
    b.angularDamping  = rb.angularDamping;
    b.gravityFactor   = rb.gravityFactor;
    b.continuous      = rb.continuous;
    BodyEntry& entry  = bodies[e.index];
    entry             = b;
    statistics.bodies = uint32_t(bodies.size());
    if (vehicle) createVehicle(entry, *vehicle);
}

bool PhysicsWorld::Impl::heldOnColliders(const BodyEntry& b, const Vec3& position)
{
    if (!anyTerrain || b.child || b.type == MotionType::Static || b.forcedKinematic || b.frozen) return false;
    chunksAround(b.space, position.x(), position.z(), b.radius, scratchChunks);
    for (const ChunkId& c : scratchChunks)
        if (!chunkReady(c)) return true;
    return false;
}

void PhysicsWorld::Impl::removeBody(uint32_t index)
{
    auto it = bodies.find(index);
    if (it == bodies.end()) return;
    eraseContactsOf(index);
    removeVehicle(index);
    if (SpaceSystem* s = space(it->second.space))
    {
        JPH::BodyInterface& bi = s->system->GetBodyInterfaceNoLock();
        bi.RemoveBody(it->second.id);
        bi.DestroyBody(it->second.id);
        s->broadPhaseChurn++;
        capacityFreed = true;
    }
    bodies.erase(it);
    statistics.bodies = uint32_t(bodies.size());
}

void PhysicsWorld::Impl::setMotion(BodyEntry& b, MotionType t)
{
    SpaceSystem* s = space(b.space);
    if (!s) return;
    JPH::BodyInterface& bi    = s->system->GetBodyInterfaceNoLock();
    const JPH::EMotionType jt = joltMotion(t);
    if (jt == b.joltType) return;
    bi.SetMotionType(b.id, jt, t == MotionType::Static ? JPH::EActivation::DontActivate : JPH::EActivation::Activate);
    b.joltType = jt;
}

void PhysicsWorld::Impl::syncBodies(double dt)
{
    Registry& reg = w.registry();
    std::vector<Entity> recreate;
    for (auto& [index, b] : bodies)
    {
        const Entity e = b.entity;
        if (!reg.alive(e)) continue;  // removed by the log next step (cannot happen: the log ran first)
        SpaceSystem* s = space(b.space);
        if (!s) continue;
        JPH::BodyInterface& bi = s->system->GetBodyInterfaceNoLock();
        const Transform& t     = reg.read<Transform>(e);
        const RigidBody& rb    = reg.read<RigidBody>(e);
        // The space follows Transform::space(): the body moves to the other system with its velocities
        if (t.space() != b.space)
        {
            recreate.push_back(e);
            continue;
        }
        // A changed type in place (children stay kinematic, triangle meshes never dynamic)
        if (rb.type != b.type && int(rb.type) < int(MotionType::Count))
        {
            if (b.child && rb.type != MotionType::Kinematic)
                logOnce(e, "a child body must be Kinematic (the type change is ignored)");
            else if (b.triangleMesh && rb.type == MotionType::Dynamic)
                logOnce(e, "a triangle mesh body cannot be Dynamic (the type change is ignored)");
            else
            {
                b.type                       = rb.type;
                const JPH::ObjectLayer layer = objectLayer(b, reg);
                if (bi.GetObjectLayer(b.id) != layer) bi.SetObjectLayer(b.id, layer);
            }
        }
        // S29b: a client-owned character's body leaves the step-ahead pose and the commanded velocity of the movers
        // (characterBodyVelocities) before the update
        if (b.characterVelocity)
        {
            bi.SetPositionAndRotation(b.id, toR(b.lastPos), toQ(b.lastRot), JPH::EActivation::DontActivate);
            bi.SetLinearAndAngularVelocity(b.id, JPH::Vec3::sZero(), JPH::Vec3::sZero());
            b.characterVelocity = false;
        }
        // S29a (C4): a character's body follows its collideWithCharacters (Character / CharacterPassThrough)
        if (b.character)
        {
            const JPH::ObjectLayer layer = objectLayer(b, reg);
            if (bi.GetObjectLayer(b.id) != layer) bi.SetObjectLayer(b.id, layer);
        }
        // Frozen (not Simulated) bodies are static and keep their velocities in RigidBody (§11); held bodies too: their
        // bounds touch a chunk whose colliders are not built yet (streaming, §12.3)
        const bool frozenNow  = !(reg.flags(e) & Registry::kSimulated);
        const bool wasStopped = b.frozen || b.held;
        b.frozen              = frozenNow;
        b.held                = heldOnColliders(b, t.position());
        const MotionType eff  = b.effectiveType();
        const bool resumes    = wasStopped && !(b.frozen || b.held);
        if (joltMotion(eff) != b.joltType)
        {
            setMotion(b, eff);
            // The body restarts at the component state: kinematic bodies keep no velocity of their dynamic past, and
            // the pose is the Transform (a kinematic body is never written back)
            if (eff == MotionType::Kinematic)
                bi.SetLinearAndAngularVelocity(b.id, JPH::Vec3::sZero(), JPH::Vec3::sZero());
            if (!b.child && t.position().allFinite())
            {
                bi.SetPositionAndRotation(
                    b.id, toR(t.position()), toQ(t.rotation()),
                    eff == MotionType::Static ? JPH::EActivation::DontActivate : JPH::EActivation::Activate);
                b.lastPos = t.position();
                b.lastRot = t.rotation();
            }
            // Only finite velocities reach Jolt (CodeRabbit: setVelocity on a static body could store a NaN that the
            // switch to Dynamic passed on), as at creation and in the steady state
            if (eff == MotionType::Dynamic && finite(rb.linearVelocity) && finite(rb.angularVelocity))
            {
                bi.SetLinearAndAngularVelocity(b.id, toF(rb.linearVelocity), toF(rb.angularVelocity));
                b.lastLin = rb.linearVelocity;
                b.lastAng = rb.angularVelocity;
            }
            b.kinematicMoving = false;
        }
        // P9: the touching sets start empty after an unfreeze
        if (resumes) eraseContactsOf(index);
        // The other RigidBody fields, applied in place
        if (rb.mass != b.mass && validMass(rb.mass) && !b.triangleMesh)
        {
            JPH::BodyLockWrite lock(s->system->GetBodyLockInterfaceNoLock(), b.id);
            if (lock.Succeeded() && lock.GetBody().GetMotionPropertiesUnchecked())
            {
                JPH::Body& body          = lock.GetBody();
                JPH::MassProperties mass = body.GetShape()->GetMassProperties();
                mass.ScaleToMass(float(rb.mass));
                body.GetMotionPropertiesUnchecked()->SetMassProperties(JPH::EAllowedDOFs::All, mass);
            }
            b.mass = rb.mass;
        }
        if (rb.linearDamping != b.linearDamping || rb.angularDamping != b.angularDamping ||
            rb.gravityFactor != b.gravityFactor)
        {
            JPH::BodyLockWrite lock(s->system->GetBodyLockInterfaceNoLock(), b.id);
            if (lock.Succeeded() && lock.GetBody().GetMotionPropertiesUnchecked())
            {
                JPH::MotionProperties* mp = lock.GetBody().GetMotionPropertiesUnchecked();
                mp->SetLinearDamping(float(std::max(0.0, rb.linearDamping)));
                mp->SetAngularDamping(float(std::max(0.0, rb.angularDamping)));
                mp->SetGravityFactor(float(rb.gravityFactor));
            }
            b.linearDamping  = rb.linearDamping;
            b.angularDamping = rb.angularDamping;
            b.gravityFactor  = rb.gravityFactor;
        }
        if (rb.continuous != b.continuous)
        {
            bi.SetMotionQuality(b.id, rb.continuous ? JPH::EMotionQuality::LinearCast : JPH::EMotionQuality::Discrete);
            b.continuous = rb.continuous;
        }
        // Game moves (children follow their root after the write-back, exempt here)
        if (!b.child)
        {
            const bool moved = !sameBits(t.position(), b.lastPos) || !sameBits(t.rotation(), b.lastRot);
            if (moved && !finite(t.position()))
                logOnce(e, "a non-finite position (the move is ignored)");
            else if (eff == MotionType::Static)
            {
                if (moved)
                    bi.SetPositionAndRotation(b.id, toR(t.position()), toQ(t.rotation()),
                                              JPH::EActivation::DontActivate);
            }
            else if (eff == MotionType::Kinematic)
            {
                if (moved && t.wasTeleported())
                {
                    bi.SetPositionAndRotation(b.id, toR(t.position()), toQ(t.rotation()), JPH::EActivation::Activate);
                    bi.SetLinearAndAngularVelocity(b.id, JPH::Vec3::sZero(), JPH::Vec3::sZero());
                    b.kinematicMoving = false;
                }
                else if (moved)
                {
                    bi.MoveKinematic(b.id, toR(t.position()), toQ(t.rotation()), float(dt));
                    b.kinematicMoving = true;
                }
                else if (b.kinematicMoving)
                {
                    // Held at one pose: stopped, so it can sleep
                    bi.SetLinearAndAngularVelocity(b.id, JPH::Vec3::sZero(), JPH::Vec3::sZero());
                    b.kinematicMoving = false;
                }
            }
            else
            {
                if (moved)
                    bi.SetPositionAndRotation(b.id, toR(t.position()), toQ(t.rotation()), JPH::EActivation::Activate);
                if (!sameBits(rb.linearVelocity, b.lastLin) || !sameBits(rb.angularVelocity, b.lastAng))
                {
                    if (finite(rb.linearVelocity) && finite(rb.angularVelocity))
                    {
                        bi.SetLinearAndAngularVelocity(b.id, toF(rb.linearVelocity), toF(rb.angularVelocity));
                        bi.ActivateBody(b.id);
                    }
                    b.lastLin = rb.linearVelocity;
                    b.lastAng = rb.angularVelocity;
                }
            }
            if (moved)
            {
                b.lastPos = t.position();
                b.lastRot = t.rotation();
            }
        }
        b.activeBefore = bi.IsActive(b.id);
    }
    // Space changes: recreated in the new space's system in entity order (velocities from RigidBody)
    for (Entity e : recreate)
    {
        removeBody(e.index);
        createBody(e);
    }
}

void PhysicsWorld::Impl::characterBodyVelocities(double dt)
{
    const Registry& reg = w.registry();
    for (auto& [index, b] : bodies)
    {
        if (!b.character || b.joltType != JPH::EMotionType::Kinematic) continue;
        SpaceSystem* s = space(b.space);
        if (!s) continue;
        // The owner's bytes, validated at use (review: a moveVelocity of 1e300 aborted the host in Jolt's assert)
        const CharacterBody* c = reg.tryRead<CharacterBody>(b.entity);
        // Only while its owner is connected (review: a save loaded without that client, or a client that left, kept the
        // last owner velocity on the body forever)
        const std::vector<uint8_t>& peers = w.connectedPeers();
        const bool connected              = std::find(peers.begin(), peers.end(), w.ownerOf(b.entity)) != peers.end();
        std::string error;
        const Vec3 v = connected && c && validCharacterBody(*c, error) ? c->moveVelocity : Vec3::Zero();
        if (v == Vec3::Zero()) continue;
        // One step ahead along the horizontal part: a resting character that touches it at contact distance 0 is not
        // pushed by the velocity alone (Jolt solves the floor first and stops at the velocity reversal), a penetrating
        // one is (as by a local character, whose own update moved into it)
        JPH::BodyInterface& bi = s->system->GetBodyInterfaceNoLock();
        bi.SetPositionAndRotation(b.id, toR(b.lastPos + Vec3(v.x(), 0, v.z()) * dt), toQ(b.lastRot),
                                  JPH::EActivation::DontActivate);
        bi.SetLinearVelocity(b.id, toF(v));
        b.characterVelocity = true;
    }
}

void PhysicsWorld::Impl::writeBack()
{
    Registry& reg   = w.registry();
    uint32_t active = 0, frozen = 0, held = 0;
    for (auto& [index, b] : bodies)
    {
        frozen += b.frozen ? 1 : 0;
        held += b.held ? 1 : 0;
        if (b.child || b.effectiveType() != MotionType::Dynamic) continue;
        SpaceSystem* s = space(b.space);
        if (!s) continue;
        JPH::BodyInterface& bi = s->system->GetBodyInterfaceNoLock();
        const bool activeNow   = bi.IsActive(b.id);
        active += activeNow ? 1 : 0;
        // Active before the update (a body that fell asleep during it writes its last pose) or woken by it
        if (!b.activeBefore && !activeNow) continue;
        JPH::RVec3 p;
        JPH::Quat q;
        bi.GetPositionAndRotation(b.id, p, q);
        JPH::Vec3 lin, ang;
        bi.GetLinearAndAngularVelocity(b.id, lin, ang);
        Transform& t = reg.get<Transform>(b.entity);
        t.setPosition(fromR(p));
        t.setRotation(fromQ(q));
        b.lastPos          = t.position();
        b.lastRot          = t.rotation();
        RigidBody& rb      = reg.get<RigidBody>(b.entity);
        rb.linearVelocity  = fromF(lin);
        rb.angularVelocity = fromF(ang);
        b.lastLin          = rb.linearVelocity;
        b.lastAng          = rb.angularVelocity;
    }
    statistics.active = active;
    statistics.frozen = frozen;
    statistics.held   = held;
}

void PhysicsWorld::Impl::updateChildren()
{
    const Registry& reg = w.registry();
    for (auto& [index, b] : bodies)
    {
        if (!b.child) continue;
        SpaceSystem* s = space(b.space);
        if (!s || !reg.alive(b.entity)) continue;
        const Pose pose = worldPose(reg, b.entity);
        if (sameBits(pose.position, b.lastPos) && sameBits(pose.rotation, b.lastRot)) continue;
        if (!finite(pose.position)) continue;
        s->system->GetBodyInterfaceNoLock().SetPositionAndRotation(b.id, toR(pose.position), toQ(pose.rotation),
                                                                   JPH::EActivation::Activate);
        b.lastPos = pose.position;
        b.lastRot = pose.rotation;
    }
}

}  // namespace Engine
}  // namespace Saiga
