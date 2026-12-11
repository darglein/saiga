/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// PhysicsWorld: the spaces' Jolt systems (created on first use with the floor plane and the setup statics), Jolt's job
// system and temp allocator, the world colliders' user data, the motion API through RigidBody and the introspection.

#include "saiga/engine/physics/internal/JoltIncludes.h"
#ifndef JPH_DOUBLE_PRECISION
#    error "the physics sources need JPH_DOUBLE_PRECISION"
#endif

#include "saiga/engine/components/CharacterBody.h"
#include "saiga/engine/components/RigidBody.h"
#include "saiga/engine/core/Log.h"
#include "saiga/engine/physics/PhysicsWorld.h"
#include "saiga/engine/physics/internal/Convert.h"
#include "saiga/engine/physics/internal/PhysicsWorldImpl.h"
#include "saiga/engine/world/World.h"

#include <algorithm>

namespace Saiga
{
namespace Engine
{
using namespace PhysicsDetail;

PhysicsWorld::Impl::Impl(World& world, PhysicsWorld& owner) : w(world), self(owner), cfg(world.worldConfig().physics)
{
    // Before any entity exists: every create reaches the bodies through the log; the profiler scopes are created by the
    // first step
    initJoltProcess();
    consumer      = w.structuralLog().addConsumer();
    workerThreads = w.workerThreads();
    // Before phase 1 (exclusive): the spaces' flags after a reset (load, replaceGeneration, Resync)
    stepStartHook = w.addStepStartHook(
        [this]()
        {
            if (spaceFlagsDirty) refreshSpaceFlags();
        });
}

PhysicsWorld::Impl::~Impl()
{
    // Late pool completions apply nothing
    *alive = false;
    // The World's log and hooks outlive this (members declared before physicsPtr): no cursor keeps records alive
    // (CodeRabbit)
    w.structuralLog().removeConsumer(consumer);
    w.removeStepStartHook(stepStartHook);
    // The vehicle constraints before their bodies (S28b)
    while (!vehicles.empty()) removeVehicle(vehicles.begin()->first);
    // S29a: the characters remove their inner bodies themselves (before the systems' bodies go)
    for (auto& s : spaces)
        if (s) s->characterList.mCharacters.clear();
    characters.clear();
    proxies.clear();
    // The bodies before their systems (the systems own the body manager)
    for (auto& s : spaces)
    {
        if (!s) continue;
        JPH::BodyInterface& bi = s->system->GetBodyInterfaceNoLock();
        JPH::BodyIDVector ids;
        s->system->GetBodies(ids);
        if (!ids.empty())
        {
            bi.RemoveBodies(ids.data(), int(ids.size()));
            bi.DestroyBodies(ids.data(), int(ids.size()));
        }
    }
    spaces.clear();
    jobs.reset();
    temp.reset();
}

PhysicsWorld::Impl::SpaceSystem& PhysicsWorld::Impl::ensureSpace(SpaceId s)
{
    SAIGA_ASSERT(s < w.spaceCount(), "physics: an unknown space");
    if (spaces.size() <= s) spaces.resize(w.spaceCount());
    if (spaces[s]) return *spaces[s];
    spaces[s]        = makeSpaceSystem(s, cfg);
    SpaceSystem& sys = *spaces[s];
    statistics.spaces++;
    // Terrain-less spaces (flat and enclosed): the floor plane at y = 0 over the space (P12), so the collision floor
    // equals terrainHeight everywhere; S29a (C12): not with SpaceTemplate::floorPlane false
    if (!w.spaceHasTerrain(s) && w.spaceTemplate(s).floorPlane)
    {
        const double half = 0.5 * w.spaceTemplate(s).sizeMeters();
        JPH::RefConst<JPH::Shape> plane =
            new JPH::PlaneShape(JPH::Plane(JPH::Vec3(0, 1, 0), 0), nullptr, float(half + 1.0));
        ColliderKey key;
        key.kind  = HitKind::Floor;
        key.space = s;
        sys.floor = addStaticCollider(sys, plane.GetPtr(), JPH::RVec3(half, 0, half), JPH::Quat::sIdentity(), key);
    }
    // The setup statics of the space (WorldSetup::collisionAssets, addStatic), in list order
    const std::vector<CollisionStatic>& statics = w.collisionAssets().statics();
    for (size_t i = 0; i < statics.size(); ++i)
    {
        if (statics[i].space != s) continue;
        const JPH::Shape* shape = assetShape(w.collisionAssets().index(statics[i].asset));
        if (!shape) continue;
        ColliderKey key;
        key.kind  = HitKind::SetupStatic;
        key.space = s;
        key.cell  = uint32_t(i);
        sys.setupStatics.push_back(
            addStaticCollider(sys, shape, toR(statics[i].position), toQ(statics[i].rotation), key));
    }
    return sys;
}

JPH::JobSystem& PhysicsWorld::Impl::jobSystem()
{
    const int threads = cfg.jobThreads > 0 ? cfg.jobThreads : workerThreads;
    if (!jobs || jobThreadsNow != threads)
    {
        jobs.reset();
        if (threads <= 1)
            jobs = std::make_unique<JPH::JobSystemSingleThreaded>(JPH::cMaxPhysicsJobs);
        else
            jobs =
                std::make_unique<JPH::JobSystemThreadPool>(JPH::cMaxPhysicsJobs, JPH::cMaxPhysicsBarriers, threads - 1);
        jobThreadsNow = threads;
    }
    return *jobs;
}

JPH::TempAllocator& PhysicsWorld::Impl::tempAllocator()
{
    if (!temp) temp = std::make_unique<JPH::TempAllocatorImplWithMallocFallback>(JPH::uint(cfg.tempAllocatorBytes));
    return *temp;
}

uint64_t PhysicsWorld::Impl::addColliderSlot(const ColliderKey& key)
{
    uint32_t slot;
    if (!freeColliderSlots.empty())
    {
        // The smallest free slot (deterministic reuse)
        auto it = std::min_element(freeColliderSlots.begin(), freeColliderSlots.end());
        slot    = *it;
        freeColliderSlots.erase(it);
        colliderSlots[slot] = key;
    }
    else
    {
        slot = uint32_t(colliderSlots.size());
        colliderSlots.push_back(key);
    }
    return kColliderTag | slot;
}

void PhysicsWorld::Impl::freeColliderSlot(uint64_t userData)
{
    if (!(userData & kColliderTag)) return;
    const uint32_t slot = uint32_t(userData & 0xffffffffu);
    if (slot < colliderSlots.size())
    {
        colliderSlots[slot] = ColliderKey();
        freeColliderSlots.push_back(slot);
    }
}

JPH::BodyID PhysicsWorld::Impl::addStaticCollider(SpaceSystem& s, const JPH::Shape* shape, const JPH::RVec3& position,
                                                  const JPH::Quat& rotation, const ColliderKey& key, float friction)
{
    JPH::BodyCreationSettings settings(shape, position, rotation, JPH::EMotionType::Static, Layer::NonMoving);
    settings.mUserData     = addColliderSlot(key);
    settings.mFriction     = friction;
    JPH::BodyInterface& bi = s.system->GetBodyInterfaceNoLock();
    JPH::Body* body        = bi.CreateBody(settings);
    if (!body)
    {
        freeColliderSlot(settings.mUserData);
        countOverflow(8, "maxBodies (a world collider)");
        return JPH::BodyID();
    }
    bi.AddBody(body->GetID(), JPH::EActivation::DontActivate);
    s.broadPhaseChurn++;
    return body->GetID();
}

void PhysicsWorld::Impl::removeStaticCollider(SpaceSystem& s, JPH::BodyID& id)
{
    if (id.IsInvalid()) return;
    JPH::BodyInterface& bi = s.system->GetBodyInterfaceNoLock();
    eraseContactsOfBody(s.space, id);
    freeColliderSlot(bi.GetUserData(id));
    bi.RemoveBody(id);
    bi.DestroyBody(id);
    s.broadPhaseChurn++;
    capacityFreed = true;
    id            = JPH::BodyID();
}

void PhysicsWorld::Impl::countOverflow(uint32_t kind, const char* what)
{
    statistics.overflows++;
    if (overflowKinds & kind) return;
    overflowKinds |= kind;
    SAIGA_LOG("physics", "a Jolt capacity is exhausted: %s (contacts or bodies are dropped; PhysicsConfig)", what);
}

void PhysicsWorld::Impl::logOnce(Entity e, const std::string& message)
{
    if (!logged.insert(e).second) return;
    SAIGA_LOG("physics", "entity %u:%u: %s", unsigned(e.index), unsigned(e.generation), message.c_str());
}

// ---- PhysicsWorld
// ----------------------------------------------------------------------------------------------------

PhysicsWorld::PhysicsWorld(World& world) : impl(std::make_unique<Impl>(world, *this)) {}

PhysicsWorld::~PhysicsWorld() = default;

void PhysicsWorld::addImpulse(Entity e, const Vec3& impulse)
{
    RigidBody* rb = impl->w.tryGet<RigidBody>(e);
    SAIGA_ASSERT(rb, "PhysicsWorld::addImpulse: the entity has no RigidBody");
    if (!rb || rb->type != MotionType::Dynamic || !(rb->mass > 0)) return;
    // S29a (C4b): characters move by intent and ownerImpulse
    if (impl->w.has<CharacterBody>(e)) return;
    rb->linearVelocity += impulse / rb->mass;
}

void PhysicsWorld::setVelocity(Entity e, const Vec3& v)
{
    RigidBody* rb = impl->w.tryGet<RigidBody>(e);
    SAIGA_ASSERT(rb, "PhysicsWorld::setVelocity: the entity has no RigidBody");
    if (!rb || impl->w.has<CharacterBody>(e)) return;
    rb->linearVelocity = v;
}

Vec3 PhysicsWorld::velocity(Entity e) const
{
    // S29a (C5): a character's velocity counts its external part once
    // Presence first: a declared system that only reads RigidBody may query plain bodies (CodeRabbit)
    if (impl->w.has<CharacterBody>(e))
    {
        const CharacterBody* c = impl->w.tryRead<CharacterBody>(e);
        return c->velocity + c->externalVelocity;
    }
    const RigidBody* rb = impl->w.tryRead<RigidBody>(e);
    return rb ? rb->linearVelocity : Vec3::Zero();
}

bool PhysicsWorld::hasCharacter(Entity e) const
{
    auto it = impl->characters.find(e.index);
    return it != impl->characters.end() && it->second.entity == e;
}

void PhysicsWorld::colliderChanged(Entity e)
{
    // By the current components and ownership, not by whether the last creation succeeded (CodeRabbit: a valid Collider
    // that replaced a rejected one was dropped, so the character never came back); S29b: and a proxy gets the new shape
    const World& w = impl->w;
    if (hasCharacter(e) || hasProxy(e) ||
        (w.registry().alive(e) && w.has<CharacterBody>(e) && w.has<Collider>(e) && w.has<RigidBody>(e) &&
         w.ownerOf(w.rootOf(e)) == w.localPeer()))
        impl->markForCreation(e);
}

Entity PhysicsWorld::Impl::entityAt(uint32_t index) const
{
    auto b = bodies.find(index);
    if (b != bodies.end()) return b->second.entity;
    auto c = characters.find(index);
    if (c != characters.end()) return c->second.entity;
    // S29b: a client's proxy names its entity (a character's groundEntity, rays and overlaps)
    auto p = proxies.find(index);
    if (p != proxies.end()) return p->second.entity;
    return Entity{};
}

const PhysicsStats& PhysicsWorld::stats() const
{
    return impl->statistics;
}

bool PhysicsWorld::hasBody(Entity e) const
{
    auto it = impl->bodies.find(e.index);
    return it != impl->bodies.end() && it->second.entity == e;
}

MotionType PhysicsWorld::bodyMotionType(Entity e) const
{
    auto it = impl->bodies.find(e.index);
    if (it == impl->bodies.end() || it->second.entity != e) return MotionType::Count;
    switch (it->second.joltType)
    {
        case JPH::EMotionType::Static:
            return MotionType::Static;
        case JPH::EMotionType::Kinematic:
            return MotionType::Kinematic;
        default:
            return MotionType::Dynamic;
    }
}

bool PhysicsWorld::bodyActive(Entity e) const
{
    auto it = impl->bodies.find(e.index);
    if (it == impl->bodies.end() || it->second.entity != e) return false;
    const Impl::SpaceSystem* s = impl->space(it->second.space);
    return s && s->system->GetBodyInterfaceNoLock().IsActive(it->second.id);
}

bool PhysicsWorld::spaceCreated(SpaceId space) const
{
    return impl->space(space) != nullptr;
}

void PhysicsWorld::setWorkerThreads(int n)
{
    impl->workerThreads = std::max(1, n);
}

}  // namespace Engine
}  // namespace Saiga
