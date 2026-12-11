/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// physicsSystem (phase 5, both roles, exclusive; after owner_pose): the steps of PhysicsWorld::step (the log, the
// motion sync, Jolt's update per space in SpaceId order, the write-back in entity order, the kinematic children) and
// the contacts as ContactEvents (S28 P9; S29a: inner bodies of characters are entity bodies). Reads Collider,
// RigidBody, Parent, LocalTransform, NetOwner; writes Transform and RigidBody (active dynamic bodies); emits
// ContactEvent.

#include "saiga/engine/physics/internal/JoltIncludes.h"
#ifndef JPH_DOUBLE_PRECISION
#    error "the physics sources need JPH_DOUBLE_PRECISION"
#endif

#include "saiga/engine/core/Profiler.h"
#include "saiga/engine/physics/Systems.h"
#include "saiga/engine/physics/internal/Convert.h"
#include "saiga/engine/physics/internal/PhysicsWorldImpl.h"
#include "saiga/engine/world/Events.h"
#include "saiga/engine/world/World.h"

#include <chrono>

namespace Saiga
{
namespace Engine
{
using namespace PhysicsDetail;

void physicsSystem(World& world, double dt)
{
    world.physicsForUpdate().step(dt);
}

void PhysicsWorld::step(double dt)
{
    Impl& m     = *impl;
    Profiler& p = m.w.profiler();
    // No clock calls without profiling (WorldSetup::profiling; CodeRabbit): stepMs stays 0 then
    const bool timed = p.enabled;
    const auto t0    = timed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
    if (m.scopeSync < 0)
    {
        m.scopeSync       = p.scope("physics/sync");
        m.scopeUpdate     = p.scope("physics/update");
        m.scopeWriteback  = p.scope("physics/writeback");
        m.counterBodies   = p.counter("physics/bodies");
        m.counterActive   = p.counter("physics/active");
        m.counterContacts = p.counter("physics/contacts");
    }
    const bool host = m.w.isHost();
    {
        Profiler::Timer timer(p, m.scopeSync);
        // The contact begins of an aborted step (the step index did not advance since they were emitted) are emitted
        // again and kept: processContacts adds this step's new ones, so a second abort replays both (CodeRabbit)
        if (m.lastContactsStep == m.w.stepIndex())
            for (const ContactEvent& ev : m.lastContacts) m.w.events.emit(ev);
        else
            m.lastContacts.clear();
        m.lastContactsStep = m.w.stepIndex();
        m.consumeLog();
        // S29a (C4b): characters whose inner body did not fit are retried once capacity was freed (after the log's
        // removals, before the chunks' retry, which always takes the flag: review, an overflowed character was
        // retried every step while no chunk was incomplete)
        if (m.capacityFreed && !m.characterOverflow.empty())
            for (Entity e : m.characterOverflow) m.markForCreation(e);
        m.retryIncomplete();
        m.createMarked();
        m.updateCollisionSets();
        // S29b (C13): the client's proxies on the interpolation timeline
        if (!host) m.updateProxies();
        if (host)
        {
            m.syncBodies(dt);
            m.syncVehicles();
            // S29b (C14): the clients' pushes of this step against the present bodies, in (peer, character, body) order
            m.applyPushes(dt);
        }
    }
    // S29a (C4b): the inner bodies of characters are active in every step (Jolt disables their sleeping), so a space
    // with a character updates every step (sensors and contacts of characters)
    if (host && (!m.bodies.empty() || !m.characters.empty()))
    {
        Profiler::Timer timer(p, m.scopeUpdate);
        for (auto& s : m.spaces)
        {
            if (!s) continue;
            if (s->system->GetNumActiveBodies(JPH::EBodyType::RigidBody) == 0) continue;
            const JPH::EPhysicsUpdateError e =
                s->system->Update(float(dt), m.cfg.collisionSteps, &m.tempAllocator(), &m.jobSystem());
            s->broadPhaseChurn = 0;
            if (e != JPH::EPhysicsUpdateError::None)
            {
                if ((e & JPH::EPhysicsUpdateError::ManifoldCacheFull) != JPH::EPhysicsUpdateError::None)
                    m.countOverflow(1, "the manifold cache (maxContactConstraints)");
                if ((e & JPH::EPhysicsUpdateError::BodyPairCacheFull) != JPH::EPhysicsUpdateError::None)
                    m.countOverflow(2, "the body pair cache (maxBodyPairs)");
                if ((e & JPH::EPhysicsUpdateError::ContactConstraintsFull) != JPH::EPhysicsUpdateError::None)
                    m.countOverflow(4, "the contact constraints (maxContactConstraints)");
            }
        }
    }
    // S29b (C6): the host's bodies of client-owned characters carry their owners' commanded velocity for the movers
    if (host) m.characterBodyVelocities(dt);
    // Spaces whose Update did not run (clients, no active bodies) rebuild their broad phase after enough churn
    for (auto& s : m.spaces)
    {
        if (!s || s->broadPhaseChurn < PhysicsDetail::kBroadPhaseChurn) continue;
        s->system->OptimizeBroadPhase();
        s->broadPhaseChurn = 0;
        m.statistics.broadPhaseRebuilds++;
    }
    if (!host) m.statistics.active = 0;
    // S29a (C4b): the inner bodies of characters count as active, on clients too (CodeRabbit)
    if (!host) m.statistics.active += uint32_t(m.characters.size());
    if (host)
    {
        Profiler::Timer timer(p, m.scopeWriteback);
        m.writeBack();
        m.statistics.active += uint32_t(m.characters.size());
        m.writeVehicles();
        m.updateChildren();
        m.processContacts();
    }
    p.setCounter(m.counterBodies, double(m.statistics.bodies));
    p.setCounter(m.counterActive, double(m.statistics.active));
    m.statistics.stepMs =
        timed ? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() : 0.0;
}

// ---- contacts (P9)
// ---------------------------------------------------------------------------------------------------

bool PhysicsWorld::Impl::pairKeyOf(uint64_t user1, uint64_t user2, PairKey& key, bool& swapped) const
{
    const bool c1 = (user1 & kColliderTag) != 0, c2 = (user2 & kColliderTag) != 0;
    if (c1 && c2) return false;
    auto entityOf = [](uint64_t u, uint32_t& index, uint32_t& gen)
    {
        index = uint32_t(u & 0xffffffffu);
        gen   = uint32_t((u >> 32) & 0x7fffffffu);
    };
    auto colliderOf = [&](uint64_t u, ColliderKey& out)
    {
        const uint32_t slot = uint32_t(u & 0xffffffffu);
        if (slot >= colliderSlots.size()) return false;
        out = colliderSlots[slot];
        return out.kind != HitKind::None;
    };
    key = PairKey();
    if (!c1 && !c2)
    {
        uint32_t i1, g1, i2, g2;
        entityOf(user1, i1, g1);
        entityOf(user2, i2, g2);
        swapped    = i2 < i1;
        key.aIndex = swapped ? i2 : i1;
        key.aGen   = swapped ? g2 : g1;
        key.bIndex = swapped ? i1 : i2;
        key.bGen   = swapped ? g1 : g2;
        return true;
    }
    key.world = true;
    if (!c1)
    {
        swapped = false;
        entityOf(user1, key.aIndex, key.aGen);
        return colliderOf(user2, key.collider);
    }
    swapped = true;
    entityOf(user2, key.aIndex, key.aGen);
    return colliderOf(user1, key.collider);
}

void PhysicsWorld::Impl::eraseContactsOf(uint32_t entityIndex)
{
    for (auto it = touching.begin(); it != touching.end();)
    {
        const bool involved = it->first.aIndex == entityIndex || (!it->first.world && it->first.bIndex == entityIndex);
        if (!involved)
        {
            ++it;
            continue;
        }
        for (const SubKey& s : it->second.subs) subToPair.erase(s);
        it = touching.erase(it);
    }
}

void PhysicsWorld::Impl::eraseContactsOfBody(SpaceId sp, JPH::BodyID id)
{
    for (auto it = touching.begin(); it != touching.end();)
    {
        if (it->second.space != sp || (it->second.body1 != id && it->second.body2 != id))
        {
            ++it;
            continue;
        }
        for (const SubKey& s : it->second.subs) subToPair.erase(s);
        it = touching.erase(it);
    }
}

void PhysicsWorld::Impl::processContacts()
{
    struct BatchInfo
    {
        bool wasEmpty = true;
        bool hasAdd   = false;
        SubKey first;
        Vec3 point = Vec3::Zero(), normal = Vec3::Zero();
        std::set<SubKey> added;
    };
    std::map<PairKey, BatchInfo> batch;
    std::vector<ContactAdded> adds;
    std::vector<SubKey> removes;
    for (auto& s : spaces)
    {
        if (!s) continue;
        std::lock_guard<std::mutex> lock(s->contacts.mutex);
        adds.insert(adds.end(), s->contacts.added.begin(), s->contacts.added.end());
        removes.insert(removes.end(), s->contacts.removed.begin(), s->contacts.removed.end());
        s->contacts.added.clear();
        s->contacts.removed.clear();
    }
    // Jolt's callback order depends on its threads: sorted first
    std::sort(adds.begin(), adds.end(), [](const ContactAdded& a, const ContactAdded& b) { return a.key < b.key; });
    std::sort(removes.begin(), removes.end());
    auto bodyActive = [&](SpaceId sp, JPH::BodyID id, bool& exists)
    {
        exists                 = false;
        const SpaceSystem* sys = space(sp);
        if (!sys) return false;
        JPH::BodyInterface& bi = sys->system->GetBodyInterfaceNoLock();
        if (!bi.IsAdded(id)) return false;
        exists = true;
        return bi.IsActive(id);
    };
    // 1. Every add (idempotent)
    for (const ContactAdded& a : adds)
    {
        PairKey key;
        bool swapped = false;
        if (!pairKeyOf(a.user1, a.user2, key, swapped)) continue;
        // Only live entities (a body removed in this step has no pair; S29a: a character's inner body is an entity
        // body)
        if (!entityAt(key.aIndex).valid()) continue;
        if (!key.world && !entityAt(key.bIndex).valid()) continue;
        PairState& st     = touching[key];
        auto [bit, first] = batch.try_emplace(key);
        BatchInfo& info   = bit->second;
        if (first) info.wasEmpty = st.subs.empty();
        if (!info.hasAdd || a.key < info.first)
        {
            info.hasAdd = true;
            info.first  = a.key;
            info.point  = fromR(a.point);
            info.normal = swapped ? Vec3(-fromF(a.normal)) : fromF(a.normal);
        }
        info.added.insert(a.key);
        st.subs.insert(a.key);
        st.space         = SpaceId(a.key.space);
        st.body1         = a.body1;
        st.body2         = a.body2;
        subToPair[a.key] = key;
    }
    // 2. Every remove: a sleep-caused removal (both bodies exist, none active) keeps the pair as retained
    for (const SubKey& r : removes)
    {
        auto it = subToPair.find(r);
        if (it == subToPair.end()) continue;
        const PairKey key = it->second;
        auto pit          = touching.find(key);
        if (pit == touching.end())
        {
            subToPair.erase(it);
            continue;
        }
        PairState& st     = pit->second;
        auto [bit, first] = batch.try_emplace(key);
        if (first) bit->second.wasEmpty = st.subs.empty();
        bool e1 = false, e2 = false;
        const bool a1 = bodyActive(st.space, st.body1, e1), a2 = bodyActive(st.space, st.body2, e2);
        if (e1 && e2 && !a1 && !a2)
        {
            st.retained = true;
            continue;
        }
        st.subs.erase(r);
        subToPair.erase(it);
    }
    // 3. Retained pairs whose bodies are active again: only what was re-added in this update stays
    for (auto it = touching.begin(); it != touching.end();)
    {
        PairState& st = it->second;
        if (st.retained)
        {
            bool e1 = false, e2 = false;
            const bool a1 = bodyActive(st.space, st.body1, e1), a2 = bodyActive(st.space, st.body2, e2);
            if (a1 || a2)
            {
                auto bit = batch.find(it->first);
                std::set<SubKey> keep;
                if (bit != batch.end()) keep = bit->second.added;
                for (const SubKey& s : st.subs)
                    if (!keep.count(s)) subToPair.erase(s);
                st.subs.swap(keep);
                st.retained = false;
            }
        }
        if (st.subs.empty())
            it = touching.erase(it);
        else
            ++it;
    }
    // 4. Events in key order: a pair that was empty before the batch and touches after it. They are kept with the step
    // index: a later phase of this step may abort it (the world stays usable, the step index does not advance, its
    // emitted events are dropped), then the next physics step emits them again before its own (CodeRabbit: the begin
    // was lost while the pair stayed in touching)
    uint64_t emitted = 0;
    for (const auto& [key, info] : batch)
    {
        if (!info.wasEmpty || !info.hasAdd) continue;
        if (!touching.count(key)) continue;
        const Entity a = entityAt(key.aIndex);
        if (!a.valid()) continue;
        ContactEvent ev;
        ev.a = a;
        if (!key.world)
        {
            ev.b = entityAt(key.bIndex);
            if (!ev.b.valid()) continue;
        }
        ev.point  = info.point;
        ev.normal = info.normal;
        w.events.emit(ev);
        lastContacts.push_back(ev);
        emitted++;
    }
    statistics.contacts += emitted;
    w.profiler().setCounter(counterContacts, double(emitted));
}

}  // namespace Engine
}  // namespace Saiga
