/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// Client proxies (docs/engine_design.md §11 "Clients"; S29b C13): a client creates a kinematic body for each replicated
// root with Collider + RigidBody that it does not own (not a Trigger: sensors are the host's gameplay) within
// SpaceTemplate::clientPhysicsRadius of one of its own players or characters in the same space, removes it beyond the
// radius + 16 m, and places it in every phase 5 at the interpolation buffer's pose of the step (the RenderPose
// timeline: t = hostClock.estimate(step) - interpolationDelaySteps, InterpolationBuffer::peek) with the velocities of
// the forward difference to t + 1 (a character standing on a moving proxy gets its ground velocity). Clients never
// update Jolt: the moved proxies count in the broad-phase churn. Reads Transform, Collider, CharacterBody, Parent,
// Player, the replication's buffers and clock.

#include "saiga/engine/physics/internal/JoltIncludes.h"
#ifndef JPH_DOUBLE_PRECISION
#    error "the physics sources need JPH_DOUBLE_PRECISION"
#endif

#include "saiga/engine/components/CharacterBody.h"
#include "saiga/engine/components/Collider.h"
#include "saiga/engine/components/Parent.h"
#include "saiga/engine/components/Player.h"
#include "saiga/engine/components/RigidBody.h"
#include "saiga/engine/components/Transform.h"
#include "saiga/engine/net/Replication.h"
#include "saiga/engine/physics/CollisionAssets.h"
#include "saiga/engine/physics/internal/Convert.h"
#include "saiga/engine/physics/internal/PhysicsWorldImpl.h"
#include "saiga/engine/world/World.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace Saiga
{
namespace Engine
{
using namespace PhysicsDetail;

namespace
{
bool sameBits(const Vec3& a, const Vec3& b)
{
    return std::memcmp(a.data(), b.data(), 3 * sizeof(double)) == 0;
}
bool sameBits(const Quat& a, const Quat& b)
{
    const double x[4] = {a.w(), a.x(), a.y(), a.z()}, y[4] = {b.w(), b.x(), b.y(), b.z()};
    return std::memcmp(x, y, sizeof(x)) == 0;
}

// The angular velocity that turns a into b in time 1 / perSecond
Vec3 angularVelocity(const Quat& a, const Quat& b, double perSecond)
{
    Quat d = b * a.conjugate();
    d.normalize();
    if (d.w() < 0) d = Quat(-d.w(), -d.x(), -d.y(), -d.z());
    const Vec3 v(d.x(), d.y(), d.z());
    const double s = v.norm();
    if (!(s > 1e-12)) return Vec3::Zero();
    const double angle = 2 * std::atan2(s, d.w());
    return v / s * (angle * perSecond);
}
}  // namespace

const ProxyEntry* PhysicsWorld::Impl::proxyOf(Entity e) const
{
    auto it = proxies.find(e.index);
    return it != proxies.end() && it->second.entity == e ? &it->second : nullptr;
}

bool PhysicsWorld::Impl::createProxy(Entity e, SpaceId spaceId, const Vec3& position, const Quat& rotation)
{
    const Registry& reg = w.registry();
    const Collider& col = reg.read<Collider>(e);
    if (!position.allFinite() || !std::isfinite(rotation.w()) || !std::isfinite(rotation.x()) ||
        !std::isfinite(rotation.y()) || !std::isfinite(rotation.z()))
        return false;
    bool triangleMesh               = false;
    JPH::RefConst<JPH::Shape> shape = colliderShape(e, false, triangleMesh);
    if (!shape) return false;
    // Kinematic in Jolt (a host static body too: it never moves on a client unless its host pose does); the layer of
    // a character's body follows its collideWithCharacters (C6b)
    const JPH::ObjectLayer layer = objectLayerOf(col.layer, MotionType::Kinematic, true, reg.tryRead<CharacterBody>(e));
    SpaceSystem& sp              = ensureSpace(spaceId);
    JPH::BodyCreationSettings s(shape, toR(position), toQ(rotation), JPH::EMotionType::Kinematic, layer);
    s.mUserData                        = entityUserData(e.index, e.generation);
    s.mFriction                        = float(col.friction);
    s.mRestitution                     = float(col.restitution);
    s.mEnhancedInternalEdgeRemoval     = true;
    s.mOverrideMassProperties          = JPH::EOverrideMassProperties::MassAndInertiaProvided;
    s.mMassPropertiesOverride.mMass    = 1;
    s.mMassPropertiesOverride.mInertia = JPH::Mat44::sIdentity();
    JPH::BodyInterface& bi             = sp.system->GetBodyInterfaceNoLock();
    JPH::Body* body                    = bi.CreateBody(s);
    if (!body)
    {
        countOverflow(64, "maxBodies (a client proxy)");
        return false;
    }
    bi.AddBody(body->GetID(), JPH::EActivation::DontActivate);
    sp.broadPhaseChurn++;
    ProxyEntry p;
    p.entity           = e;
    p.space            = spaceId;
    p.id               = body->GetID();
    p.layer            = layer;
    p.lastPos          = position;
    p.lastRot          = rotation;
    p.radius           = colliderRadius(col, w.collisionAssets());
    p.com              = fromF(body->GetShape()->GetCenterOfMass());
    proxies[e.index]   = p;
    statistics.proxies = uint32_t(proxies.size());
    return true;
}

void PhysicsWorld::Impl::removeProxy(uint32_t index)
{
    auto it = proxies.find(index);
    if (it == proxies.end()) return;
    if (SpaceSystem* s = space(it->second.space))
    {
        JPH::BodyInterface& bi = s->system->GetBodyInterfaceNoLock();
        bi.RemoveBody(it->second.id);
        bi.DestroyBody(it->second.id);
        s->broadPhaseChurn++;
        capacityFreed = true;
    }
    proxies.erase(it);
    statistics.proxies = uint32_t(proxies.size());
}

void PhysicsWorld::Impl::updateProxies()
{
    Registry& reg = w.registry();
    // The centres: the own players' roots and the own characters, by space
    struct Centre
    {
        SpaceId space;
        Vec3 position;
    };
    std::vector<Centre> centres;
    reg.view<const Player>().each(
        [&](Entity e, const Player& p)
        {
            if (p.peer != w.localPeer()) return;
            const Transform& t = reg.read<Transform>(w.rootOf(e));
            if (t.position().allFinite()) centres.push_back({t.space(), t.position()});
        });
    for (const auto& [index, c] : characters)
    {
        const Transform& t = reg.read<Transform>(c.entity);
        if (t.position().allFinite()) centres.push_back({t.space(), t.position()});
    }
    // The candidates in entity order: replicated roots with Collider + RigidBody of another owner, not a sensor
    proxyCandidates.clear();
    reg.view<const Collider, const RigidBody>().each(
        [&](Entity e, const Collider& c, const RigidBody&)
        {
            if (c.layer == CollisionLayer::Trigger || reg.has<Parent>(e) || w.ownerOf(e) == w.localPeer()) return;
            if (w.replication().netIdOf(e) == 0) return;
            proxyCandidates.push_back(e);
        });
    std::sort(proxyCandidates.begin(), proxyCandidates.end());
    for (auto& [index, p] : proxies) p.visited = false;

    Replication& rep       = w.replication();
    const double perSecond = w.worldConfig().stepsPerSecond;
    const double t         = rep.clock().estimate(w.stepIndex()) - double(w.worldConfig().interpolationDelaySteps);
    for (Entity e : proxyCandidates)
    {
        // The pose of the step on the RenderPose timeline (a root that never moved has no sample: its Transform)
        const InterpolationBuffer* buffer = rep.buffer(e);
        SpaceId sp                        = 0;
        Vec3 position;
        Quat rotation;
        uint8_t counter = 0;
        if (!buffer || !buffer->peek(t, sp, position, rotation, &counter))
        {
            const Transform& tr = reg.read<Transform>(e);
            sp                  = tr.space();
            position            = tr.position();
            rotation            = tr.rotation();
            buffer              = nullptr;
        }
        if (!position.allFinite()) continue;
        // The distance to the body's bounds, not its origin (review: a large deck whose origin lay beyond the radius
        // got no proxy while a client's character stood on its near end, and the character fell through it)
        // Bodies in a space without a centre are skipped before their bounds are computed (CodeRabbit: the bounds of a
        // mesh asset scan its vertices); a mesh asset's bound is cached (assets are immutable)
        bool anyCentre = false;
        for (const Centre& c : centres) anyCentre = anyCentre || c.space == sp;
        if (!anyCentre && proxies.find(e.index) == proxies.end()) continue;
        const Collider& col = reg.read<Collider>(e);
        double bodyRadius   = 0;
        if (col.shape == ShapeType::Mesh)
        {
            auto cached = assetRadius.find(col.mesh);
            if (cached == assetRadius.end())
            {
                Collider atOrigin = col;
                atOrigin.offset   = Vec3::Zero();
                cached            = assetRadius.emplace(col.mesh, colliderRadius(atOrigin, w.collisionAssets())).first;
            }
            bodyRadius = cached->second + col.offset.norm();
        }
        else
            bodyRadius = colliderRadius(col, w.collisionAssets());
        double nearest = 1e300;
        for (const Centre& c : centres)
            if (c.space == sp) nearest = std::min(nearest, (c.position - position).norm() - bodyRadius);
        const double radius = sp < w.spaceCount() ? w.spaceTemplate(sp).clientPhysicsRadius : 0.0;
        auto it             = proxies.find(e.index);
        // A proxy recreated in another space keeps the snap of the transfer (CodeRabbit: the new proxy took the last
        // command and lay one step ahead on the transfer frame)
        const bool transferred = it != proxies.end() && it->second.entity == e && it->second.space != sp;
        if (it != proxies.end() &&
            (it->second.entity != e || it->second.space != sp || nearest > radius + kProxyHysteresis))
        {
            // Another entity in the slot, another space (recreated there), or beyond the hysteresis
            removeProxy(e.index);
            it = proxies.end();
        }
        bool created = false;
        if (it == proxies.end())
        {
            if (nearest > radius || !createProxy(e, sp, position, rotation)) continue;
            it      = proxies.find(e.index);
            created = true;
        }
        ProxyEntry& p  = it->second;
        p.visited      = true;
        SpaceSystem* s = space(p.space);
        if (!s) continue;
        JPH::BodyInterface& bi = s->system->GetBodyInterfaceNoLock();
        // A character's collideWithCharacters may change (C6)
        const JPH::ObjectLayer layer =
            objectLayerOf(reg.read<Collider>(e).layer, MotionType::Kinematic, true, reg.tryRead<CharacterBody>(e));
        if (layer != p.layer)
        {
            bi.SetObjectLayer(p.id, layer);
            p.layer = layer;
        }
        // The velocities: the forward difference to t + 1 (the buffer holds the future); a dry buffer: the
        // displacement from the last placed pose; a snap (another counter or space between the samples) or a new proxy:
        // none
        Vec3 lin = Vec3::Zero(), ang = Vec3::Zero();
        // The linear velocity of the shape's centre of mass, as Jolt reads contact velocities relative to it
        // (CodeRabbit: an offset box or a mesh whose parts are off its origin, turning about the entity, had a moving
        // centre and no velocity)
        const Vec3 offset  = p.com;
        const bool snapped = transferred || (!created && counter != p.counter);
        if (buffer && !snapped && t + 1 <= buffer->newestStep())
        {
            SpaceId sp1 = 0;
            Vec3 p1;
            Quat q1;
            uint8_t c1 = 0;
            if (buffer->peek(t + 1, sp1, p1, q1, &c1) && c1 == counter && sp1 == sp && p1.allFinite())
            {
                lin = (p1 + q1 * offset - (position + rotation * offset)) * perSecond;
                ang = angularVelocity(rotation, q1, perSecond);
            }
        }
        else if (buffer && !created && !snapped)
        {
            lin = (position + rotation * offset - (p.lastPos + p.lastRot * offset)) * perSecond;
            ang = angularVelocity(p.lastRot, rotation, perSecond);
        }
        // A character's proxy moves with its owner's commanded velocity (CharacterBody::moveVelocity) and lies one step
        // ahead along its horizontal part: the local characters are pushed by it as by a local character (C6, Jolt's
        // moving-contact rule; a character blocked by the local one does not move on the host, so its displacement
        // would push nothing, and a contact at distance 0 pushes no resting character in Jolt)
        // The owner's bytes are validated at use (review: a huge moveVelocity hit Jolt's assert), and a snap keeps no
        // velocity (review: a teleported character's proxy kept pushing)
        if (const CharacterBody* cb = reg.tryRead<CharacterBody>(e))
        {
            std::string error;
            lin = !snapped && validCharacterBody(*cb, error) ? cb->moveVelocity : Vec3::Zero();
            ang = Vec3::Zero();
            position += Vec3(lin.x(), 0, lin.z()) / perSecond;
        }
        p.counter = counter;
        if (!sameBits(position, p.lastPos) || !sameBits(rotation, p.lastRot))
        {
            bi.SetPositionAndRotation(p.id, toR(position), toQ(rotation), JPH::EActivation::DontActivate);
            p.lastPos = position;
            p.lastRot = rotation;
            // Jolt's quad tree only widens a moved body's bounds: rebuilt after enough churn (no Update on clients)
            s->broadPhaseChurn++;
        }
        if (!sameBits(lin, p.lastLin) || !sameBits(ang, p.lastAng))
        {
            bi.SetLinearAndAngularVelocity(p.id, toF(lin), toF(ang));
            p.lastLin = lin;
            p.lastAng = ang;
        }
    }
    // Proxies of entities that are no candidates any more (owned now, a sensor, a child)
    std::vector<uint32_t> gone;
    for (const auto& [index, p] : proxies)
        if (!p.visited) gone.push_back(index);
    for (uint32_t index : gone) removeProxy(index);
}

// ---- PhysicsWorld
// ----------------------------------------------------------------------------------------------------

bool PhysicsWorld::hasProxy(Entity e) const
{
    return impl->proxyOf(e) != nullptr;
}

bool PhysicsWorld::proxyPose(Entity e, Vec3& position, Quat& rotation, Vec3& linear, Vec3& angular) const
{
    const ProxyEntry* p = impl->proxyOf(e);
    if (!p) return false;
    const Impl::SpaceSystem* s = impl->space(p->space);
    if (!s) return false;
    JPH::RVec3 pos;
    JPH::Quat rot;
    JPH::BodyInterface& bi = s->system->GetBodyInterfaceNoLock();
    bi.GetPositionAndRotation(p->id, pos, rot);
    position = fromR(pos);
    rotation = fromQ(rot);
    JPH::Vec3 lin, ang;
    bi.GetLinearAndAngularVelocity(p->id, lin, ang);
    linear  = fromF(lin);
    angular = fromF(ang);
    return true;
}

}  // namespace Engine
}  // namespace Saiga
