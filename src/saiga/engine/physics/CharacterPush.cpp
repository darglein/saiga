/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// Pushing (docs/engine_design.md §11 "Pushing"; S29b C14): a client's character pushes host-owned dynamic bodies. The
// owning client records, after the mover's update, the deepest contact per (character, proxy of a host-owned
// non-character body) and sends it as PushImpulse (the point in the body's frame, the normal, the character's velocity:
// the client does not know the body's mass). The host validates the message (phase 1), keeps the newest per (peer,
// character, body) and applies the queue before its next update with Jolt's push rule (CharacterVirtual::HandleContact
// without its penetration term) against the present body: the relative speed along the normal, the impulse clamped to
// maxStrength * dt of the host's copy of the owner's CharacterBody, the downward part removed. Reads Transform,
// Collider, RigidBody, CharacterBody, Parent, NetOwner.

#include "saiga/engine/physics/internal/JoltIncludes.h"
#ifndef JPH_DOUBLE_PRECISION
#    error "the physics sources need JPH_DOUBLE_PRECISION"
#endif

#include "saiga/engine/components/CharacterBody.h"
#include "saiga/engine/components/Collider.h"
#include "saiga/engine/components/Parent.h"
#include "saiga/engine/components/RigidBody.h"
#include "saiga/engine/components/Transform.h"
#include "saiga/engine/net/EngineMessages.h"
#include "saiga/engine/net/Replication.h"
#include "saiga/engine/physics/CollisionAssets.h"
#include "saiga/engine/physics/internal/Convert.h"
#include "saiga/engine/physics/internal/PhysicsWorldImpl.h"
#include "saiga/engine/world/World.h"

#include <cmath>
#include <map>

namespace Saiga
{
namespace Engine
{
using namespace PhysicsDetail;

namespace
{
// Jolt's damping of the push (CharacterVirtual::HandleContact)
constexpr double kPushDamping = 0.9;
// The slack of the host's checks: a point within the body's bounding radius + this, the contact within the character's
// bounds + kPushReach of the host's copy of the owner pose (latency), a velocity within 2x the character's commanded
// one (moveVelocity) + 1 m/s
constexpr double kPointSlack = 0.1, kPushReach = 2, kVelocitySlack = 1;
// The host's cap of a pushing character's strength (N): maxStrength is the owner's bytes (review: a client set 1e6 and
// launched a 20 kg box at Jolt's maximum speed)
constexpr double kMaxPushStrength = 1000;
// An upward push (normal.y below -kUpwardNormal) needs the contact within kTopSlack of the character's top
constexpr double kUpwardNormal = 0.7, kTopSlack = 0.3;
}  // namespace

void PhysicsWorld::Impl::sendPushes(Entity character, const JPH::CharacterVirtual& v, const Vec3& velocity)
{
    Replication& rep = w.replication();
    const NetId cid  = rep.netIdOf(character);
    if (cid == 0) return;
    const Registry& reg = w.registry();
    // The deepest contact per proxy (ties: the smaller sub-shape), in entity order
    std::map<uint32_t, const JPH::CharacterContact*> deepest;
    for (const JPH::CharacterContact& ct : v.GetActiveContacts())
    {
        if (!ct.mHadCollision || ct.mWasDiscarded || ct.mIsSensorB || ct.mBodyB.IsInvalid()) continue;
        if (ct.mUserData & kColliderTag) continue;
        const uint32_t index = uint32_t(ct.mUserData & 0xffffffffu);
        auto p               = proxies.find(index);
        if (p == proxies.end() || (p->second.entity.generation & 0x7fffffffu) != uint32_t((ct.mUserData >> 32)))
            continue;
        const Entity body = p->second.entity;
        // Characters are pushed by nobody (C6: they move out of the way); only host-owned bodies
        if (w.ownerOf(body) != 0 || reg.has<CharacterBody>(body)) continue;
        // Standing on top of it: Jolt removes the downward part of the impulse, nothing is left
        const Vec3 n = fromF(ct.mContactNormal);
        if (n.y() > 0 && Vec3(n.x(), 0, n.z()).norm() < 1e-3) continue;
        auto [it, first] = deepest.try_emplace(index, &ct);
        if (first) continue;
        const JPH::CharacterContact& b = *it->second;
        if (ct.mDistance < b.mDistance ||
            (ct.mDistance == b.mDistance && ct.mSubShapeIDB.GetValue() < b.mSubShapeIDB.GetValue()))
            it->second = &ct;
    }
    for (const auto& [index, ct] : deepest)
    {
        const ProxyEntry& p = proxies.at(index);
        PushImpulseMessage m;
        m.character = cid;
        m.body      = rep.netIdOf(p.entity);
        if (m.body == 0) continue;
        // In the proxy's frame (its pose is the body's Transform on the interpolation timeline)
        m.localPoint        = p.lastRot.conjugate() * (fromR(ct->mPosition) - p.lastPos);
        m.normal            = fromF(ct->mContactNormal).normalized();
        m.characterVelocity = velocity;
        w.send(0, m);
        statistics.pushesSent++;
    }
}

void PhysicsWorld::queuePush(uint8_t peer, const PushImpulseMessage& m)
{
    Impl& d  = *impl;
    World& w = d.w;
    if (!w.isHost() || peer == 0)
    {
        w.rejectInput(peer, "PushImpulse: only clients send it to the host");
        return;
    }
    auto reject = [&](const char* why, bool malformed)
    {
        d.statistics.pushesRejected++;
        if (malformed) w.rejectInput(peer, std::string("PushImpulse: ") + why);
    };
    if (!w.worldConfig().clientPush) return reject("clientPush is off", false);
    const Registry& reg = w.registry();
    const Entity c      = w.replication().entityOfNetId(m.character);
    const Entity b      = w.replication().entityOfNetId(m.body);
    // The sender's character: an alive root with CharacterBody that the sender owns
    if (!c.valid() || !reg.alive(c) || reg.has<Parent>(c) || !reg.has<CharacterBody>(c) || !reg.has<Collider>(c) ||
        w.ownerOf(c) != peer)
        return reject("not a character of the sender", false);
    // A host-owned root body in the character's space that is not a character
    if (!b.valid() || !reg.alive(b) || reg.has<Parent>(b) || w.ownerOf(b) != 0 || reg.has<CharacterBody>(b) ||
        !reg.has<Collider>(b) || !reg.has<RigidBody>(b))
        return reject("not a host-owned body", false);
    const Transform& ct = reg.read<Transform>(c);
    const Transform& bt = reg.read<Transform>(b);
    if (ct.space() != bt.space()) return reject("a body in another space", false);
    if (!m.localPoint.allFinite() || !m.normal.allFinite() || !m.characterVelocity.allFinite())
        return reject("non-finite values", true);
    // A unit normal (a long one would multiply the clamped impulse)
    const double len = m.normal.norm();
    if (std::abs(len - 1) > 1e-3) return reject("not a unit normal", true);
    // The host's copy of the owner's CharacterBody is untrusted bytes (C2's checks at use)
    const CharacterBody& cb = reg.read<CharacterBody>(c);
    std::string error;
    if (!validCharacterBody(cb, error)) return reject("the character's CharacterBody is invalid", false);
    // Against the commanded velocity (moveVelocity: the written-back velocity has no part into the contacts, S29a C5b,
    // so a character blocked by the box it pushes has none)
    // Negated so a NaN fails (review: a NaN moveVelocity made the comparison false and passed every velocity)
    if (!(m.characterVelocity.norm() <= 2 * cb.moveVelocity.norm() + kVelocitySlack))
        return reject("a velocity above the character's", false);
    auto be             = d.bodies.find(b.index);
    const double radius = be != d.bodies.end() && be->second.entity == b
                              ? be->second.radius
                              : colliderRadius(reg.read<Collider>(b), w.collisionAssets());
    if (m.localPoint.norm() > radius + kPointSlack) return reject("a point outside the body", false);
    // The contact in the body's present frame lies within reach of the character (a client cannot push bodies away
    // from its character)
    const Vec3 point = bt.position() + bt.rotation() * m.localPoint;
    if ((point - ct.position()).norm() > colliderRadius(reg.read<Collider>(c), w.collisionAssets()) + kPushReach)
        return reject("a point beyond the character's reach", false);
    // Jolt's contact normal points towards the character: a push moves the body away from the character, never towards
    // it or up from below (review: any unit normal passed, so a client could pull or lift bodies)
    const Vec3 centre = ct.position() + ct.rotation() * reg.read<Collider>(c).offset;
    if (!(m.normal.dot(centre - point) > 0)) return reject("a normal that does not point to the character", false);
    // A push up (a normal pointing down to the character) comes from a character below the body: the contact lies at
    // the character's top (review: a downward normal at a point beside the character, above its centre, lifted a box)
    // The character's top from the collider's own vertical extent (CodeRabbit: the bounding radius already holds the
    // offset, which the centre counted again, so a capsule's top lay 0.6 m too high)
    const Collider& col = reg.read<Collider>(c);
    // The posed shape's extent along world up (CodeRabbit: a box lying on its side reaches higher than its local y)
    const Vec3 ex = ct.rotation() * Vec3(1, 0, 0), ey = ct.rotation() * Vec3(0, 1, 0),
               ez         = ct.rotation() * Vec3(0, 0, 1);
    const double upCos    = std::min(1.0, std::abs(ey.y()));
    const double sideways = std::sqrt(std::max(0.0, 1 - upCos * upCos));
    double halfUp         = 0;
    if (col.shape == ShapeType::Box)
        halfUp = std::abs(ex.y()) * col.halfExtents.x() + upCos * col.halfExtents.y() +
                 std::abs(ez.y()) * col.halfExtents.z();
    else if (col.shape == ShapeType::Sphere)
        halfUp = col.halfExtents.x();
    else if (col.shape == ShapeType::Capsule)
        halfUp = upCos * col.halfExtents.y() + col.halfExtents.x();
    else if (col.shape == ShapeType::Cylinder)
        halfUp = upCos * col.halfExtents.y() + sideways * col.halfExtents.x();
    else
        halfUp = colliderRadius(col, w.collisionAssets()) - col.offset.norm();
    const bool fromTop = point.y() >= centre.y() + halfUp - kTopSlack;
    if (m.normal.y() < -kUpwardNormal * len && !fromTop) return reject("an upward push from beside the body", false);
    // Valid; a body that is not dynamic on the host (static, kinematic, frozen, held: the client cannot tell) is
    // ignored
    if (be == d.bodies.end() || be->second.entity != b || be->second.effectiveType() != MotionType::Dynamic)
    {
        d.statistics.pushesIgnored++;
        return;
    }
    QueuedPush q;
    q.character         = c;
    q.body              = b;
    q.localPoint        = m.localPoint;
    q.normal            = m.normal / len;
    q.characterVelocity = m.characterVelocity;
    q.fromTop           = fromTop;
    // The newest per (peer, character, body) and host step
    d.pushQueue[PushKey(peer, c.index, b.index)] = q;
}

void PhysicsWorld::dropQueuedPushes()
{
    impl->pushQueue.clear();
}

void PhysicsWorld::Impl::applyPushes(double dt)
{
    if (pushQueue.empty()) return;
    const Registry& reg = w.registry();
    for (const auto& [key, q] : pushQueue)
    {
        auto be = bodies.find(q.body.index);
        // Both still in one space (CodeRabbit: a character moved to another space before physics pushed the body in the
        // old one)
        if (!reg.alive(q.character) || !reg.alive(q.body) || be == bodies.end() || be->second.entity != q.body ||
            be->second.effectiveType() != MotionType::Dynamic ||
            reg.read<Transform>(q.character).space() != reg.read<Transform>(q.body).space())
        {
            statistics.pushesIgnored++;
            continue;
        }
        const CharacterBody* cb = reg.tryRead<CharacterBody>(q.character);
        std::string error;
        if (!cb || !validCharacterBody(*cb, error))
        {
            statistics.pushesRejected++;
            continue;
        }
        SpaceSystem* s = space(be->second.space);
        if (!s) continue;
        JPH::BodyID id = be->second.id;
        JPH::Vec3 impulse;
        JPH::RVec3 point;
        {
            JPH::BodyLockRead lock(s->system->GetBodyLockInterfaceNoLock(), id);
            if (!lock.Succeeded()) continue;
            const JPH::Body& body = lock.GetBody();
            if (!body.IsDynamic()) continue;
            // The contact point in the body's present frame; Jolt's rule against the present body (the push is
            // self-limiting: a body that already moves away gets none)
            point              = body.GetPosition() + body.GetRotation() * toF(q.localPoint);
            const JPH::Vec3 n  = toF(q.normal);
            const double speed = double((toF(q.characterVelocity) - body.GetPointVelocity(point)).Dot(n));
            const double delta = -speed * kPushDamping;
            if (!(delta > 0)) continue;
            const JPH::MotionProperties* mp = body.GetMotionProperties();
            const JPH::Vec3 jacobian        = JPH::Vec3(point - body.GetCenterOfMassPosition()).Cross(n);
            const float invEffective =
                body.GetInverseInertia().Multiply3x3(jacobian).Dot(jacobian) + mp->GetInverseMass();
            if (!(invEffective > 0)) continue;
            const double magnitude =
                std::min(delta / double(invEffective), std::min(cb->maxStrength, kMaxPushStrength) * dt);
            impulse          = -float(magnitude) * n;
            const float down = impulse.GetY();
            if (down < 0) impulse.SetY(0);
            // Only a contact at the character's top lifts (CodeRabbit: an oblique normal from beside kept an upward
            // part)
            if (!q.fromTop && impulse.GetY() > 0) impulse.SetY(0);
        }
        // Only a push that moves something counts (CodeRabbit: maxStrength 0 counted zero impulses as applied)
        if (impulse.IsNearZero(0)) continue;
        s->system->GetBodyInterfaceNoLock().AddImpulse(id, impulse, point);
        statistics.pushesApplied++;
    }
    pushQueue.clear();
}

}  // namespace Engine
}  // namespace Saiga
