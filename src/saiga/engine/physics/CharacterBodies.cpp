/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// Characters (docs/engine_design.md §11; S29a): the CharacterVirtual of an entity with Collider + RigidBody +
// CharacterBody that this peer owns, created from the structural log in phase 5 (C4; its inner body in the layer
// CharacterInner carries the entity's user data, so rays, overlaps and contacts name the entity), the space's character
// list (C6), and characterPhysicsSystem, the mover (phase 5 after physics, both roles, exclusive): per owned, simulated
// character in entity order the game's moves (C10), the velocity from CharacterIntent and the ground (C5), the hold on
// missing colliders (C9), Jolt's ExtendedUpdate and the write-back (C5b, C8). Reads Transform, Collider, RigidBody,
// CharacterIntent, CharacterBody; writes Transform (position), CharacterBody (state), CharacterIntent::jumpSpeed.

#include "saiga/engine/physics/internal/JoltIncludes.h"
#ifndef JPH_DOUBLE_PRECISION
#    error "the physics sources need JPH_DOUBLE_PRECISION"
#endif

#include "saiga/engine/components/CharacterBody.h"
#include "saiga/engine/components/CharacterIntent.h"
#include "saiga/engine/components/Collider.h"
#include "saiga/engine/components/Parent.h"
#include "saiga/engine/components/RigidBody.h"
#include "saiga/engine/components/Transform.h"
#include "saiga/engine/core/Profiler.h"
#include "saiga/engine/net/Replication.h"
#include "saiga/engine/physics/CollisionAssets.h"
#include "saiga/engine/physics/Systems.h"
#include "saiga/engine/physics/internal/Convert.h"
#include "saiga/engine/physics/internal/PhysicsWorldImpl.h"
#include "saiga/engine/streaming/ChunkResidency.h"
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
// A knockback (externalVelocity) below this is over (m/s)
constexpr double kExternalRest = 1e-3;

// v with a length of at most kMaxCharacterSpeed, scaled by the largest component first (CodeRabbit: the norm of 1e200
// overflowed to infinity and the clamp zeroed the velocity)
Vec3 clampSpeed(const Vec3& v)
{
    const double largest = std::max({std::abs(v.x()), std::abs(v.y()), std::abs(v.z())});
    if (!(largest > 0)) return v;
    const Vec3 unit = v / largest;
    const double n  = unit.norm();
    // A hair below the limit, so the rounded result passes the norm check of validCharacterBody
    return n * largest <= kMaxCharacterSpeed ? v : Vec3(unit * (kMaxCharacterSpeed * (1 - 1e-9) / n));
}

// What a mover collides with (C6): world colliders and static bodies, moving bodies, and the bodies of characters it
// does not simulate when it collides with characters; never sensors, pass-through characters or inner bodies (the
// characters this peer simulates meet through the space's character list)
class MoverLayers final : public JPH::ObjectLayerFilter
{
   public:
    explicit MoverLayers(bool characters) : characters(characters) {}
    bool ShouldCollide(JPH::ObjectLayer layer) const override
    {
        return layer == Layer::NonMoving || layer == Layer::Moving || (characters && layer == Layer::Character);
    }

   private:
    bool characters;
};

// Jolt's character sample: a character with no intent does not slide down walkable ground that does not move (review:
// idle characters crept downhill every step, so C8's "idle characters write nothing" held only on flat ground)
class MoverListener final : public JPH::CharacterContactListener
{
   public:
    bool allowSliding = true;
    void OnContactSolve(const JPH::CharacterVirtual* character, const JPH::BodyID&, const JPH::SubShapeID&,
                        JPH::RVec3Arg, JPH::Vec3Arg normal, JPH::Vec3Arg contactVelocity, const JPH::PhysicsMaterial*,
                        JPH::Vec3Arg, JPH::Vec3& newVelocity) override
    {
        if (!allowSliding && contactVelocity.IsNearZero() && !character->IsSlopeTooSteep(normal))
            newVelocity = JPH::Vec3::sZero();
    }
};


bool sameBits(const Vec3& a, const Vec3& b)
{
    return std::memcmp(a.data(), b.data(), 3 * sizeof(double)) == 0;
}
bool sameBits(const Quat& a, const Quat& b)
{
    const double x[4] = {a.w(), a.x(), a.y(), a.z()}, y[4] = {b.w(), b.x(), b.y(), b.z()};
    return std::memcmp(x, y, sizeof(x)) == 0;
}

bool floatPositive(double v)
{
    return std::isfinite(v) && std::isfinite(float(v)) && float(v) > 0;
}

GroundState groundStateOf(JPH::CharacterBase::EGroundState s)
{
    switch (s)
    {
        case JPH::CharacterBase::EGroundState::OnGround:
            return GroundState::OnGround;
        case JPH::CharacterBase::EGroundState::OnSteepGround:
            return GroundState::OnSteepGround;
        case JPH::CharacterBase::EGroundState::NotSupported:
            return GroundState::NotSupported;
        default:
            return GroundState::InAir;
    }
}

// The height above the bottom of the shape below which a contact supports the character (C4: the capsule's or
// sphere's radius, else the smallest horizontal half extent)
double supportHeight(const Collider& c, const JPH::AABox& bounds)
{
    switch (c.shape)
    {
        case ShapeType::Sphere:
        case ShapeType::Capsule:
        case ShapeType::Cylinder:
            return c.halfExtents.x();
        case ShapeType::Box:
            return std::min(c.halfExtents.x(), c.halfExtents.z());
        default:
        {
            const JPH::Vec3 e = bounds.GetExtent();
            return double(std::min(e.GetX(), e.GetZ()));
        }
    }
}
}  // namespace

namespace PhysicsDetail
{
bool validCharacterBody(const CharacterBody& b, std::string& error)
{
    const bool settings = floatPositive(b.mass) && std::isfinite(b.maxStrength) && b.maxStrength >= 0 &&
                          std::isfinite(float(b.maxStrength)) && std::isfinite(b.maxSlope) && b.maxSlope > 0 &&
                          b.maxSlope <= 1.5707963267948966 && std::isfinite(b.stepHeight) && b.stepHeight >= 0 &&
                          std::isfinite(b.stickDown) && b.stickDown >= 0 && std::isfinite(b.gravityFactor) &&
                          std::isfinite(b.externalDamping) && b.externalDamping >= 0;
    if (!settings)
    {
        error =
            "finite settings, mass > 0, maxStrength >= 0, maxSlope in (0, pi/2], stepHeight, stickDown and "
            "externalDamping >= 0";
        return false;
    }
    // The velocities are owner-authoritative bytes on every other peer (review: a moveVelocity of 1e300 became inf as
    // float and hit Jolt's assert on the host): finite and at most Jolt's maximum linear velocity
    for (const Vec3* v : {&b.velocity, &b.externalVelocity, &b.moveVelocity})
    {
        if (!v->allFinite() || !(v->norm() <= kMaxCharacterSpeed))
        {
            error = "finite velocity, externalVelocity and moveVelocity of at most 500 m/s";
            return false;
        }
    }
    return true;
}
}  // namespace PhysicsDetail

void characterPhysicsSystem(World& world, double dt)
{
    world.physicsForUpdate().stepCharacters(dt);
}

void PhysicsWorld::stepCharacters(double dt)
{
    impl->stepCharacters(dt);
}

bool PhysicsWorld::Impl::characterSetupValid(Entity e, bool checkType)
{
    const Registry& reg = w.registry();
    if (reg.has<Parent>(e))
    {
        logOnce(e, "a CharacterBody on a child (a character is a root; no character)");
        return false;
    }
    if (checkType && reg.read<RigidBody>(e).type != MotionType::Kinematic)
    {
        logOnce(e, "a character's RigidBody must be Kinematic (no character)");
        return false;
    }
    const Collider& c = reg.read<Collider>(e);
    if (c.layer == CollisionLayer::Trigger)
    {
        logOnce(e, "a character's Collider cannot be a Trigger (no character)");
        return false;
    }
    if (c.shape == ShapeType::Mesh)
    {
        const CollisionAssetList::Asset* a = w.collisionAssets().find(c.mesh);
        if (a && a->hasTriangleMesh)
        {
            logOnce(e,
                    "a character's collision asset '" + c.mesh + "' has a triangle mesh (convex only; no character)");
            return false;
        }
    }
    std::string error;
    if (!validCharacterBody(reg.read<CharacterBody>(e), error))
    {
        logOnce(e, "a CharacterBody with invalid values: " + error + " (no character)");
        return false;
    }
    return true;
}

void PhysicsWorld::Impl::createCharacter(Entity e)
{
    const Registry& reg     = w.registry();
    const Collider& col     = reg.read<Collider>(e);
    const CharacterBody& cb = reg.read<CharacterBody>(e);
    const Transform& t      = reg.read<Transform>(e);
    if (!t.position().allFinite())
    {
        logOnce(e, "a non-finite position (no character)");
        return;
    }
    bool triangleMesh               = false;
    JPH::RefConst<JPH::Shape> shape = colliderShape(e, true, triangleMesh);
    if (!shape) return;
    SpaceSystem& sp = ensureSpace(t.space());

    JPH::Ref<JPH::CharacterVirtualSettings> s = new JPH::CharacterVirtualSettings();
    // A deterministic ID (Jolt sorts the contacts of characters by it, C7): by entity index
    s->mID                          = JPH::CharacterID(e.index + 1);
    s->mShape                       = shape;
    s->mInnerBodyShape              = shape;
    s->mInnerBodyLayer              = Layer::CharacterInner;
    s->mMass                        = float(cb.mass);
    s->mMaxStrength                 = float(cb.maxStrength);
    s->mMaxSlopeAngle               = float(cb.maxSlope);
    s->mEnhancedInternalEdgeRemoval = true;
    // Contacts below the bottom of the shape + h support the character (any convex collider, offset included)
    // (Jolt's local bounds are relative to the centre of mass; the plane is relative to the character's position)
    const JPH::AABox bounds = shape->GetLocalBounds();
    const double bottom     = double(bounds.mMin.GetY()) + double(shape->GetCenterOfMass().GetY());
    const double h          = supportHeight(col, bounds);
    s->mSupportingVolume    = JPH::Plane(JPH::Vec3::sAxisY(), -float(bottom + h));

    JPH::Ref<JPH::CharacterVirtual> c = new JPH::CharacterVirtual(
        s, toR(t.position()), toQ(t.rotation()), entityUserData(e.index, e.generation), sp.system.get());
    if (c->GetInnerBodyID().IsInvalid())
    {
        // C4b: no character; retried once capacity is freed
        countOverflow(32, "maxBodies (a character's inner body)");
        characterOverflow.insert(e);
        return;
    }
    sp.broadPhaseChurn++;
    c->SetLinearVelocity(toF(cb.velocity));
    CharacterEntry entry;
    entry.entity                = e;
    entry.space                 = t.space();
    entry.character             = c;
    entry.lastPos               = t.position();
    entry.lastRot               = t.rotation();
    entry.radius                = colliderRadius(col, w.collisionAssets());
    entry.mass                  = cb.mass;
    entry.maxStrength           = cb.maxStrength;
    entry.maxSlope              = cb.maxSlope;
    entry.collideWithCharacters = cb.collideWithCharacters;
    entry.refresh               = true;
    characters[e.index]         = entry;
    sp.characterListDirty       = true;
    statistics.characters       = uint32_t(characters.size());
}

void PhysicsWorld::Impl::removeCharacter(uint32_t index)
{
    auto it = characters.find(index);
    if (it == characters.end()) return;
    eraseContactsOf(index);
    if (SpaceSystem* s = space(it->second.space))
    {
        s->characterList.Remove(it->second.character.GetPtr());
        s->characterListDirty = true;
        s->broadPhaseChurn++;
    }
    capacityFreed = true;
    // The CharacterVirtual removes and destroys its inner body
    characters.erase(it);
    statistics.characters = uint32_t(characters.size());
}

void PhysicsWorld::Impl::rebuildCharacterList(SpaceSystem& s)
{
    s.characterList.mCharacters.clear();
    for (auto& [index, c] : characters)
    {
        if (c.space != s.space) continue;
        if (c.collideWithCharacters) s.characterList.Add(c.character.GetPtr());
        c.character->SetCharacterVsCharacterCollision(c.collideWithCharacters ? &s.characterList : nullptr);
    }
    s.characterListDirty = false;
}


void PhysicsWorld::Impl::stepCharacters(double dt)
{
    Profiler& p = w.profiler();
    if (scopeCharacters < 0)
    {
        scopeCharacters   = p.scope("physics/characters");
        counterCharacters = p.counter("physics/characters");
    }
    Profiler::Timer timer(p, scopeCharacters);
    p.setCounter(counterCharacters, double(characters.size()));
    if (characters.empty()) return;
    for (auto& s : spaces)
        if (s && s->characterListDirty) rebuildCharacterList(*s);

    Registry& reg        = w.registry();
    const bool host      = w.isHost();
    const bool streaming = w.streaming();
    const Vec3 gravity   = cfg.gravity;
    // S29b (C14): a client sends the pushes of its characters on host bodies when the host accepts them
    const bool pushes = !host && w.replication().clientPush();
    // A character does not collide with the bodies of its own subtree (review: a solid kinematic child overlapping the
    // capsule propelled its character; children are re-placed only after the mover)
    class OwnSubtreeFilter final : public JPH::BodyFilter
    {
       public:
        OwnSubtreeFilter(const Impl& impl, Entity root) : impl(impl), root(root) {}
        bool ShouldCollideLocked(const JPH::Body& body) const override
        {
            const uint64_t user = body.GetUserData();
            if (user & kColliderTag) return true;
            const Entity e = impl.entityAt(uint32_t(user & 0xffffffffu));
            if (!e.valid() || (e.generation & 0x7fffffffu) != uint32_t((user >> 32) & 0x7fffffffu)) return true;
            return e == root || impl.w.rootOf(e) != root;
        }

       private:
        const Impl& impl;
        Entity root;
    };
    JPH::BroadPhaseLayerFilter broadPhase;
    JPH::ShapeFilter shapes;
    MoverListener listener;
    uint64_t holds = 0;
    // Every character of this peer in entity-index order (the table is keyed by index). Frozen (not Simulated) and
    // held characters are not moved; their Jolt velocity is zeroed, because other characters read it as the contact's
    // velocity (review: a character frozen mid-walk pushed the ones touching it). A missing CharacterIntent is a zero
    // intent (review: a character without one was created and never moved, without a log line)
    // C9: held where the colliders under the character at q are missing
    auto heldAt = [&](const CharacterEntry& c, const Vec3& q)
    {
        chunksAround(c.space, q.x(), q.z(), c.radius, scratchChunks);
        for (const ChunkId& chunk : scratchChunks)
            if (!chunkReady(chunk) || (streaming && !w.chunkReady(chunk.space, (double(chunk.x) + 0.5) * chunkSize,
                                                                  (double(chunk.z) + 0.5) * chunkSize)))
                return true;
        return false;
    };
    std::vector<Entity> table;
    table.reserve(characters.size());
    for (const auto& [index, entry] : characters) table.push_back(entry.entity);
    // Before any character moves (CodeRabbit: what a character's own turn applied reached the characters after it in
    // this step but not those before it): space transfers, the pass-through flags and the zero Jolt velocity of frozen
    // and invalid characters, which other characters read as the contact's velocity
    for (Entity e : table)
    {
        auto it = characters.find(e.index);
        if (it == characters.end() || it->second.entity != e || !reg.alive(e)) continue;
        const CharacterBody& cb = reg.read<CharacterBody>(e);
        std::string error;
        const bool valid = validCharacterBody(cb, error);
        // C4: another space's system (velocity from the component), frozen characters too (S28 bodies do the same);
        // only with valid settings (CodeRabbit: a zero mass reached Jolt through the transfer): else it waits in the
        // old space and transfers in the step its settings are valid again
        if (reg.read<Transform>(e).space() != it->second.space && valid &&
            reg.read<Transform>(e).position().allFinite())
        {
            removeCharacter(e.index);
            createCharacter(e);
            it = characters.find(e.index);
            if (it == characters.end()) continue;
        }
        if (cb.collideWithCharacters != it->second.collideWithCharacters)
        {
            it->second.collideWithCharacters = cb.collideWithCharacters;
            if (SpaceSystem* sp = space(it->second.space)) sp->characterListDirty = true;
        }
        // Held at its position too (CodeRabbit: a character that became held kept its walking velocity for the
        // characters before it in this step; a hold only at the step's endpoint is known in its own turn)
        if (!(reg.flags(e) & Registry::kSimulated) || !valid ||
            heldAt(it->second, fromR(it->second.character->GetPosition())))
            it->second.character->SetLinearVelocity(JPH::Vec3::sZero());
        // S29b: a frozen character publishes no commanded velocity
        if (!(reg.flags(e) & Registry::kSimulated) && cb.moveVelocity != Vec3::Zero())
            reg.get<CharacterBody>(e).moveVelocity = Vec3::Zero();
    }
    for (auto& s : spaces)
        if (s && s->characterListDirty) rebuildCharacterList(*s);
    for (Entity e : table)
    {
        auto it0 = characters.find(e.index);
        if (it0 == characters.end() || it0->second.entity != e || !reg.alive(e)) continue;
        if (!(reg.flags(e) & Registry::kSimulated)) continue;
        CharacterIntent noIntent;
        CharacterIntent* intentPtr = reg.tryGet<CharacterIntent>(e);
        CharacterIntent& intent    = intentPtr ? *intentPtr : noIntent;
        CharacterBody& body        = reg.get<CharacterBody>(e);
        const Transform& t         = reg.read<Transform>(e);
        [&]()
        {
            auto it = characters.find(e.index);
            if (it == characters.end() || it->second.entity != e) return;
            // A transfer waiting for valid settings (above)
            if (t.space() != it->second.space) return;
            CharacterEntry& c        = it->second;
            JPH::CharacterVirtual& v = *c.character;
            SpaceSystem& sp          = *space(c.space);
            std::string error;
            if (!validCharacterBody(body, error))
            {
                logOnce(e, "a CharacterBody with invalid values: " + error + " (not moved)");
                v.SetLinearVelocity(JPH::Vec3::sZero());
                return;
            }
            const OwnSubtreeFilter bodies(*this, e);
            // Settings changed by the game, in place
            if (body.mass != c.mass)
            {
                v.SetMass(float(body.mass));
                c.mass = body.mass;
            }
            if (body.maxStrength != c.maxStrength)
            {
                v.SetMaxStrength(float(body.maxStrength));
                c.maxStrength = body.maxStrength;
            }
            if (body.maxSlope != c.maxSlope)
            {
                v.SetMaxSlopeAngle(float(body.maxSlope));
                c.maxSlope = body.maxSlope;
            }
            const MoverLayers layers(c.collideWithCharacters);
            // C10: a game move (a position that differs from the last written one) and the game's rotation
            if (!sameBits(t.position(), c.lastPos))
            {
                if (t.position().allFinite())
                {
                    v.SetPosition(toR(t.position()));
                    c.refresh = true;
                    c.lastPos = t.position();
                }
                else
                {
                    // The last accepted pose stays, and the Transform gets it back (CodeRabbit: the NaN was kept as the
                    // last written pose, so the holds checked no chunks and the Transform stayed NaN)
                    logOnce(e, "a non-finite position (the move is ignored)");
                    reg.get<Transform>(e).setPosition(c.lastPos);
                }
            }
            if (!sameBits(t.rotation(), c.lastRot))
            {
                v.SetRotation(toQ(t.rotation()));
                c.lastRot = t.rotation();
            }
            if (c.terrainCheck)
            {
                c.terrainCheck  = false;
                const Vec3 feet = fromR(v.GetPosition());
                // Only where the edits were (CodeRabbit: a character teleported after an edit was lifted at its new,
                // unedited position)
                bool edited = false;
                for (const Vec4& r : c.edits)
                    edited = edited || (feet.x() + c.radius >= r(0) && feet.x() - c.radius <= r(2) &&
                                        feet.z() + c.radius >= r(1) && feet.z() - c.radius <= r(3));
                c.edits.clear();
                if (edited && w.spaceHasTerrain(c.space))
                {
                    const double h = w.terrainHeight(c.space, feet.x(), feet.z());
                    if (feet.y() < h)
                    {
                        v.SetPosition(toR(Vec3(feet.x(), h, feet.z())));
                        c.refresh = true;
                    }
                }
            }
            if (c.refresh)
            {
                v.RefreshContacts(broadPhase, layers, bodies, shapes, tempAllocator());
                c.refresh = false;
            }
            // A ground body that was removed: the contacts are refreshed first (CodeRabbit: Jolt keeps the cached
            // ground velocity, so an idle character was carried a step by a destroyed platform)
            const JPH::BodyID groundBody = v.GetGroundBodyID();
            if (!groundBody.IsInvalid() && !sp.system->GetBodyInterfaceNoLock().IsAdded(groundBody))
                v.RefreshContacts(broadPhase, layers, bodies, shapes, tempAllocator());
            // C5: the velocity from the component's vertical speed, the ground and the intent
            v.UpdateGroundVelocity();
            const Vec3 g        = gravity * body.gravityFactor;
            const Vec3 groundV  = fromF(v.GetGroundVelocity());
            const bool onGround = v.GetGroundState() == JPH::CharacterBase::EGroundState::OnGround;
            Vec3 vel = (onGround && body.velocity.y() - groundV.y() < 0.1) ? groundV : Vec3(0, body.velocity.y(), 0);
            const double jump = std::isfinite(intent.jumpSpeed) ? intent.jumpSpeed : 0.0;
            if (jump > 0) vel.y() = (onGround ? groundV.y() : 0.0) + jump;
            Vec3 desired = intent.desiredVelocity;
            if (!desired.allFinite())
            {
                logOnce(e, "a non-finite CharacterIntent::desiredVelocity (ignored)");
                desired = Vec3::Zero();
            }
            Vec3 external = Vec3(body.externalVelocity.x(), 0, body.externalVelocity.z());
            // A knockback below 1 mm/s is over (review: the exponential decay never reached zero, so an idle character
            // that had been knocked back slid down slopes and wrote its CharacterBody every step for minutes)
            if (external.squaredNorm() < kExternalRest * kExternalRest) external = Vec3::Zero();
            vel += g * dt + Vec3(desired.x(), 0, desired.z()) + external;
            // At most kMaxCharacterSpeed (CodeRabbit: a finite desired velocity of 1e24 gave an endpoint whose chunk
            // index overflowed)
            // Scaled by the largest component first (CodeRabbit: the norm of 1e200 overflowed to infinity and the clamp
            // zeroed the velocity)
            vel = clampSpeed(vel);
            // C9: held where the colliders under the character (now and after the step) are missing
            const Vec3 from = fromR(v.GetPosition());
            const bool held = heldAt(c, from) || heldAt(c, from + vel * dt);
            if (held)
            {
                holds++;
                v.SetLinearVelocity(JPH::Vec3::sZero());
                if (body.moveVelocity != Vec3::Zero()) body.moveVelocity = Vec3::Zero();
                return;
            }
            listener.allowSliding =
                !(desired.x() == 0 && desired.z() == 0 && external.squaredNorm() == 0 && !(jump > 0));
            v.SetLinearVelocity(toF(vel));
            // The listener only around the update (review: a held step returned with it still set)
            v.SetListener(&listener);
            JPH::CharacterVirtual::ExtendedUpdateSettings settings;
            settings.mStickToFloorStepDown = JPH::Vec3(0, -float(body.stickDown), 0);
            settings.mWalkStairsStepUp     = JPH::Vec3(0, float(body.stepHeight), 0);
            v.ExtendedUpdate(float(dt), toF(g), settings, broadPhase, layers, bodies, shapes, tempAllocator());
            v.SetListener(nullptr);
            if (pushes) sendPushes(e, v, vel);
            if (intent.jumpSpeed != 0) intent.jumpSpeed = 0;

            // C8: the write-back, only what changed
            const Vec3 position = fromR(v.GetPosition());
            if ((position - c.lastPos).norm() > kCharacterWriteEpsilon)
            {
                reg.get<Transform>(e).setPosition(position);
                c.lastPos = reg.read<Transform>(e).position();
                // The inner body moved: a client's broad phase is rebuilt after enough churn (C13)
                if (!host) sp.broadPhaseChurn++;
            }
            // C5b: Jolt's velocity is the commanded one: per contact the character collided with (relative to the
            // contact's velocity) a walkable floor stops the fall, a surface facing down (a ceiling) the rise, and
            // walls, steep slopes and ceilings the horizontal speed into them, from the external part too
            // (knockback stops at walls). Split by the contact's kind: the full projection v -= min(0, v . n) n
            // turned the horizontal intent into a steep slope into rising speed that the next update started with
            Vec3 out                 = fromF(v.GetLinearVelocity());
            const double cosWalkable = std::cos(body.maxSlope);
            for (const JPH::CharacterContact& ct : v.GetActiveContacts())
            {
                if (!ct.mHadCollision || ct.mWasDiscarded || ct.mIsSensorB) continue;
                const Vec3 n  = fromF(ct.mContactNormal);
                const Vec3 cv = fromF(ct.mLinearVelocity);
                if (n.y() >= cosWalkable)
                {
                    out.y() = std::max(out.y(), cv.y());
                    continue;
                }
                if (n.y() < -1e-3) out.y() = std::min(out.y(), cv.y());
                Vec3 h(n.x(), 0, n.z());
                const double len = h.norm();
                if (!(len > 1e-6)) continue;
                h /= len;
                const double d = (out - cv).dot(h);
                if (d < 0) out -= d * h;
                const double de = external.dot(h);
                if (de < 0) external -= de * h;
            }
            // Every written velocity within kMaxCharacterSpeed: other peers validate the owner's bytes against it (the
            // differences and the gravity term could exceed the clamped command, and the character was then refused)
            const Vec3 velocity = clampSpeed(out - external);
            external *= std::exp(-body.externalDamping * dt);
            if (external.squaredNorm() < kExternalRest * kExternalRest) external = Vec3::Zero();
            external = clampSpeed(external);
            if (velocity != body.velocity) body.velocity = velocity;
            // S29b: the commanded velocity (what other characters are pushed with, on every peer), without this step's
            // gravity: a standing character's is zero, so the host's body of an idle client character can sleep
            // (review: it was (0, -g dt, 0) and kept its space updating every step)
            const Vec3 moveVelocity = clampSpeed(vel - g * dt);
            if (moveVelocity != body.moveVelocity) body.moveVelocity = moveVelocity;
            if (external != body.externalVelocity) body.externalVelocity = external;
            const GroundState ground = groundStateOf(v.GetGroundState());
            if (ground != body.ground) body.ground = ground;
            const bool inAir          = ground == GroundState::InAir;
            const Vec3 groundNormal   = inAir ? Vec3::Zero() : fromF(v.GetGroundNormal());
            const Vec3 groundVelocity = inAir ? Vec3::Zero() : fromF(v.GetGroundVelocity());
            if (groundNormal != body.groundNormal) body.groundNormal = groundNormal;
            if (groundVelocity != body.groundVelocity) body.groundVelocity = groundVelocity;
            Entity groundEntity;
            if (v.IsSupported())
            {
                const uint64_t user = v.GetGroundUserData();
                if (!(user & kColliderTag))
                {
                    const Entity g2 = entityAt(uint32_t(user & 0xffffffffu));
                    if (g2.valid() && (g2.generation & 0x7fffffffu) == uint32_t((user >> 32) & 0x7fffffffu))
                        groundEntity = g2;
                }
            }
            if (groundEntity != body.groundEntity) body.groundEntity = groundEntity;
        }();
    }
    // The kinematic children of the moved characters follow their roots (S28's rule)
    if (host) updateChildren();
    if (holds > 0)
    {
        statistics.characterHolds += holds;
        if (streaming) w.residency().statsForUpdate().moverHolds += holds;
    }
}

}  // namespace Engine
}  // namespace Saiga
