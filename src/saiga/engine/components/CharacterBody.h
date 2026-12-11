/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "saiga/core/math/Types.h"
#include "saiga/engine/components/Collider.h"
#include "saiga/engine/components/EngineIds.h"
#include "saiga/engine/ecs/Entity.h"
#include "saiga/engine/ecs/Ids.h"
#include "saiga/engine/ecs/Visit.h"

#include <cmath>
#include <cstdint>

namespace Saiga
{
namespace Engine
{
// The ground state of a character (Jolt's CharacterBase::EGroundState): standing on walkable ground, on ground steeper
// than maxSlope, touching something that does not support it, in the air. Count: visit's EnumNames convention
// The largest velocity a character may carry or command (m/s; Jolt's default maximum linear velocity): the mover clamps
// its commanded velocity to it, ownerImpulse refuses results beyond it
constexpr double kMaxCharacterSpeed = 500;

enum class GroundState : uint8_t
{
    OnGround,
    OnSteepGround,
    NotSupported,
    InAir,
    Count
};

// A character moved by Jolt's CharacterVirtual (docs/engine_design.md §11; S29a): an entity with Collider (convex, not
// a trigger), RigidBody (Kinematic; on a client only its presence counts) and CharacterBody is moved in phase 5 by the
// peer that owns it (character_physics, after the physics update) from its CharacterIntent; the CharacterVirtual and
// its inner body are derived (recreated after a load, a chunk reload or a space change). Transform is the character's
// feet (characterCapsule). Holds the settings (the owner may change them per step; applied in place in the next phase
// 5, a Collider change recreates the character) and the state the owner's mover writes back (only when it changes, so
// a resting character dirties nothing). Saved; Replicate::OwnerAuthoritative (written only by the owner's mover and the
// owner's game code, R-NET-2).
struct CharacterBody
{
    static constexpr const char* name = "CharacterBody";
    static constexpr ComponentId id   = ComponentId(EngineComponent::CharacterBody);
    static constexpr uint32_t version = 1;

    // ---- settings
    double mass = 70, maxStrength = 100;       // kg; N (pushing dynamic bodies: impulse <= maxStrength * dt)
    double maxSlope   = 0.872664626;           // radians (50 degrees): steeper ground is OnSteepGround
    double stepHeight = 0.4, stickDown = 0.5;  // m: stairs (WalkStairs) and stick to floor; 0: off
    double gravityFactor       = 1;            // times WorldConfig::physics.gravity (the owner may change it)
    double externalDamping     = 4;            // 1/s: decay of externalVelocity; 0: kept until cleared
    bool collideWithCharacters = true;         // false: passes through every character, every character through it

    // ---- state (written by the owner's mover)
    // The velocity of the last update without externalVelocity (contacts removed: a ceiling stops a jump, a wall the
    // speed into it); its vertical part starts the next update
    Vec3 velocity = Vec3::Zero();
    // Horizontal knockback added to every update and decaying by exp(-externalDamping * dt) (written by
    // World::ownerImpulse or the game)
    Vec3 externalVelocity = Vec3::Zero();
    // S29b: the velocity the mover commanded in the last update (C5's velocity incl. the external part, before the
    // contacts; zero while held): the velocity other characters are pushed with (Jolt's rule, C6), also by the host's
    // body of a client-owned character and by clients' proxies of characters, and the bound of a PushImpulse (C14)
    Vec3 moveVelocity  = Vec3::Zero();
    GroundState ground = GroundState::InAir;
    Vec3 groundNormal = Vec3::Zero(), groundVelocity = Vec3::Zero();
    // The entity it stands on (none: a world collider, or not supported)
    Entity groundEntity;

    static constexpr const char* groundNames[] = {"on_ground", "on_steep_ground", "not_supported", "in_air"};

    template <class V>
    void visit(V& v)
    {
        v("mass", mass);
        v("maxStrength", maxStrength);
        v("maxSlope", maxSlope);
        v("stepHeight", stepHeight);
        v("stickDown", stickDown);
        v("gravityFactor", gravityFactor);
        v("externalDamping", externalDamping);
        v("collideWithCharacters", collideWithCharacters);
        v("velocity", velocity);
        v("externalVelocity", externalVelocity);
        v("moveVelocity", moveVelocity);
        v("ground", ground, EnumNames{groundNames});
        v("groundNormal", groundNormal);
        v("groundVelocity", groundVelocity);
        v("groundEntity", groundEntity);
    }
};

// An impulse J on a character (World::ownerImpulse, applied by the owner; S29a/S29b C15): J / mass at once, the
// vertical part into velocity, the horizontal part into the decaying externalVelocity. false: a mass that is not
// finite and positive, a non-finite impulse, or a result beyond kMaxCharacterSpeed (nothing changes; CodeRabbit:
// DBL_MAX on 0.5 kg stored an infinite velocity and the mover refused the character until the game repaired it)
inline bool addCharacterImpulse(CharacterBody& c, const Vec3& impulse)
{
    if (!(c.mass > 0) || !std::isfinite(c.mass) || !impulse.allFinite()) return false;
    const Vec3 dv = impulse / c.mass;
    Vec3 velocity = c.velocity;
    velocity.y() += dv.y();
    const Vec3 external = c.externalVelocity + Vec3(dv.x(), 0, dv.z());
    // The complete resulting vectors, as the validation of the mover checks them (CodeRabbit: a vertical part within
    // the limit on top of a fast horizontal velocity made the whole velocity too large, and the mover refused the
    // character)
    if (!velocity.allFinite() || !external.allFinite() || !(velocity.norm() <= kMaxCharacterSpeed) ||
        !(external.norm() <= kMaxCharacterSpeed))
        return false;
    c.velocity         = velocity;
    c.externalVelocity = external;
    return true;
}

// The Collider of an upright capsule of the given radius and total height whose bottom is at the entity (Transform is
// the character's feet)
inline Collider characterCapsule(double radius, double height)
{
    Collider c;
    c.shape       = ShapeType::Capsule;
    c.halfExtents = Vec3(radius, 0.5 * height - radius, radius);
    c.offset      = Vec3(0, 0.5 * height, 0);
    return c;
}

}  // namespace Engine
}  // namespace Saiga
