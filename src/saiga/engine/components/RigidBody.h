/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "saiga/core/math/Types.h"
#include "saiga/engine/components/EngineIds.h"
#include "saiga/engine/ecs/Ids.h"
#include "saiga/engine/ecs/Visit.h"
#include "saiga/engine/physics/PhysicsTypes.h"

namespace Saiga
{
namespace Engine
{
// The motion state of an entity's body (docs/engine_design.md §11; S28a), with Collider. The body is derived state
// (R-STATE-1): phase 5 writes the velocities of active dynamic bodies back here, and a write by the game (velocities,
// type, mass, damping, gravityFactor, continuous) is applied to the body in the next phase 5 (S28 P8). A child body
// must be Kinematic. Saved; Replicate::Never until S29 (clients create no bodies in S28, P7).
struct RigidBody
{
    static constexpr const char* name = "RigidBody";
    static constexpr ComponentId id   = ComponentId(EngineComponent::RigidBody);
    static constexpr uint32_t version = 1;

    MotionType type     = MotionType::Dynamic;
    double mass         = 1;  // kg (dynamic); the inertia follows the shape
    Vec3 linearVelocity = Vec3::Zero(), angularVelocity = Vec3::Zero();
    double linearDamping = 0.05, angularDamping = 0.05, gravityFactor = 1;
    bool continuous = false;  // Jolt's LinearCast motion quality (fast bodies)

    static constexpr const char* typeNames[] = {"static", "kinematic", "dynamic"};

    template <class V>
    void visit(V& v)
    {
        v("type", type, EnumNames{typeNames});
        v("mass", mass);
        v("linearVelocity", linearVelocity);
        v("angularVelocity", angularVelocity);
        v("linearDamping", linearDamping);
        v("angularDamping", angularDamping);
        v("gravityFactor", gravityFactor);
        v("continuous", continuous);
    }
};

}  // namespace Engine
}  // namespace Saiga
