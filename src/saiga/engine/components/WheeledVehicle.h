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
#include "saiga/export.h"

#include <string>
#include <vector>

namespace Saiga
{
namespace Engine
{
// One wheel of a WheeledVehicle: its settings (body frame: forward is -z, up +y, right +x) and the state the physics
// system writes back after every step of the vehicle (restored when the constraint is created: a load, a chunk reload)
struct VehicleWheel
{
    static constexpr const char* name = "VehicleWheel";
    static constexpr uint32_t version = 1;

    // The suspension's attachment point (body frame); the suspension points down (-y)
    Vec3 position = Vec3::Zero();
    double radius = 0.36, width = 0.28;
    // Suspension length (m) from the attachment point at full compression and full droop; spring frequency (Hz) and
    // damping ratio
    double suspensionMinLength = 0.1, suspensionMaxLength = 0.4, suspensionFrequency = 1.5, suspensionDamping = 0.5;
    // Radians (0: not steered); brake torques (Nm)
    double maxSteerAngle = 0, maxBrakeTorque = 1500, maxHandBrakeTorque = 0;
    // Driven by the engine: driven wheels pair as (2k, 2k + 1) = (left, right) on one differential
    bool driven = false;

    // ---- written back (rad/s, rad, rad positive to the left, m)
    double angularVelocity = 0, rotationAngle = 0, steerAngle = 0, suspensionLength = 0;
    bool contact = false;

    template <class V>
    void visit(V& v)
    {
        v("position", position);
        v("radius", radius);
        v("width", width);
        v("suspensionMinLength", suspensionMinLength);
        v("suspensionMaxLength", suspensionMaxLength);
        v("suspensionFrequency", suspensionFrequency);
        v("suspensionDamping", suspensionDamping);
        v("maxSteerAngle", maxSteerAngle);
        v("maxBrakeTorque", maxBrakeTorque);
        v("maxHandBrakeTorque", maxHandBrakeTorque);
        v("driven", driven);
        v("angularVelocity", angularVelocity);
        v("rotationAngle", rotationAngle);
        v("steerAngle", steerAngle);
        v("suspensionLength", suspensionLength);
        v("contact", contact);
    }
};

// A wheeled vehicle (docs/engine_design.md §11; S28b P19): Jolt's VehicleConstraint with a WheeledVehicleController on
// the entity's body (Collider + RigidBody Dynamic, a root, host-owned), created with the body; its wheels cast
// cylinders against static and moving bodies, the terrain and the world colliders (not sensors or characters). The game
// writes the input (forward, right, brake, handBrake) in phase 4; the physics system applies it in phase 5 and writes
// the engine, gear and wheel state back after the step. While the body is frozen or held (not Simulated, colliders
// missing) the constraint is disabled. The settings are read when the constraint is created: a change takes a remove
// and add of the component (the body is recreated with its velocities from RigidBody). Saved; Replicate::Never
// (vehicles are host-owned, §13.3: only the host steps them; a game replicates what its clients draw).
struct WheeledVehicle
{
    static constexpr const char* name = "WheeledVehicle";
    static constexpr ComponentId id   = ComponentId(EngineComponent::WheeledVehicle);
    static constexpr uint32_t version = 1;

    std::vector<VehicleWheel> wheels;
    // Engine (Nm, rpm), automatic transmission, differential and anti-roll bars (N/m, one per wheel pair (2k, 2k + 1))
    double maxEngineTorque = 500, minRpm = 1000, maxRpm = 6000;
    std::vector<double> gearRatios = {2.66, 1.78, 1.3, 1.0, 0.74};
    double reverseGearRatio = -2.9, differentialRatio = 3.42, antiRollStiffness = 1000;
    // The up axis stays within this angle (rad) of the world's up (pi: off)
    double maxPitchRollAngle = 3.1416;
    // The body's centre of mass relative to its Collider shape's (body frame), e.g. lowered for stability
    Vec3 centerOfMassOffset = Vec3::Zero();

    // ---- input (phase 4): forward [-1, 1] (negative: reverse), right [-1, 1] (positive: steer right), brake and
    // handBrake [0, 1]
    double forward = 0, right = 0, brake = 0, handBrake = 0;

    // ---- written back
    double engineRpm = 0;
    int32_t gear     = 0;  // -1 reverse, 0 neutral, 1.. forward (the automatic transmission engages on input)

    template <class V>
    void visit(V& v)
    {
        v("wheels", wheels);
        v("maxEngineTorque", maxEngineTorque);
        v("minRpm", minRpm);
        v("maxRpm", maxRpm);
        v("gearRatios", gearRatios);
        v("reverseGearRatio", reverseGearRatio);
        v("differentialRatio", differentialRatio);
        v("antiRollStiffness", antiRollStiffness);
        v("maxPitchRollAngle", maxPitchRollAngle);
        v("centerOfMassOffset", centerOfMassOffset);
        v("forward", forward);
        v("right", right);
        v("brake", brake);
        v("handBrake", handBrake);
        v("engineRpm", engineRpm);
        v("gear", gear);
    }
};

// The settings the engine accepts for a vehicle (finite, in range, also after the conversion to Jolt's float; at least
// one driven wheel; shift points inside the rpm range): an invalid WheeledVehicle gets no vehicle and a log line. For
// data files, to refuse what the engine would not apply
SAIGA_ENGINE_API bool validateWheeledVehicle(const WheeledVehicle& v, std::string& error);

}  // namespace Engine
}  // namespace Saiga
