/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "saiga/engine/components/Collider.h"
#include "saiga/engine/components/RigidBody.h"
#include "saiga/engine/components/WheeledVehicle.h"

#include "games/common/GameMath.h"
#include "games/racing/RacingIds.h"

#include <array>
#include <cmath>
#include <string>
#include <vector>

namespace Saiga
{
namespace Game
{
/**
 * The car of the racing tech demo (docs/engine_design.md §18.4; S28b P20): the data file
 * data/racing/vehicle_parameters.json, version 2 with the parameters of the engine's WheeledVehicle (Jolt's vehicle
 * constraint). The car is an entity with Collider (the chassis box), RigidBody (dynamic, mass) and WheeledVehicle,
 * made from these values when it is placed on the track (spawn, respawn: a reload_data applies there). Body frame:
 * forward -z, up +y, right +x; the origin is the drawn body's reference point.
 */
struct VehicleParameters
{
    static constexpr const char* name = "VehicleParameters";
    static constexpr uint32_t version = 2;  // S28b: Jolt's vehicle constraint (v1: the transitional spring model)

    double mass = 1200;
    // The chassis box (collision): its half extents, the body below and above the origin (the drawn car: floor 0.35 m
    // below, roof 0.84 m above)
    double halfWidth = 0.9, halfLength = 2.1, bodyBottom = 0.35, bodyTop = 0.84;
    // The centre of mass this far below the origin (low: the car does not roll over in fast corners)
    double rollCenterDepth = 0.3;
    // Friction of the chassis on the ground (on its side or roof); air drag as linear damping
    double chassisFriction = 0.8, linearDamping = 0.05, angularDamping = 0.2;
    // Wheel mounts (the suspension's attachment points): front left, front right, rear left, rear right
    std::array<Vec3, 4> wheelMounts = {Vec3(-0.82, -0.2, -1.35), Vec3(0.82, -0.2, -1.35), Vec3(-0.82, -0.2, 1.3),
                                       Vec3(0.82, -0.2, 1.3)};
    double wheelRadius = 0.36, wheelWidth = 0.28;
    // Suspension: lengths below the mount (m), spring frequency (Hz) and damping ratio
    double suspensionMinLength = 0.1, suspensionMaxLength = 0.4, suspensionFrequency = 1.6, suspensionDamping = 0.5;
    // Front wheels steer (rad); brakes (Nm), the hand brake on the rear wheels
    double maxSteer = 0.55, maxBrakeTorque = 2500, maxHandBrakeTorque = 4000;
    // Rear wheel drive: engine (Nm, rpm), automatic gears, differential; anti-roll bars (N/m)
    double maxEngineTorque = 500, minRpm = 1000, maxRpm = 6500;
    std::vector<double> gearRatios = {2.66, 1.78, 1.3, 1.0, 0.74};
    double reverseGearRatio = -2.9, differentialRatio = 3.42, antiRollStiffness = 1000;

    template <class V>
    void visit(V& v)
    {
        v("mass", mass);
        v("halfWidth", halfWidth);
        v("halfLength", halfLength);
        v("bodyBottom", bodyBottom);
        v("bodyTop", bodyTop);
        v("rollCenterDepth", rollCenterDepth);
        v("chassisFriction", chassisFriction);
        v("linearDamping", linearDamping);
        v("angularDamping", angularDamping);
        v("wheelMounts", wheelMounts);
        v("wheelRadius", wheelRadius);
        v("wheelWidth", wheelWidth);
        v("suspensionMinLength", suspensionMinLength);
        v("suspensionMaxLength", suspensionMaxLength);
        v("suspensionFrequency", suspensionFrequency);
        v("suspensionDamping", suspensionDamping);
        v("maxSteer", maxSteer);
        v("maxBrakeTorque", maxBrakeTorque);
        v("maxHandBrakeTorque", maxHandBrakeTorque);
        v("maxEngineTorque", maxEngineTorque);
        v("minRpm", minRpm);
        v("maxRpm", maxRpm);
        v("gearRatios", gearRatios);
        v("reverseGearRatio", reverseGearRatio);
        v("differentialRatio", differentialRatio);
        v("antiRollStiffness", antiRollStiffness);
    }
    // Checked when the data file is read (load and reload_data); the engine checks the vehicle settings again
    bool validate(std::string& error) const
    {
        // At most 16 ratios: the engine's limit (validVehicle; CodeRabbit: 17 passed here and gave no vehicle)
        bool gears = !gearRatios.empty() && gearRatios.size() <= 16;
        for (double g : gearRatios) gears = gears && g > 0;
        if (!(std::isfinite(float(mass)) && float(mass) > 0 && halfWidth > 0 && halfLength > 0 &&
              bodyBottom + bodyTop > 0 && wheelRadius > 0 && wheelWidth > 0 && suspensionMinLength >= 0 &&
              suspensionMaxLength >= suspensionMinLength && suspensionFrequency > 0 && suspensionDamping >= 0 &&
              maxSteer >= 0 && maxSteer < 1.5 && maxBrakeTorque >= 0 && maxHandBrakeTorque >= 0 &&
              maxEngineTorque >= 0 && maxRpm > minRpm && minRpm >= 0 && gears && reverseGearRatio < 0 &&
              differentialRatio > 0 && antiRollStiffness >= 0 && chassisFriction >= 0 && linearDamping >= 0 &&
              angularDamping >= 0))
        {
            error =
                "mass (as float), the chassis and wheel sizes, suspensionFrequency, differentialRatio and the gear "
                "ratios > 0; "
                "0 <= suspensionMinLength <= suspensionMaxLength; maxSteer in [0, 1.5); torques, damping, friction "
                ">= 0; minRpm < maxRpm; reverseGearRatio < 0";
            return false;
        }
        // What the engine applies (the float conversion, the shift points; CodeRabbit: a wheelRadius of 1e-46 passed
        // here and gave no vehicle at the respawn)
        std::string engineError;
        if (!Engine::validateWheeledVehicle(wheeledVehicle(), engineError))
        {
            error = "the engine refuses the vehicle: " + engineError;
            return false;
        }
        return true;
    }

    // ---- the car's engine components

    // The chassis box from bodyBottom to bodyTop
    Engine::Collider collider() const
    {
        Engine::Collider c;
        c.shape       = Engine::ShapeType::Box;
        c.halfExtents = Vec3(halfWidth, 0.5 * (bodyBottom + bodyTop), halfLength);
        c.offset      = Vec3(0, 0.5 * (bodyTop - bodyBottom), 0);
        c.friction    = chassisFriction;
        return c;
    }
    Engine::RigidBody rigidBody() const
    {
        Engine::RigidBody b;
        b.type           = Engine::MotionType::Dynamic;
        b.mass           = mass;
        b.linearDamping  = linearDamping;
        b.angularDamping = angularDamping;
        return b;
    }
    Engine::WheeledVehicle wheeledVehicle() const
    {
        Engine::WheeledVehicle v;
        for (int i = 0; i < 4; ++i)
        {
            Engine::VehicleWheel w;
            const bool front      = i < 2;
            w.position            = wheelMounts[size_t(i)];
            w.radius              = wheelRadius;
            w.width               = wheelWidth;
            w.suspensionMinLength = suspensionMinLength;
            w.suspensionMaxLength = suspensionMaxLength;
            w.suspensionFrequency = suspensionFrequency;
            w.suspensionDamping   = suspensionDamping;
            w.maxSteerAngle       = front ? maxSteer : 0.0;
            w.maxBrakeTorque      = maxBrakeTorque;
            w.maxHandBrakeTorque  = front ? 0.0 : maxHandBrakeTorque;
            w.driven              = !front;
            w.suspensionLength    = suspensionMaxLength;
            v.wheels.push_back(w);
        }
        v.maxEngineTorque   = maxEngineTorque;
        v.minRpm            = minRpm;
        v.maxRpm            = maxRpm;
        v.gearRatios        = gearRatios;
        v.reverseGearRatio  = reverseGearRatio;
        v.differentialRatio = differentialRatio;
        v.antiRollStiffness = antiRollStiffness;
        // The centre of mass rollCenterDepth below the origin (relative to the collider box's centre)
        v.centerOfMassOffset = Vec3(0, -rollCenterDepth - collider().offset.y(), 0);
        return v;
    }
    // The body origin's height above flat ground with the wheels resting halfway between the suspension's limits
    double restingHeight() const
    {
        double mountY = 0;
        for (const Vec3& m : wheelMounts) mountY += m(1) / 4;
        return -mountY + 0.5 * (suspensionMinLength + suspensionMaxLength) + wheelRadius;
    }
};

// Driver inputs (a component): throttle in [-1, 1] (negative: brake, then reverse), steer in [-1, 1] (positive: right)
struct VehicleControls
{
    static constexpr const char* name       = "VehicleControls";
    static constexpr Engine::ComponentId id = Engine::ComponentId(RacingComponent::VehicleControls);
    static constexpr uint32_t version       = 2;  // S16b: on the driver entity (OwnerAuthoritative)
    double throttle = 0, steer = 0;

    template <class V>
    void visit(V& v)
    {
        v("throttle", throttle);
        v("steer", steer);
    }
};

}  // namespace Game
}  // namespace Saiga
