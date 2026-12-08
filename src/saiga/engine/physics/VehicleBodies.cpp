/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// Wheeled vehicles (docs/engine_design.md §11; S28b P19): Jolt's VehicleConstraint with a WheeledVehicleController on
// the body of an entity with Collider, RigidBody (Dynamic) and WheeledVehicle, created and removed with the body.
// Before the update the input of WheeledVehicle goes to the controller (a frozen, held or not dynamic body: the
// constraint is disabled and no step listener); after it the engine, gear and wheel state are written back in entity
// order. Reads WheeledVehicle (settings, input); writes WheeledVehicle (state).

#include "saiga/engine/physics/internal/JoltIncludes.h"
#ifndef JPH_DOUBLE_PRECISION
#    error "the physics sources need JPH_DOUBLE_PRECISION"
#endif

#include "saiga/engine/components/WheeledVehicle.h"
#include "saiga/engine/physics/internal/Convert.h"
#include "saiga/engine/physics/internal/PhysicsWorldImpl.h"
#include "saiga/engine/world/World.h"

#include <cmath>

namespace Saiga
{
namespace Engine
{
using namespace PhysicsDetail;

namespace
{
// The wheels collide with static bodies, world colliders and moving bodies; not with sensors or characters (P19)
class WheelLayerFilter final : public JPH::ObjectLayerFilter
{
   public:
    bool ShouldCollide(JPH::ObjectLayer layer) const override
    {
        return layer == Layer::NonMoving || layer == Layer::Moving;
    }
};
const WheelLayerFilter kWheelLayers;

bool finiteNonNegative(double v)
{
    return std::isfinite(v) && v >= 0;
}

// Jolt gets the settings as float: a value must stay finite (and positive) after the narrowing (CodeRabbit: a radius
// of 1e-46 passed the double check, became 0.0f and Jolt's assert aborted)
bool floatFinite(double v)
{
    return std::isfinite(float(v));
}
bool floatPositive(double v)
{
    return floatFinite(v) && float(v) > 0;
}

// The vehicle's local axes (body frame): forward -z, up +y
const JPH::Vec3 kForward(0, 0, -1);
const JPH::Vec3 kUp(0, 1, 0);
}  // namespace

namespace PhysicsDetail
{
bool shiftPoints(const WheeledVehicle& v, float& up, float& down)
{
    // Jolt's defaults, valid for the usual ranges
    up               = 4000;
    down             = 2000;
    const float maxF = float(v.maxRpm), minF = float(v.minRpm);
    if (!(up < maxF) || !(down > minF))
    {
        const float range = float(v.maxRpm - v.minRpm);
        up                = minF + 0.75f * range;
        down              = minF + 0.35f * range;
    }
    // Jolt's asserts on the final float values (CodeRabbit: a range of 0.001 rpm at 6000 rounded up to maxRpm)
    return std::isfinite(up) && std::isfinite(down) && down > 0 && up < maxF && up > down;
}

bool validVehicle(const WheeledVehicle& v, std::string& error)
{
    if (v.wheels.empty() || v.wheels.size() > 64)
    {
        error = "1..64 wheels";
        return false;
    }
    for (size_t i = 0; i < v.wheels.size(); ++i)
    {
        const VehicleWheel& w = v.wheels[i];
        const bool ok = w.position.allFinite() && std::isfinite(w.radius) && w.radius > 0 && std::isfinite(w.width) &&
                        w.width > 0 && finiteNonNegative(w.suspensionMinLength) &&
                        std::isfinite(w.suspensionMaxLength) && w.suspensionMaxLength >= w.suspensionMinLength &&
                        std::isfinite(w.suspensionFrequency) && w.suspensionFrequency > 0 &&
                        finiteNonNegative(w.suspensionDamping) && finiteNonNegative(w.maxSteerAngle) &&
                        w.maxSteerAngle <= 1.5707963 && finiteNonNegative(w.maxBrakeTorque) &&
                        finiteNonNegative(w.maxHandBrakeTorque) && std::isfinite(w.angularVelocity) &&
                        std::isfinite(w.rotationAngle) && std::isfinite(w.steerAngle);
        if (!ok)
        {
            error = "wheel " + std::to_string(i) +
                    ": finite values, radius and width > 0, 0 <= suspensionMinLength <= suspensionMaxLength, "
                    "suspensionFrequency > 0, damping, torques and maxSteerAngle >= 0 (maxSteerAngle <= pi / 2)";
            return false;
        }
    }
    // Jolt asserts (aborts) on a vehicle without a driven wheel (the torque split sums to 0): a data error here
    bool anyDriven = false;
    for (const VehicleWheel& w : v.wheels) anyDriven = anyDriven || w.driven;
    if (!anyDriven)
    {
        error = "at least one driven wheel";
        return false;
    }
    bool gearsOk = !v.gearRatios.empty() && v.gearRatios.size() <= 16;
    for (double g : v.gearRatios) gearsOk = gearsOk && std::isfinite(g) && g > 0;
    if (!gearsOk || !std::isfinite(v.reverseGearRatio) || !(v.reverseGearRatio < 0))
    {
        error = "1..16 gear ratios > 0 and a reverse gear ratio < 0";
        return false;
    }
    if (!std::isfinite(v.maxEngineTorque) || !(v.maxEngineTorque >= 0) || !std::isfinite(v.minRpm) ||
        !(v.minRpm >= 0) || !std::isfinite(v.maxRpm) || !(v.maxRpm > v.minRpm) || !std::isfinite(v.differentialRatio) ||
        !(v.differentialRatio > 0) || !finiteNonNegative(v.antiRollStiffness) || !std::isfinite(v.maxPitchRollAngle) ||
        !(v.maxPitchRollAngle > 0) || !v.centerOfMassOffset.allFinite() || !std::isfinite(v.engineRpm))
    {
        error =
            "maxEngineTorque >= 0, 0 <= minRpm < maxRpm, differentialRatio > 0, antiRollStiffness >= 0, "
            "maxPitchRollAngle > 0, finite values";
        return false;
    }
    bool narrowOk = floatPositive(v.maxRpm - v.minRpm) && floatFinite(v.maxEngineTorque) && floatFinite(v.maxRpm) &&
                    floatPositive(v.differentialRatio) && floatFinite(v.antiRollStiffness) &&
                    floatPositive(v.maxPitchRollAngle) && floatFinite(v.reverseGearRatio) &&
                    float(v.reverseGearRatio) < 0;
    for (double g : v.gearRatios) narrowOk = narrowOk && floatPositive(g);
    for (const VehicleWheel& w : v.wheels)
        narrowOk = narrowOk && floatPositive(w.radius) && floatPositive(w.width) &&
                   floatPositive(w.suspensionFrequency) && floatFinite(w.suspensionMaxLength) &&
                   floatFinite(w.suspensionDamping) && floatFinite(w.maxBrakeTorque) &&
                   floatFinite(w.maxHandBrakeTorque) && floatFinite(w.position.x()) && floatFinite(w.position.y()) &&
                   floatFinite(w.position.z());
    if (!narrowOk)
    {
        error = "values that stay finite (and positive where required) as float";
        return false;
    }
    float up = 0, down = 0;
    if (!shiftPoints(v, up, down))
    {
        error = "an rpm range wide enough for the gearbox's shift points (as float)";
        return false;
    }
    return true;
}
}  // namespace PhysicsDetail

bool validateWheeledVehicle(const WheeledVehicle& v, std::string& error)
{
    return PhysicsDetail::validVehicle(v, error);
}

const WheeledVehicle* PhysicsWorld::Impl::vehicleOf(Entity e, const BodyEntry& b)
{
    const WheeledVehicle* v = w.registry().tryRead<WheeledVehicle>(e);
    if (!v) return nullptr;
    if (b.child || b.forcedKinematic || b.type != MotionType::Dynamic)
    {
        logOnce(e, "a WheeledVehicle needs a dynamic root body of the host (no vehicle)");
        return nullptr;
    }
    std::string error;
    if (!validVehicle(*v, error))
    {
        logOnce(e, "a WheeledVehicle with invalid settings: " + error + " (no vehicle)");
        return nullptr;
    }
    return v;
}

JPH::RefConst<JPH::Shape> PhysicsWorld::Impl::vehicleShape(const WheeledVehicle& v, JPH::RefConst<JPH::Shape> shape)
{
    if (v.centerOfMassOffset == Vec3::Zero()) return shape;
    return new JPH::OffsetCenterOfMassShape(shape, toF(v.centerOfMassOffset));
}

void PhysicsWorld::Impl::createVehicle(BodyEntry& b, const WheeledVehicle& v)
{
    SpaceSystem* s = space(b.space);
    if (!s) return;

    JPH::VehicleConstraintSettings settings;
    settings.mUp                = kUp;
    settings.mForward           = kForward;
    settings.mMaxPitchRollAngle = float(v.maxPitchRollAngle);
    std::vector<int> driven;
    for (size_t i = 0; i < v.wheels.size(); ++i)
    {
        const VehicleWheel& src             = v.wheels[i];
        JPH::WheelSettingsWV* wheel         = new JPH::WheelSettingsWV;
        wheel->mPosition                    = toF(src.position);
        wheel->mSuspensionForcePoint        = toF(src.position);
        wheel->mSuspensionDirection         = -kUp;
        wheel->mSteeringAxis                = kUp;
        wheel->mWheelUp                     = kUp;
        wheel->mWheelForward                = kForward;
        wheel->mSuspensionMinLength         = float(src.suspensionMinLength);
        wheel->mSuspensionMaxLength         = float(src.suspensionMaxLength);
        wheel->mSuspensionSpring.mMode      = JPH::ESpringMode::FrequencyAndDamping;
        wheel->mSuspensionSpring.mFrequency = float(src.suspensionFrequency);
        wheel->mSuspensionSpring.mDamping   = float(src.suspensionDamping);
        wheel->mRadius                      = float(src.radius);
        wheel->mWidth                       = float(src.width);
        wheel->mMaxSteerAngle               = float(src.maxSteerAngle);
        wheel->mMaxBrakeTorque              = float(src.maxBrakeTorque);
        wheel->mMaxHandBrakeTorque          = float(src.maxHandBrakeTorque);
        settings.mWheels.push_back(wheel);
        if (src.driven) driven.push_back(int(i));
    }

    JPH::WheeledVehicleControllerSettings* controller = new JPH::WheeledVehicleControllerSettings;
    controller->mEngine.mMaxTorque                    = float(v.maxEngineTorque);
    controller->mEngine.mMinRPM                       = float(v.minRpm);
    controller->mEngine.mMaxRPM                       = float(v.maxRpm);
    controller->mTransmission.mMode                   = JPH::ETransmissionMode::Auto;
    controller->mTransmission.mGearRatios.clear();
    for (double g : v.gearRatios) controller->mTransmission.mGearRatios.push_back(float(g));
    controller->mTransmission.mReverseGearRatios = {float(v.reverseGearRatio)};
    // The automatic gearbox shifts at Jolt's 4000 / 2000 rpm; Jolt asserts shiftUp < maxRpm, so an engine with a lower
    // maxRpm shifts at 75 % / 35 % of its range (review round 3: maxRpm <= 4000 aborted); so does an engine whose
    // minRpm is at or above the down-shift rpm (CodeRabbit: Jolt clamps the rpm to minRpm, it never shifted down)
    shiftPoints(v, controller->mTransmission.mShiftUpRPM, controller->mTransmission.mShiftDownRPM);
    // One differential per driven pair (2k, 2k + 1) = (left, right); a driven wheel without its pair alone
    for (size_t i = 0; i < v.wheels.size(); i += 2)
    {
        const bool left  = v.wheels[i].driven;
        const bool right = i + 1 < v.wheels.size() && v.wheels[i + 1].driven;
        if (!left && !right) continue;
        JPH::VehicleDifferentialSettings d;
        d.mLeftWheel         = left ? int(i) : -1;
        d.mRightWheel        = right ? int(i + 1) : -1;
        d.mDifferentialRatio = float(v.differentialRatio);
        controller->mDifferentials.push_back(d);
    }
    for (JPH::VehicleDifferentialSettings& d : controller->mDifferentials)
        d.mEngineTorqueRatio = 1.0f / float(controller->mDifferentials.size());
    settings.mController = controller;
    if (v.antiRollStiffness > 0)
        for (size_t i = 0; i + 1 < v.wheels.size(); i += 2)
        {
            JPH::VehicleAntiRollBar bar;
            bar.mLeftWheel  = int(i);
            bar.mRightWheel = int(i + 1);
            bar.mStiffness  = float(v.antiRollStiffness);
            settings.mAntiRollBars.push_back(bar);
        }

    VehicleEntry entry;
    entry.space = b.space;
    {
        JPH::BodyLockWrite lock(s->system->GetBodyLockInterfaceNoLock(), b.id);
        if (!lock.Succeeded()) return;
        entry.constraint = new JPH::VehicleConstraint(lock.GetBody(), settings);
    }
    JPH::VehicleCollisionTesterCastCylinder* tester = new JPH::VehicleCollisionTesterCastCylinder(Layer::Moving);
    tester->SetObjectLayerFilter(&kWheelLayers);
    entry.tester = tester;
    entry.constraint->SetVehicleCollisionTester(tester);

    // The state written back before (a load, a chunk reload, a recreated body)
    JPH::WheeledVehicleController* c = static_cast<JPH::WheeledVehicleController*>(entry.constraint->GetController());
    c->GetEngine().SetCurrentRPM(float(v.engineRpm));
    const int maxGear = int(v.gearRatios.size());
    c->GetTransmission().Set(std::max(-1, std::min(int(v.gear), maxGear)), 1.0f);
    for (size_t i = 0; i < v.wheels.size(); ++i)
    {
        JPH::Wheel* wheel = entry.constraint->GetWheels()[i];
        wheel->SetAngularVelocity(float(v.wheels[i].angularVelocity));
        wheel->SetRotationAngle(float(v.wheels[i].rotationAngle));
        wheel->SetSteerAngle(float(v.wheels[i].steerAngle));
    }
    // Enabled with its step listener by syncVehicles while the body is dynamic
    entry.constraint->SetEnabled(false);
    s->system->AddConstraint(entry.constraint);
    vehicles[b.entity.index] = entry;
}

void PhysicsWorld::Impl::removeVehicle(uint32_t index)
{
    auto it = vehicles.find(index);
    if (it == vehicles.end()) return;
    if (SpaceSystem* s = space(it->second.space))
    {
        if (it->second.listening) s->system->RemoveStepListener(it->second.constraint);
        s->system->RemoveConstraint(it->second.constraint);
    }
    vehicles.erase(it);
}

void PhysicsWorld::Impl::syncVehicles()
{
    const Registry& reg = w.registry();
    for (auto& [index, v] : vehicles)
    {
        auto bit = bodies.find(index);
        if (bit == bodies.end()) continue;
        BodyEntry& b   = bit->second;
        SpaceSystem* s = space(v.space);
        if (!s || !reg.alive(b.entity)) continue;
        const WheeledVehicle* wv = reg.tryRead<WheeledVehicle>(b.entity);
        if (!wv) continue;
        // A frozen or held body (static in Jolt) or a body switched to another type: the constraint rests
        const bool enabled = b.effectiveType() == MotionType::Dynamic;
        if (enabled != v.listening)
        {
            v.constraint->SetEnabled(enabled);
            if (enabled)
                s->system->AddStepListener(v.constraint);
            else
                s->system->RemoveStepListener(v.constraint);
            v.listening = enabled;
        }
        if (!enabled) continue;
        auto clamp = [](double x, double lo, double hi)
        { return std::isfinite(x) ? std::max(lo, std::min(hi, x)) : 0.0; };
        const float forward = float(clamp(wv->forward, -1, 1)), right = float(clamp(wv->right, -1, 1));
        const float brake = float(clamp(wv->brake, 0, 1)), handBrake = float(clamp(wv->handBrake, 0, 1));
        JPH::WheeledVehicleController* c = static_cast<JPH::WheeledVehicleController*>(v.constraint->GetController());
        c->SetDriverInput(forward, right, brake, handBrake);
        // Throttle and steering wake a sleeping vehicle (the brakes hold a resting one: it may sleep)
        if (forward != 0 || right != 0)
        {
            JPH::BodyInterface& bi = s->system->GetBodyInterfaceNoLock();
            if (!bi.IsActive(b.id)) bi.ActivateBody(b.id);
        }
    }
}

void PhysicsWorld::Impl::writeVehicles()
{
    Registry& reg = w.registry();
    for (auto& [index, v] : vehicles)
    {
        auto bit = bodies.find(index);
        if (bit == bodies.end() || !v.listening) continue;
        const BodyEntry& b = bit->second;
        SpaceSystem* s     = space(v.space);
        if (!s || !reg.alive(b.entity) || !reg.has<WheeledVehicle>(b.entity)) continue;
        if (!b.activeBefore && !s->system->GetBodyInterfaceNoLock().IsActive(b.id)) continue;
        const JPH::WheeledVehicleController* c =
            static_cast<const JPH::WheeledVehicleController*>(v.constraint->GetController());
        WheeledVehicle& wv        = reg.get<WheeledVehicle>(b.entity);
        wv.engineRpm              = double(c->GetEngine().GetCurrentRPM());
        wv.gear                   = int32_t(c->GetTransmission().GetCurrentGear());
        const JPH::Wheels& wheels = v.constraint->GetWheels();
        for (size_t i = 0; i < wheels.size() && i < wv.wheels.size(); ++i)
        {
            VehicleWheel& out    = wv.wheels[i];
            out.angularVelocity  = double(wheels[i]->GetAngularVelocity());
            out.rotationAngle    = double(wheels[i]->GetRotationAngle());
            out.steerAngle       = double(wheels[i]->GetSteerAngle());
            out.suspensionLength = double(wheels[i]->GetSuspensionLength());
            out.contact          = wheels[i]->HasContact();
        }
    }
}

bool PhysicsWorld::hasVehicle(Entity e) const
{
    auto b = impl->bodies.find(e.index);
    return b != impl->bodies.end() && b->second.entity == e && impl->vehicles.count(e.index);
}

bool PhysicsWorld::vehicleEnabled(Entity e) const
{
    if (!hasVehicle(e)) return false;
    return impl->vehicles.at(e.index).listening;
}

}  // namespace Engine
}  // namespace Saiga
