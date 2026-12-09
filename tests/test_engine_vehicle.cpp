/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// Wheeled vehicles (docs/engine_design.md §11; S28b P19): the engine component WheeledVehicle on Jolt's
// VehicleConstraint: created with the body, driven by its input, its state written back and restored after a load,
// recreated on a settings change, disabled while frozen. The engine test vehicle of physics_test_setup.h on the floor
// plane of a flat space.

#include "saiga/engine/components/Player.h"
#include "saiga/engine/components/WheeledVehicle.h"
#include "saiga/engine/physics/PhysicsWorld.h"
#include "saiga/engine/world/World.h"

#include "gtest/gtest.h"

#include <cmath>

#include "physics_test_setup.h"

using namespace Saiga;
using namespace Saiga::Engine;
using namespace PhysicsTest;

namespace
{
// MSVC defines M_PI only with _USE_MATH_DEFINES (review round 3)
constexpr double kPi = 3.14159265358979323846;
const Vec3 kStart(100, kVehicleDropHeight, 100);

// The speed along the vehicle's forward axis (-z of its rotation)
double forwardSpeed(const World& w, Entity e)
{
    const Vec3 forward = w.read<Transform>(e).rotation() * Vec3(0, 0, -1);
    return w.read<RigidBody>(e).linearVelocity.dot(forward);
}

void setInput(World& w, Entity e, double forward, double right = 0, double brake = 0, double handBrake = 0)
{
    WheeledVehicle& v = w.get<WheeledVehicle>(e);
    v.forward         = forward;
    v.right           = right;
    v.brake           = brake;
    v.handBrake       = handBrake;
}
}  // namespace

// The constraint is created with the body (a dynamic root with valid settings); the vehicle settles on its wheels
TEST(Vehicle, CreatedWithTheBody)
{
    World w(flatPhysicsSetup());
    const Entity car = spawnVehicle(w, kStart);
    // Kinematic: a body without a vehicle (one log line)
    const Entity kinematic           = spawnVehicle(w, Vec3(120, kVehicleDropHeight, 100));
    w.get<RigidBody>(kinematic).type = MotionType::Kinematic;
    // Invalid settings (no wheels): a body without a vehicle
    WheeledVehicle none;
    const Entity invalid = spawnVehicle(w, Vec3(140, kVehicleDropHeight, 100), none);
    w.step(1);
    EXPECT_TRUE(w.physics().hasBody(car));
    EXPECT_TRUE(w.physics().hasVehicle(car));
    EXPECT_TRUE(w.physics().vehicleEnabled(car));
    EXPECT_TRUE(w.physics().hasBody(kinematic));
    EXPECT_FALSE(w.physics().hasVehicle(kinematic));
    EXPECT_TRUE(w.physics().hasBody(invalid));
    EXPECT_FALSE(w.physics().hasVehicle(invalid));
    w.step(90);
    // On its four wheels, the springs compressed between their limits, at rest
    const WheeledVehicle& v = w.read<WheeledVehicle>(car);
    for (const VehicleWheel& wheel : v.wheels)
    {
        EXPECT_TRUE(wheel.contact);
        EXPECT_GT(wheel.suspensionLength, wheel.suspensionMinLength);
        EXPECT_LT(wheel.suspensionLength, wheel.suspensionMaxLength);
    }
    const Vec3 p = positionOf(w, car);
    EXPECT_GT(p.y(), 0.4);  // the box above the floor
    EXPECT_LT(p.y(), kVehicleDropHeight);
    EXPECT_NEAR(p.x(), kStart.x(), 0.01);
    EXPECT_NEAR(p.z(), kStart.z(), 0.01);
    EXPECT_EQ(v.gear, 0);  // neutral without input
    EXPECT_LT(w.read<RigidBody>(car).linearVelocity.norm(), 0.05);
    // Destroyed: body and vehicle go
    w.destroy(car);
    w.step(1);
    EXPECT_FALSE(w.physics().hasBody(car));
    EXPECT_FALSE(w.physics().hasVehicle(car));
}

// Throttle accelerates along -z, steering right turns towards +x, the brake stops the car
TEST(Vehicle, InputDrivesAndBrakes)
{
    World w(flatPhysicsSetup());
    const Entity car = spawnVehicle(w, kStart);
    w.step(30);
    setInput(w, car, 1);
    w.step(120);
    const double v1 = forwardSpeed(w, car);
    EXPECT_GT(v1, 5);
    EXPECT_LT(positionOf(w, car).z(), kStart.z() - 5);
    EXPECT_NEAR(positionOf(w, car).x(), kStart.x(), 0.5);
    // Steering right: the heading turns towards +x
    const double x0 = positionOf(w, car).x();
    setInput(w, car, 0.5, 1);
    w.step(60);
    EXPECT_GT(positionOf(w, car).x(), x0 + 1);
    const Vec3 forward = w.read<Transform>(car).rotation() * Vec3(0, 0, -1);
    EXPECT_GT(forward.x(), 0.2);
    // Brake
    setInput(w, car, 0, 0, 1);
    w.step(150);
    EXPECT_LT(std::abs(forwardSpeed(w, car)), 0.3);
    // Reverse
    setInput(w, car, -1);
    w.step(90);
    EXPECT_LT(forwardSpeed(w, car), -1);
    EXPECT_EQ(w.read<WheeledVehicle>(car).gear, -1);
}

// Engine, gear and wheels are written back after the steps of the vehicle
TEST(Vehicle, StateWrittenBack)
{
    World w(flatPhysicsSetup());
    const Entity car = spawnVehicle(w, kStart);
    w.step(30);
    setInput(w, car, 1, 1);
    w.step(30);
    const WheeledVehicle& v = w.read<WheeledVehicle>(car);
    EXPECT_GT(v.engineRpm, v.minRpm);
    EXPECT_GE(v.gear, 1);
    for (size_t i = 0; i < v.wheels.size(); ++i)
    {
        const VehicleWheel& wheel = v.wheels[i];
        EXPECT_TRUE(wheel.contact) << i;
        EXPECT_GT(wheel.angularVelocity, 1) << i;  // rolling forward
        EXPECT_GE(wheel.rotationAngle, 0) << i;
        EXPECT_LE(wheel.rotationAngle, 2 * kPi + 1e-6) << i;
        if (i < 2)
            EXPECT_LT(wheel.steerAngle, -0.1) << i;  // steered right (Jolt's steer angle is positive to the left)
        else
            EXPECT_EQ(wheel.steerAngle, 0) << i;
    }
}

// A loaded car keeps its gear and wheel spin: the constraint restores the written-back state (Jolt's state is not
// saved, §11)
TEST(Vehicle, LoadRestoresGearAndWheelSpin)
{
    World a(flatPhysicsSetup());
    const Entity car = spawnVehicle(a, kStart);
    a.step(30);
    setInput(a, car, 1);
    for (int i = 0; i < 600 && a.read<WheeledVehicle>(car).gear < 2; ++i) a.step(1);
    // After the gear switch (Jolt's switch and clutch release times: the clutch state is not written back)
    a.step(60);
    ASSERT_GE(a.read<WheeledVehicle>(car).gear, 2);
    const std::vector<uint8_t> blob = a.save();
    World b(flatPhysicsSetup());
    b.load(blob);
    EXPECT_EQ(b.save(), blob);
    Entity loaded;
    b.registry().view<const WheeledVehicle>().each([&](Entity x, const WheeledVehicle&) { loaded = x; });
    ASSERT_TRUE(loaded.valid());
    a.step(1);
    b.step(1);
    ASSERT_TRUE(b.physics().hasVehicle(loaded));
    const WheeledVehicle& va = a.read<WheeledVehicle>(car);
    const WheeledVehicle& vb = b.read<WheeledVehicle>(loaded);
    EXPECT_EQ(vb.gear, va.gear);
    EXPECT_NEAR(vb.engineRpm, va.engineRpm, 0.02 * va.engineRpm);
    // The free (front) wheels roll with the car; the driven wheels spin (wheelspin under full throttle) and follow the
    // engine through the clutch, whose state is not written back: within 25 % (a fresh constraint would start them at
    // 0)
    for (size_t i = 0; i < va.wheels.size(); ++i)
    {
        const double tolerance = (i < 2 ? 0.02 : 0.25) * std::abs(va.wheels[i].angularVelocity);
        EXPECT_NEAR(vb.wheels[i].angularVelocity, va.wheels[i].angularVelocity, tolerance) << i;
    }
    EXPECT_NEAR(forwardSpeed(b, loaded), forwardSpeed(a, car), 0.01 * forwardSpeed(a, car));
}

// Changed settings take a remove and add of the component: the body is recreated with the new settings and keeps its
// velocity (RigidBody); without the component the body stays and the vehicle goes
TEST(Vehicle, SettingsChangeRecreates)
{
    World w(flatPhysicsSetup());
    // Two cars with the same history: one gets its settings back, the other no engine
    const Entity same = spawnVehicle(w, kStart), changed = spawnVehicle(w, kStart + Vec3(10, 0, 0));
    w.step(30);
    for (Entity e : {same, changed}) setInput(w, e, 1);
    w.step(60);
    const double v0 = forwardSpeed(w, changed);
    EXPECT_GT(v0, 3);
    for (Entity e : {same, changed}) w.remove<WheeledVehicle>(e);
    w.step(1);
    EXPECT_TRUE(w.physics().hasBody(changed));
    EXPECT_FALSE(w.physics().hasVehicle(changed));
    WheeledVehicle noEngine  = testVehicle();
    noEngine.maxEngineTorque = 0;
    noEngine.forward         = 1;
    w.add<WheeledVehicle>(changed, noEngine);
    WheeledVehicle stock = testVehicle();
    stock.forward        = 1;
    w.add<WheeledVehicle>(same, stock);
    w.step(1);
    EXPECT_TRUE(w.physics().hasVehicle(changed));
    // The velocity survives the recreation
    EXPECT_GT(forwardSpeed(w, changed), 0.8 * v0);
    w.step(60);
    // (the changed car's restored wheel spin still pushes it a little)
    EXPECT_GT(forwardSpeed(w, same), forwardSpeed(w, changed) + 2);
}

// A frozen vehicle (not Simulated: beyond the simulation radius of a streaming world) keeps its constraint, disabled,
// and resumes with its velocity
TEST(Vehicle, DisabledWhileFrozen)
{
    WorldSetup s       = flatPhysicsSetup();
    s.config.streaming = true;
    for (SpaceTemplate& t : s.config.spaceTemplates)
    {
        t.fullRadius       = 128;
        t.simulationRadius = 64;
        t.prefetchMargin   = 0;
        t.unloadMargin     = 64;
    }
    World w(s);
    w.setStreamingSynchronous(true);
    const Entity player = w.createIn(0);
    w.get<Transform>(player).teleport(Vec3(100, 0, 100), Quat::Identity());
    w.add<Player>(player);
    const Entity car = spawnVehicle(w, Vec3(100, kVehicleDropHeight, 100));
    w.step(30);
    setInput(w, car, 1);
    w.step(30);
    ASSERT_TRUE(w.physics().vehicleEnabled(car));
    const double v0 = forwardSpeed(w, car);
    EXPECT_GT(v0, 1);
    // The player leaves: the car is frozen (static), its constraint disabled, its state kept
    w.get<Transform>(player).teleport(Vec3(300, 0, 100), Quat::Identity());
    w.step(2);
    EXPECT_FALSE(w.simulated(car));
    EXPECT_TRUE(w.physics().hasVehicle(car));
    EXPECT_FALSE(w.physics().vehicleEnabled(car));
    const Vec3 frozenAt      = positionOf(w, car);
    const int32_t frozenGear = w.read<WheeledVehicle>(car).gear;
    w.step(10);
    EXPECT_EQ(positionOf(w, car), frozenAt);
    EXPECT_EQ(w.read<WheeledVehicle>(car).gear, frozenGear);
    // Back: enabled, it drives on from its velocity
    w.get<Transform>(player).teleport(frozenAt, Quat::Identity());
    w.step(2);
    EXPECT_TRUE(w.physics().vehicleEnabled(car));
    EXPECT_GT(forwardSpeed(w, car), 0.8 * v0);
}

// Regression (review round 3): settings that Jolt asserts on (it aborts with SAIGA_ASSERTS) are data errors: no driven
// wheel and a steer angle above pi / 2 give no vehicle (one log line); an engine with maxRpm <= 4000 (below Jolt's
// automatic shift-up rpm) gets shift points inside its range and drives
TEST(Vehicle, JoltAssertsAreDataErrors)
{
    World w(flatPhysicsSetup());
    WheeledVehicle noDriven = testVehicle();
    for (VehicleWheel& wheel : noDriven.wheels) wheel.driven = false;
    WheeledVehicle wideSteer          = testVehicle();
    wideSteer.wheels[0].maxSteerAngle = 2.0;
    WheeledVehicle lowRpm             = testVehicle();
    lowRpm.minRpm                     = 800;
    lowRpm.maxRpm                     = 3000;
    const Entity a                    = spawnVehicle(w, kStart, noDriven);
    const Entity b                    = spawnVehicle(w, Vec3(120, kVehicleDropHeight, 100), wideSteer);
    const Entity c                    = spawnVehicle(w, Vec3(140, kVehicleDropHeight, 100), lowRpm);
    // CodeRabbit: a radius that is 0 as float (Jolt asserts on it)
    WheeledVehicle tinyWheel   = testVehicle();
    tinyWheel.wheels[1].radius = 1e-46;
    const Entity d             = spawnVehicle(w, Vec3(160, kVehicleDropHeight, 100), tinyWheel);
    // CodeRabbit: an rpm range whose shift points round onto maxRpm as float
    WheeledVehicle narrowRpm = testVehicle();
    narrowRpm.minRpm         = 6000;
    narrowRpm.maxRpm         = 6000.001;
    const Entity f           = spawnVehicle(w, Vec3(180, kVehicleDropHeight, 100), narrowRpm);
    std::string error;
    EXPECT_FALSE(validateWheeledVehicle(narrowRpm, error));
    EXPECT_TRUE(validateWheeledVehicle(testVehicle(), error)) << error;
    w.step(30);
    EXPECT_FALSE(w.physics().hasVehicle(a));
    EXPECT_FALSE(w.physics().hasVehicle(b));
    EXPECT_FALSE(w.physics().hasVehicle(d));
    EXPECT_FALSE(w.physics().hasVehicle(f));
    ASSERT_TRUE(w.physics().hasVehicle(c));
    setInput(w, c, 1);
    w.step(120);
    EXPECT_GT(forwardSpeed(w, c), 1.0);
}
