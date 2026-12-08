/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "saiga/engine/data/DataRef.h"
#include "saiga/engine/gameplay/GameObject.h"
#include "saiga/vulkan/world/PrototypeTerrain.h"

#include "games/common/Driving.h"
#include "games/common/GameEngine.h"
#include "games/racing/DriverModel.h"
#include "games/racing/LapState.h"
#include "games/racing/Track.h"
#include "games/racing/VehicleParameters.h"

#include <memory>

namespace Saiga
{
namespace Engine
{
class ScenarioList;
}
namespace Game
{
/**
 * The simulation of the racing tech demo (docs/engine_design.md §18.4, S13b) in a World: the car is a body on Jolt's
 * vehicle constraint (S28b: Collider, RigidBody, WheeledVehicle from VehicleParameters) driving on the track's
 * collision mesh (a setup static) and the terrain's height field; its state in components (VehicleState, LapState, its
 * pose in Transform), the controls, the visual copy and the lap timing as systems (vehicleSystem in phase 4,
 * vehicleVisualSystem and lapTimerSystem in phase 5 after the physics), the decisions as game objects (Car: back to the
 * track when stuck on the roof or on the respawn action; RaceDriver: the demo's AI). The terrain and the track are the
 * context. S16b: the cars are host-owned; a player is a driver entity (VehicleControls, Driver) that the car's
 * VehicleSeat names (games/common/Driving.h); the AI car is its own driver. Replication: VehicleControls
 * OwnerAuthoritative (the driver's owner), VehicleState and LapState Host, DriverState Never (the AI on the host).
 */

struct RacingContext
{
    // The trees the track's site search avoids: a constant, so the site (and the scenarios' numbers) does not depend on
    // the renderer's tree count (SAIGA_WORLD_TREES); the default world's trees, WorldParameters::seed 1
    static constexpr int kSiteTreeCount = 200000;
    // The prototype's space (S20, games/common/PrototypeSpace.h): its seed (WorldSetup::seed) and base spacing; the
    // context is World-independent (shared by the co-op worlds and the renderer), so it evaluates the pure
    // prototypeSurfaceHeight, equal to World::terrainHeight bit for bit
    uint64_t seed   = 1;
    int baseSpacing = 1;
    Track track;
    double terrain(double x, double z) const { return Vulkan::prototypeSurfaceHeight(seed, baseSpacing, x, z); }
    // The drivable surface: the lifted asphalt on the track (Track::surfaceOffset), the terrain elsewhere
    double surface(double x, double z) const
    {
        double hint = -1;
        return terrain(x, z) + track.surfaceOffset(Vec3(x, 0, z), hint);
    }
    // The track's collision asset "racing/track" (from Track::surfaceMesh, vertices in 1/1024 m relative to
    // trackOrigin) and its placement (a setup static, S28a P15)
    static constexpr const char* kTrackAsset = "racing/track";
    Vec3 trackOrigin() const;
    // Places the trees and the track (on gentle land with few trees in the prototype's 8 km area; the time is printed)
    static std::shared_ptr<const RacingContext> create(uint64_t seed = 1);
};

// The car's state besides its pose and its body (R-STATE-1; S28b: the engine's RigidBody and WheeledVehicle hold the
// physics, Replicate::Never): what the drivers and the clients' renderers read, copied from the body and the wheels
// after the physics step by vehicleVisualSystem (host; Replicate::Host)
struct VehicleState
{
    static constexpr const char* name       = "VehicleState";
    static constexpr Engine::ComponentId id = Engine::ComponentId(RacingComponent::VehicleState);
    static constexpr uint32_t version       = 2;  // S28b: on Jolt (v1: the transitional model's state)
    Engine::DataRef<VehicleParameters> model{"default"};
    Vec3 velocity        = Vec3::Zero();
    Vec3 angularVelocity = Vec3::Zero();
    // The wheels as applied to the physics (CodeRabbit: a reload_data without a respawn changes the model, not the
    // car's WheeledVehicle, so the drawn wheels follow these, not the model): their centres in the car's frame (the
    // mount at the suspension's length below it) and their radius
    std::array<Vec3, 4> wheelCenter = {Vec3::Zero(), Vec3::Zero(), Vec3::Zero(), Vec3::Zero()};
    double wheelRadius              = 0;
    std::array<bool, 4> contact     = {};
    std::array<double, 4> spin      = {};            // the wheels' accumulated rotation (rad, rolling forward positive)
    double steerAngle               = 0;             // the front wheels' steering (rad, positive: right)
    double upsideDown               = 0;             // seconds on the roof
    Vec3 previousPosition           = Vec3::Zero();  // before the step's physics (the lap timer's gate crossing)

    template <class V>
    void visit(V& v)
    {
        v("model", model);
        v("velocity", velocity);
        v("angularVelocity", angularVelocity);
        v("wheelCenter", wheelCenter);
        v("wheelRadius", wheelRadius);
        v("contact", contact);
        v("spin", spin);
        v("steerAngle", steerAngle);
        v("upsideDown", upsideDown);
        v("previousPosition", previousPosition);
    }
};

// What the AI driver and the GUI read of a car (its pose and VehicleState: available on clients too)
struct CarView
{
    Vec3 position      = Vec3::Zero();
    Quat orientation   = Quat::Identity();
    Vec3 velocity      = Vec3::Zero();
    int wheelsOnGround = 0;
    Vec3 forward() const { return forwardOf(orientation); }
    double forwardSpeed() const { return velocity.dot(forward()); }
};
CarView carView(const World& w, Entity e);

// The AI driver's progress on the track
struct DriverState
{
    static constexpr const char* name       = "DriverState";
    static constexpr Engine::ComponentId id = Engine::ComponentId(RacingComponent::DriverState);
    static constexpr uint32_t version       = 1;
    double progress                         = -1;
    template <class V>
    void visit(V& v)
    {
        v("progress", progress);
    }
};

enum class RacingClass : uint16_t
{
    Car = Engine::kFirstGameClass,
    RaceDriver,
};
enum class RacingAction : uint32_t
{
    Respawn = 1,
};

class CarBase : public Engine::GameObject
{
   public:
    // The control component of its driver (spawnDriven)
    using Controls = VehicleControls;
    // Without an initial VehicleSeat (an AI car, a car spawned as the player) the car is its own driver
    void onSpawn() override;
    void update(double dt) override;
    const Engine::TickPolicy* tickPolicy() const override { return everyStepTickPolicy(); }
    // Back on the track at the last checkpoint
    void respawn();

   protected:
    // Standing at arc length s of the track, heading along it (offset by the slot of VehicleSeat: a grid behind the
    // line, alternating sides), at rest; the body's components made anew from the vehicle parameters
    void placeOnTrack(double s);
};

// The player's car (VehicleControls from the input map)
class Car final : public CarBase
{
   public:
    static constexpr Engine::ClassId id = Engine::ClassId(RacingClass::Car);
    static constexpr const char* name   = "Car";
};

// The car body's mesh (RenderInstance of every car) and the wheel mesh of a radius (WorldSetup::renderAssets)
constexpr const char* kCarBodyMesh = "racing/car_body";
std::string wheelMeshName(double radius);
// The wheel mesh of a radius, registered on first use (between steps: a radius changed by reload_data after
// renderAssets ran)
Vulkan::MeshId wheelMesh(World& w, double radius);

// The demo's car: the AI driver races (writes VehicleControls)
class RaceDriver final : public CarBase
{
   public:
    static constexpr Engine::ClassId id = Engine::ClassId(RacingClass::RaceDriver);
    static constexpr const char* name   = "RaceDriver";
    void onSpawn() override;
    void update(double dt) override;
};

Engine::WorldSetup racingWorldSetup(std::shared_ptr<const RacingContext> context);
void racingScenarios(Engine::ScenarioList& list);
// --coop's join policy: a car for the joined peer (slot = peer), driven by the demo's AI on the owner with demo
void racingPeerJoined(World& host, uint8_t peer, bool demo);

}  // namespace Game
}  // namespace Saiga
