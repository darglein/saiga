/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The racing demo in a World: components, the vehicle and lap timer systems, Car and RaceDriver, scenarios.

#include "games/racing/RacingWorld.h"

#include "saiga/engine/components/RenderInstance.h"
#include "saiga/engine/physics/CollisionAssets.h"
#include "saiga/engine/physics/PhysicsWorld.h"
#include "saiga/engine/tools/ScenarioList.h"
#include "saiga/engine/tools/ScenarioWorld.h"
#include "saiga/vulkan/world/FoliageGenerator.h"
#include "saiga/vulkan/world/ForestRenderer.h"

#include "games/common/PrototypeSpace.h"
#include "games/common/RenderAssets.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>

namespace Saiga
{
namespace Game
{
using namespace Engine;

std::shared_ptr<const RacingContext> RacingContext::create(uint64_t seed)
{
    auto c         = std::make_shared<RacingContext>();
    const auto t0  = std::chrono::steady_clock::now();
    c->seed        = seed;
    c->baseSpacing = prototypeSpaceTemplate().baseSpacing;

    // A site on gentle land with few trees on the track (the prototype's trees cannot be removed): the trees of the
    // world prototype (tree seed 1) per 16 m cell
    Vulkan::PrototypeArea area;
    area.seed        = c->seed;
    area.baseSpacing = c->baseSpacing;
    const auto trees =
        Vulkan::ForestRenderer::placeTrees(area, kSiteTreeCount, 1, Vulkan::FoliageGenerator::treeSpecies(1));
    // (cells relative to the area's origin: the area at the space's centre, S36)
    const double cell = 16;
    const int cells   = int(area.size / cell) + 1;
    auto cellOf       = [&](double v, double origin) { return int(std::floor((v - origin) / cell)); };
    std::vector<int> perCell(size_t(cells) * cells, 0);
    for (auto& t : trees)
    {
        int cx = cellOf(t.posYaw(0), area.x0), cz = cellOf(t.posYaw(2), area.z0);
        if (cx >= 0 && cz >= 0 && cx < cells && cz < cells) perCell[size_t(cz) * cells + cx]++;
    }
    auto treePenalty = [&](const Vec3& p)
    {
        int cx = cellOf(p(0), area.x0), cz = cellOf(p(2), area.z0);
        return (cx >= 0 && cz >= 0 && cx < cells && cz < cells) ? 3.0 * perCell[size_t(cz) * cells + cx] : 0.0;
    };
    const RacingContext* ctx = c.get();
    GroundHeight ground      = [ctx](double x, double z) { return ctx->terrain(x, z); };
    const double radius      = 220;
    const uint32_t trackSeed = 7;
    const double sea         = double(Vulkan::kPrototypeSeaLevel) * kHeightUnit;
    const Vec3 site = Track::findSite(ground, area.x0, area.z0, area.size, radius, sea + 3, 12, trackSeed, treePenalty);
    c->track.width  = 12;
    c->track.build(Track::loop(site, radius, 12, trackSeed), 10);
    std::cout << "Racing: " << trees.size() << " trees and the track (" << c->track.length() << " m) in "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << " s" << std::endl;
    return c;
}

Vec3 RacingContext::trackOrigin() const
{
    // The track's start on the terrain, on the 1/1024 m grid (the asset's integer vertices are exact relative to it)
    const Vec3 p = track.position(0);
    auto grid    = [](double v) { return std::round(v * 1024.0) / 1024.0; };
    return Vec3(grid(p(0)), grid(terrain(p(0), p(2))), grid(p(2)));
}

namespace
{
// Phase Gameplay (host): the controls of every car's seat (a client's driver: the latest received; no live driver:
// neutral) as the input of its WheeledVehicle (the brake while the car still rolls forward, then reverse); the
// position before the step's physics for the lap timer
void vehicleSystem(World& w, double)
{
    w.view<const Transform, VehicleState, WheeledVehicle>().each(
        [&](Entity e, const Transform& t, VehicleState& s, WheeledVehicle& v)
        {
            const VehicleControls* driven = seatControls<VehicleControls>(w, e);
            const VehicleControls c       = driven ? *driven : VehicleControls();
            const double throttle         = clampd(c.throttle, -1, 1);
            const RigidBody* body         = w.tryRead<RigidBody>(e);
            const double speed            = body ? body->linearVelocity.dot(forwardOf(t.rotation())) : 0.0;
            v.forward                     = throttle;
            v.brake                       = 0;
            if (throttle < 0 && speed > 1.0)
            {
                v.forward = 0;
                v.brake   = -throttle;
            }
            v.right = clampd(c.steer, -1, 1);
            // Parked: without throttle at walking speed the hand brake holds the car (on a slope too)
            v.handBrake        = (throttle == 0 && std::abs(speed) < 1.0) ? 1.0 : 0.0;
            s.previousPosition = t.position();
        });
}

// Phase Physics, after the engine's physics system (host): the body's velocities and the wheels into VehicleState (the
// drivers and the clients' wheels read it), the time on the roof
void vehicleVisualSystem(World& w, double dt)
{
    w.view<const Transform, VehicleState, const WheeledVehicle, const RigidBody>().each(
        [&](Entity, const Transform& t, VehicleState& s, const WheeledVehicle& v, const RigidBody& body)
        {
            s.velocity        = body.linearVelocity;
            s.angularVelocity = body.angularVelocity;
            for (size_t i = 0; i < 4 && i < v.wheels.size(); ++i)
            {
                const VehicleWheel& wheel = v.wheels[i];
                s.wheelCenter[i]          = wheel.position - Vec3(0, wheel.suspensionLength, 0);
                s.wheelRadius             = wheel.radius;
                s.contact[i]              = wheel.contact;
                s.spin[i] += wheel.angularVelocity * dt;
            }
            // Jolt's steer angle is positive to the left
            if (!v.wheels.empty()) s.steerAngle = -v.wheels[0].steerAngle;
            // Stuck on the roof: the Car game object puts it back on the track after 2 s
            s.upsideDown = upOf(t.rotation())(1) < 0.3 ? s.upsideDown + dt : 0;
        });
}

// Phase Physics, after vehicleVisualSystem: the gates the cars crossed in this step
void lapTimerSystem(World& w, double dt)
{
    const Track& track = w.context<RacingContext>().track;
    w.view<const Transform, const VehicleState, LapState>().each(
        [&](Entity, const Transform& t, const VehicleState& s, LapState& lap)
        { lap.update(track, s.previousPosition, t.position(), dt); });
}

// Phase Gameplay on clients (--coop --demo): the demo's AI drives the owned drivers with DemoPilot from the replicated
// car (VehicleState and the newest snapshot pose); its progress restarts when the car was teleported (a respawn)
void racingDemoPilotSystem(World& w, double)
{
    const Track& track = w.context<RacingContext>().track;
    w.ownedBy<VehicleControls, DemoPilot, const Driver>(w.localPeer())
        .each(
            [&](Entity, VehicleControls& c, DemoPilot& pilot, const Driver& d)
            {
                if (pilot.suspended || !d.vehicle.valid() || !w.alive(d.vehicle) || !w.has<VehicleState>(d.vehicle))
                    return;
                if (w.read<Transform>(d.vehicle).wasTeleported()) pilot.progress = -1;
                DriverModel driver;
                driver.progress = pilot.progress;
                c               = driver.controls(carView(w, d.vehicle), track);
                pilot.progress  = driver.progress;
            });
}

// The track's collision mesh (WorldSetup::collisionAssets): Track::surfaceMesh quantized to 1/1024 m relative to the
// track origin, every triangle facing up; a static body at the origin in the racing space
void racingCollisionAssets(CollisionAssetList& list, const World& w)
{
    const RacingContext& ctx         = w.context<RacingContext>();
    const Vec3 origin                = ctx.trackOrigin();
    const Track::SurfaceMesh surface = ctx.track.surfaceMesh([&ctx](double x, double z) { return ctx.terrain(x, z); });
    CollisionPart part;
    part.kind = CollisionPart::Kind::TriangleMesh;
    auto q    = [&](const Vec3& p)
    {
        const Vec3 r = (p - origin) * 1024.0;
        return std::array<int32_t, 3>{int32_t(std::lround(r(0))), int32_t(std::lround(r(1))),
                                      int32_t(std::lround(r(2)))};
    };
    for (size_t t = 0; t + 2 < surface.vertices.size(); t += 3)
    {
        const Vec3 &a = surface.vertices[t], &b = surface.vertices[t + 1], &c = surface.vertices[t + 2];
        const bool up = (b - a).cross(c - a)(1) >= 0;
        for (const Vec3* v : {&a, up ? &b : &c, up ? &c : &b})
        {
            part.indices.push_back(uint32_t(part.vertices.size()));
            part.vertices.push_back(q(*v));
        }
    }
    CollisionMeshData data;
    data.parts.push_back(std::move(part));
    list.add(RacingContext::kTrackAsset, data);
    list.addStatic(0, RacingContext::kTrackAsset, origin, Quat::Identity());
}
}  // namespace

CarView carView(const World& w, Entity e)
{
    const Transform& t    = w.read<Transform>(e);
    const VehicleState& s = w.read<VehicleState>(e);
    CarView c;
    c.position    = t.position();
    c.orientation = t.rotation();
    c.velocity    = s.velocity;
    for (bool contact : s.contact) c.wheelsOnGround += contact ? 1 : 0;
    return c;
}

void CarBase::onSpawn()
{
    if (!has<VehicleState>()) add<VehicleState>();
    // The body is drawn by the engine (S19b; the wheels are the renderer's cosmetic instances)
    if (!has<RenderInstance>()) add<RenderInstance>(RenderInstance(kCarBodyMesh));
    if (!has<VehicleSeat>())
    {
        // Its own driver: an AI car, or a car spawned as the player
        add<VehicleSeat>(VehicleSeat{entity(), 0});
        add<Driver>(Driver{entity()});
        if (!has<VehicleControls>()) add<VehicleControls>();
    }
    if (!has<LapState>()) add<LapState>();
    write<LapState>().reset(world().context<RacingContext>().track);
    placeOnTrack(0);
}

void CarBase::placeOnTrack(double s)
{
    const RacingContext* ctx   = &world().context<RacingContext>();
    const VehicleParameters& p = world().data(read<VehicleState>().model);
    // The slot's place in the grid: 8 m behind per row, 3 m left or right of the center line
    const int slot = has<VehicleSeat>() ? std::max(0, read<VehicleSeat>().slot) : 0;
    if (slot > 0) s -= 8.0 * ((slot + 1) / 2);
    const Vec3 tangent = ctx->track.tangent(s);
    const Vec3 right(-tangent(2), 0, tangent(0));
    Vec3 position       = ctx->track.position(s) + right * (slot == 0 ? 0.0 : (slot % 2 ? 3.0 : -3.0));
    const Quat rotation = yawRotation(headingOf(tangent));
    // The wheels at most at full droop above the surface under them (the car drops onto its wheels; a wheel spawned
    // at its hard point on the sloped track threw the car over)
    position(1) = -1e300;
    for (const Vec3& mount : p.wheelMounts)
    {
        const Vec3 m = position + rotation * mount;
        position(1) =
            std::max(position(1), ctx->surface(m(0), m(2)) - mount(1) + p.suspensionMaxLength + p.wheelRadius + 0.02);
    }
    transformWrite().teleport(position, rotation);
    // The body anew from the parameters (a reload_data applies here), at rest; the WheeledVehicle remove + add
    // recreates the body with the settings (S28b P19)
    // (a Collider is immutable while its body exists: remove + add)
    if (has<Collider>()) remove<Collider>();
    add<Collider>(p.collider());
    if (has<RigidBody>())
        write<RigidBody>() = p.rigidBody();
    else
        add<RigidBody>(p.rigidBody());
    if (has<WheeledVehicle>()) remove<WheeledVehicle>();
    add<WheeledVehicle>(p.wheeledVehicle());
    VehicleState& state                            = write<VehicleState>();
    const Engine::DataRef<VehicleParameters> model = state.model;
    state                                          = VehicleState();
    state.model                                    = model;
    state.previousPosition                         = position;
    // The wheels at full droop below their mounts (the spawn geometry) until the first physics step writes them
    // (CodeRabbit: a frame before it drew them at the body origin)
    const Engine::WheeledVehicle& applied = read<Engine::WheeledVehicle>();
    for (size_t i = 0; i < 4 && i < applied.wheels.size(); ++i)
    {
        const Engine::VehicleWheel& wheel = applied.wheels[i];
        state.wheelCenter[i]              = wheel.position - Vec3(0, wheel.suspensionMaxLength, 0);
        state.wheelRadius                 = wheel.radius;
    }
    if (has<DriverState>()) write<DriverState>().progress = -1;
}

void CarBase::respawn()
{
    const Track& track = world().context<RacingContext>().track;
    const auto& gates  = track.checkpoints();
    const int next     = LapState::wrapCheckpoint(read<LapState>().nextCheckpoint, track);
    const int last     = (next - 1 + int(gates.size())) % int(gates.size());
    placeOnTrack(gates[last].s + 3);
}

void CarBase::update(double)
{
    // The action's player is the driver (the AI car and a car spawned as the player drive themselves)
    bool requested = false;
    for (const ActionEvent& a : world().events.read<ActionEvent>())
        if (drives(world(), a.player, entity()) && a.action == uint32_t(RacingAction::Respawn)) requested = true;
    if (requested || read<VehicleState>().upsideDown > 2.0) respawn();
}

void RaceDriver::onSpawn()
{
    if (!has<DriverState>()) add<DriverState>();
    CarBase::onSpawn();
}

void RaceDriver::update(double dt)
{
    CarBase::update(dt);
    DriverModel driver;
    driver.progress               = read<DriverState>().progress;
    write<VehicleControls>()      = driver.controls(carView(world(), entity()), world().context<RacingContext>().track);
    write<DriverState>().progress = driver.progress;
}

void racingPeerJoined(World& host, uint8_t peer, bool demo)
{
    const Driven d = spawnDriven<Car>(host, peer, peer);
    if (demo) host.add<DemoPilot>(d.driver);
}

WorldSetup racingWorldSetup(std::shared_ptr<const RacingContext> context)
{
    WorldSetup s;
    // The prototype's 32 km space (S20): its seed is the context's (the context evaluates the same surface)
    s.seed                  = context->seed;
    s.config.spaceTemplates = {prototypeSpaceTemplate(context->baseSpacing)};
    s.generators            = registerPrototypeGenerator;
    s.components            = [](Registry& r)
    {
        r.registerComponent<VehicleControls>(Replicate::OwnerAuthoritative);
        r.registerComponent<VehicleState>(Replicate::Host);
        r.registerComponent<LapState>(Replicate::Host);
        r.registerComponent<DriverState>(Replicate::Never);
        registerDrivingComponents(r);
    };
    s.systems = [](SystemList& l)
    {
        // S26c: declared systems (the access of their bodies and helpers: seatControls, carView)
        l.add(Phase::Gameplay, "racingDemoPilot", racingDemoPilotSystem, RunOn::Client,
              SystemAccess().view<VehicleControls, DemoPilot, const Driver>().reads<Transform, VehicleState>());
        l.add(Phase::Gameplay, "vehicle", vehicleSystem, RunOn::Host,
              SystemAccess()
                  .view<const Transform, VehicleState, WheeledVehicle>()
                  .reads<RigidBody, VehicleSeat, VehicleControls>());
        // S28b: after the engine's physics system (the pose and the wheels of this step)
        l.add(Phase::Physics, "vehicleVisual", vehicleVisualSystem, RunOn::Host,
              SystemAccess().view<const Transform, VehicleState, const WheeledVehicle, const RigidBody>());
        l.add(Phase::Physics, "lapTimer", lapTimerSystem, RunOn::Host,
              SystemAccess().view<const Transform, const VehicleState, LapState>());
        l.add(Phase::Gameplay, "driverPose", driverPoseSystem, RunOn::Both, driverPoseAccess());
    };
    s.classes = [](ClassList& c)
    {
        c.add<Car>();
        c.add<RaceDriver>();
    };
    s.actions      = [](ActionList& a) { a.add(uint32_t(RacingAction::Respawn), "respawn"); };
    s.dataTypes    = [](DataTypeList& d) { d.add<VehicleParameters>(); };
    s.renderAssets = [](World& w)
    {
        const Vulkan::MaterialId flat = w.registerMaterial("racing/flat", demoMaterial());
        registerDemoMesh(w, kCarBodyMesh, []() { return MeshBuilder::carBody(Vec3(0.85, 0.15, 0.12)); }, flat);
        // One wheel mesh per radius of the vehicle models (no non-uniform scale on instances)
        for (const std::string& model : w.dataNames<VehicleParameters>())
            wheelMesh(w, w.data<VehicleParameters>(model).wheelRadius);
    };
    s.collisionAssets = racingCollisionAssets;
    s.setContext(std::move(context));
    return s;
}

std::string wheelMeshName(double radius)
{
    char name[64];
    std::snprintf(name, sizeof(name), "racing/wheel/r%.4f", radius);
    return name;
}

Vulkan::MeshId wheelMesh(World& w, double radius)
{
    const std::string name = wheelMeshName(radius);
    if (const Vulkan::MeshId id = w.findMesh(name)) return id;
    return registerDemoMesh(
        w, name, [radius]() { return MeshBuilder::wheel(radius, 0.28); }, w.findMaterial("racing/flat"));
}

// ---- scenarios -----------------------------------------------------------------------------------------------------

void racingScenarios(ScenarioList& list)
{
    // S16b: a driver of the default peer (a client's in the host + client variants), the controls written on its owner;
    // a progress window instead of a fixed 3 s (the controls arrive up to 8 steps late)
    list.add(
        "accelerates_on_track",
        [](ScenarioWorld& w)
        {
            const Driven d   = spawnDriven<Car>(w.world(), w.defaultPeer(), 0);
            const Entity car = d.vehicle;
            w.edit(d.driver, [](World& owner, Entity e) { owner.get<VehicleControls>(e) = VehicleControls{1.0, 0.0}; });
            w.trace<VehicleState>(car);
            const Track& track = w.world().context<RacingContext>().track;
            w.check(w.stepUntil([&] { return track.closest(w.world().read<Transform>(car).position()) > 25; }, 60 * 6),
                    "reaches 25 m along the track");
            const CarView v = carView(w.world(), car);
            // Straight ahead from the start line (the track curves away after a few seconds)
            const double progress = track.closest(v.position);
            w.check(v.forwardSpeed() > 12, "accelerates: " + std::to_string(v.forwardSpeed()) + " m/s");
            w.check(progress > 15 && progress < 40, "along the track: " + std::to_string(progress) + " m");
            w.check(v.wheelsOnGround == 4, "all wheels on the ground");
            // The track of the default world, independent of SAIGA_WORLD_TREES (the renderer's tree count)
            w.check(std::abs(track.length() - 1479.23) < 0.01,
                    "the default track: " + std::to_string(track.length()) + " m");
        });
    // S28b: the car stands on the track's collision mesh (the asphalt, lifted above the terrain) on its four wheels, at
    // rest at its resting height
    list.add("stands_on_track",
             [](ScenarioWorld& w)
             {
                 const Driven d   = spawnDriven<Car>(w.world(), w.defaultPeer(), 0);
                 const Entity car = d.vehicle;
                 w.trace<VehicleState>(car);
                 w.step(90);
                 const CarView v          = carView(w.world(), car);
                 const RacingContext& ctx = w.world().context<RacingContext>();
                 w.check(v.wheelsOnGround == 4, "on its four wheels: " + std::to_string(v.wheelsOnGround));
                 w.check(v.velocity.norm() < 0.05, "at rest: " + std::to_string(v.velocity.norm()) + " m/s");
                 const double above = v.position(1) - ctx.surface(v.position(0), v.position(2));
                 const double rest  = w.world().data(w.world().read<VehicleState>(car).model).restingHeight();
                 w.check(std::abs(above - rest) < 0.15,
                         "at its resting height above the asphalt: " + std::to_string(above) + " m");
                 // Below the car body the track (a setup static), not the terrain
                 RayHit hit;
                 const bool found =
                     w.world().physics().raycast(0, v.position - Vec3(0, 0.4, 0), v.position - Vec3(0, 3, 0), hit);
                 w.check(found && hit.kind == HitKind::SetupStatic, "the track's collision mesh is below the car");
             });
    // Regression: a nextCheckpoint set from outside (set_component) indexed the gates out of range (an abort, or
    // undefined behavior for a negative value); it wraps around. S16b: the car spawned as the host's player is its own
    // driver (onSpawn adds the links); the LapState edit is on the host (Host component)
    list.add("checkpoint_out_of_range",
             [](ScenarioWorld& w)
             {
                 const Entity car = w.spawnPlayer<Car>(Vec3::Zero(), 0);
                 for (int bad : {100000000, -5})
                 {
                     w.world().get<LapState>(car).nextCheckpoint = bad;
                     w.input(car, uint32_t(RacingAction::Respawn));
                     w.step(3);
                     const int n = w.world().read<LapState>(car).nextCheckpoint;
                     w.check(n >= 0 && n < 10, "in range after " + std::to_string(bad) + ": " + std::to_string(n));
                 }
             });
    // The AI's first lap takes 61.08 s (S28b: on Jolt's vehicle constraint, re-recorded; the save/load variant, which
    // continues equivalently but not bit-identically (§11), 60.98 s; S28a and before: 61.57 s on the transitional
    // vehicle model, S13b: 62.07 s)
    list.add("ai_completes_a_lap",
             [](ScenarioWorld& w)
             {
                 const Entity car = w.spawn<RaceDriver>(Vec3::Zero());
                 w.trace<LapState>(car);
                 w.check(w.stepUntil([&] { return w.world().read<LapState>(car).laps >= 1; }, 60 * 90),
                         "completes a lap");
                 const double t = w.world().read<LapState>(car).lastLapTime;
                 w.check(std::abs(t - 61.08) < 0.5, "in 61.08 s: " + std::to_string(t));
             });
}

}  // namespace Game
}  // namespace Saiga
