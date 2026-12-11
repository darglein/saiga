/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The character scenarios (docs/engine_design.md §11, §17.2; S29a): every variant (plain, repeat with varying threads
// and both schedules, save/load without strict continuation: Jolt's contacts and ground velocity start fresh after a
// load, C7, C11; host + client with delay and asynchronous clients: the players are owned by the client and move
// there). Each at most 240 steps. Players are spawnCharacterPlayer's (Player, PlayerInput, CharacterIntent and the
// character components); NPCs are host-owned characters. Setups: a 2 m hook terrain of 16 chunks (periodic4096Hook),
// a flat 2 m terrain (the chunk-border walk), the flat character setup with its test statics (stairs, block, ramps)
// and an enclosed second space, a streaming hook world.

#include "saiga/engine/components/RenderPose.h"
#include "saiga/engine/components/SpaceLink.h"
#include "saiga/engine/physics/PhysicsWorld.h"
#include "saiga/engine/tools/ScenarioList.h"
#include "saiga/engine/tools/ScenarioRunner.h"
#include "saiga/engine/tools/ScenarioWorld.h"
#include "saiga/engine/world/World.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "character_test_setup.h"
#include "terrain_test_hooks.h"

using namespace Saiga;
using namespace Saiga::Engine;
using namespace PhysicsTest;
using namespace CharacterTest;
using namespace TerrainTestHooks;

namespace
{
enum class CharacterScenarioComponent : uint8_t
{
    Wander = uint8_t(PhysicsTestComponent::Count),
    Platform,
    Count
};

// A wandering NPC's state (saved, host only): its target and the time to the next one
struct Wander
{
    static constexpr const char* name = "Wander";
    static constexpr ComponentId id   = ComponentId(CharacterScenarioComponent::Wander);
    static constexpr uint32_t version = 1;
    Vec3 home                         = Vec3::Zero();
    Vec3 target                       = Vec3::Zero();
    double timer                      = 0;
    template <class V>
    void visit(V& v)
    {
        v("home", home);
        v("target", target);
        v("timer", timer);
    }
};

// Host: every 4 s a new seeded target within 40 m of home (world.random()); the NPC walks towards it at 2 m/s
void wanderSystem(World& w, double dt)
{
    w.view<const Transform, Wander, CharacterIntent>().each(
        [&](Entity, const Transform& t, Wander& wander, CharacterIntent& intent)
        {
            wander.timer -= dt;
            if (wander.timer <= 0)
            {
                const double a = w.random().uniform(0.0, 6.283185307179586);
                const double r = w.random().uniform(0.0, 40.0);
                wander.target  = wander.home + Vec3(r * std::cos(a), 0, r * std::sin(a));
                wander.timer   = 4;
            }
            Vec3 d                 = wander.target - t.position();
            d.y()                  = 0;
            const double len       = d.norm();
            intent.desiredVelocity = len > 0.2 ? Vec3(d / len * 2.0) : Vec3::Zero();
        });
}

// S29b: a host kinematic platform (saved, host only) swinging along x around origin (2 m, a 4 s period) while active
struct Platform
{
    static constexpr const char* name = "Platform";
    static constexpr ComponentId id   = ComponentId(CharacterScenarioComponent::Platform);
    static constexpr uint32_t version = 1;
    Vec3 origin                       = Vec3::Zero();
    double time                       = 0;
    bool active                       = false;
    template <class V>
    void visit(V& v)
    {
        v("origin", origin);
        v("time", time);
        v("active", active);
    }
};

void platformSystem(World& w, double dt)
{
    w.view<Transform, Platform>().each(
        [&](Entity, Transform& t, Platform& p)
        {
            if (!p.active) return;
            p.time += dt;
            t.setPosition(p.origin + Vec3(2 * std::sin(6.283185307179586 * p.time / 4), 0, 0));
        });
}

void registerComponents(Registry& r)
{
    registerPhysicsTestComponents(r);
    r.registerComponent<Wander>(Replicate::Never);
    r.registerComponent<Platform>(Replicate::Never);
}
void registerSystems(SystemList& s)
{
    registerPhysicsTestSystems(s);
    s.add(Phase::Gameplay, "wander", wanderSystem, RunOn::Host);
    s.add(Phase::Gameplay, "platform", platformSystem, RunOn::Host);
}

WorldSetup flatSetup()
{
    WorldSetup s = characterSetup();
    s.config.spaceTemplates.push_back(SpaceTemplate::enclosed("cellar"));
    s.components = registerComponents;
    s.systems    = registerSystems;
    return s;
}

WorldSetup hookSetup(TerrainHeightHook hook)
{
    WorldSetup s = flatSetup();
    s.config.spaceTemplates.clear();
    s.config.spaceTemplates.push_back(testSpaceTemplate(16, 2, hook));
    s.generators      = registerTestHookGenerators;
    s.collisionAssets = nullptr;
    return s;
}

WorldSetup streamingSetup()
{
    WorldSetup s       = hookSetup(periodic4096Hook);
    s.config.streaming = true;
    for (SpaceTemplate& t : s.config.spaceTemplates)
    {
        t.fullRadius       = 128;
        t.simulationRadius = 64;
        t.prefetchMargin   = 0;
        t.unloadMargin     = 64;
    }
    return s;
}

WorldSetup scenarioSetup(const std::string& name)
{
    if (name == "character_crosses_chunk_border") return hookSetup(flatHook);
    if (name == "character_waits_for_colliders") return streamingSetup();
    if (name == "character_walks_and_stops" || name == "character_falls_and_lands") return hookSetup(periodic4096Hook);
    return flatSetup();
}

// The world that moves e: its owner's (the client in the host + client variants once the entity arrived there; the
// host's copy of a client-owned character is the owner's pose extrapolated up to 6 steps, §13.4) and its handle there
World& ownerWorld(ScenarioWorld& w, Entity& e)
{
    const uint8_t owner = w.world().alive(e) ? w.world().ownerOf(e) : 0;
    if (!w.networked() || owner == 0) return w.world();
    const Entity c = w.onClient(owner, e);
    if (!c.valid()) return w.world();
    e = c;
    return w.client(owner);
}
const Vec3& pos(ScenarioWorld& w, Entity e)
{
    World& o = ownerWorld(w, e);
    return o.read<Transform>(e).position();
}
const CharacterBody& body(ScenarioWorld& w, Entity e)
{
    World& o = ownerWorld(w, e);
    return o.read<CharacterBody>(e);
}
SpaceId spaceOf(ScenarioWorld& w, Entity e)
{
    World& o = ownerWorld(w, e);
    return o.read<Transform>(e).space();
}
std::string str(double v)
{
    return std::to_string(v);
}

// The position of e as the owner of observer sees it: the owner's Transform for its own entities, the RenderPose (the
// proxy's pose, C13) of a remote entity on a client
Vec3 seenBy(ScenarioWorld& w, Entity observer, Entity e)
{
    const uint8_t owner = w.world().alive(observer) ? w.world().ownerOf(observer) : 0;
    if (!w.networked() || owner == 0 || w.world().ownerOf(e) == owner) return pos(w, e);
    const Entity c = w.onClient(owner, e);
    if (!c.valid()) return pos(w, e);
    World& client = w.client(owner);
    if (const RenderPose* r = client.tryRead<RenderPose>(c)) return r->position;
    return client.read<Transform>(c).position();
}

// On the owner: a jump in the next step
void jump(ScenarioWorld& w, Entity player, double speed)
{
    w.edit(player, [speed](World& world, Entity e) { world.get<CharacterIntent>(e).jumpSpeed = speed; });
}

void registerCharacterScenarios(ScenarioList& list)
{
    // Every scenario ends with no Jolt capacity overflow
    struct Adder
    {
        ScenarioList& list;
        void add(const char* name, ScenarioFn fn)
        {
            list.add(name,
                     [fn](ScenarioWorld& w)
                     {
                         fn(w);
                         w.check(w.world().physics().stats().overflows == 0, "no Jolt capacity overflow");
                     });
        }
    } s{list};
    // A player walks 1 s over the hook terrain (5 m/s) and stops where its input stops (no slide)
    s.add("character_walks_and_stops",
          [](ScenarioWorld& w)
          {
              const double x = 1500, z = 1500;
              const Entity p = spawnCharacterPlayer(w, Vec3(x, w.terrainHeight(x, z) + 0.05, z));
              w.step(20);
              const Vec3 start = pos(w, p);
              w.move(p, Vec3(1, 0, 0));
              w.step(60);
              w.move(p, Vec3::Zero());
              w.step(1);
              const Vec3 stopped = pos(w, p);
              w.step(60);
              const Vec3 end = pos(w, p);
              w.check(end.x() - start.x() > 4.5 && end.x() - start.x() < 5.3,
                      "walked about 5 m (" + str(end.x() - start.x()) + ")");
              // 1 mm (review: 5 cm hid the creep of an idle character down the terrain's slope)
              w.check((end - stopped).norm() < 0.001,
                      "stopped where the input stopped (" + str((end - stopped).norm()) + " m after it)");
              w.check(body(w, p).ground == GroundState::OnGround, "on the ground");
              const double h = w.terrainHeight(end.x(), end.z());
              w.check(end.y() > h - 0.05 && end.y() < h + 0.3,
                      "on the terrain (y " + str(end.y()) + ", terrain " + str(h) + ")");
          });
    // A player dropped 5 m above the hook terrain falls and lands on it
    s.add("character_falls_and_lands",
          [](ScenarioWorld& w)
          {
              const double x = 1200, z = 1700;
              const Entity p = spawnCharacterPlayer(w, Vec3(x, w.terrainHeight(x, z) + 5, z));
              w.step(3);
              w.check(body(w, p).ground == GroundState::InAir, "in the air");
              w.step(120);
              const Vec3 e   = pos(w, p);
              const double h = w.terrainHeight(e.x(), e.z());
              w.check(body(w, p).ground == GroundState::OnGround, "landed");
              w.check(e.y() > h - 0.05 && e.y() < h + 0.3,
                      "on the terrain (y " + str(e.y()) + ", terrain " + str(h) + ")");
              w.check(std::abs(e.x() - x) < 0.3 && std::abs(e.z() - z) < 0.3, "where it was dropped");
          });
    // A player walks up the test staircase (four 0.3 m steps) onto its landing
    s.add("character_climbs_stairs",
          [](ScenarioWorld& w)
          {
              const Entity p = spawnCharacterPlayer(w, Vec3(kObstacleX - 1, 0, kStairsZ));
              w.step(10);
              w.move(p, Vec3(0.5, 0, 0));  // 2.5 m/s
              w.step(90);
              w.move(p, Vec3::Zero());
              w.step(30);
              const Vec3 e = pos(w, p);
              w.check(std::abs(e.y() - kStepRise * kSteps) < 0.05, "on the landing (y " + str(e.y()) + ")");
              w.check(e.x() > kObstacleX + kStepRun * kSteps, "past the last step (x " + str(e.x()) + ")");
              w.check(body(w, p).ground == GroundState::OnGround, "on the ground");
          });
    // A player dropped onto the 60-degree ramp slides off it onto the floor (never OnGround on the ramp)
    s.add("character_slides_on_steep_ramp",
          [](ScenarioWorld& w)
          {
              const double rx = kObstacleX + 1.5;
              const Entity p  = spawnCharacterPlayer(
                  w, Vec3(rx, (rx - kObstacleX) * std::tan(3.14159265358979323846 / 3) + 0.1, kRamp60Z));
              int onRamp = 0;
              w.addStepListener(
                  [&]()
                  {
                      if (body(w, p).ground == GroundState::OnGround && pos(w, p).x() > kObstacleX + 0.2) onRamp++;
                  });
              w.step(120);
              const Vec3 e = pos(w, p);
              w.check(onRamp == 0, str(onRamp) + " steps on walkable ground on the ramp");
              w.check(e.x() < kObstacleX + 0.1 && std::abs(e.y()) < 0.05,
                      "slid onto the floor (x " + str(e.x()) + ", y " + str(e.y()) + ")");
              w.check(body(w, p).ground == GroundState::OnGround, "on the floor");
          });
    // A player runs at the 0.6 m block (too high to step up) and jumps onto it
    s.add("character_jumps_onto_ledge",
          [](ScenarioWorld& w)
          {
              const Entity p = spawnCharacterPlayer(w, Vec3(kObstacleX - 2, 0, kBlockZ));
              w.step(10);
              w.move(p, Vec3(0.4, 0, 0));  // 2 m/s
              w.step(30);
              jump(w, p, 5);
              w.step(40);
              w.move(p, Vec3::Zero());
              w.step(40);
              const Vec3 e = pos(w, p);
              w.check(std::abs(e.y() - 0.6) < 0.05, "on the block (y " + str(e.y()) + ")");
              w.check(e.x() > kObstacleX && e.x() < kObstacleX + 2, "on its top (x " + str(e.x()) + ")");
              w.check(body(w, p).ground == GroundState::OnGround, "on the ground");
          });
    // Risk 3: a player walking over the border of two height-field chunks (flat 2 m terrain) does not snag: its
    // velocity over the border stays within 10 % of the walk speed and it never bumps up
    s.add("character_crosses_chunk_border",
          [](ScenarioWorld& w)
          {
              const Entity p = spawnCharacterPlayer(w, Vec3(2040, 0, 2000));
              w.step(10);
              w.move(p, Vec3(1, 0, 0));  // 5 m/s across x = 2048
              // The owner's velocity (the moved distance per host step varies with asynchronous clients)
              double slowest = 1e9, highest = 0;
              w.addStepListener(
                  [&]()
                  {
                      const Vec3 q = pos(w, p);
                      if (q.x() > 2044 && q.x() < 2052) slowest = std::min(slowest, body(w, p).velocity.x());
                      if (q.x() > 2044) highest = std::max(highest, q.y());
                  });
              w.step(150);
              w.check(pos(w, p).x() > 2052, "crossed the border (x " + str(pos(w, p).x()) + ")");
              w.check(slowest > 4.5, "slowest speed over the border " + str(slowest) + " m/s");
              w.check(highest < 0.02, "no bump (highest y " + str(highest) + ")");
          });
    // A horizontal ownerImpulse knocks a host NPC back (externalVelocity, decaying); it comes to rest on the floor
    s.add("npc_knocked_back",
          [](ScenarioWorld& w)
          {
              const Entity npc = spawnCharacter(w.world(), Vec3(100, 0, 100));
              w.step(10);
              w.world().ownerImpulse(npc, Vec3(70 * 6, 0, 0));
              w.step(120);
              const Vec3 e = pos(w, npc);
              // 6 m/s decaying at 4 /s: about 1.5 m
              w.check(e.x() > 101.2 && e.x() < 101.7, "knocked back (x " + str(e.x()) + ")");
              w.check(std::abs(body(w, npc).externalVelocity.x()) < 0.01, "the knockback decayed");
              w.check(body(w, npc).ground == GroundState::OnGround, "on the floor");
          });
    // Streaming (synchronous, as every scenario world): a player teleported into a new area waits for its chunk
    // colliders, never falls below the terrain and never moves on a chunk without colliders
    s.add("character_waits_for_colliders",
          [](ScenarioWorld& w)
          {
              const Entity p = spawnCharacterPlayer(w, Vec3(1000, w.terrainHeight(1000, 1000) + 0.1, 1000));
              int below = 0, movedNotReady = 0;
              Vec3 last = pos(w, p);
              w.addStepListener(
                  [&]()
                  {
                      const Vec3 q = pos(w, p);
                      if (q.y() < w.terrainHeight(q.x(), q.z()) - 0.05) below++;
                      Entity o           = p;
                      const World& owner = ownerWorld(w, o);
                      if ((q - last).norm() > 1e-9 && !owner.physics().collisionReady(0, q.x(), q.z())) movedNotReady++;
                      last = q;
                  });
              w.step(30);
              w.move(p, Vec3(1, 0, 0));
              w.step(30);
              w.world().ownerTeleport(p, Vec3(3000, w.terrainHeight(3000, 3000) + 0.5, 3000), Quat::Identity());
              last = pos(w, p);
              w.step(90);
              w.check(below == 0, str(below) + " steps below the terrain");
              w.check(movedNotReady == 0, str(movedNotReady) + " steps moved without colliders");
              w.check(pos(w, p).x() > 3002, "walks on in the new area (x " + str(pos(w, p).x()) + ")");
          });
    // A player enters the enclosed test space through a link, lands on its floor, and returns
    s.add("character_uses_space_link",
          [](ScenarioWorld& w)
          {
              const Entity in   = w.world().createIn(0);
              const Entity back = w.world().createIn(1);
              SpaceLink l;
              l.target  = 1;
              l.arrival = Vec3(640, 1, 640);
              w.world().add<SpaceLink>(in, l);
              l.target  = 0;
              l.arrival = Vec3(110, 1, 110);
              w.world().add<SpaceLink>(back, l);
              const Entity p = spawnCharacterPlayer(w, Vec3(100, 0, 100));
              w.step(10);
              w.world().requestTransition(p, in);
              w.step(60);
              w.check(spaceOf(w, p) == 1, "in the cellar");
              w.check(std::abs(pos(w, p).y()) < 0.05 && body(w, p).ground == GroundState::OnGround,
                      "on the cellar's floor (y " + str(pos(w, p).y()) + ")");
              w.move(p, Vec3(0, 0, 1));
              w.step(30);
              w.check(pos(w, p).z() > 641, "walks in the cellar (z " + str(pos(w, p).z()) + ")");
              w.move(p, Vec3::Zero());
              w.world().requestTransition(p, back);
              w.step(60);
              w.check(spaceOf(w, p) == 0, "back in space 0");
              w.check(std::abs(pos(w, p).x() - 110) < 0.1 && std::abs(pos(w, p).y()) < 0.05,
                      "at the link's arrival on the floor");
          });
    // A host NPC wanders (a seeded target every 4 s within 40 m): it walks, stays on the floor within its range
    s.add("npc_wanders",
          [](ScenarioWorld& w)
          {
              const Entity npc = spawnCharacter(w.world(), Vec3(100, 0, 100));
              Wander wander;
              wander.home = Vec3(100, 0, 100);
              w.world().add<Wander>(npc, wander);
              double travelled = 0;
              Vec3 last        = pos(w, npc);
              w.addStepListener(
                  [&]()
                  {
                      travelled += (pos(w, npc) - last).norm();
                      last = pos(w, npc);
                  });
              w.step(240);
              w.check(travelled > 5, "walked " + str(travelled) + " m");
              w.check((pos(w, npc) - Vec3(100, 0, 100)).norm() < 45, "within its range");
              w.check(std::abs(pos(w, npc).y()) < 0.05, "on the floor");
          });

    // ---- S29b: proxies and pushing (in the network variants the player's character runs on the client: it meets the
    // host's bodies and NPCs as proxies, C13, and pushes boxes through PushImpulse, C14)

    // The player walks a 10 kg host box at least 1 m; in the network variants through PushImpulse (applied, none
    // rejected); the box is never faster than the character + 1 m/s (C14's double push: impulses and the host's
    // kinematic body of the client's character). 10 kg: a client's push is one clamped impulse per step (maxStrength
    // 100 N), below the floor friction of 20 kg (98 N); Jolt's own pushes of a host character apply it per contact
    // solve. Measured: 3.5 m, at most 2.4 m/s (single world); 2.4-3.4 m, at most 2.53 m/s (with a client)
    s.add("client_pushes_box",
          [](ScenarioWorld& w)
          {
              const Entity p   = spawnCharacterPlayer(w, Vec3(100, 0, 100));
              const Entity box = spawnBox(w.world(), Vec3(102, 0.5, 100), Vec3(0.5, 0.5, 0.5), MotionType::Dynamic, 10);
              w.step(10);
              w.move(p, Vec3(0.5, 0, 0));  // 2.5 m/s
              double fastest = 0;
              w.addStepListener([&]()
                                { fastest = std::max(fastest, w.world().read<RigidBody>(box).linearVelocity.norm()); });
              w.step(120);
              const double moved = pos(w, box).x() - 102;
              w.check(moved > 1, "the box moved " + str(moved) + " m");
              w.check(fastest < 2.5 + 1, "the box's fastest speed " + str(fastest) + " m/s");
              const PhysicsStats& ps = w.world().physics().stats();
              if (w.networked() && w.world().ownerOf(p) != 0)
                  w.check(ps.pushesApplied > 0 && ps.pushesRejected == 0,
                          "pushes applied " + str(double(ps.pushesApplied)) + ", rejected " +
                              str(double(ps.pushesRejected)));
          });
    // The player stands on a host kinematic platform swinging 2 m along x (a 4 s period): it is carried and stays on
    // it within 0.05 m of its place, 0.2 m on a client (as its owner sees the platform: through the proxy's derived
    // velocity)
    s.add("character_rides_platform",
          [](ScenarioWorld& w)
          {
              const Vec3 origin(300, 0.75, 100);
              const Entity platform = spawnBox(w.world(), origin, Vec3(2, 0.25, 2), MotionType::Kinematic, 100);
              Platform pl;
              pl.origin = origin;
              w.world().add<Platform>(platform, pl);
              const Entity p = spawnCharacterPlayer(w, Vec3(300, 1.02, 100));
              w.step(30);
              const Vec3 offset                        = pos(w, p) - seenBy(w, p, platform);
              w.world().get<Platform>(platform).active = true;
              double worst                             = 0;
              int notOnIt                              = 0;
              w.addStepListener(
                  [&]()
                  {
                      Vec3 d = pos(w, p) - seenBy(w, p, platform) - offset;
                      d.y()  = 0;
                      worst  = std::max(worst, d.norm());
                      if (body(w, p).ground != GroundState::OnGround) notOnIt++;
                  });
              w.step(180);
              // Measured: 0 in the single world, 0.05 / 0.17 / 0.09 m with a client (delay 0 / 2 / asynchronous): the
              // client's clock slews (1 +- 1/8 host steps per step) while its proxy's velocity is per host step
              w.check(worst < (w.networked() ? 0.2 : 0.05), "the largest drift on the platform " + str(worst) + " m");
              w.check(notOnIt == 0, str(notOnIt) + " steps not on the ground");
              w.check(std::abs(pos(w, p).y() - 1.0) < 0.05, "on the platform (y " + str(pos(w, p).y()) + ")");
          });
    // A host NPC and the player walk into each other (2 m/s each): they stop apart and never pass (on the player's
    // owner through the NPC's proxy, on the host through the client character's kinematic body)
    s.add("characters_block_each_other",
          [](ScenarioWorld& w)
          {
              const Entity p   = spawnCharacterPlayer(w, Vec3(104, 0, 100));
              const Entity npc = spawnCharacter(w.world(), Vec3(110, 0, 100));
              w.step(10);
              w.move(p, Vec3(0.4, 0, 0));
              walk(w.world(), npc, Vec3(-2, 0, 0));
              double closest = 1e9, closestHost = 1e9;
              w.addStepListener(
                  [&]()
                  {
                      closest     = std::min(closest, seenBy(w, p, npc).x() - pos(w, p).x());
                      closestHost = std::min(closestHost, w.world().read<Transform>(npc).position().x() -
                                                              w.world().read<Transform>(p).position().x());
                  });
              w.step(120);
              w.check(closest > 2 * kRadius - 0.1, "the owner's closest distance " + str(closest) + " m");
              w.check(closestHost > 2 * kRadius - 0.3, "the host's closest distance " + str(closestHost) + " m");
              w.check(std::abs(pos(w, p).z() - 100) < 0.5 && std::abs(pos(w, npc).z() - 100) < 0.5, "no sideways slip");
          });
    // The player walks into a standing host NPC and pushes it at least 1 m in 2.5 s; then the NPC walks back into the
    // standing player and pushes it at least 1 m (across peers in the network variants: the host's kinematic body of
    // the client's character and the NPC's proxy carry the commanded velocity, CharacterBody::moveVelocity, one step
    // ahead). Measured: 2.4 m and 3.2 m (single world); 1.5-2.3 m and 1.3-1.8 m (with a client: the pushed character
    // runs ahead of the pusher's view by the interpolation delay)
    s.add("character_pushes_character",
          [](ScenarioWorld& w)
          {
              const Entity p   = spawnCharacterPlayer(w, Vec3(104, 0, 100));
              const Entity npc = spawnCharacter(w.world(), Vec3(106, 0, 100));
              w.step(10);
              w.move(p, Vec3(0.5, 0, 0));
              w.step(150);
              w.move(p, Vec3::Zero());
              const double pushed = pos(w, npc).x() - 106;
              w.check(pushed > 1, "the player pushed the NPC " + str(pushed) + " m");
              w.step(20);
              const double start = pos(w, p).x();
              walk(w.world(), npc, Vec3(-2.5, 0, 0));
              w.step(150);
              walk(w.world(), npc, Vec3::Zero());
              const double back = start - pos(w, p).x();
              w.check(back > 1, "the NPC pushed the player " + str(back) + " m");
          });
    // A 50 kg host box dropped onto the player's head: the pair's ContactEvent on the host (the client character's
    // kinematic body there, its inner body in the single world), and the box comes to rest beside or on it, never
    // inside
    s.add("box_hits_client_character",
          [](ScenarioWorld& w)
          {
              const Entity p = spawnCharacterPlayer(w, Vec3(100, 0, 100));
              w.step(20);
              const Entity box = w.world().spawn<Toucher>(Vec3(100.1, 4, 100), boxCollider(Vec3(0.3, 0.3, 0.3)),
                                                          rigidBody(MotionType::Dynamic, 50));
              int inside       = 0;
              w.addStepListener(
                  [&]()
                  {
                      const Vec3 b = pos(w, box), c = seenBy(w, p, box) * 0 + w.world().read<Transform>(p).position();
                      Vec3 d = b - c;
                      d.y()  = 0;
                      if (d.norm() < kRadius && b.y() < c.y() + kHeight - 0.05) inside++;
                  });
              w.step(120);
              const ContactCount& cc = w.world().read<ContactCount>(box);
              w.check(cc.contacts > cc.worldContacts, "a ContactEvent with the character on the host (" +
                                                          str(double(cc.contacts - cc.worldContacts)) + ")");
              w.check(inside == 0, str(inside) + " steps inside the character");
          });
    // C15: a horizontal and a vertical ownerImpulse launch the player (in the network variants through OwnerCommand
    // kImpulse to its owner): it rises, moves sideways and lands
    s.add("owner_impulse_launches_character",
          [](ScenarioWorld& w)
          {
              const Entity p = spawnCharacterPlayer(w, Vec3(100, 0, 100));
              w.step(20);
              const Vec3 start = pos(w, p);
              w.world().ownerImpulse(p, Vec3(70 * 4, 70 * 5, 0));
              double highest = 0;
              w.addStepListener([&]() { highest = std::max(highest, pos(w, p).y()); });
              w.step(100);
              // 5 m/s up: about 1.27 m; 4 m/s sideways decaying at 4 /s: about 1 m
              w.check(highest > 1.1 && highest < 1.4, "the highest point " + str(highest) + " m");
              const double side = pos(w, p).x() - start.x();
              w.check(side > 0.8 && side < 1.2, "moved sideways " + str(side) + " m");
              w.check(body(w, p).ground == GroundState::OnGround, "landed");
          });
}

struct Case
{
    std::string scenario;
    ScenarioVariant variant;
};

std::vector<Case> allCases()
{
    std::vector<Case> cases;
    ScenarioList list;
    registerCharacterScenarios(list);
    ScenarioOptions options;
    options.networkVariants = true;
    for (const auto& e : list.entries())
        for (ScenarioVariant v : variantsFor(e, options)) cases.push_back(Case{e.name, v});
    return cases;
}
}  // namespace

class CharacterScenario : public ::testing::TestWithParam<Case>
{
};

TEST_P(CharacterScenario, Passes)
{
    ScenarioList list;
    registerCharacterScenarios(list);
    const ScenarioList::Entry* entry = list.find(GetParam().scenario);
    ASSERT_TRUE(entry);
    ScenarioOptions options;
    options.varyThreads     = true;
    options.networkVariants = true;
    // Without strictContinuation: Jolt's contacts and ground velocity start fresh after a load (C7, C11)
    options.strictContinuation = false;
    WorldSetup setup           = scenarioSetup(entry->name);
    setup.workerThreads        = 2;
    const ScenarioResult r     = runScenario(setup, *entry, GetParam().variant, options);
    EXPECT_TRUE(r.passed) << r.report;
}

INSTANTIATE_TEST_SUITE_P(Character, CharacterScenario, ::testing::ValuesIn(allCases()),
                         [](const ::testing::TestParamInfo<Case>& info)
                         { return info.param.scenario + "_" + variantName(info.param.variant); });
