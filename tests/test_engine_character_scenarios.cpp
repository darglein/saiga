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

void registerComponents(Registry& r)
{
    registerPhysicsTestComponents(r);
    r.registerComponent<Wander>(Replicate::Never);
}
void registerSystems(SystemList& s)
{
    registerPhysicsTestSystems(s);
    s.add(Phase::Gameplay, "wander", wanderSystem, RunOn::Host);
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
