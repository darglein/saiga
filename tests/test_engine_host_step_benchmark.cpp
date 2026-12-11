/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// Non-gating host_step benchmark (docs/engine_design.md §17.7, §17.10; S29a C18), headless, no game: a streaming world
// on the prototype height hook at 1 m (32 chunks, 8 km) with the asynchronous streaming pool, 4 islands 2 km apart and
// 8 host-owned players as characters (characterCapsule, 6.5 m/s on circles of 150 m around islands 0-2, two side by
// side on a straight line at 30 m/s from (6, 6) km towards +x +z in island 3: the streaming stress); island 0 holds 50
// terrain-edited chunks (a crater per chunk before the measurement), 30 containers (dynamic 1 m boxes with a test
// Container of 32 item IDs, HostReliable, resting) and 20 wandering NPCs (host-owned characters, a new seeded target
// every 4 s within 40 m). S32 adds 7 loopback clients; without them the number is an upper bound of the host's
// character cost. Reports the step time (median, p95, max) and its parts; asserts only correctness.
//
// CI (default): 2 islands, 4 players, 5 edited chunks, 5 containers, 4 NPCs, the scaled radii of the streaming test
// setup, 60 steps unpaced. Local: SAIGA_HOST_STEP_BENCHMARK=full: the default radii, 3600 steps paced at 60 Hz after
// the players' residency was completed (the first 300 excluded), benchmark_host_step.json in the working directory;
// the acceptance is 0 streaming stalls (mover holds are expected and reported: island 3 at 30 m/s on 1 m terrain waits
// for collider deliveries) and the step time against §17.10's 4 ms (release build, reported).

#include "saiga/core/util/env.h"
#include "saiga/engine/core/Log.h"
#include "saiga/engine/physics/PhysicsWorld.h"
#include "saiga/engine/streaming/ChunkResidency.h"
#include "saiga/engine/terrain/TerrainBrush.h"
#include "saiga/engine/terrain/TerrainSystem.h"
#include "saiga/engine/world/World.h"
#include "saiga/vulkan/world/PrototypeTerrain.h"
#include "saiga/vulkan/world/WorldBenchmark.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <thread>
#include <vector>

#include "character_test_setup.h"
#include "terrain_test_hooks.h"

using namespace Saiga;
using namespace Saiga::Engine;
using namespace CharacterTest;

namespace
{
const bool g_noEcho = (setLogEcho(false), true);

using Clock = std::chrono::steady_clock;
double ms(Clock::time_point a, Clock::time_point b)
{
    return std::chrono::duration<double, std::milli>(b - a).count();
}

bool fullRun()
{
    return GetEnv("SAIGA_HOST_STEP_BENCHMARK") == "full";
}

enum class HostStepComponent : uint8_t
{
    Container = kFirstGameComponent,
    Wander,
    Count
};

// A container's items (32 IDs; HostReliable: rarely changing)
struct Container
{
    static constexpr const char* name = "Container";
    static constexpr ComponentId id   = ComponentId(HostStepComponent::Container);
    static constexpr uint32_t version = 1;
    std::vector<uint32_t> items;
    template <class V>
    void visit(V& v)
    {
        v("items", items);
    }
};

struct Wander
{
    static constexpr const char* name = "Wander";
    static constexpr ComponentId id   = ComponentId(HostStepComponent::Wander);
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

// Host: a new seeded target every 4 s within 40 m of home; walks towards it at 2 m/s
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
    r.registerComponent<Container>(Replicate::HostReliable);
    r.registerComponent<Wander>(Replicate::Never);
}
void registerSystems(SystemList& s)
{
    s.add(Phase::Gameplay, "wander", wanderSystem, RunOn::Host);
}

WorldSetup benchmarkSetup(bool full)
{
    WorldSetup s;
    s.seed          = 29;
    SpaceTemplate t = TerrainTestHooks::testSpaceTemplate(32, 1, Vulkan::prototypeHeight);
    if (!full)
    {
        t.fullRadius       = 128;
        t.prefetchMargin   = 0;
        t.simulationRadius = 64;
    }
    s.config.spaceTemplates.push_back(t);
    s.config.streaming = true;
    s.generators       = TerrainTestHooks::registerTestHookGenerators;
    s.components       = registerComponents;
    s.systems          = registerSystems;
    s.workerThreads    = 4;
    s.profiling        = true;
    return s;
}

struct Stat
{
    double median = 0, p95 = 0, max = 0;
};
Stat stat(std::vector<double> v)
{
    Stat s;
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    s.median = v[v.size() / 2];
    s.p95    = v[std::min(v.size() - 1, size_t(std::ceil(0.95 * double(v.size()))) - 1)];
    s.max    = v.back();
    return s;
}
json11::Json statJson(const Stat& s)
{
    return json11::Json::object{{"median", s.median}, {"p95", s.p95}, {"max", s.max}};
}

double lastScope(World& w, const std::string& path)
{
    double v = 0;
    w.profiler().lastSample(w.profiler().scope(path), v);
    return v;
}

// A scripted player: circling (radius 150 m around centre) or on a straight line (velocity)
struct Scripted
{
    Entity e;
    Vec3 centre   = Vec3::Zero();
    Vec3 straight = Vec3::Zero();
};

Entity spawnPlayerCharacter(World& w, const Vec3& p)
{
    const Entity e = w.createIn(0);
    w.get<Transform>(e).teleport(Vec3(p.x(), w.terrainHeight(0, p.x(), p.z()) + 0.1, p.z()), Quat::Identity());
    w.add<Player>(e);
    makeCharacter(w, e);
    return e;
}
}  // namespace

TEST(HostStepBenchmark, StepTime)
{
    const bool full        = fullRun();
    const int islands      = full ? 4 : 2;
    const int edited       = full ? 50 : 5;
    const int containers   = full ? 30 : 5;
    const int npcs         = full ? 20 : 4;
    const int steps        = full ? 3600 : 60;
    const int excluded     = full ? 300 : 0;
    const double runSpeed  = 6.5;
    const double lineSpeed = 30;
    const double radius    = 150;
    World w(benchmarkSetup(full));
    const Vec3 centres[4] = {Vec3(4000, 0, 4000), Vec3(6000, 0, 4000), Vec3(4000, 0, 6000), Vec3(6000, 0, 6000)};
    std::vector<Scripted> players;
    for (int i = 0; i < islands; ++i)
    {
        if (i < 3)
        {
            for (int k = 0; k < 2; ++k)
            {
                const double a = 3.14159265358979323846 * k;
                Scripted s;
                s.centre = centres[i];
                s.e      = spawnPlayerCharacter(w, centres[i] + Vec3(radius * std::cos(a), 0, radius * std::sin(a)));
                players.push_back(s);
            }
        }
        else
        {
            for (int k = 0; k < 2; ++k)
            {
                Scripted s;
                s.straight = Vec3(1, 0, 1).normalized() * lineSpeed;
                s.e        = spawnPlayerCharacter(w, centres[3] + Vec3(3.0 * k, 0, -3.0 * k));
                players.push_back(s);
            }
        }
    }
    // Island 0: the NPCs and the containers near its first player, the edited chunks around its centre
    const Vec3 site = centres[0] + Vec3(radius, 0, 0);
    for (int i = 0; i < npcs; ++i)
    {
        const Vec3 p   = site + Vec3(-20 + 3.0 * (i % 5), 0, 10 + 3.0 * (i / 5));
        const Entity e = spawnCharacter(w, Vec3(p.x(), w.terrainHeight(0, p.x(), p.z()) + 0.1, p.z()));
        Wander wander;
        wander.home = p;
        w.add<Wander>(e, wander);
    }
    for (int i = 0; i < containers; ++i)
    {
        const Vec3 p   = site + Vec3(-10 + 2.0 * (i % 6), 0, -10 - 2.0 * (i / 6));
        const Entity e = spawnBox(w, Vec3(p.x(), w.terrainHeight(0, p.x(), p.z()) + 0.6, p.z()), Vec3(0.5, 0.5, 0.5),
                                  MotionType::Dynamic, 40);
        Container c;
        for (uint32_t k = 0; k < 32; ++k) c.items.push_back(1000 + k * 7 + uint32_t(i));
        w.add<Container>(e, c);
    }
    std::vector<Vec3> starts;
    for (const Scripted& p : players) starts.push_back(w.read<Transform>(p.e).position());
    const auto t0 = Clock::now();
    ASSERT_TRUE(w.completeResidency(300));
    const double completeMs = ms(t0, Clock::now());
    // The craters: one per chunk of a block around island 0 (8 chunks per row), colliders patched where built
    const int64_t c0x = int64_t(centres[0].x() / chunkSize) - 3, c0z = int64_t(centres[0].z() / chunkSize) - 3;
    for (int i = 0; i < edited; ++i)
    {
        TerrainBrush b;
        b.op       = TerrainBrush::Subtract;
        b.center   = Vec3((double(c0x + i % 8) + 0.5) * chunkSize, 0, (double(c0z + i / 8) + 0.5) * chunkSize);
        b.radius   = 6;
        b.strength = 1;
        w.editTerrain(0, b);
    }
    w.step(10);
    std::vector<double> step, sync, update, characters, writeback, streaming, simulation, start, tick, behaviour;
    const double dt = 1.0 / 60;
    auto next       = Clock::now();
    for (int i = 0; i < steps; ++i)
    {
        for (const Scripted& s : players)
        {
            CharacterIntent& intent = w.get<CharacterIntent>(s.e);
            if (s.straight != Vec3::Zero())
            {
                intent.desiredVelocity = s.straight;
                continue;
            }
            Vec3 r           = w.read<Transform>(s.e).position() - s.centre;
            r.y()            = 0;
            const double len = std::max(1e-6, r.norm());
            const Vec3 radial(r / len), tangent(-radial.z(), 0, radial.x());
            intent.desiredVelocity = tangent * runSpeed + radial * (0.5 * (radius - len));
        }
        if (full)
        {
            next += std::chrono::microseconds(int64_t(dt * 1e6));
            std::this_thread::sleep_until(next);
        }
        const auto a = Clock::now();
        w.step();
        const double t = ms(a, Clock::now());
        if (i < excluded) continue;
        step.push_back(t);
        sync.push_back(lastScope(w, "physics/sync"));
        update.push_back(lastScope(w, "physics/update"));
        characters.push_back(lastScope(w, "physics/characters"));
        writeback.push_back(lastScope(w, "physics/writeback"));
        streaming.push_back(lastScope(w, "step/phase:streaming/system:streaming"));
        simulation.push_back(lastScope(w, "step/phase:streaming/system:simulation"));
        start.push_back(lastScope(w, "step/streaming_start"));
        tick.push_back(lastScope(w, "step/phase:transform/system:tick"));
        behaviour.push_back(lastScope(w, "step/phase:behaviour/system:behaviour"));
    }
    const StreamingStats& st = w.residency().stats();
    const PhysicsStats& ps   = w.physics().stats();
    std::cout << "HostStepBenchmark.StepTime (" << (full ? "full, paced at 60 Hz" : "CI, unpaced") << "): " << islands
              << " islands, " << players.size() << " players, " << npcs << " NPCs, " << containers << " containers, "
              << edited << " edited chunks, " << step.size() << " measured steps" << std::endl;
    std::cout << "  completeResidency before the run: " << completeMs << " ms" << std::endl;
    auto print = [](const char* what, const Stat& s)
    {
        std::cout << "  " << what << ": median " << s.median << " ms, p95 " << s.p95 << " ms, max " << s.max << " ms"
                  << std::endl;
    };
    const Stat stepStat = stat(step);
    print("step", stepStat);
    print("  physics/sync", stat(sync));
    print("  physics/update", stat(update));
    print("  physics/characters", stat(characters));
    print("  physics/writeback", stat(writeback));
    print("  streaming", stat(streaming));
    print("  simulation", stat(simulation));
    print("  step start", stat(start));
    print("  tick", stat(tick));
    print("  behaviour", stat(behaviour));
    std::cout << "  characters " << ps.characters << ", bodies " << ps.bodies << ", streaming stalls "
              << st.streamingStalls << ", mover holds " << st.moverHolds << " (character holds " << ps.characterHolds
              << "), resident chunks " << st.residentChunks << ", islands " << w.islandCount() << std::endl;
    if (full)
    {
        unsigned cpus = std::thread::hardware_concurrency();
        json11::Json j =
            json11::Json::object{{"name", "host_step"},
                                 {"build", Vulkan::WorldBenchmark::buildInfo()},
                                 {"cpu_threads", double(cpus)},
                                 {"threads", w.workerThreads()},
                                 {"steps", double(step.size())},
                                 {"step_ms", statJson(stepStat)},
                                 {"parts", json11::Json::object{{"physics/sync", statJson(stat(sync))},
                                                                {"physics/update", statJson(stat(update))},
                                                                {"physics/characters", statJson(stat(characters))},
                                                                {"physics/writeback", statJson(stat(writeback))},
                                                                {"streaming", statJson(stat(streaming))},
                                                                {"simulation", statJson(stat(simulation))},
                                                                {"step_start", statJson(stat(start))},
                                                                {"tick", statJson(stat(tick))},
                                                                {"behaviour", statJson(stat(behaviour))}}},
                                 {"islands", w.islandCount()},
                                 {"characters", double(ps.characters)},
                                 {"bodies", double(ps.bodies)},
                                 {"streaming_stalls", double(st.streamingStalls)},
                                 {"mover_holds", double(st.moverHolds)},
                                 {"resident_chunks", double(st.residentChunks)}};
        std::ofstream("benchmark_host_step.json") << j.dump() << "\n";
        EXPECT_EQ(st.streamingStalls, 0u) << "the acceptance (S29a): 0 streaming stalls";
    }
    // Correctness: every character exists and the players moved
    EXPECT_EQ(ps.characters, uint32_t(players.size()) + uint32_t(npcs));
    EXPECT_EQ(ps.overflows, 0u);
    for (size_t i = 0; i < players.size(); ++i)
    {
        EXPECT_TRUE(w.simulated(players[i].e));
        EXPECT_GT((w.read<Transform>(players[i].e).position() - starts[i]).norm(), 1.0) << "player " << i;
    }
}
