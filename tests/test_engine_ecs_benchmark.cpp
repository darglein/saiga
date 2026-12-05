/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// Non-gating ECS benchmark (docs/engine_design.md R-TEST-2, stage S07): 10^5 entities with three components. Prints
// the times of the basic operations; compare before and after changes under engine/ecs/. The only checks are
// correctness checks (the timings depend on the machine and are not compared).
// SAIGA_ECS_BENCHMARK=full (S26b, local; a Release build without asserts, pinned with taskset): the Registry
// operations as medians of warm repetitions (the first run reported apart) at 10^5 and 10^6 entities, in creation
// order and shuffled, and World::step at 10^6 entities. The default run does the same at 10^4 entities.

#include "saiga/core/util/env.h"
#include "saiga/engine/components/Player.h"
#include "saiga/engine/components/RenderInstance.h"
#include "saiga/engine/core/Rng.h"
#include "saiga/engine/ecs/Registry.h"
#include "saiga/engine/gameplay/Behaviour.h"
#include "saiga/engine/gameplay/GameObject.h"
#include "saiga/engine/save/SaveDiff.h"
#include "saiga/engine/sync/ExtractSystem.h"
#include "saiga/engine/sync/RecordingRenderSink.h"
#include "saiga/engine/world/World.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <type_traits>

using namespace Saiga;
using namespace Saiga::Engine;

namespace
{
enum class BenchComponent : uint8_t
{
    Vitality = kFirstGameComponent,
    Velocity,
    Lifetime,
    Count
};

struct Vitality
{
    static constexpr const char* name = "Vitality";
    static constexpr ComponentId id   = ComponentId(BenchComponent::Vitality);
    static constexpr uint32_t version = 1;
    double hp = 100, maxHp = 100;
    template <class V>
    void visit(V& v)
    {
        v("hp", hp);
        v("max_hp", maxHp);
    }
};

struct Velocity
{
    static constexpr const char* name = "Velocity";
    static constexpr ComponentId id   = ComponentId(BenchComponent::Velocity);
    static constexpr uint32_t version = 1;
    Vec3 v                            = Vec3::Zero();
    template <class V>
    void visit(V& vis)
    {
        vis("v", v);
    }
};

struct Lifetime
{
    static constexpr const char* name = "Lifetime";
    static constexpr ComponentId id   = ComponentId(BenchComponent::Lifetime);
    static constexpr uint32_t version = 1;
    double remaining                  = 10;
    template <class V>
    void visit(V& v)
    {
        v("remaining", remaining);
    }
};

struct Timer
{
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    double ms() const
    {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    }
};
}  // namespace

TEST(EcsBenchmark, HundredThousandEntities)
{
    const int n = 100000;
    Registry r;
    r.registerComponent<Vitality>();
    r.registerComponent<Velocity>();
    r.registerComponent<Lifetime>();

    std::vector<Entity> entities;
    entities.reserve(n);
    Timer t;
    for (int i = 0; i < n; ++i)
    {
        Entity e = r.create();
        r.add<Vitality>(e);
        r.add<Velocity>(e, Vec3(i, 0, 1));
        r.add<Lifetime>(e);
        entities.push_back(e);
    }
    double create = t.ms();

    t          = Timer();
    double sum = 0;
    r.view<const Vitality>().each([&](Entity, const Vitality& h) { sum += h.hp; });
    double view1 = t.ms();

    t = Timer();
    r.view<Transform, const Velocity>().each([](Entity, Transform& tr, const Velocity& v)
                                             { tr.setPosition(tr.position() + v.v * (1.0 / 60.0)); });
    double view2 = t.ms();

    t = Timer();
    r.view<Vitality, const Velocity, Lifetime>().each(
        [](Entity, Vitality& h, const Velocity& v, Lifetime& l)
        {
            l.remaining -= 1.0 / 60.0;
            h.hp -= v.v(2) * 0.001;
        });
    double view3 = t.ms();

    t           = Timer();
    uint64_t x  = 12345;
    double rsum = 0;
    for (int i = 0; i < n; ++i)
    {
        x = x * 6364136223846793005ull + 1442695040888963407ull;
        rsum += r.read<Velocity>(entities[size_t((x >> 33) % uint64_t(n))]).v(0);
    }
    double randomGet = t.ms();

    t = Timer();
    for (int i = 0; i < n; i += 2) r.remove<Lifetime>(entities[size_t(i)]);
    for (int i = 0; i < n; i += 2) r.add<Lifetime>(entities[size_t(i)]);
    double readd = t.ms();

    t = Timer();
    for (Entity e : entities) r.destroy(e);
    double destroy = t.ms();

    std::printf(
        "ECS benchmark, %d entities with 3 components (ms): create %.2f, view<1> %.2f, view<Transform, 1> %.2f, "
        "view<3> %.2f, random read %.2f, remove + re-add on half %.2f, destroy %.2f\n",
        n, create, view1, view2, view3, randomGet, readd, destroy);

    // Correctness only
    EXPECT_EQ(sum, 100.0 * n);
    EXPECT_GT(rsum, 0.0);
    EXPECT_EQ(r.aliveCount(), 0u);
}


namespace
{
void moveSystem(World& w, double dt)
{
    w.view<Transform, const Velocity>().each([dt](Entity, Transform& t, const Velocity& v)
                                             { t.setPosition(t.position() + v.v * dt); });
}
void benchSystems(SystemList& s)
{
    s.add(Phase::Gameplay, "move", moveSystem);
}
void benchComponents(Registry& r)
{
    r.registerComponent<Vitality>();
    r.registerComponent<Velocity>();
    r.registerComponent<Lifetime>();
}
}  // namespace

// World::step with 10^5 entities (R-TEST-2 for engine/ecs and the world): idle (only the engine's phase-6 scan) and
// with a system that moves all of them
TEST(EcsBenchmark, WorldStepHundredThousandEntities)
{
    const int n = 100000;
    WorldSetup idleSetup;
    idleSetup.components = benchComponents;
    World idle(idleSetup);
    for (int i = 0; i < n; ++i) idle.create();
    idle.step();
    Timer t;
    idle.step(10);
    double idleMs = t.ms() / 10;

    WorldSetup moveSetup = idleSetup;
    moveSetup.systems    = benchSystems;
    World moving(moveSetup);
    for (int i = 0; i < n; ++i) moving.add<Velocity>(moving.create(), Vec3(1, 0, 0));
    moving.step();
    t = Timer();
    moving.step(10);
    double moveMs = t.ms() / 10;

    std::printf("ECS benchmark, World::step with %d entities (ms per step): idle %.3f, moving %.3f\n", n, idleMs,
                moveMs);
    EXPECT_EQ(idle.registry().aliveCount(), uint32_t(n));
    EXPECT_EQ(moving.changedTransforms().size(), size_t(n));
}

namespace
{
void benchRenderAssets(World& w)
{
    auto lods = std::make_shared<Vulkan::MeshLods>();
    Vulkan::MeshLod lod;
    lod.vertices.resize(3);
    lod.indices = {0, 1, 2};
    lods->lods.push_back(lod);
    w.registerMesh("bench/box", lods, w.registerMaterial("bench/flat", Vulkan::MaterialData()));
}
}  // namespace

// S19b (R-TEST-2, §17.10): the extract of 10^4 moving entities with RenderInstance into a recording sink (the step's
// extract scope), the same entities idle (changes only: no per-step work), and a paused frame's catch-up with nothing
// changed (O(tracked) bitwise comparisons). Main-thread budget: steps + extract + recording <= 10 ms per frame.
TEST(EcsBenchmark, ExtractTenThousandEntities)
{
    const int n = 10000;
    WorldSetup s;
    s.components   = benchComponents;
    s.systems      = benchSystems;
    s.renderAssets = benchRenderAssets;
    World w(s);
    RecordingRenderSink sink;
    w.setRenderSink(&sink);
    std::vector<Entity> entities;
    for (int i = 0; i < n; ++i)
    {
        const Entity e = w.create();
        w.get<Transform>(e).setPosition(Vec3(i % 100, 0, i / 100));
        w.add<Velocity>(e, Vec3(1, 0, 0));
        w.add<RenderInstance>(e, RenderInstance("bench/box"));
        entities.push_back(e);
    }
    w.step(2);
    Profiler& prof   = w.profiler();
    const int scope  = prof.scope("step/phase:extract/extract");
    const int steps  = prof.scope("step");
    const int frames = 120;
    w.step(frames);
    const Profiler::Stats moving = prof.scopeStats(scope, frames), movingStep = prof.scopeStats(steps, frames);
    const uint64_t setsMoving = sink.counters().setDynamic;
    // Idle: the stop pairs of the next step, then nothing per step
    for (Entity e : entities) w.get<Velocity>(e).v = Vec3::Zero();
    w.step(2);
    const uint64_t setsBefore = sink.counters().setDynamic;
    w.step(frames);
    const Profiler::Stats idle = prof.scopeStats(scope, frames);
    EXPECT_EQ(sink.counters().setDynamic, setsBefore);
    // Paused frames without changes
    w.setPaused(true);
    Timer t;
    for (int i = 0; i < frames; ++i) w.extract().catchUp();
    const double catchUpMs = t.ms() / frames;
    EXPECT_EQ(sink.counters().setDynamic, setsBefore);
    std::printf(
        "ECS benchmark, extract of %d rendered entities (ms): moving: extract %.3f (median, p95 %.3f) of a step %.3f; "
        "idle: extract %.4f; paused catch-up without changes %.3f per frame\n",
        n, moving.p50, moving.p95, movingStep.p50, idle.p50, catchUpMs);
    EXPECT_EQ(sink.liveDynamics(), size_t(n));
    EXPECT_GE(setsMoving, uint64_t(n) * frames);
    w.setRenderSink(nullptr);
}

namespace
{
void emptySystem(World&, double) {}
void ownedMoveSystem(World& w, double dt)
{
    w.ownedBy<Transform, const Velocity>(w.localPeer())
        .each([dt](Entity, Transform& t, const Velocity& v) { t.setPosition(t.position() + v.v * dt); });
}
}  // namespace

// S16 (R-TEST-2): ownedBy (one owner lookup per candidate) against view over 10^5 entities, half of them owned by a
// client; and the RunOn filter of the step loop (100 systems, half of them client-only)
TEST(EcsBenchmark, OwnedByAndRunOn)
{
    const int n = 100000;
    WorldSetup setup;
    setup.components = benchComponents;
    World w(setup);
    for (int i = 0; i < n; ++i)
    {
        const Entity e = w.create();
        w.add<Velocity>(e, Vec3(1, 0, 0));
        if (i % 2) w.setOwner(e, 1);
    }
    w.ownerOf(Entity{});  // the owner table is built once (after the structural changes)
    Timer t;
    size_t viewed = 0, owned = 0;
    for (int k = 0; k < 10; ++k) w.view<const Velocity>().each([&](Entity, const Velocity&) { viewed++; });
    const double viewMs = t.ms() / 10;
    t                   = Timer();
    for (int k = 0; k < 10; ++k) w.ownedBy<const Velocity>(0).each([&](Entity, const Velocity&) { owned++; });
    const double ownedMs = t.ms() / 10;
    t                    = Timer();
    for (int k = 0; k < 10; ++k) w.ownedBy<const Transform>(1).each([&](Entity, const Transform&) { owned++; });
    const double ownedTransformMs = t.ms() / 10;
    EXPECT_EQ(viewed, size_t(10 * n));
    EXPECT_EQ(owned, size_t(10 * n));

    WorldSetup systems = setup;
    systems.systems    = [](SystemList& l)
    {
        static const char* names[100];
        static std::vector<std::string> storage;
        for (int i = 0; i < 100; ++i) storage.push_back("empty" + std::to_string(i));
        for (int i = 0; i < 100; ++i) names[i] = storage[size_t(i)].c_str();
        for (int i = 0; i < 100; ++i)
            l.add(Phase::Gameplay, names[i], emptySystem, i % 2 ? RunOn::Client : RunOn::Host);
        l.add(Phase::Gameplay, "owned_move", ownedMoveSystem, RunOn::Both);
    };
    World filtered(systems);
    filtered.step();
    t = Timer();
    filtered.step(1000);
    const double stepUs = t.ms();  // per 1000 steps in ms = per step in us
    std::printf(
        "ECS benchmark, ownedBy over %d entities (ms): view<1> %.3f, ownedBy<1>(0) %.3f, ownedBy<Transform>(1) %.3f; "
        "an empty world with 100 systems (50 skipped by RunOn): %.2f us per step\n",
        n, viewMs, ownedMs, ownedTransformMs, stepUs);
}

// The spatial grid (S09, R-TEST-2): World::step with 10^5 entities spread over 2 km x 2 km moving at 20 m/s (the grid
// updates every changed transform, some change cells), and 10^4 queryRadius calls of 50 m (about 200 hits each)
TEST(EcsBenchmark, SpatialGridHundredThousandEntities)
{
    const int n = 100000;
    WorldSetup setup;
    setup.components = benchComponents;
    setup.systems    = benchSystems;
    World w(setup);
    for (int i = 0; i < n; ++i)
    {
        Entity e = w.create();
        w.get<Transform>(e).setPosition(
            Vec3(w.random().uniform(-1000.0, 1000.0), 0, w.random().uniform(-1000.0, 1000.0)));
        const double a = w.random().uniform(0.0, 6.283185307179586);
        w.add<Velocity>(e, Vec3(20 * std::cos(a), 0, 20 * std::sin(a)));
    }
    w.step();
    Timer t;
    w.step(10);
    double stepMs = t.ms() / 10;

    std::vector<Entity> out;
    size_t hits = 0;
    t           = Timer();
    for (int q = 0; q < 10000; ++q)
    {
        const Vec3 c(w.random().uniform(-1000.0, 1000.0), 0, w.random().uniform(-1000.0, 1000.0));
        w.queryRadius(0, c, 50, ComponentMask(), out);
        hits += out.size();
    }
    double queryMs = t.ms();

    std::printf(
        "ECS benchmark, spatial grid with %d moving entities: World::step %.3f ms, 10^4 queryRadius(50 m) %.3f ms "
        "(%.1f hits per query)\n",
        n, stepMs, queryMs, double(hits) / 10000);
    EXPECT_EQ(w.spatialGrid().size(), size_t(n));
    EXPECT_GT(hits, 0u);
}

namespace
{
// A game object that does a little work per update (the Behaviour state counts the updates)
class BenchObject final : public GameObject
{
   public:
    static constexpr ClassId id       = kFirstGameClass;
    static constexpr const char* name = "BenchObject";
    void update(double dt) override
    {
        Transform& t = transformWrite();
        t.setPosition(t.position() + Vec3(0, 0, 0.1 * dt));
    }
};
}  // namespace

// Game objects (S10, R-TEST-2): World::step with 10^4 objects spread over 2 km x 2 km and one player (ticking by
// grid-cell rings: the ones near the player every step, the others every 0.1 or 0.5 s), with the player standing and
// with the player crossing a cell border every step (every object re-tiered)
TEST(EcsBenchmark, GameObjectsAndTicking)
{
    const int n = 10000;
    WorldSetup setup;
    setup.classes = [](ClassList& c) { c.add<BenchObject>(); };
    World w(setup);
    Entity player = w.create();
    w.add<Player>(player);
    for (int i = 0; i < n; ++i)
        w.spawn<BenchObject>(Vec3(w.random().uniform(-1000.0, 1000.0), 0, w.random().uniform(-1000.0, 1000.0)));
    w.step(60);
    w.profiler().reset();
    Timer t;
    w.step(60);
    const double standMs = t.ms() / 60;
    const double updated = w.profiler().counterStats(w.profiler().counter("objects_updated")).avg;
    t                    = Timer();
    for (int s = 0; s < 60; ++s)
    {
        w.get<Transform>(player).setPosition(Vec3(double(s) * 33, 0, 0));
        w.step();
    }
    const double crossMs = t.ms() / 60;
    std::printf(
        "ECS benchmark, %d game objects (1 player): World::step %.3f ms standing (%.0f updates per step), %.3f ms "
        "crossing a cell border every step\n",
        n, standMs, updated, crossMs);
    EXPECT_GT(updated, 0);
}

namespace
{
// Vitality with a changed meaning (a migration), for the slow load path
struct VitalityV2
{
    static constexpr const char* name = "Vitality";
    static constexpr ComponentId id   = ComponentId(BenchComponent::Vitality);
    static constexpr uint32_t version = 2;
    double hp = 100, maxHp = 100;
    template <class V>
    void visit(V& v)
    {
        v("hp", hp);
        v("max_hp", maxHp);
    }
};
void saveComponents(Registry& r)
{
    r.registerComponent<Vitality>();
    r.registerComponent<Velocity>();
    r.registerComponent<Lifetime>();
}
void saveComponentsV2(Registry& r)
{
    r.registerComponent<VitalityV2>();
    r.registerComponent<Velocity>();
    r.registerComponent<Lifetime>();
}
}  // namespace

// Saves (S11, R-TEST-2): save and load of 10^5 entities (Transform + 3 components; 10^4 of them game objects), the
// load with one migrated component (the slow path by name), and the comparison of two saves with one difference
TEST(EcsBenchmark, SaveAndLoadHundredThousandEntities)
{
    const int n = 100000, objects = 10000;
    WorldSetup setup;
    setup.components = saveComponents;
    setup.classes    = [](ClassList& c) { c.add<BenchObject>(); };
    World w(setup);
    for (int i = 0; i < n; ++i)
    {
        const Vec3 p(w.random().uniform(-1000.0, 1000.0), 0, w.random().uniform(-1000.0, 1000.0));
        const Entity e = i < objects ? w.spawn<BenchObject>(p) : w.create();
        if (i >= objects) w.get<Transform>(e).setPosition(p);
        w.add<Vitality>(e);
        w.add<Velocity>(e);
        w.add<Lifetime>(e);
    }
    Timer t;
    const std::vector<uint8_t> blob = w.save();
    const double saveMs             = t.ms();

    World loaded(setup);
    t = Timer();
    ASSERT_TRUE(loaded.tryLoad(blob).ok());
    const double loadMs = t.ms();

    WorldSetup v2 = setup;
    v2.components = saveComponentsV2;
    v2.migrations = [](MigrationList& m) { m.add<VitalityV2>(1, [](FieldMap&) {}); };
    World migrated(v2);
    t = Timer();
    ASSERT_TRUE(migrated.tryLoad(blob).ok());
    const double migrateMs = t.ms();

    loaded.get<Vitality>(loaded.registry().aliveAt(n / 2)).hp = 1;
    const std::vector<uint8_t> changed                        = loaded.save();
    t                                                         = Timer();
    const SaveDiff d                                          = diffSaves(blob, changed);
    const double diffMs                                       = t.ms();
    EXPECT_EQ(d.total, 1u);
    std::printf(
        "ECS benchmark, saves of %d entities (%d game objects, %.1f MB): save %.1f ms, load %.1f ms, load with one "
        "migrated component %.1f ms, diff %.1f ms\n",
        n, objects, double(blob.size()) / 1e6, saveMs, loadMs, migrateMs, diffMs);
}

namespace
{
bool fullRun()
{
    return GetEnv("SAIGA_ECS_BENCHMARK") == "full";
}
double median(std::vector<double> v)
{
    std::sort(v.begin(), v.end());
    const size_t h = v.size() / 2;
    return v.size() % 2 ? v[h] : 0.5 * (v[h - 1] + v[h]);
}
const char* kOperations[] = {"create + 3 adds", "view<1>",     "view<1> Simulated",    "view<Transform, 1>",
                             "view<3>",         "random read", "remove + re-add half", "destroy"};

// One repetition of the Registry workload; shuffled: a random half of the Lifetime and of the Vitality components
// removed and re-added in another order before the views (the dense orders differ from each other and from the slots)
void registryWorkload(int n, bool shuffled, std::map<std::string, std::vector<double>>& times, double& checksum)
{
    Registry r;
    r.registerComponent<Vitality>();
    r.registerComponent<Velocity>();
    r.registerComponent<Lifetime>();
    std::vector<Entity> es;
    es.reserve(size_t(n));
    Timer t;
    for (int i = 0; i < n; ++i)
    {
        Entity e = r.create();
        r.add<Vitality>(e);
        r.add<Velocity>(e, Vec3(i, 0, 1));
        r.add<Lifetime>(e);
        es.push_back(e);
    }
    times["create + 3 adds"].push_back(t.ms());
    if (shuffled)
    {
        Rng rng(7);
        std::vector<size_t> order(es.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        auto shuffle = [&]()
        {
            for (size_t i = order.size(); i > 1; --i)
                std::swap(order[i - 1], order[size_t(rng.range(0, int64_t(i) - 1))]);
        };
        shuffle();
        const std::vector<size_t> removeL(order.begin(), order.begin() + n / 2);
        shuffle();
        const std::vector<size_t> removeV(order.begin(), order.begin() + n / 2);
        for (size_t i : removeL) r.remove<Lifetime>(es[i]);
        for (size_t i : removeV) r.remove<Vitality>(es[i]);
        for (auto it = removeL.rbegin(); it != removeL.rend(); ++it) r.add<Lifetime>(es[*it]);
        for (auto it = removeV.rbegin(); it != removeV.rend(); ++it) r.add<Vitality>(es[*it]);
    }
    double sum = 0;
    t          = Timer();
    r.view<const Vitality>().each([&](Entity, const Vitality& h) { sum += h.hp; });
    times["view<1>"].push_back(t.ms());
    t = Timer();
    r.view<const Vitality>(Registry::kSimulated).each([&](Entity, const Vitality& h) { sum += h.hp; });
    times["view<1> Simulated"].push_back(t.ms());
    t = Timer();
    r.view<Transform, const Velocity>().each([](Entity, Transform& tr, const Velocity& v)
                                             { tr.setPosition(tr.position() + v.v * (1.0 / 60.0)); });
    times["view<Transform, 1>"].push_back(t.ms());
    t = Timer();
    r.view<Vitality, const Velocity, Lifetime>().each(
        [](Entity, Vitality& h, const Velocity& v, Lifetime& l)
        {
            l.remaining -= 1.0 / 60.0;
            h.hp -= v.v(2) * 0.001;
        });
    times["view<3>"].push_back(t.ms());
    t          = Timer();
    uint64_t x = 12345;
    for (int i = 0; i < n; ++i)
    {
        x = x * 6364136223846793005ull + 1442695040888963407ull;
        sum += r.read<Velocity>(es[size_t((x >> 33) % uint64_t(n))]).v(0);
    }
    times["random read"].push_back(t.ms());
    t = Timer();
    for (int i = 0; i < n; i += 2) r.remove<Lifetime>(es[size_t(i)]);
    for (int i = 0; i < n; i += 2) r.add<Lifetime>(es[size_t(i)]);
    times["remove + re-add half"].push_back(t.ms());
    t = Timer();
    for (Entity e : es) r.destroy(e);
    times["destroy"].push_back(t.ms());
    EXPECT_EQ(r.aliveCount(), 0u);
    checksum += sum;
}
}  // namespace

// S26b: the Registry operations as medians of warm repetitions, in creation order and shuffled (10^4 entities by
// default; SAIGA_ECS_BENCHMARK=full: 10^5 and 10^6) and, with full, World::step at 10^6 entities
TEST(EcsBenchmark, RegistryMedians)
{
    const bool full           = fullRun();
    const std::vector<int> ns = full ? std::vector<int>{100000, 1000000} : std::vector<int>{10000};
    double checksum           = 0;
    for (int n : ns)
    {
        const int reps = full ? (n >= 1000000 ? 7 : 21) : 3;
        for (int shuffled = 0; shuffled < 2; ++shuffled)
        {
            std::map<std::string, std::vector<double>> times;
            for (int rep = 0; rep < reps; ++rep) registryWorkload(n, shuffled != 0, times, checksum);
            std::printf("ECS benchmark, Registry with %d entities, %s (ms; median of %d warm runs, first run):", n,
                        shuffled ? "shuffled" : "in creation order", reps - 1);
            for (const char* op : kOperations)
            {
                // The warm median excludes the first (cold) run, which is printed apart
                const std::vector<double> warm(times[op].begin() + 1, times[op].end());
                std::printf(" %s %.3f (%.3f)%s", op, median(warm), times[op][0], op == kOperations[7] ? "\n" : ",");
            }
        }
    }
    EXPECT_GT(checksum, 0.0);
    if (!full) return;

    // World::step at 10^6 entities: idle (only the engine's per-step work) and with a system that moves every entity
    const int n = 1000000;
    WorldSetup idleSetup;
    idleSetup.components = benchComponents;
    World idle(idleSetup);
    for (int i = 0; i < n; ++i) idle.create();
    idle.step(3);
    std::vector<double> idleMs, moveMs;
    for (int k = 0; k < 15; ++k)
    {
        Timer t;
        idle.step(4);
        idleMs.push_back(t.ms() / 4);
    }
    WorldSetup moveSetup = idleSetup;
    moveSetup.systems    = benchSystems;
    World moving(moveSetup);
    for (int i = 0; i < n; ++i) moving.add<Velocity>(moving.create(), Vec3(1, 0, 0));
    moving.step(3);
    for (int k = 0; k < 7; ++k)
    {
        Timer t;
        moving.step(2);
        moveMs.push_back(t.ms() / 2);
    }
    std::printf("ECS benchmark, World::step with %d entities (ms per step, median): idle %.3f, moving %.3f\n", n,
                median(idleMs), median(moveMs));
    EXPECT_EQ(moving.changedTransforms().size(), size_t(n));
}

namespace
{
// ---- S26c: the parallel system scheduler ----------------------------------------------------------------------------
constexpr const char* kWorkNames[] = {"Work0", "Work1", "Work2", "Work3", "Work4", "Work5", "Work6", "Work7"};
// 8 doubles per component: 10^4 entities are 640 KB per system (cache resident: the case measures the scheduler, not
// the memory bandwidth)
template <int K>
struct Work
{
    static constexpr const char* name = kWorkNames[K];
    static constexpr ComponentId id   = ComponentId(kFirstGameComponent + K);
    static constexpr uint32_t version = 1;
    double a = 1, b = 2, c = 3, d = 4, e = 5, f = 6, g = 7, h = 8;
    template <class V>
    void visit(V& v)
    {
        v("a", a);
        v("b", b);
        v("c", c);
        v("d", d);
        v("e", e);
        v("f", f);
        v("g", g);
        v("h", h);
    }
};
template <int K>
inline void kernel(Work<K>& w, double input)
{
    // A fixed arithmetic kernel (about 400 flops per entity: ~0.3 ms per system over 10^4 entities)
    for (int r = 0; r < 16; ++r)
    {
        w.a = w.a * 0.9999 + 0.0001 * w.b + input * 1e-6;
        w.b = w.b * 0.9999 + 0.0001 * w.c;
        w.c = w.c * 0.9999 + 0.0001 * w.d;
        w.d = w.d * 0.9999 + 0.0001 * w.e;
        w.e = w.e * 0.9999 + 0.0001 * w.f;
        w.f = w.f * 0.9999 + 0.0001 * w.g;
        w.g = w.g * 0.9999 + 0.0001 * w.h;
        w.h = w.h * 0.9999 + 0.0001 * w.a;
    }
}
// Independent: system K writes Work<K>
template <int K>
void independentWork(World& w, double)
{
    w.view<Work<K>>().each([](Entity, Work<K>& c) { kernel(c, 1.0); });
}
// Chained: system K reads Work<K-1> (one level per system)
template <int K>
void chainedWork(World& w, double)
{
    if constexpr (K == 0)
        w.view<Work<0>>().each([](Entity, Work<0>& c) { kernel(c, 1.0); });
    else
        w.view<const Work<K - 1>, Work<K>>().each([](Entity, const Work<K - 1>& p, Work<K>& c) { kernel(c, p.a); });
}
template <size_t... K>
void registerWork(Registry& r, std::index_sequence<K...>)
{
    (r.registerComponent<Work<int(K)>>(), ...);
}
void workComponents(Registry& r)
{
    registerWork(r, std::make_index_sequence<8>{});
}
template <size_t... K>
void addIndependent(SystemList& l, std::index_sequence<K...>)
{
    (l.add(Phase::Physics, kWorkNames[K], independentWork<int(K)>, RunOn::Host, SystemAccess().view<Work<int(K)>>()),
     ...);
}
template <size_t... K>
void addChained(SystemList& l, std::index_sequence<K...>)
{
    auto access = [](auto k)
    {
        constexpr int i = decltype(k)::value;
        if constexpr (i == 0)
            return SystemAccess().view<Work<0>>();
        else
            return SystemAccess().view<const Work<i - 1>, Work<i>>();
    };
    (l.add(Phase::Physics, kWorkNames[K], chainedWork<int(K)>, RunOn::Host,
           access(std::integral_constant<int, int(K)>{})),
     ...);
}
void independentSystems(SystemList& l)
{
    addIndependent(l, std::make_index_sequence<8>{});
}
void chainedSystems(SystemList& l)
{
    addChained(l, std::make_index_sequence<8>{});
}
template <size_t... K>
void addWork(World& w, Entity e, std::index_sequence<K...>)
{
    (w.add<Work<int(K)>>(e), ...);
}

struct ScheduleRun
{
    double medianMs = 0;
    uint64_t hash   = 0;
};
// The median step time of a world with n entities with all eight components
ScheduleRun scheduleRun(void (*systems)(SystemList&), int n, int threads, bool parallel, int steps)
{
    WorldSetup s;
    s.components       = workComponents;
    s.systems          = systems;
    s.workerThreads    = threads;
    s.parallelSchedule = parallel;
    s.profiling        = false;
    World w(s);
    for (int i = 0; i < n; ++i) addWork(w, w.create(), std::make_index_sequence<8>{});
    w.step(3);
    std::vector<double> ms;
    for (int k = 0; k < steps; ++k)
    {
        Timer t;
        w.step();
        ms.push_back(t.ms());
    }
    return ScheduleRun{median(ms), w.hash()};
}
}  // namespace

// S26c (R-TEST-2): eight declared systems of one phase on the parallel schedule. Independent (one level of eight),
// chained (eight levels: the scheduler's overhead) and tiny (10 entities: the dispatch cost of a level), with the
// serial order and the parallel schedule at 1, 2, 4 and 8 threads; every configuration gives the same World::hash. Not
// pinned (it measures threads). Default (ctest): the independent case at 10^3 entities with 1 and 3 threads.
TEST(EcsBenchmark, ParallelSchedule)
{
    // Each configuration runs twice, in a forward and a reversed order (a counterbalanced ABBA order, so cache,
    // clock and thermal drift do not favour the configurations measured first); the mean of its two medians counts
    if (!fullRun())
    {
        const ScheduleRun one1   = scheduleRun(independentSystems, 1000, 1, true, 5);
        const ScheduleRun three1 = scheduleRun(independentSystems, 1000, 3, true, 5);
        const ScheduleRun three2 = scheduleRun(independentSystems, 1000, 3, true, 5);
        const ScheduleRun one2   = scheduleRun(independentSystems, 1000, 1, true, 5);
        std::printf(
            "ECS benchmark, parallel schedule, 8 independent systems over 1000 entities (ms per step; order 1, 3, 3, "
            "1 threads): 1 thread %.3f / %.3f, 3 threads %.3f / %.3f\n",
            one1.medianMs, one2.medianMs, three1.medianMs, three2.medianMs);
        EXPECT_EQ(one1.hash, three1.hash);
        EXPECT_EQ(one1.hash, one2.hash);
        EXPECT_EQ(three1.hash, three2.hash);
        return;
    }
    struct Case
    {
        const char* name;
        void (*systems)(SystemList&);
        int entities;
        int steps;
    };
    const Case cases[] = {{"independent", independentSystems, 10000, 200},
                          {"chained", chainedSystems, 10000, 200},
                          {"tiny", independentSystems, 10, 2000}};
    // Configuration 0: the serial order; 1-4: the parallel schedule at 1, 2, 4, 8 threads
    const int threadsOf[5] = {1, 1, 2, 4, 8};
    for (const Case& c : cases)
    {
        std::vector<ScheduleRun> runs[5];
        std::string order;
        for (int pass = 0; pass < 2; ++pass)
            for (int k = 0; k < 5; ++k)
            {
                const int cfg = pass == 0 ? k : 4 - k;
                runs[cfg].push_back(scheduleRun(c.systems, c.entities, threadsOf[cfg], cfg != 0, c.steps));
                order += (order.empty() ? "" : ",") + (cfg == 0 ? std::string("S") : std::to_string(threadsOf[cfg]));
            }
        auto ms = [&](int cfg) { return 0.5 * (runs[cfg][0].medianMs + runs[cfg][1].medianMs); };
        std::printf(
            "ECS benchmark, parallel schedule, %s (8 systems, %d entities; ms per step, mean of two medians, order "
            "%s): serial %.4f (%.4f / %.4f)",
            c.name, c.entities, order.c_str(), ms(0), runs[0][0].medianMs, runs[0][1].medianMs);
        for (int cfg = 1; cfg < 5; ++cfg)
        {
            const int threads = threadsOf[cfg];
            std::printf(", %d thread%s %.4f (%.4f / %.4f, %.2fx)", threads, threads == 1 ? "" : "s", ms(cfg),
                        runs[cfg][0].medianMs, runs[cfg][1].medianMs, ms(cfg) / ms(0));
            if (std::string(c.name) == "tiny" && threads == 4)
                std::printf(" [dispatch %.1f us per level]", (ms(cfg) - ms(0)) * 1000.0);
        }
        for (int cfg = 0; cfg < 5; ++cfg)
            for (const ScheduleRun& r : runs[cfg])
                EXPECT_EQ(r.hash, runs[0][0].hash) << c.name << " at " << threadsOf[cfg] << " threads";
        std::printf("\n");
    }
}
