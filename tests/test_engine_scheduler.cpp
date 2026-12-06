/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The parallel system scheduler (S26c, docs/engine_design.md §8.2): the levels of declared systems, results equal to
// the serial order, the routed calls in registration order, exceptions, parallelEach inside a level, the validation
// mode and the exclusive-only gateways.

#include "saiga/engine/components/Parent.h"
#include "saiga/engine/components/Player.h"
#include "saiga/engine/gameplay/Behaviour.h"
#include "saiga/engine/gameplay/GameObject.h"
#include "saiga/engine/world/SystemSchedule.h"
#include "saiga/engine/world/World.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace Saiga;
using namespace Saiga::Engine;

namespace
{
// The test systems run in phase 8, which has no engine systems (phase 4 has the declared player_control and
// character_move, which would join the levels)
constexpr Phase kPhase = Phase::Extract;

enum class SchedComponent : uint8_t
{
    A = kFirstGameComponent,
    B,
    C,
    D,
    Tag,
    G,
    Count
};

template <ComponentId Id>
struct Value
{
    static constexpr ComponentId id   = Id;
    static constexpr uint32_t version = 1;
    double v                          = 0;
    template <class V>
    void visit(V& vis)
    {
        vis("v", v);
    }
};
struct A : Value<ComponentId(SchedComponent::A)>
{
    static constexpr const char* name = "SchedA";
};
struct B : Value<ComponentId(SchedComponent::B)>
{
    static constexpr const char* name = "SchedB";
};
struct C : Value<ComponentId(SchedComponent::C)>
{
    static constexpr const char* name = "SchedC";
};
struct D : Value<ComponentId(SchedComponent::D)>
{
    static constexpr const char* name = "SchedD";
};
struct Tag : Value<ComponentId(SchedComponent::Tag)>
{
    static constexpr const char* name = "SchedTag";
};
struct G : Value<ComponentId(SchedComponent::G)>
{
    static constexpr const char* name = "SchedG";
};

enum class SchedEvent : uint16_t
{
    Value = 64,
    Count
};
struct ValueEvent
{
    static constexpr const char* name = "SchedValueEvent";
    static constexpr EventId id       = EventId(SchedEvent::Value);
    static constexpr uint32_t version = 1;
    Entity entity;
    double v = 0;
    template <class V>
    void visit(V& vis)
    {
        vis("entity", entity);
        vis("v", v);
    }
};

enum class SchedClass : uint16_t
{
    Dummy = kFirstGameClass,
    Count
};
class Dummy final : public GameObject
{
   public:
    static constexpr ClassId id       = ClassId(SchedClass::Dummy);
    static constexpr const char* name = "SchedDummy";
};

void registerComponents(Registry& r)
{
    r.registerComponent<A>();
    r.registerComponent<B>();
    r.registerComponent<C>();
    r.registerComponent<D>();
    r.registerComponent<Tag>();
    r.registerGlobal<G>();
}
void registerEvents(EventRegistry& e)
{
    e.add<ValueEvent>();
}
void registerClasses(ClassList& c)
{
    c.add<Dummy>();
}

void noop(World&, double) {}

// ---- the systems of the worlds below (free functions, R-SYS-1; their behaviour is plain data of the step) ----------

void writeA(World& w, double)
{
    w.view<A>().each([](Entity, A& a) { a.v += 1; });
}
void writeB(World& w, double)
{
    w.view<B>().each([](Entity, B& b) { b.v = b.v * 0.5 + 3; });
}
void readAWriteC(World& w, double)
{
    w.view<const A, C>().each([](Entity, const A& a, C& c) { c.v = a.v * 2 + c.v * 0.25; });
}
void randomD(World& w, double)
{
    w.view<D>().each([&w](Entity, D& d) { d.v += double(w.random().nextU32() % 1000); });
}
void randomTag(World& w, double)
{
    // One draw per step, then adds Tag to every entity with B whose index matches it
    const uint32_t r = w.random().nextU32() % 7;
    w.view<const B>().each(
        [&](Entity e, const B&)
        {
            if (e.index % 7 == r && !w.has<Tag>(e)) w.add<Tag>(e, Tag{{double(r)}});
        });
}
void emitA(World& w, double)
{
    w.view<const A>().each(
        [&w](Entity e, const A& a)
        {
            if (e.index % 10 == 0) w.events.emit(ValueEvent{e, a.v});
        });
}
void emitB(World& w, double)
{
    w.view<const B>().each(
        [&w](Entity e, const B& b)
        {
            if (e.index % 13 == 0) w.events.emit(ValueEvent{e, b.v});
        });
}
void removeTag(World& w, double)
{
    const int parity = int(w.stepIndex() % 2);
    w.view<const Tag>().each(
        [&](Entity e, const Tag& t)
        {
            if (int(t.v) % 2 == parity) w.remove<Tag>(e);
        });
}
void destroyer(World& w, double)
{
    w.view<const A>().each(
        [&w](Entity e, const A& a)
        {
            if (e.index % 17 == 3 && a.v > 6) w.destroy(e);
        });
}
// Exclusive: three new entities per step (so the free list and reuse are part of the result)
void spawner(World& w, double)
{
    for (int i = 0; i < 3; ++i)
    {
        const Entity e = w.create();
        w.add<A>(e, A{{double(i)}});
        w.add<B>(e, B{{1.0}});
        w.add<C>(e);
        w.add<D>(e);
    }
}

std::function<void(SystemList&)> g_systems;
void setupSystems(SystemList& l)
{
    if (g_systems) g_systems(l);
}

WorldSetup schedulerSetup(int threads, bool parallel, std::function<void(SystemList&)> systems)
{
    g_systems = std::move(systems);
    WorldSetup s;
    s.seed             = 7;
    s.workerThreads    = threads;
    s.parallelSchedule = parallel;
    s.components       = registerComponents;
    s.events           = registerEvents;
    s.classes          = registerClasses;
    s.systems          = setupSystems;
    return s;
}

void populate(World& w, int n)
{
    for (int i = 0; i < n; ++i)
    {
        const Entity e = w.create();
        w.add<A>(e, A{{double(i % 5)}});
        w.add<B>(e, B{{double(i % 3)}});
        w.add<C>(e);
        w.add<D>(e);
    }
}

// What a step leaves behind: the hash, the structural records and the pending events in emit order
struct StepRecord
{
    uint64_t hash = 0;
    std::vector<std::string> records;
    std::vector<std::string> events;
    bool operator==(const StepRecord& o) const { return hash == o.hash && records == o.records && events == o.events; }
};

std::vector<StepRecord> runSteps(World& w, int steps)
{
    const int consumer = w.structuralLog().addConsumer();
    std::vector<StepRecord> out;
    for (int k = 0; k < steps; ++k)
    {
        w.step();
        StepRecord r;
        r.hash = w.hash();
        w.structuralLog().consume(consumer,
                                  [&](const StructuralLog::Record& rec)
                                  {
                                      r.records.push_back(std::to_string(rec.entity.index) + "." +
                                                          std::to_string(rec.entity.generation) + ":" +
                                                          std::to_string(rec.component) + (rec.added ? "+" : "-"));
                                  });
        const auto& q = static_cast<const EventQueue<ValueEvent>&>(*w.events.find(ValueEvent::id));
        for (const ValueEvent& e : q.pending)
            r.events.push_back(std::to_string(e.entity.index) + "=" + std::to_string(e.v));
        out.push_back(std::move(r));
    }
    return out;
}

void resultSystems(SystemList& l)
{
    l.add(kPhase, "writeA", writeA, RunOn::Host, SystemAccess().view<A>());
    l.add(kPhase, "writeB", writeB, RunOn::Host, SystemAccess().view<B>());
    l.add(kPhase, "readAWriteC", readAWriteC, RunOn::Host, SystemAccess().view<const A, C>());
    l.add(kPhase, "randomD", randomD, RunOn::Host, SystemAccess().view<D>().writes(SystemResource::Random));
    l.add(kPhase, "randomTag", randomTag, RunOn::Host, SystemAccess().view<const B>().writes(SystemResource::Random));
    l.add(kPhase, "emitA", emitA, RunOn::Host, SystemAccess().view<const A>());
    l.add(kPhase, "emitB", emitB, RunOn::Host, SystemAccess().view<const B>());
    l.add(kPhase, "removeTag", removeTag, RunOn::Host, SystemAccess().view<const Tag>());
    l.add(kPhase, "destroyer", destroyer, RunOn::Host, SystemAccess().view<const A>());
    l.add(Phase::Physics, "spawner", spawner);
}

std::vector<std::vector<uint32_t>> levelsOf(const PhaseSchedule& s)
{
    std::vector<std::vector<uint32_t>> out;
    for (const ScheduleLevel& l : s.levels) out.push_back(l.systems);
    return out;
}
using Levels = std::vector<std::vector<uint32_t>>;

}  // namespace

TEST(Schedule, Levels)
{
    SystemList l;
    // 0, 1: read/read of A share a level; 2: writes A (conflicts with both); 3: writes B (free of 2); 4: an exclusive
    // barrier; 5: reads the Terrain resource, 6: writes it (conflict); 7: reads A (after 6, free of it)
    l.add(kPhase, "r0", noop, RunOn::Host, SystemAccess().view<const A>());
    l.add(kPhase, "r1", noop, RunOn::Host, SystemAccess().reads<A>());
    l.add(kPhase, "w2", noop, RunOn::Host, SystemAccess().view<A>());
    l.add(kPhase, "w3", noop, RunOn::Host, SystemAccess().writes<B>());
    l.add(kPhase, "x4", noop, RunOn::Host);
    l.add(kPhase, "t5", noop, RunOn::Host, SystemAccess().reads(SystemResource::Terrain));
    l.add(kPhase, "t6", noop, RunOn::Host, SystemAccess().writes(SystemResource::Terrain));
    l.add(kPhase, "r7", noop, RunOn::Host, SystemAccess().view<const A>());
    const PhaseSchedule s = buildPhaseSchedule(l.systems(kPhase), RunOn::Client);
    EXPECT_EQ(levelsOf(s), (Levels{{0, 1}, {2, 3}, {4}, {5}, {6, 7}}));
    EXPECT_TRUE(s.levels[2].exclusive);
    EXPECT_FALSE(s.levels[0].exclusive);

    // Write/write of one component conflicts; two writes of different components do not
    EXPECT_TRUE(SystemAccess().writes<A>().conflictsWith(SystemAccess().view<A>()));
    EXPECT_FALSE(SystemAccess().writes<A>().conflictsWith(SystemAccess().writes<B>()));
    EXPECT_TRUE(
        SystemAccess().writes(SystemResource::Random).conflictsWith(SystemAccess().reads(SystemResource::Random)));
    EXPECT_FALSE(
        SystemAccess().reads(SystemResource::Random).conflictsWith(SystemAccess().reads(SystemResource::Random)));

    // Monotone: A, B conflicting and C free give {A}, {B, C}, never {A, C}, {B} (no hoisting)
    SystemList m;
    m.add(kPhase, "A", noop, RunOn::Host, SystemAccess().view<A>());
    m.add(kPhase, "B", noop, RunOn::Host, SystemAccess().view<const A, Tag>());
    m.add(kPhase, "C", noop, RunOn::Host, SystemAccess().view<const B>());
    EXPECT_EQ(levelsOf(buildPhaseSchedule(m.systems(kPhase), RunOn::Client)), (Levels{{0}, {1, 2}}));

    // RunOn filtering: the host leaves out the Client systems, a client the Host ones
    SystemList r;
    r.add(kPhase, "h", noop, RunOn::Host, SystemAccess().view<A>());
    r.add(kPhase, "c", noop, RunOn::Client, SystemAccess().view<A>());
    r.add(kPhase, "b", noop, RunOn::Both, SystemAccess().view<B>());
    EXPECT_EQ(levelsOf(buildPhaseSchedule(r.systems(kPhase), RunOn::Client)), (Levels{{0, 2}}));
    EXPECT_EQ(levelsOf(buildPhaseSchedule(r.systems(kPhase), RunOn::Host)), (Levels{{1, 2}}));
}

namespace
{
Entity g_target;
void writeAOnly(World& w, double)
{
    w.view<A>().each([](Entity, A& a) { a.v += 1; });
}
// B (conflicts with A on A): removes Tag from the target
void removeTargetTag(World& w, double)
{
    w.view<const A>().each(
        [&w](Entity e, const A&)
        {
            if (e == g_target && w.has<Tag>(e)) w.remove<Tag>(e);
        });
}
// C (free): adds Tag back to the target (refused if it were replayed before B's remove)
void addTargetTag(World& w, double)
{
    w.view<const B>().each(
        [&w](Entity e, const B&)
        {
            if (e == g_target) w.add<Tag>(e, Tag{{double(w.stepIndex())}});
        });
}
}  // namespace

// Hoisting C above B would replay C's add before B's remove: the add would be refused (already has Tag). Monotone
// levels keep the serial replay order.
TEST(Schedule, MonotoneLevelsKeepRemoveBeforeAdd)
{
    auto systems = [](SystemList& l)
    {
        l.add(kPhase, "A", writeAOnly, RunOn::Host, SystemAccess().view<A>());
        l.add(kPhase, "B", removeTargetTag, RunOn::Host, SystemAccess().view<const A>().reads<Tag>());
        l.add(kPhase, "C", addTargetTag, RunOn::Host, SystemAccess().view<const B>());
    };
    std::vector<std::vector<StepRecord>> results;
    for (int threads : {1, 4})
    {
        World w(schedulerSetup(threads, true, systems));
        EXPECT_EQ(levelsOf(w.schedule(kPhase)), (Levels{{0}, {1, 2}}));
        populate(w, 50);
        g_target = Entity{};
        w.registry().view<const A>().each(
            [](Entity e, const A&)
            {
                if (!g_target.valid()) g_target = e;
            });
        w.add<Tag>(g_target, Tag{{-1.0}});
        results.push_back(runSteps(w, 5));
        EXPECT_TRUE(w.has<Tag>(g_target));
        EXPECT_EQ(w.read<Tag>(g_target).v, 4.0);  // added in the last step (step index 4)
    }
    EXPECT_EQ(results[0], results[1]);
}

TEST(Schedule, ResultEqualsSerial)
{
    // The serial loop with 1 thread, the serial order at 4 threads (flag off), the parallel schedule at 4 threads
    std::vector<std::vector<StepRecord>> results;
    for (auto [threads, parallel] : {std::pair<int, bool>{1, true}, {4, false}, {4, true}})
    {
        World w(schedulerSetup(threads, parallel, resultSystems));
        populate(w, 300);
        results.push_back(runSteps(w, 20));
        if (threads == 4 && parallel)
        {
            // Levels {writeA, writeB}, {readAWriteC, randomD}, {randomTag, emitA, emitB, removeTag, destroyer}
            EXPECT_EQ(levelsOf(w.schedule(kPhase)), (Levels{{0, 1}, {2, 3}, {4, 5, 6, 7, 8}}));
            double levels     = 0;
            const auto report = w.profiler().report();
            for (const auto& c : report["counters"].array_items())
                if (c["counter"].string_value() == "schedule.levels") levels = c["avg"].number_value();
            EXPECT_EQ(levels, 3);
        }
    }
    ASSERT_EQ(results[0].size(), 20u);
    for (size_t k = 0; k < results[0].size(); ++k)
    {
        EXPECT_EQ(results[0][k].hash, results[1][k].hash) << "step " << k;
        EXPECT_EQ(results[0][k].hash, results[2][k].hash) << "step " << k;
        EXPECT_EQ(results[0][k].records, results[2][k].records) << "step " << k;
        EXPECT_EQ(results[0][k].events, results[2][k].events) << "step " << k;
    }
    // The run did something: events, structural changes and destroys
    EXPECT_FALSE(results[0][3].events.empty());
    EXPECT_FALSE(results[0][3].records.empty());
}

namespace
{
std::vector<Entity> g_entities;
void addTagFirstHalf(World& w, double)
{
    w.view<const A>().each(
        [&w](Entity e, const A&)
        {
            for (size_t i = 0; i < 10; ++i)
                if (e == g_entities[i]) w.add<Tag>(e);
        });
    w.destroy(g_entities[20]);
}
void addTagSecondHalf(World& w, double)
{
    w.view<const B>().each(
        [&w](Entity e, const B&)
        {
            for (size_t i = 10; i < 20; ++i)
                if (e == g_entities[i]) w.add<Tag>(e);
        });
    w.destroy(g_entities[20]);
}
}  // namespace

// The routed calls of two concurrent systems reach the flush in the serial order: the second destroy of one entity is
// dropped exactly as serially (the destroy record appears once, after the first system's adds)
TEST(Schedule, CommandsInRegistrationOrder)
{
    auto systems = [](SystemList& l)
    {
        l.add(kPhase, "first", addTagFirstHalf, RunOn::Host, SystemAccess().view<const A>());
        l.add(kPhase, "second", addTagSecondHalf, RunOn::Host, SystemAccess().view<const B>());
    };
    std::vector<std::vector<StepRecord>> results;
    for (int threads : {1, 4})
    {
        World w(schedulerSetup(threads, true, systems));
        EXPECT_EQ(levelsOf(w.schedule(kPhase)), (Levels{{0, 1}}));
        populate(w, 40);
        g_entities.clear();
        w.registry().view<const A>().each([](Entity e, const A&) { g_entities.push_back(e); });
        std::sort(g_entities.begin(), g_entities.end());
        results.push_back(runSteps(w, 1));
        const std::vector<std::string>& rec = results.back()[0].records;
        // The serial order: the first system's 10 adds of Tag and its destroy of entity 20 (its 4 components and the
        // entity: 5 records), then the second system's 10 adds; its destroy of the same entity is dropped
        auto tagAdd = [](Entity e)
        { return std::to_string(e.index) + "." + std::to_string(e.generation) + ":" + std::to_string(Tag::id) + "+"; };
        ASSERT_EQ(rec.size(), 25u);
        for (size_t i = 0; i < 10; ++i) EXPECT_EQ(rec[i], tagAdd(g_entities[i]));
        for (size_t i = 10; i < 15; ++i) EXPECT_EQ(rec[i].back(), '-') << rec[i];
        EXPECT_EQ(rec[10], std::to_string(g_entities[20].index) + ".0:0-");  // the entity record first
        for (size_t i = 10; i < 20; ++i) EXPECT_EQ(rec[i + 5], tagAdd(g_entities[i]));
        EXPECT_FALSE(w.alive(g_entities[20]));
    }
    EXPECT_EQ(results[0], results[1]);
}

namespace
{
void throwFirst(World& w, double)
{
    w.view<const A>().each([&w](Entity e, const A&) { w.add<Tag>(e); });
    throw std::runtime_error("first");
}
void throwSecond(World& w, double)
{
    w.view<const B>().each([&w](Entity e, const B&) { w.events.emit(ValueEvent{e, 1}); });
    throw std::runtime_error("second");
}
}  // namespace

TEST(Schedule, ExceptionLowestIndex)
{
    auto systems = [](SystemList& l)
    {
        l.add(kPhase, "first", throwFirst, RunOn::Host, SystemAccess().view<const A>());
        l.add(kPhase, "second", throwSecond, RunOn::Host, SystemAccess().view<const B>());
    };
    World w(schedulerSetup(4, true, systems));
    populate(w, 100);
    const uint64_t before = w.hash();
    for (int attempt = 0; attempt < 3; ++attempt)
    {
        try
        {
            w.step();
            ADD_FAILURE() << "the step did not throw";
        }
        catch (const std::runtime_error& e)
        {
            EXPECT_EQ(std::string(e.what()), "first");
        }
        // The step aborted: no deferred call was applied, the step index did not advance
        EXPECT_EQ(w.stepIndex(), 0u);
        EXPECT_EQ(w.registry().view<const Tag>().count(), 0u);
        EXPECT_EQ(w.hash(), before);
    }
}

namespace
{
void parallelWriteA(World& w, double)
{
    w.view<A>().parallelEach([](Entity, A& a) { a.v = a.v * 1.5 + 1; }, 16);
}
// Concurrent with parallelWriteA: random() and emit must not see parallelWriteA's parallelEach
void randomAndEmit(World& w, double)
{
    w.view<const B>().each(
        [&w](Entity e, const B& b)
        {
            if (e.index % 5 == 0) w.events.emit(ValueEvent{e, b.v + double(w.random().nextU32() % 100)});
        });
}
}  // namespace

TEST(Schedule, ParallelEachInsideLevel)
{
    auto systems = [](SystemList& l)
    {
        l.add(kPhase, "parallelWriteA", parallelWriteA, RunOn::Host, SystemAccess().view<A>());
        l.add(kPhase, "randomAndEmit", randomAndEmit, RunOn::Host,
              SystemAccess().view<const B>().writes(SystemResource::Random));
    };
    std::vector<std::vector<StepRecord>> results;
    for (int threads : {1, 4})
    {
        World w(schedulerSetup(threads, true, systems));
        EXPECT_EQ(levelsOf(w.schedule(kPhase)), (Levels{{0, 1}}));
        populate(w, 300);
        results.push_back(runSteps(w, 10));
    }
    EXPECT_EQ(results[0], results[1]);
}

namespace
{
// Undeclared systems only: the serial loop (each system a level of its own)
void exclusiveWrite(World& w, double)
{
    w.view<A, const B>().each([](Entity, A& a, const B& b) { a.v += b.v; });
}
void exclusiveRandom(World& w, double)
{
    w.view<D>().each([&w](Entity, D& d) { d.v = double(w.random().nextU32() % 10); });
}
}  // namespace

TEST(Schedule, ExclusiveUnchanged)
{
    auto systems = [](SystemList& l)
    {
        l.add(kPhase, "exclusiveWrite", exclusiveWrite);
        l.add(kPhase, "exclusiveRandom", exclusiveRandom);
        l.add(Phase::Physics, "spawner", spawner);
    };
    std::vector<std::vector<StepRecord>> results;
    std::vector<std::vector<std::string>> scopes;
    for (int threads : {1, 4})
    {
        World w(schedulerSetup(threads, true, systems));
        for (const ScheduleLevel& level : w.schedule(kPhase).levels) EXPECT_TRUE(level.exclusive);
        populate(w, 200);
        results.push_back(runSteps(w, 8));
        std::vector<std::string> names;
        // The profile's scopes (a flat list of paths; the times differ, the system scopes must not)
        const json11::Json report = w.profiler().report();
        for (const auto& sc : report["scopes"].array_items()) names.push_back(sc["scope"].string_value());
        scopes.push_back(names);
    }
    EXPECT_EQ(results[0], results[1]);
    EXPECT_EQ(scopes[0], scopes[1]);
}

namespace
{
void declaredReadOfDeclaredRead(World& w, double)
{
    w.view<A>().each([&w](Entity e, A& a) { a.v += w.read<B>(e).v; });
    // const C reads through tryRead too
    w.view<const A>().each([&w](Entity e, const A&) { (void)w.tryRead<B>(e); });
}
}  // namespace

// Regression guard: read<T> forwarded to get<T> (a write) before S26c; a declared read must pass
TEST(Schedule, ReadOfADeclaredReadPasses)
{
    auto systems = [](SystemList& l)
    { l.add(kPhase, "reader", declaredReadOfDeclaredRead, RunOn::Host, SystemAccess().view<A>().reads<B>()); };
    World w(schedulerSetup(1, true, systems));
    populate(w, 20);
    w.step(2);
    EXPECT_EQ(w.stepIndex(), 2u);
}

namespace
{
Entity s_playerRoot, s_plainRoot;
std::atomic<int> s_playerRootAnswers{0};
void askPlayerRoot(World& w, double)
{
    for (int i = 0; i < 50; ++i)
        if (w.isPlayerRoot(s_playerRoot) && !w.isPlayerRoot(s_plainRoot)) s_playerRootAnswers++;
}
}  // namespace

// Regression (CodeRabbit #112): isPlayerRoot in declared systems of one concurrent level rebuilt the shared link cache
// of collectSubtree at the same time after a reparent changed a child count; a declared system now rebuilds into its
// own links (the answers stay right; TSAN builds see no race)
TEST(Schedule, IsPlayerRootInConcurrentSystems)
{
    auto systems = [](SystemList& l)
    {
        const SystemAccess access = SystemAccess().reads<Parent>().reads<Player>();
        for (const char* name : {"ask_a", "ask_b", "ask_c"}) l.add(kPhase, name, askPlayerRoot, RunOn::Host, access);
    };
    World w(schedulerSetup(4, true, systems));
    s_playerRoot = w.create();
    s_plainRoot  = w.create();
    std::vector<Entity> children;
    for (int i = 0; i < 4; ++i)
    {
        children.push_back(w.create());
        w.add<Parent>(children.back(), Parent{i < 2 ? s_playerRoot : s_plainRoot});
    }
    w.add<Player>(children[0]);
    s_playerRootAnswers = 0;
    w.step();
    EXPECT_EQ(s_playerRootAnswers.load(), 150);
    // A reparent changes both roots' child counts: the cached links no longer match
    w.remove<Parent>(children[1]);
    w.add<Parent>(children[1], Parent{s_plainRoot});
    s_playerRootAnswers = 0;
    w.step();
    EXPECT_EQ(s_playerRootAnswers.load(), 150);
}

// ---- death tests: validation with 1 worker thread (no concurrency needed), the exclusive-only gateways --------------

namespace
{
// The helpers of the validation death tests only exist with asserts (unused functions are errors with
// -Werror and SAIGA_ASSERTS=OFF; CodeRabbit #112)
#ifdef SAIGA_ASSERTS
void undeclaredViewWrite(World& w, double)
{
    w.view<A>().each([](Entity, A& a) { a.v = 1; });
}
void undeclaredRead(World& w, double)
{
    w.view<const A>().each([&w](Entity e, const A&) { (void)w.read<B>(e); });
}
void undeclaredReadGlobal(World& w, double)
{
    (void)w.readGlobal<G>();
}
void undeclaredRandom(World& w, double)
{
    (void)w.random().nextU32();
}
#endif
void spawnInDeclared(World& w, double)
{
    w.spawn<Dummy>(Vec3(0, 0, 0));
}
void createInDeclared(World& w, double)
{
    (void)w.create();
}
void registryInDeclared(World& w, double)
{
    (void)w.registry();
}
#ifdef SAIGA_ASSERTS
void addInsideParallelEach(World& w, double)
{
    w.view<const A>().parallelEach([&w](Entity e, const A&) { w.add<Tag>(e); }, 4);
}
#endif

World* s_otherWorld = nullptr;
Entity s_otherEntity;
void destroyInOtherWorld(World&, double)
{
    s_otherWorld->destroy(s_otherEntity);
}
#ifdef SAIGA_ASSERTS
View<A>* s_outsideView = nullptr;
void iterateOutsideView(World&, double)
{
    s_outsideView->each([](Entity, A& a) { a.v = 2; });
}
#endif

void runDeclared(SystemFn fn, const SystemAccess& access, int threads = 1)
{
    static SystemFn s_fn;
    static SystemAccess s_access;
    s_fn     = fn;
    s_access = access;
    World w(
        schedulerSetup(threads, true, [](SystemList& l) { l.add(kPhase, "declared", s_fn, RunOn::Host, s_access); }));
    populate(w, 20);
    w.step();
}
}  // namespace

#ifdef SAIGA_ASSERTS
TEST(ScheduleDeathTest, UndeclaredAccess)
{
    EXPECT_DEATH(runDeclared(undeclaredViewWrite, SystemAccess().view<const A>()),
                 "declared: view writes SchedA, not declared \\(SystemAccess::view<SchedA>\\)");
    EXPECT_DEATH(runDeclared(undeclaredRead, SystemAccess().view<const A>()),
                 "declared: read reads SchedB, not declared \\(SystemAccess::reads<SchedB>\\)");
    // The component is declared, the state-entity lookup (Globals) is not
    EXPECT_DEATH(runDeclared(undeclaredReadGlobal, SystemAccess().reads<G>()),
                 "declared: readGlobal reads Globals, not declared");
    EXPECT_DEATH(runDeclared(undeclaredRandom, SystemAccess().view<const A>()),
                 "declared: random writes Random, not declared");
}

// CodeRabbit #112: a view made outside the declared system (here before the step) was checked only at creation; its
// iteration inside the system must be checked too
TEST(ScheduleDeathTest, ViewMadeOutsideIsCheckedWhenIterated)
{
    auto run = []()
    {
        World w(
            schedulerSetup(1, true, [](SystemList& l)
                           { l.add(kPhase, "declared", iterateOutsideView, RunOn::Host, SystemAccess().reads<A>()); }));
        populate(w, 20);
        View<A> v(w.registry());
        s_outsideView = &v;
        w.step();
    };
    EXPECT_DEATH(run(), "declared: view writes SchedA, not declared");
}

// The task's AccessCheck and the global parallelEach depth: an add in a parallelEach body of a declared system that is
// alone in its level (the body runs on the pool's workers too) asserts as in an exclusive system (item 6)
TEST(ScheduleDeathTest, AddInsideParallelEach)
{
    EXPECT_DEATH(runDeclared(addInsideParallelEach, SystemAccess().view<const A>(), 4), "add inside parallelEach");
}
#endif

// SAIGA_EXIT_ERROR in every build
TEST(ScheduleDeathTest, ExclusiveOnlyGateways)
{
    EXPECT_DEATH(runDeclared(spawnInDeclared, SystemAccess().view<const A>()),
                 "spawn in the declared system declared: register it exclusive");
    EXPECT_DEATH(runDeclared(createInDeclared, SystemAccess().view<const A>()),
                 "create in the declared system declared: register it exclusive");
    EXPECT_DEATH(runDeclared(registryInDeclared, SystemAccess().view<const A>()),
                 "registry in the declared system declared: register it exclusive");
}

// CodeRabbit #112: a routed call (destroy) on another World was deferred into the task and replayed on the task's own
// World; it stops the program instead
TEST(ScheduleDeathTest, RoutedCallOnAnotherWorld)
{
    auto run = []()
    {
        World other(schedulerSetup(1, true, [](SystemList&) {}));
        s_otherWorld  = &other;
        s_otherEntity = other.create();
        runDeclared(destroyInOtherWorld, SystemAccess().view<const A>());
    };
    EXPECT_DEATH(run(), "destroy on another World in the declared system declared: register it exclusive");
}
