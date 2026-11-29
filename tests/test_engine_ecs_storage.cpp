/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The ECS storage of S26b (docs/stages/S26b_ecs_performance.plan.md): destroy order, the derived component masks, the
// view order against a reference model of the pools, and the Transform change tracking against full scans.

#include "saiga/core/util/BitOps.h"
#include "saiga/engine/core/JobPool.h"
#include "saiga/engine/core/Rng.h"
#include "saiga/engine/ecs/Registry.h"
#include "saiga/engine/world/World.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <map>
#include <string>
#include <vector>

using namespace Saiga;
using namespace Saiga::Engine;

namespace
{
// ---- components whose destructors record the destroy order --------------------------------------------------------

std::vector<int> g_destroyed;
// has() of the four recorders, seen from each destructor: [destroyed id] -> {has 1, has 63, has 64, has 200}
std::map<int, std::vector<bool>> g_seen;
Registry* g_registry = nullptr;
Entity g_entity;

constexpr const char* kRecorderNames[] = {"Recorder1", "Recorder63", "Recorder64", "Recorder200"};
constexpr int kRecorderIds[]           = {1, 63, 64, 200};

template <int Slot>
struct Recorder
{
    static constexpr const char* name = kRecorderNames[Slot];
    static constexpr ComponentId id   = ComponentId(kRecorderIds[Slot]);
    static constexpr uint32_t version = 1;
    bool armed                        = false;
    Recorder()                        = default;
    Recorder(Recorder&& o) noexcept : armed(o.armed) { o.armed = false; }
    Recorder& operator=(Recorder&& o) noexcept
    {
        armed   = o.armed;
        o.armed = false;
        return *this;
    }
    ~Recorder()
    {
        if (!armed || !g_registry) return;
        g_destroyed.push_back(int(id));
        std::vector<bool> has;
        for (int other : kRecorderIds) has.push_back(g_registry->hasId(g_entity, ComponentId(other)));
        g_seen[int(id)] = has;
    }
    template <class V>
    void visit(V&)
    {
    }
};

// A component whose move assignment records has() of g_entity (what a resource released by the assignment would see)
std::vector<bool> g_assignSaw;
struct Releaser
{
    static constexpr const char* name = "StorageReleaser";
    static constexpr ComponentId id   = ComponentId(kFirstGameComponent + 3);
    static constexpr uint32_t version = 1;
    int value                         = 0;
    Releaser()                        = default;
    Releaser(Releaser&& o) noexcept : value(o.value) {}
    Releaser& operator=(Releaser&& o) noexcept
    {
        if (g_registry) g_assignSaw.push_back(g_registry->hasId(g_entity, id));
        value = o.value;
        return *this;
    }
    template <class V>
    void visit(V& v)
    {
        v("value", value);
    }
};

// ---- the test components of the reference model --------------------------------------------------------------------

struct Health
{
    static constexpr const char* name = "StorageHealth";
    static constexpr ComponentId id   = ComponentId(kFirstGameComponent);
    static constexpr uint32_t version = 1;
    double hp                         = 100;
    template <class V>
    void visit(V& v)
    {
        v("hp", hp);
    }
};
struct Velocity
{
    static constexpr const char* name = "StorageVelocity";
    static constexpr ComponentId id   = ComponentId(kFirstGameComponent + 1);
    static constexpr uint32_t version = 1;
    Vec3 v                            = Vec3::Zero();
    template <class V>
    void visit(V& vis)
    {
        vis("v", v);
    }
};
struct Tag
{
    static constexpr const char* name = "StorageTag";
    static constexpr ComponentId id   = ComponentId(kFirstGameComponent + 2);
    static constexpr uint32_t version = 1;
    template <class V>
    void visit(V&)
    {
    }
};

// A pool of the reference model: the dense order of swap-and-pop
struct RefPool
{
    std::vector<uint32_t> dense;
    std::map<uint32_t, size_t> pos;
    bool has(uint32_t i) const { return pos.count(i) != 0; }
    void add(uint32_t i)
    {
        pos[i] = dense.size();
        dense.push_back(i);
    }
    void remove(uint32_t i)
    {
        const size_t p    = pos.at(i);
        const uint32_t lt = dense.back();
        dense[p]          = lt;
        pos[lt]           = p;
        dense.pop_back();
        pos.erase(i);
    }
};

struct TestOwners final : OwnerTable
{
    std::vector<uint8_t> owners;
    const std::vector<uint8_t>& table() const override { return owners; }
};

// The reference model: the alive entities, their flags and the three pools
struct Reference
{
    std::map<uint32_t, Entity> alive;  // by index (ascending: the slot order)
    std::map<uint32_t, uint8_t> flags;
    RefPool health, velocity, tag;
    RefPool* pool(int c) { return c == 0 ? &health : c == 1 ? &velocity : &tag; }

    // The candidates of a view over pools (the first of the smallest drives), filtered by membership and flags
    std::vector<uint32_t> view(std::vector<RefPool*> pools, uint8_t required,
                               const std::vector<uint8_t>* owners = nullptr, uint8_t peer = 0) const
    {
        const RefPool* driving = pools[0];
        for (const RefPool* p : pools)
            if (p->dense.size() < driving->dense.size()) driving = p;
        std::vector<uint32_t> out;
        for (uint32_t i : driving->dense)
        {
            bool ok = (flags.at(i) & required) == required;
            for (const RefPool* p : pools) ok = ok && p->has(i);
            if (owners) ok = ok && (i < owners->size() ? (*owners)[i] : uint8_t(0)) == peer;
            if (ok) out.push_back(i);
        }
        return out;
    }
    std::vector<uint32_t> slotView(uint8_t required) const
    {
        std::vector<uint32_t> out;
        for (auto& a : alive)
            if ((flags.at(a.first) & required) == required) out.push_back(a.first);
        return out;
    }
};

// The entity indices a view visits; an entity whose component references are not the registry's (a wrong dense
// position or page) is reported as kWrongComponent
constexpr uint32_t kWrongComponent = 0xFFFFFFFFu;
template <class... C>
std::vector<uint32_t> order(Registry& r, View<C...>&& view)
{
    std::vector<uint32_t> out;
    view.each(
        [&](Entity e, C&... c)
        {
            const bool same = ((&c == &r.read<std::remove_cv_t<C>>(e)) && ...);
            out.push_back(same ? e.index : kWrongComponent);
        });
    return out;
}

void registerModel(Registry& r)
{
    r.registerComponent<Health>();
    r.registerComponent<Velocity>();
    r.registerComponent<Tag>();
}
}  // namespace

// The destructors run in ascending ID order; a component leaves its pool before its destructor runs (it and every
// earlier component are gone, the later ones are still there). Guards the set-bit walk of Registry::destroy.
TEST(EcsStorage, DestroyRunsDestructorsInIdOrder)
{
    Registry r;
    r.registerComponent<Recorder<0>>();
    r.registerComponent<Recorder<1>>();
    r.registerComponent<Recorder<2>>();
    r.registerComponent<Recorder<3>>();
    const Entity other = r.create();
    const Entity e     = r.create();
    // Added in another order than the IDs (pools 1 and 200 also hold the other entity)
    r.add<Recorder<0>>(other);
    r.add<Recorder<3>>(other);
    r.add<Recorder<3>>(e);
    r.add<Recorder<1>>(e);
    r.add<Recorder<0>>(e);
    r.add<Recorder<2>>(e);
    r.get<Recorder<0>>(e).armed = r.get<Recorder<1>>(e).armed = true;
    r.get<Recorder<2>>(e).armed = r.get<Recorder<3>>(e).armed = true;
    g_destroyed.clear();
    g_seen.clear();
    g_registry = &r;
    g_entity   = e;
    r.destroy(e);
    g_registry = nullptr;
    EXPECT_EQ(g_destroyed, (std::vector<int>{1, 63, 64, 200}));
    EXPECT_EQ(g_seen[1], (std::vector<bool>{false, true, true, true}));
    EXPECT_EQ(g_seen[63], (std::vector<bool>{false, false, true, true}));
    EXPECT_EQ(g_seen[64], (std::vector<bool>{false, false, false, true}));
    EXPECT_EQ(g_seen[200], (std::vector<bool>{false, false, false, false}));
    EXPECT_TRUE(r.has<Recorder<0>>(other));
    EXPECT_TRUE(r.has<Recorder<3>>(other));
}

// remove<T> of a component that is not the pool's last: the membership is gone before the last component is moved over
// it (CodeRabbit on S26b: the move assignment ran while has() was still true)
TEST(EcsStorage, RemoveClearsMembershipBeforeTheMove)
{
    Registry r;
    r.registerComponent<Releaser>();
    const Entity a = r.create();
    const Entity b = r.create();
    r.add<Releaser>(a);
    r.add<Releaser>(b);
    r.get<Releaser>(a).value = 1;
    r.get<Releaser>(b).value = 2;
    g_assignSaw.clear();
    g_registry = &r;
    g_entity   = a;
    r.remove<Releaser>(a);
    g_registry = nullptr;
    EXPECT_EQ(g_assignSaw, (std::vector<bool>{false}));
    EXPECT_FALSE(r.has<Releaser>(a));
    EXPECT_EQ(r.read<Releaser>(b).value, 2);
}

// ~Registry: every pool's memberships go first and every pool is alive while the components are destroyed (CodeRabbit
// on S26b: the member destructors destroyed the pools one by one, and a destructor's has() read a destroyed pool)
TEST(EcsStorage, RegistryDestructorKeepsThePoolsAlive)
{
    g_destroyed.clear();
    g_seen.clear();
    {
        Registry r;
        r.registerComponent<Recorder<0>>();
        r.registerComponent<Recorder<3>>();
        const Entity e = r.create();
        r.add<Recorder<0>>(e);
        r.add<Recorder<3>>(e);
        r.get<Recorder<0>>(e).armed = r.get<Recorder<3>>(e).armed = true;
        g_registry                                                = &r;
        g_entity                                                  = e;
    }
    g_registry = nullptr;
    EXPECT_EQ(g_destroyed, (std::vector<int>{1, 200}));
    EXPECT_EQ(g_seen[1], (std::vector<bool>(4, false)));
    EXPECT_EQ(g_seen[200], (std::vector<bool>(4, false)));
}

// The World's structural log of a destroy: Transform first, then the components in ascending ID order (not the order
// they were added in)
TEST(EcsStorage, WorldDestroyLogsRecordsInIdOrder)
{
    WorldSetup setup;
    setup.components = registerModel;
    World w(setup);
    StructuralLog& log = w.structuralLog();
    const Entity e     = w.create();
    w.add<Tag>(e);
    w.add<Health>(e);
    w.add<Velocity>(e);
    const int cursor = log.addConsumer();
    w.destroy(e);
    std::vector<ComponentId> removed;
    log.consume(cursor,
                [&](const StructuralLog::Record& rec)
                {
                    EXPECT_FALSE(rec.added);
                    EXPECT_EQ(rec.entity, e);
                    removed.push_back(rec.component);
                });
    EXPECT_EQ(removed, (std::vector<ComponentId>{Transform::id, Health::id, Velocity::id, Tag::id}));
}

// entityMask, hasId and hasAll are derived from the pools (no mask is stored per entity)
TEST(EcsStorage, MasksAreDerivedFromThePools)
{
    Registry r;
    registerModel(r);
    const Entity e = r.create();
    r.add<Velocity>(e);
    r.add<Tag>(e);
    ComponentMask expected;
    expected.set(Transform::id);
    expected.set(Velocity::id);
    expected.set(Tag::id);
    EXPECT_EQ(r.entityMask(e), expected);
    EXPECT_EQ(r.entityMask(e).count(), 3);
    EXPECT_TRUE(r.hasId(e, Transform::id));
    EXPECT_FALSE(r.hasId(e, Health::id));
    EXPECT_FALSE(r.hasId(e, ComponentId(200)));  // not registered
    EXPECT_TRUE(r.hasAll(e, expected));
    expected.set(Health::id);
    EXPECT_FALSE(r.hasAll(e, expected));
    ComponentMask unregistered;
    unregistered.set(ComponentId(200));
    EXPECT_FALSE(r.hasAll(e, unregistered));
    EXPECT_TRUE(r.hasAll(e, ComponentMask()));
    std::vector<ComponentId> ids;
    r.entityMask(e).forEachSet([&](ComponentId id) { ids.push_back(id); });
    EXPECT_EQ(ids, (std::vector<ComponentId>{Transform::id, Velocity::id, Tag::id}));
    r.remove<Velocity>(e);
    EXPECT_FALSE(r.has<Velocity>(e));
    EXPECT_EQ(r.entityMask(e).count(), 2);
}

// Paged component storage: references to existing components stay valid while the pool grows (S26b: pages of 1024
// elements), and the values survive swap-and-pop across page borders
TEST(EcsStorage, PoolGrowthKeepsReferencesAcrossPages)
{
    Registry r;
    registerModel(r);
    std::vector<Entity> e;
    e.push_back(r.create());
    r.add<Health>(e[0], 7.0);
    const Health* first = &r.read<Health>(e[0]);
    for (int i = 1; i < 3000; ++i)
    {
        e.push_back(r.create());
        r.add<Health>(e.back(), double(i));
    }
    EXPECT_EQ(first, &r.read<Health>(e[0]));
    // Remove across the page borders: the last element moves into each gap
    for (int i = 0; i < 3000; i += 3) r.remove<Health>(e[size_t(i)]);
    for (int i = 0; i < 3000; ++i)
    {
        if (i % 3 == 0)
            EXPECT_FALSE(r.has<Health>(e[size_t(i)]));
        else
            EXPECT_EQ(r.read<Health>(e[size_t(i)]).hp, double(i));
    }
    double sum = 0;
    r.view<const Health>().each([&](Entity x, const Health& h) { sum += h.hp - double(x.index - e[0].index); });
    EXPECT_EQ(sum, 0.0);
}

// The view order of a seeded random history equals a straightforward reference model of the pools (swap-and-pop dense
// orders, the smallest pool drives, membership by pool), for pooled, Transform, flagged and owner-filtered views,
// with reserves during a view; the hot states stay consistent with the slots
TEST(EcsStorage, ViewOrderMatchesReference)
{
    Registry r;
    registerModel(r);
    Reference ref;
    TestOwners owners;
    Rng rng(42);
    auto randomAlive = [&]() -> Entity
    {
        auto it = ref.alive.begin();
        std::advance(it, int(rng.range(0, int(ref.alive.size()) - 1)));
        return it->second;
    };
    JobPool jobs(2);
    r.setJobPool(&jobs);
    auto check = [&](int op)
    {
        SCOPED_TRACE("operation " + std::to_string(op));
        std::string error;
        ASSERT_TRUE(r.checkDerivedState(&error)) << error;
        EXPECT_EQ(order(r, r.view<Health>()), ref.view({&ref.health}, 0));
        EXPECT_EQ(order(r, r.view<const Velocity>()), ref.view({&ref.velocity}, 0));
        EXPECT_EQ((order(r, r.view<Health, const Velocity>())), ref.view({&ref.health, &ref.velocity}, 0));
        EXPECT_EQ((order(r, r.view<const Tag, Health>())), ref.view({&ref.tag, &ref.health}, 0));
        EXPECT_EQ((order(r, r.view<Health, Velocity, Tag>())), ref.view({&ref.health, &ref.velocity, &ref.tag}, 0));
        EXPECT_EQ((order(r, r.view<Transform, const Velocity>())), ref.view({&ref.velocity}, 0));
        EXPECT_EQ(order(r, r.view<Transform>()), ref.slotView(0));
        EXPECT_EQ(order(r, r.view<const Transform>(Registry::kSimulated)), ref.slotView(Registry::kSimulated));
        EXPECT_EQ(order(r, r.view<Health>(Registry::kSimulated)), ref.view({&ref.health}, Registry::kSimulated));
        EXPECT_EQ((order(r, r.view<Health, const Tag>(4))), ref.view({&ref.health, &ref.tag}, 4));
        EXPECT_EQ(order(r, r.ownedView<Health>(0, owners, 1)), ref.view({&ref.health}, 0, &owners.owners, 1));
        std::vector<uint32_t> ownedSlots;
        for (uint32_t i : ref.slotView(Registry::kSimulated))
            if ((i < owners.owners.size() ? owners.owners[i] : 0) == 0) ownedSlots.push_back(i);
        EXPECT_EQ(order(r, r.ownedView<Transform>(Registry::kSimulated, owners, 0)), ownedSlots);
        // parallelEach with chunks that start inside a data page: the same entities with the registry's components
        std::vector<uint8_t> visited(r.slotCount(), 0);
        r.view<const Health, const Velocity>().parallelEach(
            [&](Entity e, const Health& h, const Velocity& v)
            {
                const bool same  = &h == &r.read<Health>(e) && &v == &r.read<Velocity>(e);
                visited[e.index] = same ? 1 : 2;
            },
            100);
        std::vector<uint32_t> parallel;
        for (uint32_t i = 0; i < r.slotCount(); ++i)
        {
            EXPECT_NE(visited[i], 2) << i;
            if (visited[i]) parallel.push_back(i);
        }
        std::vector<uint32_t> expected = ref.view({&ref.health, &ref.velocity}, 0);
        std::sort(expected.begin(), expected.end());
        EXPECT_EQ(parallel, expected);
    };
    // Pools larger than a data page (1024 components): the views cross page borders
    for (int i = 0; i < 2600; ++i)
    {
        const Entity e     = r.create();
        ref.alive[e.index] = e;
        ref.flags[e.index] = Registry::kSimulated;
        r.add<Health>(e, double(i));
        ref.health.add(e.index);
        if (i % 3 != 0)
        {
            r.add<Velocity>(e);
            ref.velocity.add(e.index);
        }
        if (i % 2 == 0)
        {
            r.add<Tag>(e);
            ref.tag.add(e.index);
        }
    }
    check(-2);
    for (int op = 0; op < 2500; ++op)
    {
        const int kind = int(rng.range(0, 9));
        if (ref.alive.size() < 5 || kind <= 1)
        {
            const Entity e     = r.create();
            ref.alive[e.index] = e;
            ref.flags[e.index] = Registry::kSimulated;
        }
        else if (kind == 2)
        {
            const Entity e = randomAlive();
            r.destroy(e);
            // The registry removes the components in ascending ID order
            for (int c = 0; c < 3; ++c)
                if (ref.pool(c)->has(e.index)) ref.pool(c)->remove(e.index);
            ref.alive.erase(e.index);
            ref.flags.erase(e.index);
        }
        else if (kind <= 5)
        {
            const Entity e = randomAlive();
            const int c    = int(rng.range(0, 2));
            if (ref.pool(c)->has(e.index)) continue;
            if (c == 0) r.add<Health>(e, double(op));
            if (c == 1) r.add<Velocity>(e);
            if (c == 2) r.add<Tag>(e);
            ref.pool(c)->add(e.index);
        }
        else if (kind <= 7)
        {
            const Entity e = randomAlive();
            const int c    = int(rng.range(0, 2));
            if (!ref.pool(c)->has(e.index)) continue;
            if (c == 0) r.remove<Health>(e);
            if (c == 1) r.remove<Velocity>(e);
            if (c == 2) r.remove<Tag>(e);
            ref.pool(c)->remove(e.index);
        }
        else if (kind == 8)
        {
            // Any flag byte (saves keep all 8 bits)
            const Entity e     = randomAlive();
            const uint8_t f    = uint8_t(int(rng.range(0, 255)));
            ref.flags[e.index] = f;
            r.setFlags(e, f);
        }
        else
        {
            // Reserves during a view (allowed; not alive, not visited); then activated or released
            std::vector<Entity> reserved;
            r.view<Health>().each(
                [&](Entity, Health&)
                {
                    if (reserved.size() < 3) reserved.push_back(r.reserve());
                });
            for (Entity e : reserved)
            {
                if (int(rng.range(0, 1)))
                {
                    r.activate(e);
                    ref.alive[e.index] = e;
                    ref.flags[e.index] = Registry::kSimulated;
                }
                else
                    r.release(e);
            }
            // New owners for the owner-filtered views
            owners.owners.assign(r.slotCount(), 0);
            for (auto& o : owners.owners) o = uint8_t(int(rng.range(0, 1)));
        }
        if (op % 50 == 0) check(op);
        if (HasFailure()) return;
    }
    check(-1);
    r.setJobPool(nullptr);
}

namespace
{
// The changed lists by full scans (what the block scans must equal)
std::vector<uint32_t> scanChanged(const Registry& r, bool includeLastStep)
{
    std::vector<uint32_t> out;
    for (uint32_t i = 1; i < r.slotCount(); ++i)
    {
        if (!r.aliveAt(i).valid()) continue;
        const Transform& t = r.transformAt(i);
        if (t.changedInThisStep() || (includeLastStep && t.changedInLastStep())) out.push_back(i);
    }
    return out;
}
}  // namespace

// The block change tracking (S26b) against full scans: random writes through get, tryGet, serial and parallel views,
// bitwise-equal writes, teleports, slot reuse after a destroy in the same step, markAllTransformsChanged and idle
// steps. After every step the changed lists, the shift output and the flags equal the full-scan reference.
TEST(EcsStorage, TransformChangesMatchFullScans)
{
    Registry r;
    registerModel(r);
    JobPool jobs(2);
    r.setJobPool(&jobs);
    Rng rng(7);
    std::vector<Entity> entities;
    for (int i = 0; i < 700; ++i)
    {
        entities.push_back(r.create());
        if (i % 2) r.add<Health>(entities.back());
    }
    auto randomEntity = [&]() -> Entity& { return entities[size_t(rng.range(0, int64_t(entities.size()) - 1))]; };
    for (int step = 0; step < 60; ++step)
    {
        SCOPED_TRACE("step " + std::to_string(step));
        const bool idle = step % 7 == 6;
        if (!idle)
        {
            const int writes = int(rng.range(0, 12));
            for (int k = 0; k < writes; ++k)
            {
                Entity& e = randomEntity();
                switch (int(rng.range(0, 5)))
                {
                    case 0:
                        r.get<Transform>(e).setPosition(Vec3(rng.uniform(-10.0, 10.0), 0, 0));
                        break;
                    case 1:
                        // A bitwise-equal write: no change flag, the block may be marked anyway
                        r.get<Transform>(e).setPosition(r.read<Transform>(e).position());
                        break;
                    case 2:
                        r.tryGet<Transform>(e)->teleport(Vec3(1, 2, 3), Quat::Identity());
                        break;
                    case 3:
                    {
                        // Destroy and create in the same step: the new entity may reuse a slot with flags
                        r.destroy(e);
                        e = r.create();
                        if (int(rng.range(0, 1))) r.get<Transform>(e).setScale(Vec3(2, 2, 2));
                        break;
                    }
                    case 4:
                    {
                        const int stride = int(rng.range(5, 60));
                        r.view<Transform, const Health>().each(
                            [&](Entity x, Transform& t, const Health&)
                            {
                                if (x.index % uint32_t(stride) == 0) t.setRotation(Quat(0, 1, 0, 0));
                            });
                        break;
                    }
                    default:
                    {
                        const int stride = int(rng.range(5, 60));
                        const double v   = double(step);
                        r.view<Transform>().parallelEach(
                            [&](Entity x, Transform& t)
                            {
                                if (x.index % uint32_t(stride) == 1) t.setPosition(Vec3(v, v, 0));
                            },
                            32);
                        break;
                    }
                }
            }
            // Reads never mark
            r.view<const Transform>().each([](Entity, const Transform&) {});
            if (step == 21) r.markAllTransformsChanged();  // a step that is not idle
        }
        std::string error;
        ASSERT_TRUE(r.checkDerivedState(&error)) << error;
        std::vector<uint32_t> thisStep, recent;
        r.collectChangedThisStep(thisStep);
        r.collectChangedRecently(recent);
        EXPECT_EQ(thisStep, scanChanged(r, false));
        EXPECT_EQ(recent, scanChanged(r, true));

        // The shift: the changed entities of the step that ends, and every flag moves to the previous step
        std::vector<uint8_t> before(r.slotCount()), teleportedBefore(r.slotCount());
        for (uint32_t i = 1; i < r.slotCount(); ++i)
        {
            before[i]           = r.transformAt(i).changedInThisStep();
            teleportedBefore[i] = r.transformAt(i).wasTeleported();
        }
        std::vector<Entity> changedOut;
        r.shiftTransformFlags(&changedOut);
        std::vector<uint32_t> shifted;
        for (Entity e : changedOut)
        {
            EXPECT_TRUE(r.alive(e));
            shifted.push_back(e.index);
        }
        EXPECT_EQ(shifted, thisStep);
        for (uint32_t i = 1; i < r.slotCount(); ++i)
        {
            const Transform& t = r.transformAt(i);
            ASSERT_FALSE(t.changedInThisStep() || t.wasTeleported()) << i;
            ASSERT_EQ(t.changedInLastStep(), bool(before[i])) << i;
            ASSERT_EQ(t.wasTeleportedLastStep(), bool(teleportedBefore[i])) << i;
        }
        ASSERT_TRUE(r.checkDerivedState(&error)) << error;
    }
    // Two idle shifts leave no flag: nothing is reported any more
    r.shiftTransformFlags();
    r.shiftTransformFlags();
    std::vector<uint32_t> recent;
    r.collectChangedRecently(recent);
    EXPECT_TRUE(recent.empty());
    r.setJobPool(nullptr);
}

// A write through a Transform reference kept from an earlier step is not marked: the consistency check (run by every
// World step in asserts builds) reports it instead of the scans silently skipping the entity
TEST(EcsStorage, CheckReportsAnUnmarkedWrite)
{
    Registry r;
    const Entity e = r.create();
    Transform& t   = r.get<Transform>(e);  // marks the block in this step
    r.shiftTransformFlags();               // nothing changed: the mark is gone
    t.setPosition(Vec3(1, 0, 0));          // a stale reference: no mark
    std::string error;
    EXPECT_FALSE(r.checkDerivedState(&error));
    EXPECT_NE(error.find("not marked"), std::string::npos) << error;
    r.get<Transform>(e);  // marked again
    EXPECT_TRUE(r.checkDerivedState(&error)) << error;
}

// A load replaces every Transform (restoreSlots) and marks all of them changed: the first step after it lists every
// entity, the consistency check of the step passes
TEST(EcsStorage, LoadMarksEveryTransform)
{
    WorldSetup setup;
    setup.components = registerModel;
    World w(setup);
    for (int i = 0; i < 300; ++i) w.get<Transform>(w.create()).setPosition(Vec3(i, 0, 0));
    w.step(3);
    const std::vector<uint8_t> blob = w.save();
    World loaded(setup);
    loaded.step(2);
    ASSERT_TRUE(loaded.tryLoad(blob).ok());
    std::string error;
    EXPECT_TRUE(loaded.registry().checkDerivedState(&error)) << error;
    loaded.step();
    std::vector<uint32_t> all;
    for (uint32_t i = 1; i < loaded.registry().slotCount(); ++i)
        if (loaded.registry().aliveAt(i).valid()) all.push_back(i);
    EXPECT_EQ(loaded.changedTransforms(), all);
    loaded.step(2);
    EXPECT_TRUE(loaded.changedTransforms().empty());
}

// The World: an idle step does no per-entity work and keeps the changed list empty; a moved entity is listed in this
// and the next step (phase 6's list holds changes of this or the previous step)
TEST(EcsStorage, WorldChangedListFollowsTheMarks)
{
    WorldSetup setup;
    setup.components = registerModel;
    World w(setup);
    std::vector<Entity> e;
    for (int i = 0; i < 200; ++i) e.push_back(w.create());
    w.step(3);
    EXPECT_TRUE(w.changedTransforms().empty());
    w.get<Transform>(e[150]).setPosition(Vec3(5, 0, 0));
    w.step();
    EXPECT_EQ(w.changedTransforms(), (std::vector<uint32_t>{e[150].index}));
    w.step();
    EXPECT_EQ(w.changedTransforms(), (std::vector<uint32_t>{e[150].index}));
    w.step();
    EXPECT_TRUE(w.changedTransforms().empty());
}
