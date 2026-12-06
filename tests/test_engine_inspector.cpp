/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The entity inspector of the debug UI's Entities tab without ImGui or a device (docs/engine_design.md §17.1; S19d):
// the list's filters and pages, leaf edits as whole top-level fields read again between steps, undo, the read-only
// rules, the selection's lifecycle and "go to"

#include "saiga/engine/api/WorldApi.h"
#include "saiga/engine/app/EngineApp.h"
#include "saiga/engine/app/EntityInspector.h"
#include "saiga/engine/components/LocalTransform.h"
#include "saiga/engine/components/Parent.h"
#include "saiga/engine/components/RenderInstance.h"
#include "saiga/engine/core/Log.h"
#include "saiga/engine/world/World.h"

#include "gtest/gtest.h"

#include <cmath>

#include "unload_test_setup.h"

using namespace Saiga;
using namespace Saiga::Engine;
using Json = json11::Json;

namespace
{
const bool g_noEcho = (setLogEcho(false), true);

enum class InspectorTestComponent : uint8_t
{
    Probe = kFirstGameComponent,
};

enum class Mode : uint8_t
{
    Idle,
    Busy,
    Count
};
const char* const kModeNames[] = {"idle", "busy"};

struct Inner
{
    static constexpr const char* name = "Inner";
    static constexpr uint32_t version = 1;
    int32_t count                     = 0;
    double gain                       = 1;
    Mode mode                         = Mode::Idle;
    template <class V>
    void visit(V& v)
    {
        v("count", count);
        v("gain", gain);
        v("mode", mode, EnumNames{kModeNames});
    }
};

struct Probe
{
    static constexpr const char* name = "Probe";
    static constexpr ComponentId id   = ComponentId(InspectorTestComponent::Probe);
    static constexpr uint32_t version = 1;
    double speed                      = 1;
    Vec3 velocity                     = Vec3::Zero();
    std::vector<double> weights       = {1, 2, 3};
    Inner inner;
    Quat orientation = Quat::Identity();
    bool active      = false;
    template <class V>
    void visit(V& v)
    {
        v("speed", speed);
        v("velocity", velocity);
        v("weights", weights);
        v("inner", inner);
        v("orientation", orientation);
        v("active", active);
    }
};

// Every step moves the probes up by 1 m and adds 1 to velocity.y (another part of the edited fields)
void moveProbes(World& w, double)
{
    w.view<Probe>().each(
        [&](Entity e, Probe& p)
        {
            Transform& t = w.get<Transform>(e);
            t.setPosition(t.position() + Vec3(0, 1, 0));
            p.velocity.y() += 1;
        });
}

WorldSetup inspectorSetup()
{
    WorldSetup s;
    s.components = [](Registry& r) { r.registerComponent<Probe>(); };
    s.systems    = [](SystemList& l) { l.add(Phase::Gameplay, "move_probes", moveProbes); };
    return s;
}

// The queue between steps (EngineApp::queueBetweenSteps)
struct Queue
{
    std::vector<std::function<void()>> fns;
    std::function<void(std::function<void()>)> fn()
    {
        return [this](std::function<void()> f) { fns.push_back(std::move(f)); };
    }
    void drain()
    {
        std::vector<std::function<void()>> now;
        now.swap(fns);
        for (auto& f : now) f();
    }
};

Entity spawnProbe(World& w, const Vec3& p)
{
    const Entity e = w.create();
    w.add<Probe>(e);
    w.get<Transform>(e).teleport(p, Quat::Identity());
    return e;
}

std::vector<Json> path(std::initializer_list<Json> p)
{
    return std::vector<Json>(p);
}
}  // namespace

TEST(EntityInspector, ListsWithFiltersAndPages)
{
    World w(inspectorSetup());
    WorldApi api(w);
    Queue q;
    EntityInspector in(api, q.fn());
    for (int i = 0; i < 120; ++i) spawnProbe(w, Vec3(double(i), 0, 0));
    for (int i = 0; i < 5; ++i) w.create();  // without Probe
    w.step();
    ViewCamera cam;
    cam.position = Vec3(10, 0, 0);
    in.refresh(cam);
    // The arguments of each filter
    EXPECT_EQ(in.listArguments(), Json(Json::object{{"limit", 50}}));
    EntityInspector::Filter f;
    f.components = {"Probe"};
    in.setFilter(f);
    EXPECT_EQ(in.listArguments()["components"], Json(Json::array{"Probe"}));
    // 120 probes: pages of 50 / 50 / 20, forward and back
    EXPECT_EQ(in.rows().size(), 50u);
    EXPECT_TRUE(in.hasNextPage());
    in.nextPage();
    EXPECT_EQ(in.page(), 2);
    EXPECT_EQ(in.rows().size(), 50u);
    EXPECT_GT(in.listArguments()["after"].number_value(), 0);
    in.nextPage();
    EXPECT_EQ(in.page(), 3);
    EXPECT_EQ(in.rows().size(), 20u);
    EXPECT_FALSE(in.hasNextPage());
    in.previousPage();
    EXPECT_EQ(in.page(), 2);
    EXPECT_EQ(in.rows().size(), 50u);
    const Entity firstOfPage2 = in.rows()[0].entity;
    in.previousPage();
    EXPECT_EQ(in.page(), 1);
    EXPECT_LT(in.rows()[0].entity.index, firstOfPage2.index);
    EXPECT_EQ(in.rows()[0].components, 2);  // Transform, Probe
    // A filter change returns to page 1
    in.nextPage();
    EXPECT_EQ(in.page(), 2);
    f.space = 0;
    in.setFilter(f);
    EXPECT_EQ(in.page(), 1);
    EXPECT_EQ(in.listArguments()["space"], Json(0));
    EXPECT_TRUE(in.listArguments()["after"].is_null());
    // near camera: {space, position, radius} of the camera (space ignored), the distance per row
    f.nearCamera = true;
    f.radius     = 5.5;
    in.setFilter(f);
    const Json a = in.listArguments();
    EXPECT_TRUE(a["space"].is_null());
    EXPECT_EQ(a["near"]["radius"], Json(5.5));
    EXPECT_EQ(a["near"]["position"][0], Json(10.0));
    EXPECT_EQ(in.rows().size(), 11u);  // x in [4.5, 15.5]
    for (const auto& r : in.rows()) EXPECT_LE(r.distance, 5.5);
    EXPECT_GE(in.gridStep(), 1);
    // The class filter (an unknown class is the API's error)
    f           = EntityInspector::Filter();
    f.className = "nope";
    in.setFilter(f);
    EXPECT_EQ(in.listArguments()["class"], Json("nope"));
    EXPECT_FALSE(in.listError().empty());
}

// The rows' names: the class, else the RenderInstance mesh, else the components other than the common ones
TEST(EntityInspector, RowNames)
{
    World w(inspectorSetup());
    WorldApi api(w);
    Queue q;
    EntityInspector in(api, q.fn());
    const Entity probe = spawnProbe(w, Vec3::Zero());
    const Entity mesh  = w.create();
    w.add<RenderInstance>(mesh, RenderInstance("test/box"));
    const Entity plain = w.create();
    in.refresh(ViewCamera());
    std::map<uint32_t, std::string> names;
    for (const auto& r : in.rows()) names[r.entity.index] = r.name;
    EXPECT_EQ(names[probe.index], "Probe");
    EXPECT_EQ(names[mesh.index], "test/box");
    EXPECT_EQ(names[plain.index], "");
}

TEST(EntityInspector, LeafEditSendsTheTopLevelField)
{
    World w(inspectorSetup());
    WorldApi api(w);
    Queue q;
    EntityInspector in(api, q.fn());
    const Entity e = spawnProbe(w, Vec3(1, 2, 3));
    in.select(e);
    ASSERT_EQ(in.selectionState(), EntityInspector::Selection::Live);
    std::string error;
    // A double: queued, applied only when the queue is drained (between steps)
    ASSERT_TRUE(in.editLeaf("Probe", path({"speed"}), Json(4.5), error)) << error;
    EXPECT_EQ(w.read<Probe>(e).speed, 1);
    EXPECT_EQ(q.fns.size(), 1u);
    q.drain();
    EXPECT_EQ(w.read<Probe>(e).speed, 4.5);
    // A vec3d component: the whole top-level field with only that leaf replaced
    ASSERT_TRUE(in.editLeaf("Probe", path({"velocity", 2}), Json(7.0), error)) << error;
    q.drain();
    EXPECT_EQ(w.read<Probe>(e).velocity, Vec3(0, 0, 7));
    // A vector element and a nested struct leaf
    ASSERT_TRUE(in.editLeaf("Probe", path({"weights", 1}), Json(20.0), error)) << error;
    ASSERT_TRUE(in.editLeaf("Probe", path({"inner", "gain"}), Json(0.25), error)) << error;
    EXPECT_EQ(q.fns.size(), 2u);
    q.drain();
    EXPECT_EQ(w.read<Probe>(e).weights, (std::vector<double>{1, 20, 3}));
    EXPECT_EQ(w.read<Probe>(e).inner.gain, 0.25);
    EXPECT_EQ(in.undoDepth(), 4u);
    // Nested leaves get their types from describe_world.structs: int32, enum
    EXPECT_EQ(in.leafType("Probe", path({"inner", "count"})), "int32");
    EXPECT_EQ(in.leafType("Probe", path({"inner", "mode"})), "enum");
    EXPECT_EQ(in.leafEnumValues("Probe", path({"inner", "mode"})), (std::vector<std::string>{"idle", "busy"}));
    EXPECT_EQ(in.leafType("Probe", path({"weights", 0})), "double");
    EXPECT_FALSE(in.editLeaf("Probe", path({"inner", "count"}), Json(1.5), error));  // not an integer
    EXPECT_FALSE(in.editLeaf("Probe", path({"inner", "count"}), Json(3e9), error));  // beyond int32
    EXPECT_FALSE(in.editLeaf("Probe", path({"inner", "mode"}), Json("fast"), error));
    EXPECT_FALSE(in.editLeaf("Probe", path({"speed"}), Json("fast"), error));
    ASSERT_TRUE(in.editLeaf("Probe", path({"inner", "mode"}), Json("busy"), error)) << error;
    q.drain();
    EXPECT_EQ(w.read<Probe>(e).inner.mode, Mode::Busy);
    // A quaternion edit is normalized
    ASSERT_TRUE(in.editLeaf("Probe", path({"orientation"}), Json::array{2.0, 0.0, 2.0, 0.0}, error)) << error;
    q.drain();
    EXPECT_NEAR(w.read<Probe>(e).orientation.norm(), 1.0, 1e-12);
    EXPECT_NEAR(w.read<Probe>(e).orientation.w(), std::sqrt(0.5), 1e-12);
    // A step between editLeaf and the drain changes position.y: the edit of position.x keeps the stepped y
    // (read-modify-write in the queued function, not the shown answer)
    ASSERT_TRUE(in.editLeaf("Transform", path({"position", 0}), Json(10.0), error)) << error;
    w.step();
    q.drain();
    EXPECT_EQ(w.read<Transform>(e).position(), Vec3(10, 3, 3));
}

TEST(EntityInspector, UndoRestores)
{
    World w(inspectorSetup());
    WorldApi api(w);
    Queue q;
    EntityInspector in(api, q.fn());
    const Entity e = spawnProbe(w, Vec3::Zero());
    in.select(e);
    std::string error;
    // Edit field A (speed), let a step change field B (velocity), undo: B keeps the stepped value
    ASSERT_TRUE(in.editLeaf("Probe", path({"speed"}), Json(9.0), error)) << error;
    q.drain();
    ASSERT_EQ(in.undoDepth(), 1u);
    EXPECT_EQ(in.undoEntries().back().field, "speed");
    EXPECT_EQ(in.undoEntries().back().previous, Json(1.0));
    w.step();
    EXPECT_TRUE(in.undo());
    EXPECT_EQ(w.read<Probe>(e).speed, 9);  // queued
    q.drain();
    EXPECT_EQ(w.read<Probe>(e).speed, 1);
    EXPECT_EQ(w.read<Probe>(e).velocity.y(), 1);
    EXPECT_EQ(in.undoDepth(), 0u);
    EXPECT_FALSE(in.undo());
    // A dead entity's entry is dropped
    const Entity other = spawnProbe(w, Vec3::Zero());
    in.select(other);
    ASSERT_TRUE(in.editLeaf("Probe", path({"speed"}), Json(2.0), error)) << error;
    q.drain();
    in.select(e);
    ASSERT_TRUE(in.editLeaf("Probe", path({"speed"}), Json(3.0), error)) << error;
    q.drain();
    EXPECT_EQ(in.undoDepth(), 2u);
    w.destroy(e);
    w.step();
    EXPECT_TRUE(in.undo());  // e's entry dropped, other's applied
    q.drain();
    EXPECT_EQ(w.read<Probe>(other).speed, 1);
    EXPECT_EQ(in.undoDepth(), 0u);
    // The stack is cleared on load_snapshot
    in.select(other);
    ASSERT_TRUE(api.call("save_snapshot", Json::object{{"name", "a"}}).ok);
    ASSERT_TRUE(in.editLeaf("Probe", path({"speed"}), Json(5.0), error)) << error;
    q.drain();
    EXPECT_EQ(in.undoDepth(), 1u);
    ASSERT_TRUE(api.call("load_snapshot", Json::object{{"name", "a"}}).ok);
    in.refresh(ViewCamera());
    EXPECT_EQ(in.undoDepth(), 0u);
}

// CodeRabbit #113 round 1: a queued edit or destroy must not reach a world restored by load_snapshot in between (MCP
// runs before the queue; the snapshot may hold an entity with the same handle); a vector coordinate is its own leaf
TEST(EntityInspector, QueuedActionsDroppedAfterALoad)
{
    World w(inspectorSetup());
    WorldApi api(w);
    Queue q;
    EntityInspector in(api, q.fn());
    const Entity e = spawnProbe(w, Vec3::Zero());
    ASSERT_TRUE(api.call("save_snapshot", Json::object{{"name", "a"}}).ok);
    in.select(e);
    std::string error;
    ASSERT_TRUE(in.editLeaf("Probe", path({"speed"}), Json(7.0), error)) << error;
    in.destroySelected();
    ASSERT_TRUE(api.call("load_snapshot", Json::object{{"name", "a"}}).ok);
    q.drain();
    ASSERT_TRUE(w.alive(e));
    EXPECT_EQ(w.read<Probe>(e).speed, 1);
    EXPECT_NE(in.lastError().find("the world was loaded"), std::string::npos) << in.lastError();
    // After the load a new selection edits normally; one coordinate of a vector is a leaf of its own
    in.select(e);
    ASSERT_TRUE(in.editLeaf("Probe", path({"velocity", 0}), Json(4.0), error)) << error;
    w.step();  // moves velocity.y
    const double y = w.read<Probe>(e).velocity.y();
    q.drain();
    EXPECT_EQ(w.read<Probe>(e).velocity.x(), 4);
    EXPECT_EQ(w.read<Probe>(e).velocity.y(), y);
}

TEST(EntityInspector, ReadOnly)
{
    World w(inspectorSetup());
    std::string error;
    {
        WorldApi readOnly(w, false);
        Queue q;
        EntityInspector in(readOnly, q.fn());
        const Entity e = spawnProbe(w, Vec3::Zero());
        in.select(e);
        EXPECT_FALSE(in.editLeaf("Probe", path({"speed"}), Json(2.0), error));
        EXPECT_NE(error.find("without edits"), std::string::npos) << error;
        EXPECT_TRUE(q.fns.empty());
    }
    WorldApi api(w);
    Queue q;
    EntityInspector in(api, q.fn());
    const Entity root  = spawnProbe(w, Vec3::Zero());
    const Entity child = w.create();
    w.add<Parent>(child, Parent{root});
    w.add<LocalTransform>(child);
    w.makePersistent(root);
    in.select(root);
    EXPECT_FALSE(in.readOnlyReason("Persistent", "id").empty());
    EXPECT_FALSE(in.editLeaf("Persistent", path({"id"}), Json(1.0), error));
    // Transform.space: spaces change through move_to_space
    EXPECT_FALSE(in.editLeaf("Transform", path({"space"}), Json(1.0), error));
    EXPECT_NE(error.find("move_to_space"), std::string::npos) << error;
    EXPECT_TRUE(in.readOnlyReason("Transform", "position").empty());
    // A child's Transform: edit LocalTransform
    in.select(child);
    EXPECT_FALSE(in.editLeaf("Transform", path({"position", 0}), Json(1.0), error));
    EXPECT_NE(error.find("LocalTransform"), std::string::npos) << error;
    EXPECT_TRUE(q.fns.empty());
    // An API refusal (a field without the component) pushes no undo entry and shows the error
    in.select(root);
    ASSERT_TRUE(in.editLeaf("Probe", path({"speed"}), Json(2.0), error)) << error;
    w.remove<Probe>(root);
    q.drain();
    EXPECT_FALSE(in.lastError().empty());
    EXPECT_EQ(in.lastErrorComponent(), "Probe");
    EXPECT_EQ(in.undoDepth(), 0u);
}

TEST(EntityInspector, SelectionLifecycle)
{
    {
        World w(inspectorSetup());
        WorldApi api(w);
        Queue q;
        EntityInspector in(api, q.fn());
        const Entity e = spawnProbe(w, Vec3::Zero());
        w.step();
        in.select(e);
        EXPECT_EQ(in.selectionState(), EntityInspector::Selection::Live);
        // Destroyed (from the UI: queued between steps), with its step
        in.destroySelected();
        EXPECT_EQ(in.selectionState(), EntityInspector::Selection::Live);
        w.step();
        q.drain();
        in.refreshSelection();
        EXPECT_EQ(in.selectionState(), EntityInspector::Selection::Destroyed);
        EXPECT_EQ(in.selectionText(), "destroyed in step 2") << in.selectionText();
        EXPECT_FALSE(in.inspected().is_null());  // the last values stay
        // A load clears the selection
        const Entity f = spawnProbe(w, Vec3::Zero());
        ASSERT_TRUE(api.call("save_snapshot", Json::object{{"name", "a"}}).ok);
        in.select(f);
        ASSERT_TRUE(api.call("load_snapshot", Json::object{{"name", "a"}}).ok);
        in.refresh(ViewCamera());
        EXPECT_FALSE(in.selected().valid());
        EXPECT_EQ(in.selectionState(), EntityInspector::Selection::None);
    }
    // Unloaded (a streaming world: the player leaves, the entity's chunk unloads)
    {
        using namespace UnloadTest;
        resetHooks();
        World w(unloadTestSetup());
        w.setStreamingSynchronous(true);
        WorldApi api(w);
        Queue q;
        EntityInspector in(api, q.fn());
        const Vec3 a(1000, 0, 1000), b(3000, 0, 1000);
        const Entity p    = addPlayer(w, a);
        const Entity crop = w.spawn<Grower>(a + Vec3(100, 0, 0));
        w.step();
        in.select(crop);
        ASSERT_EQ(in.selectionState(), EntityInspector::Selection::Live);
        w.get<Transform>(p).teleport(b, Quat::Identity());
        w.step();
        ASSERT_FALSE(w.alive(crop));
        in.refreshSelection();
        EXPECT_EQ(in.selectionState(), EntityInspector::Selection::Unloaded);
        EXPECT_NE(in.selectionText().find("unloaded in step"), std::string::npos) << in.selectionText();
    }
}

TEST(EntityInspector, GoToBareIndex)
{
    World w(inspectorSetup());
    WorldApi api(w);
    Queue q;
    EntityInspector in(api, q.fn());
    const Entity a = spawnProbe(w, Vec3::Zero());
    const Entity b = spawnProbe(w, Vec3::Zero());
    w.destroy(a);
    std::string error;
    EXPECT_TRUE(in.goTo(std::to_string(b.index), error)) << error;
    EXPECT_EQ(in.selected(), b);
    EXPECT_FALSE(in.goTo(std::to_string(a.index), error));
    EXPECT_EQ(error, "no live entity at " + std::to_string(a.index));
    EXPECT_EQ(in.selected(), b);
    EXPECT_TRUE(in.goTo(std::to_string(b.index) + ":" + std::to_string(b.generation), error)) << error;
    EXPECT_FALSE(in.goTo(std::to_string(a.index) + ":" + std::to_string(a.generation), error));
    EXPECT_FALSE(in.goTo("x", error));
}
