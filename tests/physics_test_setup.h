/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The physics test setup (docs/engine_design.md §11; S28a): shared by test_engine_physics, test_engine_physics_terrain,
// test_engine_physics_content, test_engine_physics_scenarios and test_engine_physics_benchmark. A flat world (one or
// two flat spaces of 16 chunks: the floor plane), the test game object Toucher (counts its contacts in the saved
// component ContactCount), the phase-4 recorder of ContactEvents, the declared kick system (Kickable) and the box
// helpers. Not a generator file (not linted).

#pragma once

#include "saiga/engine/components/Collider.h"
#include "saiga/engine/components/RigidBody.h"
#include "saiga/engine/components/WheeledVehicle.h"
#include "saiga/engine/gameplay/Behaviour.h"
#include "saiga/engine/gameplay/GameObject.h"
#include "saiga/engine/physics/PhysicsWorld.h"
#include "saiga/engine/world/Events.h"
#include "saiga/engine/world/World.h"

#include <cmath>
#include <string>
#include <vector>

namespace PhysicsTest
{
using namespace Saiga;
using namespace Saiga::Engine;

enum class PhysicsTestClass : uint16_t
{
    Toucher = kFirstGameClass,
    Count
};

enum class PhysicsTestComponent : uint8_t
{
    ContactCount = kFirstGameComponent,
    Kickable,
    Count
};

// The contacts a Toucher's onContact saw (saved, replicated) and the other entity of the last one
struct ContactCount
{
    static constexpr const char* name = "ContactCount";
    static constexpr ComponentId id   = ComponentId(PhysicsTestComponent::ContactCount);
    static constexpr uint32_t version = 1;
    uint32_t contacts                 = 0;
    uint32_t worldContacts            = 0;  // with a world collider (b is Entity{})
    template <class V>
    void visit(V& v)
    {
        v("contacts", contacts);
        v("worldContacts", worldContacts);
    }
};

class Toucher final : public GameObject
{
   public:
    static constexpr ClassId id       = ClassId(PhysicsTestClass::Toucher);
    static constexpr const char* name = "Toucher";
    void onSpawn() override
    {
        if (!has<ContactCount>()) add<ContactCount>();
    }
    void onContact(const ContactEvent& e) override
    {
        if (!has<ContactCount>()) return;
        write<ContactCount>().contacts++;
        if (!e.b.valid()) write<ContactCount>().worldContacts++;
    }
};

// A body the kick system pushes (saved tag)
struct Kickable
{
    static constexpr const char* name = "Kickable";
    static constexpr ComponentId id   = ComponentId(PhysicsTestComponent::Kickable);
    static constexpr uint32_t version = 1;
    template <class V>
    void visit(V&)
    {
    }
};

// Declared (S26c, P8): an ActionEvent with action 1 adds the impulse aim to every Kickable body (writes<RigidBody>, no
// physics resource)
inline void kickSystem(World& w, double)
{
    for (const ActionEvent& a : w.events.read<ActionEvent>())
    {
        if (a.action != 1) continue;
        w.view<const Kickable>().each([&](Entity e, const Kickable&) { w.physics().addImpulse(e, a.aim); });
    }
}

// The ContactEvents read in phase 4 (of the previous step), in order (tests only; cleared by the tests)
struct RecordedContact
{
    uint64_t step = 0;
    Entity a, b;
    Vec3 point = Vec3::Zero(), normal = Vec3::Zero();
    bool operator==(const RecordedContact& o) const
    {
        return step == o.step && a == o.a && b == o.b && point == o.point && normal == o.normal;
    }
};
inline std::vector<RecordedContact>& recordedContacts()
{
    static std::vector<RecordedContact> list;
    return list;
}

inline void contactRecorderSystem(World& w, double)
{
    for (const ContactEvent& e : w.events.read<ContactEvent>())
        recordedContacts().push_back({w.stepIndex(), e.a, e.b, e.point, e.normal});
}

inline void registerPhysicsTestClasses(ClassList& c)
{
    c.add<Toucher>();
}
inline void registerPhysicsTestComponents(Registry& r)
{
    r.registerComponent<ContactCount>(Replicate::Host);
    r.registerComponent<Kickable>(Replicate::Host);
}
inline void registerPhysicsTestSystems(SystemList& s)
{
    s.add(Phase::Gameplay, "contact_recorder", contactRecorderSystem, RunOn::Host);
    s.add(Phase::Gameplay, "kick", kickSystem, RunOn::Host, SystemAccess().view<const Kickable>().writes<RigidBody>());
}

// One flat space of 16 chunks (4 km, the floor plane at y = 0), or two (spaces 0 and 1)
inline WorldSetup flatPhysicsSetup(int spaces = 1)
{
    WorldSetup s;
    s.components = registerPhysicsTestComponents;
    s.classes    = registerPhysicsTestClasses;
    s.systems    = registerPhysicsTestSystems;
    for (int i = 0; i < spaces; ++i)
    {
        SpaceTemplate t;
        t.name       = "flat" + std::to_string(i);
        t.generator  = 0;
        t.sizeChunks = 16;
        s.config.spaceTemplates.push_back(t);
    }
    return s;
}

inline Collider boxCollider(const Vec3& half)
{
    Collider c;
    c.shape       = ShapeType::Box;
    c.halfExtents = half;
    return c;
}

inline RigidBody rigidBody(MotionType type, double mass = 1)
{
    RigidBody b;
    b.type = type;
    b.mass = mass;
    return b;
}

// A box entity (between steps: the components at once; the body follows in the next phase 5)
inline Entity spawnBox(World& w, const Vec3& position, const Vec3& half = Vec3(0.5, 0.5, 0.5),
                       MotionType type = MotionType::Dynamic, double mass = 1, SpaceId space = 0)
{
    const Entity e = w.createIn(space);
    w.get<Transform>(e).teleport(position, Quat::Identity());
    w.add<Collider>(e, boxCollider(half));
    w.add<RigidBody>(e, rigidBody(type, mass));
    return e;
}

// A Toucher with a box body
inline Entity spawnToucher(World& w, const Vec3& position, const Vec3& half = Vec3(0.5, 0.5, 0.5),
                           MotionType type = MotionType::Dynamic)
{
    return w.spawn<Toucher>(position, boxCollider(half), rigidBody(type));
}

// S28b: the engine test vehicle (a 1200 kg car, 1.8 x 0.8 x 4 m box, front wheels steered, rear wheels driven with
// the hand brake; forward is -z): its WheeledVehicle
inline WheeledVehicle testVehicle()
{
    WheeledVehicle v;
    for (int i = 0; i < 4; ++i)
    {
        VehicleWheel w;
        const bool front     = i < 2;
        w.position           = Vec3(i % 2 ? 0.8 : -0.8, -0.3, front ? -1.3 : 1.3);
        w.radius             = 0.35;
        w.width              = 0.25;
        w.maxSteerAngle      = front ? 0.5 : 0.0;
        w.maxHandBrakeTorque = front ? 0.0 : 4000.0;
        w.driven             = !front;
        v.wheels.push_back(w);
    }
    v.centerOfMassOffset = Vec3(0, -0.3, 0);
    return v;
}

// A test vehicle standing (wheels at full droop above the floor) at position, heading along -z
inline Entity spawnVehicle(World& w, const Vec3& position, const WheeledVehicle& v = testVehicle())
{
    const Entity e = spawnBox(w, position, Vec3(0.9, 0.4, 2.0), MotionType::Dynamic, 1200);
    w.add<WheeledVehicle>(e, v);
    return e;
}

// The height of a test vehicle's body origin above the floor with the wheels at full droop
constexpr double kVehicleDropHeight = 0.3 + 0.4 + 0.35;

inline const Vec3& positionOf(const World& w, Entity e)
{
    return w.read<Transform>(e).position();
}

}  // namespace PhysicsTest
