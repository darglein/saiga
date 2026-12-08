/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "saiga/core/math/Types.h"
#include "saiga/engine/components/EngineIds.h"
#include "saiga/engine/ecs/Ids.h"
#include "saiga/engine/ecs/Visit.h"
#include "saiga/engine/physics/PhysicsTypes.h"

#include <string>

namespace Saiga
{
namespace Engine
{
// The collision shape of an entity's body (docs/engine_design.md §11; S28a). An entity with Collider and RigidBody has
// a Jolt body on the host, created from the structural log in phase 5. Immutable while the body exists: a change is
// remove<Collider> + add<Collider>. Shapes: Box (halfExtents), Sphere (halfExtents.x the radius), Capsule and Cylinder
// (halfExtents.x the radius, halfExtents.y the half height of the cylinder part), Mesh (a collision asset by name,
// WorldSetup::collisionAssets; a triangle mesh only on static and kinematic bodies). offset moves the shape relative to
// the entity. Registered Replicate::HostReliable (clients centre their collision sets on it, S28 P12) and saved.
struct Collider
{
    static constexpr const char* name = "Collider";
    static constexpr ComponentId id   = ComponentId(EngineComponent::Collider);
    static constexpr uint32_t version = 1;

    ShapeType shape  = ShapeType::Box;
    Vec3 halfExtents = Vec3::Zero();
    std::string mesh;
    Vec3 offset          = Vec3::Zero();
    CollisionLayer layer = CollisionLayer::Auto;
    double friction = 0.5, restitution = 0;

    static constexpr const char* shapeNames[] = {"box", "sphere", "capsule", "cylinder", "mesh"};
    static constexpr const char* layerNames[] = {"auto", "character", "trigger"};

    template <class V>
    void visit(V& v)
    {
        v("shape", shape, EnumNames{shapeNames});
        v("halfExtents", halfExtents);
        v("mesh", mesh);
        v("offset", offset);
        v("layer", layer, EnumNames{layerNames});
        v("friction", friction);
        v("restitution", restitution);
    }
};

}  // namespace Engine
}  // namespace Saiga
