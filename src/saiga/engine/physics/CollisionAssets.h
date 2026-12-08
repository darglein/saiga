/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// Collision assets (docs/engine_design.md §7.9, §11; S28a P15): named collision shapes a game registers in
// WorldSetup::collisionAssets, used by Collider::mesh, by the compound cells of tier-1 instances and prefab static
// parts (a mesh name with an asset of the same name collides, P14) and by setup statics (addStatic: a level, a track as
// a static body in every World of the setup, on every peer, never saved). Integer data in kHeightUnit (1/1024 m) with
// exact conversions (R-CONTENT-1). No Jolt type (P4).

#pragma once

#include "saiga/core/math/ChunkId.h"
#include "saiga/core/math/Quaternion.h"
#include "saiga/core/math/Types.h"
#include "saiga/engine/ecs/Ids.h"
#include "saiga/export.h"

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace Saiga
{
namespace Engine
{
class World;

struct CollisionPart
{
    enum class Kind : uint8_t
    {
        Box,
        Sphere,
        Capsule,
        Cylinder,
        ConvexHull,
        TriangleMesh
    };
    Kind kind = Kind::Box;
    // 1/1024 m, relative to the asset's origin; yaw about +y, 65536 = one turn
    std::array<int32_t, 3> centre{};
    uint16_t yaw = 0;
    // Box: the half extents; Sphere: [0] the radius; Capsule / Cylinder: [0] the radius, [1] the half height
    std::array<int32_t, 3> extents{};
    // ConvexHull and TriangleMesh: the vertices (1/1024 m, relative to centre); TriangleMesh: three indices per
    // triangle
    std::vector<std::array<int32_t, 3>> vertices;
    std::vector<uint32_t> indices;
};

// A TriangleMesh part makes the asset static / kinematic only (Jolt: no mass for a triangle mesh)
struct CollisionMeshData
{
    std::vector<CollisionPart> parts;
};

// A setup static (addStatic)
struct CollisionStatic
{
    SpaceId space = 0;
    std::string asset;
    Vec3 position = Vec3::Zero();
    Quat rotation = Quat::Identity();
};

class SAIGA_ENGINE_API CollisionAssetList
{
   public:
    // A named asset; the name must be new and not empty (checked by validate: fatal in every build, naming the asset)
    void add(const char* name, const CollisionMeshData& data);
    // A static body of an asset in a space of every World of the setup (validated: a known asset, finite pose)
    void addStatic(SpaceId space, const char* name, const Vec3& position, const Quat& rotation);

    // SAIGA_EXIT_ERROR (every build) on the first problem: duplicate or empty names, no parts, extents not positive,
    // too few hull vertices, indices out of range, more than 2^20 triangles, an unknown static asset or space, a
    // non-finite static pose. spaceCount: the World's spaces
    void validate(size_t spaceCount) const;

    struct Asset
    {
        std::string name;
        CollisionMeshData data;
        bool hasTriangleMesh = false;
    };
    // The asset of a name (null: none)
    const Asset* find(const std::string& name) const;
    int index(const std::string& name) const;  // -1: none
    const std::vector<Asset>& assets() const { return list; }
    const std::vector<CollisionStatic>& statics() const { return staticList; }

   private:
    std::vector<Asset> list;
    std::map<std::string, int> byName;
    std::vector<CollisionStatic> staticList;
    std::vector<std::string> duplicates;  // names added twice (validate reports the first)
};

// The collision hash (S28a P14, R-CONTENT-1): FNV-1a over the terrain colliders' parameters (terrainBitsPerSample,
// terrainBlockSize), the setup statics with their assets and, per generator in name order and slot of the slot table's
// prefix (slotPrefix: the slot count per generator, null: every slot), the slot's mesh names that have a collision
// asset with the asset's integer data. Host and clients must agree on it (the handshake, protocol 4). Not saved
SAIGA_ENGINE_API uint64_t collisionHash(const World& world, const std::vector<uint32_t>* slotPrefix = nullptr);
struct GenerationPlans;
// The collision assets of the plans' prefab static parts (per space, the sorted static-part mesh names that have an
// asset, with the asset's data): the host sends it in the generation info, a client compares it over the plans it
// adopts (CodeRabbit: the prefab content hash covers the mesh names, not their collision assets)
SAIGA_ENGINE_API uint64_t prefabCollisionHash(const CollisionAssetList& assets, const GenerationPlans& plans);

}  // namespace Engine
}  // namespace Saiga
