/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// CollisionAssetList: registration and validation (S28a P15).

#include "saiga/engine/physics/internal/JoltIncludes.h"
#ifndef JPH_DOUBLE_PRECISION
#    error "the physics sources need JPH_DOUBLE_PRECISION"
#endif

#include "saiga/core/util/assert.h"
#include "saiga/engine/physics/CollisionAssets.h"

#include <cmath>

namespace Saiga
{
namespace Engine
{
void CollisionAssetList::add(const char* name, const CollisionMeshData& data)
{
    const std::string n = name ? name : "";
    if (byName.count(n))
    {
        duplicates.push_back(n);
        return;
    }
    Asset a;
    a.name = n;
    a.data = data;
    for (const CollisionPart& p : data.parts)
        if (p.kind == CollisionPart::Kind::TriangleMesh) a.hasTriangleMesh = true;
    byName[n] = int(list.size());
    list.push_back(std::move(a));
}

void CollisionAssetList::addStatic(SpaceId space, const char* name, const Vec3& position, const Quat& rotation)
{
    CollisionStatic s;
    s.space    = space;
    s.asset    = name ? name : "";
    s.position = position;
    s.rotation = rotation;
    staticList.push_back(std::move(s));
}

const CollisionAssetList::Asset* CollisionAssetList::find(const std::string& name) const
{
    auto it = byName.find(name);
    return it == byName.end() ? nullptr : &list[size_t(it->second)];
}

int CollisionAssetList::index(const std::string& name) const
{
    auto it = byName.find(name);
    return it == byName.end() ? -1 : it->second;
}

void CollisionAssetList::validate(size_t spaceCount) const
{
    const std::string prefix = "WorldSetup::collisionAssets: ";
    if (!duplicates.empty()) SAIGA_EXIT_ERROR(prefix + "the asset '" + duplicates[0] + "' is added twice");
    constexpr int32_t kLimit = int32_t(1) << 24;  // 16 km: exact in float
    auto inRange             = [](int32_t v) { return v > -kLimit && v < kLimit; };
    for (const Asset& a : list)
    {
        const std::string what = prefix + "asset '" + a.name + "': ";
        if (a.name.empty()) SAIGA_EXIT_ERROR(prefix + "an asset has an empty name");
        if (a.data.parts.empty()) SAIGA_EXIT_ERROR(what + "no parts");
        size_t triangles = 0;
        for (size_t i = 0; i < a.data.parts.size(); ++i)
        {
            const CollisionPart& p = a.data.parts[i];
            const std::string pw   = what + "part " + std::to_string(i) + ": ";
            for (int c = 0; c < 3; ++c)
                if (!inRange(p.centre[size_t(c)]) || !inRange(p.extents[size_t(c)]))
                    SAIGA_EXIT_ERROR(pw + "a coordinate beyond 16 km");
            switch (p.kind)
            {
                case CollisionPart::Kind::Box:
                    if (p.extents[0] <= 0 || p.extents[1] <= 0 || p.extents[2] <= 0)
                        SAIGA_EXIT_ERROR(pw + "the box half extents must be positive");
                    break;
                case CollisionPart::Kind::Sphere:
                    if (p.extents[0] <= 0) SAIGA_EXIT_ERROR(pw + "the sphere radius must be positive");
                    break;
                case CollisionPart::Kind::Capsule:
                case CollisionPart::Kind::Cylinder:
                    if (p.extents[0] <= 0 || p.extents[1] <= 0)
                        SAIGA_EXIT_ERROR(pw + "the radius and the half height must be positive");
                    break;
                case CollisionPart::Kind::ConvexHull:
                    if (p.vertices.size() < 4) SAIGA_EXIT_ERROR(pw + "a convex hull needs at least 4 vertices");
                    break;
                case CollisionPart::Kind::TriangleMesh:
                    if (p.vertices.size() < 3 || p.indices.empty() || p.indices.size() % 3 != 0)
                        SAIGA_EXIT_ERROR(pw + "a triangle mesh needs vertices and three indices per triangle");
                    for (uint32_t idx : p.indices)
                        if (idx >= p.vertices.size()) SAIGA_EXIT_ERROR(pw + "an index beyond the vertices");
                    triangles += p.indices.size() / 3;
                    break;
                default:
                    SAIGA_EXIT_ERROR(pw + "unknown kind " + std::to_string(int(p.kind)));
            }
            for (const auto& v : p.vertices)
                for (int c = 0; c < 3; ++c)
                    if (!inRange(v[size_t(c)])) SAIGA_EXIT_ERROR(pw + "a vertex beyond 16 km");
        }
        if (triangles > (size_t(1) << 20)) SAIGA_EXIT_ERROR(what + "more than 2^20 triangles");
    }
    for (size_t i = 0; i < staticList.size(); ++i)
    {
        const CollisionStatic& s = staticList[i];
        const std::string what   = prefix + "static " + std::to_string(i) + " ('" + s.asset + "'): ";
        if (!find(s.asset)) SAIGA_EXIT_ERROR(what + "an unknown asset");
        if (s.space >= spaceCount) SAIGA_EXIT_ERROR(what + "an unknown space " + std::to_string(s.space));
        if (!s.position.allFinite() || !std::isfinite(s.rotation.w()) || !std::isfinite(s.rotation.x()) ||
            !std::isfinite(s.rotation.y()) || !std::isfinite(s.rotation.z()) || s.rotation.norm() < 0.5)
            SAIGA_EXIT_ERROR(what + "a non-finite pose");
    }
}

}  // namespace Engine
}  // namespace Saiga
