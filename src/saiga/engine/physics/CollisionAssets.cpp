/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// CollisionAssetList: registration and validation (S28a P15); the Jolt shapes of the assets (created once per asset and
// World, shared by its spaces), from the integer data by exact conversions (R-CONTENT-1).

#include "saiga/engine/physics/internal/JoltIncludes.h"
#ifndef JPH_DOUBLE_PRECISION
#    error "the physics sources need JPH_DOUBLE_PRECISION"
#endif

#include "saiga/core/util/assert.h"
#include "saiga/engine/content/ContentConvert.h"
#include "saiga/engine/content/GenerationPipeline.h"
#include "saiga/engine/content/GeneratorList.h"
#include "saiga/engine/content/Prefab.h"
#include "saiga/engine/core/Hash.h"
#include "saiga/engine/core/Log.h"
#include "saiga/engine/physics/CollisionAssets.h"
#include "saiga/engine/physics/internal/Convert.h"
#include "saiga/engine/physics/internal/PhysicsWorldImpl.h"
#include "saiga/engine/pieces/PieceTypeList.h"
#include "saiga/engine/world/World.h"

#include <algorithm>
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
    static constexpr int32_t kLimit = int32_t(1) << 24;  // 16 km: exact in float (static: MSVC does not capture it)
    auto inRange                    = [](int32_t v) { return v > -kLimit && v < kLimit; };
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

namespace
{
// 1/1024 m to metres: exact in float for |v| < 2^24 (validated)
float metres(int32_t v)
{
    return float(v) * (1.0f / 1024.0f);
}
JPH::Vec3 metres(const std::array<int32_t, 3>& v)
{
    return JPH::Vec3(metres(v[0]), metres(v[1]), metres(v[2]));
}

// The shape of one part at its origin (null: Jolt refused it)
JPH::RefConst<JPH::Shape> partShape(const CollisionPart& p)
{
    switch (p.kind)
    {
        case CollisionPart::Kind::Box:
        {
            const JPH::Vec3 h = metres(p.extents);
            return new JPH::BoxShape(h, std::min(JPH::cDefaultConvexRadius, 0.5f * h.ReduceMin()));
        }
        case CollisionPart::Kind::Sphere:
            return new JPH::SphereShape(metres(p.extents[0]));
        case CollisionPart::Kind::Capsule:
            return new JPH::CapsuleShape(metres(p.extents[1]), metres(p.extents[0]));
        case CollisionPart::Kind::Cylinder:
        {
            const float r = metres(p.extents[0]), h = metres(p.extents[1]);
            return new JPH::CylinderShape(h, r, std::min(JPH::cDefaultConvexRadius, 0.5f * std::min(r, h)));
        }
        case CollisionPart::Kind::ConvexHull:
        {
            JPH::Array<JPH::Vec3> points;
            for (const auto& v : p.vertices) points.push_back(metres(v));
            JPH::ConvexHullShapeSettings settings(points);
            JPH::ShapeSettings::ShapeResult r = settings.Create();
            return r.HasError() ? nullptr : r.Get();
        }
        case CollisionPart::Kind::TriangleMesh:
        {
            JPH::VertexList vertices;
            for (const auto& v : p.vertices) vertices.push_back(JPH::Float3(metres(v[0]), metres(v[1]), metres(v[2])));
            JPH::IndexedTriangleList triangles;
            for (size_t i = 0; i + 2 < p.indices.size(); i += 3)
                triangles.push_back(JPH::IndexedTriangle(p.indices[i], p.indices[i + 1], p.indices[i + 2]));
            JPH::MeshShapeSettings settings(std::move(vertices), std::move(triangles));
            JPH::ShapeSettings::ShapeResult r = settings.Create();
            return r.HasError() ? nullptr : r.Get();
        }
    }
    return nullptr;
}

JPH::RefConst<JPH::Shape> assetShapeOf(const CollisionMeshData& data, std::string& error)
{
    std::vector<JPH::RefConst<JPH::Shape>> shapes;
    for (size_t i = 0; i < data.parts.size(); ++i)
    {
        JPH::RefConst<JPH::Shape> s = partShape(data.parts[i]);
        if (!s)
        {
            error = "part " + std::to_string(i) + " is degenerate";
            return nullptr;
        }
        shapes.push_back(s);
    }
    auto rotation = [](uint16_t yaw)
    { return yaw == 0 ? JPH::Quat::sIdentity() : PhysicsDetail::toQ(contentRotation(yaw)); };
    if (shapes.size() == 1)
    {
        const CollisionPart& p = data.parts[0];
        if (p.yaw == 0 && p.centre == std::array<int32_t, 3>{}) return shapes[0];
        return new JPH::RotatedTranslatedShape(metres(p.centre), rotation(p.yaw), shapes[0]);
    }
    JPH::StaticCompoundShapeSettings compound;
    for (size_t i = 0; i < shapes.size(); ++i)
        compound.AddShape(metres(data.parts[i].centre), rotation(data.parts[i].yaw), shapes[i]);
    JPH::ShapeSettings::ShapeResult r = compound.Create();
    if (r.HasError())
    {
        error = r.GetError().c_str();
        return nullptr;
    }
    return r.Get();
}
}  // namespace

const JPH::Shape* PhysicsWorld::Impl::assetShape(int index)
{
    if (index < 0 || size_t(index) >= w.collisionAssets().assets().size()) return nullptr;
    if (assetShapes.size() <= size_t(index))
    {
        assetShapes.resize(size_t(index) + 1);
        assetState.resize(size_t(index) + 1, 0);
    }
    if (assetState[size_t(index)] == 0)
    {
        initJoltProcess();
        const CollisionAssetList::Asset& a = w.collisionAssets().assets()[size_t(index)];
        std::string error;
        assetShapes[size_t(index)] = assetShapeOf(a.data, error);
        assetState[size_t(index)]  = assetShapes[size_t(index)] ? 1 : 2;
        if (!assetShapes[size_t(index)])
            SAIGA_LOG("physics", "the collision asset '%s' has no valid shape: %s", a.name.c_str(), error.c_str());
    }
    return assetState[size_t(index)] == 1 ? assetShapes[size_t(index)].GetPtr() : nullptr;
}

namespace
{
struct CollisionHasher
{
    uint64_t h = kFnvOffset;
    template <class T>
    void pod(const T& v)
    {
        h = fnv1a64Bytes(&v, sizeof(T), h);
    }
    void str(const std::string& s)
    {
        pod(uint64_t(s.size()));
        h = fnv1a64Bytes(s.data(), s.size(), h);
    }
    void asset(const CollisionAssetList::Asset& a)
    {
        str(a.name);
        pod(uint64_t(a.data.parts.size()));
        for (const CollisionPart& p : a.data.parts)
        {
            pod(uint8_t(p.kind));
            for (int32_t v : p.centre) pod(v);
            pod(p.yaw);
            for (int32_t v : p.extents) pod(v);
            pod(uint64_t(p.vertices.size()));
            for (const auto& v : p.vertices)
                for (int32_t c : v) pod(c);
            pod(uint64_t(p.indices.size()));
            for (uint32_t i : p.indices) pod(i);
        }
    }
};
}  // namespace

uint64_t collisionHash(const World& world, const std::vector<uint32_t>* slotPrefix)
{
    const CollisionAssetList& assets = world.collisionAssets();
    const PhysicsConfig& config      = world.worldConfig().physics;
    CollisionHasher x;
    x.pod(int32_t(config.terrainBitsPerSample));
    x.pod(int32_t(config.terrainBlockSize));
    // The setup statics with their assets
    x.pod(uint64_t(assets.statics().size()));
    for (const CollisionStatic& s : assets.statics())
    {
        x.pod(s.space);
        // On the 1/1024 m grid and in 2^-20 rotation steps, not bitwise: two builds whose floating-point placement
        // differs in the last bits still agree (review round 3)
        auto grid = [](double v, double scale) { return int64_t(std::llround(v * scale)); };
        x.pod(grid(s.position.x(), 1024));
        x.pod(grid(s.position.y(), 1024));
        x.pod(grid(s.position.z(), 1024));
        x.pod(grid(s.rotation.w(), 1 << 20));
        x.pod(grid(s.rotation.x(), 1 << 20));
        x.pod(grid(s.rotation.y(), 1 << 20));
        x.pod(grid(s.rotation.z(), 1 << 20));
        if (const CollisionAssetList::Asset* a = assets.find(s.asset)) x.asset(*a);
    }
    // S29a (C12): the floor plane of each space template
    const std::vector<SpaceTemplate>& templates = world.worldConfig().spaceTemplates;
    x.pod(uint64_t(templates.size()));
    for (const SpaceTemplate& t : templates) x.pod(uint8_t(t.floorPlane ? 1 : 0));
    // The slots' mesh names with an asset, per generator in name order, sorted per slot
    const std::vector<const GeneratorList::Entry*> gens = world.generators().byName();
    for (size_t i = 0; i < gens.size(); ++i)
    {
        const std::vector<GeneratorSlot>& slots = gens[i]->slots;
        size_t n                                = slots.size();
        if (slotPrefix) n = i < slotPrefix->size() ? std::min<size_t>(n, (*slotPrefix)[i]) : 0;
        x.str(gens[i]->generator->name());
        x.pod(uint64_t(n));
        for (size_t k = 0; k < n; ++k)
        {
            // Per mesh index, in order (an instance's meshSlot selects its shape; CodeRabbit: a sorted name set
            // missed a reordered slot): whether it collides and the asset's data
            x.str(slots[k].name);
            x.pod(uint64_t(slots[k].meshes.size()));
            for (const std::string& m : slots[k].meshes)
            {
                const CollisionAssetList::Asset* a = assets.find(m);
                x.pod(uint8_t(a ? 1 : 0));
                if (a) x.asset(*a);
            }
        }
    }
    // S30 (Q12): the piece types' colliders in type ID order (only with piece types: other worlds hash as before)
    const PieceTypeList& pieces = world.pieceTypes();
    if (!pieces.empty())
    {
        x.pod(uint64_t(pieces.entries().size()));
        for (const PieceTypeList::Entry& t : pieces.entries())
        {
            x.pod(uint32_t(t.id));
            x.str(t.info.collider);
            const CollisionAssetList::Asset* a = t.info.collider.empty() ? nullptr : assets.find(t.info.collider);
            x.pod(uint8_t(a ? 1 : 0));
            if (a) x.asset(*a);
        }
    }
    return x.h;
}

uint64_t prefabCollisionHash(const CollisionAssetList& assets, const GenerationPlans& plans)
{
    CollisionHasher x;
    x.pod(uint64_t(plans.spaces.size()));
    for (const auto& space : plans.spaces)
    {
        std::vector<std::string> names;
        if (space)
            for (const auto& prefab : space->prefabs)
                if (prefab)
                    for (const PrefabStatic& st : prefab->statics)
                        if (assets.find(st.mesh)) names.push_back(st.mesh);
        std::sort(names.begin(), names.end());
        names.erase(std::unique(names.begin(), names.end()), names.end());
        x.pod(uint64_t(names.size()));
        for (const std::string& m : names)
        {
            x.str(m);
            x.asset(*assets.find(m));
        }
    }
    return x.h;
}

}  // namespace Engine
}  // namespace Saiga
