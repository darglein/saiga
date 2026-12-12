/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/engine/pieces/PieceTypeList.h"

#include "saiga/core/util/assert.h"
#include "saiga/engine/physics/CollisionAssets.h"
#include "saiga/engine/physics/PhysicsConfig.h"
#include "saiga/engine/save/SchemaTable.h"

#include <algorithm>
#include <cmath>

namespace Saiga
{
namespace Engine
{
namespace
{
// The distance from the asset's origin that its geometry reaches at most (metres, conservative: every part's centre
// plus its bounding radius)
double colliderReach(const CollisionMeshData& data)
{
    auto len     = [](double x, double y, double z) { return std::sqrt(x * x + y * y + z * z); };
    double reach = 0;
    for (const CollisionPart& p : data.parts)
    {
        const double c = len(p.centre[0], p.centre[1], p.centre[2]);
        double r       = 0;
        switch (p.kind)
        {
            case CollisionPart::Kind::Box:
                r = len(p.extents[0], p.extents[1], p.extents[2]);
                break;
            case CollisionPart::Kind::Sphere:
                r = std::abs(double(p.extents[0]));
                break;
            case CollisionPart::Kind::Capsule:
                r = std::abs(double(p.extents[0])) + std::abs(double(p.extents[1]));
                break;
            case CollisionPart::Kind::Cylinder:
                r = len(p.extents[0], p.extents[1], 0);
                break;
            case CollisionPart::Kind::ConvexHull:
            case CollisionPart::Kind::TriangleMesh:
                for (const auto& v : p.vertices) r = std::max(r, len(v[0], v[1], v[2]));
                break;
        }
        reach = std::max(reach, (c + r) / 1024.0);
    }
    return reach;
}
bool finite3(const Vec3& v)
{
    return std::isfinite(v(0)) && std::isfinite(v(1)) && std::isfinite(v(2));
}

// A fixed-size field type of a piece state struct (Q6): scalars, enums, double math types, arrays of them and nested
// structs of them; no strings, vectors, entity handles or floats (R-MATH-1). The first violation as a message
std::string fixedFieldViolation(const PieceStateInfo& s, const SchemaType& t, int depth)
{
    if (depth > kMaxStructDepth) return "struct nesting too deep";
    for (const FieldInfo& f : t.fields)
    {
        std::string type = f.type;
        // Arrays: the element type
        while (type.rfind("array<", 0) == 0)
        {
            const size_t comma = type.rfind(',');
            type               = type.substr(6, comma == std::string::npos ? 0 : comma - 6);
        }
        static const char* const kScalars[] = {"bool",  "enum",   "int8",   "int16",  "int32",  "int64",
                                               "uint8", "uint16", "uint32", "uint64", "double", "PersistentId",
                                               "vec2d", "vec3d",  "vec4d",  "mat3d",  "mat4d",  "quatd"};
        bool scalar                         = false;
        for (const char* k : kScalars) scalar = scalar || type == k;
        if (scalar) continue;
        if (type == "string" || type.rfind("vector<", 0) == 0 || type == "Entity" || type == "float" ||
            type == "quatf" ||
            (type.size() > 1 && type.back() == 'f' && (type.rfind("vec", 0) == 0 || type.rfind("mat", 0) == 0)))
            return "field '" + f.name + "' of " + t.name + " has the type " + f.type +
                   " (piece state is fixed size: scalars, enums, double math types, arrays and nested structs of them)";
        const SchemaType* nested = nullptr;
        for (const SchemaType& n : s.nested)
            if (n.name == type) nested = &n;
        if (!nested) return "field '" + f.name + "' of " + t.name + " has the unsupported type " + f.type;
        const std::string inner = fixedFieldViolation(s, *nested, depth + 1);
        if (!inner.empty()) return inner;
    }
    return "";
}
}  // namespace

PieceTypeList::Entry PieceTypeList::makeEntry(PieceTypeId id, const char* name, const char* mesh,
                                              const PieceTypeInfo& info)
{
    Entry e;
    e.id   = id;
    e.name = name ? name : "";
    e.mesh = mesh ? mesh : "";
    e.info = info;
    return e;
}

void PieceTypeList::add(PieceTypeId id, const char* name, const char* mesh, const PieceTypeInfo& info)
{
    entries_.push_back(makeEntry(id, name, mesh, info));
}

const PieceTypeList::Entry* PieceTypeList::find(PieceTypeId id) const
{
    auto it =
        std::lower_bound(entries_.begin(), entries_.end(), id, [](const Entry& e, PieceTypeId i) { return e.id < i; });
    if (it != entries_.end() && it->id == id) return &*it;
    // Before validate (unsorted): a linear search
    for (const Entry& e : entries_)
        if (e.id == id) return &e;
    return nullptr;
}

const PieceTypeList::Entry* PieceTypeList::find(const std::string& name) const
{
    for (const Entry& e : entries_)
        if (e.name == name) return &e;
    return nullptr;
}

bool PieceTypeList::anyCollider() const
{
    for (const Entry& e : entries_)
        if (!e.info.collider.empty()) return true;
    return false;
}

void PieceTypeList::validate(const CollisionAssetList& assets, const PhysicsConfig& physics)
{
    std::stable_sort(entries_.begin(), entries_.end(), [](const Entry& a, const Entry& b) { return a.id < b.id; });
    for (size_t i = 0; i < entries_.size(); ++i)
    {
        const Entry& e          = entries_[i];
        const std::string where = "piece type " + std::to_string(e.id) + " '" + e.name + "'";
        if (i > 0 && entries_[i - 1].id == e.id)
            SAIGA_EXIT_ERROR("WorldSetup::pieceTypes: the ID " + std::to_string(e.id) + " is registered twice ('" +
                             entries_[i - 1].name + "' and '" + e.name + "')");
        if (e.name.empty() || e.name.size() > 256)
            SAIGA_EXIT_ERROR("WorldSetup::pieceTypes: " + where + ": the name must have 1 to 256 bytes");
        for (size_t j = 0; j < i; ++j)
            if (entries_[j].name == e.name)
                SAIGA_EXIT_ERROR("WorldSetup::pieceTypes: the name '" + e.name + "' is registered twice");
        if (e.mesh.empty()) SAIGA_EXIT_ERROR("WorldSetup::pieceTypes: " + where + " has no mesh name");
        const Vec3& h = e.info.halfExtents;
        const Vec3& o = e.info.boxOffset;
        if (!finite3(h) || !finite3(o) || !(h(0) > 0 && h(1) > 0 && h(2) > 0))
            SAIGA_EXIT_ERROR("WorldSetup::pieceTypes: " + where + ": the box needs finite values and half extents > 0");
        if (!(o.norm() + h.norm() <= kMaxPieceRadius))
            SAIGA_EXIT_ERROR("WorldSetup::pieceTypes: " + where + ": the box reaches beyond kMaxPieceRadius (" +
                             std::to_string(int(kMaxPieceRadius)) + " m: |boxOffset| + |halfExtents|)");
        if (!e.info.collider.empty())
        {
            const CollisionAssetList::Asset* asset = assets.find(e.info.collider);
            if (!asset)
                SAIGA_EXIT_ERROR("WorldSetup::pieceTypes: " + where + ": the collider '" + e.info.collider +
                                 "' is not a collision asset (WorldSetup::collisionAssets)");
            // The collider's own reach, not only the box's (a small box with a 40 m collider would overhang a
            // neighbouring chunk beyond the collision sets' margin; PR review)
            if (!(colliderReach(asset->data) <= kMaxPieceRadius))
                SAIGA_EXIT_ERROR("WorldSetup::pieceTypes: " + where + ": the collider '" + e.info.collider +
                                 "' reaches beyond kMaxPieceRadius (16 m from the piece's position)");
            if (!(kMaxPieceRadius <= physics.requiredMargin))
                SAIGA_EXIT_ERROR("WorldSetup::pieceTypes: " + where +
                                 ": piece colliders need PhysicsConfig::requiredMargin >= kMaxPieceRadius (16 m)");
        }
        if (e.info.light)
        {
            const std::string reason = e.info.light->invalidReason();
            if (!reason.empty()) SAIGA_EXIT_ERROR("WorldSetup::pieceTypes: " + where + ": invalid light: " + reason);
        }
        if (e.state.hasState())
        {
            const std::string fixed = fixedFieldViolation(e.state, e.state.type, 0);
            if (!fixed.empty())
                SAIGA_EXIT_ERROR("WorldSetup::pieceTypes: " + where + ": the state struct " + e.state.name + ": " +
                                 fixed);
            if (e.state.defaultBytes.size() > kMaxPieceStateBytes)
                SAIGA_EXIT_ERROR("WorldSetup::pieceTypes: " + where + ": the state struct " + e.state.name + " has " +
                                 std::to_string(e.state.defaultBytes.size()) + " bytes (at most " +
                                 std::to_string(kMaxPieceStateBytes) + ")");
        }
    }
    // Two types sharing a state struct name must share its schema (one struct per name in SCHM): the version, the
    // defaults and the field names and types of the struct and its nested structs (review S30a)
    auto sameType = [](const SchemaType& x, const SchemaType& y)
    {
        if (x.name != y.name || x.version != y.version || x.fields.size() != y.fields.size()) return false;
        for (size_t f = 0; f < x.fields.size(); ++f)
            if (x.fields[f].name != y.fields[f].name || x.fields[f].type != y.fields[f].type ||
                x.fields[f].enumValues != y.fields[f].enumValues)
                return false;
        return true;
    };
    auto sameState = [&](const PieceStateInfo& x, const PieceStateInfo& y)
    {
        if (x.version != y.version || x.defaultBytes != y.defaultBytes || !sameType(x.type, y.type) ||
            x.nested.size() != y.nested.size())
            return false;
        for (size_t n = 0; n < x.nested.size(); ++n)
            if (!sameType(x.nested[n], y.nested[n])) return false;
        return true;
    };
    for (size_t i = 0; i < entries_.size(); ++i)
        for (size_t j = 0; j < i; ++j)
            if (entries_[i].state.hasState() && entries_[i].state.name == entries_[j].state.name &&
                !sameState(entries_[i].state, entries_[j].state))
                SAIGA_EXIT_ERROR("WorldSetup::pieceTypes: two state structs are named " + entries_[i].state.name);
}

}  // namespace Engine
}  // namespace Saiga
