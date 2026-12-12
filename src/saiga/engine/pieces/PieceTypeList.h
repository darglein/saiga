/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The registered piece types of a world (docs/engine_design.md §12.5, S30 Q5; R-REG-1): ID (the game's enum), name,
// mesh, box, collider, light and an optional state struct per type, filled by WorldSetup::pieceTypes and validated by
// the World's constructor (fatal in every build). A piece's state is the binary visit form of its type's state struct
// (Q6): the store, the hash and the saves need no type knowledge; PieceStateInfo holds the typed functions (decode,
// JSON) the boundaries use.

#pragma once

#include "saiga/core/util/json11.hpp"
#include "saiga/engine/ecs/TypeSchema.h"
#include "saiga/engine/ecs/VisitBinary.h"
#include "saiga/engine/ecs/VisitJson.h"
#include "saiga/engine/pieces/PieceTypes.h"
#include "saiga/export.h"

#include <cstdint>
#include <string>
#include <vector>

namespace Saiga
{
namespace Engine
{
class CollisionAssetList;
struct PhysicsConfig;

// The state struct of a piece type (empty name: the type has no state; its state is zero bytes)
struct PieceStateInfo
{
    std::string name;
    uint32_t version = 0;
    // The binary form of a default-constructed value (every value has this size: fixed-size fields only)
    std::vector<uint8_t> defaultBytes;
    // The schema of the struct and its nested structs (SchemaTable::fromWorld adds them as structs)
    SchemaType type;
    std::vector<SchemaType> nested;
    // Decodes bytes with the struct's reader: true if they form one valid value (bool bytes 0/1, named enum values) and
    // nothing is left over
    bool (*decode)(const uint8_t* data, size_t size, std::string* error) = nullptr;
    // The value as its visit JSON
    json11::Json (*toJson)(const std::vector<uint8_t>& bytes) = nullptr;
    // Merges JSON fields into the value of bytes (finiteOnly: the world API's writes; a load's migrated state keeps
    // the non-finite values a write may have stored (review S30a)); false with the error, bytes unchanged
    bool (*mergeJson)(const json11::Json& json, std::vector<uint8_t>& bytes, std::string* error,
                      bool finiteOnly) = nullptr;

    bool hasState() const { return !name.empty(); }
    // The bytes are a valid value of this struct (a type without state: no bytes)
    bool valid(const uint8_t* data, size_t size, std::string* error) const
    {
        if (!hasState())
        {
            if (size == 0) return true;
            if (error) *error = std::to_string(size) + " state bytes for a piece type without state";
            return false;
        }
        return decode(data, size, error);
    }
};

class SAIGA_ENGINE_API PieceTypeList
{
   public:
    // A type with the state struct State (name, version, visit with fixed-size fields only: scalars, enums, double math
    // types, nested fixed structs; at most kMaxPieceStateBytes)
    template <class State>
    void add(PieceTypeId id, const char* name, const char* mesh, const PieceTypeInfo& info)
    {
        static_assert(VisitDetail::IsVisitStruct<State>::value, "a piece state struct needs name, version and visit");
        Entry e = makeEntry(id, name, mesh, info);
        e.state = stateInfo<State>();
        entries_.push_back(std::move(e));
    }
    // A type without state
    void add(PieceTypeId id, const char* name, const char* mesh, const PieceTypeInfo& info);

    struct Entry
    {
        PieceTypeId id = 0;
        std::string name, mesh;
        PieceTypeInfo info;
        PieceStateInfo state;
        // The default of a piece's light switch (the light's `on`; true without a light)
        bool defaultLightOn() const { return info.light ? info.light->on : true; }
    };
    const Entry* find(PieceTypeId id) const;
    const Entry* find(const std::string& name) const;
    // ID order (after validate)
    const std::vector<Entry>& entries() const { return entries_; }
    bool empty() const { return entries_.empty(); }
    // Some type has a collider
    bool anyCollider() const;

    // SAIGA_EXIT_ERROR (every build) on the first problem: duplicate IDs or names, a name outside 1..256 bytes, an
    // empty mesh, a non-finite box or half extents not > 0, |boxOffset| + |halfExtents| > kMaxPieceRadius, an unknown
    // collider asset, kMaxPieceRadius > physics.requiredMargin when a type has a collider, an invalid light, a state
    // struct with a field that is not fixed size or above kMaxPieceStateBytes. Sorts the entries by ID
    void validate(const CollisionAssetList& assets, const PhysicsConfig& physics);

    // The state info of a struct (the world API's tests)
    template <class State>
    static PieceStateInfo stateInfo()
    {
        PieceStateInfo s;
        s.name         = State::name;
        s.version      = State::version;
        s.defaultBytes = toBytes(State{});
        s.type         = describeType<State>(SchemaKind::Struct, 0);
        collectNestedTypes<State>(s.nested);
        s.decode = [](const uint8_t* data, size_t size, std::string* error)
        {
            State v{};
            return fromBytes(v, data, size, error);
        };
        s.toJson = [](const std::vector<uint8_t>& bytes)
        {
            State v{};
            if (!fromBytes(v, bytes)) return json11::Json();
            return Engine::toJson(v);
        };
        s.mergeJson = [](const json11::Json& json, std::vector<uint8_t>& bytes, std::string* error, bool finiteOnly)
        {
            State v{};
            if (!fromBytes(v, bytes, error)) return false;
            if (!fromJson(json, v, error, finiteOnly)) return false;
            std::vector<uint8_t> out;
            if (!toBytes(v, out, error)) return false;
            bytes = std::move(out);
            return true;
        };
        return s;
    }

   private:
    static Entry makeEntry(PieceTypeId id, const char* name, const char* mesh, const PieceTypeInfo& info);
    std::vector<Entry> entries_;
};

}  // namespace Engine
}  // namespace Saiga
