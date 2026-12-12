/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/engine/pieces/PieceCodec.h"

#include "saiga/core/util/json11.hpp"
#include "saiga/engine/content/ChunkContent.h"
#include "saiga/engine/pieces/PieceTypeList.h"
#include "saiga/engine/save/GenericDecode.h"
#include "saiga/engine/save/MigrationList.h"
#include "saiga/engine/save/SchemaTable.h"
#include "saiga/engine/world/World.h"

#include <algorithm>
#include <cmath>

namespace Saiga
{
namespace Engine
{
namespace
{
void writeState(const std::vector<uint8_t>& state, BinaryWriter& w)
{
    w.write(uint32_t(state.size()));
    for (uint8_t b : state) w.write(b);
}

bool readState(BinaryReader& r, std::vector<uint8_t>& out, std::string& error)
{
    uint32_t n = 0;
    r.read(n);
    if (!r.ok()) return false;
    if (n > kMaxPieceStateBytes || n > r.remaining())
    {
        error = "a state of " + std::to_string(n) + " bytes (at most " + std::to_string(kMaxPieceStateBytes) + ")";
        return false;
    }
    out.resize(n);
    for (uint32_t i = 0; i < n; ++i) r.read(out[i]);
    return r.ok();
}

std::string chunkName(const ChunkId& c)
{
    return "space " + std::to_string(c.space) + " chunk (" + std::to_string(c.x) + ", " + std::to_string(c.z) + ")";
}
}  // namespace

void encodeChunkPieces(const ChunkPieces& p, const std::vector<uint16_t>& placedCodes, BinaryWriter& w)
{
    SAIGA_ASSERT(placedCodes.size() == p.placed.size());
    w.write(p.nextCounter);
    w.write(uint32_t(p.placed.size()));
    for (size_t i = 0; i < p.placed.size(); ++i)
    {
        const PlacedPiece& q = p.placed[i];
        w.write(q.counter);
        w.write(placedCodes[i]);
        for (int k = 0; k < 3; ++k) w.write(q.position(k));
        w.write(q.rotation.w());
        w.write(q.rotation.x());
        w.write(q.rotation.y());
        w.write(q.rotation.z());
        w.write(q.owner);
        w.write(uint8_t(q.lightOn ? 1 : 0));
        writeState(q.state, w);
    }
    w.write(uint32_t(p.removedStamped.size()));
    for (uint32_t c : p.removedStamped) w.write(c);
    w.write(uint32_t(p.overrides.size()));
    for (const PieceOverride& o : p.overrides)
    {
        w.write(o.counter);
        w.write(uint8_t(o.lightOn ? 1 : 0));
        writeState(o.state, w);
    }
}

bool decodeChunkPieces(BinaryReader& r, DecodedChunkPieces& out, std::string& error)
{
    out            = DecodedChunkPieces();
    ChunkPieces& p = out.pieces;
    auto fail      = [&](const std::string& m)
    {
        error = m;
        return false;
    };
    auto readBool = [&](bool& b)
    {
        uint8_t v = 0;
        r.read(v);
        if (r.ok() && v > 1) return fail("a light byte " + std::to_string(v) + " (0 or 1)");
        b = v != 0;
        return r.ok();
    };
    r.read(p.nextCounter);
    uint32_t n = 0;
    r.read(n);
    if (!r.ok()) return fail(r.error());
    if (p.nextCounter > kMaxPieceCounter)
        return fail("the next counter " + std::to_string(p.nextCounter) + " beyond 2^24");
    if (n > kMaxChunkPieces)
        return fail(std::to_string(n) + " placed pieces (at most " + std::to_string(kMaxChunkPieces) + ")");
    p.placed.resize(n);
    for (uint32_t i = 0; i < n; ++i)
    {
        PlacedPiece& q = p.placed[i];
        r.read(q.counter);
        uint16_t code = 0;
        r.read(code);
        q.type      = code;
        double v[7] = {0, 0, 0, 0, 0, 0, 0};
        for (double& x : v) r.read(x);
        r.read(q.owner);
        if (!r.ok()) return fail(r.error());
        if (!readBool(q.lightOn) || !readState(r, q.state, error)) return error.empty() ? fail(r.error()) : false;
        for (double x : v)
            if (!std::isfinite(x)) return fail("placed piece " + std::to_string(q.counter) + ": a non-finite pose");
        if (!(std::abs(v[1]) <= kMaxPieceHeight))
            return fail("placed piece " + std::to_string(q.counter) + ": a height beyond kMaxPieceHeight");
        q.position        = Vec3(v[0], v[1], v[2]);
        q.rotation        = Quat(v[3], v[4], v[5], v[6]);
        const double norm = q.rotation.coeffs().norm();
        if (!(std::abs(norm - 1) < 1e-6))
            return fail("placed piece " + std::to_string(q.counter) + ": not a unit rotation");
        if (q.counter >= p.nextCounter || (i > 0 && q.counter <= p.placed[i - 1].counter))
            return fail("placed piece counters must ascend below the next counter");
    }
    r.read(n);
    if (!r.ok()) return fail(r.error());
    if (n > r.remaining() / 4) return fail("the removed counters do not fit");
    p.removedStamped.resize(n);
    for (uint32_t i = 0; i < n; ++i)
    {
        r.read(p.removedStamped[i]);
        if (i > 0 && p.removedStamped[i] <= p.removedStamped[i - 1])
            return fail("removed stamped counters must ascend");
    }
    r.read(n);
    if (!r.ok()) return fail(r.error());
    if (n > r.remaining() / 9) return fail("the overrides do not fit");
    p.overrides.resize(n);
    for (uint32_t i = 0; i < n; ++i)
    {
        PieceOverride& o = p.overrides[i];
        r.read(o.counter);
        if (!r.ok()) return fail(r.error());
        if (!readBool(o.lightOn) || !readState(r, o.state, error)) return error.empty() ? fail(r.error()) : false;
        if (i > 0 && o.counter <= p.overrides[i - 1].counter) return fail("override counters must ascend");
        if (std::binary_search(p.removedStamped.begin(), p.removedStamped.end(), o.counter))
            return fail("an override of the removed stamped piece " + std::to_string(o.counter));
    }
    if (!r.ok()) return fail(r.error());
    return true;
}

void writePieceTypeTable(const PieceTypeTable& table, BinaryWriter& w)
{
    w.write(uint32_t(table.size()));
    for (const PieceTypeTableRow& row : table)
    {
        w.write(row.name);
        w.write(row.stateStruct);
    }
}

bool readPieceTypeTable(BinaryReader& r, PieceTypeTable& out, std::string& error)
{
    out.clear();
    uint32_t n = 0;
    r.read(n);
    if (r.ok() && n > 65536)
    {
        error = "a piece type table of " + std::to_string(n) + " types";
        return false;
    }
    for (uint32_t i = 0; i < n && r.ok(); ++i)
    {
        PieceTypeTableRow row;
        r.read(row.name);
        r.read(row.stateStruct);
        if (r.ok() && (row.name.empty() || row.name.size() > 256 || row.stateStruct.size() > 256))
        {
            error = "a piece type name of " + std::to_string(row.name.size()) + " bytes";
            return false;
        }
        out.push_back(std::move(row));
    }
    if (!r.ok())
    {
        error = r.error();
        return false;
    }
    return true;
}

uint16_t PieceTypeTableBuilder::codeOf(const std::string& typeName)
{
    for (size_t i = 0; i < rows.size(); ++i)
        if (rows[i].name == typeName) return uint16_t(i);
    const PieceTypeList::Entry* t = w.pieceTypes().find(typeName);
    SAIGA_ASSERT(t, "PieceTypeTableBuilder: unknown type " + typeName);
    rows.push_back({t->name, t->state.name});
    return uint16_t(rows.size() - 1);
}

std::vector<uint16_t> PieceTypeTableBuilder::add(const ChunkId& chunk, const ChunkPieces& pieces)
{
    std::vector<uint16_t> codes;
    for (const PlacedPiece& q : pieces.placed) codes.push_back(codeOf(w.pieceTypes().find(q.type)->name));
    if (!pieces.overrides.empty())
    {
        const std::vector<StampedPiece>& list = w.stampedPieces(chunk);
        for (const PieceOverride& o : pieces.overrides)
            if (o.counter < list.size()) codeOf(list[o.counter].type);
    }
    return codes;
}

namespace
{
// The state bytes of a saved type row as the current type's bytes (Q6, Q14)
bool importState(const PieceTypeList::Entry& type, const PieceTypeTableRow& row, const SchemaTable& saved,
                 const SchemaTable& current, const MigrationList& migrations, std::vector<uint8_t>& state,
                 std::string& error)
{
    const PieceStateInfo& info = type.state;
    if (!info.hasState())
    {
        // A type without state (or one that lost its state struct since the save: the saved state is dropped)
        if (row.stateStruct.empty() && !state.empty())
        {
            error = "state bytes of a type without state";
            return false;
        }
        state.clear();
        return true;
    }
    if (row.stateStruct.empty())
    {
        // Saved without state: the type's default
        if (!state.empty())
        {
            error = "state bytes of a type saved without state";
            return false;
        }
        state = info.defaultBytes;
        return true;
    }
    const SchemaType* savedType   = saved.findStruct(row.stateStruct);
    const SchemaType* currentType = current.findStruct(info.name);
    if (!savedType || !currentType)
    {
        error = "the state struct " + row.stateStruct + " is not in the schema";
        return false;
    }
    if (row.stateStruct != info.name)
    {
        error =
            "the state struct of piece type '" + type.name + "' changed from " + row.stateStruct + " to " + info.name;
        return false;
    }
    std::string reason;
    const SchemaMatch m = compareTypes(saved, *savedType, current, *currentType, reason);
    if (m == SchemaMatch::Incompatible)
    {
        error = "the state struct " + row.stateStruct + ": " + reason;
        return false;
    }
    if (m == SchemaMatch::Same)
    {
        // Decoded, not only measured (bool bytes, enum values, the length)
        if (!info.decode(state.data(), state.size(), &error))
        {
            error = "the state of piece type '" + type.name + "': " + error;
            return false;
        }
        return true;
    }
    SaveDecoder decoder(saved, &current, &migrations);
    BinaryReader r(state.data(), state.size());
    json11::Json json;
    if (!decoder.decode(*savedType, r, currentType, json, error) || !r.atEnd())
    {
        if (error.empty()) error = "bytes left over";
        error = "the state of piece type '" + type.name + "': " + error;
        return false;
    }
    std::vector<uint8_t> bytes = info.defaultBytes;
    if (!info.mergeJson(json, bytes, &error, false))
    {
        error = "the state of piece type '" + type.name + "': " + error;
        return false;
    }
    state = std::move(bytes);
    return true;
}
}  // namespace

bool importChunkPieces(const World& world, const ChunkId& chunk, const PieceTypeTable& table, const SchemaTable& saved,
                       const SchemaTable& current, const MigrationList& migrations,
                       const std::vector<StampedPiece>& stamped, DecodedChunkPieces&& in, ChunkPieces& out,
                       std::string& error)
{
    const std::string where = chunkName(chunk);
    auto fail               = [&](const std::string& m)
    {
        error = where + ": " + m;
        return false;
    };
    out = std::move(in.pieces);
    for (PlacedPiece& q : out.placed)
    {
        if (q.type >= table.size()) return fail("placed piece " + std::to_string(q.counter) + ": an unknown type code");
        const PieceTypeTableRow& row  = table[q.type];
        const PieceTypeList::Entry* t = world.pieceTypes().find(row.name);
        if (!t) return fail("the piece type '" + row.name + "' is not registered");
        q.type = t->id;
        if (!pieceInsideChunk(q.position, chunk, chunkSize))
            return fail("placed piece " + std::to_string(q.counter) + " lies outside its chunk");
        std::string e;
        if (!importState(*t, row, saved, current, migrations, q.state, e))
            return fail("placed piece " + std::to_string(q.counter) + ": " + e);
    }
    for (uint32_t c : out.removedStamped)
        if (c >= stamped.size())
            return fail("the removed stamped piece " + std::to_string(c) + " does not exist (" +
                        std::to_string(stamped.size()) + " stamped pieces)");
    for (PieceOverride& o : out.overrides)
    {
        if (o.counter >= stamped.size())
            return fail("the overridden stamped piece " + std::to_string(o.counter) + " does not exist (" +
                        std::to_string(stamped.size()) + " stamped pieces)");
        const std::string& name       = stamped[o.counter].type;
        const PieceTypeList::Entry* t = world.pieceTypes().find(name);
        if (!t) return fail("the piece type '" + name + "' is not registered");
        const PieceTypeTableRow* row = nullptr;
        for (const PieceTypeTableRow& r : table)
            if (r.name == name) row = &r;
        if (!row) return fail("the piece type '" + name + "' of an override is not in the type table");
        std::string e;
        if (!importState(*t, *row, saved, current, migrations, o.state, e))
            return fail("the override of stamped piece " + std::to_string(o.counter) + ": " + e);
    }
    // The store's invariant: an override equal to its type's defaults does not exist (a type that lost its state, a
    // row saved without state or a migration can land on the defaults; review S30a)
    out.overrides.erase(std::remove_if(out.overrides.begin(), out.overrides.end(),
                                       [&](const PieceOverride& o)
                                       {
                                           const PieceTypeList::Entry* t =
                                               world.pieceTypes().find(stamped[o.counter].type);
                                           return o.lightOn == t->defaultLightOn() && o.state == t->state.defaultBytes;
                                       }),
                        out.overrides.end());
    return true;
}

}  // namespace Engine
}  // namespace Saiga
