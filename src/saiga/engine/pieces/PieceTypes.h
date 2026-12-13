/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// Placed pieces (tier 1p; docs/engine_design.md §12.5, S30): the value types of the piece API. A piece is named by its
// PieceKey (the chunk and an InstanceKey of the engine slots 253 = placed, 254 = stamped), never by pointer
// (R-STATE-2); its pose is double (R-MATH-1).

#pragma once

#include "saiga/core/math/ChunkId.h"
#include "saiga/core/math/Types.h"
#include "saiga/engine/components/LightSource.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace Saiga
{
namespace Engine
{
// A piece type of the game's enum (R-REG-1)
using PieceTypeId = uint16_t;

// The engine's instance key slots of pieces (§12.5, Q4); 255 is the prefab static parts of the content render sets
constexpr uint32_t kPlacedPieceSlot  = 253;
constexpr uint32_t kStampedPieceSlot = 254;
// Placed pieces per chunk (a placement beyond it is refused) and stamped pieces per chunk (a plan beyond it is a
// generation error: it bounds the overrides and removals); the state bytes of one piece
constexpr size_t kMaxChunkPieces     = 4096;
constexpr size_t kMaxPieceStateBytes = 256;
// The counters of placed pieces stay below 2^24 (the render key slot << 24 | counter); never reused in a chunk
constexpr uint32_t kMaxPieceCounter = uint32_t(1) << 24;
// A piece's box reaches at most this far from its position (into a neighbouring chunk); the contact tolerance of
// pieceNeighbours
constexpr double kMaxPieceRadius      = 16;
constexpr double kPieceContactEpsilon = 0.01;
// A piece's height |y| stays below this (a finite but huge y would become inf in the float render data and the
// collider cells; review S30)
constexpr double kMaxPieceHeight = 1e6;

// The position lies in the chunk (compared in double: no float-to-int conversion of an unbounded value) and its height
// is within kMaxPieceHeight; false for non-finite values
inline bool pieceInsideChunk(const Vec3& p, const ChunkId& c, double chunkMeters)
{
    return p.x() >= double(c.x) * chunkMeters && p.x() < double(c.x + 1) * chunkMeters &&
           p.z() >= double(c.z) * chunkMeters && p.z() < double(c.z + 1) * chunkMeters &&
           std::abs(p.y()) <= kMaxPieceHeight;
}

// The key of a piece: the chunk of its position at placement (placed) or of its site's stamped list (stamped)
struct PieceKey
{
    static constexpr const char* name = "PieceKey";
    static constexpr uint32_t version = 1;

    ChunkId chunk;
    InstanceKey key;

    // False for a refused placement (World::placePiece returns a default key)
    bool valid() const { return key.generatorSlot == kPlacedPieceSlot || key.generatorSlot == kStampedPieceSlot; }
    bool stamped() const { return key.generatorSlot == kStampedPieceSlot; }

    template <class V>
    void visit(V& v)
    {
        v("chunk", chunk);
        v("key", key);
    }

    bool operator==(const PieceKey& o) const { return chunk == o.chunk && key == o.key; }
    bool operator!=(const PieceKey& o) const { return !(*this == o); }
    bool operator<(const PieceKey& o) const { return std::tie(chunk, key) < std::tie(o.chunk, o.key); }
};

// A piece as the queries see it (World::piece, forEachPiece); state points into the store or the type's default and
// is valid until the next piece write
struct PieceView
{
    PieceKey key;
    PieceTypeId type                  = 0;
    Vec3 position                     = Vec3::Zero();
    Quat rotation                     = Quat::Identity();
    uint64_t owner                    = 0;
    bool lightOn                      = true;
    bool stamped                      = false;
    const std::vector<uint8_t>* state = nullptr;
};

// The registration data of a piece type (PieceTypeList::add)
struct PieceTypeInfo
{
    // The piece's box (the queries): half extents (each > 0) and its centre in the piece frame
    Vec3 halfExtents = Vec3::Zero();
    Vec3 boxOffset   = Vec3::Zero();
    // A collision asset name (WorldSetup::collisionAssets); empty: no collider
    std::string collider;
    // A light in the piece frame (offset, rotation); its `on` is the default of a piece's light switch
    std::optional<LightSource> light;
};

// What changed in a chunk's pieces (World::onPiecesChanged, Q2): Placed / Removed rebuild the chunk's piece render set,
// its light list and the one compound cell of the piece; Light the light list; State nothing visible (the save's dirty
// mark); Replaced (the bulk paths: a load, a client snapshot, a drop, a Resync) the set, the light list and every cell
// of the chunk
enum class PieceChange : uint8_t
{
    Placed,
    Removed,
    Light,
    State,
    Replaced
};

}  // namespace Engine
}  // namespace Saiga
