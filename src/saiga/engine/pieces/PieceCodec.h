/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The per-chunk binary form of a chunk's piece modifications (docs/engine_design.md §15.1; S30 Q14), shared by the
// save blob's PIEC, the save directory's RPCE records and (S30b) the pieces of ChunkSnapshot:
//
//   u32 nextCounter
//   u32 placed; per placed piece (counter order): u32 counter, u16 type code, f64 x, y, z, f64 w, x, y, z (rotation),
//       u64 owner, u8 lightOn, u32 state length, the state bytes
//   u32 removed; per removed stamped counter (sorted, unique): u32 counter
//   u32 overrides; per override (counter order): u32 counter, u8 lightOn, u32 state length, the state bytes
//
// The type code is an index into the container's type table (PIEC, RPCE: PieceTypeTable) or a type ID (S30b). The
// decoder checks the structure and the bounds without a World (counts within the caps, counters below 2^24 and in
// order, finite poses, state lengths <= kMaxPieceStateBytes, no bytes left over); importChunkPieces checks a decoded
// chunk against the World (types, the stamped list, the chunk of each position) and decodes every state through the
// saved schema (Q6: bytes from outside are decoded, not only measured; changed structs migrate).

#pragma once

#include "saiga/engine/ecs/VisitBinary.h"
#include "saiga/engine/pieces/PieceStore.h"
#include "saiga/export.h"

#include <string>
#include <vector>

namespace Saiga
{
namespace Engine
{
class World;
struct SchemaTable;
class MigrationList;
struct StampedPiece;

// A decoded chunk: the pieces with the placed pieces' type codes (PlacedPiece::type is the code until imported)
struct DecodedChunkPieces
{
    ChunkPieces pieces;
};

// The type table of PIEC / RPCE: per code the type name and its state struct name (empty: no state)
struct PieceTypeTableRow
{
    std::string name, stateStruct;
};
using PieceTypeTable = std::vector<PieceTypeTableRow>;

// code(type): the type code of a placed piece's type
SAIGA_ENGINE_API void encodeChunkPieces(const ChunkPieces& pieces, const std::vector<uint16_t>& placedCodes,
                                        BinaryWriter& w);
SAIGA_ENGINE_API bool decodeChunkPieces(BinaryReader& r, DecodedChunkPieces& out, std::string& error);

SAIGA_ENGINE_API void writePieceTypeTable(const PieceTypeTable& table, BinaryWriter& w);
SAIGA_ENGINE_API bool readPieceTypeTable(BinaryReader& r, PieceTypeTable& out, std::string& error);

// The table of the types a set of chunks uses (placed pieces and the stamped pieces with overrides, by name order of
// first use) and each placed piece's code. stamped(chunk): the chunk's stamped list
class SAIGA_ENGINE_API PieceTypeTableBuilder
{
   public:
    explicit PieceTypeTableBuilder(const World& world) : w(world) {}
    // The codes of the chunk's placed pieces (the table grows); the stamped types with overrides are added too
    std::vector<uint16_t> add(const ChunkId& chunk, const ChunkPieces& pieces);
    const PieceTypeTable& table() const { return rows; }

   private:
    const World& w;
    PieceTypeTable rows;
    uint16_t codeOf(const std::string& typeName);
};

// A decoded chunk against the World. The caller checks the chunk first (an open-world space, the chunk range, a
// sequence > 0: WorldLoader::stagePieces; S30b's snapshot the same). This checks the placed pieces' codes through
// the table to registered types and their positions inside the chunk, the removed and overridden counters below the
// stamped list's size (stamped: the chunk's list of the plans the load commits), every state decoded through the saved
// schema (saved: the container's schema table; Same: the type's reader; Compatible / Migrate: the generic decoder with
// the migrations, merged into the type's default). error names the chunk
SAIGA_ENGINE_API bool importChunkPieces(const World& world, const ChunkId& chunk, const PieceTypeTable& table,
                                        const SchemaTable& saved, const SchemaTable& current,
                                        const MigrationList& migrations, const std::vector<StampedPiece>& stamped,
                                        DecodedChunkPieces&& in, ChunkPieces& out, std::string& error);

}  // namespace Engine
}  // namespace Saiga
