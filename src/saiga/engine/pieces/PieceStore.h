/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The piece store (docs/engine_design.md §12.5; S30 Q3): World state next to the chunk records. Per chunk with piece
// modifications, in ChunkId order: the placed pieces (by counter), the removed stamped pieces and the state / light
// overrides of stamped pieces. A chunk has an entry iff a field differs from the default; entries are never evicted
// (modification state stays in memory, S25 G2). Plus the step-scoped reservations of placed counters (Q4) and the
// counters of PieceStats. Written only by the World's piece writes, loads and the client's chunk sync (S30b).

#pragma once

#include "saiga/engine/pieces/PieceTypes.h"
#include "saiga/export.h"

#include <cstdint>
#include <map>
#include <set>
#include <vector>

namespace Saiga
{
namespace Engine
{
struct PlacedPiece
{
    uint32_t counter = 0;
    PieceTypeId type = 0;
    Vec3 position    = Vec3::Zero();      // space coordinates (double)
    Quat rotation    = Quat::Identity();  // normalized
    uint64_t owner   = 0;                 // Player::characterId (stored, not enforced)
    bool lightOn     = true;
    std::vector<uint8_t> state;  // the binary visit form of the type's state struct

    bool operator==(const PlacedPiece& o) const
    {
        return counter == o.counter && type == o.type && position == o.position &&
               rotation.coeffs() == o.rotation.coeffs() && owner == o.owner && lightOn == o.lightOn && state == o.state;
    }
};

// The state and light of a stamped piece that differ from its type's defaults
struct PieceOverride
{
    uint32_t counter = 0;
    bool lightOn     = true;
    std::vector<uint8_t> state;

    bool operator==(const PieceOverride& o) const
    {
        return counter == o.counter && lightOn == o.lightOn && state == o.state;
    }
};

struct SAIGA_ENGINE_API ChunkPieces
{
    // The next counter of a placed piece (counters are never reused in a chunk)
    uint32_t nextCounter = 0;
    std::vector<PlacedPiece> placed;       // by counter
    std::vector<uint32_t> removedStamped;  // sorted, unique
    std::vector<PieceOverride> overrides;  // by counter, never of a removed piece

    bool empty() const { return nextCounter == 0 && placed.empty() && removedStamped.empty() && overrides.empty(); }
    bool operator==(const ChunkPieces& o) const
    {
        return nextCounter == o.nextCounter && placed == o.placed && removedStamped == o.removedStamped &&
               overrides == o.overrides;
    }
    bool operator!=(const ChunkPieces& o) const { return !(*this == o); }

    const PlacedPiece* findPlaced(uint32_t counter) const;
    PlacedPiece* findPlaced(uint32_t counter);
    bool stampedRemoved(uint32_t counter) const;
    const PieceOverride* findOverride(uint32_t counter) const;
};

// Counters of the piece writes and rebuilds (not state: not saved or hashed; Q2: no timing)
struct PieceStats
{
    uint64_t placed = 0, removed = 0, stateChanges = 0, lightChanges = 0;
    // Placements refused by a cap or an exhausted sequence; state / light writes of a missing piece
    uint64_t refused = 0, missing = 0;
    // Rebuilds of piece render sets, light lists and compound cells
    uint64_t setRebuilds = 0, lightListRebuilds = 0, cellRebuilds = 0;
};

class SAIGA_ENGINE_API PieceStore
{
   public:
    using Map = std::map<ChunkId, ChunkPieces>;

    const ChunkPieces* find(const ChunkId& chunk) const;
    // The chunk's entry, created if missing (a writer erases it again with eraseIfEmpty)
    ChunkPieces& get(const ChunkId& chunk) { return map[chunk]; }
    void eraseIfEmpty(const ChunkId& chunk);
    // Replaces a chunk's entry (an empty one removes it)
    void set(const ChunkId& chunk, ChunkPieces pieces);
    const Map& chunks() const { return map; }
    bool empty() const { return map.empty(); }
    void clear() { map.clear(); }
    // The chunks of a space in ChunkId order
    std::vector<ChunkId> chunksOf(SpaceId space) const;

    // The store side of one applied piece write (the host's applies and a client's live entries, S30b); the caller
    // checked existence and the caps, sets the sequence and notifies. insertPlaced: in counter order, nextCounter =
    // max(nextCounter, counter + 1) (Q4). remove: a placed piece is erased, a stamped one's counter goes into
    // removedStamped (its override erased). update: the light switch and the state of a placed piece, or the override
    // of a stamped one (erased when both equal the type's defaults)
    void insertPlaced(const ChunkId& chunk, PlacedPiece&& piece);
    void remove(const PieceKey& key);
    void update(const PieceKey& key, bool lightOn, const std::vector<uint8_t>& state, bool defaultLightOn,
                const std::vector<uint8_t>& defaultState);

    // Step-scoped reservations of placed counters (Q4): handed out by placePiece during a step; each is released when
    // its placement applies or is refused (PR review: a settled placement no longer counts against the cap), the rest
    // at the end of every command flush and by an aborted step
    uint32_t reserved(const ChunkId& chunk) const;
    // The counter the next placement takes: above the chunk's next counter and every outstanding reservation
    uint32_t nextCounter(const ChunkId& chunk) const;
    void reserve(const ChunkId& chunk, uint32_t counter) { reservations[chunk].insert(counter); }
    void release(const ChunkId& chunk, uint32_t counter);
    void clearReservations() { reservations.clear(); }

    PieceStats stats;

   private:
    Map map;
    std::map<ChunkId, std::set<uint32_t>> reservations;
};

}  // namespace Engine
}  // namespace Saiga
