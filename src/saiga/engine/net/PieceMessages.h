/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The piece message (docs/engine_design.md §13.2, §12.5; S30b Q16): a raw engine message host -> clients on
// Channel::State, reliable, with the replication epoch (ordered with Resync, S22's terrain and S23b's tombstone
// messages, so one chunk's sequence order across the kinds holds); each peer gets only the entries of the chunks it
// subscribed (a subscription's pieces arrive in ChunkSnapshot, net/ChunkMessages.h).
//
//   PieceModification  epoch (u32), space (u16), entry count (u16, 1..1024); per entry: chunk x, z (i32), the chunk's
//                      sequence after the change (u32), op (u8: 0 place, 1 remove, 2 update), slot (u8: 253 placed,
//                      254 stamped), counter (u32, < 2^24);
//                      place (slot 253 only): type (u16), position (3 x f64 bits), rotation w, x, y, z (4 x f64 bits),
//                      owner (u64), lightOn (u8), state length (u16) + the state bytes;
//                      update: lightOn (u8), state length (u16) + the state bytes (the piece's whole new light switch
//                      and state); remove: nothing more
//
// The decoder checks only what needs no world (the structure, op / slot combinations, light bytes 0 / 1, state lengths
// <= kMaxPieceStateBytes, finite poses, counters, no bytes left over); the client's handler checks the rest (types,
// the chunk of a position, the state bytes decoded by the type's reader, stamped counters;
// ClientChunkSync::onPieceModification).

#pragma once

#include "saiga/core/math/ChunkId.h"
#include "saiga/engine/pieces/PieceTypes.h"
#include "saiga/export.h"

#include <cstdint>
#include <string>
#include <vector>

namespace Saiga
{
namespace Engine
{
constexpr size_t kMaxPieceEntries = 1024;

enum class PieceOp : uint8_t
{
    Place  = 0,
    Remove = 1,
    Update = 2,
};

// One applied piece modification of a chunk (the host's state list, the wire, the client's queue)
struct PieceEntry
{
    int32_t x = 0, z = 0;
    uint32_t sequence = 0;
    PieceOp op        = PieceOp::Place;
    uint8_t slot      = uint8_t(kPlacedPieceSlot);
    uint32_t counter  = 0;
    // Place
    PieceTypeId type = 0;
    Vec3 position    = Vec3::Zero();
    Quat rotation    = Quat::Identity();
    uint64_t owner   = 0;
    // Place and update
    bool lightOn = true;
    std::vector<uint8_t> state;

    PieceKey key(SpaceId space) const
    {
        PieceKey k;
        k.chunk.space       = space;
        k.chunk.x           = x;
        k.chunk.z           = z;
        k.key.generatorSlot = slot;
        k.key.counter       = counter;
        return k;
    }
};

struct PieceModificationMessage
{
    uint32_t epoch = 0;
    SpaceId space  = 0;
    std::vector<PieceEntry> entries;
};

SAIGA_ENGINE_API void encodePieceModification(uint32_t epoch, SpaceId space, const std::vector<PieceEntry>& entries,
                                              std::vector<uint8_t>& out);
// Untrusted input: false with the error (truncated, a count out of bounds, an op / slot combination, a state above the
// bound, a non-finite pose, bytes left over)
SAIGA_ENGINE_API bool decodePieceModification(const uint8_t* data, size_t size, PieceModificationMessage& out,
                                              std::string& error);

}  // namespace Engine
}  // namespace Saiga
