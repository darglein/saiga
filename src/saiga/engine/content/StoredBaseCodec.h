/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The stored base codec (docs/engine_design.md §15.1, §15.3; S27d, H16 of docs/stages/S27_far_content.plan.md): the
// saved form of a chunk's generated ChunkPlacement at a retired placement version, and the per-chunk tier-1 instance
// form it shares with the far cache payload (FarCache) and the far bases of RegionSnapshot. Little-endian, varints and
// zigzag as Varint.h; integer only.
//
//   instances (one chunk): count (varint); per instance in (slot, counter) order: slot (u8), counter (varint, the
//     difference to the previous counter of the same slot, the first absolute), meshSlot (varint), x (u16), z (u16)
//     (1/256 m, chunk relative), y (zigzag varint, the difference to the previous instance's y of the chunk), yaw
//     (u16), scale (u16), flags (varint)
//   stored base: placement version (u16), pinned version (u16), the section hashes heights, tier1, grass, stamps,
//     statics, total (6 x u64), the instances, grass size (u16), the grass densities (size^2 bytes)
//
// In memory (StoredBases), in BASE and in RBAS a stored base is one zstd frame of that form; ChunkSnapshot (bit 3)
// carries it uncompressed. Decoders take untrusted input (bounds in every build): counters below 2^24 and ascending per
// slot, slots <= 255, heights within kTerrainHeightLimit, a grass size of at most 256, no bytes left over, and the
// tier1 / grass / total hashes equal to the decoded content's.

#pragma once

#include "saiga/engine/content/ChunkContent.h"
#include "saiga/export.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace Saiga
{
namespace Engine
{
struct WireReader;

// The largest uncompressed stored base (a chunk of 2^24 candidates of a few slots stays far below it)
constexpr size_t kMaxStoredBaseBytes = size_t(64) << 20;

// The instances [first, last) of one chunk (sorted by (slot, counter))
// The largest encoded instance (slot 1, counter 4, mesh 3, x and z 4, y 5, yaw and scale 4, flags 5 bytes)
constexpr size_t kMaxEncodedInstanceBytes = 26;
SAIGA_ENGINE_API void encodeChunkInstances(const TierOneInstance* first, const TierOneInstance* last,
                                           std::vector<uint8_t>& out);
// One chunk's instances appended to out (strictly in (slot, counter) order, counters below 2^24); maxCount bounds the
// count (untrusted input); false with the error
SAIGA_ENGINE_API bool decodeChunkInstances(WireReader& r, uint64_t maxCount, std::vector<TierOneInstance>& out,
                                           std::string& error);

// The uncompressed form of a placement
SAIGA_ENGINE_API void encodeStoredBase(const ChunkPlacement& placement, std::vector<uint8_t>& out);
// Untrusted input: the placement of the chunk (id set from chunk); false with the error (bounds, hashes)
SAIGA_ENGINE_API bool decodeStoredBase(const uint8_t* data, size_t size, const ChunkId& chunk, ChunkPlacement& out,
                                       std::string& error);
// The zstd frame of a placement (StoredBases, BASE, RBAS)
SAIGA_ENGINE_API std::shared_ptr<const std::vector<uint8_t>> compressStoredBase(const ChunkPlacement& placement);
// A frame: decompressed (at most kMaxStoredBaseBytes) and decoded
SAIGA_ENGINE_API bool decompressStoredBase(const uint8_t* data, size_t size, const ChunkId& chunk, ChunkPlacement& out,
                                           std::string& error);
// The uncompressed form of a frame (ChunkSnapshot); false with the error
SAIGA_ENGINE_API bool storedBaseRaw(const uint8_t* data, size_t size, std::vector<uint8_t>& out, std::string& error);

}  // namespace Engine
}  // namespace Saiga
