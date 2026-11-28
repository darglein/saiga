/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// FarSummary (docs/engine_design.md §10.4, §12.2; S27a, H7 and H10 of docs/stages/S27_far_content.plan.md): every
// overlay input of a far node, derived from the World's state (not saved: a pure function of the chunk records and the
// terrain edits, computed on demand in O(recorded and edited chunks of the node)). The version runs (the effective
// placement version per chunk, run-length coded), per chunk that differs from {the current version, no tombstones, no
// deltas}: its version, the tombstones the node holds (counter < keptCount(v, slot, L)) and the terrain deltas at the
// node's level-L samples (step min(baseSpacing * 2^L, 32) m, M = 256 / step + 1 per side; the exact level-0 samples
// at level 0). S27b sends it as the body of a RegionSnapshot (encodeFarSummary, the canonical encoding) with a revision
// per chunk (the host's revision of the chunk's last record or delta change, HostRegionSubscriptions); a streaming
// client builds its far nodes of levels >= 1 from the received summaries (ClientRegionSync).

#pragma once

#include "saiga/core/math/ChunkId.h"
#include "saiga/engine/content/ChunkContent.h"
#include "saiga/export.h"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace Saiga
{
namespace Engine
{
class World;

// The chunks of a far node clipped to a space of sizeChunks: [x0, x0 + nx) x [z0, z0 + nz) (nx or nz 0: none)
struct FarNodeChunks
{
    int32_t x0 = 0, z0 = 0, nx = 0, nz = 0;
    int32_t count() const { return nx * nz; }
    // The chunk index (row-major) of a chunk inside the node, -1 outside
    int32_t indexOf(int32_t cx, int32_t cz) const
    {
        if (cx < x0 || cz < z0 || cx >= x0 + nx || cz >= z0 + nz) return -1;
        return (cz - z0) * nx + (cx - x0);
    }
};
SAIGA_ENGINE_API FarNodeChunks farNodeChunks(const RegionId& node, int32_t sizeChunks);
// The node of a level containing a chunk
SAIGA_ENGINE_API RegionId farNodeOf(const ChunkId& chunk, int level);
// The step of a level's delta samples in metres: min(baseSpacing * 2^level, 32)
SAIGA_ENGINE_API int32_t farDeltaStep(int32_t baseSpacing, int level);

struct FarChunkState
{
    int32_t index    = 0;  // in the node (row-major)
    uint16_t version = 0;  // the effective placement version
    // S27b: the host's revision of the chunk (0: unchanged since the host's load; not derived locally)
    uint64_t revision = 0;
    // The tombstones the node holds (counter < keptCount(version, slot, level)), sorted
    std::vector<InstanceKey> tombstones;
    // The terrain deltas at the level's samples (M x M, row-major z then x; empty: none)
    std::vector<int32_t> deltas;
    // Equal content (the revision is not compared)
    bool sameContent(const FarChunkState& o) const
    {
        return index == o.index && version == o.version && tombstones == o.tombstones && deltas == o.deltas;
    }
    // Nothing differs from a chunk without a record or deltas (a partial snapshot's entry that removes the chunk)
    bool clean(uint16_t current) const { return version == current && tombstones.empty() && deltas.empty(); }
};

// S27d (H16): the far base of a retired chunk of a node (a RegionSnapshot's bit 2): its version and its instances with
// counter < keptCount(version, slot, level), in (slot, counter) order
struct FarChunkBase
{
    int32_t index    = 0;
    uint16_t version = 0;
    std::vector<TierOneInstance> instances;
};

struct SAIGA_ENGINE_API FarSummary
{
    RegionId node;
    FarNodeChunks chunks;
    std::vector<VersionRun> runs;
    int32_t step = 0, samples = 0;  // the delta step (metres) and M
    // The chunks that differ from {current version, no tombstones, no deltas}, by ascending index
    std::vector<FarChunkState> states;
    // S27d: the received far bases of the node's retired chunks by chunk index (a streaming client; immutable, sent
    // once per ticket with the full snapshot; null: none)
    std::shared_ptr<const std::map<int32_t, std::vector<TierOneInstance>>> farBases;
    // The state of a chunk (null: current version, nothing modified)
    const FarChunkState* find(int32_t index) const;
    // S27b: replaces (or inserts) a chunk's state, a clean one removes it (current: the space's current version)
    void set(FarChunkState state, uint16_t current);
};

// The version runs of a node (World::effectivePlacementVersion of its chunks in row-major order)
SAIGA_ENGINE_API std::vector<VersionRun> farVersionRuns(const World& world, const RegionId& node);
// The versions per chunk of the runs
SAIGA_ENGINE_API std::vector<uint16_t> expandVersionRuns(const std::vector<VersionRun>& runs);
SAIGA_ENGINE_API FarSummary deriveFarSummary(const World& world, const RegionId& node);
// S27b: the state of one chunk (index) of a node (clean when nothing differs; revision 0)
SAIGA_ENGINE_API FarChunkState deriveFarChunkState(const World& world, const RegionId& node, int32_t index);
// S27b: an empty summary of a node (no states; runs of the current version) and the runs of a summary's states
SAIGA_ENGINE_API FarSummary emptyFarSummary(const RegionId& node, int32_t sizeChunks, int32_t baseSpacing,
                                            uint16_t current);
SAIGA_ENGINE_API std::vector<VersionRun> farVersionRunsOf(const FarSummary& summary, uint16_t current);

// S27b: the canonical encoding of a summary's chunk entries (the body of a RegionSnapshot): count (varint); per entry
// (ascending index) the index (varint difference to the previous, the first absolute), revision (varint), version
// (u16), tombstone key count (varint), keys ascending as varint differences of slot << 24 | counter, and with deltas
// (any entry has some) the delta length (varint, 0: none) and the dense M x M deltas (TerrainDeltaCodec). Returns
// whether the delta fields are present
SAIGA_ENGINE_API bool encodeFarSummary(const std::vector<FarChunkState>& states, std::vector<uint8_t>& out);
// Untrusted input (samples: M of the node's level, from the space): false with the error. Bounds: at most 2^18
// entries, strictly ascending indices, at most kMaxChunkTombstones keys per chunk (strictly ascending, slot <= 255),
// M * M deltas, no bytes left over. The handler checks the rest against the world (indices, versions, slots, counters)
// S27d: with farBases (a RegionSnapshot's bit 2) the far bases follow the entries and are decoded into it
SAIGA_ENGINE_API bool decodeFarSummary(const uint8_t* data, size_t size, bool deltas, int32_t samples,
                                       std::vector<FarChunkState>& out, std::string& error,
                                       std::vector<FarChunkBase>* farBases = nullptr);
// S27d: the far bases after a summary's entries: chunk count (varint); per chunk (ascending index) the index (varint
// difference to the previous, the first absolute), version (u16) and the instances in the far cache payload's
// per-chunk form (StoredBaseCodec.h)
SAIGA_ENGINE_API void encodeFarBases(const std::vector<FarChunkBase>& bases, std::vector<uint8_t>& out);
// The interpolated delta Δ_L at a chunk-relative position (1/256 m) of a chunk's level-L delta grid (§12.2's
// triangulation in integers; 0 without deltas)
SAIGA_ENGINE_API int32_t farDeltaAt(const FarSummary& summary, const FarChunkState& state, int32_t x, int32_t z);

}  // namespace Engine
}  // namespace Saiga
