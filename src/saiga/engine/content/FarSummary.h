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
// at level 0). S27b sends it as the body of a RegionSnapshot.

#pragma once

#include "saiga/core/math/ChunkId.h"
#include "saiga/engine/content/ChunkContent.h"
#include "saiga/export.h"

#include <cstdint>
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
    // The tombstones the node holds (counter < keptCount(version, slot, level)), sorted
    std::vector<InstanceKey> tombstones;
    // The terrain deltas at the level's samples (M x M, row-major z then x; empty: none)
    std::vector<int32_t> deltas;
};

struct SAIGA_ENGINE_API FarSummary
{
    RegionId node;
    FarNodeChunks chunks;
    std::vector<VersionRun> runs;
    int32_t step = 0, samples = 0;  // the delta step (metres) and M
    // The chunks that differ from {current version, no tombstones, no deltas}, by ascending index
    std::vector<FarChunkState> states;
    // The state of a chunk (null: current version, nothing modified)
    const FarChunkState* find(int32_t index) const;
};

// The version runs of a node (World::effectivePlacementVersion of its chunks in row-major order)
SAIGA_ENGINE_API std::vector<VersionRun> farVersionRuns(const World& world, const RegionId& node);
// The versions per chunk of the runs
SAIGA_ENGINE_API std::vector<uint16_t> expandVersionRuns(const std::vector<VersionRun>& runs);
SAIGA_ENGINE_API FarSummary deriveFarSummary(const World& world, const RegionId& node);
// The interpolated delta Δ_L at a chunk-relative position (1/256 m) of a chunk's level-L delta grid (§12.2's
// triangulation in integers; 0 without deltas)
SAIGA_ENGINE_API int32_t farDeltaAt(const FarSummary& summary, const FarChunkState& state, int32_t x, int32_t z);

}  // namespace Engine
}  // namespace Saiga
