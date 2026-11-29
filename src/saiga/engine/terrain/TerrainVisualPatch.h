/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// TerrainVisualPatch (docs/engine_design.md §12.2; S22): the terrain edits on the visual path, owned by TerrainSystem.
// The base data in the TerrainStore is never mutated (D3): a tile or the pyramid that reaches the sink is merged at the
// send point (a copy with clampTerrainHeight(base + delta) at the samples that coincide with allocated delta blocks and
// exact min / max; the shared base object when no chunk it covers has deltas), and the changed boxes of later edits are
// patched with mergedHeights (the base from the store's own data plus the deltas; no height source call). The edited
// grass masks (S22 step 9) are cached here too.
//
// S27b (H12): on a streaming client an optional FarDeltaSource adds the level-L deltas of the received region summaries
// for the samples of chunks without local state (interpolated at a finer grid with §12.2's integer triangulation,
// farDeltaAt; a sample of a chunk with local state keeps the local deltas: a subscribed chunk's own deltas win).

#pragma once

#include "saiga/core/math/ChunkId.h"
#include "saiga/engine/terrain/SampleRect.h"
#include "saiga/export.h"
#include "saiga/vulkan/scene/RenderSceneTypes.h"

#include <cstdint>
#include <map>
#include <vector>

namespace Saiga
{
namespace Engine
{
class TerrainEditStore;
struct FarSummary;
struct FarChunkState;

// S27b: the far deltas of a streaming client (ClientRegionSync)
class SAIGA_ENGINE_API FarDeltaSource
{
   public:
    virtual ~FarDeltaSource() = default;
    struct Chunk
    {
        ChunkId chunk;
        const FarSummary* summary  = nullptr;
        const FarChunkState* state = nullptr;  // with deltas
    };
    // The chunks in [x0, x1] x [z0, z1] of the space without local state whose summary has deltas (the finest received
    // summary of each), appended to out
    virtual void farChunks(SpaceId space, int64_t x0, int64_t z0, int64_t x1, int64_t z1,
                           std::vector<Chunk>& out) const = 0;
    // The chunk has local state (subscribed): its own deltas win
    virtual bool localChunk(const ChunkId& chunk) const = 0;
};

class SAIGA_ENGINE_API TerrainVisualPatch
{
   public:
    // A chunk with deltas lies in the chunk range [x0, x1] x [z0, z1] of the space
    static bool hasRecords(const TerrainEditStore& edits, SpaceId space, int64_t x0, int64_t z0, int64_t x1,
                           int64_t z1);
    // The merged copy of a tile of the given layout; false (out untouched) when no chunk it covers has deltas (far: the
    // far deltas of a streaming client, S27b)
    static bool mergeTile(const TerrainEditStore& edits, const RegionId& region, const Vulkan::TerrainLayout& layout,
                          const Vulkan::TerrainTileData& base, Vulkan::TerrainTileData& out,
                          const FarDeltaSource* far = nullptr);
    // The merged copy of the pyramid (32 m samples of the whole space); false when the space has no deltas
    static bool mergePyramid(const TerrainEditStore& edits, SpaceId space, const Vulkan::TerrainPyramidData& base,
                             Vulkan::TerrainPyramidData& out, const FarDeltaSource* far = nullptr);
    // w x h merged heights (row-major) of the samples (i0 + a * step, k0 + b * step): base holds the same samples
    // with the row stride baseStride; out = clampTerrainHeight(base + delta)
    static void mergedHeights(const TerrainEditStore& edits, SpaceId space, int64_t i0, int64_t k0, int64_t step, int w,
                              int h, const int32_t* base, size_t baseStride, int32_t* out,
                              const FarDeltaSource* far = nullptr);
    // S27b: the grid (i0 + a * step, k0 + b * step) touches a far chunk of the source
    static bool hasFar(const FarDeltaSource& far, const TerrainEditStore& edits, SpaceId space, int64_t i0, int64_t k0,
                       int64_t step, int w, int h);
    // S27b: writes clampTerrainHeight(base + Δ_L) for the samples of the grid (i0 + a * step, k0 + b * step) that lie
    // in a far chunk of the source and in no chunk with local state; false when the grid touches no far chunk
    static bool applyFar(const FarDeltaSource& far, const TerrainEditStore& edits, SpaceId space, int64_t i0,
                         int64_t k0, int64_t step, int w, int h, const int32_t* base, size_t baseStride, int32_t* out);

    // ---- the edited grass masks (E3, F1): computed from merged level-0 heights on the streaming pool, valid while
    // the chunk's terrain revision is the one they were computed for (TerrainSystem keeps them current)
    struct EditedMask
    {
        Vulkan::GrassMaskData mask;
        uint64_t revision = 0;
        // S23b: the placement version of a generator space's mask (0 for legacy spaces)
        uint16_t version = 0;
    };
    // The cached mask of a chunk whose revision is current, null otherwise
    const Vulkan::GrassMaskData* currentMask(const ChunkId& chunk, uint64_t revision) const
    {
        auto it = masks.find(chunk);
        return it != masks.end() && it->second.revision == revision ? &it->second.mask : nullptr;
    }
    std::map<ChunkId, EditedMask> masks;
};

}  // namespace Engine
}  // namespace Saiga
