/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The generated content of a chunk (docs/engine_design.md §12.1; S23a), split by the version that keys it: ChunkBase
// (the pinned plan / terrain version: the level-0 heights), ChunkPlacement (the chunk's placement version: tier-1
// instances and the grass mask), and the plan-only stamp and static-part lists; S27a: the far base of a far node.
// Integer only (content code: the
// ContentLint test scans this header).

#pragma once

#include "saiga/core/math/ChunkId.h"
#include "saiga/engine/content/Generator.h"
#include "saiga/engine/content/gen/SectionHash.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace Saiga
{
namespace Engine
{
// Plan-version content: the level-0 heights at the template's base spacing (S20's layout: (256 / spacing + 1)^2
// samples, row-major z then x, sample (i, j) at the chunk origin + (i, j) * spacing m; open world only, null in an
// enclosed space)
struct ChunkBase
{
    ChunkId id;
    std::shared_ptr<const std::vector<int32_t>> heights;
    int32_t samplesPerSide = 0, baseSpacing = 0;
    uint64_t heightsHash = 0;
};

struct TierOneInstance
{
    InstanceKey key;  // {slot, counter}
    uint16_t meshSlot = 0;
    int32_t x = 0, z = 0;  // 1/256 m chunk relative
    int32_t y    = 0;      // height units, absolute
    uint16_t yaw = 0, scale = 1024;
    uint32_t flags = 0;
};

// Placement-version content: the tier-1 instances sorted by (slot, counter), the grass mask (cells inside an exclusion
// are 0) and every section hash with the total
struct ChunkPlacement
{
    ChunkId id;
    uint16_t pinnedVersion = 0, placementVersion = 0;
    std::vector<TierOneInstance> instances;
    GrassMask grass;
    ContentHashes hashes;
};

// A prefab entity to stamp (plan only): x, z in 1/256 m and y in height units (site.baseHeight + prefab y) in space
// coordinates; yaw = prefab yaw + quarterTurns * 16384
struct StampRecord
{
    uint32_t siteIndex = 0, siteKey = 0;
    uint32_t entity = 0;  // the prefab's entity index
    std::string prefab;
    uint16_t prefabVersion = 1;
    std::string className;
    int64_t x = 0, z = 0;
    int32_t y    = 0;
    uint16_t yaw = 0;
};

// A static part of a prefab (plan only), as StampRecord
struct StaticPart
{
    uint32_t siteIndex = 0, siteKey = 0;
    uint32_t part = 0;
    std::string mesh;
    int64_t x = 0, z = 0;
    int32_t y    = 0;
    uint16_t yaw = 0;
};

// A stamped piece of a prefab (plan only; S30 Q9), as StaticPart: the piece type by name, x, z in 1/256 m and y in
// height units (site.baseHeight + prefab y) in space coordinates; yaw = prefab yaw + quarterTurns * 16384. Its counter
// (the key 254 / counter) is its index in the chunk's list
struct StampedPiece
{
    uint32_t siteIndex = 0, siteKey = 0;
    uint32_t piece = 0;  // the prefab's piece index
    std::string type;
    int64_t x = 0, z = 0;
    int32_t y    = 0;
    uint16_t yaw = 0;
};

// ---- far content (S27a, docs/engine_design.md §10.4)

// A run of chunks of a far node at one effective placement version (the node's chunks inside the space in row-major
// order: z, then x)
struct VersionRun
{
    uint16_t version = 0;
    uint32_t length  = 0;
    bool operator==(const VersionRun& o) const { return version == o.version && length == o.length; }
    bool operator!=(const VersionRun& o) const { return !(*this == o); }
};

// The cacheable base of a far node (H7): per chunk of the node inside the space (row-major) the tier-1 instances with
// counter < keptCount(v, slot, L) at the chunk's placement version v, in (slot, counter) order. A pure function of the
// generation (generator, pinned version, plan hash), the node, the version runs and the far hash (key)
struct FarBase
{
    RegionId node;
    // The node's chunks inside the space: [chunkX0, chunkX0 + chunksX) x [chunkZ0, chunkZ0 + chunksZ)
    int32_t chunkX0 = 0, chunkZ0 = 0, chunksX = 0, chunksZ = 0;
    // Per chunk (row-major): the placement version and the first instance (chunkFirst has chunks + 1 entries)
    std::vector<uint16_t> versions;
    std::vector<uint32_t> chunkFirst;
    std::vector<TierOneInstance> instances;
    uint64_t key = 0;

    int32_t chunkCount() const { return chunksX * chunksZ; }
    ChunkId chunk(int32_t index) const
    {
        ChunkId c;
        c.space = node.space;
        c.x     = chunkX0 + index % chunksX;
        c.z     = chunkZ0 + index / chunksX;
        return c;
    }
};

}  // namespace Engine
}  // namespace Saiga
