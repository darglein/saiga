/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// FarBaseBuilder (docs/engine_design.md §10.4; S27a, H7 and H8 of docs/stages/S27_far_content.plan.md): builds the
// FarBase of a far node from the generation alone (pure, thread safe; pool jobs). Per chunk of the node at its version
// v and per slot: the parent's instances of the chunk (counter < kept(v, s, L + 1); when the parent's base is given and
// its version runs restricted to the node equal the node's) plus the band [kept(v, s, L + 1), kept(v, s, L)) from
// generateFarBand, else directly [0, kept(v, s, L)); merged by (slot, counter). Both paths give the same base (tested).
// A build is split into blocks of 4 x 4 chunks (one pool job each, the sub-sets of the far system) joined by assemble.

#pragma once

#include "saiga/engine/content/ChunkContent.h"
#include "saiga/export.h"

#include <cstdint>
#include <map>
#include <vector>

namespace Saiga
{
namespace Engine
{
struct SpaceGeneration;

// S27d (H16): the instances of retired chunks of a node by chunk index (in the node, row-major) as a streaming client
// received them in a RegionSnapshot (bit 2: at least the counters below keptCount(v, slot, L), in (slot, counter)
// order). A retired chunk without an entry takes the space's stored base, else (a callable version on the host, before
// its conversion) the generator
using FarRetiredBases = std::map<int32_t, std::vector<TierOneInstance>>;

class SAIGA_ENGINE_API FarBaseBuilder
{
   public:
    // The instances of one chunk of a block
    struct BlockChunk
    {
        int32_t index = 0;  // in the node
        std::vector<TierOneInstance> instances;
    };
    // The chunks of the node inside the 4 x 4 block (bx, bz) of the node's chunk range (block coordinates relative to
    // the node's first chunk)
    using Block = std::vector<BlockChunk>;

    // FNV-1a 64 seeded "saiga.far.base.v1" over the generator name, the pinned version, the plan hash, the node, the
    // version runs and the far hash (the far cache key); retired (non-empty): also the received bases' chunks and
    // instance keys (CodeRabbit: a base built before they arrived was served after, its retired chunks empty)
    static uint64_t key(const SpaceGeneration& space, const RegionId& node, const std::vector<VersionRun>& runs,
                        uint64_t farHash, const FarRetiredBases* retired = nullptr);
    // The parent's base can seed the node's (its versions restricted to the node equal the node's)
    static bool parentUsable(const FarBase& parent, const RegionId& node, const std::vector<uint16_t>& versions,
                             int32_t sizeChunks);
    // The number of 4 x 4 blocks per side of a node's chunk range
    static int32_t blocksX(const RegionId& node, int32_t sizeChunks);
    static int32_t blocksZ(const RegionId& node, int32_t sizeChunks);
    // One block's chunks (pool job): versions per chunk of the node, parent null for the direct path; retired: the
    // received instances of retired chunks (S27d; null: none)
    static Block buildBlock(const SpaceGeneration& space, const RegionId& node, const std::vector<uint16_t>& versions,
                            const FarBase* parent, int32_t bx, int32_t bz, const FarRetiredBases* retired = nullptr);
    // The base of the node from its blocks (any order)
    static FarBase assemble(const SpaceGeneration& space, const RegionId& node, const std::vector<uint16_t>& versions,
                            uint64_t key, std::vector<Block> blocks);
    // The whole build in the calling thread (tests, the hash file)
    static FarBase build(const SpaceGeneration& space, const RegionId& node, const std::vector<VersionRun>& runs,
                         uint64_t farHash, const FarBase* parent, const FarRetiredBases* retired = nullptr);
    // The hash of a base's content (the hash file's far block): the node, per chunk its version and its instances
    static uint64_t contentHash(const FarBase& base);
};

}  // namespace Engine
}  // namespace Saiga
