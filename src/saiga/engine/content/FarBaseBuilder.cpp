/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/engine/content/FarBaseBuilder.h"

#include "saiga/core/util/assert.h"
#include "saiga/engine/content/FarSummary.h"
#include "saiga/engine/content/GenerationPipeline.h"
#include "saiga/engine/content/StoredBases.h"
#include "saiga/engine/content/gen/FarGeneration.h"
#include "saiga/engine/core/Hash.h"

#include <algorithm>

namespace Saiga
{
namespace Engine
{
uint64_t FarBaseBuilder::key(const SpaceGeneration& space, const RegionId& node, const std::vector<VersionRun>& runs,
                             uint64_t farHash, const FarRetiredBases* retired)
{
    Hasher h(fnv1a64("saiga.far.base.v1"));
    auto u16 = [&](uint16_t v) { h.addU8(uint8_t(v & 0xFF)).addU8(uint8_t(v >> 8)); };
    h.addString(space.generatorName);
    u16(space.pinned);
    h.addU64(space.planHash);
    u16(node.space);
    h.addU8(node.level).addI32(node.x).addI32(node.z);
    h.addU32(uint32_t(runs.size()));
    for (const VersionRun& r : runs)
    {
        u16(r.version);
        h.addU32(r.length);
    }
    h.addU64(farHash);
    // The local stored bases of retired chunks this build cannot generate and without a received base: their bands
    // come only from those bases (CodeRabbit round 3: a base built before a client's chunk snapshot brought one kept
    // the empty band under the same key)
    bool uncallable = false;
    for (const VersionRun& r : runs)
        uncallable = uncallable || (space.retirement.retired(r.version) && !space.retirement.callable(r.version));
    if (uncallable && space.storedBases)
    {
        const FarNodeChunks n = farNodeChunks(node, space.settings.sizeChunks);
        int32_t index         = 0;
        for (const VersionRun& r : runs)
            for (uint32_t i = 0; i < r.length; ++i, ++index)
            {
                if (!space.retirement.retired(r.version) || space.retirement.callable(r.version)) continue;
                if (retired && retired->count(index)) continue;
                ChunkId c;
                c.space = node.space;
                c.x     = n.x0 + index % n.nx;
                c.z     = n.z0 + index / n.nx;
                h.addI32(index).addU8(space.storedBases->hasVersion(c, r.version) ? 1 : 0);
            }
    }
    if (retired && !retired->empty())
    {
        h.addU32(uint32_t(retired->size()));
        for (const auto& [index, instances] : *retired)
        {
            h.addI32(index).addU32(uint32_t(instances.size()));
            for (const TierOneInstance& t : instances) h.addU32(t.key.generatorSlot).addU32(t.key.counter);
        }
    }
    return h.value();
}

bool FarBaseBuilder::parentUsable(const FarBase& parent, const RegionId& node, const std::vector<uint16_t>& versions,
                                  int32_t sizeChunks)
{
    if (parent.node.space != node.space || parent.node.level != node.level + 1 || parent.node.x != node.x >> 1 ||
        parent.node.z != node.z >> 1)
        return false;
    const FarNodeChunks n = farNodeChunks(node, sizeChunks);
    if (int32_t(versions.size()) != n.count()) return false;
    for (int32_t k = 0; k < n.count(); ++k)
    {
        const int32_t cx = n.x0 + k % n.nx, cz = n.z0 + k / n.nx;
        const int32_t px = cx - parent.chunkX0, pz = cz - parent.chunkZ0;
        if (px < 0 || pz < 0 || px >= parent.chunksX || pz >= parent.chunksZ) return false;
        if (parent.versions[size_t(pz * parent.chunksX + px)] != versions[size_t(k)]) return false;
    }
    return true;
}

int32_t FarBaseBuilder::blocksX(const RegionId& node, int32_t sizeChunks)
{
    return (farNodeChunks(node, sizeChunks).nx + 3) / 4;
}

int32_t FarBaseBuilder::blocksZ(const RegionId& node, int32_t sizeChunks)
{
    return (farNodeChunks(node, sizeChunks).nz + 3) / 4;
}

FarBaseBuilder::Block FarBaseBuilder::buildBlock(const SpaceGeneration& space, const RegionId& node,
                                                 const std::vector<uint16_t>& versions, const FarBase* parent,
                                                 int32_t bx, int32_t bz, const FarRetiredBases* retired)
{
    const FarNodeChunks n = farNodeChunks(node, space.settings.sizeChunks);
    SAIGA_ASSERT(int32_t(versions.size()) == n.count(), "FarBaseBuilder: one version per chunk of the node");
    const ChunkInputs in = chunkInputsOf(space);
    const Generator& g   = *space.generator;
    const uint32_t slots = uint32_t(g.slots().size());
    const int32_t level  = node.level;
    Block out;
    for (int32_t lz = bz * 4; lz < std::min(n.nz, bz * 4 + 4); ++lz)
        for (int32_t lx = bx * 4; lx < std::min(n.nx, bx * 4 + 4); ++lx)
        {
            BlockChunk bc;
            bc.index = lz * n.nx + lx;
            ChunkId c;
            c.space          = node.space;
            c.x              = n.x0 + lx;
            c.z              = n.z0 + lz;
            const uint16_t v = versions[size_t(bc.index)];
            // The parent's instances of the chunk (counter < kept(L + 1) per slot)
            const TierOneInstance* pFirst = nullptr;
            const TierOneInstance* pLast  = nullptr;
            if (parent)
            {
                const int32_t pi = (c.z - parent->chunkZ0) * parent->chunksX + (c.x - parent->chunkX0);
                pFirst           = parent->instances.data() + parent->chunkFirst[size_t(pi)];
                pLast            = parent->instances.data() + parent->chunkFirst[size_t(pi) + 1];
            }
            // S27d (H16): a retired chunk's instances from its received far base or its stored base (never generated
            // when one exists)
            const std::vector<TierOneInstance>* stored = nullptr;
            ChunkPlacement storedPlacement;
            if (space.retirement.retired(v))
            {
                if (retired)
                    if (auto it = retired->find(bc.index); it != retired->end()) stored = &it->second;
                // (the plan checked as generatePlacement does; CodeRabbit round 3)
                if (!stored && storedPlacementOf(space, c, v, storedPlacement)) stored = &storedPlacement.instances;
            }
            for (uint32_t s = 0; s < slots; ++s)
            {
                const uint32_t lo = parent ? g.keptCount(v, s, level + 1) : 0;
                const uint32_t hi = g.keptCount(v, s, level);
                if (stored)
                {
                    // A stored or received base holds the chunk's whole prefix [0, hi): taken alone, not on top of the
                    // parent's (CodeRabbit: a parent without the chunk's base, e.g. omitted from a coarse snapshot,
                    // left out the counters below kept(L + 1))
                    for (const TierOneInstance& t : *stored)
                        if (t.key.generatorSlot == s && t.key.counter < hi) bc.instances.push_back(t);
                    continue;
                }
                if (parent)
                    for (const TierOneInstance* t = pFirst; t != pLast; ++t)
                        if (t->key.generatorSlot == s) bc.instances.push_back(*t);
                if (hi <= lo) continue;
                if (!space.retirement.callable(v))
                {
                    // A retired chunk without a far base on this peer (a client: the host leaves the far bases out
                    // beyond a snapshot's byte budget, HostRegionSubscriptions::farBasesOf): nothing at this level
                    // (S27 review: the band of a version this build cannot generate)
                }
                else
                    generateFarBand(in, c, v, s, lo, hi, bc.instances);
            }
            out.push_back(std::move(bc));
        }
    return out;
}

FarBase FarBaseBuilder::assemble(const SpaceGeneration& space, const RegionId& node,
                                 const std::vector<uint16_t>& versions, uint64_t key, std::vector<Block> blocks)
{
    const FarNodeChunks n = farNodeChunks(node, space.settings.sizeChunks);
    FarBase b;
    b.node     = node;
    b.chunkX0  = n.x0;
    b.chunkZ0  = n.z0;
    b.chunksX  = n.nx;
    b.chunksZ  = n.nz;
    b.versions = versions;
    b.key      = key;
    std::vector<std::vector<TierOneInstance>*> byChunk(size_t(n.count()), nullptr);
    size_t total = 0;
    for (Block& block : blocks)
        for (BlockChunk& c : block)
        {
            SAIGA_ASSERT(c.index >= 0 && c.index < n.count(), "FarBaseBuilder: a block chunk outside the node");
            byChunk[size_t(c.index)] = &c.instances;
            total += c.instances.size();
        }
    b.instances.reserve(total);
    b.chunkFirst.resize(size_t(n.count()) + 1, 0);
    for (int32_t k = 0; k < n.count(); ++k)
    {
        b.chunkFirst[size_t(k)] = uint32_t(b.instances.size());
        SAIGA_ASSERT(byChunk[size_t(k)], "FarBaseBuilder: a chunk of the node has no block");
        b.instances.insert(b.instances.end(), byChunk[size_t(k)]->begin(), byChunk[size_t(k)]->end());
    }
    b.chunkFirst[size_t(n.count())] = uint32_t(b.instances.size());
    return b;
}

FarBase FarBaseBuilder::build(const SpaceGeneration& space, const RegionId& node, const std::vector<VersionRun>& runs,
                              uint64_t farHash, const FarBase* parent, const FarRetiredBases* retired)
{
    const std::vector<uint16_t> versions = expandVersionRuns(runs);
    const int32_t size                   = space.settings.sizeChunks;
    if (parent && !parentUsable(*parent, node, versions, size)) parent = nullptr;
    std::vector<Block> blocks;
    for (int32_t bz = 0; bz < blocksZ(node, size); ++bz)
        for (int32_t bx = 0; bx < blocksX(node, size); ++bx)
            blocks.push_back(buildBlock(space, node, versions, parent, bx, bz, retired));
    return assemble(space, node, versions, key(space, node, runs, farHash, retired), std::move(blocks));
}

uint64_t FarBaseBuilder::contentHash(const FarBase& b)
{
    Hasher h(fnv1a64("saiga.far.content.v1"));
    h.addU32(b.node.space).addU8(b.node.level).addI32(b.node.x).addI32(b.node.z);
    h.addU32(uint32_t(b.chunkCount()));
    for (int32_t k = 0; k < b.chunkCount(); ++k)
    {
        h.addU32(b.versions[size_t(k)]).addU32(b.chunkFirst[size_t(k) + 1] - b.chunkFirst[size_t(k)]);
        for (uint32_t i = b.chunkFirst[size_t(k)]; i < b.chunkFirst[size_t(k) + 1]; ++i)
        {
            const TierOneInstance& t = b.instances[i];
            h.addU32(t.key.generatorSlot).addU32(t.key.counter).addU32(t.meshSlot).addI32(t.x).addI32(t.z).addI32(t.y);
            h.addU32(t.yaw).addU32(t.scale).addU32(t.flags);
        }
    }
    return h.value();
}

}  // namespace Engine
}  // namespace Saiga
