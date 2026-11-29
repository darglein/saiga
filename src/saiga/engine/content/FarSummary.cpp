/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/engine/content/FarSummary.h"

#include "saiga/core/math/TerrainSurface.h"
#include "saiga/engine/content/ChunkRecords.h"
#include "saiga/engine/content/GenerationPipeline.h"
#include "saiga/engine/terrain/TerrainEditStore.h"
#include "saiga/engine/world/World.h"

#include <algorithm>

namespace Saiga
{
namespace Engine
{
FarNodeChunks farNodeChunks(const RegionId& node, int32_t sizeChunks)
{
    FarNodeChunks c;
    const int64_t size = int64_t(1) << node.level;
    const int64_t x0 = int64_t(node.x) * size, z0 = int64_t(node.z) * size;
    const int64_t x1 = std::min<int64_t>(x0 + size, sizeChunks), z1 = std::min<int64_t>(z0 + size, sizeChunks);
    if (x0 < 0 || z0 < 0 || x1 <= x0 || z1 <= z0) return c;
    c.x0 = int32_t(x0);
    c.z0 = int32_t(z0);
    c.nx = int32_t(x1 - x0);
    c.nz = int32_t(z1 - z0);
    return c;
}

RegionId farNodeOf(const ChunkId& chunk, int level)
{
    RegionId r;
    r.space = chunk.space;
    r.level = uint8_t(level);
    r.x     = chunk.x >> level;
    r.z     = chunk.z >> level;
    return r;
}

int32_t farDeltaStep(int32_t baseSpacing, int level)
{
    return std::min<int32_t>(baseSpacing << level, 32);
}

const FarChunkState* FarSummary::find(int32_t index) const
{
    auto it = std::lower_bound(states.begin(), states.end(), index,
                               [](const FarChunkState& s, int32_t i) { return s.index < i; });
    return it != states.end() && it->index == index ? &*it : nullptr;
}

std::vector<VersionRun> farVersionRuns(const World& world, const RegionId& node)
{
    std::vector<VersionRun> runs;
    const FarNodeChunks n = farNodeChunks(node, world.spaceTemplate(node.space).sizeChunks);
    for (int32_t k = 0; k < n.count(); ++k)
    {
        ChunkId c;
        c.space          = node.space;
        c.x              = n.x0 + k % n.nx;
        c.z              = n.z0 + k / n.nx;
        const uint16_t v = world.effectivePlacementVersion(c);
        if (!runs.empty() && runs.back().version == v)
            runs.back().length++;
        else
            runs.push_back({v, 1});
    }
    return runs;
}

std::vector<uint16_t> expandVersionRuns(const std::vector<VersionRun>& runs)
{
    std::vector<uint16_t> out;
    for (const VersionRun& r : runs) out.insert(out.end(), r.length, r.version);
    return out;
}

FarSummary deriveFarSummary(const World& world, const RegionId& node)
{
    FarSummary s;
    s.node                        = node;
    const SpaceTemplate& t        = world.spaceTemplate(node.space);
    s.chunks                      = farNodeChunks(node, t.sizeChunks);
    s.runs                        = farVersionRuns(world, node);
    s.step                        = farDeltaStep(t.baseSpacing, node.level);
    s.samples                     = 256 / s.step + 1;
    const SpaceGeneration& g      = world.generation().space(node.space);
    const Generator& gen          = *g.generator;
    const uint16_t current        = g.current;
    const TerrainEditStore& edits = world.terrainEdits();
    const int64_t S               = 256 / t.baseSpacing;
    const int64_t stepSamples     = s.step / t.baseSpacing;
    for (int32_t k = 0; k < s.chunks.count(); ++k)
    {
        ChunkId c;
        c.space                = node.space;
        c.x                    = s.chunks.x0 + k % s.chunks.nx;
        c.z                    = s.chunks.z0 + k / s.chunks.nx;
        const ChunkRecord* r   = world.contentRecords().find(c);
        const bool deltas      = edits.hasDeltas(c);
        const uint16_t version = r ? r->placementVersion : current;
        if (!deltas && (!r || (r->placementVersion == current && r->tombstones.empty()))) continue;
        FarChunkState st;
        st.index   = k;
        st.version = version;
        if (r)
            for (const InstanceKey& key : r->tombstones)
                if (key.generatorSlot < 200 && key.counter < gen.keptCount(version, key.generatorSlot, node.level))
                    st.tombstones.push_back(key);
        if (deltas)
        {
            st.deltas.resize(size_t(s.samples) * size_t(s.samples));
            for (int32_t b = 0; b < s.samples; ++b)
                for (int32_t a = 0; a < s.samples; ++a)
                    st.deltas[size_t(b) * size_t(s.samples) + size_t(a)] =
                        edits.delta(node.space, int64_t(c.x) * S + a * stepSamples, int64_t(c.z) * S + b * stepSamples);
        }
        if (st.tombstones.empty() && st.deltas.empty() && version == current) continue;
        s.states.push_back(std::move(st));
    }
    return s;
}

int32_t farDeltaAt(const FarSummary& summary, const FarChunkState& state, int32_t x, int32_t z)
{
    if (state.deltas.empty()) return 0;
    const int64_t cell = int64_t(summary.step) * 256;
    int fracBits       = 8;
    while ((int64_t(1) << fracBits) < cell) fracBits++;
    const int64_t i  = std::min<int64_t>(x / cell, summary.samples - 2),
                  j  = std::min<int64_t>(z / cell, summary.samples - 2);
    const int64_t fx = x - i * cell, fz = z - j * cell;
    const int32_t M  = summary.samples;
    const auto& d    = state.deltas;
    const size_t i00 = size_t(j) * size_t(M) + size_t(i);
    // Deltas lie within twice the height limit; the surface rule takes heights within it. A delta beyond the limit
    // (CodeRabbit #97: it was clamped, a +16384 m edit moved an instance by +8192 m) is interpolated as two halves
    // within the limit; deltas within it keep the exact single rule. The caller clamps the final height
    const int32_t a = d[i00], b = d[i00 + 1], c = d[i00 + size_t(M)], e = d[i00 + size_t(M) + 1];
    auto inside = [](int32_t v) { return v >= -kTerrainHeightLimit && v <= kTerrainHeightLimit; };
    if (inside(a) && inside(b) && inside(c) && inside(e)) return terrainSurfaceUnits(a, b, c, e, fx, fz, fracBits);
    auto half         = [](int32_t v) { return v / 2; };
    auto rest         = [](int32_t v) { return v - v / 2; };
    const int64_t sum = int64_t(terrainSurfaceUnits(half(a), half(b), half(c), half(e), fx, fz, fracBits)) +
                        int64_t(terrainSurfaceUnits(rest(a), rest(b), rest(c), rest(e), fx, fz, fracBits));
    return int32_t(
        std::min<int64_t>(std::max<int64_t>(sum, -2 * int64_t(kTerrainHeightLimit)), 2 * int64_t(kTerrainHeightLimit)));
}

}  // namespace Engine
}  // namespace Saiga
