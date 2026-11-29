/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/engine/content/FarSummary.h"

#include "saiga/core/math/TerrainSurface.h"
#include "saiga/engine/content/ChunkRecords.h"
#include "saiga/engine/content/GenerationPipeline.h"
#include "saiga/engine/content/StoredBaseCodec.h"
#include "saiga/engine/net/Varint.h"
#include "saiga/engine/net/WireFormat.h"
#include "saiga/engine/terrain/TerrainDeltaCodec.h"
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

FarSummary emptyFarSummary(const RegionId& node, int32_t sizeChunks, int32_t baseSpacing, uint16_t current)
{
    FarSummary s;
    s.node    = node;
    s.chunks  = farNodeChunks(node, sizeChunks);
    s.step    = farDeltaStep(baseSpacing, node.level);
    s.samples = 256 / s.step + 1;
    if (s.chunks.count() > 0) s.runs.push_back({current, uint32_t(s.chunks.count())});
    return s;
}

std::vector<VersionRun> farVersionRunsOf(const FarSummary& summary, uint16_t current)
{
    std::vector<VersionRun> runs;
    size_t next = 0;
    for (int32_t k = 0; k < summary.chunks.count(); ++k)
    {
        uint16_t v = current;
        if (next < summary.states.size() && summary.states[next].index == k) v = summary.states[next++].version;
        if (!runs.empty() && runs.back().version == v)
            runs.back().length++;
        else
            runs.push_back({v, 1});
    }
    return runs;
}

void FarSummary::set(FarChunkState state, uint16_t current)
{
    auto it          = std::lower_bound(states.begin(), states.end(), state.index,
                                        [](const FarChunkState& s, int32_t i) { return s.index < i; });
    const bool found = it != states.end() && it->index == state.index;
    if (state.clean(current))
    {
        if (found) states.erase(it);
    }
    else if (found)
        *it = std::move(state);
    else
        states.insert(it, std::move(state));
}

FarChunkState deriveFarChunkState(const World& world, const RegionId& node, int32_t k)
{
    const SpaceTemplate& t        = world.spaceTemplate(node.space);
    const FarNodeChunks chunks    = farNodeChunks(node, t.sizeChunks);
    const int32_t step            = farDeltaStep(t.baseSpacing, node.level);
    const int32_t samples         = 256 / step + 1;
    const SpaceGeneration& g      = world.generation().space(node.space);
    const TerrainEditStore& edits = world.terrainEdits();
    const int64_t S               = 256 / t.baseSpacing;
    const int64_t stepSamples     = step / t.baseSpacing;
    ChunkId c;
    c.space              = node.space;
    c.x                  = chunks.x0 + k % chunks.nx;
    c.z                  = chunks.z0 + k / chunks.nx;
    const ChunkRecord* r = world.contentRecords().find(c);
    FarChunkState st;
    st.index   = k;
    st.version = r ? r->placementVersion : g.current;
    if (r)
        for (const InstanceKey& key : r->tombstones)
            if (key.generatorSlot < 200 &&
                key.counter < g.generator->keptCount(st.version, key.generatorSlot, node.level))
                st.tombstones.push_back(key);
    if (edits.hasDeltas(c))
    {
        st.deltas.resize(size_t(samples) * size_t(samples));
        for (int32_t b = 0; b < samples; ++b)
            for (int32_t a = 0; a < samples; ++a)
                st.deltas[size_t(b) * size_t(samples) + size_t(a)] =
                    edits.delta(node.space, int64_t(c.x) * S + a * stepSamples, int64_t(c.z) * S + b * stepSamples);
    }
    return st;
}

FarSummary deriveFarSummary(const World& world, const RegionId& node)
{
    const SpaceTemplate& t        = world.spaceTemplate(node.space);
    const SpaceGeneration& g      = world.generation().space(node.space);
    FarSummary s                  = emptyFarSummary(node, t.sizeChunks, t.baseSpacing, g.current);
    s.runs                        = farVersionRuns(world, node);
    const TerrainEditStore& edits = world.terrainEdits();
    for (int32_t k = 0; k < s.chunks.count(); ++k)
    {
        ChunkId c;
        c.space              = node.space;
        c.x                  = s.chunks.x0 + k % s.chunks.nx;
        c.z                  = s.chunks.z0 + k / s.chunks.nx;
        const ChunkRecord* r = world.contentRecords().find(c);
        if (!edits.hasDeltas(c) && (!r || (r->placementVersion == g.current && r->tombstones.empty()))) continue;
        FarChunkState st = deriveFarChunkState(world, node, k);
        if (st.clean(g.current)) continue;
        s.states.push_back(std::move(st));
    }
    return s;
}

namespace
{
uint64_t keyValue(const InstanceKey& k)
{
    return (uint64_t(k.generatorSlot) << 24) | uint64_t(k.counter);
}
}  // namespace

bool encodeFarSummary(const std::vector<FarChunkState>& states, std::vector<uint8_t>& out)
{
    bool deltas = false;
    for (const FarChunkState& s : states) deltas = deltas || !s.deltas.empty();
    writeVarint(out, states.size());
    int32_t previous = 0;
    std::vector<uint8_t> e;
    for (size_t i = 0; i < states.size(); ++i)
    {
        const FarChunkState& s = states[i];
        writeVarint(out, uint64_t(i == 0 ? s.index : s.index - previous));
        previous = s.index;
        writeVarint(out, s.revision);
        putU16(out, s.version);
        writeVarint(out, s.tombstones.size());
        uint64_t last = 0;
        for (size_t k = 0; k < s.tombstones.size(); ++k)
        {
            const uint64_t v = keyValue(s.tombstones[k]);
            writeVarint(out, k == 0 ? v : v - last);
            last = v;
        }
        if (!deltas) continue;
        e.clear();
        if (!s.deltas.empty()) TerrainDeltaCodec::encode(s.deltas.data(), s.deltas.size(), false, e);
        writeVarint(out, e.size());
        out.insert(out.end(), e.begin(), e.end());
    }
    return deltas;
}

void encodeFarBases(const std::vector<FarChunkBase>& bases, std::vector<uint8_t>& out)
{
    writeVarint(out, bases.size());
    int32_t previous = 0;
    for (size_t i = 0; i < bases.size(); ++i)
    {
        const FarChunkBase& b = bases[i];
        writeVarint(out, uint64_t(i == 0 ? b.index : b.index - previous));
        previous = b.index;
        putU16(out, b.version);
        encodeChunkInstances(b.instances.data(), b.instances.data() + b.instances.size(), out);
    }
}

bool decodeFarSummary(const uint8_t* data, size_t size, bool deltas, int32_t samples, std::vector<FarChunkState>& out,
                      std::string& error, std::vector<FarChunkBase>* farBases)
{
    out.clear();
    WireReader r(data, size);
    const uint64_t count = r.varint();
    if (!r.ok) return (error = "far summary: truncated", false);
    // An entry takes at least 4 bytes (index, revision, version, key count)
    if (count > (uint64_t(1) << 18) || count * 4 > r.remaining())
        return (error = "far summary: the entry count does not fit", false);
    if (samples < 2 || samples > 257) return (error = "far summary: M not in 2..257", false);
    out.resize(size_t(count));
    int64_t previous = -1;
    for (size_t i = 0; i < out.size(); ++i)
    {
        FarChunkState& s    = out[i];
        const uint64_t d    = r.varint();
        s.revision          = r.varint();
        s.version           = r.u16();
        const uint64_t keys = r.varint();
        if (!r.ok) return (error = "far summary: a truncated entry", false);
        if ((i > 0 && d == 0) || d > (uint64_t(1) << 18) || previous + int64_t(d) >= (int64_t(1) << 18))
            return (error = "far summary: the chunk indices are not strictly ascending", false);
        previous = i == 0 ? int64_t(d) : previous + int64_t(d);
        s.index  = int32_t(previous);
        if (keys > kMaxChunkTombstones || keys > r.remaining())
            return (error = "far summary: more keys than fit (at most 2^20)", false);
        s.tombstones.resize(size_t(keys));
        uint64_t last = 0;
        for (size_t k = 0; k < s.tombstones.size(); ++k)
        {
            const uint64_t v = r.varint();
            if (!r.ok) return (error = "far summary: a truncated key", false);
            if (k > 0 && v == 0) return (error = "far summary: the keys are not strictly ascending", false);
            const uint64_t key = k == 0 ? v : last + v;
            if (key < last || key >= (uint64_t(256) << 24)) return (error = "far summary: a key above slot 255", false);
            s.tombstones[k].generatorSlot = uint32_t(key >> 24);
            s.tombstones[k].counter       = uint32_t(key & 0xFFFFFF);
            last                          = key;
        }
        if (!deltas) continue;
        const uint64_t len = r.varint();
        const uint8_t* e   = r.bytes(len);
        if (!r.ok) return (error = "far summary: truncated deltas", false);
        if (len == 0) continue;
        s.deltas.resize(size_t(samples) * size_t(samples));
        std::string codecError;
        if (!TerrainDeltaCodec::decode(e, size_t(len), false, s.deltas.size(), s.deltas.data(), &codecError))
            return (error = "far summary: " + codecError, false);
    }
    if (farBases)
    {
        // S27d: the far bases of the retired chunks
        farBases->clear();
        const uint64_t n = r.varint();
        // A far base takes at least 4 bytes (index, version, count)
        if (!r.ok || n > (uint64_t(1) << 18) || n * 4 > r.remaining())
            return (error = "far summary: the far base count does not fit", false);
        farBases->resize(size_t(n));
        int64_t last = -1;
        for (size_t i = 0; i < farBases->size(); ++i)
        {
            FarChunkBase& b  = (*farBases)[i];
            const uint64_t d = r.varint();
            b.version        = r.u16();
            if (!r.ok) return (error = "far summary: a truncated far base", false);
            if ((i > 0 && d == 0) || d > (uint64_t(1) << 18) || last + int64_t(d) >= (int64_t(1) << 18))
                return (error = "far summary: the far bases' chunk indices are not strictly ascending", false);
            last    = i == 0 ? int64_t(d) : last + int64_t(d);
            b.index = int32_t(last);
            std::string e;
            if (!decodeChunkInstances(r, r.remaining(), b.instances, e)) return (error = "far summary: " + e, false);
            for (size_t k = 1; k < b.instances.size(); ++k)
                if (!(b.instances[k - 1].key < b.instances[k].key))
                    return (error = "far summary: a far base's instances are not in (slot, counter) order", false);
        }
    }
    if (!r.atEnd()) return (error = "far summary: bytes left over", false);
    return true;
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
