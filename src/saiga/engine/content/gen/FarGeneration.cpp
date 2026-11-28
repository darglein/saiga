/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/engine/content/gen/FarGeneration.h"

#include "saiga/core/math/TerrainSurface.h"
#include "saiga/core/util/assert.h"

#include <string>

namespace Saiga
{
namespace Engine
{
bool evaluateCandidate(const ChunkInputs& in, const ChunkId& chunk, uint16_t version, uint32_t slot, uint32_t counter,
                       const ChunkBase* base, TierOneInstance& out)
{
    const Generator& g = *in.generator;
    SAIGA_ASSERT(version >= in.callableFrom, "a candidate of a placement version this build no longer generates");
    Candidate c;
    if (!g.candidate(version, *in.plan, chunk, slot, counter, c)) return false;
    if (c.x < 0 || c.z < 0 || c.x >= 65536 || c.z >= 65536)
        SAIGA_EXIT_ERROR(std::string("generator '") + g.name() + "': candidate " + std::to_string(counter) +
                         " of slot " + std::to_string(slot) + " lies outside its chunk");
    const int64_t ox = int64_t(chunk.x) * 256 * kPosUnitsPerMetre, oz = int64_t(chunk.z) * 256 * kPosUnitsPerMetre;
    if (excluded(*in.plan, in.space, *in.sites, ox + c.x, oz + c.z)) return false;
    TierOneInstance t;
    t.key.generatorSlot = slot;
    t.key.counter       = counter;
    t.meshSlot          = c.meshSlot;
    t.x                 = c.x;
    t.z                 = c.z;
    t.yaw               = c.yaw;
    t.scale             = c.scale;
    t.flags             = c.flags;
    // The surface rule of the base cell (as the chunk base: 1 m or 2 m spacing)
    const int32_t spacing = chunkSpacing(in);
    const int64_t cell    = int64_t(spacing) * kPosUnitsPerMetre;
    const int fracBits    = spacing == 1 ? 8 : 9;
    const int64_t i       = c.x / cell;
    const int64_t j       = c.z / cell;
    const int64_t fx      = c.x - i * cell;
    const int64_t fz      = c.z - j * cell;
    if (base && base->heights)
    {
        const int32_t n               = base->samplesPerSide;
        const std::vector<int32_t>& h = *base->heights;
        const uint32_t i00            = uint32_t(j * n + i);
        t.y = terrainSurfaceUnits(h[i00], h[i00 + 1], h[i00 + uint32_t(n)], h[i00 + uint32_t(n) + 1], fx, fz, fracBits);
    }
    else if (!base && in.openWorld)
    {
        // The base's samples at the cell corners (the composed height at integer metres)
        const int64_t x0 = int64_t(chunk.x) * 256 + i * spacing, z0 = int64_t(chunk.z) * 256 + j * spacing;
        auto h = [&](int64_t x, int64_t z)
        { return composedHeight(g, in.pinnedVersion, *in.plan, in.space, *in.sites, x, z); };
        t.y = terrainSurfaceUnits(h(x0, z0), h(x0 + spacing, z0), h(x0, z0 + spacing), h(x0 + spacing, z0 + spacing),
                                  fx, fz, fracBits);
    }
    out = t;
    return true;
}

void generateFarBand(const ChunkInputs& in, const ChunkId& chunk, uint16_t version, uint32_t slot, uint32_t begin,
                     uint32_t end, std::vector<TierOneInstance>& out)
{
    SAIGA_ASSERT(in.generator && in.plan && in.sites, "generateFarBand: incomplete inputs");
    SAIGA_ASSERT(chunk.space == in.space, "generateFarBand: the chunk is not in this space");
    const uint32_t n = in.generator->candidatesPerChunk(slot);
    if (end > n) end = n;
    for (uint32_t counter = begin; counter < end; ++counter)
    {
        TierOneInstance t;
        if (evaluateCandidate(in, chunk, version, slot, counter, nullptr, t)) out.push_back(t);
    }
}

}  // namespace Engine
}  // namespace Saiga
