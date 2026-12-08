/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The terrain collider of a chunk (S28 P11): one HeightFieldShape over the chunk's closed sample grid (borders shared
// with the neighbours), floats relative to the chunk's reference height (the minimum of its base heights: exact in
// float), scaled by the base spacing, the edit margin above and below. Built from the base plus a delta snapshot on the
// streaming pool or on the main thread. Physics sources only (P4).

#pragma once

#include "saiga/core/math/ChunkId.h"
#include "saiga/engine/physics/PhysicsConfig.h"
#include "saiga/engine/physics/internal/JoltIncludes.h"
#include "saiga/engine/terrain/TerrainEditStore.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace Saiga
{
namespace Engine
{
struct ChunkBase;

namespace PhysicsDetail
{
// The heights of a chunk's closed sample grid (row-major: z, then x), clamped base + delta, height units
struct ChunkHeights
{
    int32_t samples = 0;  // per side (256 / spacing + 1)
    int32_t spacing = 1;
    int32_t ref     = 0;  // the minimum of the base heights
    std::vector<int32_t> heights;
};

// From the base and a delta snapshot (TerrainEditStore::freeze of the same chunk); false without base heights
bool chunkHeights(const ChunkBase& base, const TerrainEditStore::FrozenTerrain& deltas, ChunkHeights& out);

// The height-field shape (null: Jolt refused it, error set); margin in metres (SpaceTemplate::terrainEditMargin)
JPH::Ref<JPH::HeightFieldShape> buildHeightField(const ChunkHeights& h, const PhysicsConfig& config, double margin,
                                                 std::string& error);

// The world position of a chunk's height-field body: (chunk origin x, ref, chunk origin z), exact in double
inline JPH::RVec3 heightFieldPosition(const ChunkId& chunk, int32_t ref)
{
    return JPH::RVec3(double(chunk.x) * chunkSize, double(ref) * kHeightUnit, double(chunk.z) * chunkSize);
}

}  // namespace PhysicsDetail
}  // namespace Engine
}  // namespace Saiga
