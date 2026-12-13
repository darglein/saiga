/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The compound cells of a chunk (S28 P14): the tier-1 instances of its placement (without tombstones, not Cosmetic, a
// mesh with a collision asset of the same name) and the static parts of the plan (a mesh with an asset), binned by the
// cell of their position (PhysicsConfig::cellsPerChunkSide per side); each non-empty cell one static body with a
// StaticCompoundShape (or MutableCompoundShape) of the sub-shapes. Poses from the integers (R-CONTENT-1: x, z in
// 1/256 m, y in height units, the TrigTable yaw, scale / 1024). Physics sources only (P4).

#pragma once

#include "saiga/core/math/ChunkId.h"
#include "saiga/engine/physics/internal/JoltIncludes.h"
#include "saiga/engine/pieces/PieceTypes.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <vector>

namespace Saiga
{
namespace Engine
{
struct ChunkPlacement;

namespace PhysicsDetail
{
// A slot's collision: per meshSlot the asset's shape (null: no asset), and its flags
struct SlotShapes
{
    bool cosmetic = false, reSnap = false;
    std::vector<JPH::RefConst<JPH::Shape>> meshes;
};

// What a chunk's cells are built from, copied on the main thread (pool jobs never read the World)
struct CellInputs
{
    ChunkId chunk;
    int cellsPerSide  = 8;
    bool mutableCells = false;
    int spacing       = 1;
    bool terrain      = false;  // ReSnapOnEdit instances follow the surface (a space with terrain)
    uint16_t version  = 0;      // the effective placement version
    std::vector<SlotShapes> slots;
    std::vector<InstanceKey> tombstones;  // sorted
    struct Static
    {
        JPH::RefConst<JPH::Shape> shape;
        int64_t x = 0, z = 0;  // 1/256 m, space coordinates
        int32_t y     = 0;     // height units
        uint16_t yaw  = 0;
        uint32_t part = 0;  // the index in the chunk's static list
    };
    std::vector<Static> statics;
    // S30 (Q12): the chunk's pieces with a collider (the effective set: stamped by counter, then placed by counter)
    struct Piece
    {
        JPH::RefConst<JPH::Shape> shape;
        Vec3 position = Vec3::Zero();  // relative to the chunk's origin
        Quat rotation = Quat::Identity();
        PieceKey key;
    };
    std::vector<Piece> pieces;
    bool any() const { return !statics.empty() || !slots.empty() || !pieces.empty(); }
};

struct CellBuild
{
    uint32_t index = 0;  // z * cellsPerSide + x
    JPH::RefConst<JPH::Shape> shape;
    std::vector<InstanceKey> keys;  // the tier-1 instances in it, sorted
    bool hasReSnap   = false;
    uint32_t members = 0;  // sub-shapes
    // S30: the pieces in it; a piece's sub-shape has the user data 1 + its index here (others 0)
    std::vector<PieceKey> pieceKeys;
};

// The cell of a chunk-relative position in 1/256 m (clamped into the chunk): the one binning rule of the cells' members
// (tier 1, static parts, pieces) and their rebuilds
inline uint32_t cellOf(int cellsPerSide, double x256, double z256)
{
    const int K  = cellsPerSide;
    const int cx = std::min(K - 1, std::max(0, int(std::floor(x256 * double(K) / 65536.0))));
    const int cz = std::min(K - 1, std::max(0, int(std::floor(z256 * double(K) / 65536.0))));
    return uint32_t(cz * K + cx);
}

// The cells of a chunk (only: build these cell indices; empty: all). sample(i, k): the space's terrain sample (the
// re-snapped instances)
void buildCells(const CellInputs& in, const ChunkPlacement* placement,
                const std::function<int32_t(int64_t, int64_t)>& sample, const std::vector<uint32_t>& only,
                std::vector<CellBuild>& out);

// The world position of a cell's body: its corner at y = 0
inline JPH::RVec3 cellPosition(const ChunkId& chunk, int cellsPerSide, uint32_t index)
{
    const double size = chunkSize / double(cellsPerSide);
    return JPH::RVec3(double(chunk.x) * chunkSize + double(index % uint32_t(cellsPerSide)) * size, 0,
                      double(chunk.z) * chunkSize + double(index / uint32_t(cellsPerSide)) * size);
}

}  // namespace PhysicsDetail
}  // namespace Engine
}  // namespace Saiga
