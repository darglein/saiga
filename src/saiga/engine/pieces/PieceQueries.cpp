/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The piece queries (docs/engine_design.md §12.5; S30 Q13): a piece's box is its type's halfExtents / boxOffset in
// its pose (an oriented box, double). piecesInBox: the pieces whose box overlaps an axis-aligned box; pieceNeighbours:
// the pieces whose box overlaps the piece's box grown by kPieceContactEpsilon. Both test with the separating axis
// theorem (closed: touching boxes overlap), scan the chunks the query box grown by kMaxPieceRadius overlaps (brute
// force) and return the keys sorted by (chunk, key). Const, deterministic (R-DET-1).

#include "saiga/engine/content/GenerationPipeline.h"
#include "saiga/engine/pieces/PieceTypeList.h"
#include "saiga/engine/world/World.h"

#include <algorithm>
#include <cmath>

namespace Saiga
{
namespace Engine
{
namespace
{
struct OrientedBox
{
    Vec3 centre  = Vec3::Zero();
    Vec3 axis[3] = {Vec3::Zero(), Vec3::Zero(), Vec3::Zero()};
    Vec3 half    = Vec3::Zero();
};

OrientedBox boxOf(const PieceView& v, const PieceTypeInfo& info, double grow)
{
    OrientedBox b;
    b.centre  = v.position + v.rotation * info.boxOffset;
    b.axis[0] = v.rotation * Vec3(1, 0, 0);
    b.axis[1] = v.rotation * Vec3(0, 1, 0);
    b.axis[2] = v.rotation * Vec3(0, 0, 1);
    b.half    = info.halfExtents + Vec3(grow, grow, grow);
    return b;
}

// True if the axis separates the boxes (their projections do not touch)
bool separates(const OrientedBox& a, const OrientedBox& b, const Vec3& d, const Vec3& axis)
{
    double ra = 0, rb = 0;
    for (int i = 0; i < 3; ++i)
    {
        ra += a.half(i) * std::abs(a.axis[i].dot(axis));
        rb += b.half(i) * std::abs(b.axis[i].dot(axis));
    }
    return std::abs(d.dot(axis)) > ra + rb;
}

// The 15 axes of two boxes: the faces of both and the cross products of their edges (skipping near-zero products:
// parallel edges, whose plane is covered by the face axes)
bool overlap(const OrientedBox& a, const OrientedBox& b)
{
    const Vec3 d = b.centre - a.centre;
    for (int i = 0; i < 3; ++i)
        if (separates(a, b, d, a.axis[i]) || separates(a, b, d, b.axis[i])) return false;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
        {
            const Vec3 axis = a.axis[i].cross(b.axis[j]);
            if (axis.squaredNorm() < 1e-12) continue;
            if (separates(a, b, d, axis)) return false;
        }
    return true;
}

// The chunks of a space that an axis-aligned box grown by kMaxPieceRadius overlaps, in ChunkId order
std::vector<ChunkId> chunksOf(const World& world, SpaceId space, const Vec3& min, const Vec3& max)
{
    std::vector<ChunkId> out;
    const int32_t size = world.spaceTemplate(space).sizeChunks;
    auto index = [&](double v) { return int64_t(std::min(std::max(std::floor(v / chunkSize), -1.0), double(size))); };
    const int64_t x0 = std::max<int64_t>(0, index(min.x() - kMaxPieceRadius));
    const int64_t x1 = std::min<int64_t>(size - 1, index(max.x() + kMaxPieceRadius));
    const int64_t z0 = std::max<int64_t>(0, index(min.z() - kMaxPieceRadius));
    const int64_t z1 = std::min<int64_t>(size - 1, index(max.z() + kMaxPieceRadius));
    for (int64_t x = x0; x <= x1; ++x)
        for (int64_t z = z0; z <= z1; ++z)
        {
            ChunkId c;
            c.space = space;
            c.x     = int32_t(x);
            c.z     = int32_t(z);
            out.push_back(c);
        }
    return out;
}

bool finite(const Vec3& v)
{
    return std::isfinite(v(0)) && std::isfinite(v(1)) && std::isfinite(v(2));
}
}  // namespace

std::vector<PieceKey> World::piecesInBox(SpaceId space, const Vec3& min, const Vec3& max) const
{
    exclusiveOnly("pieces");
    std::vector<PieceKey> out;
    if (space >= spaceCount() || !finite(min) || !finite(max) ||
        !(min.x() <= max.x() && min.y() <= max.y() && min.z() <= max.z()))
        return out;
    OrientedBox q;
    // Halved first: finite endpoints near DBL_MAX must not overflow to inf (inf * 0 = NaN accepted pieces; PR review)
    q.centre  = min * 0.5 + max * 0.5;
    q.axis[0] = Vec3(1, 0, 0);
    q.axis[1] = Vec3(0, 1, 0);
    q.axis[2] = Vec3(0, 0, 1);
    q.half    = max * 0.5 - min * 0.5;
    for (const ChunkId& c : chunksOf(*this, space, min, max))
        forEachPiece(c,
                     [&](const PieceView& v)
                     {
                         if (overlap(q, boxOf(v, pieceTypeList->find(v.type)->info, 0))) out.push_back(v.key);
                     });
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<PieceKey> World::pieceNeighbours(PieceKey key) const
{
    exclusiveOnly("pieces");
    std::vector<PieceKey> out;
    const std::optional<PieceView> self = pieceViewOf(key);
    if (!self) return out;
    const OrientedBox a = boxOf(*self, pieceTypeList->find(self->type)->info, kPieceContactEpsilon);
    // The axis-aligned bounds of the grown box
    Vec3 ext = Vec3::Zero();
    for (int i = 0; i < 3; ++i)
        for (int k = 0; k < 3; ++k) ext(k) += a.half(i) * std::abs(a.axis[i](k));
    for (const ChunkId& c : chunksOf(*this, key.chunk.space, a.centre - ext, a.centre + ext))
        forEachPiece(c,
                     [&](const PieceView& v)
                     {
                         if (v.key == key) return;
                         if (overlap(a, boxOf(v, pieceTypeList->find(v.type)->info, 0))) out.push_back(v.key);
                     });
    std::sort(out.begin(), out.end());
    return out;
}

}  // namespace Engine
}  // namespace Saiga
