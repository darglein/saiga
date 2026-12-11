/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The collision sets of worlds without streaming (S28 P12): per space the chunks around the centre bodies (host: roots
// with a non-static RigidBody and, S29a, its characters; client: replicated roots with a Collider (incl. its own
// characters) and the own players) have their colliders:
// within PhysicsConfig::requiredMargin of a centre's bounds built synchronously at the start of phase 5 (ChunkId
// order), within prefetchRadius on the streaming pool (inline in synchronous mode), dropped beyond prefetchRadius +
// 64 m of every centre. Reads Transform, Collider, Parent, Player.

#include "saiga/engine/physics/internal/JoltIncludes.h"
#ifndef JPH_DOUBLE_PRECISION
#    error "the physics sources need JPH_DOUBLE_PRECISION"
#endif

#include "saiga/engine/components/Collider.h"
#include "saiga/engine/components/Parent.h"
#include "saiga/engine/components/Player.h"
#include "saiga/engine/core/StreamingPool.h"
#include "saiga/engine/physics/CollisionAssets.h"
#include "saiga/engine/physics/internal/PhysicsWorldImpl.h"
#include "saiga/engine/terrain/TerrainSystem.h"
#include "saiga/engine/world/World.h"

#include <algorithm>
#include <cmath>
#include <tuple>

namespace Saiga
{
namespace Engine
{
namespace PhysicsDetail
{
double colliderRadius(const Collider& c, const CollisionAssetList& assets)
{
    const Vec3& h = c.halfExtents;
    double r      = 1;
    switch (c.shape)
    {
        case ShapeType::Box:
            r = h.norm();
            break;
        case ShapeType::Sphere:
            r = h.x();
            break;
        case ShapeType::Capsule:
            r = h.x() + h.y();
            break;
        case ShapeType::Cylinder:
            r = std::sqrt(h.x() * h.x() + h.y() * h.y());
            break;
        case ShapeType::Mesh:
            if (const CollisionAssetList::Asset* a = assets.find(c.mesh))
            {
                r = 0;
                for (const CollisionPart& p : a->data.parts)
                {
                    const double cx = p.centre[0] * kHeightUnit, cy = p.centre[1] * kHeightUnit,
                                 cz = p.centre[2] * kHeightUnit;
                    // The part's own bound by its kind (CodeRabbit: a capsule is radius + half height, not the
                    // norm of its extents)
                    const double e0 = p.extents[0] * kHeightUnit, e1 = p.extents[1] * kHeightUnit,
                                 e2 = p.extents[2] * kHeightUnit;
                    double e        = 0;
                    switch (p.kind)
                    {
                        case CollisionPart::Kind::Sphere:
                            e = std::abs(e0);
                            break;
                        case CollisionPart::Kind::Capsule:
                            e = std::abs(e0) + std::abs(e1);
                            break;
                        case CollisionPart::Kind::Cylinder:
                            e = std::sqrt(e0 * e0 + e1 * e1);
                            break;
                        default:
                            e = std::sqrt(e0 * e0 + e1 * e1 + e2 * e2);
                            break;
                    }
                    for (const auto& v : p.vertices)
                        e = std::max(e, std::sqrt(double(v[0]) * v[0] + double(v[1]) * v[1] + double(v[2]) * v[2]) *
                                            kHeightUnit);
                    r = std::max(r, std::sqrt(cx * cx + cy * cy + cz * cz) + e);
                }
            }
            break;
        default:
            break;
    }
    if (!std::isfinite(r) || r <= 0) r = 1;
    return r + (c.offset.allFinite() ? c.offset.norm() : 0.0);
}
}  // namespace PhysicsDetail

using namespace PhysicsDetail;

void PhysicsWorld::Impl::updateCollisionSets()
{
    if (w.streaming()) return;
    // The centres, deduplicated by (space, chunk, radius in metres)
    std::set<std::tuple<SpaceId, int64_t, int64_t, int64_t>> centres;
    const Registry& reg = w.registry();
    auto addCentre      = [&](SpaceId s, const Vec3& p, double r)
    {
        if (!p.allFinite() || !(spaceHasTerrainColliders(s) || spaceHasCells(s))) return;
        // Positions to 1 m, the radius rounded up: conservative within a metre
        centres.insert({s, int64_t(std::floor(p.x())), int64_t(std::floor(p.z())), int64_t(std::ceil(r)) + 1});
    };
    if (w.isHost())
    {
        for (const auto& [index, b] : bodies)
        {
            if (b.child || b.type == MotionType::Static) continue;
            // The space the Transform is in now: a body that moved to another space is recreated there in this
            // step, its chunks are built first (CodeRabbit: the old space held it for its first step)
            const Transform& t = reg.read<Transform>(b.entity);
            addCentre(t.space(), t.position(), b.radius);
        }
        // S29a (C4b, C9): the characters this peer simulates
        for (const auto& [index, c] : characters)
        {
            const Transform& t = reg.read<Transform>(c.entity);
            addCentre(t.space(), t.position(), c.radius);
        }
    }
    else
    {
        // Clients (no bodies in S28): the replicated roots with a Collider and the own players
        const_cast<Registry&>(reg).view<const Collider>().each(
            [&](Entity e, const Collider& c)
            {
                if (reg.has<Parent>(e)) return;
                const Transform& t = reg.read<Transform>(e);
                addCentre(t.space(), t.position(), colliderRadius(c, w.collisionAssets()));
            });
        const_cast<Registry&>(reg).view<const Player>().each(
            [&](Entity e, const Player& p)
            {
                if (p.peer != w.localPeer()) return;
                const Entity root  = w.rootOf(e);
                const Transform& t = reg.read<Transform>(root);
                addCentre(t.space(), t.position(), 1);
            });
    }
    if (centres.empty() && setChunks.empty()) return;
    // Completed prefetches first
    if (w.terrain().poolCreated()) w.terrain().streamingPool().drain();
    std::set<ChunkId> required, prefetch, keep;
    std::vector<ChunkId> around;
    for (const auto& [s, x, z, r] : centres)
    {
        const double px = double(x) + 0.5, pz = double(z) + 0.5, rad = double(r);
        chunksAround(s, px, pz, rad + cfg.requiredMargin, around);
        for (const ChunkId& c : around)
            if (wantsColliders(c)) required.insert(c);
        chunksAround(s, px, pz, rad + cfg.prefetchRadius, around);
        for (const ChunkId& c : around)
            if (wantsColliders(c)) prefetch.insert(c);
        chunksAround(s, px, pz, rad + cfg.prefetchRadius + 64, around);
        keep.insert(around.begin(), around.end());
    }
    // Beyond the kept distance of every centre
    for (auto it = setChunks.begin(); it != setChunks.end();)
    {
        if (keep.count(*it))
        {
            ++it;
            continue;
        }
        dropChunk(*it);
        it = setChunks.erase(it);
    }
    // Required: built now, in ChunkId order
    for (const ChunkId& c : required)
    {
        if (!chunkColliders.count(c)) buildChunkNow(c);
        setChunks.insert(c);
    }
    // Prefetch: on the pool (inline in the World's synchronous mode: reproducible scenarios)
    const bool synchronous = w.streamingSettings().synchronous;
    for (const ChunkId& c : prefetch)
    {
        setChunks.insert(c);
        if (chunkColliders.count(c) || pendingChunks.count(c)) continue;
        if (synchronous)
            buildChunkNow(c);
        else
            requestChunk(c, 50000, nullptr);
    }
}

}  // namespace Engine
}  // namespace Saiga
