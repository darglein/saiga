/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The physics queries (S28 P16): Jolt's narrow phase with all-hit collectors, the results sorted so they do not depend
// on Jolt's broad-phase order. Const; allowed in declared systems with reads(SystemResource::Physics) (Jolt's locking
// interface: nothing mutates Jolt during a level).

#include "saiga/engine/physics/internal/JoltIncludes.h"
#ifndef JPH_DOUBLE_PRECISION
#    error "the physics sources need JPH_DOUBLE_PRECISION"
#endif

#include "saiga/engine/physics/internal/Convert.h"
#include "saiga/engine/physics/internal/PhysicsWorldImpl.h"
#include "saiga/engine/world/World.h"

#include <algorithm>
#include <cmath>
#include <tuple>

namespace Saiga
{
namespace Engine
{
using namespace PhysicsDetail;

namespace
{
// Sensors (CollisionLayer::Trigger) are not hit by queries
class NoSensors final : public JPH::BodyFilter
{
   public:
    bool ShouldCollideLocked(const JPH::Body& body) const override { return !body.IsSensor(); }
};
}  // namespace

bool PhysicsWorld::raycast(SpaceId space, const Vec3& from, const Vec3& to, RayHit& hit) const
{
    impl->w.checkResourceAccess(SystemResource::Physics, false, "physics().raycast");
    hit                          = RayHit();
    const Impl::SpaceSystem* sys = impl->space(space);
    if (!sys || !from.allFinite() || !to.allFinite()) return false;
    const Vec3 d     = to - from;
    const double len = d.norm();
    if (!(len > 0)) return false;
    JPH::RRayCast ray(toR(from), toF(d));
    JPH::RayCastSettings settings;
    JPH::AllHitCollisionCollector<JPH::CastRayCollector> collector;
    NoSensors filter;
    sys->system->GetNarrowPhaseQuery().CastRay(ray, settings, collector, {}, {}, filter);
    if (collector.mHits.empty()) return false;
    struct Candidate
    {
        float fraction;
        int kind;
        uint32_t index;
        uint32_t sub;
        size_t hit;
        uint64_t user;
    };
    std::vector<Candidate> list;
    const JPH::BodyLockInterface& locks = sys->system->GetBodyLockInterface();
    for (size_t i = 0; i < collector.mHits.size(); ++i)
    {
        const JPH::RayCastResult& r = collector.mHits[i];
        uint64_t user               = 0;
        {
            JPH::BodyLockRead lock(locks, r.mBodyID);
            if (!lock.Succeeded()) continue;
            user = lock.GetBody().GetUserData();
        }
        int kind       = int(HitKind::Body);
        uint32_t index = uint32_t(user & 0xffffffffu);
        if (user & kColliderTag)
        {
            if (index >= impl->colliderSlots.size()) continue;
            const ColliderKey& k = impl->colliderSlots[index];
            kind                 = int(k.kind);
        }
        list.push_back({r.mFraction, kind, index, r.mSubShapeID2.GetValue(), i, user});
    }
    if (list.empty()) return false;
    const Candidate& best = *std::min_element(
        list.begin(), list.end(), [](const Candidate& a, const Candidate& b)
        { return std::tie(a.fraction, a.kind, a.index, a.sub) < std::tie(b.fraction, b.kind, b.index, b.sub); });
    const JPH::RayCastResult& r = collector.mHits[best.hit];
    const JPH::RVec3 point      = ray.GetPointOnRay(r.mFraction);
    {
        JPH::BodyLockRead lock(locks, r.mBodyID);
        if (lock.Succeeded()) hit.normal = fromF(lock.GetBody().GetWorldSpaceSurfaceNormal(r.mSubShapeID2, point));
    }
    hit.point    = fromR(point);
    hit.distance = double(r.mFraction) * len;
    if (best.user & kColliderTag)
    {
        const ColliderKey& k = impl->colliderSlots[best.index];
        hit.kind             = k.kind;
        if (k.kind == HitKind::Terrain || k.kind == HitKind::Cell) hit.chunk = k.chunk();
        // S30 (Q12): a piece member of a cell: its sub-shape's user data is 1 + its index in the cell's piece keys. A
        // cell of one member is decided from the bookkeeping first: Jolt may collapse it to the member's own shape,
        // which can itself be a compound (a multi-part collision asset) whose user data is not ours (review S30a).
        if (k.kind == HitKind::Cell)
        {
            uint32_t user = 0;
            auto chunk    = impl->chunkColliders.find(hit.chunk);
            bool single   = false;
            if (chunk != impl->chunkColliders.end())
                for (const ChunkColliders::Cell& cell : chunk->second.cells)
                    if (cell.index == k.cell && cell.members == 1)
                    {
                        single = true;
                        if (cell.pieceKeys.size() == 1) user = 1;
                    }
            if (!single)
            {
                JPH::BodyLockRead lock(locks, r.mBodyID);
                if (lock.Succeeded())
                {
                    const JPH::Shape* shape = lock.GetBody().GetShape();
                    if (shape->GetType() == JPH::EShapeType::Compound)
                    {
                        const auto* compound = static_cast<const JPH::CompoundShape*>(shape);
                        JPH::SubShapeID remainder;
                        const uint32_t index = compound->GetSubShapeIndexFromID(r.mSubShapeID2, remainder);
                        user                 = compound->GetCompoundUserData(index);
                    }
                }
            }
            if (user > 0 && chunk != impl->chunkColliders.end())
                for (const ChunkColliders::Cell& cell : chunk->second.cells)
                    if (cell.index == k.cell && user <= cell.pieceKeys.size())
                    {
                        hit.piece    = cell.pieceKeys[user - 1];
                        hit.hasPiece = true;
                    }
        }
    }
    else
    {
        hit.kind   = HitKind::Body;
        hit.entity = impl->entityAt(best.index);
    }
    return true;
}

std::vector<Entity> PhysicsWorld::overlapSphere(SpaceId space, const Vec3& center, double radius) const
{
    impl->w.checkResourceAccess(SystemResource::Physics, false, "physics().overlapSphere");
    std::vector<Entity> out;
    const Impl::SpaceSystem* sys = impl->space(space);
    // Positive also as float (CodeRabbit: 1e-100 became 0.0f and Jolt's SphereShape asserted)
    if (!sys || !center.allFinite() || !(radius > 0) || !std::isfinite(float(radius)) || !(float(radius) > 0))
        return out;
    JPH::SphereShape sphere{float(radius)};
    sphere.SetEmbedded();
    JPH::CollideShapeSettings settings;
    JPH::AllHitCollisionCollector<JPH::CollideShapeCollector> collector;
    NoSensors filter;
    sys->system->GetNarrowPhaseQuery().CollideShape(&sphere, JPH::Vec3::sReplicate(1.0f),
                                                    JPH::RMat44::sTranslation(toR(center)), settings, toR(center),
                                                    collector, {}, {}, filter);
    const JPH::BodyLockInterface& locks = sys->system->GetBodyLockInterface();
    std::vector<uint32_t> indices;
    for (const JPH::CollideShapeResult& r : collector.mHits)
    {
        JPH::BodyLockRead lock(locks, r.mBodyID2);
        if (!lock.Succeeded()) continue;
        const uint64_t user = lock.GetBody().GetUserData();
        if (user & kColliderTag) continue;
        indices.push_back(uint32_t(user & 0xffffffffu));
    }
    std::sort(indices.begin(), indices.end());
    indices.erase(std::unique(indices.begin(), indices.end()), indices.end());
    for (uint32_t i : indices)
    {
        const Entity e = impl->entityAt(i);
        if (e.valid()) out.push_back(e);
    }
    return out;
}

}  // namespace Engine
}  // namespace Saiga
