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
    }
    else
    {
        hit.kind = HitKind::Body;
        auto it  = impl->bodies.find(best.index);
        if (it != impl->bodies.end()) hit.entity = it->second.entity;
    }
    return true;
}

std::vector<Entity> PhysicsWorld::overlapSphere(SpaceId space, const Vec3& center, double radius) const
{
    impl->w.checkResourceAccess(SystemResource::Physics, false, "physics().overlapSphere");
    std::vector<Entity> out;
    const Impl::SpaceSystem* sys = impl->space(space);
    if (!sys || !center.allFinite() || !(radius > 0) || !std::isfinite(radius)) return out;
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
        auto it = impl->bodies.find(i);
        if (it != impl->bodies.end()) out.push_back(it->second.entity);
    }
    return out;
}

bool PhysicsWorld::collisionReady(SpaceId space, double x, double z) const
{
    impl->w.checkResourceAccess(SystemResource::Physics, false, "physics().collisionReady");
    (void)space;
    (void)x;
    (void)z;
    // Terrain colliders come with their residency part (implementation step 4); the floor plane is always there
    return true;
}

}  // namespace Engine
}  // namespace Saiga
