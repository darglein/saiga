/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The Jolt system of a space (S28 P6): the object and broad-phase layers and their filters.

#include "saiga/engine/physics/internal/JoltIncludes.h"
#ifndef JPH_DOUBLE_PRECISION
#    error "the physics sources need JPH_DOUBLE_PRECISION"
#endif

#include "saiga/engine/physics/internal/Convert.h"
#include "saiga/engine/physics/internal/SpaceSystem.h"

namespace Saiga
{
namespace Engine
{
namespace PhysicsDetail
{
namespace
{
namespace BroadPhase
{
constexpr JPH::BroadPhaseLayer NonMoving(0);
constexpr JPH::BroadPhaseLayer Moving(1);
constexpr JPH::uint Count = 2;
}  // namespace BroadPhase

class BroadPhaseLayers final : public JPH::BroadPhaseLayerInterface
{
   public:
    JPH::uint GetNumBroadPhaseLayers() const override { return BroadPhase::Count; }
    JPH::BroadPhaseLayer GetBroadPhaseLayer(JPH::ObjectLayer layer) const override
    {
        return layer == Layer::NonMoving ? BroadPhase::NonMoving : BroadPhase::Moving;
    }
#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
    const char* GetBroadPhaseLayerName(JPH::BroadPhaseLayer layer) const override
    {
        return layer == BroadPhase::NonMoving ? "NonMoving" : "Moving";
    }
#endif
};

// Which object layers collide: world colliders and static bodies (NonMoving) with everything that moves; sensors
// (Trigger) with moving bodies and characters only
bool layersCollide(JPH::ObjectLayer a, JPH::ObjectLayer b)
{
    auto one = [](JPH::ObjectLayer x, JPH::ObjectLayer y)
    {
        switch (x)
        {
            case Layer::NonMoving:
                return y == Layer::Moving || y == Layer::Character;
            case Layer::Moving:
                return true;
            case Layer::Character:
                return true;
            case Layer::Trigger:
                return y == Layer::Moving || y == Layer::Character;
            default:
                return false;
        }
    };
    return one(a, b) && one(b, a);
}

class ObjectVsBroadPhase final : public JPH::ObjectVsBroadPhaseLayerFilter
{
   public:
    bool ShouldCollide(JPH::ObjectLayer layer, JPH::BroadPhaseLayer bp) const override
    {
        if (bp == BroadPhase::NonMoving) return layer == Layer::Moving || layer == Layer::Character;
        return true;
    }
};

class ObjectPairs final : public JPH::ObjectLayerPairFilter
{
   public:
    bool ShouldCollide(JPH::ObjectLayer a, JPH::ObjectLayer b) const override { return layersCollide(a, b); }
};

const BroadPhaseLayers kBroadPhaseLayers;
const ObjectVsBroadPhase kObjectVsBroadPhase;
const ObjectPairs kObjectPairs;
}  // namespace

const JPH::BroadPhaseLayerInterface& broadPhaseLayers()
{
    return kBroadPhaseLayers;
}
const JPH::ObjectVsBroadPhaseLayerFilter& objectVsBroadPhaseFilter()
{
    return kObjectVsBroadPhase;
}
const JPH::ObjectLayerPairFilter& objectLayerPairFilter()
{
    return kObjectPairs;
}

std::unique_ptr<SpaceSystem> makeSpaceSystem(SpaceId space, const PhysicsConfig& config)
{
    initJoltProcess();
    auto s            = std::make_unique<SpaceSystem>();
    s->space          = space;
    s->contacts.space = space;
    s->system         = std::make_unique<JPH::PhysicsSystem>();
    s->system->Init(config.maxBodies, 0, config.maxBodyPairs, config.maxContactConstraints, kBroadPhaseLayers,
                    kObjectVsBroadPhase, kObjectPairs);
    s->system->SetGravity(toF(config.gravity));
    s->system->SetContactListener(&s->contacts);
    return s;
}

}  // namespace PhysicsDetail
}  // namespace Engine
}  // namespace Saiga
