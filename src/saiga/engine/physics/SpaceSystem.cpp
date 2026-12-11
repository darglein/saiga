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

#include "saiga/engine/components/CharacterBody.h"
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

// Which object layers collide: world colliders and static bodies (NonMoving) with everything that moves except the
// inner bodies of simulated characters (their mover handles the world); sensors (Trigger) with moving bodies and every
// character body; inner bodies (CharacterInner, S29a C6) only with moving bodies and sensors
bool layersCollide(JPH::ObjectLayer a, JPH::ObjectLayer b)
{
    auto one = [](JPH::ObjectLayer x, JPH::ObjectLayer y)
    {
        switch (x)
        {
            case Layer::NonMoving:
                return y == Layer::Moving || y == Layer::Character || y == Layer::CharacterPassThrough;
            case Layer::Moving:
                return true;
            case Layer::Character:
            case Layer::CharacterPassThrough:
                return y != Layer::CharacterInner;
            case Layer::Trigger:
                return y == Layer::Moving || y == Layer::Character || y == Layer::CharacterPassThrough ||
                       y == Layer::CharacterInner;
            case Layer::CharacterInner:
                return y == Layer::Moving || y == Layer::Trigger;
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
        if (bp == BroadPhase::NonMoving)
            return layer == Layer::Moving || layer == Layer::Character || layer == Layer::CharacterPassThrough;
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

JPH::ObjectLayer objectLayerOf(CollisionLayer layer, MotionType type, bool forcedKinematic,
                               const CharacterBody* character)
{
    if (layer == CollisionLayer::Trigger) return Layer::Trigger;
    if (character) return character->collideWithCharacters ? Layer::Character : Layer::CharacterPassThrough;
    return (type == MotionType::Static && !forcedKinematic) ? Layer::NonMoving : Layer::Moving;
}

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
