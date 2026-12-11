/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The engine's component registration list.

#include "saiga/engine/components/EngineComponents.h"

#include "saiga/engine/components/CharacterBody.h"
#include "saiga/engine/components/CharacterIntent.h"
#include "saiga/engine/components/Collider.h"
#include "saiga/engine/components/Health.h"
#include "saiga/engine/components/IslandState.h"
#include "saiga/engine/components/LightSource.h"
#include "saiga/engine/components/LocalTransform.h"
#include "saiga/engine/components/NetLocal.h"
#include "saiga/engine/components/Parent.h"
#include "saiga/engine/components/PendingTransition.h"
#include "saiga/engine/components/Persistent.h"
#include "saiga/engine/components/Player.h"
#include "saiga/engine/components/PlayerInput.h"
#include "saiga/engine/components/RenderInstance.h"
#include "saiga/engine/components/RenderPose.h"
#include "saiga/engine/components/RigidBody.h"
#include "saiga/engine/components/SpaceLink.h"
#include "saiga/engine/components/StreamingAnchor.h"
#include "saiga/engine/components/Weather.h"
#include "saiga/engine/components/WheeledVehicle.h"
#include "saiga/engine/components/WorldTime.h"
#include "saiga/engine/ecs/Registry.h"
#include "saiga/engine/gameplay/Behaviour.h"
#include "saiga/engine/net/NetOwner.h"
#include "saiga/engine/world/World.h"

namespace Saiga
{
namespace Engine
{
void registerEngineComponents(Registry& registry, const WorldSetup& setup)
{
    registry.registerComponent<Parent>(Replicate::Host);
    registry.registerComponent<LocalTransform>(Replicate::Host);
    // S10: the object is recreated from classId by the factory (spawn messages carry the class, S16)
    registry.registerComponent<Behaviour>(Replicate::Never);
    registry.registerComponent<Persistent>(Replicate::Host);
    registry.registerComponent<Player>(Replicate::Host);
    registry.registerComponent<Health>(Replicate::Host);
    registry.registerComponent<PlayerInput>(Replicate::OwnerAuthoritative);
    // Computed on each peer; a client default-constructs it from the spawn's presence list (§13.4)
    registry.registerComponent<CharacterIntent>(Replicate::Never);
    // S16: ownership, host-local entities, the interpolated render pose
    registry.registerComponent<NetOwner>(Replicate::Host);
    registry.registerComponent<NetLocal>(Replicate::Never);
    registry.registerComponent<RenderPose>(Replicate::Never, Saved::No);
    // S19b: what an entity renders, by mesh name (rarely changing: reliable, not in the snapshots)
    registry.registerComponent<RenderInstance>(Replicate::HostReliable);
    // S21: entrances (clients show prompts) and requested transitions (host-only state, saved)
    registry.registerComponent<SpaceLink>(Replicate::Host);
    // S24 (G13): replicated, so the owning client preloads its arrival's target, holds and hides its player
    registry.registerComponent<PendingTransition>(Replicate::Host);
    // S36: the time of day and the weather; world and space state only with the environment (D4), so plain worlds
    // keep their entities, hashes and saves
    if (setup.environment.enabled)
    {
        registry.registerGlobal<WorldTime>(Replicate::Host);
        registry.registerSpaceState<Weather>(Replicate::Host);
    }
    else
    {
        registry.registerComponent<WorldTime>(Replicate::Host);
        registry.registerComponent<Weather>(Replicate::Host);
    }
    // S36b: the local lights of entities (rarely changing: reliable, not in the snapshots; on/off toggles included)
    registry.registerComponent<LightSource>(Replicate::HostReliable);
    // S24: streaming centres without a Player; the reported island count (a global of streaming worlds only, so
    // worlds without streaming keep their entities)
    registry.registerComponent<StreamingAnchor>(Replicate::Never);
    if (setup.config.streaming)
        registry.registerGlobal<IslandState>(Replicate::Never);
    else
        registry.registerComponent<IslandState>(Replicate::Never);
    // S28a: the bodies (§11): the shape is replicated reliably (clients centre their collision sets on it, P12); the
    // motion state is the host's until S29 (clients create no bodies, P7)
    registry.registerComponent<Collider>(Replicate::HostReliable);
    registry.registerComponent<RigidBody>(Replicate::Never);
    registry.registerComponent<WheeledVehicle>(Replicate::Never);
    // S29a: characters (§11): settings and state of the owner's mover (the owner's game may change a setting per step)
    registry.registerComponent<CharacterBody>(Replicate::OwnerAuthoritative);
}

}  // namespace Engine
}  // namespace Saiga
