/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// transformSystem (phase 6): the Transform hierarchy and the list of changed transforms; the engine's system list.

#include "saiga/engine/world/TransformSystem.h"

#include "saiga/engine/components/CharacterBody.h"
#include "saiga/engine/components/CharacterIntent.h"
#include "saiga/engine/components/LocalTransform.h"
#include "saiga/engine/components/Parent.h"
#include "saiga/engine/components/Player.h"
#include "saiga/engine/components/PlayerInput.h"
#include "saiga/engine/gameplay/Systems.h"
#include "saiga/engine/net/Replication.h"
#include "saiga/engine/physics/Systems.h"
#include "saiga/engine/world/SpaceTransitionSystem.h"
#include "saiga/engine/world/SpatialGridSystem.h"
#include "saiga/engine/world/World.h"

#include <algorithm>
#include <utility>

namespace Saiga
{
namespace Engine
{
namespace
{
// Depth of a child: number of Parent links up to a root
int depthOf(World& w, Entity e)
{
    // add<Parent> rejects cycles, so a chain has fewer links than there are slots: the bound only guards a broken
    // registry (direct fills), it never cuts a valid chain
    const int max = int(w.registry().slotCount());
    int depth     = 0;
    while (const Parent* p = w.tryRead<Parent>(e))
    {
        depth++;
        SAIGA_ASSERT(depth < max, "Transform hierarchy: a Parent cycle");
        SAIGA_ASSERT(w.alive(p->entity), "Transform hierarchy: a Parent refers to a destroyed entity");
        if (depth >= max || !w.alive(p->entity)) break;
        e = p->entity;
    }
    return depth;
}

void rebuildHierarchy(World& w)
{
    std::vector<std::pair<int, Entity>> children;
    w.viewAll<const Parent>().each([&](Entity e, const Parent&) { children.push_back({0, e}); });
    for (auto& c : children) c.first = depthOf(w, c.second);
    // Parents before children; inside a depth by index (deterministic)
    std::sort(children.begin(), children.end(), [](const std::pair<int, Entity>& a, const std::pair<int, Entity>& b)
              { return a.first != b.first ? a.first < b.first : a.second.index < b.second.index; });
    w.hierarchyOrder.clear();
    for (auto& c : children) w.hierarchyOrder.push_back(c.second);
    w.hierarchyDirty = false;
}
}  // namespace

namespace
{
// The changed list: entities changed in this or the previous step, sorted by index
void buildChangedList(World& w)
{
    std::vector<uint32_t>& changed = w.changedTransformsForUpdate();
    changed.clear();
    // Only the blocks the change tracking marked (S26b): no per-entity work in an idle world
    w.registry().collectChangedRecently(changed);
}
}  // namespace

void ensureHierarchyOrder(World& w)
{
    if (w.hierarchyDirty) rebuildHierarchy(w);
}

bool updateChildren(World& w, bool teleportsOnly)
{
    if (w.hierarchyDirty) rebuildHierarchy(w);

    bool any = false;
    for (Entity child : w.hierarchyOrder)
    {
        const Entity parentEntity = w.read<Parent>(child).entity;
        const Transform& parent   = w.read<Transform>(parentEntity);
        Transform& t              = w.get<Transform>(child);
        // Every space writer keeps the hierarchy invariant (S21): nothing to repair here
        SAIGA_ASSERT(t.space() == parent.space(), "transform system: a child in another space than its parent");
        // A teleport of the parent in this step, or after the child's last update in the previous step (phase 8)
        const bool teleport = parent.wasTeleported() ||
                              std::binary_search(w.pendingChildTeleports.begin(), w.pendingChildTeleports.end(), child);
        // Teleports only: every child of a teleported parent is recomputed (a second teleport in the step reaches it)
        if (teleportsOnly && !teleport) continue;

        LocalTransform identity;
        const LocalTransform* local = w.tryRead<LocalTransform>(child);
        if (!local) local = &identity;
        const Vec3 position = parent.position() + parent.rotation() * parent.scale().cwiseProduct(local->position);
        const Quat rotation = parent.rotation() * local->rotation;
        const Vec3 scale    = parent.scale().cwiseProduct(local->scale);

        if (teleport)
            t.teleport(position, rotation);
        else
        {
            t.setPosition(position);
            t.setRotation(rotation);
        }
        t.setScale(scale);
        any = true;
    }
    return any;
}

void collectLateChildTeleports(World& w)
{
    // After phase 8: a child whose parent was teleported but whose pose does not match the parent's any more was not
    // updated after that teleport; it is teleported in the next phase 6
    w.pendingChildTeleports.clear();
    if (w.hierarchyDirty) rebuildHierarchy(w);
    for (Entity child : w.hierarchyOrder)
    {
        const Transform& parent = w.read<Transform>(w.read<Parent>(child).entity);
        if (!parent.wasTeleported()) continue;
        LocalTransform identity;
        const LocalTransform* local = w.tryRead<LocalTransform>(child);
        if (!local) local = &identity;
        const Vec3 position = parent.position() + parent.rotation() * parent.scale().cwiseProduct(local->position);
        if (w.read<Transform>(child).position() != position) w.pendingChildTeleports.push_back(child);
    }
    std::sort(w.pendingChildTeleports.begin(), w.pendingChildTeleports.end());
}

void propagateTeleportsBeforeExtract(World& w)
{
    // Teleports made in phase 7 (streaming) reach the children before extract reads them; the changed list is rebuilt
    // if a child was teleported
    if (updateChildren(w, true)) buildChangedList(w);
}

void transformSystem(World& w, double)
{
    updateChildren(w, false);
    w.pendingChildTeleports.clear();
    buildChangedList(w);
}

void registerEngineSystems(SystemList& systems)
{
    // S21: the transitions of the previous step's requests, after the received messages of phase 1
    systems.add(Phase::Input, "space_transition", spaceTransitionSystem, RunOn::Host);
    systems.add(Phase::Transform, "transform", transformSystem, RunOn::Both);
    systems.add(Phase::Events, "behaviour_events", behaviourEventSystem);
    systems.add(Phase::Behaviour, "behaviour", behaviourSystem);
    // S26c: declared (their file comments list the same access); concurrent with other declared systems of a level
    systems.add(Phase::Gameplay, "player_control", playerControlSystem, RunOn::Both,
                SystemAccess().view<const Player, const PlayerInput, CharacterIntent>());
    // chunkReady / spaceHasTerrain (Residency read), residency().statsForUpdate().moverHolds (Residency write)
    // S29a: it skips entities with CharacterBody (character_physics moves them)
    systems.add(Phase::Gameplay, "character_move", characterMoveSystem, RunOn::Both,
                SystemAccess()
                    .view<Transform, const CharacterIntent>()
                    .reads<CharacterBody>()
                    .reads(SystemResource::Terrain)
                    .reads(SystemResource::Residency)
                    .writes(SystemResource::Residency));
    // S16: the owners' states of client-owned roots (§13.3)
    systems.add(Phase::Physics, "owner_pose", ownerPoseSystem, RunOn::Host);
    // S28a (§11): the bodies, Jolt's update, the write-back and the contacts (both roles: a client consumes the log)
    systems.add(Phase::Physics, "physics", physicsSystem, RunOn::Both);
    // S29a (C3): the characters this peer owns, after Jolt's update (exclusive: it mutates Jolt)
    systems.add(Phase::Physics, "character_physics", characterPhysicsSystem, RunOn::Both);
    systems.add(Phase::Transform, "spatial_grid", spatialGridSystem, RunOn::Both);
    // After the hierarchy and the grid: the tick intervals use the positions of this step
    systems.add(Phase::Transform, "tick", tickSystem, RunOn::Both);
}

}  // namespace Engine
}  // namespace Saiga
