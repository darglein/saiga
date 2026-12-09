/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "saiga/engine/ecs/ComponentMask.h"
#include "saiga/engine/ecs/Ids.h"

#include <cstdint>

#include <type_traits>

namespace Saiga
{
namespace Engine
{
// World services a system can declare besides components (docs/engine_design.md §8.2; S26c). Read access may overlap;
// write access conflicts with any other access to the same resource.
enum class SystemResource : uint8_t
{
    Random,       // world.random(): write (the one PCG32 stream; users keep their serial order)
    Terrain,      // terrainHeight / terrainSample / terrainEdits reads (read; edits are exclusive-only)
    SpatialGrid,  // queryRadius / forEachWithin (read; written only by spatial_grid, phase 6, exclusive)
    Outbox,       // world.send (write: appends to the step's outbox in serial order)
    Residency,    // chunkReady / spaceHasTerrain / const residency() (read); residency() incl. statsForUpdate() (write)
    Globals,      // global / readGlobal / spaceState / readSpaceState (read: the state-entity lookup; the component
                  // itself is declared as usual)
    Physics,      // S28a: World::physics() queries (read: raycast, overlapSphere, collisionReady; mutations of Jolt
                  // happen only in the exclusive physics system, at flushes and in phase 7)
    Count
};
static_assert(int(SystemResource::Count) <= 8, "the resources are one byte of bits");

// The name of a resource (messages, the Engine tab)
inline const char* resourceName(SystemResource r)
{
    switch (r)
    {
        case SystemResource::Random:
            return "Random";
        case SystemResource::Terrain:
            return "Terrain";
        case SystemResource::SpatialGrid:
            return "SpatialGrid";
        case SystemResource::Outbox:
            return "Outbox";
        case SystemResource::Residency:
            return "Residency";
        case SystemResource::Globals:
            return "Globals";
        case SystemResource::Physics:
            return "Physics";
        case SystemResource::Count:
            break;
    }
    return "?";
}

/**
 * What a declared system accesses (S26c, R-REG-2: types, no strings). A system registered with an access may run
 * concurrently with the other declared systems of its level (World's schedule); without one it is exclusive (alone,
 * everything allowed). The validation mode checks every view, get, read and resource call against it.
 *
 *   SystemAccess().view<Transform, const CharacterIntent>().reads(SystemResource::Terrain)
 */
class SystemAccess
{
   public:
    // The types of a view as written in world.view<...>() / ownedBy<...>(): `const C` reads C, `C` writes C
    template <class... C>
    SystemAccess& view()
    {
        (addViewType<C>(), ...);
        return *this;
    }
    // world.read / tryRead of components outside the system's views
    template <class... C>
    SystemAccess& reads()
    {
        (readMask.set(std::remove_cv_t<C>::id), ...);
        return *this;
    }
    // world.get / tryGet of components outside the system's views
    template <class... C>
    SystemAccess& writes()
    {
        (writeMask.set(std::remove_cv_t<C>::id), ...);
        return *this;
    }
    SystemAccess& reads(SystemResource r)
    {
        resourceReads = uint8_t(resourceReads | bit(r));
        return *this;
    }
    SystemAccess& writes(SystemResource r)
    {
        resourceWrites = uint8_t(resourceWrites | bit(r));
        return *this;
    }

    // A write of one overlaps a read or write of the other (components and resources)
    bool conflictsWith(const SystemAccess& o) const
    {
        ComponentMask mine = readMask, theirs = o.readMask;
        mine |= writeMask;
        theirs |= o.writeMask;
        if (writeMask.intersects(theirs) || o.writeMask.intersects(mine)) return true;
        const uint8_t myResources = uint8_t(resourceReads | resourceWrites);
        const uint8_t oResources  = uint8_t(o.resourceReads | o.resourceWrites);
        return (resourceWrites & oResources) != 0 || (o.resourceWrites & myResources) != 0;
    }
    bool allowsRead(ComponentId c) const { return readMask.test(c) || writeMask.test(c); }
    bool allowsWrite(ComponentId c) const { return writeMask.test(c); }
    bool allowsRead(SystemResource r) const { return ((resourceReads | resourceWrites) & bit(r)) != 0; }
    bool allowsWrite(SystemResource r) const { return (resourceWrites & bit(r)) != 0; }

    static uint8_t bit(SystemResource r) { return uint8_t(1u << unsigned(r)); }

    // By ComponentId
    ComponentMask readMask, writeMask;
    uint8_t resourceReads = 0, resourceWrites = 0;

   private:
    template <class Q>
    void addViewType()
    {
        if constexpr (std::is_const_v<Q>)
            readMask.set(std::remove_cv_t<Q>::id);
        else
            writeMask.set(Q::id);
    }
};

}  // namespace Engine
}  // namespace Saiga
