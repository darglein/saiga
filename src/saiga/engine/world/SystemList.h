/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "saiga/engine/ecs/Ids.h"
#include "saiga/engine/world/Phase.h"
#include "saiga/engine/world/SystemAccess.h"
#include "saiga/export.h"

#include <array>
#include <optional>
#include <string>
#include <vector>

namespace Saiga
{
namespace Engine
{
class World;

// A system: a free function (R-SYS-1)
using SystemFn = void (*)(World& world, double dt);

/**
 * The systems of a world per phase (docs/engine_design.md §8.2). They run in registration order inside their phase;
 * the engine's list is registered first (registerEngineSystems), then the game's (WorldSetup::systems). Names are
 * unique. RunOn: before S16 the world is the host, so Host and Both systems run.
 *
 * S26c: a system registered with a SystemAccess is declared: it may run concurrently with the other declared systems
 * of its level (World::schedule) and is checked against its declaration (validation mode). Without one it is
 * exclusive: it runs alone with everything allowed (the default; any system that runs GameObject code, spawns or
 * creates entities, or uses World services that are not resources).
 */
class SAIGA_ENGINE_API SystemList
{
   public:
    struct System
    {
        Phase phase;
        std::string name;
        SystemFn fn;
        RunOn runOn;
        std::optional<SystemAccess> access;  // nullopt: exclusive (runs alone, everything allowed)
    };

    // An exclusive system
    void add(Phase phase, const char* name, SystemFn fn, RunOn runOn = RunOn::Host);
    // A declared system (S26c)
    void add(Phase phase, const char* name, SystemFn fn, RunOn runOn, const SystemAccess& access);

    const std::vector<System>& systems(Phase phase) const { return perPhase[size_t(phase)]; }
    size_t size() const;

   private:
    void addSystem(Phase phase, const char* name, SystemFn fn, RunOn runOn, std::optional<SystemAccess> access);
    std::array<std::vector<System>, size_t(kLastPhase) + 1> perPhase;
};

}  // namespace Engine
}  // namespace Saiga
