/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "saiga/engine/world/SystemList.h"
#include "saiga/export.h"

#include <cstdint>
#include <vector>

namespace Saiga
{
namespace Engine
{
// One level of a phase's schedule (S26c, docs/engine_design.md §8.2): systems that run concurrently. An exclusive
// system is a level of its own.
struct ScheduleLevel
{
    std::vector<uint32_t> systems;  // indices into SystemList::systems(phase), ascending (registration order)
    bool exclusive = false;         // the one undeclared system of the level
};
struct PhaseSchedule
{
    std::vector<ScheduleLevel> levels;
};

/**
 * The levels of one phase for one role (systems with runOn == skip are left out, as in the step loop). Levels are runs
 * of consecutive systems (monotone in registration order, no hoisting): a declared system joins the current level if it
 * conflicts with none of its systems and the level is not exclusive, otherwise it opens a new level; an exclusive
 * system is a level of its own. So every conflicting pair keeps its order, and the routed calls replayed after each
 * level in registration order give exactly the serial sequence.
 */
SAIGA_ENGINE_API PhaseSchedule buildPhaseSchedule(const std::vector<SystemList::System>& systems, RunOn skip);

}  // namespace Engine
}  // namespace Saiga
