/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// buildPhaseSchedule: the levels of a phase (S26c).

#include "saiga/engine/world/SystemSchedule.h"

namespace Saiga
{
namespace Engine
{
PhaseSchedule buildPhaseSchedule(const std::vector<SystemList::System>& systems, RunOn skip)
{
    PhaseSchedule s;
    for (size_t i = 0; i < systems.size(); ++i)
    {
        const SystemList::System& sys = systems[i];
        if (sys.runOn == skip) continue;
        if (!sys.access)
        {
            ScheduleLevel level;
            level.systems.push_back(uint32_t(i));
            level.exclusive = true;
            s.levels.push_back(std::move(level));
            continue;
        }
        bool join = !s.levels.empty() && !s.levels.back().exclusive;
        if (join)
            for (uint32_t j : s.levels.back().systems)
                if (systems[j].access->conflictsWith(*sys.access))
                {
                    join = false;
                    break;
                }
        if (!join) s.levels.emplace_back();
        s.levels.back().systems.push_back(uint32_t(i));
    }
    return s;
}

}  // namespace Engine
}  // namespace Saiga
