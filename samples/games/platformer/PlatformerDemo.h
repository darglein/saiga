/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "games/platformer/CharacterParameters.h"
#include "games/platformer/Level.h"

namespace Saiga
{
namespace Game
{
// What the demo runner sees of its hero: the feet position and whether it stands on walkable ground (S29a: from
// Transform and CharacterBody::ground)
struct RunnerView
{
    Vec3 position = Vec3::Zero();
    bool grounded = false;
};

/**
 * The demo runner of the platformer: runs towards the level's waypoints in order and jumps at ledges (when the ground
 * 0.6 m ahead is missing or lower than the next waypoint requires). Restarts at the first waypoint after a respawn.
 */
struct PlatformerDemo
{
    size_t next = 0;

    CharacterInput input(const RunnerView& character, const Level& level)
    {
        return input(character, level, level.waypoints);
    }
    // Towards the given waypoints (next indexes them) over the level's boxes (S21: a route segment of one space)
    CharacterInput input(const RunnerView& character, const Level& level, const std::vector<Vec3>& waypoints);
    bool reachedGoal(const RunnerView& character, const Level& level) const;
};

}  // namespace Game
}  // namespace Saiga
