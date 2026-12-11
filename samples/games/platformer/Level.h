/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "saiga/core/math/ChunkId.h"
#include "saiga/engine/physics/CollisionAssets.h"

#include "games/common/GameMath.h"

#include <vector>

namespace Saiga
{
namespace Game
{
struct LevelBox
{
    Vec3 min, max;
    Vec3 color;
};

// S29a: a ramp (a wedge) rising along +x from its low edge at x = base.x to its high edge at x = base.x + length
// (height height there), halfWidth to both sides of base.z; base.y is its bottom
struct LevelRamp
{
    Vec3 base;
    double length = 3, height = 1, halfWidth = 1;
    Vec3 color;
    // The six corners (low edge at the bottom, the high edge's bottom and top), each side: -z then +z
    std::vector<Vec3> corners() const;
};

/**
 * The platformer level of one space: axis aligned boxes (ground, platforms, walls) and ramps, a start and a goal; S29a:
 * also the collision geometry (a setup static per level, collision()). demoLevel() is the outdoor level of the tech
 * demo (space 0; S29a: with a staircase of four 0.2 m steps and a 30-degree ramp on the start island, off the demo
 * route); waypoints are the top centers of the platforms in order (used by the demo runner). cellarLevel() (S21) is the
 * enclosed cellar (space 1) around its site origin.
 */
struct Level
{
    std::vector<LevelBox> boxes;
    std::vector<LevelRamp> ramps;  // S29a
    Vec3 start = Vec3(0, 0, 0);
    Vec3 goal  = Vec3(0, 0, 0);
    std::vector<Vec3> waypoints;
    // Below this height the character respawns
    double killHeight = -12;

    // A platform with its top at top (center), half extents hx, hz and the given thickness
    void addPlatform(const Vec3& top, double hx, double hz, const Vec3& color, double thickness = 0.5);
    // Highest box top or ramp surface at (x, z) that is at most maxY (and in the box's xz range); -inf if there is none
    double supportHeight(double x, double z, double maxY) const;
    // S29a: the level as a collision asset (WorldSetup::collisionAssets): a box part per box on the 1/1024 m grid of
    // CollisionPart (at most 0.49 mm from the drawn boxes), a convex hull per ramp
    Engine::CollisionMeshData collision() const;

    static Level demoLevel();
    // The cellar (S21): a floor, low walls and two platforms around the site origin of the enclosed space
    // (SpaceTemplate::enclosedOrigin(4) = (640, 0, 640))
    static Level cellarLevel();
};

// A waypoint of the demo route (S21): a position in a space; a door is used (the interact action) when reached
struct DemoWaypoint
{
    SpaceId space = 0;
    Vec3 position = Vec3::Zero();
    bool door     = false;
    bool walk     = false;  // S29b: towards it at walking speed (the crate route's push)
};

// The doors of the demo (S21): the entrance on the start island (space 0) and the exit in the cellar (space 1)
struct CellarDoors
{
    static constexpr int32_t kCellarChunks = 4;
    static Vec3 origin();           // the cellar's site origin (640, 0, 640)
    static Vec3 entrance();         // on the start island
    static Vec3 entranceArrival();  // next to the entrance (back from the cellar)
    static Vec3 cellarArrival();    // in the cellar
    static Vec3 exit();             // in the cellar
};

// S29b: the pushable crates of the start island (dynamic bodies, spawnCrates): three 0.8 m crates in a row left of the
// demo route (x = 0), the first one in the crate route's way
struct DemoCrates
{
    static constexpr double kHalf = 0.4;  // m
    static constexpr double kMass = 20;   // kg
    // Wood on the island's grass: 0.39 combined (Jolt's geometric mean with the level's 0.5), so a client's push (one
    // clamped impulse per step, maxStrength 100 N) overcomes the friction (76 N)
    static constexpr double kFriction = 0.3;
    static std::vector<Vec3> centres();
};

// The routes of the demo runner: 0 the outdoor level's waypoints (space 0), 1 through the cellar and to the goal, 2
// (S29b) through the first crate (pushed about 1.5 m towards -z), then aside and the outdoor level
std::vector<DemoWaypoint> outdoorRoute(const Level& outdoor);
std::vector<DemoWaypoint> cellarRoute(const Level& outdoor);
std::vector<DemoWaypoint> crateRoute(const Level& outdoor);

}  // namespace Game
}  // namespace Saiga
