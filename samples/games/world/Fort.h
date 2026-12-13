/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "saiga/engine/physics/CollisionAssets.h"
#include "saiga/engine/pieces/PieceTypeList.h"
#include "saiga/engine/tools/ScenarioList.h"
#include "saiga/engine/world/World.h"

#include <functional>

namespace Saiga
{
namespace Game
{
/**
 * The fort of game_world (S30a, Q21 of docs/stages/S30_placed_pieces.plan.md; game policy, R-MECH-1): placed pieces
 * (tier 1p, no entities) of three types: world/wall (2 x 1.5 x 0.5 m blocks with a box collider and a WallState),
 * world/pillar (0.8 x 3 x 0.8 m, a box collider) and world/torch (a post with a warm flickering point light, no
 * collider). placeFort builds a square fort of 12 m (two rows of walls on the terrain, a 2 m gate in the front wall,
 * pillars at the corners with torches on top, two torches beside the gate). The torches burn day and night (their
 * light switch is the pieces' own; a game could switch them by the time of day). Pieces change at run time through the
 * MCP tools place_piece / remove_piece / set_piece_state.
 */
enum class FortPiece : uint16_t
{
    Wall   = 1,
    Pillar = 2,
    Torch  = 3,
};

// A wall block's state (game data; nothing in the engine reads it)
struct WallState
{
    static constexpr const char* name = "WallState";
    static constexpr uint32_t version = 1;
    int32_t health                    = 100;
    template <class V>
    void visit(V& v)
    {
        v("health", health);
    }
};

// WorldSetup::pieceTypes, the meshes (with renderAssets) and the collision assets of the piece types
void fortPieceTypes(Engine::PieceTypeList& list);
void fortRenderAssets(Engine::World& world);
void fortCollisionAssets(Engine::CollisionAssetList& list, const Engine::World& world);

// The fort centred at (x, z) of the space, its gate facing yaw (radians about +y: the direction from the fort towards
// its gate); the ground from ground(x, z). Host, between steps. Returns the pieces placed
int placeFort(Engine::World& world, SpaceId space, double x, double z, double yaw,
              const std::function<double(double, double)>& ground);
// The pieces placeFort places
int fortPieceCount();

// game_world's fort scenario (--scenarios): fort_is_built (every variant; S30b: the clients' pieces, sets and lights)
void fortScenarios(Engine::ScenarioList& list);

}  // namespace Game
}  // namespace Saiga
