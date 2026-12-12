/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The piece test setup (docs/engine_design.md §12.5; S30): shared by test_engine_pieces, test_engine_piece_scenarios
// and test_engine_piece_render. pieceTestSetup() is a small flat world (FlatGenerator, no terrain): space 0 "flat"
// (open world, 16 x 16 chunks, fullRadius 300 m) and space 1 "cellar" (enclosed), with the test piece types of
// content_test_setup.h (test/block with BlockState and a box collider, test/slab with a box collider, test/torch with a
// point light), their meshes and collision assets. Not a generator file (not linted).

#pragma once

#include "saiga/engine/components/Player.h"
#include "saiga/engine/pieces/PieceStore.h"
#include "saiga/engine/pieces/PieceTypeList.h"
#include "saiga/engine/world/World.h"

#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "content_test_setup.h"

namespace PieceTest
{
using namespace Saiga;
using namespace Saiga::Engine;
using ContentTest::BlockState;
using ContentTest::TestPieceType;

constexpr PieceTypeId kBlock = PieceTypeId(TestPieceType::Block);
constexpr PieceTypeId kSlab  = PieceTypeId(TestPieceType::Slab);
constexpr PieceTypeId kTorch = PieceTypeId(TestPieceType::Torch);

inline std::vector<SpaceTemplate> pieceTestTemplates()
{
    SpaceTemplate flat;
    flat.name               = "flat";
    flat.sizeChunks         = 16;
    flat.fullRadius         = 300;
    flat.simulationRadius   = 128;
    SpaceTemplate cellar    = SpaceTemplate::enclosed("cellar", 2);
    cellar.fullRadius       = 300;
    cellar.simulationRadius = 128;
    return {flat, cellar};
}

inline WorldSetup pieceTestSetup()
{
    WorldSetup s;
    s.seed                  = 7;
    s.profiling             = false;
    s.config.spaceTemplates = pieceTestTemplates();
    s.renderAssets          = ContentTest::contentTestAssets;
    s.pieceTypes            = ContentTest::registerContentTestPieceTypes;
    s.collisionAssets       = ContentTest::contentTestCollisionAssets;
    return s;
}

// A yaw rotation in degrees
inline Quat yawDeg(double deg)
{
    const double a = deg * 3.14159265358979323846 / 360.0;
    return Quat(std::cos(a), 0, std::sin(a), 0);
}

// A player root (Transform at p, Player with characterId)
inline Entity addPlayer(World& w, const Vec3& p, uint64_t characterId = 1, SpaceId space = 0)
{
    const Entity e = w.createIn(space);
    w.get<Transform>(e).teleport(p, Quat::Identity());
    Player pl;
    pl.characterId = characterId;
    w.add<Player>(e, pl);
    return e;
}

// The count of pieces of a chunk (World::forEachPiece)
inline size_t pieceCount(const World& w, const ChunkId& chunk)
{
    size_t n = 0;
    w.forEachPiece(chunk, [&](const PieceView&) { n++; });
    return n;
}

inline ChunkId chunkAt(SpaceId space, int32_t x, int32_t z)
{
    ChunkId c;
    c.space = space;
    c.x     = x;
    c.z     = z;
    return c;
}

}  // namespace PieceTest
