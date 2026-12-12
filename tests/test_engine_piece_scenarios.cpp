/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The piece scenarios (docs/engine_design.md §12.5, §17.2; S30): every variant (plain, repeat with varying threads,
// save/load with the directory round trip; S30b: host + client with delay 0 and 2 and asynchronous, the clients'
// pieces compared by compareChunks incl. the next counter). builds_a_wall (the §22 acceptance) on the flat piece setup
// with a test-only builder system; stamped_pieces_change on the content setup v4 (its test_piece_wall site);
// pieces_in_streaming_world on the streaming setup's flat space; enclosed_stamped_pieces (S30b, the network variants
// only) on a test-local setup whose enclosed authored space is a site of the test prefab test_piece_cellar.

#include "saiga/engine/content/ContentCache.h"
#include "saiga/engine/content/GenerationPipeline.h"
#include "saiga/engine/content/GeneratorList.h"
#include "saiga/engine/content/gen/AuthoredSpaceGenerator.h"
#include "saiga/engine/physics/PhysicsWorld.h"
#include "saiga/engine/pieces/PieceRenderSystem.h"
#include "saiga/engine/streaming/ChunkResidency.h"
#include "saiga/engine/sync/RecordingRenderSink.h"
#include "saiga/engine/tools/ScenarioList.h"
#include "saiga/engine/tools/ScenarioRunner.h"
#include "saiga/engine/tools/ScenarioWorld.h"
#include "saiga/engine/world/World.h"

#include "gtest/gtest.h"

#include <cmath>
#include <string>
#include <vector>

#include "character_test_setup.h"
#include "piece_test_setup.h"
#include "streaming_test_setup.h"

using namespace Saiga;
using namespace Saiga::Engine;
using namespace PieceTest;

namespace
{
enum class PieceScenarioComponent : uint8_t
{
    WallBuilder = kFirstGameComponent,
    Count
};

// The builder of builds_a_wall (host, saved): the wall's corner, the owner of its pieces, the pieces placed so far,
// the steps to the next action and the hits on the middle bottom block
struct WallBuilder
{
    static constexpr const char* name = "WallBuilder";
    static constexpr ComponentId id   = ComponentId(PieceScenarioComponent::WallBuilder);
    static constexpr uint32_t version = 1;
    Vec3 origin                       = Vec3::Zero();
    uint64_t owner                    = 0;
    int32_t placed                    = 0;
    int32_t wait                      = 0;
    int32_t hits                      = 0;
    template <class V>
    void visit(V& v)
    {
        v("origin", origin);
        v("owner", owner);
        v("placed", placed);
        v("wait", wait);
        v("hits", hits);
    }
};

// The wall: 4 x 3 blocks of 1 m (columns along z, rows up) with their faces at origin.x and origin.x + 1, then two
// torches on top; the pieces are the first ones of chunk (0, 0), so a piece's counter is its placement index
constexpr int kColumns = 4, kRows = 3, kWallPieces = kColumns * kRows + 2;
constexpr int kGapColumn = 1;  // the middle bottom block of the gap: counter 1

Vec3 wallPiecePosition(const WallBuilder& b, int i)
{
    if (i < kColumns * kRows) return b.origin + Vec3(0.5, double(i / kColumns), double(i % kColumns) + 0.5);
    return b.origin + Vec3(0.5, double(kRows), i == kColumns * kRows ? 0.5 : kColumns - 0.5);
}

PieceKey wallKey(int counter)
{
    PieceKey k;
    k.chunk             = chunkAt(0, 0, 0);
    k.key.generatorSlot = kPlacedPieceSlot;
    k.key.counter       = uint32_t(counter);
    return k;
}

// Host, phase 4 (exclusive: piece writes): one piece every 5 steps; 20 steps after the last one a hit of 50 on the
// middle bottom block every 10 steps; at health <= 0 the test's policy removes it and the blocks it carried (the
// pieces above it in its column, found with piecesInBox)
void wallBuilderSystem(World& w, double)
{
    w.view<WallBuilder>().each(
        [&](Entity, WallBuilder& b)
        {
            if (--b.wait > 0) return;
            if (b.placed < kWallPieces)
            {
                const PieceTypeId type = b.placed < kColumns * kRows ? kBlock : kTorch;
                w.placePiece(0, type, wallPiecePosition(b, b.placed), Quat::Identity(), b.owner);
                b.placed++;
                b.wait = b.placed == kWallPieces ? 20 : 5;
                return;
            }
            if (b.hits < 0) return;  // done
            const PieceKey target = wallKey(kGapColumn);
            BlockState s          = w.pieceState<BlockState>(target);
            s.health -= 50;
            b.hits++;
            b.wait = 10;
            if (s.health > 0)
            {
                w.setPieceState(target, s);
                return;
            }
            const Vec3 base = b.origin + Vec3(0, 0, double(kGapColumn));
            for (const PieceKey& k : w.piecesInBox(0, base + Vec3(0.25, 0.25, 0.25), base + Vec3(0.75, 10, 0.75)))
                w.removePiece(k);
            b.hits = -1;
        });
}

void registerComponents(Registry& r)
{
    r.registerComponent<WallBuilder>(Replicate::Never);
}
void registerSystems(SystemList& s)
{
    s.add(Phase::Gameplay, "wall_builder", wallBuilderSystem, RunOn::Host);
}

WorldSetup flatScenarioSetup()
{
    WorldSetup s = pieceTestSetup();
    s.components = registerComponents;
    s.systems    = registerSystems;
    return s;
}

std::shared_ptr<ContentCache> v4Cache()
{
    static const std::shared_ptr<ContentCache> cache = std::make_shared<ContentCache>();
    return cache;
}

WorldSetup streamingPieceSetup()
{
    WorldSetup s      = StreamingTest::streamingTestSetup(StreamingTest::sharedStreamingCache());
    s.pieceTypes      = ContentTest::registerContentTestPieceTypes;
    s.collisionAssets = ContentTest::contentTestCollisionAssets;
    return s;
}

// S30b: the flat piece setup whose enclosed space (1, "cellar", 2 x 2 chunks) is an authored site of test_piece_cellar
// (test_piece_wall's pieces without its terrain patch) at (384, 0, 384) (no terrain, no modifications: the client has
// its stamped pieces from the plan)
constexpr GeneratorId kPieceCellarGenerator = 2;
WorldSetup enclosedPieceSetup()
{
    WorldSetup s    = flatScenarioSetup();
    s.dataDirectory = std::string(SAIGA_PROJECT_SOURCE_DIR) + "/data/tests/engine";
    s.generators    = [](GeneratorList& l)
    { l.add(kPieceCellarGenerator, std::make_shared<AuthoredSpaceGenerator>("piece_cellar", "test_piece_cellar", 1)); };
    s.config.spaceTemplates[1].generator = kPieceCellarGenerator;
    return s;
}

WorldSetup scenarioSetup(const std::string& name)
{
    if (name == "enclosed_stamped_pieces") return enclosedPieceSetup();
    if (name == "stamped_pieces_change") return ContentTest::contentTestSetup(4, v4Cache());
    if (name == "pieces_in_streaming_world") return streamingPieceSetup();
    return flatScenarioSetup();
}

std::string str(double v)
{
    return std::to_string(v);
}

size_t pieceInstances(ScenarioWorld& w, const ChunkId& c)
{
    RegionId r;
    r.space                                     = c.space;
    r.x                                         = c.x;
    r.z                                         = c.z;
    const RecordingRenderSink::InstanceSet* set = w.renderSink().pieceSetAt(r);
    return set ? set->instances.size() : 0;
}

// A downward ray at (x, z) from y0: the hit's piece (invalid: none or not a piece)
PieceKey pieceBelow(World& w, SpaceId space, double x, double z, double y0, double* y = nullptr)
{
    RayHit hit;
    if (!w.physics().raycast(space, Vec3(x, y0, z), Vec3(x, y0 - 20, z), hit)) return PieceKey();
    if (y) *y = hit.point.y();
    return hit.hasPiece ? hit.piece : PieceKey();
}

// The pieces of a chunk drawn on a peer's recording sink (0: the host)
size_t drawnPieces(ScenarioWorld& w, const ChunkId& c, int peer)
{
    RegionId r;
    r.space                                     = c.space;
    r.x                                         = c.x;
    r.z                                         = c.z;
    const RecordingRenderSink::InstanceSet* set = w.renderSink(peer).pieceSetAt(r);
    return set ? set->instances.size() : 0;
}

void registerPieceScenarios(ScenarioList& list)
{
    // The §22 acceptance: a builder places a 4 x 3 wall one block every 5 steps and two torches on top, then breaks
    // the middle bottom block (two hits of 50; the test's policy removes the blocks it carried). A character walks
    // into the wall and is stopped, then walks through the gap
    list.add(
        "builds_a_wall",
        [](ScenarioWorld& w)
        {
            const Vec3 origin = Vec3(100, 0, 99 - kGapColumn);
            const double z    = origin.z() + kGapColumn + 0.5;
            // The host's player in every variant (delay 2 and the asynchronous variant do not move it)
            const Entity p = CharacterTest::spawnCharacterPlayer(w, Vec3(95, 0, z), uint8_t(0));
            WallBuilder b;
            b.origin       = origin;
            b.owner        = w.world().read<Player>(p).characterId;
            const Entity e = w.world().create();
            w.world().add<WallBuilder>(e, b);
            w.move(p, Vec3(1, 0, 0));
            int rest = 0, maxRest = 0;
            double last = 0;
            w.addStepListener(
                [&]()
                {
                    const double x = w.world().read<Transform>(p).position().x();
                    rest           = (x < origin.x() && std::abs(x - last) < 1e-3) ? rest + 1 : 0;
                    maxRest        = std::max(maxRest, rest);
                    last           = x;
                });
            // The wall stands (14 pieces; the step of the last one plus its wait of 20)
            w.step(kWallPieces * 5 + 5);
            World& world = w.world();
            w.check(world.piecesInBox(0, origin + Vec3(0, -1, -1), origin + Vec3(1, 10, 6)).size() == kWallPieces,
                    "the wall has " + std::to_string(kWallPieces) + " pieces");
            w.check(world.piecesInBox(0, origin + Vec3(0.2, 0.2, 0), origin + Vec3(0.8, 0.8, 4)).size() == kColumns,
                    "the bottom row has 4 blocks");
            // The middle block (row 1, column 1) touches its 8 surrounding blocks (faces and edges, Q13)
            w.check(world.pieceNeighbours(wallKey(kColumns + kGapColumn)).size() == 8,
                    "the middle block has 8 neighbours (" +
                        std::to_string(world.pieceNeighbours(wallKey(kColumns + kGapColumn)).size()) + ")");
            w.check(w.renderSink().lightListLights() == 2,
                    "two torch lights (" + std::to_string(w.renderSink().lightListLights()) + ")");
            w.check(pieceInstances(w, chunkAt(0, 0, 0)) == kWallPieces, "the piece set holds the wall");
            w.check(world.pieces().find(chunkAt(0, 0, 0))->placed[0].owner == b.owner, "the owner is the player's");
            const double stopped = world.read<Transform>(p).position().x();
            w.check(stopped < origin.x(), "the wall stopped the character (x " + str(stopped) + ")");
            // The hits; the gap
            w.stepUntil([&]() { return !w.world().piece(wallKey(kGapColumn)).has_value(); }, 60);
            w.check(!w.world().piece(wallKey(kGapColumn)), "the middle bottom block is removed");
            w.check(maxRest >= 10, "the character rested against the wall (" + std::to_string(maxRest) + " steps)");
            w.check(pieceInstances(w, chunkAt(0, 0, 0)) == kWallPieces - kRows, "the hole in the piece set");
            const bool through =
                w.stepUntil([&]() { return w.world().read<Transform>(p).position().x() > origin.x() + 1.5; }, 100);
            w.check(through, "the character walked through the gap (x " +
                                 str(w.world().read<Transform>(p).position().x()) + ")");
            // S30b: every client has the wall with its hole, draws it and lights its torches (compareChunks compares
            // the chunks after the final sync)
            for (int peer = 1; peer <= w.clientCount(); ++peer)
            {
                World& cw       = w.client(peer);
                const ChunkId c = chunkAt(0, 0, 0);
                auto inWall     = [&]()
                { return cw.piecesInBox(0, origin + Vec3(0, -1, -1), origin + Vec3(1, 10, 6)).size(); };
                const bool synced = w.stepUntil(
                    [&]()
                    {
                        return inWall() == size_t(kWallPieces - kRows) &&
                               drawnPieces(w, c, peer) == size_t(kWallPieces - kRows);
                    },
                    100);
                const std::string on = " on client " + std::to_string(peer);
                w.check(synced, "the wall with its hole" + on + " (" + std::to_string(inWall()) + " pieces, " +
                                    std::to_string(drawnPieces(w, c, peer)) + " drawn)");
                w.check(w.renderSink(peer).lightListLights() == 2,
                        "two torch lights" + on + " (" + std::to_string(w.renderSink(peer).lightListLights()) + ")");
            }
        });
    // The stamped pieces of test_piece_wall: one removed (its collider goes: the ray hits the block below), another's
    // state overridden; a player at the site keeps the chunk's colliders and render sets
    list.add("stamped_pieces_change",
             [](ScenarioWorld& w)
             {
                 ChunkId c;
                 Vec3 site = Vec3::Zero();
                 for (const Site& s : w.world().generation().space(0).plan->sites)
                     if (s.prefab == "test_piece_wall")
                     {
                         site = Vec3(double(s.x), 0, double(s.z));
                         c    = chunkAt(0, int32_t(s.x / 256), int32_t(s.z / 256));
                     }
                 const double y = w.world().terrainHeight(0, site.x(), site.z());
                 CharacterTest::spawnCharacterPlayer(w, site + Vec3(0, y, 4));
                 w.step(3);
                 PieceKey top;
                 top.chunk             = c;
                 top.key.generatorSlot = kStampedPieceSlot;
                 top.key.counter       = 3;  // the block on top of block 1 (the prefab's order)
                 PieceKey below        = top;
                 below.key.counter     = 1;
                 w.check(pieceBelow(w.world(), 0, site.x(), site.z(), y + 6) == top, "the ray hits the top block");
                 w.check(pieceInstances(w, c) == 5, "the piece set holds the five stamped pieces");
                 w.world().removePiece(top);
                 BlockState s;
                 s.health = 7;
                 w.world().setPieceState(below, s);
                 w.step(3);
                 w.check(pieceBelow(w.world(), 0, site.x(), site.z(), y + 6) == below,
                         "the removed block's collider is gone");
                 w.check(w.world().pieceState<BlockState>(below).health == 7, "the override holds");
                 w.check(pieceInstances(w, c) == 4, "the piece set lost the removed block");
                 // S30b: the clients follow (the removal and the override are live entries)
                 for (int peer = 1; peer <= w.clientCount(); ++peer)
                 {
                     World& cw         = w.client(peer);
                     const bool synced = w.stepUntil(
                         [&]()
                         {
                             return !cw.piece(top) && cw.pieceState<BlockState>(below).health == 7 &&
                                    drawnPieces(w, c, peer) == 4;
                         },
                         100);
                     w.check(synced, "the removal and the override on client " + std::to_string(peer));
                 }
             });
    // A wall in a chunk of the streaming world's flat space that the player leaves beyond the kept distance and enters
    // again: its colliders and render set are rebuilt with the pieces
    list.add("pieces_in_streaming_world",
             [](ScenarioWorld& w)
             {
                 const SpaceId flat = StreamingTest::spaceNamed(w.world(), "test_flat");
                 const Vec3 at      = Vec3(1000.5, 0, 1000.5);
                 const Entity p     = w.spawnPlayer(at + Vec3(0, 0, 5));
                 w.world().moveToSpace(p, flat, at + Vec3(0, 0, 5), Quat::Identity());
                 w.step(3);
                 for (int i = 0; i < 3; ++i)
                     w.world().placePiece(flat, kBlock, at + Vec3(0, double(i), 0), Quat::Identity(), 1);
                 const ChunkId c = w.world().chunkAt(flat, at.x(), at.z());
                 w.stepUntil([&]() { return w.world().chunkReady(flat, at.x(), at.z()); }, 60);
                 w.step(2);
                 double y = 0;
                 w.check(pieceBelow(w.world(), flat, at.x(), at.z(), 10, &y).valid(), "the wall collides");
                 w.check(pieceInstances(w, c) == 3, "the wall is drawn");
                 // Away (2 km) and back
                 w.world().moveToSpace(p, flat, at + Vec3(2000, 0, 2000), Quat::Identity());
                 w.stepUntil([&]() { return w.world().residency().state(c) == ChunkState::None; }, 120);
                 w.check(w.world().residency().state(c) == ChunkState::None, "the chunk left the residency");
                 w.check(pieceInstances(w, c) == 0, "the set went with the player");
                 w.world().moveToSpace(p, flat, at + Vec3(0, 0, 5), Quat::Identity());
                 w.stepUntil([&]() { return w.world().chunkReady(flat, at.x(), at.z()); }, 120);
                 w.step(2);
                 w.check(pieceBelow(w.world(), flat, at.x(), at.z(), 10, &y).valid(), "the wall collides again");
                 w.check(std::abs(y - 3) < 1e-3, "on its top (y " + str(y) + ")");
                 w.check(pieceInstances(w, c) == 3, "the wall is drawn again");
                 // S30b: the client re-subscribed the chunk; its snapshot carries the wall
                 for (int peer = 1; peer <= w.clientCount(); ++peer)
                 {
                     World& cw         = w.client(peer);
                     const bool synced = w.stepUntil(
                         [&]() { return cw.pieces().find(c) && cw.pieces().find(c)->placed.size() == 3; }, 100);
                     w.check(synced, "the wall's pieces on client " + std::to_string(peer));
                 }
             });
    // S30b (network variants only): the stamped pieces of an enclosed authored space exist, are drawn and collide on
    // the clients from the plan; no snapshot carries pieces (an enclosed space has no modifications)
    list.add("enclosed_stamped_pieces",
             [](ScenarioWorld& w)
             {
                 const SpaceId cellar = 1;
                 const Vec3 site      = Vec3(384, 0, 384);
                 const ChunkId c      = chunkAt(cellar, 1, 1);
                 // A character (the host builds the cells around characters; the client around its own players)
                 const Entity p = CharacterTest::spawnCharacterPlayer(w, site + Vec3(0, 0, 4));
                 w.world().moveToSpace(p, cellar, site + Vec3(0, 0, 4), Quat::Identity());
                 w.step(3);
                 w.check(pieceCount(w.world(), c) == 5, "the host has the five stamped pieces");
                 for (int peer = 0; peer <= w.clientCount(); ++peer)
                 {
                     World& pw = peer == 0 ? w.world() : w.client(peer);
                     const std::string on =
                         peer == 0 ? std::string(" on the host") : " on client " + std::to_string(peer);
                     PieceKey top;
                     top.chunk             = c;
                     top.key.generatorSlot = kStampedPieceSlot;
                     top.key.counter       = 3;
                     const bool ready      = w.stepUntil(
                         [&]()
                         {
                             return pieceCount(pw, c) == 5 && drawnPieces(w, c, peer) == 5 &&
                                    pieceBelow(pw, cellar, site.x(), site.z(), 6) == top;
                         },
                         100);
                     w.check(ready, "five stamped pieces, drawn and colliding" + on + " (" +
                                        std::to_string(pieceCount(pw, c)) + " pieces, " +
                                        std::to_string(drawnPieces(w, c, peer)) + " drawn)");
                     w.check(pw.pieces().empty(), "no piece modifications" + on);
                 }
             });
}

struct Case
{
    std::string scenario;
    ScenarioVariant variant;
};

std::vector<Case> allCases()
{
    std::vector<Case> cases;
    ScenarioList list;
    registerPieceScenarios(list);
    ScenarioOptions options;
    options.networkVariants = true;
    for (const auto& e : list.entries())
        for (ScenarioVariant v : variantsFor(e, options))
            // enclosed_stamped_pieces checks the clients (S30b): the network variants only
            if (e.name != "enclosed_stamped_pieces" || networkOf(v).enabled) cases.push_back(Case{e.name, v});
    return cases;
}
}  // namespace

class PieceScenario : public ::testing::TestWithParam<Case>
{
};

TEST_P(PieceScenario, Passes)
{
    ScenarioList list;
    registerPieceScenarios(list);
    const ScenarioList::Entry* entry = list.find(GetParam().scenario);
    ASSERT_TRUE(entry);
    ScenarioOptions options;
    options.varyThreads        = true;
    options.networkVariants    = true;
    options.strictContinuation = true;
    options.maxSteps           = entry->name == "builds_a_wall" ? 200 : 100;
    WorldSetup setup           = scenarioSetup(entry->name);
    setup.workerThreads        = 2;
    const ScenarioResult r     = runScenario(setup, *entry, GetParam().variant, options);
    EXPECT_TRUE(r.passed) << r.report;
}

INSTANTIATE_TEST_SUITE_P(Pieces, PieceScenario, ::testing::ValuesIn(allCases()),
                         [](const ::testing::TestParamInfo<Case>& info)
                         { return info.param.scenario + "_" + variantName(info.param.variant); });
