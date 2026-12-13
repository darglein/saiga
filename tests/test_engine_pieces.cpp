/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// Placed pieces in one world (docs/engine_design.md §12.5; S30a): piece types, the store and the World's writes and
// reads, queries, stamped pieces of prefabs, the hash, saves (blob and directory), the render sets and light lists,
// the colliders in the compound cells, the world API and the MCP tools. Small flat worlds (piece_test_setup.h); the
// stamped pieces on the content test setup v4 (its shared cache).

#include "saiga/core/util/env.h"
#include "saiga/core/util/mcp/McpServer.h"
#include "saiga/core/util/string_to_path.h"
#include "saiga/engine/content/ContentCache.h"
#include "saiga/engine/content/GenerationPipeline.h"
#include "saiga/engine/core/StreamingPool.h"
#include "saiga/engine/net/LoopbackTransport.h"
#include "saiga/engine/net/Replication.h"
#include "saiga/engine/physics/CollisionAssets.h"
#include "saiga/engine/pieces/PieceRenderSystem.h"
#include "saiga/engine/save/MemorySaveFileSystem.h"
#include "saiga/engine/save/SaveReader.h"
#include "saiga/engine/save/SchemaTable.h"
#include "saiga/engine/sync/RecordingRenderSink.h"
#include "saiga/engine/terrain/TerrainBrush.h"
#include "saiga/engine/terrain/TerrainEditStore.h"
#include "saiga/engine/terrain/TerrainSystem.h"
#include "saiga/engine/tools/WorldTools.h"

#include "gtest/gtest.h"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <thread>

#include "mcp_test_helper.h"
#include "physics_test_setup.h"
#include "piece_test_setup.h"

using namespace Saiga;
using namespace Saiga::Engine;
using namespace PieceTest;
using Json = json11::Json;

namespace
{
// ---- the registration death tests: one variant of bad piece types per run (a plain function pointer)
struct StringState
{
    static constexpr const char* name = "StringState";
    static constexpr uint32_t version = 1;
    std::string text;
    template <class V>
    void visit(V& v)
    {
        v("text", text);
    }
};
struct LargeState
{
    static constexpr const char* name = "LargeState";
    static constexpr uint32_t version = 1;
    std::array<double, 40> values{};
    template <class V>
    void visit(V& v)
    {
        v("values", values);
    }
};

int badVariant = 0;
void badPieceTypes(PieceTypeList& l)
{
    PieceTypeInfo box = ContentTest::testBlockInfo();
    switch (badVariant)
    {
        case 0:
            l.add(1, "a", "test/block", box);
            l.add(1, "b", "test/block", box);
            break;
        case 1:
            l.add(1, "a", "test/block", box);
            l.add(2, "a", "test/block", box);
            break;
        case 2:
            l.add(1, "a", "", box);
            break;
        case 3:
            box.halfExtents = Vec3(10, 10, 10);
            l.add(1, "a", "test/block", box);
            break;
        case 4:
            box.collider = "test/nope";
            l.add(1, "a", "test/block", box);
            break;
        case 5:
        {
            PieceTypeInfo t = ContentTest::testTorchInfo();
            t.light->range  = -1;
            l.add(1, "a", "test/torch", t);
            break;
        }
        case 6:
            l.add<StringState>(1, "a", "test/block", box);
            break;
        case 7:
            l.add<LargeState>(1, "a", "test/block", box);
            break;
    }
}

// ---- a test system per phase that runs the current hook (if any)
std::function<void(World&)> inputHook, gameplayHook;
void inputSystem(World& w, double)
{
    if (inputHook) inputHook(w);
}
void gameplaySystem(World& w, double)
{
    if (gameplayHook) gameplayHook(w);
}
void hookSystems(SystemList& s)
{
    s.add(Phase::Input, "test_piece_input", inputSystem);
    s.add(Phase::Gameplay, "test_piece_gameplay", gameplaySystem);
}

struct HookReset
{
    ~HookReset()
    {
        inputHook    = nullptr;
        gameplayHook = nullptr;
    }
};

WorldSetup hookSetup()
{
    WorldSetup s = pieceTestSetup();
    s.systems    = hookSystems;
    return s;
}

PieceKey placed(const ChunkId& c, uint32_t counter)
{
    PieceKey k;
    k.chunk             = c;
    k.key.generatorSlot = kPlacedPieceSlot;
    k.key.counter       = counter;
    return k;
}

PieceKey stamped(const ChunkId& c, uint32_t counter)
{
    PieceKey k          = placed(c, counter);
    k.key.generatorSlot = kStampedPieceSlot;
    return k;
}

uint32_t sequenceOf(const World& w, const ChunkId& c)
{
    return w.terrainEdits().sequence(c);
}

// The shared content cache of the v4 setup (nothing here counts generations)
std::shared_ptr<ContentCache> v4Cache()
{
    static const std::shared_ptr<ContentCache> cache = std::make_shared<ContentCache>();
    return cache;
}

// The origin of test_piece_wall's site in the v4 plan
Vec3 wallSite(const World& w)
{
    for (const Site& s : w.generation().space(0).plan->sites)
        if (s.prefab == "test_piece_wall") return Vec3(double(s.x), 0, double(s.z));
    return Vec3::Zero();
}

// The chunk of test_piece_wall's site in the v4 plan (its stamped pieces)
ChunkId wallChunk(const World& w)
{
    const SpaceGeneration& g = w.generation().space(0);
    for (const Site& s : g.plan->sites)
        if (s.prefab == "test_piece_wall") return chunkAt(0, int32_t(s.x / 256), int32_t(s.z / 256));
    return ChunkId();
}
}  // namespace

// ---- types (step 1)
// ---------------------------------------------------------------------------------------------------

TEST(PieceTypes, Registered)
{
    World w(pieceTestSetup());
    ASSERT_EQ(w.pieceTypes().entries().size(), 3u);
    const PieceTypeList::Entry* b = w.pieceTypes().find(kBlock);
    ASSERT_TRUE(b);
    EXPECT_EQ(b->name, "test/block");
    EXPECT_EQ(b->state.name, "BlockState");
    EXPECT_EQ(b->state.defaultBytes.size(), 5u);
    EXPECT_EQ(w.pieceTypes().find("test/torch")->id, kTorch);
    EXPECT_FALSE(w.pieceTypes().find(kSlab)->state.hasState());
    EXPECT_TRUE(w.pieceTypes().anyCollider());
    // The state struct is in the save's schema table (as a struct)
    bool found = false;
    for (const SchemaType& t : SchemaTable::fromWorld(w).types)
        found = found || (t.kind == SchemaKind::Struct && t.name == "BlockState");
    EXPECT_TRUE(found);
}

TEST(PieceTypesDeathTest, RegistrationChecks)
{
    auto with = [](int variant)
    {
        badVariant   = variant;
        WorldSetup s = pieceTestSetup();
        s.pieceTypes = badPieceTypes;
        World w(s);
    };
    EXPECT_DEATH(with(0), "the ID 1 is registered twice");
    EXPECT_DEATH(with(1), "the name 'a' is registered twice");
    EXPECT_DEATH(with(2), "has no mesh name");
    EXPECT_DEATH(with(3), "beyond kMaxPieceRadius");
    EXPECT_DEATH(with(4), "the collider 'test/nope' is not a collision asset");
    EXPECT_DEATH(with(5), "invalid light: range");
    EXPECT_DEATH(with(6), "field 'text' of StringState has the type string");
    EXPECT_DEATH(with(7), "has 320 bytes");
}

// ---- writes and reads (step 2)
// -------------------------------------------------------------------------------------------

TEST(Pieces, PlaceRemoveBetweenSteps)
{
    World w(pieceTestSetup());
    const ChunkId c  = chunkAt(0, 0, 0);
    const PieceKey a = w.placePiece(0, kBlock, Vec3(10, 0, 20), Quat::Identity(), 7);
    ASSERT_TRUE(a.valid());
    EXPECT_EQ(a, placed(c, 0));
    EXPECT_EQ(sequenceOf(w, c), 1u);
    const PieceKey b = w.placePiece(0, kSlab, Vec3(12, 0, 20), yawDeg(90), 7);
    EXPECT_EQ(b, placed(c, 1));
    EXPECT_EQ(sequenceOf(w, c), 2u);
    const std::optional<PieceView> v = w.piece(a);
    ASSERT_TRUE(v);
    EXPECT_EQ(v->type, kBlock);
    EXPECT_EQ(v->position, Vec3(10, 0, 20));
    EXPECT_EQ(v->owner, 7u);
    EXPECT_FALSE(v->stamped);
    EXPECT_EQ(pieceCount(w, c), 2u);
    // A placement in another chunk keys there
    EXPECT_EQ(w.placePiece(0, kBlock, Vec3(300, 0, 20), Quat::Identity(), 0), placed(chunkAt(0, 1, 0), 0));
    // The rotation is stored normalized
    const PieceKey r = w.placePiece(0, kBlock, Vec3(5, 0, 5), Quat(2, 0, 0, 0), 0);
    EXPECT_DOUBLE_EQ(w.piece(r)->rotation.w(), 1.0);
    w.removePiece(a);
    EXPECT_FALSE(w.piece(a));
    EXPECT_EQ(sequenceOf(w, c), 4u);
    // Idempotent: a removed or missing piece changes nothing (no sequence)
    w.removePiece(a);
    w.removePiece(placed(c, 99));
    EXPECT_EQ(sequenceOf(w, c), 4u);
    // Counters are never reused
    EXPECT_EQ(w.placePiece(0, kBlock, Vec3(1, 0, 1), Quat::Identity(), 0), placed(c, 3));
    EXPECT_EQ(w.pieceStats().placed, 5u);
    EXPECT_EQ(w.pieceStats().removed, 1u);
}

TEST(Pieces, WritesDuringStepAreCommands)
{
    HookReset reset;
    World w(hookSetup());
    const ChunkId c = chunkAt(0, 0, 0);
    PieceKey a, b;
    gameplayHook = [&](World& world)
    {
        a = world.placePiece(0, kBlock, Vec3(10, 0, 10), Quat::Identity(), 0);
        // Returned at once, applied at the flush
        EXPECT_TRUE(a.valid());
        EXPECT_FALSE(world.piece(a));
        b = world.placePiece(0, kBlock, Vec3(11, 0, 10), Quat::Identity(), 0);
        // Place then remove in one phase: nothing left
        world.removePiece(b);
        // A remove of a missing key changes nothing
        world.removePiece(placed(c, 50));
    };
    w.step();
    gameplayHook = nullptr;
    EXPECT_EQ(a, placed(c, 0));
    EXPECT_EQ(b, placed(c, 1));
    EXPECT_TRUE(w.piece(a));
    EXPECT_FALSE(w.piece(b));
    EXPECT_EQ(sequenceOf(w, c), 3u);
    EXPECT_EQ(w.pieces().find(c)->nextCounter, 2u);
}

TEST(PiecesDeathTest, RefusedCalls)
{
    World w(pieceTestSetup());
    const PieceKey a = w.placePiece(0, kBlock, Vec3(10, 0, 10), Quat::Identity(), 0);
    EXPECT_DEATH(w.placePiece(1, kBlock, Vec3(10, 0, 10), Quat::Identity(), 0), "is enclosed");
    EXPECT_DEATH(w.placePiece(5, kBlock, Vec3(10, 0, 10), Quat::Identity(), 0), "unknown space 5");
    EXPECT_DEATH(w.placePiece(0, 99, Vec3(10, 0, 10), Quat::Identity(), 0), "unknown piece type 99");
    EXPECT_DEATH(w.placePiece(0, kBlock, Vec3(5000, 0, 10), Quat::Identity(), 0), "outside the space");
    EXPECT_DEATH(w.placePiece(0, kBlock, Vec3(std::nan(""), 0, 10), Quat::Identity(), 0), "not finite");
    EXPECT_DEATH(w.placePiece(0, kBlock, Vec3(10, 0, 10), Quat(0, 0, 0, 0), 0), "norm");
    EXPECT_DEATH(w.removePiece(stamped(chunkAt(0, 0, 0), 0)), "does not exist");
    EXPECT_DEATH(w.removePiece(placed(chunkAt(0, 16, 0), 0)), "outside the space");
    PieceKey wrong          = a;
    wrong.key.generatorSlot = 3;
    EXPECT_DEATH(w.removePiece(wrong), "not a piece slot");
    // A wrong state struct
    EXPECT_DEATH(w.setPieceState(a, StringState{}), "has the state struct 'BlockState', not 'StringState'");
    EXPECT_DEATH(w.pieceState<StringState>(a), "not 'StringState'");

    // A client
    auto net      = LoopbackTransport::createNetwork(2);
    WorldSetup cs = pieceTestSetup();
    cs.transport  = net[1].get();
    cs.role       = NetRole::Client;
    cs.localPeer  = 1;
    World client(cs);
    EXPECT_DEATH(client.placePiece(0, kBlock, Vec3(10, 0, 10), Quat::Identity(), 0), "on a client");
    // S30b: a host with a transport writes pieces (the S30a window is lifted); they go into its host state list
    WorldSetup hs = pieceTestSetup();
    hs.transport  = net[0].get();
    World host(hs);
    std::string error;
    EXPECT_TRUE(host.checkPlacePiece(0, kBlock, Vec3(10, 0, 10), Quat::Identity(), &error)) << error;
    EXPECT_TRUE(host.placePiece(0, kBlock, Vec3(10, 0, 10), Quat::Identity(), 0).valid());
    ASSERT_EQ(host.replication().hostStateList().size(), 1u);
    EXPECT_EQ(host.replication().hostStateList()[0].pieces.size(), 1u);
}

// Review S30: a finite but huge height passed every check and became inf in the float render data and the collider
// cells
TEST(Pieces, HeightIsBounded)
{
    World w(pieceTestSetup());
    std::string error;
    EXPECT_FALSE(w.checkPlacePiece(0, kBlock, Vec3(10, 1e300, 10), Quat::Identity(), &error));
    EXPECT_NE(error.find("kMaxPieceHeight"), std::string::npos) << error;
    EXPECT_TRUE(w.checkPlacePiece(0, kBlock, Vec3(10, -1e5, 10), Quat::Identity(), &error)) << error;
    EXPECT_FALSE(pieceInsideChunk(Vec3(1e300, 0, 10), ChunkId{0, 0, 0}, 256));
    EXPECT_FALSE(pieceInsideChunk(Vec3(10, 2e6, 10), ChunkId{0, 0, 0}, 256));
    EXPECT_TRUE(pieceInsideChunk(Vec3(10, 2, 255.5), ChunkId{0, 0, 0}, 256));
}

TEST(Pieces, Caps)
{
    World w(pieceTestSetup());
    const ChunkId c = chunkAt(0, 0, 0);
    // A test injection: the chunk at kMaxChunkPieces placed pieces
    {
        ChunkPieces& p = w.piecesForUpdate().get(c);
        for (uint32_t i = 0; i < kMaxChunkPieces; ++i)
        {
            PlacedPiece q;
            q.counter  = i;
            q.type     = kSlab;
            q.position = Vec3(1, 0, 1);
            p.placed.push_back(q);
        }
        p.nextCounter = uint32_t(kMaxChunkPieces);
    }
    const uint64_t hash = w.hash();
    std::string error;
    EXPECT_FALSE(w.checkPlacePiece(0, kSlab, Vec3(2, 0, 2), Quat::Identity(), &error));
    EXPECT_NE(error.find("the cap"), std::string::npos) << error;
    const PieceKey k = w.placePiece(0, kSlab, Vec3(2, 0, 2), Quat::Identity(), 0);
    EXPECT_FALSE(k.valid());
    EXPECT_EQ(w.pieceStats().refused, 1u);
    EXPECT_EQ(w.hash(), hash);
    // The counter cap
    ChunkPieces& p = w.piecesForUpdate().get(c);
    p.placed.clear();
    p.nextCounter = kMaxPieceCounter;
    EXPECT_FALSE(w.placePiece(0, kSlab, Vec3(2, 0, 2), Quat::Identity(), 0).valid());
    EXPECT_EQ(w.pieceStats().refused, 2u);
    EXPECT_TRUE(p.placed.empty());
}

// PR review: a placement that settled at the flush still counted as a reservation until the flush ended, so a
// placement from a later command of the same flush was refused at kMaxChunkPieces - 1 pieces
TEST(Pieces, SettledReservationsDoNotCount)
{
    HookReset reset;
    World w(hookSetup());
    const ChunkId c = chunkAt(0, 0, 0);
    {
        ChunkPieces& p = w.piecesForUpdate().get(c);
        for (uint32_t i = 0; i + 2 < kMaxChunkPieces; ++i)
        {
            PlacedPiece q;
            q.counter  = i;
            q.type     = kSlab;
            q.position = Vec3(1, 0, 1);
            p.placed.push_back(q);
        }
        p.nextCounter = uint32_t(kMaxChunkPieces - 2);
    }
    PieceKey first, second;
    gameplayHook = [&](World& world)
    {
        first = world.placePiece(0, kSlab, Vec3(2, 0, 2), Quat::Identity(), 0);
        // A later command of the same flush: the first placement has applied by then
        world.recordOrRun([&](World& ww) { second = ww.placePiece(0, kSlab, Vec3(3, 0, 2), Quat::Identity(), 0); });
    };
    w.step();
    gameplayHook = nullptr;
    EXPECT_TRUE(first.valid());
    EXPECT_TRUE(second.valid());
    EXPECT_NE(first, second);
    EXPECT_TRUE(w.piece(first).has_value());
    EXPECT_TRUE(w.piece(second).has_value());
    EXPECT_EQ(w.pieces().find(c)->placed.size(), kMaxChunkPieces);
    EXPECT_EQ(w.pieceStats().refused, 0u);
}

TEST(Pieces, CounterOnlyAtApply)
{
    HookReset reset;
    World w(hookSetup());
    const ChunkId c = chunkAt(0, 0, 0);
    w.placePiece(0, kBlock, Vec3(10, 0, 10), Quat::Identity(), 0);
    // An exhausted sequence (injected): the placement of a step is refused at the apply
    TerrainEditStore& st = w.terrainEditsForUpdate();
    const uint32_t seq   = st.sequence(c);
    st.setSequence(c, std::numeric_limits<uint32_t>::max());
    const size_t placedBefore = w.pieces().find(c)->placed.size();
    PieceKey k;
    gameplayHook = [&](World& world) { k = world.placePiece(0, kBlock, Vec3(12, 0, 10), Quat::Identity(), 0); };
    w.step();
    EXPECT_EQ(k, placed(c, 1));
    EXPECT_FALSE(w.piece(k));
    EXPECT_EQ(w.pieces().find(c)->nextCounter, 1u);
    EXPECT_EQ(w.pieces().find(c)->placed.size(), placedBefore);
    EXPECT_EQ(w.pieceStats().refused, 1u);
    st.setSequence(c, seq);
    // Between steps the refusal returns an invalid key
    st.setSequence(c, std::numeric_limits<uint32_t>::max());
    EXPECT_FALSE(w.placePiece(0, kBlock, Vec3(12, 0, 10), Quat::Identity(), 0).valid());
    st.setSequence(c, seq);
    // An aborted step: the reservation goes, the next placement gets the counter again
    gameplayHook = [&](World& world)
    {
        k = world.placePiece(0, kBlock, Vec3(12, 0, 10), Quat::Identity(), 0);
        throw std::runtime_error("abort");
    };
    const uint64_t beforeAbort = w.hash();
    EXPECT_THROW(w.step(), std::runtime_error);
    EXPECT_EQ(k, placed(c, 1));
    EXPECT_FALSE(w.piece(k));
    EXPECT_EQ(w.hash(), beforeAbort);
    gameplayHook = nullptr;
    EXPECT_EQ(w.placePiece(0, kBlock, Vec3(12, 0, 10), Quat::Identity(), 0), placed(c, 1));
    // Two placements of one phase get distinct keys; Input then Gameplay of one step: consecutive counters
    PieceKey a, b, d;
    gameplayHook = [&](World& world)
    {
        a = world.placePiece(0, kBlock, Vec3(14, 0, 10), Quat::Identity(), 0);
        b = world.placePiece(0, kBlock, Vec3(15, 0, 10), Quat::Identity(), 0);
    };
    inputHook = [&](World& world) { d = world.placePiece(0, kBlock, Vec3(16, 0, 10), Quat::Identity(), 0); };
    w.step();
    EXPECT_EQ(d, placed(c, 2));
    EXPECT_EQ(a, placed(c, 3));
    EXPECT_EQ(b, placed(c, 4));
    EXPECT_TRUE(w.piece(a) && w.piece(b) && w.piece(d));
    // stepNetworkOnly flushes (no reservation survives into a placement between steps)
    inputHook    = nullptr;
    gameplayHook = nullptr;
    w.stepNetworkOnly();
    EXPECT_EQ(w.placePiece(0, kBlock, Vec3(17, 0, 10), Quat::Identity(), 0), placed(c, 5));
}

TEST(Pieces, StateAndLight)
{
    World w(pieceTestSetup());
    const ChunkId c  = chunkAt(0, 0, 0);
    const PieceKey a = w.placePiece(0, kBlock, Vec3(10, 0, 10), Quat::Identity(), 0);
    EXPECT_EQ(w.pieceState<BlockState>(a).health, 100);
    const uint32_t seq = sequenceOf(w, c);
    BlockState s       = w.pieceState<BlockState>(a);
    s.health           = 60;
    s.marks            = 3;
    w.setPieceState(a, s);
    EXPECT_EQ(w.pieceState<BlockState>(a).health, 60);
    EXPECT_EQ(w.pieceState<BlockState>(a).marks, 3);
    EXPECT_EQ(sequenceOf(w, c), seq + 1);
    // An equal write changes nothing
    w.setPieceState(a, s);
    EXPECT_EQ(sequenceOf(w, c), seq + 1);
    // The light switch
    const PieceKey t = w.placePiece(0, kTorch, Vec3(12, 0, 10), Quat::Identity(), 0);
    EXPECT_TRUE(w.piece(t)->lightOn);
    w.setPieceLight(t, false);
    EXPECT_FALSE(w.piece(t)->lightOn);
    w.setPieceLight(t, false);
    EXPECT_EQ(w.pieceStats().lightChanges, 1u);
    // A state write of a missing piece changes nothing and counts
    w.removePiece(a);
    w.setPieceState(a, s);
    w.setPieceLight(a, true);
    EXPECT_EQ(w.pieceStats().missing, 2u);
}

TEST(Pieces, StampedPieces)
{
    World w(ContentTest::contentTestSetup(4, v4Cache()));
    const ChunkId c                       = wallChunk(w);
    const std::vector<StampedPiece>& list = w.stampedPieces(c);
    ASSERT_EQ(list.size(), 5u);
    for (uint32_t i = 0; i < 5; ++i) EXPECT_EQ(list[i].piece, i);
    EXPECT_EQ(list[0].type, "test/block");
    EXPECT_EQ(list[4].type, "test/torch");
    std::vector<PieceKey> keys;
    w.forEachPiece(c, [&](const PieceView& v) { keys.push_back(v.key); });
    ASSERT_EQ(keys.size(), 5u);
    for (uint32_t i = 0; i < 5; ++i) EXPECT_EQ(keys[i], stamped(c, i));
    EXPECT_TRUE(w.piece(stamped(c, 0))->stamped);
    EXPECT_TRUE(w.pieces().empty());
    // Remove one: the counter is recorded, the piece is gone, the sequence bumps
    w.removePiece(stamped(c, 1));
    EXPECT_FALSE(w.piece(stamped(c, 1)));
    EXPECT_EQ(w.pieces().find(c)->removedStamped, std::vector<uint32_t>{1});
    EXPECT_EQ(sequenceOf(w, c), 1u);
    // An override
    BlockState s;
    s.health = 10;
    w.setPieceState(stamped(c, 0), s);
    ASSERT_EQ(w.pieces().find(c)->overrides.size(), 1u);
    EXPECT_EQ(w.pieceState<BlockState>(stamped(c, 0)).health, 10);
    // An override equal to the default is erased
    w.setPieceState(stamped(c, 0), BlockState{});
    EXPECT_TRUE(w.pieces().find(c)->overrides.empty());
    // The torch's light: off is an override, on again erases it
    w.setPieceLight(stamped(c, 4), false);
    EXPECT_EQ(w.pieces().find(c)->overrides.size(), 1u);
    w.setPieceLight(stamped(c, 4), true);
    EXPECT_TRUE(w.pieces().find(c)->overrides.empty());
}

// ---- queries (step 3)
// ------------------------------------------------------------------------------------------------------

TEST(Pieces, PiecesInBox)
{
    World w(pieceTestSetup());
    // A 4 x 3 wall of blocks (1 m, touching) along x at z = 20
    for (int y = 0; y < 3; ++y)
        for (int x = 0; x < 4; ++x) w.placePiece(0, kBlock, Vec3(10.5 + x, y, 20.5), Quat::Identity(), 0);
    EXPECT_EQ(w.piecesInBox(0, Vec3(0, -1, 0), Vec3(100, 10, 100)).size(), 12u);
    // The bottom row only (closed: the boxes of the second row touch y = 1)
    EXPECT_EQ(w.piecesInBox(0, Vec3(0, 0.2, 0), Vec3(100, 0.8, 100)).size(), 4u);
    // One column
    const std::vector<PieceKey> col = w.piecesInBox(0, Vec3(10.2, -1, 20), Vec3(10.8, 10, 21));
    ASSERT_EQ(col.size(), 3u);
    EXPECT_TRUE(std::is_sorted(col.begin(), col.end()));
    EXPECT_TRUE(w.piecesInBox(0, Vec3(50, 0, 50), Vec3(60, 5, 60)).empty());
}

TEST(Pieces, Neighbours)
{
    World w(pieceTestSetup());
    std::vector<PieceKey> wall;
    for (int y = 0; y < 3; ++y)
        for (int x = 0; x < 4; ++x)
            wall.push_back(w.placePiece(0, kBlock, Vec3(10.5 + x, y, 20.5), Quat::Identity(), 0));
    // A middle block touches its 8 surrounding blocks (faces and, closed, the edges of the diagonal ones); a corner 3
    const std::vector<PieceKey> middle = w.pieceNeighbours(wall[1 * 4 + 1]);
    EXPECT_EQ(middle.size(), 8u);
    EXPECT_TRUE(std::is_sorted(middle.begin(), middle.end()));
    EXPECT_EQ(w.pieceNeighbours(wall[0]).size(), 3u);
    // A block yawed by 45 degrees beside an axis-aligned one: its corner 2 cm from the face is not a neighbour, 0.5 cm
    // is
    const PieceKey axis = w.placePiece(0, kBlock, Vec3(100.5, 0, 100.5), Quat::Identity(), 0);
    const double r      = 0.5 * std::sqrt(2.0);
    const PieceKey far  = w.placePiece(0, kBlock, Vec3(101 + 0.02 + r, 0, 100.5), yawDeg(45), 0);
    EXPECT_TRUE(w.pieceNeighbours(axis).empty());
    w.removePiece(far);
    const PieceKey near = w.placePiece(0, kBlock, Vec3(101 + 0.005 + r, 0, 100.5), yawDeg(45), 0);
    EXPECT_EQ(w.pieceNeighbours(axis), std::vector<PieceKey>{near});
    // Across a chunk border
    const PieceKey left  = w.placePiece(0, kBlock, Vec3(255.5, 0, 50), Quat::Identity(), 0);
    const PieceKey right = w.placePiece(0, kBlock, Vec3(256.5, 0, 50), Quat::Identity(), 0);
    EXPECT_EQ(left.chunk, chunkAt(0, 0, 0));
    EXPECT_EQ(right.chunk, chunkAt(0, 1, 0));
    EXPECT_EQ(w.pieceNeighbours(left), std::vector<PieceKey>{right});
    EXPECT_EQ(w.pieceNeighbours(right), std::vector<PieceKey>{left});
}

TEST(Pieces, HashCoversPieces)
{
    auto build = [](int variant)
    {
        auto w = std::make_unique<World>(pieceTestSetup());
        w->placePiece(0, kBlock, Vec3(10, 0, 10), Quat::Identity(), variant == 1 ? 2 : 1);
        const PieceKey t = w->placePiece(0, kTorch, Vec3(12, 0, variant == 2 ? 11 : 10), Quat::Identity(), 1);
        if (variant == 3) w->setPieceLight(t, false);
        if (variant == 4)
        {
            BlockState s;
            s.marks = 1;
            w->setPieceState(placed(chunkAt(0, 0, 0), 0), s);
        }
        // The same chunk sequence in every variant: World::hash hashes it separately, so a light or state field the
        // piece hash missed would still change the hash through the extra write (PR review)
        w->terrainEditsForUpdate().setSequence(chunkAt(0, 0, 0), 100);
        return w;
    };
    const uint64_t base = build(0)->hash();
    EXPECT_EQ(build(0)->hash(), base);
    for (int v = 1; v <= 4; ++v) EXPECT_NE(build(v)->hash(), base) << v;
    // A world without pieces hashes as one without piece types (as before S30)
    WorldSetup plain = pieceTestSetup();
    plain.pieceTypes = nullptr;
    EXPECT_EQ(World(plain).hash(), World(pieceTestSetup()).hash());
    // A placed and removed piece leaves its counter: the world differs from a fresh one
    World w(pieceTestSetup());
    w.removePiece(w.placePiece(0, kBlock, Vec3(10, 0, 10), Quat::Identity(), 0));
    EXPECT_NE(w.hash(), World(pieceTestSetup()).hash());
}

// ---- saves (steps 5-7)
// --------------------------------------------------------------------------------------------------

namespace
{
// BlockState version 2 (health renamed to hp) with its migration
struct BlockStateV2
{
    static constexpr const char* name = "BlockState";
    static constexpr uint32_t version = 2;
    int32_t hp                        = 100;
    uint8_t marks                     = 0;
    template <class V>
    void visit(V& v)
    {
        v("hp", hp);
        v("marks", marks);
    }
};
void v2PieceTypes(PieceTypeList& l)
{
    l.add<BlockStateV2>(kBlock, "test/block", "test/block", ContentTest::testBlockInfo());
    l.add(kSlab, "test/slab", "test/slab", ContentTest::testSlabInfo());
    l.add(kTorch, "test/torch", "test/torch", ContentTest::testTorchInfo());
}
void v2Migrations(MigrationList& m)
{
    m.add("BlockState", 1, [](FieldMap& f) { f.rename("health", "hp"); });
}
WorldSetup v2Setup()
{
    WorldSetup s = pieceTestSetup();
    s.pieceTypes = v2PieceTypes;
    s.migrations = v2Migrations;
    return s;
}

// A state with a bool and an enum (the decode of untrusted state bytes, Q6)
struct FlagState
{
    static constexpr const char* name = "FlagState";
    static constexpr uint32_t version = 1;
    enum class Mode : uint8_t
    {
        A,
        B
    };
    static constexpr const char* modeNames[] = {"a", "b"};
    bool lit                                 = false;
    Mode mode                                = Mode::A;
    template <class V>
    void visit(V& v)
    {
        v("lit", lit);
        v("mode", mode, EnumNames{modeNames});
    }
};
constexpr PieceTypeId kFlagged = 9;
void flaggedPieceTypes(PieceTypeList& l)
{
    ContentTest::registerContentTestPieceTypes(l);
    l.add<FlagState>(kFlagged, "test/flagged", "test/block", ContentTest::testBlockInfo());
}
WorldSetup flaggedSetup()
{
    WorldSetup s = pieceTestSetup();
    s.pieceTypes = flaggedPieceTypes;
    return s;
}

// A few pieces of every kind in chunk (0, 0) and (1, 0)
void fillPieces(World& w)
{
    const PieceKey a = w.placePiece(0, kBlock, Vec3(10.5, 0, 20.5), Quat::Identity(), 3);
    w.placePiece(0, kSlab, Vec3(12, 0, 20), yawDeg(30), 3);
    const PieceKey t = w.placePiece(0, kTorch, Vec3(14, 0, 20), Quat::Identity(), 4);
    w.placePiece(0, kBlock, Vec3(300.25, 1, 20), yawDeg(90), 5);
    BlockState s;
    s.health = 60;
    s.marks  = 2;
    w.setPieceState(a, s);
    w.setPieceLight(t, false);
}

std::string readText(const std::string& path)
{
    std::ifstream in(string_to_path(path), std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

std::vector<uint8_t> readBytes(const std::string& path)
{
    const std::string s = readText(path);
    return std::vector<uint8_t>(s.begin(), s.end());
}

SaveDirectoryOptions memOptions(std::shared_ptr<SaveFileSystem> fs)
{
    SaveDirectoryOptions o;
    o.fileSystem            = std::move(fs);
    o.synchronousIo         = true;
    o.zstdLevel             = 1;
    o.commitIntervalSeconds = 0;
    return o;
}
}  // namespace

TEST(PieceSave, SaveLoadBlob)
{
    World a(pieceTestSetup());
    fillPieces(a);
    const std::vector<uint8_t> blob = a.save();
    World b(pieceTestSetup());
    const LoadResult r = b.tryLoad(blob);
    ASSERT_TRUE(r.ok()) << r.error;
    EXPECT_EQ(b.save(), blob);
    EXPECT_EQ(b.hash(), a.hash());
    EXPECT_EQ(b.pieces().chunks(), a.pieces().chunks());
    EXPECT_EQ(World::diff(a, b), "");
    // The next key continues
    EXPECT_EQ(b.placePiece(0, kBlock, Vec3(1, 0, 1), Quat::Identity(), 0),
              a.placePiece(0, kBlock, Vec3(1, 0, 1), Quat::Identity(), 0));
    // A difference names the chunk
    a.setPieceLight(placed(chunkAt(0, 0, 0), 2), true);
    EXPECT_NE(World::diff(a, b).find("pieces space 0 chunk (0, 0)"), std::string::npos) << World::diff(a, b);
    // Through a changed schema: BlockState v2 (health renamed to hp) with its migration
    World c(v2Setup());
    const LoadResult rc = c.tryLoad(blob);
    ASSERT_TRUE(rc.ok()) << rc.error;
    const BlockStateV2 s = c.pieceState<BlockStateV2>(placed(chunkAt(0, 0, 0), 0));
    EXPECT_EQ(s.hp, 60);
    EXPECT_EQ(s.marks, 2);
    // A world without pieces writes no PIEC (its save is unchanged by S30)
    World plain(pieceTestSetup());
    ParsedSave parsed;
    std::string error;
    ASSERT_TRUE(parseSave(plain.save(), parsed, error)) << error;
    EXPECT_FALSE(parsed.pieces.has_value());
    ASSERT_TRUE(parseSave(blob, parsed, error)) << error;
    EXPECT_TRUE(parsed.pieces.has_value());
}

TEST(PieceSave, LoadErrors)
{
    auto expectError = [](const std::vector<uint8_t>& blob, const std::string& part, WorldSetup setup)
    {
        World w(setup);
        const uint64_t hash = w.hash();
        const LoadResult r  = w.tryLoad(blob);
        EXPECT_FALSE(r.ok());
        EXPECT_NE(r.error.find(part), std::string::npos) << "expected '" << part << "' in: " << r.error;
        EXPECT_EQ(w.hash(), hash);
    };
    // An unknown type name
    {
        World a(flaggedSetup());
        a.placePiece(0, kFlagged, Vec3(10, 0, 10), Quat::Identity(), 0);
        expectError(a.save(), "space 0 chunk (0, 0): the piece type 'test/flagged' is not registered",
                    pieceTestSetup());
    }
    // A placed piece outside its chunk
    {
        World a(pieceTestSetup());
        a.placePiece(0, kBlock, Vec3(10, 0, 10), Quat::Identity(), 0);
        a.piecesForUpdate().get(chunkAt(0, 0, 0)).placed[0].position = Vec3(300, 0, 10);
        expectError(a.save(), "placed piece 0 lies outside its chunk", pieceTestSetup());
    }
    // A stamped counter beyond the chunk's list (a flat world has none)
    {
        World a(pieceTestSetup());
        a.placePiece(0, kBlock, Vec3(10, 0, 10), Quat::Identity(), 0);
        a.piecesForUpdate().get(chunkAt(0, 0, 0)).removedStamped.push_back(5);
        expectError(a.save(), "the removed stamped piece 5 does not exist", pieceTestSetup());
    }
    // A chunk without its TERR sequence
    {
        World a(pieceTestSetup());
        a.piecesForUpdate().get(chunkAt(0, 2, 0)).nextCounter = 1;
        expectError(a.save(), "space 0 chunk (2, 0): no TERR sequence", pieceTestSetup());
    }
    // S30b: a World with a transport loads a save with pieces (the S30a window is lifted)
    {
        World a(pieceTestSetup());
        a.placePiece(0, kBlock, Vec3(10, 0, 10), Quat::Identity(), 0);
        auto net      = LoopbackTransport::createNetwork(2);
        WorldSetup hs = pieceTestSetup();
        hs.transport  = net[0].get();
        World host(hs);
        const LoadResult r = host.tryLoad(a.save());
        EXPECT_TRUE(r.ok()) << r.error;
        EXPECT_EQ(host.hash(), a.hash());
    }
}

TEST(PieceSave, StateBytesDecoded)
{
    // The binary visit form rejects bool bytes other than 0 / 1 and enum values without a name: such state bytes in
    // PIEC and RPCE are load errors (Q6)
    for (int variant = 0; variant < 2; ++variant)
    {
        World a(flaggedSetup());
        const PieceKey k            = a.placePiece(0, kFlagged, Vec3(10, 0, 10), Quat::Identity(), 0);
        std::vector<uint8_t>& state = a.piecesForUpdate().get(k.chunk).placed[0].state;
        ASSERT_EQ(state.size(), 9u);
        if (variant == 0)
            state[0] = 2;  // bool
        else
            state[1] = 7;  // enum (int64 little endian)
        const std::string part = variant == 0 ? "bool byte 2" : "enum value 7";
        World b(flaggedSetup());
        const LoadResult r = b.tryLoad(a.save());
        EXPECT_FALSE(r.ok());
        EXPECT_NE(r.error.find(part), std::string::npos) << r.error;
        // RPCE: the same through a directory
        auto fs = std::make_shared<MemorySaveFileSystem>();
        ASSERT_TRUE(a.openSaveDirectory("mem", memOptions(fs)).ok);
        a.closeSaveDirectory();
        World c(flaggedSetup());
        const SaveOpenResult o = c.openSaveDirectory("mem", memOptions(fs));
        EXPECT_FALSE(o.ok);
        EXPECT_NE(o.error.find(part), std::string::npos) << o.error << " | " << part;
    }
}

TEST(PieceSave, SaveDirectoryRoundTrip)
{
    auto fs = std::make_shared<MemorySaveFileSystem>();
    World a(pieceTestSetup());
    fillPieces(a);
    const SaveOpenResult r = a.openSaveDirectory("mem", memOptions(fs));
    ASSERT_TRUE(r.ok) << r.error;
    EXPECT_TRUE(r.created);
    // A counter-only chunk: placed and removed (its RPCE keeps the next counter)
    const PieceKey gone = a.placePiece(0, kBlock, Vec3(600, 0, 600), Quat::Identity(), 0);
    a.removePiece(gone);
    a.removePiece(placed(chunkAt(0, 0, 0), 1));
    ASSERT_GT(a.commit(), 0u);
    ASSERT_TRUE(a.waitForCommits());
    a.closeSaveDirectory();

    World b(pieceTestSetup());
    const SaveOpenResult o = b.openSaveDirectory("mem", memOptions(fs));
    ASSERT_TRUE(o.ok) << o.error;
    EXPECT_FALSE(o.created);
    EXPECT_EQ(b.hash(), a.hash());
    EXPECT_EQ(b.pieces().chunks(), a.pieces().chunks());
    EXPECT_EQ(b.placePiece(0, kBlock, Vec3(601, 0, 600), Quat::Identity(), 0), placed(gone.chunk, 1));
    EXPECT_EQ(b.placePiece(0, kBlock, Vec3(11, 0, 11), Quat::Identity(), 0), placed(chunkAt(0, 0, 0), 3));
    b.closeSaveDirectory();
}

TEST(PieceSave, RpceUnderOlderSchema)
{
    // An RPCE written with BlockState v1 under the directory's older schema table, opened after the v2 migration
    auto fs = std::make_shared<MemorySaveFileSystem>();
    {
        World a(pieceTestSetup());
        fillPieces(a);
        ASSERT_TRUE(a.openSaveDirectory("mem", memOptions(fs)).ok);
        a.closeSaveDirectory();
    }
    World b(v2Setup());
    const SaveOpenResult o = b.openSaveDirectory("mem", memOptions(fs));
    ASSERT_TRUE(o.ok) << o.error << o.load.error;
    EXPECT_EQ(b.pieceState<BlockStateV2>(placed(chunkAt(0, 0, 0), 0)).hp, 60);
    // A new commit writes the chunk with the v2 table; it opens again
    BlockStateV2 s;
    s.hp = 5;
    b.setPieceState(placed(chunkAt(0, 0, 0), 0), s);
    ASSERT_GT(b.commit(), 0u);
    ASSERT_TRUE(b.waitForCommits());
    b.closeSaveDirectory();
    World c(v2Setup());
    ASSERT_TRUE(c.openSaveDirectory("mem", memOptions(fs)).ok);
    EXPECT_EQ(c.pieceState<BlockStateV2>(placed(chunkAt(0, 0, 0), 0)).hp, 5);
    EXPECT_EQ(c.pieceState<BlockStateV2>(placed(chunkAt(1, 0, 0), 0)).hp, 100);
    c.closeSaveDirectory();
}

TEST(PieceSave, MixedModificationsInOneChunk)
{
    HookReset reset;
    // The content test setup (v4: a tier-1 instance to tombstone) with the hook systems
    WorldSetup s = ContentTest::contentTestSetup(4, v4Cache());
    s.systems    = hookSystems;
    World w(s);
    const ChunkId c                               = wallChunk(w);
    const std::shared_ptr<const ChunkPlacement> p = w.generation().chunkPlacement(c, w.effectivePlacementVersion(c));
    ASSERT_FALSE(p->instances.empty());
    const InstanceKey key = p->instances.back().key;
    const uint32_t before = sequenceOf(w, c);
    gameplayHook          = [&](World& world)
    {
        TerrainBrush b;
        b.op = TerrainBrush::Add;
        // At the site (its exclusion area: no tier-1 instance there is tombstoned by the edit)
        b.center   = wallSite(world);
        b.radius   = 2;
        b.strength = 0.5;
        world.editTerrain(0, b);
        world.tombstone(c, key);
        world.placePiece(0, kBlock, chunkOrigin(c) + Vec3(100, 0, 100), Quat::Identity(), 0);
    };
    w.step();
    gameplayHook = nullptr;
    EXPECT_EQ(sequenceOf(w, c), before + 3);
    World l(s);
    ASSERT_TRUE(l.tryLoad(w.save()).ok());
    EXPECT_EQ(l.hash(), w.hash());
    EXPECT_EQ(sequenceOf(l, c), before + 3);
}

TEST(PieceSave, CommittedSaves)
{
    // save_s30.bin and save_dir_s30/: the v4 content world with placed pieces, a removed stamped piece, an override;
    // rewritten only for a new PIEC / RPCE / CIDX format version (SAIGA_UPDATE_GOLDEN=1, a dedicated commit)
    const std::string root = std::string(SAIGA_PROJECT_SOURCE_DIR) + "/data/tests/engine/";
    auto build             = []()
    {
        auto w          = std::make_unique<World>(ContentTest::contentTestSetup(4, v4Cache()));
        const ChunkId c = wallChunk(*w);
        w->placePiece(0, kBlock, chunkOrigin(c) + Vec3(20.5, 0, 30.5), Quat::Identity(), 11);
        w->placePiece(0, kTorch, chunkOrigin(c) + Vec3(22, 0, 30), yawDeg(45), 11);
        w->removePiece(stamped(c, 1));
        BlockState s;
        s.health = 33;
        w->setPieceState(stamped(c, 0), s);
        return w;
    };
    const auto update = GetEnvIfSet("SAIGA_UPDATE_GOLDEN");
    if (update && *update == "1")
    {
        std::unique_ptr<World> w        = build();
        const std::vector<uint8_t> blob = w->save();
        std::ofstream out(string_to_path(root + "save_s30.bin"), std::ios::binary);
        out.write(reinterpret_cast<const char*>(blob.data()), std::streamsize(blob.size()));
        out.close();
        ASSERT_TRUE(out);
        std::filesystem::remove_all(string_to_path(root + "save_dir_s30"));
        SaveDirectoryOptions o = memOptions(nullptr);
        o.fileSystem           = nullptr;
        ASSERT_TRUE(w->openSaveDirectory(root + "save_dir_s30", o).ok);
        w->closeSaveDirectory();
        std::filesystem::remove(string_to_path(root + "save_dir_s30/lock"));
        GTEST_SKIP() << "wrote save_s30.bin and save_dir_s30/";
    }
    const std::unique_ptr<World> expected = build();
    const std::vector<uint8_t> blob       = readBytes(root + "save_s30.bin");
    ASSERT_FALSE(blob.empty());
    World a(ContentTest::contentTestSetup(4, v4Cache()));
    const LoadResult r = a.tryLoad(blob);
    ASSERT_TRUE(r.ok()) << r.error;
    EXPECT_EQ(a.pieces().chunks(), expected->pieces().chunks());
    const ChunkId c = wallChunk(a);
    EXPECT_FALSE(a.piece(stamped(c, 1)));
    EXPECT_EQ(a.pieceState<BlockState>(stamped(c, 0)).health, 33);
    auto fs = std::make_shared<MemorySaveFileSystem>();
    for (const auto& entry : std::filesystem::recursive_directory_iterator(string_to_path(root + "save_dir_s30")))
    {
        if (!entry.is_regular_file()) continue;
        const std::vector<uint8_t> bytes = readBytes(entry.path().generic_u8string());
        fs->putFile(std::filesystem::relative(entry.path(), string_to_path(root + "save_dir_s30")).generic_u8string(),
                    bytes);
    }
    World d(ContentTest::contentTestSetup(4, v4Cache()));
    const SaveOpenResult o = d.openSaveDirectory("mem", memOptions(fs));
    ASSERT_TRUE(o.ok) << o.error;
    EXPECT_EQ(d.pieces().chunks(), expected->pieces().chunks());
    EXPECT_EQ(d.hash(), a.hash());
    d.closeSaveDirectory();
}

// ---- render sets and light lists (step 8)
// ------------------------------------------------------------------------------

namespace
{
constexpr PieceTypeId kGhost = 10;
void ghostPieceTypes(PieceTypeList& l)
{
    ContentTest::registerContentTestPieceTypes(l);
    l.add(kGhost, "test/ghost", "test/no_such_mesh", ContentTest::testSlabInfo());
}

RegionId regionOf(const ChunkId& c)
{
    RegionId r;
    r.space = c.space;
    r.x     = c.x;
    r.z     = c.z;
    return r;
}
}  // namespace

TEST(PieceRender, RenderSetsAndLights)
{
    WorldSetup s = pieceTestSetup();
    s.pieceTypes = ghostPieceTypes;
    World w(s);
    RecordingRenderSink sink;
    w.setRenderSink(&sink);
    ContentRenderSettings settings;
    settings.centres = ContentCentres::Players;
    w.setContentRenderSettings(settings);
    const Entity player = addPlayer(w, Vec3(50, 0, 50));
    const ChunkId c     = chunkAt(0, 0, 0);
    const PieceKey a    = w.placePiece(0, kBlock, Vec3(10.5, 0, 20.5), Quat::Identity(), 1);
    w.placePiece(0, kBlock, Vec3(11.5, 0, 20.5), Quat::Identity(), 1);
    w.placePiece(0, kGhost, Vec3(13, 0, 20), Quat::Identity(), 1);
    const PieceKey t = w.placePiece(0, kTorch, Vec3(14, 0, 20), Quat::Identity(), 1);
    // Nothing before the first players pass
    EXPECT_EQ(w.pieceRender().liveSets(), 0u);
    w.step();
    const PieceRenderSystem::ChunkEntry* e = w.pieceRender().setOf(c);
    ASSERT_TRUE(e && e->live);
    const RecordingRenderSink::InstanceSet* set = sink.pieceSetAt(regionOf(c));
    ASSERT_TRUE(set);
    ASSERT_EQ(set->instances.size(), 4u);
    EXPECT_EQ(set->instances[0].key, (253u << 24) | 0u);
    EXPECT_EQ(set->instances[3].key, (253u << 24) | 3u);
    EXPECT_EQ(set->instances[0].mesh, w.findMesh("test/block"));
    EXPECT_FLOAT_EQ(set->instances[0].position[0], 10.5f);
    // An unknown mesh: drawn at scale 0
    EXPECT_EQ(set->instances[2].scale, 0.0f);
    EXPECT_EQ(set->instances[2].mesh, 0u);
    // One light list with the torch's light, chunk relative (its offset applied)
    ASSERT_EQ(sink.lightLists().size(), 1u);
    const RecordingRenderSink::LightList& list = sink.lightLists().begin()->second;
    EXPECT_EQ(list.chunk, c);
    ASSERT_EQ(list.lights.size(), 1u);
    EXPECT_NEAR(list.lights[0].position(0), 14.0f, 1e-5f);
    EXPECT_NEAR(list.lights[0].position(1), 1.1f, 1e-5f);
    EXPECT_NEAR(list.lights[0].position(2), 20.0f, 1e-5f);
    // A removal rebuilds the set at once (between steps)
    w.removePiece(a);
    ASSERT_TRUE(sink.pieceSetAt(regionOf(c)));
    EXPECT_EQ(sink.pieceSetAt(regionOf(c))->instances.size(), 3u);
    // The light switch rebuilds the list only
    const uint64_t setsBefore = sink.counters().addInstanceSet;
    w.setPieceLight(t, false);
    EXPECT_TRUE(sink.lightLists().empty());
    EXPECT_EQ(sink.counters().addInstanceSet, setsBefore);
    w.setPieceLight(t, true);
    EXPECT_EQ(sink.lightLists().size(), 1u);
    // A state change touches neither
    const uint64_t lists = sink.counters().addLights;
    BlockState bs;
    bs.health = 1;
    w.setPieceState(placed(c, 1), bs);
    EXPECT_EQ(sink.counters().addLights, lists);
    EXPECT_EQ(sink.counters().addInstanceSet, setsBefore);
    // Beyond fullRadius + 256 m both go
    w.get<Transform>(player).teleport(Vec3(3000, 0, 3000), Quat::Identity());
    w.step();
    EXPECT_FALSE(sink.pieceSetAt(regionOf(c)));
    EXPECT_TRUE(sink.lightLists().empty());
    EXPECT_EQ(w.pieceRender().liveSets(), 0u);
    w.setRenderSink(nullptr);
}

TEST(PieceRender, FarContentSpaceGetsPieceSets)
{
    // The View centres in a space with far levels: the content sets are the far system's, the piece sets are built
    WorldSetup s                         = pieceTestSetup();
    s.config.spaceTemplates[0].farLevels = 2;
    World w(s);
    RecordingRenderSink sink;
    w.setRenderSink(&sink);
    ContentRenderSettings settings;
    settings.centres = ContentCentres::View;
    w.setContentRenderSettings(settings);
    w.placePiece(0, kBlock, Vec3(10.5, 0, 20.5), Quat::Identity(), 1);
    w.terrain().updateView(0, Vec3(20, 5, 20));
    EXPECT_TRUE(sink.pieceSetAt(regionOf(chunkAt(0, 0, 0))));
    w.setRenderSink(nullptr);
}

TEST(PieceRender, LoadIntoLiveWorld)
{
    // A blob load into a world with live piece sets, light lists and built cells: all replaced, none left over
    World other(pieceTestSetup());
    other.placePiece(0, kTorch, Vec3(40, 0, 40), Quat::Identity(), 1);
    other.placePiece(0, kSlab, Vec3(42, 0, 40), Quat::Identity(), 1);
    const std::vector<uint8_t> blob = other.save();

    World w(pieceTestSetup());
    RecordingRenderSink sink;
    w.setRenderSink(&sink);
    ContentRenderSettings settings;
    settings.centres = ContentCentres::Players;
    w.setContentRenderSettings(settings);
    addPlayer(w, Vec3(50, 0, 50));
    w.placePiece(0, kTorch, Vec3(10, 0, 10), Quat::Identity(), 1);
    w.placePiece(0, kTorch, Vec3(300, 0, 10), Quat::Identity(), 1);
    w.placePiece(0, kBlock, Vec3(12, 2, 10), Quat::Identity(), 1);
    PhysicsTest::spawnBox(w, Vec3(12, 5, 10));
    w.step(2);
    EXPECT_EQ(sink.lightLists().size(), 2u);
    EXPECT_GT(w.physics().cellMembers(chunkAt(0, 0, 0)), 0u);
    ASSERT_TRUE(w.tryLoad(blob).ok());
    addPlayer(w, Vec3(50, 0, 50));
    PhysicsTest::spawnBox(w, Vec3(42, 5, 40));
    w.step(2);
    // The loaded state only: one torch light, one set in chunk (0, 0) with two pieces, the slab in the cells
    EXPECT_EQ(sink.lightLists().size(), 1u);
    EXPECT_EQ(sink.lightListLights(), 1u);
    size_t pieceSets = 0;
    for (const auto& [id, set] : sink.instanceSets()) pieceSets += RecordingRenderSink::isPieceSet(set) ? 1 : 0;
    EXPECT_EQ(pieceSets, 1u);
    ASSERT_TRUE(sink.pieceSetAt(regionOf(chunkAt(0, 0, 0))));
    EXPECT_EQ(sink.pieceSetAt(regionOf(chunkAt(0, 0, 0)))->instances.size(), 2u);
    EXPECT_EQ(w.physics().cellMembers(chunkAt(0, 0, 0)), 1u);
    RayHit hit;
    EXPECT_FALSE(w.physics().raycast(0, Vec3(12, 6, 10), Vec3(12, 2.5, 10), hit));
    w.setRenderSink(nullptr);
}

// ---- colliders (step 9)
// ------------------------------------------------------------------------------------------------

namespace
{
// Steps until the body sleeps (bounded)
bool stepUntilAsleep(World& w, Entity e, int maxSteps = 600)
{
    for (int i = 0; i < maxSteps; ++i)
    {
        w.step();
        if (!w.physics().bodyActive(e)) return true;
    }
    return false;
}
}  // namespace

TEST(PieceColliders, Colliders)
{
    World w(pieceTestSetup());
    // A slab at y = 2 (top 2.1): a box falls onto it and rests there
    const PieceKey slab = w.placePiece(0, kSlab, Vec3(20, 2, 20), Quat::Identity(), 0);
    const Entity box    = PhysicsTest::spawnBox(w, Vec3(20, 4, 20), Vec3(0.3, 0.3, 0.3));
    ASSERT_TRUE(stepUntilAsleep(w, box));
    EXPECT_NEAR(w.read<Transform>(box).position().y(), 2.4, 0.05);
    // A ray hits a block and names it
    const PieceKey block = w.placePiece(0, kBlock, Vec3(30.5, 0, 20.5), Quat::Identity(), 0);
    RayHit hit;
    ASSERT_TRUE(w.physics().raycast(0, Vec3(30.5, 5, 20.5), Vec3(30.5, -1, 20.5), hit));
    EXPECT_EQ(hit.kind, HitKind::Cell);
    EXPECT_TRUE(hit.hasPiece);
    EXPECT_EQ(hit.piece, block);
    EXPECT_NEAR(hit.point.y(), 1.0, 1e-3);
    // A state or light write rebuilds no cell and wakes no body (the placement above woke the chunk's bodies)
    ASSERT_TRUE(stepUntilAsleep(w, box));
    const uint64_t rebuilds = w.physics().stats().cellRebuilds;
    BlockState s;
    s.health = 3;
    w.setPieceState(block, s);
    w.step();
    EXPECT_EQ(w.physics().stats().cellRebuilds, rebuilds);
    EXPECT_FALSE(w.physics().bodyActive(box));
    // A removal rebuilds one cell: the ray passes to the floor, the resting box falls
    w.removePiece(block);
    EXPECT_EQ(w.physics().stats().cellRebuilds, rebuilds + 1);
    ASSERT_TRUE(w.physics().raycast(0, Vec3(30.5, 5, 20.5), Vec3(30.5, -1, 20.5), hit));
    EXPECT_FALSE(hit.hasPiece);
    EXPECT_NEAR(hit.point.y(), 0.0, 1e-3);
    w.removePiece(slab);
    EXPECT_EQ(w.physics().stats().cellRebuilds, rebuilds + 2);
    ASSERT_TRUE(stepUntilAsleep(w, box));
    EXPECT_NEAR(w.read<Transform>(box).position().y(), 0.3, 0.05);
}

// Review S30a: a lone piece whose collider is a multi-part asset (itself a Jolt compound) at a cell corner with the
// identity rotation: Jolt collapses the cell to the asset's compound, whose sub-shape user data is not the cell's. The
// ray hit named no piece.
namespace
{
constexpr PieceTypeId kArch = 100;
void archPieceTypes(PieceTypeList& l)
{
    ContentTest::registerContentTestPieceTypes(l);
    PieceTypeInfo i = ContentTest::testBlockInfo();
    i.collider      = "test/arch";
    l.add(kArch, "test/arch", "test/block", i);
}
void archCollisionAssets(CollisionAssetList& list, const World& w)
{
    ContentTest::contentTestCollisionAssets(list, w);
    CollisionMeshData d = ContentTest::contentTestBoxAsset(512, 256, 512);
    CollisionPart top   = d.parts[0];
    top.centre          = {0, 768, 0};
    d.parts.push_back(top);
    list.add("test/arch", d);
}
}  // namespace

TEST(PieceColliders, LoneMultiPartPieceAtACellCorner)
{
    WorldSetup s      = pieceTestSetup();
    s.pieceTypes      = archPieceTypes;
    s.collisionAssets = archCollisionAssets;
    World w(s);
    const PieceKey arch = w.placePiece(0, kArch, Vec3(64, 0, 64), Quat::Identity(), 0);
    // A body nearby: the chunk's colliders are built around bodies
    PhysicsTest::spawnBox(w, Vec3(70, 10, 70), Vec3(0.3, 0.3, 0.3));
    w.step();
    RayHit hit;
    ASSERT_TRUE(w.physics().raycast(0, Vec3(64.2, 5, 64.2), Vec3(64.2, -1, 64.2), hit));
    EXPECT_EQ(hit.kind, HitKind::Cell);
    EXPECT_TRUE(hit.hasPiece);
    EXPECT_EQ(hit.piece, arch);
}

TEST(PieceColliders, OverhangWakesTheNeighbour)
{
    World w(pieceTestSetup());
    // A slab of chunk (0, 0) reaching 0.5 m into chunk (1, 0); a box rests on the overhang
    w.placePiece(0, kSlab, Vec3(255.9, 2, 20), Quat::Identity(), 0);
    const Entity box = PhysicsTest::spawnBox(w, Vec3(256.4, 4, 20), Vec3(0.2, 0.2, 0.2));
    ASSERT_TRUE(stepUntilAsleep(w, box));
    EXPECT_NEAR(w.read<Transform>(box).position().y(), 2.3, 0.05);
    w.removePiece(placed(chunkAt(0, 0, 0), 0));
    EXPECT_TRUE(w.physics().bodyActive(box));
    ASSERT_TRUE(stepUntilAsleep(w, box));
    EXPECT_NEAR(w.read<Transform>(box).position().y(), 0.2, 0.05);
}

TEST(PieceColliders, NoColliderWithoutTerrainCollidersInStreaming)
{
    // A streaming world with terrainColliders off builds no chunk colliders: its pieces do not collide (documented)
    WorldSetup s                      = pieceTestSetup();
    s.config.streaming                = true;
    s.config.physics.terrainColliders = false;
    World w(s);
    w.placePiece(0, kSlab, Vec3(20, 2, 20), Quat::Identity(), 0);
    addPlayer(w, Vec3(20, 0, 20));
    w.step(2);
    RayHit hit;
    const bool any = w.physics().raycast(0, Vec3(20, 5, 20), Vec3(20, -1, 20), hit);
    EXPECT_TRUE(!any || !hit.hasPiece);
    EXPECT_EQ(w.physics().cellMembers(chunkAt(0, 0, 0)), 0u);
}

TEST(PieceColliders, PlacedWhileTheBuildIsPending)
{
    // A streaming world: the chunk's collider build is held on the pool (every worker blocked); a placement meanwhile
    // is in the cells after the build applies
    WorldSetup s       = pieceTestSetup();
    s.config.streaming = true;
    World w(s);
    StreamingPool& pool = w.terrain().streamingPool();
    // Owned by the jobs too, and they observe the pool's cancellation: an early exit of the test (an exception) tears
    // the pool down without a dangling gate or a wait for the deadline (PR review)
    auto release = std::make_shared<std::atomic<bool>>(false);
    for (int i = 0; i < pool.workers(); ++i)
        pool.submit(
            [release](const std::atomic<bool>& cancel)
            {
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
                while (!release->load() && !cancel.load() && std::chrono::steady_clock::now() < deadline)
                    std::this_thread::yield();
            },
            std::numeric_limits<int>::min(), [](bool) {});
    addPlayer(w, Vec3(20, 0, 20));
    w.step();
    EXPECT_FALSE(w.chunkReady(0, 20, 20));
    w.placePiece(0, kSlab, Vec3(20, 2, 20), Quat::Identity(), 0);
    *release = true;
    ASSERT_TRUE(w.completeResidency(30));
    w.step();
    EXPECT_EQ(w.physics().cellMembers(chunkAt(0, 0, 0)), 1u);
    RayHit hit;
    ASSERT_TRUE(w.physics().raycast(0, Vec3(20, 5, 20), Vec3(20, -1, 20), hit));
    EXPECT_TRUE(hit.hasPiece) << int(hit.kind) << " " << hit.point.y();
    EXPECT_NEAR(hit.point.y(), 2.1, 1e-3);
}

TEST(PieceColliders, CollisionHashCoversPieceTypes)
{
    World a(pieceTestSetup());
    WorldSetup s = pieceTestSetup();
    s.pieceTypes = ghostPieceTypes;
    World b(s);
    EXPECT_NE(collisionHash(a), collisionHash(b));
    EXPECT_EQ(collisionHash(a), collisionHash(World(pieceTestSetup())));
}

// ---- the world API and the MCP tools (step 10)
// -------------------------------------------------------------------------

namespace
{
Json callTool(McpServer& server, const std::string& name, const Json& args)
{
    return server.handleMessage(McpRequest("tools/call", Json::object{{"name", name}, {"arguments", args}}));
}
bool toolError(const Json& response)
{
    return response["result"]["isError"].bool_value();
}
std::string toolText(const Json& response)
{
    return response["result"]["content"][0]["text"].string_value();
}
Json toolJson(const Json& response)
{
    std::string err;
    return Json::parse(toolText(response), err);
}
Json obj(const char* text)
{
    std::string err;
    return Json::parse(text, err);
}
}  // namespace

TEST(PieceTools, PlaceRemoveStateList)
{
    World w(pieceTestSetup());
    McpServer server("test");
    auto api = registerWorldTools(server, w);
    Poller poller(server);
    // place_piece by type name with a yaw
    Json r = callTool(server, "place_piece", obj(R"({"type": "test/block", "position": [10.5, 0, 20.5], "yaw_deg": 90,
                                                     "owner": 42})"));
    ASSERT_FALSE(toolError(r)) << toolText(r);
    Json v = toolJson(r);
    EXPECT_EQ(v["chunk"], Json(Json::array{0, 0}));
    EXPECT_EQ(v["slot"].number_value(), 253);
    EXPECT_EQ(v["counter"].number_value(), 0);
    EXPECT_EQ(v["sequence"].number_value(), 1);
    EXPECT_EQ(w.piece(placed(chunkAt(0, 0, 0), 0))->owner, 42u);
    // An unknown type, an enclosed space, both rotation forms: errors (never a stop)
    EXPECT_TRUE(toolError(callTool(server, "place_piece", obj(R"({"type": "test/nope", "position": [1, 0, 1]})"))));
    r = callTool(server, "place_piece", obj(R"({"space": 1, "type": "test/block", "position": [1, 0, 1]})"));
    EXPECT_TRUE(toolError(r));
    EXPECT_NE(toolText(r).find("enclosed"), std::string::npos) << toolText(r);
    EXPECT_TRUE(toolError(
        callTool(server, "place_piece",
                 obj(R"({"type": "test/block", "position": [1, 0, 1], "yaw_deg": 3, "rotation": [1, 0, 0, 0]})"))));
    // set_piece_state: merged fields; a bad field is an error
    r = callTool(server, "set_piece_state", obj(R"({"chunk": [0, 0], "slot": 253, "counter": 0,
                                                    "state": {"health": 40}})"));
    ASSERT_FALSE(toolError(r)) << toolText(r);
    v = toolJson(r);
    EXPECT_TRUE(v["changed"].bool_value());
    EXPECT_EQ(v["state"]["health"].number_value(), 40);
    EXPECT_EQ(w.pieceState<BlockState>(placed(chunkAt(0, 0, 0), 0)).health, 40);
    r = callTool(server, "set_piece_state", obj(R"({"chunk": [0, 0], "slot": 253, "counter": 0,
                                                    "state": {"hp": 1}})"));
    EXPECT_TRUE(toolError(r));
    EXPECT_NE(toolText(r).find("hp"), std::string::npos) << toolText(r);
    // The light of a torch
    callTool(server, "place_piece", obj(R"({"type": "test/torch", "position": [12, 0, 20]})"));
    r = callTool(server, "set_piece_state", obj(R"({"chunk": [0, 0], "slot": 253, "counter": 1, "light": false})"));
    ASSERT_FALSE(toolError(r)) << toolText(r);
    EXPECT_FALSE(w.piece(placed(chunkAt(0, 0, 0), 1))->lightOn);
    // list_pieces: with the state; truncated at 200
    r = callTool(server, "list_pieces", obj(R"({"min": [0, -1, 0], "max": [100, 10, 100]})"));
    ASSERT_FALSE(toolError(r)) << toolText(r);
    v = toolJson(r);
    ASSERT_EQ(v["pieces"].array_items().size(), 2u);
    EXPECT_EQ(v["pieces"][0]["type"].string_value(), "test/block");
    EXPECT_EQ(v["pieces"][0]["owner"].string_value(), "42");
    EXPECT_EQ(v["pieces"][0]["state"]["health"].number_value(), 40);
    EXPECT_FALSE(v["pieces"][1]["light"].bool_value());
    EXPECT_FALSE(v["truncated"].bool_value());
    for (int i = 0; i < 205; ++i) w.placePiece(0, kSlab, Vec3(30 + 0.1 * i, 0, 30), Quat::Identity(), 0);
    v = toolJson(callTool(server, "list_pieces", obj(R"({"min": [0, -1, 0], "max": [100, 10, 100]})")));
    EXPECT_EQ(v["pieces"].array_items().size(), 200u);
    EXPECT_EQ(v["count"].number_value(), 207);
    EXPECT_TRUE(v["truncated"].bool_value());
    // remove_piece: idempotent
    v = toolJson(callTool(server, "remove_piece", obj(R"({"chunk": [0, 0], "slot": 253, "counter": 0})")));
    EXPECT_TRUE(v["changed"].bool_value());
    v = toolJson(callTool(server, "remove_piece", obj(R"({"chunk": [0, 0], "slot": 253, "counter": 0})")));
    EXPECT_FALSE(v["changed"].bool_value());
    EXPECT_TRUE(toolError(callTool(server, "remove_piece", obj(R"({"chunk": [0, 0], "slot": 254, "counter": 0})"))));
    // chunk_info and world_status report the pieces
    v = toolJson(callTool(server, "chunk_info", obj(R"({"chunk": [0, 0]})")));
    EXPECT_EQ(v["pieces"]["placed"].number_value(), 206);
    EXPECT_EQ(v["pieces"]["next_counter"].number_value(), 207);
    v = toolJson(callTool(server, "world_status", Json::object{}));
    EXPECT_EQ(v["pieces"]["chunks"].number_value(), 1);
    EXPECT_EQ(v["pieces"]["placed"].number_value(), 206);
    EXPECT_EQ(v["pieces"]["stats"]["removed"].number_value(), 1);
}

TEST(PieceTools, ClientAnswersErrorsNetworkedHostWrites)
{
    auto net      = LoopbackTransport::createNetwork(2);
    WorldSetup hs = pieceTestSetup();
    hs.transport  = net[0].get();
    World host(hs);
    WorldSetup cs = pieceTestSetup();
    cs.transport  = net[1].get();
    cs.role       = NetRole::Client;
    cs.localPeer  = 1;
    World client(cs);
    for (World* w : {&host, &client})
    {
        McpServer server("test");
        auto api = registerWorldTools(server, *w);
        Poller poller(server);
        // S30b: a networked host writes (the S30a window is lifted); a client answers with the client error
        const bool isHost = w == &host;
        const Json r      = callTool(server, "place_piece", obj(R"({"type": "test/block", "position": [10, 0, 10]})"));
        EXPECT_EQ(toolError(r), !isHost) << toolText(r);
        if (!isHost)
        {
            EXPECT_NE(toolText(r).find("on a client"), std::string::npos) << toolText(r);
        }
        EXPECT_EQ(toolError(callTool(server, "remove_piece", obj(R"({"chunk": [0, 0], "slot": 253, "counter": 0})"))),
                  !isHost);
        // Reads work
        EXPECT_FALSE(toolError(callTool(server, "list_pieces", obj(R"({"min": [0, 0, 0], "max": [1, 1, 1]})"))));
    }
}
