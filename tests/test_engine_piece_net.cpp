/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// Pieces over the network (docs/engine_design.md §13.2, §12.5; S30b): the PieceModification codec, the pieces of
// ChunkSnapshot, the client's validation, routing (queue, gaps, desyncs, re-requests), drop and Resync, the network
// schema's pieces section and protocol 6. Host and clients over loopback (NetPeers), the flat piece setup or the
// content setup v4 (its test_piece_wall site).

#include "saiga/engine/content/ChunkContent.h"
#include "saiga/engine/content/ContentCache.h"
#include "saiga/engine/content/GenerationPipeline.h"
#include "saiga/engine/net/ChunkMessages.h"
#include "saiga/engine/net/JoinCheck.h"
#include "saiga/engine/net/JoinMessages.h"
#include "saiga/engine/net/PieceMessages.h"
#include "saiga/engine/physics/PhysicsWorld.h"
#include "saiga/engine/terrain/TerrainBrush.h"

#include "gtest/gtest.h"

#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "piece_test_setup.h"
#include "world_net_test_setup.h"

using namespace Saiga;
using namespace Saiga::Engine;
using ContentTest::BlockState;
using PieceTest::kBlock;
using PieceTest::kSlab;
using PieceTest::kTorch;
using PieceTest::pieceTestSetup;
using WorldNetTest::chunkAt;
using WorldNetTest::NetPeers;

namespace
{
std::shared_ptr<ContentCache> v4Cache()
{
    static const std::shared_ptr<ContentCache> cache = std::make_shared<ContentCache>();
    return cache;
}

PieceKey keyOf(const ChunkId& c, uint32_t slot, uint32_t counter)
{
    PieceKey k;
    k.chunk             = c;
    k.key.generatorSlot = slot;
    k.key.counter       = counter;
    return k;
}

// The test_piece_wall site of the v4 overworld
Vec3 wallSite(const World& w)
{
    for (const Site& s : w.generation().space(0).plan->sites)
        if (s.prefab == "test_piece_wall") return Vec3(double(s.x), 0, double(s.z));
    ADD_FAILURE() << "no test_piece_wall site";
    return Vec3::Zero();
}

ChunkId wallChunk(const World& w)
{
    const Vec3 s = wallSite(w);
    return chunkAt(0, int32_t(std::floor(s.x() / 256)), int32_t(std::floor(s.z() / 256)));
}

// The host's and the client's piece modifications are equal (every chunk, incl. the next counters)
void expectPiecesEqual(const World& host, const World& client)
{
    EXPECT_TRUE(host.pieces().chunks() == client.pieces().chunks())
        << host.pieces().chunks().size() << " chunks on the host, " << client.pieces().chunks().size()
        << " on the client";
}

bool joined(NetPeers& n)
{
    return n.stepUntil([&] { return n.allJoined() && n.client().replication().chunkSync().allIndexed(); });
}

PieceEntry placeEntry(const ChunkId& c, uint32_t sequence, uint32_t counter, PieceTypeId type, const Vec3& p)
{
    PieceEntry e;
    e.x        = c.x;
    e.z        = c.z;
    e.sequence = sequence;
    e.op       = PieceOp::Place;
    e.slot     = uint8_t(kPlacedPieceSlot);
    e.counter  = counter;
    e.type     = type;
    e.position = p;
    e.state    = type == kBlock ? toBytes(BlockState{}) : std::vector<uint8_t>();
    return e;
}

void inject(World& client, SpaceId space, const std::vector<PieceEntry>& entries)
{
    std::vector<uint8_t> m;
    encodePieceModification(client.replication().epoch(), space, entries, m);
    client.replication().chunkSync().onPieceModification(0, m.data(), m.size());
}

// A downward ray at (x, z) from y0: the piece hit (invalid: none or not a piece)
PieceKey pieceBelow(World& w, double x, double z, double y0)
{
    RayHit hit;
    if (!w.physics().raycast(0, Vec3(x, y0, z), Vec3(x, y0 - 20, z), hit)) return PieceKey();
    return hit.hasPiece ? hit.piece : PieceKey();
}
}  // namespace

// ---- the codec ------------------------------------------------------------------------------------------------------

TEST(PieceNetCodec, RoundTrip)
{
    std::vector<PieceEntry> in;
    in.push_back(placeEntry(chunkAt(3, 1, 2), 7, 5, kBlock, Vec3(300.25, -0.0, 600.5)));
    in.back().rotation = PieceTest::yawDeg(30);
    in.back().owner    = 0x1234567890ull;
    in.back().lightOn  = false;
    PieceEntry r;
    r.x        = -1;
    r.z        = 4;
    r.sequence = 8;
    r.op       = PieceOp::Remove;
    r.slot     = uint8_t(kStampedPieceSlot);
    r.counter  = 2;
    in.push_back(r);
    PieceEntry u = r;
    u.op         = PieceOp::Update;
    u.sequence   = 9;
    u.lightOn    = true;
    u.state      = {1, 2, 3};
    in.push_back(u);
    std::vector<uint8_t> bytes;
    encodePieceModification(11, 3, in, bytes);
    PieceModificationMessage out;
    std::string error;
    ASSERT_TRUE(decodePieceModification(bytes.data(), bytes.size(), out, error)) << error;
    EXPECT_EQ(out.epoch, 11u);
    EXPECT_EQ(out.space, 3);
    ASSERT_EQ(out.entries.size(), 3u);
    const PieceEntry& a = out.entries[0];
    EXPECT_EQ(a.op, PieceOp::Place);
    EXPECT_EQ(a.counter, 5u);
    EXPECT_EQ(a.type, kBlock);
    EXPECT_EQ(a.position, in[0].position);
    EXPECT_TRUE(std::signbit(a.position.y()));  // the exact bits
    EXPECT_EQ(a.rotation.coeffs(), in[0].rotation.coeffs());
    EXPECT_EQ(a.owner, in[0].owner);
    EXPECT_FALSE(a.lightOn);
    EXPECT_EQ(a.state, in[0].state);
    EXPECT_EQ(out.entries[1].op, PieceOp::Remove);
    EXPECT_EQ(out.entries[1].x, -1);
    EXPECT_EQ(out.entries[1].slot, kStampedPieceSlot);
    EXPECT_EQ(out.entries[2].op, PieceOp::Update);
    EXPECT_EQ(out.entries[2].state, u.state);
}

TEST(PieceNetCodec, MalformedInputs)
{
    const std::vector<PieceEntry> good{placeEntry(chunkAt(0, 0, 0), 1, 0, kBlock, Vec3(1, 0, 1))};
    std::vector<uint8_t> bytes;
    encodePieceModification(1, 0, good, bytes);
    PieceModificationMessage out;
    std::string error;
    auto rejects = [&](const std::vector<uint8_t>& b, const char* part)
    {
        error.clear();
        EXPECT_FALSE(decodePieceModification(b.data(), b.size(), out, error)) << part;
        EXPECT_NE(error.find(part), std::string::npos) << error;
    };
    // Truncated, bytes left over
    rejects(std::vector<uint8_t>(bytes.begin(), bytes.end() - 1), "truncated");
    std::vector<uint8_t> extra = bytes;
    extra.push_back(0);
    rejects(extra, "left over");
    // A place with slot 254 (the slot byte follows epoch, space, count, x, z, sequence and op: offset 21)
    std::vector<uint8_t> stamped = bytes;
    stamped[21]                  = uint8_t(kStampedPieceSlot);
    rejects(stamped, "stamped piece");
    std::vector<uint8_t> op = bytes;
    op[20]                  = 7;
    rejects(op, "unknown op");
    // A state above kMaxPieceStateBytes (the length u16 before the state bytes at the end)
    std::vector<uint8_t> big = bytes;
    const size_t at          = big.size() - good[0].state.size() - 2;
    big[at]                  = uint8_t((kMaxPieceStateBytes + 1) & 0xFF);
    big[at + 1]              = uint8_t((kMaxPieceStateBytes + 1) >> 8);
    big.resize(at + 2);
    big.insert(big.end(), kMaxPieceStateBytes + 1, 0);
    rejects(big, "at most 256");
    // A light byte other than 0 / 1
    std::vector<uint8_t> light = bytes;
    light[at - 1]              = 2;
    rejects(light, "light byte");
    // A count of 0
    std::vector<uint8_t> none{1, 0, 0, 0, 0, 0, 0, 0};
    rejects(none, "entry count");
    // Review S30: poses and counters through the encoder (non-finite, a huge height, a non-unit rotation, a counter
    // beyond 2^24, slot 255)
    auto rejectsEntry = [&](PieceEntry e, const char* part)
    {
        std::vector<uint8_t> b;
        encodePieceModification(1, 0, {e}, b);
        rejects(b, part);
    };
    PieceEntry e = good[0];
    e.position   = Vec3(1, std::numeric_limits<double>::quiet_NaN(), 1);
    rejectsEntry(e, "non-finite");
    e.position = Vec3(1, 1e300, 1);
    rejectsEntry(e, "kMaxPieceHeight");
    e          = good[0];
    e.rotation = Quat(2, 0, 0, 0);
    rejectsEntry(e, "unit rotation");
    std::vector<uint8_t> slot = bytes;
    slot[21]                  = 255;
    rejects(slot, "slot");
    std::vector<uint8_t> counter = bytes;
    counter[25]                  = 1;  // the counter's high byte (u32 after the slot): 2^24
    rejects(counter, "2^24");
}

TEST(PieceNetCodec, SnapshotAtTheCapFitsTheBody)
{
    // A chunk at kMaxChunkPieces placed pieces and kMaxChunkPieces stamped overrides (the stamped list is capped at
    // kMaxChunkPieces per chunk, PR review), all with full states: within the 8 MB body limit (Q3), exact round trip
    ChunkSnapshotMessage m;
    m.epoch     = 1;
    m.ticket    = 2;
    m.chunk     = chunkAt(0, 1, 1);
    m.sequence  = 4096;
    m.N         = 129;
    m.hasPieces = true;
    for (uint32_t i = 0; i < kMaxChunkPieces; ++i)
    {
        PlacedPiece p;
        p.counter  = i;
        p.type     = kBlock;
        p.position = Vec3(256 + 0.001 * i, 1.0 / (i + 1), 256 + 0.5);
        p.state.resize(kMaxPieceStateBytes);
        for (size_t k = 0; k < p.state.size(); ++k) p.state[k] = uint8_t((i * 131 + k * 17) & 0xFF);
        m.pieces.placed.push_back(std::move(p));
    }
    m.pieces.nextCounter = kMaxChunkPieces + 5;
    for (uint32_t i = 0; i < kMaxChunkPieces; ++i)
    {
        PieceOverride o;
        o.counter = i;
        o.lightOn = (i & 1) != 0;
        o.state.assign(kMaxPieceStateBytes, uint8_t(i & 0xFF));
        m.pieces.overrides.push_back(std::move(o));
    }
    std::vector<uint8_t> bytes;
    encodeChunkSnapshot(m, bytes);
    EXPECT_LT(bytes.size(), kMaxChunkSnapshotBody);
    ChunkSnapshotMessage out;
    std::string error;
    ASSERT_TRUE(decodeChunkSnapshot(bytes.data(), bytes.size(), out, error)) << error;
    EXPECT_TRUE(out.hasPieces);
    EXPECT_TRUE(out.pieces == m.pieces);
}

// ---- live modifications and snapshots -------------------------------------------------------------------------------

TEST(PieceNet, LiveWritesAndJoinSnapshot)
{
    NetPeers n(pieceTestSetup());
    World& h = *n.host;
    World& c = n.client();
    // Before the join: the client receives these in the chunk's snapshot (the index lists the chunk)
    const PieceKey a = h.placePiece(0, kBlock, Vec3(10.5, 0, 10.5), Quat::Identity(), 3);
    h.placePiece(0, kTorch, Vec3(12, 0, 10), PieceTest::yawDeg(45), 3);
    ASSERT_TRUE(joined(n));
    ASSERT_TRUE(n.stepUntil([&] { return c.chunkSynced(a.chunk); }));
    EXPECT_GE(c.replication().chunkSync().stats().snapshotsApplied, 1u);
    expectPiecesEqual(h, c);
    // Live: a placement in another chunk, a state, a light switch, a removal
    const PieceKey b = h.placePiece(0, kSlab, Vec3(700, 0, 20), Quat::Identity(), 4);
    BlockState s;
    s.health = 12;
    h.setPieceState(a, s);
    h.setPieceLight(keyOf(a.chunk, kPlacedPieceSlot, 1), false);
    h.removePiece(b);
    ASSERT_TRUE(n.stepUntil(
        [&]
        {
            return c.terrainEdits().sequence(b.chunk) == h.terrainEdits().sequence(b.chunk) &&
                   c.terrainEdits().sequence(a.chunk) == h.terrainEdits().sequence(a.chunk);
        }));
    expectPiecesEqual(h, c);
    EXPECT_EQ(c.pieceState<BlockState>(a).health, 12);
    EXPECT_FALSE(c.piece(keyOf(a.chunk, kPlacedPieceSlot, 1))->lightOn);
    EXPECT_FALSE(c.piece(b));
    // The removed piece's chunk keeps its next counter
    EXPECT_EQ(c.pieces().find(b.chunk)->nextCounter, 1u);
    EXPECT_GE(c.replication().stats().piecesApplied, 4u);
    EXPECT_EQ(c.netStats().modificationGaps, 0u);
    EXPECT_EQ(c.netStats().rejected, 0u);
    EXPECT_GE(h.replication().stats().pieceMessagesSent, 1u);
}

TEST(PieceNet, ClientValidationRejectsWholeMessages)
{
    NetPeers n(pieceTestSetup());
    World& h = *n.host;
    World& c = n.client();
    ASSERT_TRUE(joined(n));
    const ChunkId k     = chunkAt(0, 0, 0);
    const uint64_t r    = c.netStats().rejected;
    const uint64_t hash = c.hash();
    std::vector<std::pair<std::string, PieceEntry>> bad;
    {
        PieceEntry e = placeEntry(k, 1, 0, kBlock, Vec3(10, 0, 10));
        e.type       = 99;
        bad.push_back({"an unknown type", e});
    }
    bad.push_back({"a position outside the chunk", placeEntry(k, 1, 0, kBlock, Vec3(300, 0, 10))});
    {
        PieceEntry e = placeEntry(k, 1, 0, kBlock, Vec3(10, 0, 10));
        e.state.resize(3);
        bad.push_back({"a wrong state length", e});
    }
    {
        PieceEntry e = placeEntry(k, 1, 0, kSlab, Vec3(10, 0, 10));
        e.state      = {1};
        bad.push_back({"state bytes of a type without state", e});
    }
    {
        PieceEntry e = placeEntry(k, 1, 0, kBlock, Vec3(10, 0, 10));
        e.op         = PieceOp::Remove;
        e.slot       = uint8_t(kStampedPieceSlot);
        bad.push_back({"a stamped counter beyond the chunk's list", e});
    }
    bad.push_back({"sequence 0", placeEntry(k, 0, 0, kBlock, Vec3(10, 0, 10))});
    bad.push_back({"a chunk outside the space", placeEntry(chunkAt(0, 16, 0), 1, 0, kBlock, Vec3(4100, 0, 10))});
    for (size_t i = 0; i < bad.size(); ++i)
    {
        // A valid entry first: nothing applies when a later one fails
        inject(c, 0, {placeEntry(chunkAt(0, 1, 1), 1, 0, kBlock, Vec3(300, 0, 300)), bad[i].second});
        EXPECT_EQ(c.netStats().rejected, r + i + 1) << bad[i].first;
        EXPECT_EQ(c.hash(), hash) << bad[i].first;
    }
    // An enclosed space (1): rejected
    inject(c, 1, {placeEntry(chunkAt(1, 0, 0), 1, 0, kBlock, Vec3(10, 0, 10))});
    EXPECT_EQ(c.netStats().rejected, r + bad.size() + 1);
    EXPECT_TRUE(c.pieces().empty());
    // Another epoch: dropped, not rejected
    std::vector<uint8_t> m;
    encodePieceModification(c.replication().epoch() + 1, 0, {placeEntry(k, 1, 0, kBlock, Vec3(10, 0, 10))}, m);
    c.replication().chunkSync().onPieceModification(0, m.data(), m.size());
    EXPECT_EQ(c.replication().stats().piecesDroppedEpoch, 1u);
    EXPECT_TRUE(c.pieces().empty());
    // A snapshot with invalid pieces: rejected, nothing applied
    ChunkSnapshotMessage s;
    HostChunkSubscriptions::snapshotOf(h, c.replication().epoch(), 1, k, s);
    s.sequence  = 1;
    s.hasPieces = true;
    PlacedPiece p;
    p.type     = 99;
    p.position = Vec3(10, 0, 10);
    s.pieces.placed.push_back(p);
    s.pieces.nextCounter = 1;
    std::vector<uint8_t> bytes;
    encodeChunkSnapshot(s, bytes);
    const uint64_t r2 = c.netStats().rejected;
    c.replication().chunkSync().onSnapshot(0, bytes.data(), bytes.size());
    EXPECT_EQ(c.netStats().rejected, r2 + 1);
    EXPECT_TRUE(c.pieces().empty());
}

TEST(PieceNet, GapsAndDesyncsRerequest)
{
    NetPeers n(pieceTestSetup());
    World& h           = *n.host;
    World& c           = n.client();
    ClientChunkSync& s = c.replication().chunkSync();
    ASSERT_TRUE(joined(n));
    const PieceKey a = h.placePiece(0, kBlock, Vec3(10.5, 0, 10.5), Quat::Identity(), 0);
    const ChunkId k  = a.chunk;
    ASSERT_TRUE(n.stepUntil([&] { return c.piece(a).has_value(); }));
    struct Case
    {
        const char* what;
        PieceEntry entry;
    };
    const uint32_t seq = c.terrainEdits().sequence(k);
    PieceEntry removeMissing;
    removeMissing.x          = k.x;
    removeMissing.z          = k.z;
    removeMissing.sequence   = seq + 1;
    removeMissing.op         = PieceOp::Remove;
    removeMissing.counter    = 7;
    PieceEntry updateMissing = removeMissing;
    updateMissing.op         = PieceOp::Update;
    updateMissing.state      = toBytes(BlockState{});
    const std::vector<Case> cases{
        {"a gap", placeEntry(k, seq + 2, 1, kBlock, Vec3(11.5, 0, 10.5))},
        {"a place of an existing counter", placeEntry(k, seq + 1, 0, kBlock, Vec3(11.5, 0, 10.5))},
        {"a removal of a missing piece", removeMissing},
        {"an update of a missing piece", updateMissing}};
    uint64_t gaps = 0;
    for (const Case& x : cases)
    {
        const uint32_t ticket = s.ticket(k);
        inject(c, 0, {x.entry});
        EXPECT_EQ(c.netStats().modificationGaps, ++gaps) << x.what;
        EXPECT_EQ(c.netStats().chunkRerequests, gaps) << x.what;
        EXPECT_EQ(s.state(k), ClientChunkSync::State::Pending) << x.what;
        EXPECT_NE(s.ticket(k), ticket) << x.what;
        // A re-request keeps the present pieces until the new snapshot replaces them
        EXPECT_TRUE(c.piece(a).has_value()) << x.what;
        EXPECT_EQ(c.terrainEdits().sequence(k), seq) << x.what;
        ASSERT_TRUE(n.stepUntil([&] { return c.chunkSynced(k); })) << x.what;
        expectPiecesEqual(h, c);
    }
    EXPECT_EQ(c.netStats().rejected, 0u);
}

TEST(PieceNet, QueueBehindPendingSnapshot)
{
    NetPeers n(pieceTestSetup());
    World& h           = *n.host;
    World& c           = n.client();
    ClientChunkSync& s = c.replication().chunkSync();
    ASSERT_TRUE(joined(n));
    const PieceKey a = h.placePiece(0, kBlock, Vec3(10.5, 0, 10.5), Quat::Identity(), 0);
    const ChunkId k  = a.chunk;
    ASSERT_TRUE(n.stepUntil([&] { return c.piece(a).has_value(); }));
    // A gap re-requests the chunk; the host's next writes reach the client while its snapshot is pending: queued, and
    // dropped when the snapshot (which includes them) applies
    inject(c, 0, {placeEntry(k, c.terrainEdits().sequence(k) + 2, 9, kBlock, Vec3(11.5, 0, 10.5))});
    ASSERT_EQ(s.state(k), ClientChunkSync::State::Pending);
    const uint64_t queued = s.stats().partsQueued, old = s.stats().partsDroppedOld;
    h.placePiece(0, kBlock, Vec3(11.5, 0, 10.5), Quat::Identity(), 0);
    h.placePiece(0, kBlock, Vec3(12.5, 0, 10.5), Quat::Identity(), 0);
    n.step();
    EXPECT_EQ(s.stats().partsQueued, queued + 2);
    ASSERT_TRUE(n.stepUntil([&] { return c.chunkSynced(k); }));
    EXPECT_EQ(s.stats().partsDroppedOld, old + 2);
    expectPiecesEqual(h, c);
    EXPECT_EQ(c.pieces().find(k)->nextCounter, 3u);
}

// Review S30: queued piece entries above the snapshot's sequence apply after it, in order (the snapshot travels on
// ChunkData, the live entries on State: an entry at S + 1 can arrive before the snapshot at S); a queued desync
// re-requests the chunk
TEST(PieceNet, QueuedEntriesApplyAfterTheSnapshot)
{
    NetPeers n(pieceTestSetup());
    World& h           = *n.host;
    World& c           = n.client();
    ClientChunkSync& s = c.replication().chunkSync();
    ASSERT_TRUE(joined(n));
    const PieceKey a = h.placePiece(0, kBlock, Vec3(10.5, 0, 10.5), Quat::Identity(), 0);
    const ChunkId k  = a.chunk;
    ASSERT_TRUE(n.stepUntil([&] { return c.piece(a).has_value(); }));
    const uint32_t seq = h.terrainEdits().sequence(k);
    // A gap makes the chunk Pending; then entries at seq + 1 and seq + 2 (the host makes no write: its snapshot is at
    // seq) queue behind the snapshot
    inject(c, 0, {placeEntry(k, seq + 5, 30, kBlock, Vec3(20.5, 0, 10.5))});
    ASSERT_EQ(s.state(k), ClientChunkSync::State::Pending);
    PieceEntry update = placeEntry(k, seq + 2, 20, kBlock, Vec3(15.5, 0, 10.5));
    update.op         = PieceOp::Update;
    update.lightOn    = false;
    inject(c, 0, {placeEntry(k, seq + 1, 20, kBlock, Vec3(15.5, 0, 10.5)), update});
    EXPECT_EQ(s.queuedParts(k), 2u);
    ASSERT_TRUE(n.stepUntil([&] { return c.chunkSynced(k); }));
    // Applied after the snapshot, in order (the client now differs from the host: the entries were injected)
    EXPECT_EQ(c.terrainEdits().sequence(k), seq + 2);
    const std::optional<PieceView> v = c.piece(keyOf(k, kPlacedPieceSlot, 20));
    ASSERT_TRUE(v.has_value());
    EXPECT_FALSE(v->lightOn);
    EXPECT_EQ(c.pieces().find(k)->nextCounter, 21u);
    // A queued removal of a piece the snapshot does not have: a desync, re-requested after the snapshot
    const uint64_t rerequests = c.netStats().chunkRerequests;
    const uint32_t cseq       = c.terrainEdits().sequence(k);
    inject(c, 0, {placeEntry(k, cseq + 5, 31, kBlock, Vec3(21.5, 0, 10.5))});
    ASSERT_EQ(s.state(k), ClientChunkSync::State::Pending);
    PieceEntry removal = placeEntry(k, seq + 1, 77, kBlock, Vec3(15.5, 0, 10.5));
    removal.op         = PieceOp::Remove;
    inject(c, 0, {removal});
    ASSERT_TRUE(n.stepUntil([&] { return c.netStats().chunkRerequests >= rerequests + 2; }));
    // The second snapshot is the host's again
    ASSERT_TRUE(n.stepUntil([&] { return c.chunkSynced(k) && c.terrainEdits().sequence(k) == seq; }));
    expectPiecesEqual(h, c);
}

// Review S30: a snapshot without the pieces bit clears the client's modifications of the chunk (the host has none)
TEST(PieceNet, SnapshotWithoutPiecesClearsModifications)
{
    NetPeers n(pieceTestSetup());
    World& h           = *n.host;
    World& c           = n.client();
    ClientChunkSync& s = c.replication().chunkSync();
    ASSERT_TRUE(joined(n));
    // A chunk the host never touched (sequence 0, Synced through the index)
    const ChunkId k = chunkAt(0, 3, 3);
    ASSERT_EQ(h.terrainEdits().sequence(k), 0u);
    ASSERT_EQ(s.state(k), ClientChunkSync::State::Synced);
    // A client-only placement (injected at sequence 1), then a gap: the host's snapshot has no pieces
    inject(c, 0, {placeEntry(k, 1, 0, kBlock, chunkOrigin(k) + Vec3(10.5, 0, 10.5))});
    ASSERT_TRUE(c.piece(keyOf(k, kPlacedPieceSlot, 0)).has_value());
    inject(c, 0, {placeEntry(k, 5, 1, kBlock, chunkOrigin(k) + Vec3(11.5, 0, 10.5))});
    ASSERT_EQ(s.state(k), ClientChunkSync::State::Pending);
    ASSERT_TRUE(n.stepUntil([&] { return c.chunkSynced(k); }));
    EXPECT_FALSE(c.piece(keyOf(k, kPlacedPieceSlot, 0)).has_value());
    EXPECT_EQ(c.pieces().find(k), nullptr);
    expectPiecesEqual(h, c);
}

// Review S30: piece entries are filtered per peer by subscription (a streaming world: each client subscribes its
// own chunks)
TEST(PieceNet, EntriesOnlyToSubscribers)
{
    WorldSetup setup      = WorldNetTest::worldNetTestSetup(true);
    setup.pieceTypes      = ContentTest::registerContentTestPieceTypes;
    setup.collisionAssets = ContentTest::contentTestCollisionAssets;
    NetPeers n(setup, 2);
    ASSERT_TRUE(n.stepUntil([&] { return n.allJoined(); }));
    const ChunkId kc = chunkAt(0, 4, 5), kd = chunkAt(0, 5, 5);
    n.client(1).replication().chunkSync().hold(kc);
    n.client(2).replication().chunkSync().hold(kd);
    ASSERT_TRUE(n.stepUntil([&] { return n.client(1).chunkSynced(kc) && n.client(2).chunkSynced(kd); }));
    const uint64_t filtered = n.host->replication().subscriptions().stats().entriesFiltered;
    // One message with an entry of each chunk
    const PieceKey a = n.host->placePiece(0, kBlock, chunkOrigin(kc) + Vec3(10.5, 40, 10.5), Quat::Identity(), 0);
    const PieceKey b = n.host->placePiece(0, kBlock, chunkOrigin(kd) + Vec3(10.5, 40, 10.5), Quat::Identity(), 0);
    n.step(2);
    EXPECT_EQ(n.host->replication().subscriptions().stats().entriesFiltered - filtered, 2u);
    EXPECT_TRUE(n.client(1).piece(a).has_value());
    EXPECT_FALSE(n.client(1).piece(b).has_value());
    EXPECT_TRUE(n.client(2).piece(b).has_value());
    EXPECT_FALSE(n.client(2).piece(a).has_value());
}

TEST(PieceNet, MixedEntriesOfOneChunkInSequenceOrder)
{
    // The content setup v4 (a tier-1 instance to tombstone, terrain to edit) in an indexed world without streaming
    NetPeers n(ContentTest::contentTestSetup(4, v4Cache()));
    World& h           = *n.host;
    World& c           = n.client();
    ClientChunkSync& s = c.replication().chunkSync();
    ASSERT_TRUE(joined(n));
    const ChunkId k                               = wallChunk(h);
    const std::shared_ptr<const ChunkPlacement> p = h.generation().chunkPlacement(k, h.effectivePlacementVersion(k));
    ASSERT_GE(p->instances.size(), 2u);
    auto mixed = [&](size_t instance, const Vec3& at)
    {
        TerrainBrush b;
        b.op       = TerrainBrush::Add;
        b.center   = wallSite(h);
        b.radius   = 2;
        b.strength = 0.25;
        h.editTerrain(0, b);
        h.tombstone(k, p->instances[instance].key);
        h.placePiece(0, kBlock, chunkOrigin(k) + at, Quat::Identity(), 0);
    };
    // Live: applied in sequence order
    const uint32_t before = h.terrainEdits().sequence(k);
    mixed(p->instances.size() - 1, Vec3(100.5, 0, 100.5));
    EXPECT_EQ(h.terrainEdits().sequence(k), before + 3);
    ASSERT_TRUE(n.stepUntil([&] { return c.terrainEdits().sequence(k) == before + 3; }));
    expectPiecesEqual(h, c);
    EXPECT_EQ(c.effectiveRecord(k), h.effectiveRecord(k));
    // Queued behind a pending snapshot (a gap re-requests the chunk first): the three kinds drain in order
    inject(c, 0, {placeEntry(k, before + 5, 50, kBlock, chunkOrigin(k) + Vec3(50.5, 0, 50.5))});
    ASSERT_EQ(s.state(k), ClientChunkSync::State::Pending);
    mixed(p->instances.size() - 2, Vec3(101.5, 0, 100.5));
    ASSERT_TRUE(n.stepUntil([&] { return c.chunkSynced(k); }));
    EXPECT_EQ(c.terrainEdits().sequence(k), before + 6);
    expectPiecesEqual(h, c);
    EXPECT_EQ(c.effectiveRecord(k), h.effectiveRecord(k));
    EXPECT_EQ(c.netStats().rejected, 0u);
}

// ---- drop, Resync and the stamped pieces ----------------------------------------------------------------------------

TEST(PieceNet, UnsubscribeDropsModificationsStampedPiecesReturn)
{
    // A streaming client of the content setup v4: the wall chunk by an explicit hold
    WorldSetup setup       = ContentTest::contentTestSetup(4, v4Cache());
    setup.config.streaming = true;
    NetPeers n(setup);
    World& h           = *n.host;
    World& c           = n.client();
    ClientChunkSync& s = c.replication().chunkSync();
    ASSERT_TRUE(n.stepUntil([&] { return n.allJoined(); }));
    const ChunkId k = wallChunk(h);
    // Its stamped pieces exist on the client before any subscription (plan content)
    EXPECT_EQ(PieceTest::pieceCount(c, k), 5u);
    h.removePiece(keyOf(k, kStampedPieceSlot, 1));
    const PieceKey placed = h.placePiece(0, kBlock, chunkOrigin(k) + Vec3(20.5, 0, 20.5), Quat::Identity(), 0);
    s.hold(k);
    ASSERT_TRUE(n.stepUntil([&] { return c.chunkSynced(k); }));
    expectPiecesEqual(h, c);
    EXPECT_FALSE(c.piece(keyOf(k, kStampedPieceSlot, 1)));
    EXPECT_TRUE(c.piece(placed));
    // Unsubscribed: the modifications go, the stamped pieces of the plan stay
    s.release(k);
    ASSERT_TRUE(n.stepUntil([&] { return s.state(k) == ClientChunkSync::State::None; }));
    EXPECT_TRUE(c.pieces().empty());
    EXPECT_TRUE(c.piece(keyOf(k, kStampedPieceSlot, 1)));
    EXPECT_FALSE(c.piece(placed));
    EXPECT_EQ(PieceTest::pieceCount(c, k), 5u);
}

TEST(PieceNet, ResyncClearsModificationsAndColliders)
{
    // An indexed world without streaming: the wall chunk has no modifications at first (Synced at sequence 0 by the
    // index), its stamped pieces collide on the client (a player of the client at the site builds its cells)
    NetPeers n(ContentTest::contentTestSetup(4, v4Cache()));
    World& h        = *n.host;
    World& c        = n.client();
    const ChunkId k = wallChunk(h);
    const Vec3 site = wallSite(h);
    const double y  = h.terrainHeight(0, site.x(), site.z());
    const Entity e  = h.createIn(0);
    h.get<Transform>(e).teleport(site + Vec3(0, y, 4), Quat::Identity());
    Player player;
    player.peer = 1;
    h.add<Player>(e, player);
    h.setOwner(e, 1);
    const std::vector<uint8_t> clean = h.save();
    ASSERT_TRUE(joined(n));
    const PieceKey top   = keyOf(k, kStampedPieceSlot, 3);
    const PieceKey below = keyOf(k, kStampedPieceSlot, 1);
    ASSERT_TRUE(n.stepUntil([&] { return pieceBelow(c, site.x(), site.z(), y + 6) == top; }))
        << "the stamped pieces collide on the client before any snapshot";
    EXPECT_TRUE(c.pieces().empty());
    // The host removes the top block and places one: the client follows (its cells too)
    h.removePiece(top);
    const PieceKey placed = h.placePiece(0, kBlock, site + Vec3(4, y, 0), Quat::Identity(), 0);
    ASSERT_TRUE(n.stepUntil([&] { return pieceBelow(c, site.x(), site.z(), y + 6) == below; }));
    ASSERT_TRUE(n.stepUntil([&] { return pieceBelow(c, site.x() + 4, site.z(), y + 6) == placed; }));
    expectPiecesEqual(h, c);
    // A host load of the clean save: Resync; the client's modifications go at once (the removed block collides again,
    // the placed one is gone), then the new epoch's state arrives
    ASSERT_TRUE(h.tryLoad(clean).ok());
    ASSERT_TRUE(n.stepUntil([&] { return c.replication().epoch() == h.replication().epoch(); }));
    EXPECT_TRUE(c.pieces().empty());
    ASSERT_TRUE(n.stepUntil([&] { return pieceBelow(c, site.x(), site.z(), y + 6) == top; }));
    EXPECT_FALSE(pieceBelow(c, site.x() + 4, site.z(), y + 6).valid());
    EXPECT_TRUE(n.stepUntil([&] { return c.replication().chunkSync().allIndexed(); }));
    expectPiecesEqual(h, c);
}

// ---- the handshake
// ---------------------------------------------------------------------------------------------------

TEST(PieceNet, ProtocolSixAndThePiecesSchemaSection)
{
    // 6 since S30b (the pieces of ChunkSnapshot, the pieces section): a protocol-5 request is rejected
    EXPECT_EQ(kProtocolVersion, 6u);
    World host(pieceTestSetup());
    JoinRequest r = joinRequestOf(host);
    EXPECT_FALSE(checkJoinRequest(host, r).has_value());
    r.protocolVersion = 5;
    const auto reject = checkJoinRequest(host, r);
    ASSERT_TRUE(reject.has_value());
    EXPECT_EQ(reject->first, JoinRejectReason::ProtocolVersion);
    // Another piece type table (the torch with another mesh): the join is rejected naming the pieces section only
    NetPeers n(pieceTestSetup(), 1, {},
               [](WorldSetup& s, int peer)
               {
                   if (peer != 1) return;
                   s.pieceTypes = [](PieceTypeList& l)
                   {
                       l.add<BlockState>(kBlock, "test/block", "test/block", ContentTest::testBlockInfo());
                       l.add(kSlab, "test/slab", "test/slab", ContentTest::testSlabInfo());
                       l.add(kTorch, "test/torch", "test/block", ContentTest::testTorchInfo());
                   };
               });
    n.step(4);
    EXPECT_EQ(n.client().joinState(), JoinState::Rejected);
    EXPECT_NE(n.client().joinRejection().find("schema: pieces differ"), std::string::npos)
        << n.client().joinRejection();
}
