/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// Region levels over the network (docs/engine_design.md §13.2, §10.4; S27b of docs/stages/S27_far_content.plan.md):
// the RegionInterest / RegionSnapshot codecs, a streaming client's far nodes built from the host's region summaries
// against the host's own (bitwise), the summaries derived locally without streaming, the resends (coalesced, budgeted,
// partial), stale tickets and epochs, and the coarse terrain of far edits on a client.
//
// A host and one client over loopback (world_net_test_setup.h's NetPeers) on the far test setup (the test generator v3,
// a 32-chunk overworld at 2 m, farLevels 4) with streaming. Host and client share one ContentCache, so a far base is
// built once per process; the protocol tests call the client's view update once (its desired nodes are subscribed,
// nothing is built), the agreement tests use small far distances (D0 16 m, view distance 500 m). Records are injected
// on the host (ChunkRecords::injectForTests) in chunks the client does not hold: World::tombstone generates the chunk's
// full placement (test speed).

#include "saiga/engine/api/WorldApi.h"
#include "saiga/engine/content/ChunkRecords.h"
#include "saiga/engine/content/FarContentSystem.h"
#include "saiga/engine/content/FarSummary.h"
#include "saiga/engine/content/GenerationPipeline.h"
#include "saiga/engine/core/Log.h"
#include "saiga/engine/net/ClientRegionSync.h"
#include "saiga/engine/net/HostRegionSubscriptions.h"
#include "saiga/engine/net/RegionMessages.h"
#include "saiga/engine/net/Replication.h"
#include "saiga/engine/net/WireFormat.h"
#include "saiga/engine/sync/RecordingRenderSink.h"
#include "saiga/engine/terrain/TerrainSystem.h"

#include "gtest/gtest.h"

#include <chrono>
#include <cstring>

#include "far_test_setup.h"
#include "world_net_test_setup.h"

using namespace Saiga;
using namespace Saiga::Engine;
using namespace WorldNetTest;
using FarTest::chunk;
using FarTest::node;
using json11::Json;

namespace
{
const bool g_noEcho = (setLogEcho(false), true);

double nowSeconds()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// The far test setup (v3, 32 chunks, farLevels 4) with streaming and small residency radii; the shared far cache
WorldSetup farNetSetup(bool streaming, uint16_t version = 3)
{
    WorldSetup s       = FarTest::farTestSetup(version);
    s.config.streaming = streaming;
    for (SpaceTemplate& t : s.config.spaceTemplates)
    {
        t.simulationRadius = 32;
        t.fullRadius       = 32;
        t.prefetchMargin   = 0;
        t.unloadMargin     = 32;
    }
    s.config.network.regionResendSteps = 2;
    return s;
}

// The camera of the tests (D0 16, view distance 500 m: V(L) = 16 * 2^L, refined below V(L - 1) * 1.15): its level-0
// nodes are the chunks (8..9, 4..5), the level-1 node (1, 5, 2) lies 25 m east, the level-2 node (2, 2, 0) 50 m south,
// the level-3 node (3, 0, 0) 487 m west
const Vec3 kCam(2535, 50, 1074);

struct FarNet
{
    NetPeers n;
    RecordingRenderSink hostSink, clientSink;
    explicit FarNet(const WorldSetup& setup, const std::function<void(World& host)>& beforeJoin = {}, double d0 = 16,
                    double view = 500)
        : n(setup)
    {
        if (beforeJoin) beforeJoin(*n.host);
        for (World* w : {n.host.get(), &n.client()})
        {
            FarTest::attachView(*w, w == n.host.get() ? hostSink : clientSink);
            FarContentSettings f;
            f.fullDistance = d0;
            f.viewDistance = view;
            w->setFarContentSettings(f);
        }
    }
    World& host() { return *n.host; }
    World& client() { return n.client(); }
    FarContentSystem& far(World& w) { return w.farContentForUpdate(); }

    // The client's summaries of its desired nodes equal the host's, its level-0 chunks are synced, nothing is queued
    bool converged()
    {
        World& c = client();
        if (c.joinState() != JoinState::Joined || host().replication().regionSubscriptions().queuedSnapshots() > 0)
            return false;
        for (const RegionId& d : c.farContent().desiredNodes())
        {
            if (!c.farContent().inputsReady(d)) return false;
            if (d.level == 0) continue;
            const FarSummary* s = c.replication().regionSync().summary(d);
            const FarSummary h  = host().replication().regionSubscriptions().summaryOf(d);
            if (!s || s->runs != h.runs || s->states.size() != h.states.size()) return false;
            for (size_t i = 0; i < h.states.size(); ++i)
                if (!s->states[i].sameContent(h.states[i])) return false;
        }
        return true;
    }
    // Steps (with a budgeted client view update per step: its desired nodes) until converged
    bool sync(const Vec3& cam = kCam, int maxSteps = 120)
    {
        for (int i = 0; i < maxSteps; ++i)
        {
            far(client()).viewUpdate(0, cam, false);
            if (i > 0 && converged()) return true;
            n.step();
        }
        return converged();
    }
    bool complete(World& w, const Vec3& cam = kCam) { return far(w).viewUpdate(0, cam, true, nowSeconds() + 60); }
};

const RecordingRenderSink::InstanceSet* setOf(const RecordingRenderSink& sink, InstanceSetHandle h)
{
    return sink.instanceSet(h);
}

// Every installed node of the client equals the host's for the same camera: the same nodes, per set the region and the
// instance array bitwise (positions, rotations, scales incl. the tombstones' 0, meshes, flags, keys)
void expectSameNodes(FarNet& f, const Vec3& cam = kCam)
{
    ASSERT_TRUE(f.complete(f.host(), cam));
    ASSERT_TRUE(f.complete(f.client(), cam));
    const std::vector<RegionId> hostNodes   = f.host().farContent().installedNodes();
    const std::vector<RegionId> clientNodes = f.client().farContent().installedNodes();
    ASSERT_EQ(clientNodes, hostNodes);
    std::set<int> levels;
    for (const RegionId& id : hostNodes)
    {
        levels.insert(id.level);
        const auto hs = f.host().farContent().setsOf(id);
        const auto cs = f.client().farContent().setsOf(id);
        ASSERT_EQ(hs.size(), cs.size()) << "node L" << int(id.level) << " " << id.x << " " << id.z;
        for (size_t i = 0; i < hs.size(); ++i)
        {
            const auto* a = setOf(f.hostSink, hs[i]);
            const auto* b = setOf(f.clientSink, cs[i]);
            ASSERT_TRUE(a && b);
            EXPECT_EQ(a->region, b->region);
            ASSERT_EQ(a->instances.size(), b->instances.size())
                << "node L" << int(id.level) << " " << id.x << " " << id.z;
            EXPECT_EQ(
                std::memcmp(a->instances.data(), b->instances.data(), a->instances.size() * sizeof(StaticInstance)), 0)
                << "node L" << int(id.level) << " " << id.x << " " << id.z;
        }
    }
    EXPECT_EQ(levels, (std::set<int>{0, 1, 2, 3}));
}

// An injected record (host; a chunk the client does not hold; replaces the chunk's record, none: erased): the far
// nodes see it through the summaries
void injectRecord(World& h, const ChunkId& c, uint16_t version, std::vector<InstanceKey> keys, bool erase = false)
{
    std::sort(keys.begin(), keys.end());
    if (erase)
        h.contentRecordsForUpdate().erase(c);
    else
        h.contentRecordsForUpdate().set(c, version, std::move(keys));
    h.onRecordChanged(c);
}

Entity clientPlayer(World& host, const Vec3& p, uint8_t owner = 1)
{
    const Entity e           = StreamingTest::addPlayer(host, p, 0);
    host.get<Player>(e).peer = owner;
    host.setOwner(e, owner);
    return e;
}

InstanceKey key(uint32_t slot, uint32_t counter)
{
    InstanceKey k;
    k.generatorSlot = slot;
    k.counter       = counter;
    return k;
}

// A key the level-L node of the chunk holds (the first instances of its far base: counter < keptCount(v, slot, L))
InstanceKey heldKey(World& h, const ChunkId& c, int level, size_t i = 0)
{
    const std::shared_ptr<const FarBase> b = h.farContentForUpdate().farBaseNow(farNodeOf(c, level));
    const int32_t k                        = farNodeChunks(farNodeOf(c, level), 32).indexOf(c.x, c.z);
    const uint32_t first = b->chunkFirst[size_t(k)], last = b->chunkFirst[size_t(k) + 1];
    EXPECT_LT(first + i, last);
    return b->instances[std::min<size_t>(first + i, last - 1)].key;
}
}  // namespace

TEST(RegionMessages, RoundTripAndBounds)
{
    std::string error;
    // RegionInterest
    RegionInterestMessage in;
    in.epoch   = 3;
    in.space   = 1;
    in.removes = {{1, 2, 3}, {9, 0, 0}};
    in.adds    = {{{4, 5, 6}, 7}};
    std::vector<uint8_t> bytes;
    encodeRegionInterest(in, bytes);
    EXPECT_EQ(bytes.size(), 4u + 2 + 2 + 2 + 2 * 9 + 13);
    RegionInterestMessage out;
    ASSERT_TRUE(decodeRegionInterest(bytes.data(), bytes.size(), out, error)) << error;
    EXPECT_EQ(out.epoch, 3u);
    EXPECT_EQ(out.space, 1);
    EXPECT_EQ(out.removes, in.removes);
    ASSERT_EQ(out.adds.size(), 1u);
    EXPECT_EQ(out.adds[0].node, in.adds[0].node);
    EXPECT_EQ(out.adds[0].ticket, 7u);
    for (size_t cut = 0; cut < bytes.size(); ++cut) EXPECT_FALSE(decodeRegionInterest(bytes.data(), cut, out, error));
    std::vector<uint8_t> more = bytes;
    more.push_back(0);
    EXPECT_FALSE(decodeRegionInterest(more.data(), more.size(), out, error));
    // Levels 1..9 only, 1..1024 entries
    for (uint8_t level : {uint8_t(0), uint8_t(10)})
    {
        RegionInterestMessage bad = in;
        bad.adds[0].node.level    = level;
        bytes.clear();
        encodeRegionInterest(bad, bytes);
        EXPECT_FALSE(decodeRegionInterest(bytes.data(), bytes.size(), out, error)) << int(level);
        EXPECT_NE(error.find("level"), std::string::npos) << error;
    }
    for (size_t n : {size_t(0), size_t(1025)})
    {
        RegionInterestMessage bad;
        bad.removes.assign(n, {1, 0, 0});
        bytes.clear();
        encodeRegionInterest(bad, bytes);
        EXPECT_FALSE(decodeRegionInterest(bytes.data(), bytes.size(), out, error)) << n;
    }

    // The summary body: entries with revisions, tombstones and deltas (M 33)
    std::vector<FarChunkState> states(3);
    states[0].index      = 2;
    states[0].revision   = 5;
    states[0].version    = 3;
    states[0].tombstones = {key(0, 1), key(0, 700), key(1, 3)};
    states[1].index      = 7;
    states[1].revision   = 9;
    states[1].version    = 2;
    states[2].index      = 300;
    states[2].version    = 3;
    states[2].deltas.assign(33 * 33, 0);
    for (size_t i = 0; i < states[2].deltas.size(); ++i) states[2].deltas[i] = int32_t(i % 17) * 40 - 300;
    std::vector<uint8_t> body;
    ASSERT_TRUE(encodeFarSummary(states, body));
    std::vector<FarChunkState> decoded;
    ASSERT_TRUE(decodeFarSummary(body.data(), body.size(), true, 33, decoded, error)) << error;
    ASSERT_EQ(decoded.size(), 3u);
    for (size_t i = 0; i < 3; ++i)
    {
        EXPECT_TRUE(decoded[i].sameContent(states[i])) << i;
        EXPECT_EQ(decoded[i].revision, states[i].revision);
    }
    for (size_t cut = 0; cut < body.size(); cut += 5)
        EXPECT_FALSE(decodeFarSummary(body.data(), cut, true, 33, decoded, error)) << cut;
    EXPECT_FALSE(decodeFarSummary(body.data(), body.size(), true, 17, decoded, error)) << "another M";
    EXPECT_FALSE(decodeFarSummary(body.data(), body.size(), false, 33, decoded, error)) << "bytes left over";
    // Not ascending indices, keys not ascending
    {
        std::vector<FarChunkState> bad = states;
        std::swap(bad[0].index, bad[1].index);
        std::vector<uint8_t> b;
        encodeFarSummary(bad, b);
        EXPECT_FALSE(decodeFarSummary(b.data(), b.size(), true, 33, decoded, error));
        bad               = states;
        bad[0].tombstones = {key(0, 5), key(0, 5)};
        b.clear();
        encodeFarSummary(bad, b);
        EXPECT_FALSE(decodeFarSummary(b.data(), b.size(), true, 33, decoded, error));
        EXPECT_NE(error.find("ascending"), std::string::npos) << error;
    }

    // RegionSnapshot: a zstd body (above 1 KB), the flags, unknown bits
    RegionSnapshotMessage m;
    m.partial   = true;
    m.hasDeltas = true;
    m.epoch     = 4;
    m.ticket    = 11;
    m.node      = node(2, 3, 1, 0);
    m.body      = body;
    bytes.clear();
    encodeRegionSnapshot(m, bytes);
    EXPECT_NE(bytes[0] & kRegionZstd, 0) << "a body of " << body.size() << " bytes is compressed";
    EXPECT_LT(bytes.size(), body.size());
    RegionSnapshotMessage d;
    ASSERT_TRUE(decodeRegionSnapshot(bytes.data(), bytes.size(), d, error)) << error;
    EXPECT_TRUE(d.partial);
    EXPECT_TRUE(d.hasDeltas);
    EXPECT_EQ(d.epoch, 4u);
    EXPECT_EQ(d.ticket, 11u);
    EXPECT_EQ(d.node, m.node);
    EXPECT_EQ(d.body, body);
    for (uint8_t bit : {uint8_t(kRegionFarBases), uint8_t(16), uint8_t(128)})
    {
        std::vector<uint8_t> f = bytes;
        f[0] |= bit;
        EXPECT_FALSE(decodeRegionSnapshot(f.data(), f.size(), d, error)) << int(bit);
    }
    std::vector<uint8_t> corrupt = bytes;
    corrupt[20] ^= 0xFF;  // the zstd frame magic (a 20-byte header)
    EXPECT_FALSE(decodeRegionSnapshot(corrupt.data(), corrupt.size(), d, error));
    m.node.level = 0;
    std::vector<uint8_t> level0;
    encodeRegionSnapshot(m, level0);
    EXPECT_FALSE(decodeRegionSnapshot(level0.data(), level0.size(), d, error));
}

// The S27b acceptance test: a streaming client's view camera 2.5 km from its player; host edits (a terrain edit in a
// far node, tombstones in level-1..3 nodes, a record at another placement version); after the sync every installed
// node of the client equals the host's for the same camera (bitwise), the level-0 sets of the held chunks too; again
// after further edits (partial resends) and after a host load (Resync)
TEST(FarNet, HostAndClientAgree)
{
    // The host is pinned at v2 (a v2 world's save) with placement v3 current: a record at v2 is valid; the client
    // adopts the pins at the join
    std::vector<uint8_t> v2Save;
    {
        WorldSetup s = farNetSetup(true, 2);
        World v2(s);
        v2Save = v2.save();
    }
    FarNet f(farNetSetup(true), [&](World& h) { ASSERT_TRUE(h.tryLoad(v2Save).ok()); });
    World& h = f.host();
    World& c = f.client();
    ASSERT_EQ(h.generation().space(0).pinned, 2);
    clientPlayer(h, Vec3(kCam.x() + 2500, 0, kCam.z()));
    ASSERT_TRUE(f.n.stepUntil([&] { return c.joinState() == JoinState::Joined; })) << c.joinRejection();
    EXPECT_EQ(c.generation().space(0).pinned, 2);
    ASSERT_TRUE(f.sync());
    expectSameNodes(f);
    EXPECT_GT(c.replication().regionSync().subscribedCount(), 3u);
    EXPECT_FALSE(c.replication().regionSync().heldChunks().empty());
    // world_status.net.regions of both sides
    {
        const ApiResult cs = WorldApi(c).call("world_status", Json::object{});
        const ApiResult hs = WorldApi(h).call("world_status", Json::object{});
        ASSERT_TRUE(cs.ok && hs.ok);
        EXPECT_EQ(cs.value["net"]["regions"]["subscribed"].number_value(),
                  double(c.replication().regionSync().subscribedCount()));
        EXPECT_EQ(cs.value["net"]["regions"]["received"], cs.value["net"]["regions"]["subscribed"]);
        EXPECT_GT(cs.value["net"]["regions"]["held_chunks"].number_value(), 0);
        EXPECT_EQ(hs.value["net"]["regions"]["subscribed"], cs.value["net"]["regions"]["subscribed"]);
        EXPECT_GT(hs.value["net"]["regions"]["bytes"].number_value(), 0);
        EXPECT_EQ(hs.value["net"]["regions"]["queued"].number_value(), 0);
    }

    // Edits in the far nodes: tombstones in a level-1, -2 and -3 node, a record at v2 in the level-3 node, a terrain
    // edit in a level-2 node (its rocks re-snap by Δ_2, its trees are tombstoned on edit)
    std::map<int, RegionId> byLevel;
    for (const RegionId& id : c.farContent().installedNodes()) byLevel.emplace(id.level, id);
    ASSERT_EQ(byLevel.size(), 4u);
    auto someChunk = [&](const RegionId& n, int i)
    {
        const FarNodeChunks nc = farNodeChunks(n, 32);
        return chunk(nc.x0 + i % nc.nx, nc.z0 + (i / nc.nx) % nc.nz);
    };
    const ChunkId t1 = someChunk(byLevel[1], 1), t2 = someChunk(byLevel[2], 5), t3 = someChunk(byLevel[3], 9);
    injectRecord(h, t1, 3, {heldKey(h, t1, 1), heldKey(h, t1, 1, 3)});
    injectRecord(h, t2, 3, {heldKey(h, t2, 2)});
    injectRecord(h, t3, 3, {heldKey(h, t3, 3), heldKey(h, t3, 3, 1)});
    injectRecord(h, someChunk(byLevel[1], 2), 2, {});
    const ChunkId edited = someChunk(byLevel[2], 10);
    h.editTerrain(0, raiseBrush(edited.x * 256.0 + 128, edited.z * 256.0 + 128, 30, 4));
    ASSERT_TRUE(h.terrainEdits().hasDeltas(edited));
    ASSERT_TRUE(f.sync());
    expectSameNodes(f);
    // Not vacuous: the client's level-3 node hides the two tombstones, its level-1 node holds a v2 chunk
    {
        int hidden = 0;
        for (InstanceSetHandle hs : c.farContent().setsOf(byLevel[3]))
            for (const StaticInstance& si : f.clientSink.instanceSet(hs)->instances) hidden += si.scale == 0.0f;
        EXPECT_GE(hidden, 2);
        const auto& versions = c.farContent().baseOf(byLevel[1])->versions;
        EXPECT_NE(std::find(versions.begin(), versions.end(), uint16_t(2)), versions.end());
    }
    const uint64_t resent = h.replication().regionSubscriptions().stats().resent;
    EXPECT_GT(resent, 0u);
    // The level-2 node shows the edit's deltas (its summary holds them on the client)
    const FarSummary* s2 = c.replication().regionSync().summary(farNodeOf(edited, 2));
    ASSERT_TRUE(s2);
    const FarChunkState* e2 = s2->find(farNodeChunks(farNodeOf(edited, 2), 32).indexOf(edited.x, edited.z));
    ASSERT_TRUE(e2);
    EXPECT_FALSE(e2->deltas.empty());

    // Further edits: partial resends
    injectRecord(h, t2, 3, {heldKey(h, t2, 2), heldKey(h, t2, 2, 2)});
    injectRecord(h, t1, 3, {}, true);
    h.editTerrain(0, raiseBrush(edited.x * 256.0 + 100, edited.z * 256.0 + 160, 20, 2));
    ASSERT_TRUE(f.sync());
    expectSameNodes(f);
    EXPECT_GT(h.replication().regionSubscriptions().stats().resent, resent);

    // A host load (Resync): the client drops its summaries and far nodes, subscribes again in the new epoch
    const uint32_t epoch = h.replication().epoch();
    ASSERT_TRUE(h.tryLoad(h.save()).ok());
    EXPECT_EQ(h.replication().epoch(), epoch + 1);
    ASSERT_TRUE(f.sync());
    EXPECT_EQ(c.replication().epoch(), epoch + 1);
    expectSameNodes(f);
    EXPECT_EQ(c.netStats().rejected, 0u);
    EXPECT_EQ(h.netStats().rejected, 0u);
}

// A client of a world without streaming holds every chunk's state (the `all` subscription, S26 D19): it derives its
// summaries locally, sends no RegionInterest, and its nodes equal the host's
// Regression (CodeRabbit #98 round 2): installed nodes that are no longer desired filled maxRegionsPerPeer, so their
// desired replacement was never subscribed and never built (the installed ones stay until it is). With a cap that
// fits either view but not both, a move that coarsens part of the view still converges: the installed children's
// subscriptions give way and keep their summaries until the swap
TEST(FarNet, ReplacementSubscribedAtTheCap)
{
    // 100 m east: nodes refine and coarsen around the old view (5 desired nodes of levels >= 1 before, 6 after; the
    // installed children of a coarsened area wait for their desired parent). Without the eviction this stalls
    const Vec3 far = kCam + Vec3(100, 0, 0);
    size_t a = 0, b = 0;
    {
        FarNet probe(farNetSetup(true));
        for (const RegionId& id : probe.far(probe.client()).select(0, kCam)) a += id.level > 0;
        for (const RegionId& id : probe.far(probe.client()).select(0, far)) b += id.level > 0;
    }
    WorldSetup s                       = farNetSetup(true);
    s.config.network.maxRegionsPerPeer = std::max(a, b);
    FarNet f(s);
    World& c = f.client();
    ASSERT_TRUE(f.n.stepUntil([&] { return c.joinState() == JoinState::Joined; }));
    ASSERT_TRUE(f.sync(kCam));
    ASSERT_TRUE(f.sync(far, 400)) << "the far view's summaries arrive";
    ASSERT_TRUE(f.complete(c, far));
    for (const RegionId& d : f.far(c).desiredNodes())
    {
        if (d.level == 0) continue;
        EXPECT_TRUE(f.far(c).installed(d)) << int(d.level) << " " << d.x << " " << d.z;
    }
}

TEST(FarNet, AgreeWithoutStreaming)
{
    FarNet f(farNetSetup(false));
    World& h = f.host();
    World& c = f.client();
    ASSERT_TRUE(f.n.stepUntil([&] { return c.joinState() == JoinState::Joined; }));
    // Records before the client indexed the space: they come with the index's snapshots
    const ChunkId t = chunk(10, 5);
    injectRecord(h, t, 3, {key(0, 0), key(0, 1)});
    ASSERT_TRUE(f.n.stepUntil([&] { return c.replication().chunkSync().allIndexed() && c.chunkRecord(t); }));
    f.far(c).viewUpdate(0, kCam, false);
    f.n.step(3);
    EXPECT_EQ(c.replication().regionSync().stats().interestMessages, 0u);
    EXPECT_EQ(c.replication().regionSync().subscribedCount(), 0u);
    EXPECT_TRUE(c.replication().regionSync().heldChunks().empty());
    expectSameNodes(f);
}

// Resends: a changed subscribed node is resent once regionResendSteps passed since its last send (changes in between
// coalesce); the snapshots of a step stay within regionSnapshotBytesPerStep (at least one per step)
TEST(FarNet, ResendIsCoalescedAndBudgeted)
{
    WorldSetup s                                = farNetSetup(true);
    s.config.network.regionSnapshotBytesPerStep = 1;
    s.config.network.regionResendSteps          = 5;
    FarNet f(s);
    World& h = f.host();
    World& c = f.client();
    ASSERT_TRUE(f.n.stepUntil([&] { return c.joinState() == JoinState::Joined; }));
    // One view update: the desired nodes are subscribed (nothing is built)
    f.far(c).viewUpdate(0, kCam, false);
    const HostRegionSubscriptions& subs = h.replication().regionSubscriptions();
    size_t subscribed                   = 0;
    ASSERT_TRUE(f.n.stepUntil(
        [&]
        {
            subscribed = subs.subscribedCount(1);
            return subscribed > 3;
        }));
    // The budget: one full snapshot per step
    uint64_t sent = subs.stats().sent;
    for (int i = 0; i < 64 && subs.queuedSnapshots() > 0; ++i)
    {
        f.n.step();
        EXPECT_LE(subs.stats().sent, sent + 1);
        sent = subs.stats().sent;
    }
    EXPECT_EQ(subs.queuedSnapshots(), 0u);
    EXPECT_EQ(sent, subscribed);
    f.n.step(6);
    // Three changes of one node in three steps: the first is resent at once, the other two together 5 steps later
    RegionId n;
    for (const RegionId& d : c.farContent().desiredNodes())
        if (d.level == 2) n = d;
    ASSERT_EQ(n.level, 2);
    const FarNodeChunks nc  = farNodeChunks(n, 32);
    const uint64_t resent0  = subs.stats().resent;
    const uint64_t applied0 = c.replication().regionSync().stats().partialsApplied;
    for (int i = 0; i < 3; ++i)
    {
        injectRecord(h, chunk(nc.x0 + i, nc.z0), 3, {key(0, uint32_t(i))});
        f.n.step();
    }
    EXPECT_EQ(subs.stats().resent, resent0 + 1);
    f.n.step(2);
    EXPECT_EQ(subs.stats().resent, resent0 + 1) << "coalesced: within regionResendSteps of the last send";
    f.n.step(4);
    EXPECT_EQ(subs.stats().resent, resent0 + 2);
    f.n.step(8);
    EXPECT_EQ(subs.stats().resent, resent0 + 2);
    EXPECT_EQ(c.replication().regionSync().stats().partialsApplied, applied0 + 2);
    EXPECT_TRUE(f.converged());
}

// One edited chunk of 50: the partial resend carries only that chunk (its size), the client's summary equals the host's
TEST(FarNet, PartialResendCarriesOnlyChangedChunks)
{
    FarNet f(farNetSetup(true));
    World& h = f.host();
    World& c = f.client();
    ASSERT_TRUE(f.n.stepUntil([&] { return c.joinState() == JoinState::Joined; }));
    // The level-3 node (3, 0, 0) (64 chunks) is desired from kCam: 50 of its chunks with a tombstone each
    const RegionId n3 = node(3, 0, 0);
    for (int i = 0; i < 50; ++i) injectRecord(h, chunk(i % 8, i / 8), 3, {key(0, uint32_t(i))});
    f.far(c).viewUpdate(0, kCam, false);
    const auto& desired = c.farContent().desiredNodes();
    ASSERT_NE(std::find(desired.begin(), desired.end(), n3), desired.end());
    const HostRegionSubscriptions& subs = h.replication().regionSubscriptions();
    ASSERT_TRUE(f.n.stepUntil([&] { return c.replication().regionSync().summary(n3) && subs.queuedSnapshots() == 0; }));
    EXPECT_EQ(c.replication().regionSync().summary(n3)->states.size(), 50u);
    // The full snapshot's size: its bytes
    const size_t fullBytes = [&]
    {
        RegionSnapshotMessage m;
        std::vector<uint8_t> b;
        m.node      = n3;
        m.hasDeltas = encodeFarSummary(subs.summaryOf(n3).states, m.body);
        encodeRegionSnapshot(m, b);
        return b.size();
    }();
    f.n.step(4);
    const uint64_t bytes0 = subs.stats().bytes, resent0 = subs.stats().resent;
    injectRecord(h, chunk(3, 2), 3, {key(0, 19), key(1, 4)});
    f.n.step(4);
    ASSERT_EQ(subs.stats().resent, resent0 + 1);
    const uint64_t partialBytes = subs.stats().bytes - bytes0;
    EXPECT_LT(partialBytes * 10, fullBytes) << "partial " << partialBytes << " bytes, full " << fullBytes;
    EXPECT_LT(partialBytes, 64u);
    EXPECT_TRUE(f.converged());
    const FarSummary* s = c.replication().regionSync().summary(n3);
    ASSERT_TRUE(s);
    const FarChunkState* e = s->find(2 * 8 + 3);
    ASSERT_TRUE(e);
    EXPECT_EQ(e->tombstones, (std::vector<InstanceKey>{key(0, 19), key(1, 4)}));
    // A chunk whose record goes: the partial entry removes it
    injectRecord(h, chunk(0, 0), 3, {}, true);
    f.n.step(4);
    EXPECT_TRUE(f.converged());
    EXPECT_EQ(c.replication().regionSync().summary(n3)->find(0), nullptr);
    EXPECT_EQ(c.replication().regionSync().summary(n3)->states.size(), 49u);
}

// A snapshot of another ticket (a node subscribed again) or another epoch (a host load in flight) is dropped; a partial
// snapshot before its full one too
TEST(FarNet, StaleTicketOrEpochDropped)
{
    FarNet f(farNetSetup(true));
    World& c = f.client();
    ASSERT_TRUE(f.n.stepUntil([&] { return c.joinState() == JoinState::Joined; }));
    f.far(c).viewUpdate(0, kCam, false);
    ASSERT_TRUE(f.n.stepUntil([&] { return c.replication().regionSync().receivedCount() > 0; }));
    ClientRegionSync& sync = c.replication().regionSync();
    RegionId n;
    for (const RegionId& d : c.farContent().desiredNodes())
        if (d.level > 0 && sync.summary(d)) n = d;
    ASSERT_GT(n.level, 0);
    const uint32_t ticket = sync.ticket(n);
    auto deliver          = [&](uint32_t epoch, uint32_t t, bool partial, const std::vector<FarChunkState>& states)
    {
        RegionSnapshotMessage m;
        m.epoch     = epoch;
        m.ticket    = t;
        m.node      = n;
        m.partial   = partial;
        m.hasDeltas = encodeFarSummary(states, m.body);
        std::vector<uint8_t> b;
        encodeRegionSnapshot(m, b);
        sync.onSnapshot(0, b.data(), b.size());
    };
    FarChunkState st;
    st.index             = 0;
    st.version           = 3;
    st.revision          = 99;
    st.tombstones        = {key(0, 0)};
    const uint64_t stale = sync.stats().snapshotsStale;
    deliver(c.replication().epoch(), ticket + 1000, true, {st});
    EXPECT_EQ(sync.stats().snapshotsStale, stale + 1);
    deliver(c.replication().epoch() + 1, ticket, true, {st});
    EXPECT_EQ(sync.stats().snapshotsStale, stale + 1) << "another epoch is dropped without counting";
    EXPECT_EQ(sync.summary(n)->find(0), nullptr);
    // The current ticket applies
    deliver(c.replication().epoch(), ticket, true, {st});
    ASSERT_NE(sync.summary(n)->find(0), nullptr);
    EXPECT_EQ(sync.summary(n)->find(0)->tombstones, st.tombstones);
    // A tombstone the node does not hold (counter >= keptCount at its level) is rejected input; nothing applies
    const uint64_t rejected = c.netStats().rejected;
    FarChunkState bad       = st;
    bad.index               = 1;
    bad.tombstones          = {key(0, 16383)};
    deliver(c.replication().epoch(), ticket, true, {bad});
    EXPECT_EQ(c.netStats().rejected, rejected + 1);
    EXPECT_EQ(sync.summary(n)->find(1), nullptr);
    // A partial snapshot of a node without its full one: a node not subscribed is stale
    RegionId other = n;
    other.x += 1;
    if (!sync.subscribed(other))
    {
        n = other;
        deliver(c.replication().epoch(), ticket, true, {st});
        EXPECT_EQ(sync.stats().snapshotsStale, stale + 2);
    }
}

// The coarse terrain of a far edit on a streaming client (H12): the level-2 tiles and the pyramid over the edited chunk
// equal the host's (the summary's samples coincide with theirs); after the edit is undone the client's tiles follow
TEST(FarNet, ClientCoarseTerrainShowsFarEdits)
{
    FarNet f(farNetSetup(true));
    World& h = f.host();
    World& c = f.client();
    ASSERT_TRUE(f.n.stepUntil([&] { return c.joinState() == JoinState::Joined; }));
    // The edit in a chunk of the level-1 node (1, 5, 2) east of kCam (not held)
    const ChunkId edited = chunk(10, 4);
    h.editTerrain(0, raiseBrush(edited.x * 256.0 + 128, edited.z * 256.0 + 140, 40, 6));
    ASSERT_TRUE(h.terrainEdits().hasDeltas(edited));
    ASSERT_TRUE(f.sync());
    ASSERT_EQ(c.replication().chunkSync().state(edited), ClientChunkSync::State::None);
    // The finest summary of the edited chunk
    int finest = 99;
    for (int l = 1; l <= 4; ++l)
        if (c.replication().regionSync().summary(farNodeOf(edited, l))) finest = std::min(finest, l);
    ASSERT_LE(finest, 2);
    for (World* w : {&h, &c}) ASSERT_TRUE(w->terrain().completeView(0, kCam));
    const RecordingRenderSink& hs = f.hostSink;
    const RecordingRenderSink& cs = f.clientSink;
    int compared                  = 0;
    for (const auto& [r, tile] : hs.terrainTiles())
    {
        if (r.level < finest) continue;
        const int64_t span = int64_t(1) << r.level;
        if (edited.x < r.x * span || edited.x >= (r.x + 1) * span || edited.z < r.z * span ||
            edited.z >= (r.z + 1) * span)
            continue;
        auto ct = cs.terrainTiles().find(r);
        ASSERT_NE(ct, cs.terrainTiles().end()) << "tile L" << int(r.level);
        EXPECT_EQ(*ct->second.heights, *tile.heights) << "tile L" << int(r.level) << " " << r.x << " " << r.z;
        compared++;
    }
    EXPECT_GT(compared, 0);
    // The pyramid (32 m) over the edited chunk
    ASSERT_TRUE(hs.terrainPyramid() && cs.terrainPyramid());
    const int P = hs.terrainLayout().pyramidSamplesPerSide();
    int differ = 0, edits = 0;
    for (int k = edited.z * 8; k <= edited.z * 8 + 8; ++k)
        for (int i = edited.x * 8; i <= edited.x * 8 + 8; ++i)
        {
            const size_t idx = size_t(k) * size_t(P) + size_t(i);
            differ += (*hs.terrainPyramid()->heights)[idx] != (*cs.terrainPyramid()->heights)[idx];
            edits += h.terrainEdits().delta(0, i * 16, k * 16) != 0;
        }
    EXPECT_GT(edits, 0);
    EXPECT_EQ(differ, 0);
}
