/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// S27d (docs/stages/S27_far_content.plan.md, H16; docs/engine_design.md §15.3): retiring a placement version. The test
// generator (content_test_generator.h) behind a wrapper with a retirement and a counter of the calls of candidate() and
// grassMask() below version 2 (the code a build "no longer has"): a v1 build saves records at v1, a {storeBelow 2,
// callableFrom 1} build converts them into stored bases in the background, a {2, 2} build loads them without the code.
// The worlds are the far test setup's (a 32-chunk overworld at 2 m); the records are six tombstoned chunks of region 0.

#include "saiga/core/util/env.h"
#include "saiga/core/util/string_to_path.h"
#include "saiga/engine/api/WorldApi.h"
#include "saiga/engine/content/FarBaseBuilder.h"
#include "saiga/engine/content/FarSummary.h"
#include "saiga/engine/content/GeneratorList.h"
#include "saiga/engine/content/StoredBaseCodec.h"
#include "saiga/engine/content/StoredBaseConversion.h"
#include "saiga/engine/content/StoredBases.h"
#include "saiga/engine/net/ChunkMessages.h"
#include "saiga/engine/net/JoinCheck.h"
#include "saiga/engine/net/JoinMessages.h"
#include "saiga/engine/net/RegionMessages.h"
#include "saiga/engine/net/Varint.h"
#include "saiga/engine/net/WireFormat.h"
#include "saiga/engine/save/ChunkRecordCodec.h"
#include "saiga/engine/save/MemorySaveFileSystem.h"
#include "saiga/engine/save/SaveDiff.h"
#include "saiga/engine/save/SaveDirectory.h"
#include "saiga/engine/save/SaveReader.h"
#include "saiga/saiga_buildconfig.h"

#include "gtest/gtest.h"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>

#include "far_test_setup.h"
#include "world_net_test_setup.h"

using namespace Saiga;
using namespace Saiga::Engine;

namespace
{
// The calls of candidate() and grassMask() below version 2 (every world of the process)
std::atomic<uint64_t> g_retiredCalls{0};

class RetiringGenerator final : public Generator
{
   public:
    RetiringGenerator(uint16_t maxVersion, GeneratorRetirement r) : inner(maxVersion), r(r) {}
    const char* name() const override { return inner.name(); }
    uint16_t version() const override { return inner.version(); }
    std::vector<GeneratorSlot> slots() const override { return inner.slots(); }
    void plan(uint16_t version, WorldPlan& plan) const override { inner.plan(version, plan); }
    int32_t height(uint16_t version, const WorldPlan& plan, int64_t x, int64_t z) const override
    {
        return inner.height(version, plan, x, z);
    }
    bool candidate(uint16_t version, const WorldPlan& plan, ChunkId chunk, uint32_t slot, uint32_t counter,
                   Candidate& out) const override
    {
        if (version < 2) g_retiredCalls++;
        return inner.candidate(version, plan, chunk, slot, counter, out);
    }
    uint32_t candidatesPerChunk(uint32_t slot) const override { return inner.candidatesPerChunk(slot); }
    uint32_t keptCount(uint16_t version, uint32_t slot, int level) const override
    {
        return inner.keptCount(version, slot, level);
    }
    void grassMask(uint16_t version, const WorldPlan& plan, ChunkId chunk, GrassMask& out) const override
    {
        if (version < 2) g_retiredCalls++;
        inner.grassMask(version, plan, chunk, out);
    }
    GrassEditRule grassEditRule() const override { return inner.grassEditRule(); }
    GeneratorRetirement retirement() const override { return r; }

   private:
    ContentTest::TestTerrainGenerator inner;
    GeneratorRetirement r;
};

template <uint16_t MaxVersion, uint16_t StoreBelow, uint16_t CallableFrom>
void registerRetiring(GeneratorList& l)
{
    GeneratorRetirement r;
    r.storeBelow   = StoreBelow;
    r.callableFrom = CallableFrom;
    l.add(ContentTest::kTestTerrainGenerator, std::make_shared<RetiringGenerator>(MaxVersion, r));
    l.add(ContentTest::kTestDungeonGenerator,
          std::make_shared<AuthoredSpaceGenerator>("test_dungeon", "test_dungeon_rooms", 1));
}

using Register = void (*)(GeneratorList&);
// The builds: v1 (the save's), the converting one, the one without the v1 code, one that retires nothing
const Register kV1Build        = registerRetiring<1, 0, 1>;
const Register kConvertBuild   = registerRetiring<2, 2, 1>;
const Register kNoCodeBuild    = registerRetiring<2, 2, 2>;
const Register kNoRetiredBuild = registerRetiring<2, 0, 1>;

// One cache per build for the tests that count nothing (a cache serves one generator build); fresh: a new one
std::shared_ptr<ContentCache> cacheOf(Register r, bool fresh = false)
{
    static std::map<Register, std::shared_ptr<ContentCache>> caches;
    if (fresh) return std::make_shared<ContentCache>();
    std::shared_ptr<ContentCache>& c = caches[r];
    if (!c) c = std::make_shared<ContentCache>();
    return c;
}

WorldSetup setupOf(Register r, bool freshCache = false)
{
    WorldSetup s = FarTest::farTestSetup(2, 2, 256, cacheOf(r, freshCache));
    s.generators = r;
    return s;
}

ChunkId chunkAt(int32_t x, int32_t z)
{
    return FarTest::chunk(x, z);
}

// The recorded chunks (region 0; the level-1 node (1, 1) holds the first four)
const std::vector<ChunkId>& recordedChunks()
{
    static const std::vector<ChunkId> c = {chunkAt(2, 2), chunkAt(3, 2), chunkAt(2, 3),
                                           chunkAt(3, 3), chunkAt(6, 2), chunkAt(9, 5)};
    return c;
}

std::vector<uint8_t> readFile(const std::string& path)
{
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// A v1 world with one tombstone in each recorded chunk (records at v1, no stored bases)
const std::vector<uint8_t>& v1Save()
{
    static const std::vector<uint8_t> blob = []()
    {
        World a(setupOf(kV1Build));
        for (const ChunkId& c : recordedChunks())
        {
            const auto p = a.generation().chunkPlacement(c, 1);
            SAIGA_ASSERT(!p->instances.empty());
            a.tombstone(c, p->instances.front().key);
        }
        a.step();
        return a.save();
    }();
    return blob;
}

// The bound of the waits for the conversion's pool jobs: it only ends a hang. complete() runs the jobs on the caller
// until none is left; a short bound failed with correct code on a loaded CI runner (10 s:
// Retirement.LoadStoresBasesOnce on Windows)
constexpr double kWaitSeconds = 120;

bool converted(World& w)
{
    return w.storedBaseConversionForUpdate().complete(kWaitSeconds);
}

// The converting build's world after the conversion of v1Save (its save has BASE)
const std::vector<uint8_t>& convertedSave()
{
    static const std::vector<uint8_t> blob = []()
    {
        World b(setupOf(kConvertBuild));
        const LoadResult r = b.tryLoad(v1Save());
        SAIGA_ASSERT(r.ok(), r.error);
        SAIGA_ASSERT(converted(b));
        return b.save();
    }();
    return blob;
}

// The generated v1 placement of a recorded chunk (the reference of the stored bases): generated once by a v1 world that
// is gone afterwards (immutable data, no shared World; CodeRabbit)
std::shared_ptr<const ChunkPlacement> v1Placement(const ChunkId& c)
{
    static const std::map<ChunkId, std::shared_ptr<const ChunkPlacement>> placements = []()
    {
        std::map<ChunkId, std::shared_ptr<const ChunkPlacement>> m;
        World a(setupOf(kV1Build));
        for (const ChunkId& x : recordedChunks()) m[x] = a.generation().chunkPlacement(x, 1);
        return m;
    }();
    auto it = placements.find(c);
    SAIGA_ASSERT(it != placements.end(), "v1Placement: a recorded chunk");
    return it->second;
}

// The retired calls before a measurement, after the lazy references (the saves and the v1 placements generate with the
// v1 code; CodeRabbit: a test run alone counted their first use)
uint64_t retiredCallsBaseline()
{
    convertedSave();
    v1Placement(recordedChunks()[0]);
    return g_retiredCalls;
}

bool samePlacement(const ChunkPlacement& a, const ChunkPlacement& b)
{
    if (a.instances.size() != b.instances.size() || a.grass.size != b.grass.size ||
        a.grass.density != b.grass.density || a.hashes.total != b.hashes.total ||
        a.placementVersion != b.placementVersion || a.pinnedVersion != b.pinnedVersion)
        return false;
    for (size_t i = 0; i < a.instances.size(); ++i)
    {
        const TierOneInstance &x = a.instances[i], &y = b.instances[i];
        if (!(x.key == y.key) || x.meshSlot != y.meshSlot || x.x != y.x || x.z != y.z || x.y != y.y || x.yaw != y.yaw ||
            x.scale != y.scale || x.flags != y.flags)
            return false;
    }
    return true;
}

ChunkPlacement storedPlacement(const World& w, const ChunkId& c, uint16_t version = 1)
{
    ChunkPlacement p;
    EXPECT_TRUE(w.storedBases().placement(c, version, p));
    return p;
}

bool hasStoredBases(const std::vector<uint8_t>& blob)
{
    ParsedSave p;
    std::string e;
    return parseSave(blob, p, e) && p.storedBases.has_value();
}
}  // namespace

// ---- the interface

TEST(Retirement, RegistrationChecks)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    const std::vector<SpaceTemplate> t = ContentTest::contentTestTemplates();
    EXPECT_DEATH(makeGeneratorList(registerRetiring<2, 3, 1>, t), "retirement storeBelow 3, callableFrom 1");
    EXPECT_DEATH(makeGeneratorList(registerRetiring<2, 1, 2>, t), "retirement storeBelow 1, callableFrom 2");
    EXPECT_DEATH(makeGeneratorList(registerRetiring<2, 0, 2>, t), "retirement storeBelow 0, callableFrom 2");
    // Valid: nothing retired, a callable retired version, the code gone
    EXPECT_EQ(makeGeneratorList(kNoRetiredBuild, t).find(1)->retirement.storeBelow, 0);
    EXPECT_EQ(makeGeneratorList(kConvertBuild, t).find(1)->retirement.storeBelow, 2);
    EXPECT_EQ(makeGeneratorList(kNoCodeBuild, t).find(1)->retirement.callableFrom, 2);
}

TEST(Retirement, CurrentBelowStoreBelowIsRefused)
{
    // Pins can set a world's current placement version lower (record-less chunks would all be retired)
    WorldSetup s = setupOf(kConvertBuild);
    GenerationPins pins;
    pins.pinned["test_terrain"]  = 1;
    pins.current["test_terrain"] = 1;
    ContentCache cache;
    const GenerationPlans plans = GenerationPipeline::build(s, pins, cache);
    ASSERT_TRUE(plans.ok()) << plans.error;
    const std::string error = GenerationPipeline::checkRetirement(plans);
    EXPECT_NE(error.find("current placement version 1 is retired"), std::string::npos) << error;
    pins.current["test_terrain"] = 2;
    EXPECT_TRUE(GenerationPipeline::checkRetirement(GenerationPipeline::build(s, pins, cache)).empty());
}

// Regression (CodeRabbit): a client's base of a newer retired version replaced the one a running residency job of the
// old version still needed; the old one stays readable by its version (not counted or saved) until clear / replace
TEST(Retirement, SupersededStoredBaseStaysReadable)
{
    const ChunkId c     = recordedChunks()[0];
    ChunkPlacement p1   = *v1Placement(c);
    ChunkPlacement p3   = p1;
    p3.placementVersion = 3;
    p3.hashes.total     = hashTotal(c, p3.pinnedVersion, 3, p3.hashes);
    StoredBases bases;
    bases.set(c, makeStoredBase(p1));
    bases.set(c, makeStoredBase(p3));
    EXPECT_EQ(bases.count(), 1u);
    EXPECT_EQ(bases.supersededCount(), 1u);
    EXPECT_EQ(bases.all().begin()->second.version, 3);
    ChunkPlacement out;
    ASSERT_TRUE(bases.placement(c, 1, out));
    EXPECT_TRUE(samePlacement(out, p1));
    ASSERT_TRUE(bases.placement(c, 3, out));
    EXPECT_EQ(out.placementVersion, 3);
    // Back to version 1: the current entry again, version 3 superseded
    bases.set(c, makeStoredBase(p1));
    EXPECT_EQ(bases.supersededCount(), 1u);
    EXPECT_TRUE(bases.placement(c, 3, out));
    // A load's replace (round 2): the previous entries stay readable by version for the jobs of the previous plans
    StoredBases::Map none;
    bases.replace(none);
    EXPECT_EQ(bases.count(), 0u);
    EXPECT_TRUE(bases.placement(c, 1, out));
    bases.clear();
    EXPECT_FALSE(bases.placement(c, 1, out));
    EXPECT_FALSE(bases.placement(c, 3, out));
}

// Regression (CodeRabbit): the raw (uncompressed) body of a chunk snapshot was not checked against the body limit
TEST(Retirement, ChunkSnapshotRawBodyLimit)
{
    std::vector<uint8_t> bytes;
    ChunkSnapshotMessage m;
    m.chunk.space = 0;
    encodeChunkSnapshot(m, bytes);
    // An incompressible body above 8 MB without a base: refused
    std::vector<uint8_t> big = bytes;
    uint64_t x               = 1;
    for (size_t i = 0; i < kMaxChunkSnapshotBody + 1; ++i)
    {
        x = x * 6364136223846793005ull + 1442695040888963407ull;
        big.push_back(uint8_t(x >> 56));
    }
    ChunkSnapshotMessage got;
    std::string error;
    EXPECT_FALSE(decodeChunkSnapshot(big.data(), big.size(), got, error));
    EXPECT_NE(error.find("above the limit"), std::string::npos) << error;
}

TEST(Retirement, StoredBaseCodecRoundTripAndBounds)
{
    const ChunkId c = recordedChunks()[0];
    const auto p    = v1Placement(c);
    std::vector<uint8_t> raw;
    encodeStoredBase(*p, raw);
    ChunkPlacement back;
    std::string error;
    ASSERT_TRUE(decodeStoredBase(raw.data(), raw.size(), c, back, error)) << error;
    EXPECT_TRUE(samePlacement(*p, back));
    // Another chunk: the total hash differs; a flipped instance byte: the tier-1 hash; truncated; bytes left over
    EXPECT_FALSE(decodeStoredBase(raw.data(), raw.size(), chunkAt(0, 0), back, error));
    std::vector<uint8_t> bad = raw;
    bad[2 + 2 + 48 + 8] ^= 1;
    EXPECT_FALSE(decodeStoredBase(bad.data(), bad.size(), c, back, error));
    EXPECT_FALSE(decodeStoredBase(raw.data(), raw.size() - 1, c, back, error));
    bad = raw;
    bad.push_back(0);
    EXPECT_FALSE(decodeStoredBase(bad.data(), bad.size(), c, back, error));
    const StoredBase b = makeStoredBase(*p);
    EXPECT_EQ(b.version, 1);
    ASSERT_TRUE(decompressStoredBase(b.frame->data(), b.frame->size(), c, back, error)) << error;
    EXPECT_TRUE(samePlacement(*p, back));
    std::cout << "stored base of chunk (2, 2): " << p->instances.size() << " instances, grass " << p->grass.size
              << "^2, " << raw.size() << " bytes raw, " << b.frame->size() << " bytes zstd" << std::endl;
}

// Regression (S27 review): a counter delta near 2^64 wrapped the sum below 2^24, and the far cache's decode had no
// order check; decodeChunkInstances refuses both itself now (every caller: stored bases, far summaries, the far cache)
TEST(Retirement, ChunkInstanceDecodeRefusesWrapAndDisorder)
{
    auto instance = [](std::vector<uint8_t>& out, uint8_t slot, uint64_t counterDelta)
    {
        putU8(out, slot);
        writeVarint(out, counterDelta);
        writeVarint(out, 0);  // mesh slot
        putU16(out, 0);
        putU16(out, 0);
        writeVarint(out, 0);  // y (zigzag delta)
        putU16(out, 0);
        putU16(out, 0);
        writeVarint(out, 0);  // flags
    };
    auto decode = [](const std::vector<uint8_t>& bytes, std::string& error)
    {
        WireReader r(bytes.data(), bytes.size());
        std::vector<TierOneInstance> out;
        return decodeChunkInstances(r, 100, out, error);
    };
    std::string error;
    std::vector<uint8_t> ok;
    writeVarint(ok, 2);
    instance(ok, 0, 5);
    instance(ok, 0, 3);  // counter 8
    EXPECT_TRUE(decode(ok, error)) << error;
    std::vector<uint8_t> wrap;
    writeVarint(wrap, 2);
    instance(wrap, 0, 5);
    instance(wrap, 0, ~uint64_t(0) - 2);  // 5 + (2^64 - 3) wraps to 2
    EXPECT_FALSE(decode(wrap, error));
    EXPECT_NE(error.find("2^24"), std::string::npos) << error;
    std::vector<uint8_t> disorder;
    writeVarint(disorder, 2);
    instance(disorder, 1, 5);
    instance(disorder, 0, 7);  // slot 0 after slot 1
    EXPECT_FALSE(decode(disorder, error));
    EXPECT_NE(error.find("order"), std::string::npos) << error;
}

// ---- the conversion

TEST(Retirement, LoadStoresBasesOnce)
{
    World b(setupOf(kConvertBuild));
    const LoadResult r = b.tryLoad(v1Save());
    ASSERT_TRUE(r.ok()) << r.error;
    const uint64_t hash = b.hash();
    ASSERT_TRUE(converted(b));
    EXPECT_EQ(b.storedBases().count(), recordedChunks().size());
    for (const ChunkId& c : recordedChunks())
        EXPECT_TRUE(samePlacement(storedPlacement(b, c), *v1Placement(c))) << c.x << ", " << c.z;
    // Not hashed; the next save has BASE and loads with the same bases (nothing left to convert)
    EXPECT_EQ(b.hash(), hash);
    const std::vector<uint8_t> blob = b.save();
    EXPECT_TRUE(hasStoredBases(blob));
    EXPECT_FALSE(hasStoredBases(v1Save()));
    World again(setupOf(kConvertBuild));
    ASSERT_TRUE(again.tryLoad(blob).ok());
    EXPECT_EQ(again.storedBaseConversion().progress().remaining, 0u);
    EXPECT_EQ(again.storedBases().all(), b.storedBases().all());
    EXPECT_EQ(again.hash(), hash);
    // diffSaves names the stored bases
    const SaveDiff d = diffSaves(v1Save(), blob);
    bool named       = false;
    for (const SaveDifference& x : d.differences) named = named || x.kind == "stored_base";
    EXPECT_TRUE(named);
}

TEST(Retirement, ConversionRunsInTheBackground)
{
    World b(setupOf(kConvertBuild));
    b.storedBaseConversionForUpdate().setJobsPerUpdate(2);
    ASSERT_TRUE(b.tryLoad(v1Save()).ok());
    // The load returns before any base is stored; the progress is in world_status
    EXPECT_EQ(b.storedBases().count(), 0u);
    EXPECT_EQ(b.storedBaseConversion().progress().remaining, recordedChunks().size());
    WorldApi api(b);
    const ApiResult status = api.call("world_status", json11::Json::object{});
    ASSERT_TRUE(status.ok) << status.error;
    EXPECT_EQ(status.value["stored_bases"]["remaining"].number_value(), double(recordedChunks().size()));
    // Budgeted: at most two jobs in flight after each step; stopped in the middle, saved and loaded, it resumes
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(kWaitSeconds);
    while (b.storedBases().count() < 2 && std::chrono::steady_clock::now() < deadline)
    {
        b.step();
        EXPECT_LE(b.storedBaseConversion().progress().inFlight, 2u);
    }
    ASSERT_GE(b.storedBases().count(), 2u);
    const size_t middle = b.storedBases().count();
    ASSERT_LT(middle, recordedChunks().size());
    const std::vector<uint8_t> partial = b.save();
    World c(setupOf(kConvertBuild));
    ASSERT_TRUE(c.tryLoad(partial).ok());
    EXPECT_EQ(c.storedBases().count(), middle);
    EXPECT_EQ(c.storedBaseConversion().progress().remaining, recordedChunks().size() - middle);
    while (c.storedBaseConversion().progress().remaining > 0 && std::chrono::steady_clock::now() < deadline) c.step();
    EXPECT_EQ(c.storedBases().count(), recordedChunks().size());
    EXPECT_EQ(c.storedBaseConversion().progress().converted, recordedChunks().size() - middle);
    for (const ChunkId& x : recordedChunks()) EXPECT_TRUE(samePlacement(storedPlacement(c, x), *v1Placement(x)));
    const ApiResult done = WorldApi(c).call("world_status", json11::Json::object{});
    EXPECT_EQ(done.value["stored_bases"]["count"].number_value(), double(recordedChunks().size()));
    EXPECT_EQ(done.value["stored_bases"]["remaining"].number_value(), 0.0);
}

TEST(Retirement, MissingBaseIsALoadError)
{
    // The v1 code is gone and the save has no stored bases: refused, the world unchanged
    World d(setupOf(kNoCodeBuild));
    const uint64_t before = d.hash();
    const LoadResult r    = d.tryLoad(v1Save());
    EXPECT_FALSE(r.committed);
    EXPECT_NE(r.error.find("needs placement version 1"), std::string::npos) << r.error;
    EXPECT_NE(r.error.find("open the world once with a build that stores it"), std::string::npos) << r.error;
    EXPECT_EQ(d.hash(), before);
    // A stored base of a version that is not retired is refused too
    World plain(setupOf(kNoRetiredBuild));
    const LoadResult p = plain.tryLoad(convertedSave());
    EXPECT_FALSE(p.committed);
    EXPECT_NE(p.error.find("which is not retired"), std::string::npos) << p.error;
}

TEST(Retirement, LoadWithoutCodeUsesStoredBases)
{
    // A cache of its own: nothing generated by another world serves it
    World d(setupOf(kNoCodeBuild, true));
    const uint64_t calls = retiredCallsBaseline();
    ASSERT_TRUE(d.tryLoad(convertedSave()).ok());
    for (const ChunkId& c : recordedChunks())
        EXPECT_TRUE(samePlacement(*d.generation().chunkPlacement(c, 1), *v1Placement(c)));
    EXPECT_EQ(g_retiredCalls.load(), calls);
}

// Regression (CodeRabbit, S27d round 3): a far base built before a retired chunk's stored base arrived (a version this
// build cannot generate, no received far base) kept its empty band under the same key; the key now includes the
// presence of such stored bases
TEST(Retirement, FarKeyFollowsLocalStoredBases)
{
    World d(setupOf(kNoCodeBuild, true));
    ASSERT_TRUE(d.tryLoad(convertedSave()).ok());
    const SpaceGeneration& g     = d.generation().space(0);
    const uint64_t farHash       = d.generators().find(g.generatorId)->farHash;
    const ChunkId c              = recordedChunks()[0];
    const RegionId node          = farNodeOf(c, 1);
    const auto runs              = farVersionRuns(d, node);
    const uint64_t with          = FarBaseBuilder::key(g, node, runs, farHash);
    const StoredBases::Map saved = d.storedBases().all();
    StoredBases::Map less        = saved;
    less.erase(c);
    d.storedBasesForUpdate().replace(less);
    EXPECT_NE(FarBaseBuilder::key(g, node, runs, farHash), with);
    d.storedBasesForUpdate().replace(saved);
    EXPECT_EQ(FarBaseBuilder::key(g, node, runs, farHash), with);
}

TEST(Retirement, ReadersUseStoredBase)
{
    World d(setupOf(kNoCodeBuild, true));
    ASSERT_TRUE(d.tryLoad(convertedSave()).ok());
    const uint64_t calls = retiredCallsBaseline();
    const ChunkId c      = recordedChunks()[0];
    const auto ref       = v1Placement(c);
    // The tombstone check and tierOnePosition (World), the residency's pool form, a far node
    const TierOneInstance& t      = ref->instances.back();
    const std::optional<Vec3> pos = d.tierOnePosition(c, t.key);
    ASSERT_TRUE(pos.has_value());
    std::string error;
    EXPECT_TRUE(d.checkTombstone(c, t.key, &error)) << error;
    d.tombstone(c, t.key);
    EXPECT_TRUE(d.isTombstoned(c, t.key));
    EXPECT_TRUE(samePlacement(*d.generation().contentSource(0).placementInJob(c, 1), *ref));
    const RegionId node      = FarTest::node(1, 1, 1);
    const SpaceGeneration& g = d.generation().space(0);
    const uint64_t farHash   = d.generators().find(g.generatorId)->farHash;
    const FarBase far        = FarBaseBuilder::build(g, node, farVersionRuns(d, node), farHash, nullptr);
    EXPECT_EQ(g_retiredCalls.load(), calls);
    // The reference: the converting build generates the same node at v1 (its code still exists)
    World b(setupOf(kConvertBuild));
    ASSERT_TRUE(b.tryLoad(v1Save()).ok());
    const SpaceGeneration& gb = b.generation().space(0);
    const FarBase expected    = FarBaseBuilder::build(gb, node, farVersionRuns(b, node), farHash, nullptr);
    EXPECT_EQ(FarBaseBuilder::contentHash(far), FarBaseBuilder::contentHash(expected));
    EXPECT_GT(far.instances.size(), 0u);
    // chunk_info names the stored base
    const ApiResult info =
        WorldApi(d).call("chunk_info", json11::Json::object{{"chunk", json11::Json::array{c.x, c.z}}});
    ASSERT_TRUE(info.ok) << info.error;
    EXPECT_EQ(info.value["stored_base"]["version"].number_value(), 1.0);
    EXPECT_GT(info.value["stored_base"]["bytes"].number_value(), 0.0);
    EXPECT_TRUE(WorldApi(d)
                    .call("chunk_info", json11::Json::object{{"chunk", json11::Json::array{0, 0}}})
                    .value["stored_base"]
                    .is_null());
}

// ---- the save directory

namespace
{
SaveDirectoryOptions memOptions(std::shared_ptr<SaveFileSystem> fs)
{
    SaveDirectoryOptions o;
    o.fileSystem            = std::move(fs);
    o.synchronousIo         = true;
    o.zstdLevel             = 1;
    o.commitIntervalSeconds = 0;
    return o;
}

ChunkIndex indexOf(SaveFileSystem& fs, uint64_t commit)
{
    std::vector<uint8_t> bytes;
    EXPECT_TRUE(fs.readAll(worldFileName(commit), bytes, nullptr));
    WorldFile wf;
    std::string e;
    EXPECT_TRUE(decodeWorldFile(bytes, wf, e)) << e;
    ChunkIndex index;
    EXPECT_TRUE(decodeIndex(wf.index.data(), wf.index.size(), index, e)) << e;
    return index;
}

size_t storedBaseEntries(const ChunkIndex& index)
{
    size_t n = 0;
    for (const IndexEntry& e : index.entries) n += e.summary.storedBase ? 1 : 0;
    return n;
}
}  // namespace

TEST(Retirement, DirectoryRoundTripAndCompaction)
{
    // A directory of the v1 world opened by the converting build: converted in the background, written by the next
    // commit (RBAS, CIDX 2)
    auto fs = std::make_shared<MemorySaveFileSystem>();
    {
        World a(setupOf(kV1Build));
        ASSERT_TRUE(a.tryLoad(v1Save()).ok());
        ASSERT_TRUE(a.openSaveDirectory("mem", memOptions(fs)).ok);
        a.closeSaveDirectory();
    }
    EXPECT_EQ(storedBaseEntries(indexOf(*fs, 1)), 0u);
    World b(setupOf(kConvertBuild));
    const SaveOpenResult r = b.openSaveDirectory("mem", memOptions(fs));
    ASSERT_TRUE(r.ok) << r.error;
    EXPECT_EQ(b.storedBases().count(), 0u);
    ASSERT_TRUE(converted(b));
    EXPECT_EQ(b.saveStatus().dirtyChunks, recordedChunks().size());
    const uint64_t c2 = b.commit();
    ASSERT_GT(c2, 0u);
    EXPECT_EQ(storedBaseEntries(indexOf(*fs, c2)), recordedChunks().size());
    // Rewrites of one chunk's record (its tombstones) until its region file is compacted: the stored base moves along
    const ChunkId c            = recordedChunks()[0];
    const auto keys            = v1Placement(c)->instances;
    size_t k                   = 1;
    const uint64_t compactions = b.chunkStoreView().stats().compactions;
    while (b.chunkStoreView().stats().compactions == compactions && k < keys.size() && k < 400)
    {
        b.tombstone(c, keys[k++].key);
        ASSERT_GT(b.commit(), 0u);
    }
    EXPECT_GT(b.chunkStoreView().stats().compactions, compactions);
    const uint64_t newest = b.saveStatus().committed;
    EXPECT_EQ(storedBaseEntries(indexOf(*fs, newest)), recordedChunks().size());
    const std::vector<uint8_t> blob = b.save();
    b.closeSaveDirectory();
    // Opened by the build without the v1 code: the bases come from RBAS
    World d(setupOf(kNoCodeBuild, true));
    const uint64_t calls    = retiredCallsBaseline();
    const SaveOpenResult rd = d.openSaveDirectory("mem", memOptions(fs));
    ASSERT_TRUE(rd.ok) << rd.error;
    EXPECT_EQ(d.storedBases().count(), recordedChunks().size());
    for (const ChunkId& x : recordedChunks()) EXPECT_TRUE(samePlacement(storedPlacement(d, x), *v1Placement(x)));
    EXPECT_EQ(d.save(), blob);
    EXPECT_EQ(g_retiredCalls.load(), calls);
    d.closeSaveDirectory();
}

TEST(Retirement, Index1Reads)
{
    // The S25 golden's index is format 1: it reads with no stored bases and the directory opens
    const std::string dir            = std::string(SAIGA_PROJECT_SOURCE_DIR) + "/data/tests/engine/save_dir_s25";
    const std::vector<uint8_t> bytes = readFile(dir + "/world.1.sgw");
    ASSERT_FALSE(bytes.empty());
    WorldFile wf;
    std::string e;
    ASSERT_TRUE(decodeWorldFile(bytes, wf, e)) << e;
    ASSERT_GE(wf.index.size(), 8u);
    EXPECT_EQ(wf.index[4], 1);  // the format after the magic
    ChunkIndex index;
    ASSERT_TRUE(decodeIndex(wf.index.data(), wf.index.size(), index, e)) << e;
    EXPECT_FALSE(index.entries.empty());
    EXPECT_EQ(storedBaseEntries(index), 0u);
    // A format-2 index round-trips the flag; a stored base without a record entry is refused
    ChunkIndex two;
    IndexEntry entry;
    entry.key                = chunkAt(2, 2);
    entry.summary.record     = true;
    entry.summary.storedBase = true;
    RecordLocation loc;
    loc.file.space = 0;
    loc.offset     = kRegionHeaderSize;
    loc.length     = 100;
    loc.commit     = 1;
    entry.location = loc;
    two.files.push_back({loc.file, 1000});
    two.entries.push_back(entry);
    std::vector<uint8_t> encoded;
    encodeIndex(two, encoded);
    ChunkIndex back;
    ASSERT_TRUE(decodeIndex(encoded.data(), encoded.size(), back, e)) << e;
    ASSERT_EQ(back.entries.size(), 1u);
    EXPECT_TRUE(back.entries[0].summary.storedBase);
    two.entries[0].summary.record = false;
    encoded.clear();
    encodeIndex(two, encoded);
    EXPECT_FALSE(decodeIndex(encoded.data(), encoded.size(), back, e));
}

// ---- the network

namespace
{
// A host of the converting build with the converted save loaded and clients of the same build (their own caches:
// nothing the host generated serves them)
struct RetiredPeers
{
    std::unique_ptr<WorldNetTest::NetPeers> peers;
    RetiredPeers(bool streaming, const std::vector<uint8_t>& blob, int jobsPerUpdate = 4)
    {
        WorldSetup s       = setupOf(kConvertBuild);
        s.config.streaming = streaming;
        for (SpaceTemplate& t : s.config.spaceTemplates)
        {
            t.simulationRadius = 64;
            t.fullRadius       = 128;
            t.prefetchMargin   = 64;
            t.unloadMargin     = 64;
        }
        peers = std::make_unique<WorldNetTest::NetPeers>(s, 1, LoopbackOptions(),
                                                         [](WorldSetup& w, int peer)
                                                         {
                                                             if (peer > 0)
                                                                 w.sharedContent = cacheOf(kConvertBuild, true);
                                                         });
        peers->host->storedBaseConversionForUpdate().setJobsPerUpdate(jobsPerUpdate);
        const LoadResult r = peers->host->tryLoad(blob);
        SAIGA_ASSERT(r.ok(), r.error);
        peers->stepUntil([&]() { return peers->allJoined(); });
    }
    World& host() { return *peers->host; }
    World& client() { return peers->client(); }
};

bool sameBases(const World& a, const World& b, const ChunkId& c)
{
    ChunkPlacement x, y;
    return a.storedBases().placement(c, 1, x) && b.storedBases().placement(c, 1, y) && samePlacement(x, y);
}
}  // namespace

TEST(Retirement, ProtocolVersion3)
{
    // 3 since S27d; 4 since S28a (the collision hash); 5 since S29b (PushImpulse, OwnerCommand 3, the clientPush flag);
    // 6 since S30b (the pieces of ChunkSnapshot, the pieces schema section): storeBelow stays in all of them
    EXPECT_GE(kProtocolVersion, 3u);
    EXPECT_EQ(kProtocolVersion, 6u);
    // storeBelow travels in JoinRequest and the generation info
    World h(setupOf(kConvertBuild));
    JoinRequest req = joinRequestOf(h);
    ASSERT_FALSE(req.generators.empty());
    std::vector<uint8_t> bytes;
    encodeJoinRequest(req, bytes);
    JoinRequest back;
    std::string e;
    ASSERT_TRUE(decodeJoinRequest(bytes.data(), bytes.size(), back, e)) << e;
    for (const JoinRequest::Generator& g : back.generators)
        EXPECT_EQ(g.storeBelow, g.name == "test_terrain" ? 2 : 0) << g.name;
    EXPECT_FALSE(checkJoinRequest(h, back).has_value());
    // A client that retires other versions is rejected by the host
    World other(setupOf(kNoRetiredBuild));
    const auto reject = checkJoinRequest(h, joinRequestOf(other));
    ASSERT_TRUE(reject.has_value());
    EXPECT_EQ(reject->first, JoinRejectReason::Generators);
    EXPECT_NE(reject->second.find("retires the placement versions below 2"), std::string::npos) << reject->second;
    GenerationInfo info = generationInfoOf(h);
    bytes.clear();
    encodeGenerationInfo(info, bytes);
    WireReader r(bytes.data(), bytes.size());
    GenerationInfo decoded;
    ASSERT_TRUE(decodeGenerationInfo(r, decoded, e)) << e;
    EXPECT_TRUE(decoded == info);
    GenerationPins pins;
    EXPECT_FALSE(adoptablePins(other, info, pins, e));
    EXPECT_NE(e.find("retires the placement versions below 2"), std::string::npos) << e;
}

TEST(Retirement, BaseSnapshotsToClients)
{
    for (bool streaming : {false, true})
    {
        SCOPED_TRACE(streaming ? "streaming" : "all");
        RetiredPeers p(streaming, convertedSave());
        const uint64_t calls = retiredCallsBaseline();
        if (streaming)
            for (const ChunkId& c : recordedChunks()) p.client().replication().chunkSync().hold(c);
        const bool synced = p.peers->stepUntil(
            [&]()
            {
                for (const ChunkId& c : recordedChunks())
                    if (p.client().replication().chunkSync().state(c) != ClientChunkSync::State::Synced) return false;
                return true;
            },
            64);
        ASSERT_TRUE(synced);
        for (const ChunkId& c : recordedChunks())
        {
            EXPECT_TRUE(sameBases(p.host(), p.client(), c));
            EXPECT_EQ(p.client().effectivePlacementVersion(c), 1);
            EXPECT_TRUE(samePlacement(*p.client().generation().chunkPlacement(c, 1), *v1Placement(c)));
        }
        EXPECT_GE(p.host().replication().subscriptions().stats().basesSent, recordedChunks().size());
        // The client never generated v1 (nor did the host: its bases were loaded)
        EXPECT_EQ(g_retiredCalls.load(), calls);
        if (streaming)
        {
            // Regression (S27 review): an unsubscribed chunk dropped its base with its record, and a pool job queued
            // for the record (the residency's placement) stopped the program on the missing base. The base stays
            // (a pure function of seed, pin, chunk and version); the record goes
            p.client().replication().chunkSync().release(recordedChunks()[5]);
            p.peers->step(2);
            EXPECT_TRUE(p.client().storedBases().has(recordedChunks()[5]));
            EXPECT_EQ(p.client().contentRecords().find(recordedChunks()[5]), nullptr);
            EXPECT_TRUE(samePlacement(*p.client().generation().chunkPlacement(recordedChunks()[5], 1),
                                      *v1Placement(recordedChunks()[5])));
        }
    }
}

TEST(Retirement, OnDemandConversionForSubscribedChunk)
{
    // The host's background conversion is paused: the subscribed chunk is converted on demand and its snapshot waits
    // for it
    RetiredPeers p(true, v1Save(), 0);
    const ChunkId c = recordedChunks()[5];
    EXPECT_EQ(p.host().storedBaseConversion().progress().remaining, recordedChunks().size());
    p.client().replication().chunkSync().hold(c);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(kWaitSeconds);
    while (p.client().replication().chunkSync().state(c) != ClientChunkSync::State::Synced &&
           std::chrono::steady_clock::now() < deadline)
        p.peers->step();
    ASSERT_EQ(p.client().replication().chunkSync().state(c), ClientChunkSync::State::Synced);
    EXPECT_TRUE(sameBases(p.host(), p.client(), c));
    const StoredBaseConversion::Progress progress = p.host().storedBaseConversion().progress();
    EXPECT_EQ(progress.requested, 1u);
    EXPECT_EQ(progress.converted, 1u);
    EXPECT_EQ(progress.remaining, recordedChunks().size() - 1);
    EXPECT_GE(p.host().replication().subscriptions().stats().deferredForBase, 1u);
    EXPECT_EQ(p.host().storedBases().count(), 1u);
}

TEST(Retirement, RegionSnapshotCarriesFarBases)
{
    // The host's full snapshot of a far node with retired chunks: the summary and the far bases of those chunks (the
    // instances the node holds); a client builds the node from them without the v1 code
    World b(setupOf(kConvertBuild));
    ASSERT_TRUE(b.tryLoad(convertedSave()).ok());
    const RegionId node      = FarTest::node(1, 1, 1);
    const FarSummary summary = deriveFarSummary(b, node);
    std::vector<FarChunkBase> bases;
    const SpaceGeneration& g = b.generation().space(0);
    for (const FarChunkState& st : summary.states)
    {
        ASSERT_TRUE(g.retirement.retired(st.version));
        FarChunkBase fb;
        fb.index   = st.index;
        fb.version = st.version;
        ChunkPlacement full;
        ChunkId c;
        c.space = 0;
        c.x     = summary.chunks.x0 + st.index % summary.chunks.nx;
        c.z     = summary.chunks.z0 + st.index / summary.chunks.nx;
        ASSERT_TRUE(b.storedBases().placement(c, st.version, full));
        for (const TierOneInstance& t : full.instances)
            if (t.key.counter < g.generator->keptCount(st.version, t.key.generatorSlot, node.level))
                fb.instances.push_back(t);
        bases.push_back(std::move(fb));
    }
    ASSERT_EQ(bases.size(), 4u);
    RegionSnapshotMessage m;
    m.ticket    = 3;
    m.node      = node;
    m.hasDeltas = encodeFarSummary(summary.states, m.body);
    encodeFarBases(bases, m.body);
    m.hasFarBases = true;
    std::vector<uint8_t> bytes;
    encodeRegionSnapshot(m, bytes);
    RegionSnapshotMessage got;
    std::string e;
    ASSERT_TRUE(decodeRegionSnapshot(bytes.data(), bytes.size(), got, e)) << e;
    EXPECT_TRUE(got.hasFarBases);
    std::vector<FarChunkState> states;
    std::vector<FarChunkBase> farBases;
    ASSERT_TRUE(
        decodeFarSummary(got.body.data(), got.body.size(), got.hasDeltas, summary.samples, states, e, &farBases))
        << e;
    ASSERT_EQ(farBases.size(), bases.size());
    FarRetiredBases retired;
    for (FarChunkBase& fb : farBases) retired[fb.index] = fb.instances;
    // Far bases in a partial snapshot are refused
    m.partial = true;
    bytes.clear();
    encodeRegionSnapshot(m, bytes);
    EXPECT_FALSE(decodeRegionSnapshot(bytes.data(), bytes.size(), got, e));
    // The client's build of the node (no stored bases, the v1 code gone) equals the host's
    World d(setupOf(kNoCodeBuild, true));
    const uint64_t calls   = retiredCallsBaseline();
    const uint64_t farHash = d.generators().find(g.generatorId)->farHash;
    const FarBase client =
        FarBaseBuilder::build(d.generation().space(0), node, farVersionRunsOf(summary, 2), farHash, nullptr, &retired);
    const FarBase host = FarBaseBuilder::build(g, node, farVersionRuns(b, node), farHash, nullptr);
    EXPECT_EQ(FarBaseBuilder::contentHash(client), FarBaseBuilder::contentHash(host));
    EXPECT_EQ(g_retiredCalls.load(), calls);
}

// ---- the committed goldens (written with SAIGA_UPDATE_GOLDEN=1 in a dedicated commit)

TEST(Retirement, CommittedSaveLoads)
{
    const std::string path = std::string(SAIGA_PROJECT_SOURCE_DIR) + "/data/tests/engine/save_s27d.bin";
    const auto update      = GetEnvIfSet("SAIGA_UPDATE_GOLDEN");
    if (update && *update == "1")
    {
        const std::vector<uint8_t>& blob = convertedSave();
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(blob.data()), std::streamsize(blob.size()));
        out.close();
        ASSERT_TRUE(out) << "cannot write " << path;
        GTEST_SKIP() << "wrote " << path;
    }
    const std::vector<uint8_t> blob = readFile(path);
    ASSERT_FALSE(blob.empty()) << path;
    EXPECT_TRUE(hasStoredBases(blob));
    World d(setupOf(kNoCodeBuild, true));
    const uint64_t calls = retiredCallsBaseline();
    const LoadResult r   = d.tryLoad(blob);
    ASSERT_TRUE(r.ok()) << r.error;
    EXPECT_EQ(d.storedBases().count(), recordedChunks().size());
    for (const ChunkId& c : recordedChunks())
    {
        EXPECT_EQ(d.effectivePlacementVersion(c), 1);
        EXPECT_TRUE(samePlacement(*d.generation().chunkPlacement(c, 1), *v1Placement(c)));
    }
    EXPECT_EQ(g_retiredCalls.load(), calls);
    // It saves again with the same state: a save is written with the current schema table, so its bytes change with
    // every component registration (S28a); the committed golden keeps its older schema (rewritten only for a new BASE
    // format version), and the reloaded re-save must equal the loaded world
    const std::vector<uint8_t> again = d.save();
    World e(setupOf(kNoCodeBuild, true));
    const LoadResult r2 = e.tryLoad(again);
    ASSERT_TRUE(r2.ok()) << r2.error;
    EXPECT_EQ(World::diff(d, e), "");
    EXPECT_EQ(e.save(), again);
}

TEST(Retirement, CommittedDirectoryOpens)
{
    const std::string dir = std::string(SAIGA_PROJECT_SOURCE_DIR) + "/data/tests/engine/save_dir_s27d";
    // Only with the value 1, as CommittedSaveLoads (CodeRabbit: SAIGA_UPDATE_GOLDEN=0 deleted the directory)
    const auto update = GetEnvIfSet("SAIGA_UPDATE_GOLDEN");
    if (update && *update == "1")
    {
        std::filesystem::remove_all(string_to_path(dir));
        World b(setupOf(kConvertBuild));
        ASSERT_TRUE(b.tryLoad(convertedSave()).ok());
        SaveDirectoryOptions o = memOptions(nullptr);
        o.fileSystem           = nullptr;
        ASSERT_TRUE(b.openSaveDirectory(dir, o).ok);
        b.closeSaveDirectory();
        std::filesystem::remove(string_to_path(dir + "/lock"));
        GTEST_SKIP() << "wrote " << dir;
    }
    auto fs = std::make_shared<MemorySaveFileSystem>();
    for (const auto& entry : std::filesystem::recursive_directory_iterator(string_to_path(dir)))
    {
        if (!entry.is_regular_file()) continue;
        std::ifstream in(entry.path(), std::ios::binary);
        std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        fs->putFile(std::filesystem::relative(entry.path(), string_to_path(dir)).generic_u8string(), bytes);
    }
    ASSERT_TRUE(fs->exists("world.1.sgw"));
    EXPECT_EQ(storedBaseEntries(indexOf(*fs, 1)), recordedChunks().size());
    World d(setupOf(kNoCodeBuild, true));
    const uint64_t calls   = retiredCallsBaseline();
    const SaveOpenResult r = d.openSaveDirectory("mem", memOptions(fs));
    ASSERT_TRUE(r.ok) << r.error;
    EXPECT_EQ(d.storedBases().count(), recordedChunks().size());
    EXPECT_EQ(d.save(), convertedSave());
    EXPECT_EQ(g_retiredCalls.load(), calls);
    d.closeSaveDirectory();
}
