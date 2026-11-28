/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// Far content (docs/engine_design.md §10.4, §12.1; S27a of docs/stages/S27_far_content.plan.md): the toolkit
// (hierarchical order, thinning curves, the far hash), far bands and bases against the full chunk content, the far
// cache file, the selection with its swaps and the far system's overlays (tombstones, re-snaps, versions), the tool and
// the committed far block of the hash file.
//
// Runtime about 1.5 s (above the 1 s guideline; the plan's budget): the test generator v3 has 16 384 tree candidates
// per chunk, and the far bases of the camera-path tests cover the nodes around a camera (D0 and the level ratio keep
// the paths within about 1 km, every test shares one ContentCache per generator version: a node's base is built once
// per process, as the far system's memory LRU would keep it).

#include "saiga/core/math/TerrainSurface.h"
#include "saiga/core/util/env.h"
#include "saiga/core/util/mcp/McpServer.h"
#include "saiga/engine/content/ChunkRecords.h"
#include "saiga/engine/content/ContentHashFile.h"
#include "saiga/engine/content/FarBaseBuilder.h"
#include "saiga/engine/content/FarCache.h"
#include "saiga/engine/content/FarContentSystem.h"
#include "saiga/engine/content/FarSummary.h"
#include "saiga/engine/content/GenerationPipeline.h"
#include "saiga/engine/content/GeneratorList.h"
#include "saiga/engine/content/Tombstones.h"
#include "saiga/engine/content/gen/FarGeneration.h"
#include "saiga/engine/content/gen/FarThinning.h"
#include "saiga/engine/content/gen/HierarchicalOrder.h"
#include "saiga/engine/core/Hash.h"
#include "saiga/engine/core/JobPool.h"
#include "saiga/engine/core/StreamingPool.h"
#include "saiga/engine/net/LoopbackTransport.h"
#include "saiga/engine/save/MemorySaveFileSystem.h"
#include "saiga/engine/sync/RecordingRenderSink.h"
#include "saiga/engine/terrain/TerrainBrush.h"
#include "saiga/engine/terrain/TerrainSystem.h"
#include "saiga/engine/tools/WorldTools.h"
#include "saiga/engine/world/World.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>
#include <mutex>
#include <set>
#include <thread>

#include "far_test_setup.h"
#include "mcp_test_helper.h"
#include <condition_variable>

using namespace Saiga;
using namespace Saiga::Engine;
using FarTest::chunk;
using FarTest::node;

namespace
{
double nowMs()
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// The generation of the far test setup without a World (phase A) at the generator version's pins
struct Plans
{
    std::shared_ptr<ContentCache> cache;
    GenerationPlans plans;
    const SpaceGeneration& space(SpaceId s = 0) const { return *plans.spaces[s]; }
};

const Plans& farPlans(uint16_t version)
{
    static std::map<uint16_t, std::unique_ptr<Plans>> all;
    std::unique_ptr<Plans>& p = all[version];
    if (!p)
    {
        p        = std::make_unique<Plans>();
        p->cache = FarTest::sharedFarCache(3);
        // v3: the World's pins (pinned 3); v2: plan v1 with placement v2
        GenerationPins pins;
        if (version < 3)
        {
            pins.pinned["test_terrain"]  = 1;
            pins.current["test_terrain"] = version;
        }
        p->plans = GenerationPipeline::build(FarTest::farTestSetup(3), pins, *p->cache);
        SAIGA_ASSERT(p->plans.ok(), p->plans.error);
    }
    return *p;
}

std::vector<VersionRun> uniformRuns(const RegionId& n, uint16_t version, int32_t sizeChunks)
{
    return {{version, uint32_t(farNodeChunks(n, sizeChunks).count())}};
}

bool sameInstance(const TierOneInstance& a, const TierOneInstance& b)
{
    return a.key == b.key && a.meshSlot == b.meshSlot && a.x == b.x && a.z == b.z && a.y == b.y && a.yaw == b.yaw &&
           a.scale == b.scale && a.flags == b.flags;
}

// The full chunk's instances filtered by counter < keptCount(version, slot, level)
std::vector<TierOneInstance> filtered(const SpaceGeneration& sp, ContentCache& cache, const ChunkId& c,
                                      uint16_t version, int level)
{
    std::vector<TierOneInstance> out;
    for (const TierOneInstance& t : generatePlacement(cache, sp, c, version)->instances)
        if (t.key.counter < sp.generator->keptCount(version, t.key.generatorSlot, level)) out.push_back(t);
    return out;
}

uint64_t farHashOf(const SpaceGeneration& sp)
{
    return farThinningHash(*sp.generator, uint32_t(sp.generator->slots().size()));
}
}  // namespace

// ---- the toolkit --------------------------------------------------------------------------------------------------

TEST(FarToolkit, HierarchicalCellIsABijection)
{
    for (uint64_t seed : {uint64_t(1), uint64_t(0x1234567), uint64_t(0xFEDCBA9876543210ull)})
        for (int32_t bits = 0; bits <= 7; ++bits)
        {
            const uint32_t n = uint32_t(1) << (2 * bits);
            std::vector<uint8_t> seen(n, 0);
            for (uint32_t c = 0; c < n; ++c)
            {
                int32_t i = -1, j = -1;
                hierarchicalCell(seed, c, bits, i, j);
                ASSERT_TRUE(i >= 0 && j >= 0 && i < (1 << bits) && j < (1 << bits));
                const uint32_t cell = uint32_t(j) * (uint32_t(1) << bits) + uint32_t(i);
                ASSERT_EQ(seen[cell], 0) << "bits " << bits << " counter " << c;
                seen[cell] = 1;
            }
        }
}

// Every prefix of q * 4^k counters holds exactly q cells of every depth-k block
TEST(FarToolkit, PrefixesAreStratified)
{
    const int32_t bits = 5;
    for (uint64_t seed : {uint64_t(7), uint64_t(99)})
        for (int32_t k = 0; k <= bits; ++k)
        {
            const uint32_t blocks = uint32_t(1) << (2 * k);
            const int32_t shift   = bits - k;
            for (uint32_t q = 1; q <= (uint32_t(1) << (2 * (bits - k))); q *= 2)
            {
                std::vector<uint32_t> count(blocks, 0);
                for (uint32_t c = 0; c < q * blocks; ++c)
                {
                    int32_t i = 0, j = 0;
                    hierarchicalCell(seed, c, bits, i, j);
                    count[(uint32_t(j) >> shift) * (uint32_t(1) << k) + (uint32_t(i) >> shift)]++;
                }
                for (uint32_t b = 0; b < blocks; ++b) ASSERT_EQ(count[b], q) << "k " << k << " q " << q;
            }
        }
}

TEST(FarToolkit, ThinningCurve)
{
    const FarThinning t = kDefaultFarThinning;
    EXPECT_EQ(farKeptCount(t, 16384, 0), 16384u);
    EXPECT_EQ(farKeptCount(t, 0, 3), 0u);
    // Q16 rounding down: 16384 * 55706 >> 16 = 13926 (0.85 of 16384 is 13926.4)
    EXPECT_EQ(farKeptCount(t, 16384, 1), 13926u);
    EXPECT_EQ(farKeptCount(t, 16384, 2), (13926ull * 55706) >> 16);
    uint32_t previous = 16384;
    for (int l = 1; l < 30; ++l)
    {
        const uint32_t k = farKeptCount(t, 16384, l);
        EXPECT_LE(k, previous);
        // The minimum 1/32 (2048 / 65536, rounded up)
        EXPECT_GE(k, 512u);
        previous = k;
    }
    // Constant beyond level 9
    EXPECT_EQ(farKeptCount(t, 16384, 9), farKeptCount(t, 16384, 12));
    // A fast curve reaches the minimum (ceil(100 * 2048 / 65536) = 4)
    const FarThinning fast = farThinningUniform(16384, 2048);
    EXPECT_EQ(farKeptCount(fast, 100, 9), 4u);
    EXPECT_EQ(farKeptCount(fast, 100, 1), 25u);
    // A minimum above 1 is clamped to n
    EXPECT_EQ(farKeptCount(farThinningUniform(0, 70000), 10, 3), 10u);
}

TEST(FarToolkit, FarHashChangesWithTheCurve)
{
    ContentTest::TestTerrainGenerator v2(2), v3(3), v3b(3);
    const uint64_t a = farThinningHash(v3, 2), b = farThinningHash(v3b, 2);
    EXPECT_EQ(a, b);
    EXPECT_NE(a, farThinningHash(v2, 2)) << "v3 thins, v2 keeps every candidate";
    // Another curve: a generator that keeps one more candidate at one level
    class Other final : public Generator
    {
       public:
        ContentTest::TestTerrainGenerator base{3};
        const char* name() const override { return "test_terrain"; }
        uint16_t version() const override { return 3; }
        std::vector<GeneratorSlot> slots() const override { return base.slots(); }
        void plan(uint16_t v, WorldPlan& p) const override { base.plan(v, p); }
        int32_t height(uint16_t v, const WorldPlan& p, int64_t x, int64_t z) const override
        {
            return base.height(v, p, x, z);
        }
        bool candidate(uint16_t v, const WorldPlan& p, ChunkId c, uint32_t s, uint32_t n, Candidate& o) const override
        {
            return base.candidate(v, p, c, s, n, o);
        }
        uint32_t candidatesPerChunk(uint32_t s) const override { return base.candidatesPerChunk(s); }
        uint32_t keptCount(uint16_t v, uint32_t s, int l) const override
        {
            return base.keptCount(v, s, l) + (v == 3 && s == 1 && l == 4 ? 1 : 0);
        }
        void grassMask(uint16_t v, const WorldPlan& p, ChunkId c, GrassMask& o) const override
        {
            base.grassMask(v, p, c, o);
        }
    } other;
    EXPECT_NE(a, farThinningHash(other, 2));
    // The registered entry carries it
    GeneratorList list;
    list.add(1, std::make_shared<ContentTest::TestTerrainGenerator>(3));
    EXPECT_EQ(list.find(1)->farHash, a);
}

// ---- far bands and bases ------------------------------------------------------------------------------------------

// The S27a acceptance test: a far band without a chunk base equals the full chunk's instances of the same counters
// field by field (incl. y), at every level, for v3 (hierarchical, thinned) and v2 (row order, every candidate); the 3 x
// 3 chunks around chunk (5, 5) include site 0's chunk (4, 5) (exclusion and terrain patch) and the shrine across the
// corner of the chunks (5..6, 5..6)
TEST(FarSet, DirectEqualsFilteredFullChunk)
{
    const double start = nowMs();
    for (uint16_t version : {uint16_t(3), uint16_t(2)})
    {
        const Plans& p           = farPlans(version);
        const SpaceGeneration& s = p.space();
        const ChunkInputs in     = chunkInputsOf(s);
        // The full chunks generated in parallel first (test speed: their chunk bases)
        JobPool pool(3);
        pool.parallelFor(0, 9, 1,
                         [&](int64_t lo, int64_t hi)
                         {
                             for (int64_t k = lo; k < hi; ++k)
                                 generatePlacement(*p.cache, s, chunk(4 + int32_t(k % 3), 4 + int32_t(k / 3)), version);
                         });
        for (int32_t z = 4; z <= 6; ++z)
            for (int32_t x = 4; x <= 6; ++x)
            {
                const ChunkId c = chunk(x, z);
                // The full band once; the levels are its prefixes per slot
                std::vector<TierOneInstance> band;
                for (uint32_t slot = 0; slot < 2; ++slot)
                    generateFarBand(in, c, version, slot, 0, s.generator->keptCount(version, slot, 0), band);
                for (int level = 0; level <= 4; ++level)
                {
                    const std::vector<TierOneInstance> expected = filtered(s, *p.cache, c, version, level);
                    std::vector<TierOneInstance> actual;
                    for (const TierOneInstance& t : band)
                        if (t.key.counter < s.generator->keptCount(version, t.key.generatorSlot, level))
                            actual.push_back(t);
                    ASSERT_EQ(actual.size(), expected.size()) << "chunk " << x << " " << z << " level " << level;
                    for (size_t i = 0; i < actual.size(); ++i)
                        ASSERT_TRUE(sameInstance(actual[i], expected[i]))
                            << "chunk " << x << " " << z << " level " << level << " instance " << i;
                    if (version == 3 && level == 4)
                    {
                        // A thinned subset; one band of a level equals its prefix (the generator calls, not a filter)
                        std::vector<TierOneInstance> direct;
                        for (uint32_t slot = 0; slot < 2; ++slot)
                            generateFarBand(in, c, version, slot, 0, s.generator->keptCount(version, slot, 4), direct);
                        ASSERT_EQ(direct.size(), expected.size());
                        EXPECT_LT(expected.size(), band.size());
                    }
                }
            }
    }
    std::cout << "DirectEqualsFilteredFullChunk: " << nowMs() - start << " ms" << std::endl;
}

// A node built from its parent's base (the bands [kept(L + 1), kept(L))) equals the direct build
TEST(FarSet, ParentPathEqualsDirect)
{
    const Plans& p           = farPlans(3);
    const SpaceGeneration& s = p.space();
    const uint64_t fh        = farHashOf(s);
    const RegionId parent    = node(2, 1, 1);
    const auto parentRuns    = uniformRuns(parent, 3, 32);
    const FarBase pb         = FarBaseBuilder::build(s, parent, parentRuns, fh, nullptr);
    for (int c = 0; c < 4; ++c)
    {
        const RegionId child    = node(1, 2 + (c & 1), 2 + (c >> 1));
        const auto runs         = uniformRuns(child, 3, 32);
        const FarBase direct    = FarBaseBuilder::build(s, child, runs, fh, nullptr);
        const FarBase viaParent = FarBaseBuilder::build(s, child, runs, fh, &pb);
        ASSERT_EQ(direct.instances.size(), viaParent.instances.size());
        EXPECT_EQ(direct.chunkFirst, viaParent.chunkFirst);
        for (size_t i = 0; i < direct.instances.size(); ++i)
            ASSERT_TRUE(sameInstance(direct.instances[i], viaParent.instances[i]));
        EXPECT_EQ(FarBaseBuilder::contentHash(direct), FarBaseBuilder::contentHash(viaParent));
        EXPECT_EQ(direct.key, viaParent.key);
    }
    // A parent of other versions is not used (its runs restricted to the node differ; no instances needed)
    FarBase pb2  = pb;
    pb2.versions = std::vector<uint16_t>(pb.versions.size(), 2);
    EXPECT_FALSE(FarBaseBuilder::parentUsable(pb2, node(1, 2, 2), std::vector<uint16_t>(4, 3), 32));
    EXPECT_TRUE(FarBaseBuilder::parentUsable(pb, node(1, 2, 2), std::vector<uint16_t>(4, 3), 32));
}

// A node's base is the concatenation of its chunks' filtered content (row-major)
TEST(FarSet, NodeEqualsUnionOfChunks)
{
    const Plans& p           = farPlans(3);
    const SpaceGeneration& s = p.space();
    const RegionId n         = node(1, 2, 2);
    const FarBase b          = FarBaseBuilder::build(s, n, uniformRuns(n, 3, 32), farHashOf(s), nullptr);
    ASSERT_EQ(b.chunkCount(), 4);
    for (int32_t k = 0; k < 4; ++k)
    {
        const ChunkId c                             = b.chunk(k);
        const std::vector<TierOneInstance> expected = filtered(s, *p.cache, c, 3, 1);
        ASSERT_EQ(b.chunkFirst[size_t(k) + 1] - b.chunkFirst[size_t(k)], expected.size());
        for (size_t i = 0; i < expected.size(); ++i)
            ASSERT_TRUE(sameInstance(b.instances[b.chunkFirst[size_t(k)] + i], expected[i]));
    }
    // Clipped to the space: a level-6 node of a 32-chunk space holds 32 x 32 chunks
    const FarNodeChunks big = farNodeChunks(node(6, 0, 0), 32);
    EXPECT_EQ(big.nx, 32);
    EXPECT_EQ(big.nz, 32);
}

// ---- the far cache file -------------------------------------------------------------------------------------------

namespace
{
std::shared_ptr<const FarBase> level1Base()
{
    const Plans& p           = farPlans(3);
    const SpaceGeneration& s = p.space();
    const RegionId n         = node(1, 2, 2);
    return std::make_shared<const FarBase>(FarBaseBuilder::build(s, n, uniformRuns(n, 3, 32), farHashOf(s), nullptr));
}

bool sameBase(const FarBase& a, const FarBase& b)
{
    if (!(a.node == b.node) || a.key != b.key || a.versions != b.versions || a.chunkFirst != b.chunkFirst ||
        a.instances.size() != b.instances.size())
        return false;
    for (size_t i = 0; i < a.instances.size(); ++i)
        if (!sameInstance(a.instances[i], b.instances[i])) return false;
    return true;
}
}  // namespace

TEST(FarCache, RoundTrip)
{
    const auto base                  = level1Base();
    const std::vector<uint8_t> bytes = FarCache::encode(*base);
    FarBase decoded;
    std::string error;
    ASSERT_TRUE(FarCache::decode(bytes, base->key, base->node, 32, base->versions, 256, decoded, error)) << error;
    EXPECT_TRUE(sameBase(*base, decoded));
    // Through a file system: the path of the plan and the node, a hit after the write
    FarCacheSetup setup;
    auto fs          = std::make_shared<MemorySaveFileSystem>();
    setup.fileSystem = fs;
    FarCache cache(setup);
    ASSERT_TRUE(cache.enabled());
    const SpaceGeneration& s = farPlans(3).space();
    FarBase read;
    EXPECT_FALSE(cache.read(s, base->node, base->key, base->versions, read));
    cache.write(s, *base);
    EXPECT_TRUE(fs->exists(FarCache::nodePath(s, base->node)));
    EXPECT_NE(FarCache::nodePath(s, base->node).find("/0/1/2.2.sgfar"), std::string::npos);
    ASSERT_TRUE(cache.read(s, base->node, base->key, base->versions, read));
    EXPECT_TRUE(sameBase(*base, read));
    EXPECT_EQ(cache.stats().hits, 1u);
    EXPECT_EQ(cache.stats().misses, 1u);
    EXPECT_EQ(cache.stats().writes, 1u);
    // No temporary file is left behind
    std::vector<std::string> names;
    ASSERT_TRUE(fs->list(FarCache::planDirectory(s) + "/0/1", names, nullptr));
    EXPECT_EQ(names, std::vector<std::string>{"2.2.sgfar"});
}

// A corrupt file or one of another key is a miss (counted, logged once); the request regenerates and rewrites it
TEST(FarCache, CorruptOrForeignFileIsRegenerated)
{
    const auto base            = level1Base();
    std::vector<uint8_t> bytes = FarCache::encode(*base);
    FarBase out;
    std::string error;
    for (size_t at : {size_t(0), size_t(5), size_t(12), bytes.size() / 2, bytes.size() - 1})
    {
        std::vector<uint8_t> bad = bytes;
        bad[at] ^= 0x41;
        EXPECT_FALSE(FarCache::decode(bad, base->key, base->node, 32, base->versions, 256, out, error)) << at;
    }
    EXPECT_FALSE(FarCache::decode(bytes, base->key + 1, base->node, 32, base->versions, 256, out, error));
    EXPECT_FALSE(FarCache::decode(std::vector<uint8_t>(bytes.begin(), bytes.end() - 3), base->key, base->node, 32,
                                  base->versions, 256, out, error));
    // Regression (CodeRabbit #97): a slot beyond the generator's table passed and convertTier indexed it
    ASSERT_FALSE(base->instances.empty());
    EXPECT_FALSE(FarCache::decode(bytes, base->key, base->node, 32, base->versions, 0, out, error));
    EXPECT_NE(error.find("slot"), std::string::npos) << error;

    // Through requestFarBase: the corrupt file is a miss, the base is built and the file rewritten
    FarCacheSetup setup;
    auto fs          = std::make_shared<MemorySaveFileSystem>();
    setup.fileSystem = fs;
    auto disk        = std::make_shared<FarCache>(setup);
    const Plans& p   = farPlans(3);
    auto spacePtr    = p.plans.spaces[0];
    disk->write(*spacePtr, *base);
    const std::string path = FarCache::nodePath(*spacePtr, base->node);
    std::vector<uint8_t> file;
    ASSERT_TRUE(fs->readAll(path, file, nullptr));
    file[40] ^= 0x7F;
    ASSERT_TRUE(fs->writeNew(path, file.data(), file.size(), nullptr));
    // Its own content cache (the base is not found in memory)
    auto cache = std::make_shared<ContentCache>();
    ContentSource source(spacePtr, cache);
    StreamingPool pool(2);
    std::shared_ptr<const FarBase> result;
    auto request = source.requestFarBase(pool, base->node, uniformRuns(base->node, 3, 32), farHashOf(*spacePtr),
                                         nullptr, disk, 0, [&](std::shared_ptr<const FarBase> b) { result = b; });
    for (int i = 0; i < 100000 && !result; ++i)
    {
        if (!pool.runOneOnCaller()) pool.waitIdleFor(0.01);
        pool.drain();
    }
    ASSERT_TRUE(result);
    EXPECT_FALSE(request->fromDisk);
    EXPECT_TRUE(sameBase(*base, *result));
    EXPECT_EQ(disk->stats().invalid, 1u);
    EXPECT_EQ(disk->stats().writes, 2u);
    // The rewritten file is a hit now
    FarBase again;
    EXPECT_TRUE(disk->read(*spacePtr, base->node, base->key, base->versions, again));
    EXPECT_EQ(cache->findFar(base->key), result);
}

// At world creation the world's plan directories are stamped; other plans are removed, the least recently used first,
// while the cache exceeds maxBytes
TEST(FarCache, SizeBoundRemovesOtherPlans)
{
    auto fs  = std::make_shared<MemorySaveFileSystem>();
    auto put = [&](const std::string& dir, uint64_t stamp, size_t bytes)
    {
        std::string path;
        for (size_t pos = 0; pos != std::string::npos;)
        {
            pos  = dir.find('/', pos + 1);
            path = dir.substr(0, pos);
            if (!fs->isDirectory(path))
            {
                ASSERT_TRUE(fs->makeDirectory(path, nullptr));
            }
        }
        std::vector<uint8_t> s(8);
        for (int i = 0; i < 8; ++i) s[size_t(i)] = uint8_t(stamp >> (8 * i));
        ASSERT_TRUE(fs->writeNew(dir + "/last_used", s.data(), s.size(), nullptr));
        std::vector<uint8_t> data(bytes, 1);
        ASSERT_TRUE(fs->makeDirectory(dir + "/0", nullptr));
        ASSERT_TRUE(fs->writeNew(dir + "/0/node.sgfar", data.data(), data.size(), nullptr));
    };
    put("gen/1/00000000000000aa", 5, 1000);
    put("gen/1/00000000000000bb", 2, 1000);
    put("gen/2/00000000000000cc", 9, 1000);
    put("other/1/00000000000000dd", 1, 1000);
    FarCacheSetup setup;
    setup.fileSystem = fs;
    setup.maxBytes   = 2100;
    FarCache cache(setup);
    // The world uses bb (the second oldest) and a new plan ee
    cache.openWorld({"gen/1/00000000000000bb", "gen/3/00000000000000ee"});
    EXPECT_FALSE(fs->exists("other/1/00000000000000dd")) << "the oldest other plan";
    EXPECT_FALSE(fs->exists("gen/1/00000000000000aa")) << "then stamp 5";
    EXPECT_TRUE(fs->exists("gen/1/00000000000000bb")) << "the world's own plan stays";
    EXPECT_TRUE(fs->exists("gen/2/00000000000000cc")) << "within the bound after two removals";
    EXPECT_EQ(cache.stats().removedPlans, 2u);
    // The world's plans carry the next stamp (10)
    std::vector<uint8_t> stamp;
    ASSERT_TRUE(fs->readAll("gen/3/00000000000000ee/last_used", stamp, nullptr));
    ASSERT_EQ(stamp.size(), 8u);
    EXPECT_EQ(stamp[0], 10);
    ASSERT_TRUE(fs->readAll("gen/1/00000000000000bb/last_used", stamp, nullptr));
    EXPECT_EQ(stamp[0], 10);
}

// ---- the far system -----------------------------------------------------------------------------------------------

namespace
{
// A far world: the far test setup (v3) with a recording sink in View mode and small far distances (D0, view distance)
struct FarWorld
{
    RecordingRenderSink sink;
    std::unique_ptr<World> w;
    explicit FarWorld(double d0 = 64, double view = 400, double ratio = 2,
                      std::shared_ptr<ContentCache> cache            = nullptr,
                      const std::function<void(WorldSetup&)>& adjust = {})
    {
        WorldSetup s = FarTest::farTestSetup(3, 4, 256, cache);
        if (adjust) adjust(s);
        w = std::make_unique<World>(s);
        FarTest::attachView(*w, sink);
        FarContentSettings f;
        f.fullDistance = d0;
        f.viewDistance = view;
        f.levelRatio   = ratio;
        w->setFarContentSettings(f);
    }
    FarContentSystem& far() { return w->farContentForUpdate(); }
    void settings(const std::function<void(FarContentSettings&)>& change)
    {
        FarContentSettings f = far().settings();
        change(f);
        w->setFarContentSettings(f);
    }
    bool complete(const Vec3& c) { return far().viewUpdate(0, c, true); }
    // One budgeted update, then the pool finishes the requested jobs (no wait on time; their results are applied by
    // the next update)
    void update(const Vec3& c)
    {
        far().viewUpdate(0, c, false);
        w->terrain().streamingPool().waitIdle();
    }
};

struct LiveKey
{
    ChunkId chunk;
    uint32_t key = 0;
    bool operator<(const LiveKey& o) const { return std::tie(chunk, key) < std::tie(o.chunk, o.key); }
};

// Every live instance of the sink by (chunk, key); duplicates (an overlap of two nodes) fail
std::map<LiveKey, StaticInstance> live(const RecordingRenderSink& sink)
{
    std::map<LiveKey, StaticInstance> out;
    for (const auto& [id, set] : sink.instanceSets())
    {
        const Vec3 o = regionOrigin(set.region);
        for (const StaticInstance& si : set.instances)
        {
            LiveKey k;
            k.chunk.space = set.region.space;
            k.chunk.x     = int32_t(std::floor((o.x() + si.position[0]) / chunkSize));
            k.chunk.z     = int32_t(std::floor((o.z() + si.position[2]) / chunkSize));
            k.key         = si.key;
            EXPECT_TRUE(out.emplace(k, si).second)
                << "an instance in two installed nodes: chunk " << k.chunk.x << " " << k.chunk.z << " key " << k.key;
        }
    }
    return out;
}

// How often each chunk is covered by an installed node
std::map<std::pair<int32_t, int32_t>, int> coverage(const FarContentSystem& f)
{
    std::map<std::pair<int32_t, int32_t>, int> out;
    for (const RegionId& n : f.installedNodes())
    {
        const FarNodeChunks c = farNodeChunks(n, 32);
        for (int32_t z = c.z0; z < c.z0 + c.nz; ++z)
            for (int32_t x = c.x0; x < c.x0 + c.nx; ++x) out[{x, z}]++;
    }
    return out;
}

double chunkDistance(int32_t x, int32_t z, const Vec3& p)
{
    const double x0 = x * chunkSize, z0 = z * chunkSize;
    const double dx = std::max({x0 - p.x(), 0.0, p.x() - (x0 + chunkSize)});
    const double dz = std::max({z0 - p.z(), 0.0, p.z() - (z0 + chunkSize)});
    return std::sqrt(dx * dx + dz * dz);
}

int lambdaOf(World& w, uint16_t version, const InstanceKey& k)
{
    const Generator& g = *w.generation().space(0).generator;
    const int top      = w.spaceTemplate(0).farLevels;
    int l              = 0;
    while (l < top && k.counter < g.keptCount(version, k.generatorSlot, l + 1)) l++;
    return l;
}

// H5: every tier-1 instance of the chunks around the camera whose origin lies within min(V(λ), viewDistance) is drawn
// by an installed node (checked against the level-0 bases: the full chunk content)
void expectVisibleInstalled(FarWorld& fw, const Vec3& cam)
{
    World& w                                      = *fw.w;
    const FarContentSystem& f                     = fw.far();
    const std::map<LiveKey, StaticInstance> drawn = live(fw.sink);
    const double view                             = f.settings().viewDistance;
    int checked = 0, visible = 0;
    for (int32_t z = 0; z < 32; ++z)
        for (int32_t x = 0; x < 32; ++x)
        {
            if (chunkDistance(x, z, cam) > view) continue;
            const std::shared_ptr<const FarBase> b = fw.far().farBaseNow(node(0, x, z));
            for (const TierOneInstance& t : b->instances)
            {
                const int l        = lambdaOf(w, b->versions[0], t.key);
                const double limit = l >= w.spaceTemplate(0).farLevels ? view : std::min(f.visibleDistance(0, l), view);
                const Vec3 p(x * chunkSize + t.x / 256.0, t.y / 1024.0, z * chunkSize + t.z / 256.0);
                checked++;
                if ((p - cam).norm() >= limit) continue;
                visible++;
                LiveKey k;
                k.chunk = chunk(x, z);
                k.key   = t.key.generatorSlot << 24 | t.key.counter;
                ASSERT_TRUE(drawn.count(k))
                    << "instance " << t.key.generatorSlot << ":" << t.key.counter << " of chunk " << x << " " << z
                    << " (λ " << l << ", distance " << (p - cam).norm() << ") is visible but not installed";
            }
        }
    EXPECT_GT(visible, 0);
    EXPECT_GT(checked, visible) << "some instances are beyond their V(λ)";
}

const Vec3 kSquareCam(1530, 60, 1450);
}  // namespace

// The swap invariant over a 40-frame path with budgeted updates: no chunk is covered by two installed nodes, and a
// chunk of the view disc that was covered stays covered (no hole while the new nodes are built)
TEST(FarSelection, NoGapsNoOverlap)
{
    FarWorld fw;
    Vec3 cam(1300, 60, 1300);
    ASSERT_TRUE(fw.complete(cam));
    auto before = coverage(fw.far());
    for (int frame = 0; frame < 40; ++frame)
    {
        cam += Vec3(12, 0, 7);
        fw.update(cam);
        const auto now = coverage(fw.far());
        for (const auto& [c, n] : now) ASSERT_EQ(n, 1) << "chunk " << c.first << " " << c.second << " frame " << frame;
        for (const auto& [c, n] : before)
            if (chunkDistance(c.first, c.second, cam) < fw.far().settings().viewDistance)
            {
                ASSERT_TRUE(now.count(c)) << "a hole at chunk " << c.first << " " << c.second << " frame " << frame;
            }
        live(fw.sink);
        before = now;
    }
    EXPECT_GT(fw.far().stats().swaps, 2u);
}

TEST(FarSelection, VisibleInstancesAreInstalled)
{
    FarWorld fw;
    for (const Vec3& cam : {Vec3(1300, 60, 1300), Vec3(1450, 40, 1520), Vec3(1700, 120, 1350)})
    {
        ASSERT_TRUE(fw.complete(cam));
        expectVisibleInstalled(fw, cam);
    }
}

// The H5 invariant holds for every level ratio (the selection uses V(L - 1) with the same r)
TEST(FarContent, LevelRatioKeepsVisibleInstancesInstalled)
{
    for (double r : {1.6, 1.25})
    {
        FarWorld fw(64, 300, r);
        const Vec3 cam(1450, 40, 1520);
        ASSERT_TRUE(fw.complete(cam));
        expectVisibleInstalled(fw, cam);
    }
}

// A refined node stays refined up to V(L - 1) * (1 + 2h) and is refined only below V(L - 1) * (1 + h)
TEST(FarSelection, Hysteresis)
{
    FarWorld fw;
    // The level-1 node (1, 2, 2): x in [1024, 1536) m; V(0) = 64, h = 0.15: refined below 73.6 m, kept to 83.2 m
    const RegionId p = node(1, 2, 2);
    auto at          = [&](double dx) { return Vec3(1536 + dx, 50, 1200); };
    ASSERT_TRUE(fw.complete(at(90)));
    EXPECT_TRUE(fw.far().installed(p));
    ASSERT_TRUE(fw.complete(at(80)));
    EXPECT_TRUE(fw.far().installed(p)) << "not refined between (1 + h) and (1 + 2h)";
    ASSERT_TRUE(fw.complete(at(70)));
    EXPECT_FALSE(fw.far().installed(p)) << "refined below (1 + h)";
    EXPECT_TRUE(fw.far().installed(node(0, 5, 4)));
    ASSERT_TRUE(fw.complete(at(80)));
    EXPECT_FALSE(fw.far().installed(p)) << "stays refined below (1 + 2h)";
    ASSERT_TRUE(fw.complete(at(90)));
    EXPECT_TRUE(fw.far().installed(p)) << "coarsened beyond (1 + 2h)";
}

// nodesPerUpdate pool requests and one swap per update with installBytesPerUpdate 1
TEST(FarSelection, BudgetsHold)
{
    FarWorld fw(64, 300);
    fw.settings(
        [](FarContentSettings& f)
        {
            f.nodesPerUpdate        = 1;
            f.installBytesPerUpdate = 1;
        });
    const Vec3 cam(2300, 60, 900);
    for (int i = 0; i < 200; ++i)
    {
        const FarContentSystem::Stats a = fw.far().stats();
        fw.update(cam);
        const FarContentSystem::Stats b = fw.far().stats();
        EXPECT_LE((b.requests - b.memoryHits) - (a.requests - a.memoryHits), 1u);
        EXPECT_LE(b.swaps - a.swaps, 1u);
        if (fw.far().readiness(0, cam, 1e9) == 1.0 && b.desiredNodes > 0) break;
    }
    EXPECT_EQ(fw.far().readiness(0, cam, 1e9), 1.0);
    EXPECT_GT(fw.far().stats().swaps, 3u);
}

// Regression (S27 review): the resident cap was advisory (only an installed count above it stopped refining; built
// nodes still installed), so a world larger than the device's instance buffer exited in SubAllocatedBuffer::grow. Every
// swap now stays below effectiveCap: completeView finishes, refusals keep the coarser node, a path stays below the cap
TEST(FarSelection, ResidentCapHolds)
{
    uint64_t full = 0;
    {
        FarWorld fw(64, 400);
        ASSERT_TRUE(fw.complete(kSquareCam));
        full = fw.far().stats().residentInstances;
    }
    ASSERT_GT(full, 1000u);
    FarWorld fw(64, 400);
    // effectiveCap = 0.8 * limit = half of what the view wants
    fw.sink.instanceLimitForTests = full * 5 / 8;
    const uint64_t cap            = fw.far().effectiveCap();
    ASSERT_LT(cap, full);
    ASSERT_TRUE(fw.complete(kSquareCam)) << "completeView must not wait for refused nodes";
    EXPECT_LE(fw.far().stats().residentInstances, cap);
    EXPECT_GT(fw.far().stats().capLimited, 0u);
    EXPECT_FALSE(fw.far().installedNodes().empty());
    Vec3 cam = kSquareCam;
    for (int frame = 0; frame < 20; ++frame)
    {
        cam += Vec3(15, 0, -9);
        fw.update(cam);
        ASSERT_LE(fw.far().stats().residentInstances, cap) << "frame " << frame;
        for (const auto& [c, n] : coverage(fw.far())) ASSERT_EQ(n, 1) << "chunk " << c.first << " " << c.second;
    }
}

// completeView's deadline: nothing is waited for after it (false, the far nodes incomplete); without one every desired
// node is installed. Held jobs: the build cannot finish before the latch opens
TEST(FarSelection, CompleteWithinDeadline)
{
    FarWorld fw(64, 200, 2, std::make_shared<ContentCache>());
    std::mutex m;
    std::condition_variable cv;
    bool open                    = false;
    const std::thread::id caller = std::this_thread::get_id();
    const auto deadline          = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
    // The workers wait for the latch; a job run by the caller (completeView runs queued jobs) waits out the deadline
    fw.far().jobHookForTests = [&]()
    {
        std::unique_lock<std::mutex> lock(m);
        if (std::this_thread::get_id() == caller)
            cv.wait_until(lock, deadline, [&] { return open; });
        else
            cv.wait(lock, [&] { return open; });
    };
    const Vec3 cam(600, 60, 600);
    EXPECT_FALSE(fw.far().viewUpdate(0, cam, true, std::chrono::duration<double>(deadline.time_since_epoch()).count()));
    // The held workers' nodes are missing (a job the caller ran may have finished at the deadline)
    EXPECT_LT(fw.far().readiness(0, cam, 1e9), 1.0);
    {
        std::lock_guard<std::mutex> lock(m);
        open = true;
    }
    cv.notify_all();
    EXPECT_TRUE(fw.complete(cam));
    EXPECT_FALSE(fw.far().installedNodes().empty());
    EXPECT_EQ(fw.far().readiness(0, cam, 1e9), 1.0);
    fw.far().jobHookForTests = nullptr;
}

// Readiness: the installed fraction of the desired nodes within the radius, part of World::spaceReadiness
TEST(FarSelection, ReadinessCountsDesiredNodes)
{
    FarWorld fw;
    const Vec3 cam(1300, 60, 1300);
    EXPECT_EQ(fw.far().readiness(0, cam, 300), 0.0);
    EXPECT_LT(fw.w->spaceReadiness(0, cam, 300), 1.0);
    ASSERT_TRUE(fw.complete(cam));
    EXPECT_EQ(fw.far().readiness(0, cam, 300), 1.0);
    // The terrain's part is not requested here (no terrain view update): the far part alone
    EXPECT_EQ(fw.w->farContent().readiness(0, cam, 1e9), 1.0);
    // Another camera: its nodes are not installed
    EXPECT_LT(fw.far().readiness(0, Vec3(6000, 60, 6000), 300), 1.0);
    // A space without far content counts as ready
    EXPECT_EQ(fw.far().readiness(1, Vec3(100, 0, 100), 300), 1.0);
}

// viewDistance below V(1): the view distance limits every λ (incl. the top level and static parts: the GPU fades them
// over the last band of min(V(λ), viewDistance)), so a node leaves only beyond the view distance (horizontal distance
// above it: every instance has faded out)
TEST(FarSelection, ViewDistanceBelowV1Fades)
{
    FarWorld fw(200, 300);
    Vec3 cam(1300, 60, 1300);
    ASSERT_TRUE(fw.complete(cam));
    int dropped = 0;
    for (int step = 0; step < 4; ++step)
    {
        const auto before = coverage(fw.far());
        cam += Vec3(150, 0, 0);
        ASSERT_TRUE(fw.complete(cam));
        const auto now = coverage(fw.far());
        for (const auto& [c, n] : before)
            if (!now.count(c))
            {
                dropped++;
                EXPECT_GT(chunkDistance(c.first, c.second, cam), fw.far().settings().viewDistance);
            }
    }
    EXPECT_GT(dropped, 0);
    // Far-managed with a level: the static parts λ 15, the top level 14
    bool statics = false;
    for (const auto& [k, si] : live(fw.sink))
    {
        EXPECT_TRUE(si.flags & Vulkan::kFarManagedFlag);
        statics = statics || (si.flags & 15) == Vulkan::kFarAlwaysLevel;
    }
    (void)statics;
}

namespace
{
// The camera positions of the level-L node containing chunk (5, 5) at D0 16 (V(L) = 16 * 2^L, h 0.15): the node is
// desired where its distance lies in [V(L - 1) (1 + h), V(L) (1 + h)) (z inside the node)
Vec3 levelCam(int level)
{
    switch (level)
    {
        case 0:
            return kSquareCam;
        case 1:
            return Vec3(1536 + 25, 50, 1450);
        case 2:
            return Vec3(2048 + 50, 50, 1450);
        case 3:
            return Vec3(2048 + 100, 50, 1450);
        default:
            return Vec3(4096 + 160, 50, 1450);
    }
}

// Every tombstone of the chunks' records that the installed nodes hold is drawn at scale 0 (or not at all)
int expectTombstonesHidden(FarWorld& fw, const std::vector<ChunkId>& chunks)
{
    const auto drawn = live(fw.sink);
    int hidden       = 0;
    for (const ChunkId& c : chunks)
    {
        const ChunkRecord* r = fw.w->chunkRecord(c);
        if (!r) continue;
        for (const InstanceKey& k : r->tombstones)
        {
            LiveKey lk;
            lk.chunk = c;
            lk.key   = k.generatorSlot << 24 | k.counter;
            auto it  = drawn.find(lk);
            if (it == drawn.end()) continue;
            EXPECT_EQ(it->second.scale, 0.0f) << "tombstone " << k.generatorSlot << ":" << k.counter << " of chunk "
                                              << c.x << " " << c.z << " is drawn";
            hidden++;
        }
    }
    return hidden;
}
}  // namespace

// The S27a acceptance test: every instance in a 60 m square across the chunk border x = 1536 is tombstoned; the nodes
// of levels 0..4 containing it (a camera path that refines and coarsens twice) show them at scale 0 or not at all,
// also after a save / load and after a terrain edit that tombstones more (TombstoneOnEdit)
TEST(FarSet, TombstonedAreaStaysClearedAtAllLevels)
{
    FarWorld fw(16, 200);
    World& w                    = *fw.w;
    std::vector<ChunkId> chunks = {chunk(5, 5), chunk(6, 5)};
    int dead                    = 0;
    for (const ChunkId& c : chunks)
        for (const TierOneInstance& t : w.generation().chunkPlacement(c, w.effectivePlacementVersion(c))->instances)
        {
            const double x = c.x * chunkSize + t.x / 256.0, z = c.z * chunkSize + t.z / 256.0;
            if (x < 1506 || x >= 1566 || z < 1420 || z >= 1480) continue;
            w.tombstone(c, t.key);
            dead++;
        }
    ASSERT_GT(dead, 20);
    std::set<int> levels;
    auto visit = [&](int level)
    {
        const Vec3 cam = levelCam(level);
        fw.settings([&](FarContentSettings& f) { f.viewDistance = level == 4 ? 200 : 140; });
        ASSERT_TRUE(fw.complete(cam));
        const RegionId n = farNodeOf(chunk(5, 5), level);
        EXPECT_TRUE(fw.far().installed(n)) << "level " << level;
        if (fw.far().installed(n)) levels.insert(level);
        EXPECT_GT(expectTombstonesHidden(fw, chunks), 0) << "level " << level;
    };
    // Refine 4 -> 0, coarsen 0 -> 4, refine again
    for (int l : {4, 3, 2, 1, 0, 2, 4, 1, 0}) visit(l);
    EXPECT_EQ(levels, (std::set<int>{0, 1, 2, 3, 4}));

    // After a save / load: the records come back with the load
    const std::vector<uint8_t> save = w.save();
    FarWorld loaded(16, 200);
    ASSERT_TRUE(loaded.w->tryLoad(save).ok());
    for (int l : {0, 2, 4})
    {
        loaded.settings([&](FarContentSettings& f) { f.viewDistance = l == 4 ? 200 : 140; });
        ASSERT_TRUE(loaded.complete(levelCam(l)));
        EXPECT_GT(expectTombstonesHidden(loaded, chunks), 0) << "loaded, level " << l;
    }

    // A terrain edit tombstones the TombstoneOnEdit trees whose surface moved: diffed into the installed nodes at once
    fw.settings([&](FarContentSettings& f) { f.viewDistance = 140; });
    ASSERT_TRUE(fw.complete(levelCam(1)));
    const size_t before = w.chunkRecord(chunk(5, 5))->tombstones.size();
    TerrainBrush b;
    b.op       = TerrainBrush::Add;
    b.center   = Vec3(1450, 0, 1350);
    b.radius   = 20;
    b.strength = 3;
    w.editTerrain(0, b);
    ASSERT_GT(w.chunkRecord(chunk(5, 5))->tombstones.size(), before);
    EXPECT_GT(expectTombstonesHidden(fw, chunks), 0);
    fw.update(levelCam(1));
    EXPECT_GT(expectTombstonesHidden(fw, chunks), 0);
    ASSERT_TRUE(fw.complete(levelCam(0)));
    EXPECT_GT(expectTombstonesHidden(fw, chunks), 0);
}

// The S27a acceptance test: a level-2 node with records at v2 (injected) and v3 and chunks without records: every
// chunk's instances equal its own version's filtered content, the version runs and the far key reflect it; a record
// change rebuilds only the nodes containing that chunk (a new key)
TEST(FarSet, MixedPlacementVersions)
{
    // A world pinned at plan v2 (loaded from a v2 world's save) with the current placement v3: v2 records are valid
    FarWorld fw(16, 200);
    {
        World v2(FarTest::farTestSetup(2));
        ASSERT_TRUE(fw.w->tryLoad(v2.save()).ok());
    }
    World& w = *fw.w;
    ASSERT_EQ(w.generation().space(0).pinned, 2);
    ASSERT_EQ(w.generation().space(0).current, 3);
    const RegionId n  = node(2, 1, 1);
    const ChunkId c2  = chunk(5, 5);
    const ChunkId c3  = chunk(6, 6);
    const auto placed = w.generation().chunkPlacement(c3, 3);
    ASSERT_FALSE(placed->instances.empty());
    w.contentRecordsForUpdate().injectForTests(c2, 2, {});
    w.onRecordChanged(c2);
    w.contentRecordsForUpdate().injectForTests(c3, 3, {placed->instances.front().key});
    w.onRecordChanged(c3);
    const std::vector<VersionRun> runs = farVersionRuns(w, n);
    // Chunks 4..7 x 4..7 row-major: (5, 5) is index 5
    EXPECT_EQ(runs, (std::vector<VersionRun>{{3, 5}, {2, 1}, {3, 10}}));
    const std::shared_ptr<const FarBase> b = fw.far().farBaseNow(n);
    const SpaceGeneration& sp              = w.generation().space(0);
    // The full chunks of the node generated in parallel first (test speed: their chunk bases)
    JobPool pool(3);
    pool.parallelFor(0, b->chunkCount(), 1,
                     [&](int64_t lo, int64_t hi)
                     {
                         for (int64_t k = lo; k < hi; ++k)
                         {
                             const ChunkId c = b->chunk(int32_t(k));
                             generatePlacement(w.generation().cache(), sp, c, c == c2 ? 2 : 3);
                         }
                     });
    EXPECT_NE(b->key, FarBaseBuilder::key(sp, n, uniformRuns(n, 3, 32), w.generators().find(sp.generatorId)->farHash));
    for (int32_t k = 0; k < b->chunkCount(); ++k)
    {
        const ChunkId c  = b->chunk(k);
        const uint16_t v = c == c2 ? 2 : 3;
        EXPECT_EQ(b->versions[size_t(k)], v);
        const std::vector<TierOneInstance> expected = filtered(sp, w.generation().cache(), c, v, 2);
        ASSERT_EQ(b->chunkFirst[size_t(k) + 1] - b->chunkFirst[size_t(k)], expected.size()) << c.x << " " << c.z;
        for (size_t i = 0; i < expected.size(); ++i)
            ASSERT_TRUE(sameInstance(b->instances[b->chunkFirst[size_t(k)] + i], expected[i]));
    }
    // Installed (the level-2 node at the camera of levelCam(2)), then the record of (5, 5) goes: only the nodes
    // containing it are rebuilt
    // The view distance just beyond the node (test speed: few other nodes)
    fw.settings([&](FarContentSettings& f) { f.viewDistance = 60; });
    ASSERT_TRUE(fw.complete(levelCam(2)));
    ASSERT_TRUE(fw.far().installed(n));
    EXPECT_EQ(fw.far().baseOf(n)->key, b->key);
    std::map<RegionId, std::shared_ptr<const FarBase>> bases;
    for (const RegionId& id : fw.far().installedNodes()) bases[id] = fw.far().baseOf(id);
    const uint64_t rebuilds = fw.far().stats().rebuilds;
    w.contentRecordsForUpdate().erase(c2);
    w.onRecordChanged(c2);
    EXPECT_EQ(fw.far().stats().rebuilds, rebuilds + 1);
    ASSERT_TRUE(fw.complete(levelCam(2)));
    for (const RegionId& id : fw.far().installedNodes())
    {
        if (id == n)
        {
            EXPECT_NE(fw.far().baseOf(id)->key, b->key);
            EXPECT_EQ(fw.far().baseOf(id)->versions[5], 3);
        }
        else if (bases.count(id))
        {
            EXPECT_EQ(fw.far().baseOf(id), bases[id]) << "another node was rebuilt";
        }
    }
}

// A ReSnapOnEdit far instance (the rocks) of an edited chunk: y + Δ_L at a level >= 1 (the deltas at the node's
// level-L samples interpolated), the exact surface rule at level 0; rebuilt nodes equal the live re-snapped ones
TEST(FarSet, ResnapUsesLevelDeltas)
{
    FarWorld fw(16, 140);
    World& w         = *fw.w;
    const ChunkId c  = chunk(5, 5);
    const RegionId n = node(1, 2, 2);
    ASSERT_TRUE(fw.complete(levelCam(1)));
    ASSERT_TRUE(fw.far().installed(n));
    TerrainBrush b;
    b.op       = TerrainBrush::Subtract;
    b.center   = Vec3(1350, 0, 1350);
    b.radius   = 30;
    b.strength = 4;
    w.editTerrain(0, b);
    fw.update(levelCam(1));
    const auto drawn         = live(fw.sink);
    const FarSummary summary = deriveFarSummary(w, n);
    const FarNodeChunks nc   = farNodeChunks(n, 32);
    const FarChunkState* st  = summary.find(nc.indexOf(c.x, c.z));
    ASSERT_TRUE(st && !st->deltas.empty());
    EXPECT_EQ(summary.step, 4);
    const std::shared_ptr<const FarBase> base = fw.far().baseOf(n);
    int moved = 0, rocks = 0;
    const int32_t k = nc.indexOf(c.x, c.z);
    for (uint32_t i = base->chunkFirst[size_t(k)]; i < base->chunkFirst[size_t(k) + 1]; ++i)
    {
        const TierOneInstance& t = base->instances[i];
        if (t.key.generatorSlot != 1) continue;
        rocks++;
        LiveKey lk;
        lk.chunk = c;
        lk.key   = 1u << 24 | t.key.counter;
        ASSERT_TRUE(drawn.count(lk));
        const int32_t y = clampTerrainHeight(t.y + farDeltaAt(summary, *st, t.x, t.z));
        EXPECT_EQ(drawn.at(lk).position[1], float(y) / 1024.0f);
        moved += y != t.y;
    }
    EXPECT_GT(rocks, 0);
    EXPECT_GT(moved, 0);
    // Rebuilt from scratch: the same instances as the live re-snapped ones
    fw.settings([](FarContentSettings&) {});
    ASSERT_TRUE(fw.complete(levelCam(1)));
    const auto rebuilt = live(fw.sink);
    for (const auto& [key, si] : drawn)
    {
        ASSERT_TRUE(rebuilt.count(key));
        EXPECT_EQ(std::memcmp(&rebuilt.at(key), &si, sizeof(StaticInstance)), 0);
    }
    // Level 0: the exact surface rule over the edited level-0 samples
    ASSERT_TRUE(fw.complete(levelCam(0)));
    const auto zero                         = live(fw.sink);
    const std::shared_ptr<const FarBase> b0 = fw.far().baseOf(node(0, 5, 5));
    ASSERT_TRUE(b0);
    for (const TierOneInstance& t : b0->instances)
    {
        if (t.key.generatorSlot != 1) continue;
        LiveKey lk;
        lk.chunk = c;
        lk.key   = 1u << 24 | t.key.counter;
        EXPECT_EQ(zero.at(lk).position[1], float(tierOneSurface(w, c, t.x, t.z)) / 1024.0f);
    }
}

// Regression (CodeRabbit #97): resnapsPerUpdate was checked per node, so one update re-snapped every instance of a
// node's dirty area; now each update re-snaps at most the budget, the rest resumes, and the result equals a full drain
TEST(FarSet, ResnapBudgetPerInstance)
{
    FarWorld fw(16, 140);
    World& w = *fw.w;
    fw.settings([](FarContentSettings& f) { f.resnapsPerUpdate = 1; });
    const RegionId n = node(1, 2, 2);
    ASSERT_TRUE(fw.complete(levelCam(1)));
    ASSERT_TRUE(fw.far().installed(n));
    TerrainBrush b;
    b.op       = TerrainBrush::Subtract;
    b.center   = Vec3(1350, 0, 1350);
    b.radius   = 30;
    b.strength = 4;
    w.editTerrain(0, b);
    // An unchanged instance also takes its budget (resnapped counts the changed ones)
    int moving = 0;
    for (int u = 0; u < 150; ++u)
    {
        const uint64_t before = fw.far().stats().resnapped;
        fw.update(levelCam(1));
        const uint64_t done = fw.far().stats().resnapped - before;
        ASSERT_LE(done, 1u) << "update " << u;
        moving += int(done);
    }
    EXPECT_GT(moving, 2) << "the edit moves several instances, one per update";
    const auto budgeted = live(fw.sink);
    // A complete drain from scratch: the same instances
    fw.settings([](FarContentSettings& f) { f.resnapsPerUpdate = 1; });
    ASSERT_TRUE(fw.complete(levelCam(1)));
    const auto full = live(fw.sink);
    for (const auto& [key, si] : full)
    {
        ASSERT_TRUE(budgeted.count(key));
        EXPECT_EQ(std::memcmp(&budgeted.at(key), &si, sizeof(StaticInstance)), 0);
    }
}

// Far-managed flags: kFarManagedFlag | λ (λ = farLevels as kFarTopLevel), static parts λ 15; a space without far
// content keeps flags 0 (the content render sets)
TEST(FarContent, LevelZeroFlags)
{
    FarWorld fw(300, 400);
    World& w       = *fw.w;
    const Vec3 cam = kSquareCam;
    ASSERT_TRUE(fw.complete(cam));
    int statics = 0, tops = 0;
    for (const ChunkId& c : {chunk(5, 5), chunk(6, 6), chunk(4, 5)})
    {
        ASSERT_TRUE(fw.far().installed(node(0, c.x, c.z)));
        RegionId r                                  = node(0, c.x, c.z);
        const RecordingRenderSink::InstanceSet* set = fw.sink.instanceSetAt(r);
        ASSERT_TRUE(set);
        const std::shared_ptr<const FarBase> b = fw.far().baseOf(r);
        for (size_t i = 0; i < set->instances.size(); ++i)
        {
            const StaticInstance& si = set->instances[i];
            if (i < b->instances.size())
            {
                const int l = lambdaOf(w, 3, b->instances[i].key);
                EXPECT_EQ(si.flags, Vulkan::kFarManagedFlag | (l >= 4 ? Vulkan::kFarTopLevel : uint16_t(l)));
                tops += l >= 4;
            }
            else
            {
                EXPECT_EQ(si.flags, Vulkan::kFarManagedFlag | Vulkan::kFarAlwaysLevel);
                statics++;
            }
        }
    }
    EXPECT_GT(statics, 0);
    EXPECT_GT(tops, 0);
    // The far parameters reached the sink
    ASSERT_TRUE(fw.sink.farParameters());
    EXPECT_EQ(fw.sink.farParameters()->fullDistance, 300.0f);
    EXPECT_EQ(fw.sink.farParameters()->viewDistance, 400.0f);
    // Without far content: the content render sets, flags 0
    RecordingRenderSink plain;
    World flat(FarTest::farTestSetup(3, 0));
    FarTest::attachView(flat, plain);
    ASSERT_TRUE(flat.contentRenderForUpdate().viewUpdate(0, cam, true));
    const RecordingRenderSink::InstanceSet* set = plain.instanceSetAt(node(0, 5, 5));
    ASSERT_TRUE(set);
    for (const StaticInstance& si : set->instances) EXPECT_EQ(si.flags, 0);
    EXPECT_FALSE(flat.farContent().servesSpace(0));
}

// A record of another version: the installed node stays (drawn) until its rebuild is built, then it is replaced
TEST(FarContent, RecordChangeKeepsOldNodeUntilBuilt)
{
    FarWorld fw(16, 140);
    World& w = *fw.w;
    const Vec3 cam(2432, 60, 2432);
    const RegionId n = node(0, 9, 9);
    ASSERT_TRUE(fw.complete(cam));
    ASSERT_TRUE(fw.far().installed(n));
    const std::shared_ptr<const FarBase> old = fw.far().baseOf(n);
    const auto sets                          = fw.far().setsOf(n);
    std::mutex m;
    std::condition_variable cv;
    bool open                = false;
    fw.far().jobHookForTests = [&]()
    {
        std::unique_lock<std::mutex> lock(m);
        cv.wait(lock, [&] { return open; });
    };
    w.contentRecordsForUpdate().injectForTests(chunk(9, 9), 2, {});
    w.onRecordChanged(chunk(9, 9));
    for (int i = 0; i < 5; ++i) fw.far().viewUpdate(0, cam, false);
    EXPECT_TRUE(fw.far().installed(n));
    EXPECT_EQ(fw.far().baseOf(n), old);
    for (InstanceSetHandle h : sets) EXPECT_TRUE(fw.sink.instanceSet(h)) << "the old node is still drawn";
    EXPECT_GT(fw.far().pendingRequests(), 0);
    {
        std::lock_guard<std::mutex> lock(m);
        open = true;
    }
    cv.notify_all();
    for (int i = 0; i < 1000 && fw.far().baseOf(n) == old; ++i) fw.update(cam);
    ASSERT_NE(fw.far().baseOf(n), old);
    EXPECT_EQ(fw.far().baseOf(n)->versions[0], 2);
    for (InstanceSetHandle h : sets) EXPECT_FALSE(fw.sink.instanceSet(h));
    fw.far().jobHookForTests = nullptr;
}

// A far space's level-0 nodes equal the content render sets of the same chunks without far content (the tier-1
// instances, the static parts and the exact re-snap after an edit; only the flags differ)
TEST(FarContent, LevelZeroNodesEqualFullChunks)
{
    FarWorld fw(300, 400);
    World& w = *fw.w;
    TerrainBrush b;
    b.op       = TerrainBrush::Add;
    b.center   = Vec3(1350, 0, 1400);
    b.radius   = 25;
    b.strength = 3;
    w.editTerrain(0, b);
    const Vec3 cam(1450, 60, 1450);
    ASSERT_TRUE(fw.complete(cam));
    const std::vector<ChunkId> chunks = {chunk(5, 5), chunk(6, 6), chunk(4, 5)};
    std::map<ChunkId, std::vector<StaticInstance>> far;
    for (const ChunkId& c : chunks)
    {
        const RecordingRenderSink::InstanceSet* s = fw.sink.instanceSetAt(node(0, c.x, c.z));
        ASSERT_TRUE(s);
        far[c] = s->instances;
    }
    fw.settings([](FarContentSettings& f) { f.enabled = false; });
    ASSERT_TRUE(w.contentRenderForUpdate().viewUpdate(0, cam, true));
    for (const ChunkId& c : chunks)
    {
        const RecordingRenderSink::InstanceSet* s = fw.sink.instanceSetAt(node(0, c.x, c.z));
        ASSERT_TRUE(s) << c.x << " " << c.z;
        ASSERT_EQ(s->instances.size(), far[c].size());
        for (size_t i = 0; i < far[c].size(); ++i)
        {
            StaticInstance a = far[c][i];
            EXPECT_TRUE(a.flags & Vulkan::kFarManagedFlag);
            a.flags = 0;
            ASSERT_EQ(std::memcmp(&a, &s->instances[i], sizeof(StaticInstance)), 0) << c.x << " " << c.z << " " << i;
        }
    }
}

// A level-3 node installs one sub-set per level-2 block (4 x 4 chunks) with its own region
TEST(FarContent, SubSetsOfLargeNodes)
{
    FarWorld fw(16, 140);
    ASSERT_TRUE(fw.complete(levelCam(3)));
    const RegionId n = node(3, 0, 0);
    ASSERT_TRUE(fw.far().installed(n));
    const auto sets = fw.far().setsOf(n);
    ASSERT_EQ(sets.size(), 4u);
    std::set<RegionId> regions;
    size_t total = 0;
    for (InstanceSetHandle h : sets)
    {
        const RecordingRenderSink::InstanceSet* s = fw.sink.instanceSet(h);
        ASSERT_TRUE(s);
        EXPECT_EQ(s->region.level, 2);
        regions.insert(s->region);
        EXPECT_EQ(fw.sink.instanceSetAt(s->region), s);
        for (const StaticInstance& si : s->instances)
        {
            EXPECT_TRUE(si.position[0] >= 0 && si.position[0] < 1024 && si.position[2] >= 0 && si.position[2] < 1024);
            EXPECT_GE(si.flags & 15, 3) << "a level-3 node holds λ >= 3";
        }
        total += s->instances.size();
    }
    EXPECT_EQ(regions, (std::set<RegionId>{node(2, 0, 0), node(2, 1, 0), node(2, 0, 1), node(2, 1, 1)}));
    EXPECT_GE(total, fw.far().baseOf(n)->instances.size());
}

// S27b: a streaming client serves its far space too, but a node without its inputs (the region summary of a level >= 1
// node, the synced chunk of a level-0 node) is not built: completeView does not wait for it and readiness counts it as
// missing (the client has not joined here: nothing arrives)
TEST(FarContent, StreamingClientWaitsForInputs)
{
    auto transports = LoopbackTransport::createNetwork(2);
    auto setup      = [&](NetRole role, uint8_t peer)
    {
        WorldSetup s                          = FarTest::farTestSetup(3);
        s.config.streaming                    = true;
        s.config.spaceTemplates[0].fullRadius = 512;
        s.transport                           = transports[peer].get();
        s.role                                = role;
        s.localPeer                           = peer;
        return s;
    };
    World host(setup(NetRole::Host, 0));
    World client(setup(NetRole::Client, 1));
    RecordingRenderSink hs, cs;
    FarTest::attachView(host, hs);
    FarTest::attachView(client, cs);
    EXPECT_TRUE(host.farContent().servesSpace(0));
    EXPECT_TRUE(client.farContent().servesSpace(0));
    EXPECT_TRUE(client.farContentForUpdate().viewUpdate(0, kSquareCam, true, nowMs() / 1000 + 60));
    ASSERT_TRUE(cs.farParameters());
    EXPECT_EQ(cs.farParameters()->fullDistance, 512.0f);
    EXPECT_FALSE(client.farContent().desiredNodes().empty());
    EXPECT_TRUE(client.farContent().installedNodes().empty());
    EXPECT_EQ(client.farContent().pendingRequests(), 0);
    for (const RegionId& d : client.farContent().desiredNodes()) EXPECT_FALSE(client.farContent().inputsReady(d));
    EXPECT_LT(client.farContent().readiness(0, kSquareCam, 2000), 1.0);
}

// far_content through handleMessage: the settings and statistics, a settings change, a refused value
TEST(FarContent, ToolHandleMessage)
{
    FarWorld fw(64, 300);
    ASSERT_TRUE(fw.complete(Vec3(1300, 60, 1300)));
    McpServer server("test");
    auto api = registerWorldTools(server, *fw.w);
    Poller poller(server);
    auto call = [&](const json11::Json& args)
    {
        return server.handleMessage(
            McpRequest("tools/call", json11::Json::object{{"name", "far_content"}, {"arguments", args}}));
    };
    auto parse = [](const json11::Json& r)
    {
        std::string err;
        return json11::Json::parse(r["result"]["content"][0]["text"].string_value(), err);
    };
    json11::Json r = call(json11::Json::object{});
    ASSERT_FALSE(r["result"]["isError"].bool_value()) << r.dump();
    json11::Json j = parse(r);
    EXPECT_EQ(j["settings"]["full_distance"].number_value(), 64);
    EXPECT_EQ(j["settings"]["view_distance"].number_value(), 300);
    ASSERT_EQ(j["spaces"].array_items().size(), 1u);
    EXPECT_TRUE(j["spaces"][0]["served"].bool_value());
    EXPECT_EQ(j["spaces"][0]["far_levels"].number_value(), 4);
    EXPECT_GT(j["stats"]["resident_instances"].number_value(), 0);
    EXPECT_EQ(j["stats"]["nodes_per_level"].array_items().size(), size_t(kMaxFarLevels));
    EXPECT_FALSE(j["changed"].bool_value());
    r = call(json11::Json::object{{"level_ratio", 1.5}, {"min_pixels", 2}});
    ASSERT_FALSE(r["result"]["isError"].bool_value()) << r.dump();
    j = parse(r);
    EXPECT_TRUE(j["changed"].bool_value());
    EXPECT_EQ(fw.far().settings().levelRatio, 1.5);
    EXPECT_EQ(fw.far().settings().render.minPixels, 2.0f);
    EXPECT_EQ(j["stats"]["resident_instances"].number_value(), 0) << "a change selects again";
    r = call(json11::Json::object{{"level_ratio", 2.5}});
    EXPECT_TRUE(r["result"]["isError"].bool_value());
    r = call(json11::Json::object{{"unknown", 1}});
    EXPECT_TRUE(r["result"]["isError"].bool_value());
}

// ---- the committed far block --------------------------------------------------------------------------------------

// The v3 entry's far block of data/tests/engine/content_hashes.json reproduces (the thinning hash, the far bases of the
// level-1..3 nodes around site 0 and the shrine, the digest; on the committed content setup of 128 chunks; GCC, Clang
// with UBSan and MSVC in CI). SAIGA_UPDATE_CONTENT_HASHES=1 rewrites the file's far blocks and fails the run (here, not
// in test_engine_content: that binary is at its runtime ceiling)
TEST(FarHash, CommittedFarBlockReproduces)
{
    const std::string root = SAIGA_PROJECT_SOURCE_DIR;
    ASSERT_FALSE(root.empty()) << "the committed hashes need SAIGA_WRITE_PROJECT_DIR_TO_HEADER=ON";
    const auto env         = GetEnvIfSet("SAIGA_UPDATE_CONTENT_HASHES");
    const bool update      = env && *env == "1";
    const std::string file = root + "/data/tests/engine/content_hashes.json";
    const ContentHashReport report =
        checkFarHashes(ContentTest::contentTestSetup(3), file, update, FarTest::sharedFarCache(3));
    std::cout << report.summary() << std::endl;
    EXPECT_TRUE(report.ok) << report.summary();
    EXPECT_EQ(report.entries, 1);
}
