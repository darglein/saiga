/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The non-gating far content benchmark (docs/engine_design.md §17.7; S27a of docs/stages/S27_far_content.plan.md):
// band evaluations per second per level, the build of a node and the read of its far cache file, the selection's
// main-thread time per update and the far lag (desired nodes not installed) of a camera path with the asynchronous
// streaming pool. CI runs the quick form (the far test setup: 32 chunks at 2 m, a 400 m path; about 0.5 s);
// SAIGA_FAR_BENCHMARK=full the local form (the test generator v3 at 1 m over 128 chunks, farLevels 5, D0 1200 m, a 30
// km path at 200 m/s with 60 updates per second). Printed only (run it in the release build of AGENTS.md).

#include "saiga/core/util/env.h"
#include "saiga/engine/content/FarBaseBuilder.h"
#include "saiga/engine/content/FarCache.h"
#include "saiga/engine/content/FarContentSystem.h"
#include "saiga/engine/content/FarSummary.h"
#include "saiga/engine/content/GenerationPipeline.h"
#include "saiga/engine/content/gen/FarGeneration.h"
#include "saiga/engine/core/StreamingPool.h"
#include "saiga/engine/terrain/TerrainSystem.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <iostream>

#include "far_test_setup.h"

using namespace Saiga;
using namespace Saiga::Engine;

namespace
{
double nowMs()
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
}  // namespace

TEST(FarBenchmark, BandsBuildsAndPath)
{
    const auto env  = GetEnvIfSet("SAIGA_FAR_BENCHMARK");
    const bool full = env && *env == "full";
    WorldSetup setup;
    FarContentSettings settings;
    Vec3 start, end;
    if (full)
    {
        setup                 = ContentTest::contentTestSetup(3);
        SpaceTemplate& o      = setup.config.spaceTemplates[0];
        o.baseSpacing         = 1;
        o.farLevels           = 5;
        o.fullRadius          = 1200;
        settings.fullDistance = 1200;
        settings.viewDistance = 30000;
        start                 = Vec3(1024, 300, 16384);
        end                   = Vec3(31744, 300, 16384);
    }
    else
    {
        setup                 = FarTest::farTestSetup(3);
        settings.fullDistance = 64;
        settings.viewDistance = 300;
        start                 = Vec3(1100, 60, 1300);
        end                   = Vec3(1500, 60, 1300);
    }
    World w(setup);
    RecordingRenderSink sink;
    FarTest::attachView(w, sink);
    w.setFarContentSettings(settings);
    const SpaceGeneration& sp = w.generation().space(0);
    const ChunkInputs in      = chunkInputsOf(sp);
    const uint64_t farHash    = w.generators().find(sp.generatorId)->farHash;

    // 1. Band evaluations per second per level (the band [kept(L + 1), kept(L)) of a few chunks; level 0: the whole
    // chunk)
    std::printf("far benchmark (%s)\n", full ? "full" : "quick");
    for (int level = 0; level <= 4; ++level)
    {
        uint64_t evaluations = 0;
        size_t instances     = 0;
        const double t0      = nowMs();
        for (int32_t k = 0; k < (full ? 8 : 2); ++k)
        {
            ChunkId c;
            c.x = 4 + k;
            c.z = 5;
            std::vector<TierOneInstance> out;
            for (uint32_t slot = 0; slot < 2; ++slot)
            {
                const uint32_t hi = sp.generator->keptCount(3, slot, level);
                const uint32_t lo = level == 0 ? 0 : sp.generator->keptCount(3, slot, level + 1);
                generateFarBand(in, c, 3, slot, lo, hi, out);
                evaluations += hi - lo;
            }
            instances += out.size();
        }
        const double ms = nowMs() - t0;
        std::printf("  level %d: %llu band evaluations in %.2f ms (%.0f per second), %zu instances\n", level,
                    static_cast<unsigned long long>(evaluations), ms, double(evaluations) / std::max(ms, 1e-6) * 1000,
                    instances);
    }

    // 2. A node build (level 2, direct) and the read of its far cache file
    RegionId n;
    n.space                            = 0;
    n.level                            = 2;
    n.x                                = 1;
    n.z                                = 1;
    const std::vector<VersionRun> runs = farVersionRuns(w, n);
    double t0                          = nowMs();
    const FarBase base                 = FarBaseBuilder::build(sp, n, runs, farHash, nullptr);
    const double buildMs               = nowMs() - t0;
    t0                                 = nowMs();
    const std::vector<uint8_t> file    = FarCache::encode(base);
    const double encodeMs              = nowMs() - t0;
    FarBase decoded;
    std::string error;
    t0                  = nowMs();
    const bool ok       = FarCache::decode(file, base.key, n, sp.settings.sizeChunks, base.versions, decoded, error);
    const double readMs = nowMs() - t0;
    EXPECT_TRUE(ok) << error;
    std::printf(
        "  level-2 node: %zu instances, build %.1f ms (single thread), file %zu bytes (%.1f bytes per "
        "instance), encode %.2f ms, decode %.2f ms\n",
        base.instances.size(), buildMs, file.size(), double(file.size()) / std::max<size_t>(1, base.instances.size()),
        encodeMs, readMs);

    // 3. The path: one budgeted update per frame at 60 Hz and 200 m/s, the pool asynchronous; the selection's time and
    // the far lag
    ASSERT_TRUE(w.farContentForUpdate().viewUpdate(0, start, true));
    const double length = (end - start).norm();
    const int frames    = int(length / 200.0 * 60.0);
    double updateMs = 0, maxUpdateMs = 0;
    int lagFrames = 0;
    size_t maxLag = 0;
    for (int f = 1; f <= frames; ++f)
    {
        const Vec3 cam = start + (end - start) * (double(f) / frames);
        const double u = nowMs();
        w.farContentForUpdate().viewUpdate(0, cam, false);
        const double dt = nowMs() - u;
        updateMs += dt;
        maxUpdateMs = std::max(maxUpdateMs, dt);
        size_t lag  = 0;
        for (const RegionId& d : w.farContent().desiredNodes()) lag += w.farContent().installed(d) ? 0 : 1;
        maxLag = std::max(maxLag, lag);
        lagFrames += lag > 0 ? 1 : 0;
    }
    const FarContentSystem::Stats s = w.farContent().stats();
    std::printf(
        "  path %.0f m in %d updates: update %.3f ms mean, %.3f ms max; far lag: %d frames, max %zu desired "
        "nodes missing; builds %llu (%.0f ms of pool time), memory hits %llu, max pending %d, late swaps "
        "%llu, resident %llu instances\n",
        length, frames, updateMs / std::max(frames, 1), maxUpdateMs, lagFrames, maxLag,
        static_cast<unsigned long long>(s.builds), s.buildMs, static_cast<unsigned long long>(s.memoryHits),
        s.maxPending, static_cast<unsigned long long>(s.lateSwaps),
        static_cast<unsigned long long>(s.residentInstances));
    EXPECT_GT(s.residentInstances, 0u);
}
