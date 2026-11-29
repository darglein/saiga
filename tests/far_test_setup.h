/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The far content test setup (docs/engine_design.md §10.4, §17.5; S27a): the content test setup (content_test_setup.h)
// with its overworld at 2 m reduced to 32 chunks (8 km) and farLevels 4, the far render distances scaled down so that
// camera paths stay within 2 km (fullDistance D0 and the level ratio set per test), one shared ContentCache per
// generator version (the far bases and chunk content are generated once per process; tests that count generations or
// cache hits use their own cache) and a RecordingRenderSink. Not a generator file (not linted).

#pragma once

#include "saiga/engine/content/ContentCache.h"
#include "saiga/engine/content/FarContentSystem.h"
#include "saiga/engine/sync/RecordingRenderSink.h"
#include "saiga/engine/world/World.h"

#include <map>
#include <memory>

#include "content_test_setup.h"

namespace FarTest
{
using namespace Saiga;
using namespace Saiga::Engine;

inline std::shared_ptr<ContentCache> sharedFarCache(uint16_t version)
{
    static std::map<uint16_t, std::shared_ptr<ContentCache>> caches;
    std::shared_ptr<ContentCache>& c = caches[version];
    if (!c) c = std::make_shared<ContentCache>();
    return c;
}

// contentTestSetup(version) with the 32-chunk overworld (farLevels; fullRadius: D0 by default) and the shared cache
// (null: sharedFarCache(version))
inline WorldSetup farTestSetup(uint16_t version = 3, int farLevels = 4, double fullRadius = 256,
                               std::shared_ptr<ContentCache> cache = nullptr)
{
    WorldSetup s     = ContentTest::contentTestSetup(version, cache ? cache : sharedFarCache(version));
    SpaceTemplate& o = s.config.spaceTemplates[0];
    o.sizeChunks     = 32;
    o.farLevels      = farLevels;
    o.fullRadius     = fullRadius;
    return s;
}

// View centres with a recording sink (the far system draws the far spaces' content)
inline void attachView(World& w, RecordingRenderSink& sink)
{
    w.setRenderSink(&sink);
    ContentRenderSettings c;
    c.centres = ContentCentres::View;
    w.setContentRenderSettings(c);
}

inline ChunkId chunk(int32_t x, int32_t z, SpaceId space = 0)
{
    ChunkId c;
    c.space = space;
    c.x     = x;
    c.z     = z;
    return c;
}

inline RegionId node(int level, int32_t x, int32_t z, SpaceId space = 0)
{
    RegionId r;
    r.space = space;
    r.level = uint8_t(level);
    r.x     = x;
    r.z     = z;
    return r;
}

}  // namespace FarTest
