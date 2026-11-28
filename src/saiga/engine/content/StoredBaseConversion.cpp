/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/engine/content/StoredBaseConversion.h"

#include "saiga/engine/content/ChunkRecords.h"
#include "saiga/engine/content/GenerationPipeline.h"
#include "saiga/engine/content/StoredBases.h"
#include "saiga/engine/core/Log.h"
#include "saiga/engine/core/StreamingPool.h"
#include "saiga/engine/save/ChunkStore.h"
#include "saiga/engine/terrain/TerrainSystem.h"
#include "saiga/engine/world/World.h"

#include <algorithm>
#include <atomic>
#include <chrono>

namespace Saiga
{
namespace Engine
{
StoredBaseConversion::StoredBaseConversion(World& world) : w(world), alive(std::make_shared<bool>(true)) {}

StoredBaseConversion::~StoredBaseConversion()
{
    *alive = false;
}

bool StoredBaseConversion::needsBase(const ChunkId& chunk) const
{
    const ChunkRecord* r = w.contentRecords().find(chunk);
    if (!r || chunk.space >= w.spaceCount()) return false;
    return w.generation().space(chunk.space).retirement.retired(r->placementVersion) && !w.storedBases().has(chunk);
}

void StoredBaseConversion::dropAll()
{
    if (!inFlight.empty() && w.terrain().poolCreated())
        for (const auto& kv : inFlight) w.terrain().streamingPool().cancel(kv.second);
    inFlight.clear();
    queue.clear();
    queued.clear();
    generation++;
    converted = requested = total = 0;
    loggedTenths                  = 0;
}

void StoredBaseConversion::start()
{
    dropAll();
    if (!w.isHost()) return;
    for (const auto& kv : w.contentRecords().records())
        if (needsBase(kv.first))
        {
            queue.push_back(kv.first);
            queued.insert(kv.first);
        }
    total = queue.size();
    if (total > 0)
        SAIGA_LOG("content", "stored bases: %llu chunks at retired placement versions to convert",
                  (unsigned long long)total);
}

void StoredBaseConversion::submit(const ChunkId& chunk, int priority)
{
    const uint16_t version     = w.contentRecords().find(chunk)->placementVersion;
    const ContentSource src    = w.generation().contentSource(chunk.space);
    auto result                = std::make_shared<StoredBase>();
    const uint64_t gen         = generation;
    std::shared_ptr<bool> flag = alive;
    const uint64_t id          = w.terrain().streamingPool().submit(
        [src, chunk, version, result](const std::atomic<bool>& cancelled)
        {
            if (cancelled) return;
            std::shared_ptr<const ChunkPlacement> p = src.placementInJob(chunk, version);
            *result                                 = makeStoredBase(*p);
        },
        priority,
        [this, flag, gen, chunk, version, result](bool cancelled)
        {
            if (!*flag || gen != generation) return;
            inFlight.erase(chunk);
            if (cancelled || !result->frame) return;
            const ChunkRecord* r = w.contentRecords().find(chunk);
            if (!r || r->placementVersion != version || w.storedBases().has(chunk)) return;
            w.storedBasesForUpdate().set(chunk, *result);
            w.chunkStore().markDirty(chunk);
            converted++;
            if (total > 0)
            {
                const int tenths = int(std::min<uint64_t>(10, converted * 10 / total));
                if (tenths > loggedTenths)
                {
                    loggedTenths = tenths;
                    SAIGA_LOG("content", "stored bases: %d %% converted (%llu of %llu)", tenths * 10,
                                       (unsigned long long)converted, (unsigned long long)total);
                }
            }
        });
    inFlight[chunk] = id;
}

void StoredBaseConversion::requestNow(const ChunkId& chunk)
{
    if (!w.isHost() || inFlight.count(chunk) || !needsBase(chunk)) return;
    requested++;
    if (queued.erase(chunk))
        for (auto it = queue.begin(); it != queue.end(); ++it)
            if (*it == chunk)
            {
                queue.erase(it);
                break;
            }
    if (total == 0) total = 1;
    submit(chunk, kRequestedPriority);
}

void StoredBaseConversion::update()
{
    pump(jobsPerUpdate);
}

void StoredBaseConversion::pump(int budget)
{
    if (inFlight.empty() && queue.empty()) return;
    if (!inFlight.empty()) w.terrain().drainStreamingPool();
    while (int(inFlight.size()) < budget && !queue.empty())
    {
        const ChunkId c = queue.front();
        queue.pop_front();
        queued.erase(c);
        if (needsBase(c)) submit(c, kBackgroundPriority);
    }
}

bool StoredBaseConversion::complete(double timeoutSeconds)
{
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(timeoutSeconds);
    for (;;)
    {
        // Also a paused queue (jobsPerUpdate 0) completes
        pump(std::max(1, jobsPerUpdate));
        if (inFlight.empty() && queue.empty()) return true;
        if (std::chrono::steady_clock::now() > deadline) return false;
        StreamingPool& pool = w.terrain().streamingPool();
        if (!pool.runOneOnCaller()) pool.waitIdleFor(0.001);
    }
}

StoredBaseConversion::Progress StoredBaseConversion::progress() const
{
    Progress p;
    p.converted = converted;
    p.inFlight  = inFlight.size();
    p.remaining = queue.size() + inFlight.size();
    p.requested = requested;
    return p;
}

}  // namespace Engine
}  // namespace Saiga
