/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// StoredBaseConversion (docs/engine_design.md §15.3; S27d, H16 of docs/stages/S27_far_content.plan.md), owned by the
// World (host only): the one-time conversion of the chunk records at retired placement versions into stored bases.
// After a load or an open (start) every record below its generator's storeBelow without a stored base is queued in
// ChunkId order; between steps (update) at most jobsPerUpdate pool jobs are in flight, each generating the chunk's
// placement with the still-callable code (through the ContentCache) and compressing it; the completion (main thread)
// stores the base if the record is unchanged and marks the chunk dirty in the chunk store (the next commit writes its
// RBAS). Resumable: a save or a restart in the middle converts what is still unconverted after the next load. A
// subscribed chunk's snapshot needs its base at once (requestNow: a job ahead of the queue, outside the budget). The
// load itself does not wait: it returns before any base is stored. Progress in world_status.stored_bases and a log line
// per 10 %.

#pragma once

#include "saiga/core/math/ChunkId.h"
#include "saiga/export.h"

#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <set>

namespace Saiga
{
namespace Engine
{
class World;

class SAIGA_ENGINE_API StoredBaseConversion
{
   public:
    // The pool priorities: behind the residency, the terrain tiles and the grass masks, ahead of the far nodes; a
    // requested chunk ahead of all of them
    static constexpr int kBackgroundPriority = 1000000;
    static constexpr int kRequestedPriority  = -200000;

    explicit StoredBaseConversion(World& world);
    ~StoredBaseConversion();
    StoredBaseConversion(const StoredBaseConversion&)            = delete;
    StoredBaseConversion& operator=(const StoredBaseConversion&) = delete;

    // Host, after a committed load or open (and tests after injected records): queues every record below its
    // generator's storeBelow without a stored base; jobs of an earlier queue are dropped
    void start();
    // Between steps: the completions (drains the streaming pool while jobs are in flight) and new jobs up to
    // jobsPerUpdate in flight
    void update();
    // The chunk's record is retired and has no stored base yet
    bool needsBase(const ChunkId& chunk) const;
    // A chunk whose base is needed now (a subscribed chunk's snapshot, a far node's far bases): a job ahead of the
    // queue, outside the budget (nothing if it needs none or is in flight)
    void requestNow(const ChunkId& chunk);
    // Runs the pool on the caller until nothing is queued or in flight, or the timeout (tests); true when done
    bool complete(double timeoutSeconds);
    // Drops the queue and every result in flight (a load replaces the world, a world without records)
    void dropAll();

    // Jobs in flight between steps (default 4; 0 pauses the background queue, requestNow still converts)
    void setJobsPerUpdate(int n) { jobsPerUpdate = n < 0 ? 0 : n; }
    int jobsPerUpdateSetting() const { return jobsPerUpdate; }

    struct Progress
    {
        // Converted since the last start; queued or in flight
        uint64_t converted = 0, remaining = 0, inFlight = 0, requested = 0;
    };
    Progress progress() const;

   private:
    World& w;
    std::deque<ChunkId> queue;
    std::set<ChunkId> queued;
    std::map<ChunkId, uint64_t> inFlight;  // chunk -> pool job
    uint64_t generation = 0;
    int jobsPerUpdate   = 4;
    uint64_t converted = 0, requested = 0, total = 0;
    int loggedTenths = 0;
    std::shared_ptr<bool> alive;
    void submit(const ChunkId& chunk, int priority);
    void pump(int budget);
};

}  // namespace Engine
}  // namespace Saiga
