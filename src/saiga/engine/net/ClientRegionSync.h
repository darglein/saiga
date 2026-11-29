/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The client's region sync (docs/engine_design.md §13.2, §10.4; S27b, H11 and H12 of
// docs/stages/S27_far_content.plan.md), owned by Replication, active on a streaming client. Phase 8 diffs the far nodes
// its FarContentSystem wants against the subscriptions: the desired and the installed nodes of levels >= 1 are
// subscribed with RegionInterest (a ticket each; staged, committed with the step as S26 D16), the chunks of the
// desired and installed level-0 nodes are held (ClientChunkSync::hold: their S26 chunk snapshots give the exact local
// state). A node stays subscribed while it is desired or installed, so its summary lives as long as the node (no
// flicker of far edits at swaps) and is dropped with the unsubscription.
//
// RegionSnapshot of the current ticket and epoch: a full one replaces the node's summary, a partial one replaces the
// entries of its chunks (a clean entry removes the chunk); a partial one before the full one, another ticket or
// another epoch is dropped. Each change notifies the far system (FarContentSystem::summaryChanged: other versions
// rebuild, tombstones are diffed, deltas re-snap) and queues the coarse terrain of the chunks whose deltas changed
// (TerrainSystem::terrainChanged). As the FarDeltaSource of the client's TerrainSystem it gives, per chunk without
// local state, the deltas of the finest received summary. reset() on a Resync drops everything (the far nodes too).

#pragma once

#include "saiga/core/math/ChunkId.h"
#include "saiga/engine/content/FarSummary.h"
#include "saiga/engine/terrain/TerrainVisualPatch.h"
#include "saiga/export.h"

#include <cstdint>
#include <map>
#include <set>
#include <vector>

namespace Saiga
{
namespace Engine
{
class World;

class SAIGA_ENGINE_API ClientRegionSync final : public FarDeltaSource
{
   public:
    struct Stats
    {
        uint64_t interestMessages = 0, subscribed = 0, unsubscribed = 0, capped = 0;
        uint64_t snapshotsApplied = 0, partialsApplied = 0, snapshotsStale = 0, bytes = 0;
    };

    explicit ClientRegionSync(World& world);

    // The received summary of a subscribed node (null: none yet)
    const FarSummary* summary(const RegionId& node) const;
    bool subscribed(const RegionId& node) const { return table.count(node) != 0; }
    uint32_t ticket(const RegionId& node) const;
    size_t subscribedCount() const { return table.size(); }
    size_t receivedCount() const;
    // The level-0 chunks held for the far nodes
    const std::set<ChunkId>& heldChunks() const { return held; }
    const Stats& stats() const { return statistics; }

    // ---- phase 1 handler (client)
    void onSnapshot(uint8_t from, const uint8_t* data, size_t size);
    // ---- phase 8 (before ClientChunkSync::extract: the holds) and the step end
    void extract();
    void commit();
    void abort();
    // A Resync: the subscriptions, summaries and holds go, the far nodes are dropped
    void reset();

    // ---- FarDeltaSource
    void farChunks(SpaceId space, int64_t x0, int64_t z0, int64_t x1, int64_t z1,
                   std::vector<Chunk>& out) const override;
    bool localChunk(const ChunkId& chunk) const override;

   private:
    struct Entry
    {
        uint32_t ticket = 0;
        bool received   = false;
        FarSummary summary;
    };
    World& w;
    std::map<RegionId, Entry> table;
    // The coarse terrain of the delta chunks inside the node is invalidated (the node became or stopped being their
    // finest received summary)
    void invalidateCoveredDeltaChunks(const RegionId& node);
    // The chunks whose received summaries have deltas -> those nodes
    std::map<ChunkId, std::set<RegionId>> deltaChunks;
    std::set<ChunkId> held;
    uint32_t nextTicket = 1;
    struct StagedAdd
    {
        RegionId node;
        uint32_t ticket = 0;
    };
    std::vector<StagedAdd> stagedAdds;
    std::vector<RegionId> stagedRemoves;
    // S27b (CodeRabbit #98 round 2): the evicted subscriptions whose summaries are retained at the commit, and the
    // retained summaries of installed nodes (until the node is removed or subscribed again)
    std::vector<RegionId> stagedRetains;
    std::map<RegionId, FarSummary> retained;
    Stats statistics;
    std::vector<uint8_t> bytes;

    uint32_t newTicket();
    // The node's summary goes (its deltas leave the coarse terrain)
    void drop(const RegionId& node);
    // The delta index of one chunk of a node and the coarse terrain of the chunk
    void deltasChanged(const RegionId& node, const FarSummary& s, int32_t index, bool hasDeltas);
};

}  // namespace Engine
}  // namespace Saiga
