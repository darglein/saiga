/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The host's far-node subscriptions (docs/engine_design.md §13.2, §10.4; S27b, H11 of
// docs/stages/S27_far_content.plan.md), owned by Replication: per admitted peer of a streaming world the far nodes
// (levels >= 1) it subscribed with RegionInterest (the ticket of each), the per-chunk revisions of the host (a global
// counter, bumped by every record or delta change of a chunk: World::onRecordChanged, onTerrainChanged) and the FIFO
// snapshot queue over all peers. A new subscription queues a full RegionSnapshot (the node's FarSummary with the
// revisions); a subscribed node whose chunks changed after its last send is queued again as a partial snapshot (only
// the chunks whose revision rose; a clean chunk's entry removes it on the client) once regionResendSteps steps passed
// since that send (several changes coalesce into one resend). Phase 8 serves the queue after the chunk snapshots under
// WorldConfig::network.regionSnapshotBytesPerStep (at least one per step); what it served is staged: commit() pops it
// and records the sent revision, abort() keeps it (S26 D16). A committed host load clears every table (the epoch).

#pragma once

#include "saiga/core/math/ChunkId.h"
#include "saiga/engine/terrain/SampleRect.h"
#include "saiga/export.h"

#include <cstdint>
#include <deque>
#include <map>
#include <set>
#include <vector>

namespace Saiga
{
namespace Engine
{
class World;
struct FarSummary;
struct FarChunkState;
struct FarChunkBase;

class SAIGA_ENGINE_API HostRegionSubscriptions
{
   public:
    struct Stats
    {
        uint64_t interestMessages = 0, adds = 0, removes = 0, droppedEpoch = 0;
        // Full and partial snapshots sent, their encoded bytes; S27d: the far bases of retired chunks sent, the
        // snapshots deferred for a stored base, the far bases left out beyond a snapshot's byte budget
        uint64_t sent = 0, resent = 0, bytes = 0, farBases = 0, deferredForBase = 0, farBasesOmitted = 0;
        // Chunks whose terrain deltas were left out of a snapshot to fit its body (CodeRabbit #98)
        uint64_t deltasOmitted = 0;
    };

    explicit HostRegionSubscriptions(World& world);

    bool subscribed(uint8_t peer, const RegionId& node) const;
    // The ticket of a subscription (0: none)
    uint32_t ticket(uint8_t peer, const RegionId& node) const;
    size_t subscribedCount(uint8_t peer) const;
    size_t subscribedCount() const;
    // The queued snapshots (full and partial) of a peer / of all peers
    size_t queuedSnapshots(uint8_t peer) const;
    size_t queuedSnapshots() const;
    const Stats& stats() const { return statistics; }
    // The host's revision of a chunk (0: unchanged since the host's load)
    uint64_t revision(const ChunkId& chunk) const;
    uint64_t currentRevision() const { return revisionCounter; }

    // Phase 1: a RegionInterest of an admitted peer (the World's admission gate)
    void onInterest(uint8_t from, const uint8_t* data, size_t size);
    // A chunk's record or deltas changed (host, streaming): a new revision; the subscribed nodes containing it change
    void chunkChanged(const ChunkId& chunk);
    void terrainChanged(SpaceId space, const SampleRect& box);
    // Phase 8 after the chunk snapshots: the due resends are queued, then the queue is served under the budget;
    // returns the snapshot bytes sent
    size_t serve(uint32_t epoch);
    size_t servedCount() const { return served.size(); }
    void commit();
    void abort();
    // A committed host load: every table, queue and revision goes
    void clear();
    void removePeer(uint8_t peer);

    // The summary of a node with the host's revisions per chunk (a full snapshot's content)
    FarSummary summaryOf(const RegionId& node) const;
    // S27d: the far bases of the retired chunks among the states (false: a stored base is missing; its conversion is
    // requested)
    bool farBasesOf(const RegionId& node, const std::vector<FarChunkState>& states, std::vector<FarChunkBase>& out);

   private:
    struct Sub
    {
        uint32_t ticket       = 0;
        bool sent             = false;  // a full snapshot of this ticket was sent (committed)
        bool queued           = false;
        uint64_t sentRevision = 0;  // the revision counter at the last committed send
        uint64_t changedAt    = 0;  // the revision of the newest change of a chunk of the node
        uint64_t sentStep     = 0;  // the step of the last committed send
    };
    struct Served
    {
        uint8_t peer = 0;
        RegionId node;
        uint32_t ticket   = 0;
        uint64_t revision = 0;
        bool partial      = false;
    };
    World& w;
    std::map<uint8_t, std::map<RegionId, Sub>> table;
    std::deque<std::pair<uint8_t, RegionId>> queue;
    // The subscriptions with changes after their last send (candidates of a resend)
    std::set<std::pair<uint8_t, RegionId>> dirty;
    std::map<ChunkId, uint64_t> revisions;
    uint64_t revisionCounter = 0;
    size_t walked            = 0;
    size_t servedBytes       = 0;
    std::vector<Served> served;
    // S27d: walked full snapshots whose retired chunks wait for their stored bases (re-queued by commit)
    std::vector<std::pair<uint8_t, RegionId>> deferred;
    Stats statistics;
    bool loggedOversized = false;
    std::vector<uint8_t> bytes, body;

    void enqueue(uint8_t peer, const RegionId& node, Sub& sub);
};

}  // namespace Engine
}  // namespace Saiga
