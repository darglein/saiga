/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/engine/net/HostRegionSubscriptions.h"

#include "saiga/engine/content/FarSummary.h"
#include "saiga/engine/content/GenerationPipeline.h"
#include "saiga/engine/content/StoredBaseCodec.h"
#include "saiga/engine/content/StoredBaseConversion.h"
#include "saiga/engine/content/StoredBases.h"
#include "saiga/engine/core/Log.h"
#include "saiga/engine/net/RegionMessages.h"
#include "saiga/engine/net/Replication.h"
#include "saiga/engine/world/World.h"

#include <algorithm>
#include <set>

namespace Saiga
{
namespace Engine
{
namespace
{
RegionId regionOf(SpaceId space, int level, int32_t x, int32_t z)
{
    RegionId r;
    r.space = space;
    r.level = uint8_t(level);
    r.x     = x;
    r.z     = z;
    return r;
}

int64_t divFloor(int64_t a, int64_t b)
{
    return a >= 0 ? a / b : -((-a + b - 1) / b);
}
}  // namespace

HostRegionSubscriptions::HostRegionSubscriptions(World& world) : w(world) {}

bool HostRegionSubscriptions::subscribed(uint8_t peer, const RegionId& node) const
{
    return ticket(peer, node) != 0;
}

uint32_t HostRegionSubscriptions::ticket(uint8_t peer, const RegionId& node) const
{
    auto it = table.find(peer);
    if (it == table.end()) return 0;
    auto s = it->second.find(node);
    return s == it->second.end() ? 0 : s->second.ticket;
}

size_t HostRegionSubscriptions::subscribedCount(uint8_t peer) const
{
    auto it = table.find(peer);
    return it == table.end() ? 0 : it->second.size();
}

size_t HostRegionSubscriptions::subscribedCount() const
{
    size_t n = 0;
    for (const auto& kv : table) n += kv.second.size();
    return n;
}

size_t HostRegionSubscriptions::queuedSnapshots(uint8_t peer) const
{
    auto it = table.find(peer);
    if (it == table.end()) return 0;
    size_t n = 0;
    for (const auto& kv : it->second) n += kv.second.queued ? 1 : 0;
    return n;
}

size_t HostRegionSubscriptions::queuedSnapshots() const
{
    size_t n = 0;
    for (const auto& kv : table) n += queuedSnapshots(kv.first);
    return n;
}

uint64_t HostRegionSubscriptions::revision(const ChunkId& chunk) const
{
    auto it = revisions.find(chunk);
    return it == revisions.end() ? 0 : it->second;
}

void HostRegionSubscriptions::enqueue(uint8_t peer, const RegionId& node, Sub& sub)
{
    if (sub.queued) return;
    sub.queued = true;
    queue.push_back({peer, node});
}

void HostRegionSubscriptions::onInterest(uint8_t from, const uint8_t* data, size_t size)
{
    if (!w.isHost() || from == 0)
    {
        w.rejectInput(from, "RegionInterest: only clients send it to the host");
        return;
    }
    RegionInterestMessage m;
    std::string error;
    if (!decodeRegionInterest(data, size, m, error))
    {
        w.rejectInput(from, error);
        return;
    }
    statistics.interestMessages++;
    // An interest of another epoch was in flight across a host load (as ChunkInterest, S26 D11)
    if (m.epoch != w.replication().epoch())
    {
        statistics.droppedEpoch++;
        return;
    }
    // H11: a client of a world without streaming holds every chunk's state and derives its summaries
    if (!w.streaming())
    {
        w.rejectInput(from, "RegionInterest: a world without streaming");
        return;
    }
    if (m.space >= w.spaceCount())
    {
        w.rejectInput(from, "RegionInterest: unknown space " + std::to_string(m.space));
        return;
    }
    const SpaceTemplate& t = w.spaceTemplate(m.space);
    // Validation of the whole message before anything applies
    std::set<RegionId> seen;
    auto valid = [&](const RegionInterestMessage::Node& n)
    {
        const RegionId r = regionOf(m.space, n.level, n.x, n.z);
        return n.level <= t.farLevels && n.x >= 0 && n.z >= 0 && farNodeChunks(r, t.sizeChunks).count() > 0 &&
               seen.insert(r).second;
    };
    std::map<RegionId, Sub>& subs = table[from];
    size_t newCount               = subs.size();
    for (const RegionInterestMessage::Node& n : m.removes)
    {
        if (!valid(n))
        {
            w.rejectInput(from, "RegionInterest: a node outside the space or its far levels, or twice in one message");
            return;
        }
        if (subs.count(regionOf(m.space, n.level, n.x, n.z))) newCount--;
    }
    for (const RegionInterestMessage::Add& a : m.adds)
    {
        if (!valid(a.node) || a.ticket == 0)
        {
            w.rejectInput(from,
                          "RegionInterest: a node outside the space or its far levels, twice in one message, or ticket "
                          "0");
            return;
        }
        if (!subs.count(regionOf(m.space, a.node.level, a.node.x, a.node.z))) newCount++;
    }
    const size_t limit = w.worldConfig().network.maxRegionsPerPeer;
    if (newCount > limit)
    {
        w.rejectInput(from, "RegionInterest: more than " + std::to_string(limit) + " subscribed far nodes");
        return;
    }
    for (const RegionInterestMessage::Node& n : m.removes)
    {
        const RegionId r = regionOf(m.space, n.level, n.x, n.z);
        subs.erase(r);
        dirty.erase({from, r});
        statistics.removes++;
    }
    for (const RegionInterestMessage::Add& a : m.adds)
    {
        const RegionId r = regionOf(m.space, a.node.level, a.node.x, a.node.z);
        Sub& s           = subs[r];
        // A new ticket: a full snapshot (also over a queued partial of the old ticket)
        s.ticket = a.ticket;
        s.sent   = false;
        enqueue(from, r, s);
        statistics.adds++;
    }
}

void HostRegionSubscriptions::chunkChanged(const ChunkId& chunk)
{
    if (!w.isHost() || !w.streaming() || chunk.space >= w.spaceCount()) return;
    revisions[chunk] = ++revisionCounter;
    const int top    = w.spaceTemplate(chunk.space).farLevels;
    if (top <= 0) return;
    for (auto& [peer, subs] : table)
        for (int level = 1; level <= top; ++level)
        {
            const RegionId r = farNodeOf(chunk, level);
            auto it          = subs.find(r);
            if (it == subs.end()) continue;
            it->second.changedAt = revisionCounter;
            dirty.insert({peer, r});
        }
}

void HostRegionSubscriptions::terrainChanged(SpaceId space, const SampleRect& box)
{
    if (!w.isHost() || !w.streaming() || box.empty() || space >= w.spaceCount()) return;
    const SpaceTemplate& t = w.spaceTemplate(space);
    if (t.kind != SpaceKind::OpenWorld) return;
    // The chunks whose closed sample range contains a sample of the box
    const int64_t S  = 256 / t.baseSpacing;
    const int64_t x0 = std::max<int64_t>(0, divFloor(box.i0 - 1, S));
    const int64_t z0 = std::max<int64_t>(0, divFloor(box.k0 - 1, S));
    const int64_t x1 = std::min<int64_t>(t.sizeChunks - 1, divFloor(box.i1, S));
    const int64_t z1 = std::min<int64_t>(t.sizeChunks - 1, divFloor(box.k1, S));
    for (int64_t z = z0; z <= z1; ++z)
        for (int64_t x = x0; x <= x1; ++x)
        {
            ChunkId c;
            c.space = space;
            c.x     = int32_t(x);
            c.z     = int32_t(z);
            chunkChanged(c);
        }
}

FarSummary HostRegionSubscriptions::summaryOf(const RegionId& node) const
{
    FarSummary s = deriveFarSummary(w, node);
    for (FarChunkState& st : s.states)
    {
        ChunkId c;
        c.space     = node.space;
        c.x         = s.chunks.x0 + st.index % s.chunks.nx;
        c.z         = s.chunks.z0 + st.index / s.chunks.nx;
        st.revision = revision(c);
    }
    return s;
}

bool HostRegionSubscriptions::farBasesOf(const RegionId& node, const std::vector<FarChunkState>& states,
                                         std::vector<FarChunkBase>& out)
{
    out.clear();
    const SpaceGeneration& g = w.generation().space(node.space);
    const FarNodeChunks n    = farNodeChunks(node, g.settings.sizeChunks);
    bool complete            = true;
    // The far bases stay below half the body limit (S27 review: a retired version is not thinned, so a coarse node of
    // many retired chunks passed kMaxRegionSnapshotBody and the client rejected the snapshot): the chunks beyond the
    // budget (in index order, each base whole: deterministic) get no far base; the client draws nothing for them at
    // this level (the finer nodes carry them)
    const size_t budget = kMaxRegionSnapshotBody / 2 / kMaxEncodedInstanceBytes;
    size_t instances    = 0;
    for (const FarChunkState& st : states)
    {
        if (!g.retirement.retired(st.version)) continue;
        ChunkId c;
        c.space = node.space;
        c.x     = n.x0 + st.index % n.nx;
        c.z     = n.z0 + st.index / n.nx;
        ChunkPlacement p;
        if (!w.storedBases().placement(c, st.version, p))
        {
            w.storedBaseConversionForUpdate().requestNow(c);
            complete = false;
            continue;
        }
        FarChunkBase b;
        b.index   = st.index;
        b.version = st.version;
        for (const TierOneInstance& t : p.instances)
            if (t.key.counter < g.generator->keptCount(st.version, t.key.generatorSlot, node.level))
                b.instances.push_back(t);
        // The candidate checked whole before it is appended (CodeRabbit: one chunk of a million retained instances
        // passed the check of the bases before it and exceeded the client's body limit)
        if (instances + b.instances.size() > budget)
        {
            statistics.farBasesOmitted++;
            continue;
        }
        instances += b.instances.size();
        out.push_back(std::move(b));
    }
    return complete;
}

size_t HostRegionSubscriptions::serve(uint32_t epoch)
{
    walked      = 0;
    servedBytes = 0;
    served.clear();
    deferred.clear();
    if (table.empty()) return 0;
    // The due resends: changed after their last committed send, regionResendSteps after it
    const uint64_t step = w.stepIndex();
    const uint64_t wait = uint64_t(std::max(0, w.worldConfig().network.regionResendSteps));
    for (const auto& [peer, node] : dirty)
    {
        auto pt = table.find(peer);
        if (pt == table.end()) continue;
        auto st = pt->second.find(node);
        if (st == pt->second.end()) continue;
        Sub& s = st->second;
        if (s.sent && !s.queued && s.changedAt > s.sentRevision && step >= s.sentStep + wait) enqueue(peer, node, s);
    }
    const size_t budget = w.worldConfig().network.regionSnapshotBytesPerStep;
    size_t total        = 0;
    std::set<std::pair<uint8_t, RegionId>> servedPairs;
    RegionSnapshotMessage m;
    for (size_t i = 0; i < queue.size(); ++i)
    {
        if (!served.empty() && total >= budget) break;
        const auto [peer, node] = queue[i];
        walked++;
        auto pt = table.find(peer);
        if (pt == table.end()) continue;
        auto st = pt->second.find(node);
        if (st == pt->second.end() || !st->second.queued || servedPairs.count({peer, node})) continue;
        const Sub& s = st->second;
        std::vector<FarChunkState> states;
        std::vector<FarChunkBase> farBases;
        const bool partial = s.sent;
        if (!partial)
        {
            states = summaryOf(node).states;
            // S27d (H16): the far bases of the retired chunks (immutable: only in a full snapshot); a missing stored
            // base defers the snapshot until its conversion
            if (!farBasesOf(node, states, farBases))
            {
                deferred.push_back({peer, node});
                continue;
            }
        }
        else
        {
            // The chunks of the node whose revision rose since the last send, in index order
            const FarNodeChunks c = farNodeChunks(node, w.spaceTemplate(node.space).sizeChunks);
            for (int32_t x = c.x0; x < c.x0 + c.nx; ++x)
            {
                ChunkId first;
                first.space = node.space;
                first.x     = x;
                first.z     = c.z0;
                for (auto it = revisions.lower_bound(first); it != revisions.end() && it->first.space == node.space &&
                                                             it->first.x == x && it->first.z < c.z0 + c.nz;
                     ++it)
                    if (it->second > s.sentRevision)
                    {
                        FarChunkState f = deriveFarChunkState(w, node, c.indexOf(it->first.x, it->first.z));
                        f.revision      = it->second;
                        states.push_back(std::move(f));
                    }
            }
            std::sort(states.begin(), states.end(),
                      [](const FarChunkState& a, const FarChunkState& b) { return a.index < b.index; });
        }
        m         = RegionSnapshotMessage();
        m.partial = partial;
        m.epoch   = epoch;
        m.ticket  = s.ticket;
        m.node    = node;
        body.clear();
        m.hasDeltas = encodeFarSummary(states, body);
        // The body stays below half the client's limit (CodeRabbit #98: a coarse node of many edited chunks passed
        // kMaxRegionSnapshotBody, the client refused it and the subscription never recovered): the terrain deltas of
        // the last chunks (index order, deterministic) are left out until it fits; their versions and tombstones are
        // sent, the client draws their far instances without the re-snap
        if (body.size() > kMaxRegionSnapshotBody / 2)
        {
            for (size_t i = states.size(); i-- > 0 && body.size() > kMaxRegionSnapshotBody / 2;)
            {
                if (states[i].deltas.empty()) continue;
                states[i].deltas.clear();
                statistics.deltasOmitted++;
                // Re-encoded every 256 cleared chunks (and at the end): the size check is cheap enough
                if (statistics.deltasOmitted % 256 == 0 || i == 0)
                {
                    body.clear();
                    m.hasDeltas = encodeFarSummary(states, body);
                }
            }
            body.clear();
            m.hasDeltas = encodeFarSummary(states, body);
            if (!loggedOversized)
            {
                loggedOversized = true;
                SAIGA_LOG("net", "region snapshot of node (%d, %d, %d, %d): terrain deltas left out to fit the body",
                          int(node.space), int(node.level), int(node.x), int(node.z));
            }
        }
        if (!farBases.empty())
        {
            encodeFarBases(farBases, body);
            m.hasFarBases = true;
        }
        m.body = body;
        bytes.clear();
        encodeRegionSnapshot(m, bytes);
        // A snapshot that would exceed the budget waits for the next step; the first of a step is always sent
        if (!served.empty() && total + bytes.size() > budget)
        {
            walked--;
            break;
        }
        servedPairs.insert({peer, node});
        statistics.farBases += farBases.size();
        // A partial snapshot without a chunk whose revision rose (none can be: a resend is queued after a change) is
        // not sent
        if (!(partial && states.empty()))
        {
            w.sendRaw(peer, MessageId(EngineMessage::RegionSnapshot), bytes.data(), bytes.size());
            total += bytes.size();
        }
        served.push_back(Served{peer, node, s.ticket, revisionCounter, partial});
    }
    servedBytes = total;
    return total;
}

void HostRegionSubscriptions::commit()
{
    for (size_t i = 0; i < walked && !queue.empty(); ++i) queue.pop_front();
    for (const auto& d : deferred)
    {
        statistics.deferredForBase++;
        queue.push_back(d);
    }
    deferred.clear();
    const uint64_t step = w.stepIndex();
    for (const Served& s : served)
    {
        auto pt = table.find(s.peer);
        if (pt == table.end()) continue;
        auto st = pt->second.find(s.node);
        if (st == pt->second.end()) continue;
        Sub& sub = st->second;
        if (sub.ticket != s.ticket)
        {
            // Subscribed again with a new ticket after the serve: its full snapshot is still due
            if (sub.queued) queue.push_back({s.peer, s.node});
            continue;
        }
        sub.sent         = true;
        sub.queued       = false;
        sub.sentRevision = s.revision;
        sub.sentStep     = step;
        if (sub.changedAt <= sub.sentRevision) dirty.erase({s.peer, s.node});
        if (s.partial)
            statistics.resent++;
        else
            statistics.sent++;
    }
    statistics.bytes += servedBytes;
    servedBytes = 0;
    walked      = 0;
    served.clear();
}

void HostRegionSubscriptions::abort()
{
    servedBytes = 0;
    walked      = 0;
    served.clear();
    deferred.clear();
}

void HostRegionSubscriptions::clear()
{
    table.clear();
    queue.clear();
    dirty.clear();
    revisions.clear();
    abort();
}

void HostRegionSubscriptions::removePeer(uint8_t peer)
{
    table.erase(peer);
    for (auto it = dirty.begin(); it != dirty.end();) it = it->first == peer ? dirty.erase(it) : std::next(it);
}

}  // namespace Engine
}  // namespace Saiga
