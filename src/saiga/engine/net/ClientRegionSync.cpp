/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/engine/net/ClientRegionSync.h"

#include "saiga/engine/content/FarContentSystem.h"
#include "saiga/engine/content/GenerationPipeline.h"
#include "saiga/engine/core/Log.h"
#include "saiga/engine/net/RegionMessages.h"
#include "saiga/engine/net/Replication.h"
#include "saiga/engine/terrain/TerrainSystem.h"
#include "saiga/engine/world/World.h"

#include <algorithm>

namespace Saiga
{
namespace Engine
{
namespace
{
ChunkId chunkOfIndex(const FarSummary& s, int32_t index)
{
    ChunkId c;
    c.space = s.node.space;
    c.x     = s.chunks.x0 + index % s.chunks.nx;
    c.z     = s.chunks.z0 + index / s.chunks.nx;
    return c;
}
}  // namespace

ClientRegionSync::ClientRegionSync(World& world) : w(world) {}

const FarSummary* ClientRegionSync::summary(const RegionId& node) const
{
    auto it = table.find(node);
    if (it != table.end() && it->second.received) return &it->second.summary;
    // An installed node whose subscription gave way to a desired one keeps its last summary (CodeRabbit #98 round 2)
    auto r = retained.find(node);
    return r != retained.end() ? &r->second : nullptr;
}

uint32_t ClientRegionSync::ticket(const RegionId& node) const
{
    auto it = table.find(node);
    return it == table.end() ? 0 : it->second.ticket;
}

size_t ClientRegionSync::receivedCount() const
{
    size_t n = 0;
    for (const auto& kv : table) n += kv.second.received ? 1 : 0;
    return n;
}

uint32_t ClientRegionSync::newTicket()
{
    if (nextTicket == 0) nextTicket = 1;
    return nextTicket++;
}

// ---- the coarse terrain (H12) ---------------------------------------------------------------------------------------

void ClientRegionSync::farChunks(SpaceId space, int64_t x0, int64_t z0, int64_t x1, int64_t z1,
                                 std::vector<Chunk>& out) const
{
    if (deltaChunks.empty()) return;
    x0 = std::max<int64_t>(x0, 0);
    z0 = std::max<int64_t>(z0, 0);
    if (space >= w.spaceCount()) return;
    const int64_t last = w.spaceTemplate(space).sizeChunks - 1;
    x1                 = std::min<int64_t>(x1, last);
    z1                 = std::min<int64_t>(z1, last);
    for (int64_t x = x0; x <= x1; ++x)
    {
        ChunkId first;
        first.space = space;
        first.x     = int32_t(x);
        first.z     = int32_t(z0);
        for (auto it = deltaChunks.lower_bound(first);
             it != deltaChunks.end() && it->first.space == space && it->first.x == x && it->first.z <= z1; ++it)
        {
            if (it->second.empty() || localChunk(it->first)) continue;
            // The finest received summary covering the chunk, also a clean one (CodeRabbit #98: the finest with deltas
            // let a coarser summary show an edit a finer one had removed)
            const Entry* found = nullptr;
            for (int level = 1; level <= kMaxFarLevels && !found; ++level)
            {
                auto t = table.find(farNodeOf(it->first, level));
                if (t != table.end() && t->second.received) found = &t->second;
            }
            if (!found) continue;
            const Entry& e          = *found;
            const FarChunkState* st = e.summary.find(e.summary.chunks.indexOf(it->first.x, it->first.z));
            if (!st || st->deltas.empty()) continue;
            out.push_back(Chunk{it->first, &e.summary, st});
        }
    }
}

bool ClientRegionSync::localChunk(const ChunkId& chunk) const
{
    // Only a synced chunk has its exact local data; a pending one keeps the far deltas until its snapshot (CodeRabbit
    // #98 round 2; the snapshot's terrain change rebuilds the tiles)
    return w.replication().chunkSync().state(chunk) == ClientChunkSync::State::Synced;
}

void ClientRegionSync::deltasChanged(const RegionId& node, const FarSummary& s, int32_t index, bool hasDeltas)
{
    const ChunkId c = chunkOfIndex(s, index);
    if (hasDeltas)
        deltaChunks[c].insert(node);
    else
    {
        auto it = deltaChunks.find(c);
        if (it != deltaChunks.end())
        {
            it->second.erase(node);
            if (it->second.empty()) deltaChunks.erase(it);
        }
    }
    if (localChunk(c) || !w.spaceHasTerrain(c.space)) return;
    const int64_t S = 256 / w.spaceTemplate(c.space).baseSpacing;
    SampleRect box;
    box.i0 = int64_t(c.x) * S;
    box.k0 = int64_t(c.z) * S;
    box.i1 = box.i0 + S;
    box.k1 = box.k0 + S;
    w.terrain().terrainChanged(c.space, box);
}

void ClientRegionSync::drop(const RegionId& node)
{
    auto it = table.find(node);
    if (it == table.end()) return;
    Entry e = std::move(it->second);
    table.erase(it);
    statistics.unsubscribed++;
    if (!e.received) return;
    for (const FarChunkState& st : e.summary.states)
        if (!st.deltas.empty()) deltasChanged(node, e.summary, st.index, false);
    // A coarser summary may be the finest of its chunks now
    invalidateCoveredDeltaChunks(node);
}

// ---- snapshots ------------------------------------------------------------------------------------------------------

void ClientRegionSync::onSnapshot(uint8_t from, const uint8_t* data, size_t size)
{
    if (w.isHost() || from != 0)
    {
        w.rejectInput(from, "RegionSnapshot: only the host sends it to clients");
        return;
    }
    RegionSnapshotMessage m;
    std::string error;
    if (!decodeRegionSnapshot(data, size, m, error))
    {
        w.rejectInput(from, error);
        return;
    }
    // Another epoch: dropped (as chunk snapshots, S26 D11)
    if (m.epoch != w.replication().epoch()) return;
    const RegionId& node = m.node;
    if (node.space >= w.spaceCount())
    {
        w.rejectInput(from, "RegionSnapshot: unknown space " + std::to_string(node.space));
        return;
    }
    const SpaceTemplate& t = w.spaceTemplate(node.space);
    const FarNodeChunks nc = farNodeChunks(node, t.sizeChunks);
    if (node.level > t.farLevels || node.x < 0 || node.z < 0 || nc.count() == 0)
    {
        w.rejectInput(from, "RegionSnapshot: a node outside the space or its far levels");
        return;
    }
    const SpaceGeneration& g = w.generation().space(node.space);
    FarSummary next          = emptyFarSummary(node, t.sizeChunks, t.baseSpacing, g.current);
    std::vector<FarChunkState> states;
    std::vector<FarChunkBase> farBases;
    if (!decodeFarSummary(m.body.data(), m.body.size(), m.hasDeltas, next.samples, states, error,
                          m.hasFarBases ? &farBases : nullptr))
    {
        w.rejectInput(from, "RegionSnapshot: " + error);
        return;
    }
    // Validation against the generation, in scratch (nothing applies on a failure)
    const size_t slots = w.generators().find(g.generatorId)->slots.size();
    for (const FarChunkState& st : states)
    {
        if (st.index >= nc.count())
        {
            w.rejectInput(from, "RegionSnapshot: a chunk index beyond the node");
            return;
        }
        if (st.version < g.pinned || st.version > g.current)
        {
            w.rejectInput(from, "RegionSnapshot: placement version " + std::to_string(st.version) + " not in v" +
                                    std::to_string(g.pinned) + "..v" + std::to_string(g.current));
            return;
        }
        for (const InstanceKey& k : st.tombstones)
            if (k.generatorSlot >= slots ||
                k.counter >= g.generator->keptCount(st.version, k.generatorSlot, node.level))
            {
                w.rejectInput(from, "RegionSnapshot: a tombstone the node does not hold (slot " +
                                        std::to_string(k.generatorSlot) + ", counter " + std::to_string(k.counter) +
                                        ")");
                return;
            }
    }
    // S27d (H16): a full snapshot carries the far base of every retired chunk (this client never generates them)
    auto bases = std::make_shared<std::map<int32_t, std::vector<TierOneInstance>>>();
    {
        size_t b = 0;
        for (const FarChunkState& st : states)
        {
            if (!g.retirement.retired(st.version)) continue;
            while (b < farBases.size() && farBases[b].index < st.index) b++;
            if (!m.partial && (b == farBases.size() || farBases[b].index != st.index))
            {
                w.rejectInput(from, "RegionSnapshot: a retired chunk without its far base");
                return;
            }
        }
        for (FarChunkBase& fb : farBases)
        {
            const FarChunkState* st = nullptr;
            for (const FarChunkState& x : states)
                if (x.index == fb.index) st = &x;
            if (!st || st->version != fb.version || !g.retirement.retired(fb.version))
            {
                w.rejectInput(from, "RegionSnapshot: a far base of a chunk that is not retired at its version");
                return;
            }
            for (const TierOneInstance& t : fb.instances)
                if (t.key.generatorSlot >= slots ||
                    t.key.counter >= g.generator->keptCount(fb.version, t.key.generatorSlot, node.level))
                {
                    w.rejectInput(from, "RegionSnapshot: a far base instance the node does not hold");
                    return;
                }
            (*bases)[fb.index] = std::move(fb.instances);
        }
    }
    // Only the snapshot of the current subscription; a partial one after its full one
    auto it = table.find(node);
    if (it == table.end() || it->second.ticket != m.ticket || (m.partial && !it->second.received))
    {
        statistics.snapshotsStale++;
        return;
    }
    Entry& e = it->second;
    statistics.bytes += size;
    const bool firstReceipt = !e.received;
    const FarSummary before = e.received ? e.summary : emptyFarSummary(node, t.sizeChunks, t.baseSpacing, g.current);
    if (m.partial)
    {
        // The far bases of the full snapshot stay (immutable: a retired record keeps its version)
        next = e.summary;
        for (FarChunkState& st : states) next.set(std::move(st), g.current);
        statistics.partialsApplied++;
    }
    else
    {
        // A full snapshot lists only chunks that differ (a clean entry would be redundant: dropped)
        for (FarChunkState& st : states) next.set(std::move(st), g.current);
        if (!bases->empty()) next.farBases = std::move(bases);
        statistics.snapshotsApplied++;
    }
    next.runs  = farVersionRunsOf(next, g.current);
    e.summary  = std::move(next);
    e.received = true;
    // The changed chunks: the far system and the coarse terrain
    std::vector<int32_t> changed;
    {
        size_t a = 0, b = 0;
        const auto& x = before.states;
        const auto& y = e.summary.states;
        while (a < x.size() || b < y.size())
        {
            if (b == y.size() || (a < x.size() && x[a].index < y[b].index))
            {
                changed.push_back(x[a].index);
                if (!x[a].deltas.empty()) deltasChanged(node, e.summary, x[a].index, false);
                a++;
            }
            else if (a == x.size() || y[b].index < x[a].index)
            {
                changed.push_back(y[b].index);
                if (!y[b].deltas.empty()) deltasChanged(node, e.summary, y[b].index, true);
                b++;
            }
            else
            {
                if (!x[a].sameContent(y[b])) changed.push_back(y[b].index);
                if (x[a].deltas != y[b].deltas) deltasChanged(node, e.summary, y[b].index, !y[b].deltas.empty());
                a++;
                b++;
            }
        }
    }
    if (!changed.empty()) w.farContentForUpdate().summaryChanged(node, changed);
    // The node may be the finest summary of chunks a coarser one has deltas of now
    if (firstReceipt) invalidateCoveredDeltaChunks(node);
}

void ClientRegionSync::invalidateCoveredDeltaChunks(const RegionId& node)
{
    if (deltaChunks.empty() || node.space >= w.spaceCount() || !w.spaceHasTerrain(node.space)) return;
    const FarNodeChunks c = farNodeChunks(node, w.spaceTemplate(node.space).sizeChunks);
    const int64_t S       = 256 / w.spaceTemplate(node.space).baseSpacing;
    for (int32_t x = c.x0; x < c.x0 + c.nx; ++x)
    {
        ChunkId first;
        first.space = node.space;
        first.x     = x;
        first.z     = c.z0;
        for (auto it = deltaChunks.lower_bound(first);
             it != deltaChunks.end() && it->first.space == node.space && it->first.x == x && it->first.z < c.z0 + c.nz;
             ++it)
        {
            if (localChunk(it->first)) continue;
            SampleRect box;
            box.i0 = int64_t(it->first.x) * S;
            box.k0 = int64_t(it->first.z) * S;
            box.i1 = box.i0 + S;
            box.k1 = box.k0 + S;
            w.terrain().terrainChanged(node.space, box);
        }
    }
}

// ---- interest (phase 8) ---------------------------------------------------------------------------------------------

void ClientRegionSync::extract()
{
    stagedAdds.clear();
    stagedRemoves.clear();
    if (w.isHost() || w.joinState() != JoinState::Joined || !w.streaming()) return;
    const FarContentSystem& f = w.farContent();
    std::vector<RegionId> order;
    std::set<RegionId> wanted;
    std::set<ChunkId> chunks;
    auto want = [&](const RegionId& id)
    {
        if (id.level == 0)
        {
            ChunkId c;
            c.space = id.space;
            c.x     = id.x;
            c.z     = id.z;
            chunks.insert(c);
        }
        else if (wanted.insert(id).second)
            order.push_back(id);
    };
    for (const RegionId& id : f.desiredNodes()) want(id);
    // The desired nodes come first in order: an installed node that is not desired (its replacement being built) is
    // evictable below
    std::set<RegionId> desiredSet;
    for (const RegionId& id : order) desiredSet.insert(id);
    std::set<RegionId> installed;
    for (const RegionId& id : f.installedNodes())
    {
        if (id.level > 0) installed.insert(id);
        want(id);
    }
    // Retained summaries of nodes no longer installed, or subscribed again, are dropped
    for (auto it = retained.begin(); it != retained.end();)
        it = !installed.count(it->first) || table.count(it->first) ? retained.erase(it) : std::next(it);
    // The level-0 chunks: held (their chunk snapshots), before the chunk sync's diff of this phase 8
    ClientChunkSync& sync = w.replication().chunkSync();
    for (const ChunkId& c : held)
        if (!chunks.count(c)) sync.release(c);
    for (const ChunkId& c : chunks)
        if (!held.count(c)) sync.hold(c);
    held = std::move(chunks);
    // The far nodes: removes, then the adds nearest first (the desired order) up to maxRegionsPerPeer
    std::vector<RegionId> removes;
    for (const auto& kv : table)
        if (!wanted.count(kv.first)) removes.push_back(kv.first);
    const size_t limit = w.worldConfig().network.maxRegionsPerPeer;
    size_t total       = table.size() - removes.size();
    std::vector<StagedAdd> adds;
    // Subscriptions of installed nodes that are not desired, the last first: they give way to a desired node at the
    // cap (CodeRabbit #98 round 2: four installed children filled a cap of 4 and their desired parent never got its
    // summary, so they were never replaced); their summaries are retained until the node is removed
    std::vector<RegionId> evictable;
    for (const auto& kv : table)
        if (wanted.count(kv.first) && !desiredSet.count(kv.first) && kv.second.received) evictable.push_back(kv.first);
    stagedRetains.clear();
    for (const RegionId& id : order)
    {
        if (table.count(id)) continue;
        if (total >= limit && desiredSet.count(id) && !evictable.empty())
        {
            removes.push_back(evictable.back());
            stagedRetains.push_back(evictable.back());
            evictable.pop_back();
            total--;
        }
        if (total >= limit)
        {
            if (statistics.capped++ == 0)
                SAIGA_LOG("net", "the far-node subscriptions reached maxRegionsPerPeer (%zu): nodes wait unsubscribed",
                          limit);
            break;
        }
        adds.push_back(StagedAdd{id, newTicket()});
        total++;
    }
    if (removes.empty() && adds.empty()) return;
    const uint32_t epoch = w.replication().epoch();
    std::set<SpaceId> spaces;
    for (const RegionId& r : removes) spaces.insert(r.space);
    for (const StagedAdd& a : adds) spaces.insert(a.node.space);
    // Every space's removes before any add (CodeRabbit #98: an add of space 0 before a remove of space 1 met the
    // host's maxRegionsPerPeer and was refused); messages of at most kMaxRegionInterestEntries entries
    for (int pass = 0; pass < 2; ++pass)
        for (SpaceId space : spaces)
        {
            std::vector<RegionInterestMessage::Node> rs;
            std::vector<RegionInterestMessage::Add> as;
            if (pass == 0)
            {
                for (const RegionId& r : removes)
                    if (r.space == space) rs.push_back({r.level, r.x, r.z});
            }
            else
                for (const StagedAdd& a : adds)
                    if (a.node.space == space) as.push_back({{a.node.level, a.node.x, a.node.z}, a.ticket});
            size_t ri = 0, ai = 0;
            while (ri < rs.size() || ai < as.size())
            {
                RegionInterestMessage m;
                m.epoch = epoch;
                m.space = space;
                while (ri < rs.size() && m.removes.size() < kMaxRegionInterestEntries) m.removes.push_back(rs[ri++]);
                while (ai < as.size() && m.removes.size() + m.adds.size() < kMaxRegionInterestEntries)
                    m.adds.push_back(as[ai++]);
                bytes.clear();
                encodeRegionInterest(m, bytes);
                w.sendRaw(0, MessageId(EngineMessage::RegionInterest), bytes.data(), bytes.size());
                statistics.interestMessages++;
            }
        }
    stagedRemoves = std::move(removes);
    stagedAdds    = std::move(adds);
}

void ClientRegionSync::commit()
{
    for (const RegionId& r : stagedRetains)
    {
        auto it = table.find(r);
        if (it != table.end() && it->second.received) retained[r] = it->second.summary;
    }
    stagedRetains.clear();
    for (const RegionId& r : stagedRemoves) drop(r);
    for (const StagedAdd& a : stagedAdds)
    {
        Entry& e   = table[a.node];
        e.ticket   = a.ticket;
        e.received = false;
        e.summary  = FarSummary();
        statistics.subscribed++;
    }
    stagedAdds.clear();
    stagedRemoves.clear();
}

void ClientRegionSync::abort()
{
    stagedAdds.clear();
    stagedRemoves.clear();
    stagedRetains.clear();
}

void ClientRegionSync::reset()
{
    std::vector<RegionId> nodes;
    for (const auto& kv : table) nodes.push_back(kv.first);
    for (const RegionId& r : nodes) drop(r);
    deltaChunks.clear();
    retained.clear();
    ClientChunkSync& sync = w.replication().chunkSync();
    for (const ChunkId& c : held) sync.release(c);
    held.clear();
    abort();
    // The far nodes were built from the old epoch's summaries and chunk state
    w.farContentForUpdate().dropAll();
}

}  // namespace Engine
}  // namespace Saiga
