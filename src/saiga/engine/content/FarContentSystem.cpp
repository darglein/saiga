/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/engine/content/FarContentSystem.h"

#include "saiga/core/math/TerrainSurface.h"
#include "saiga/engine/content/ChunkRecords.h"
#include "saiga/engine/content/ContentConvert.h"
#include "saiga/engine/content/ContentRenderSystem.h"
#include "saiga/engine/content/FarBaseBuilder.h"
#include "saiga/engine/content/FarCache.h"
#include "saiga/engine/content/FarSummary.h"
#include "saiga/engine/content/GenerationPipeline.h"
#include "saiga/engine/content/Tombstones.h"
#include "saiga/engine/core/Log.h"
#include "saiga/engine/core/StreamingPool.h"
#include "saiga/engine/net/Replication.h"
#include "saiga/engine/terrain/TerrainEditStore.h"
#include "saiga/engine/terrain/TerrainSystem.h"
#include "saiga/engine/world/World.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>

namespace Saiga
{
namespace Engine
{
namespace
{
double nowSeconds()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// a lies strictly inside b
bool insideNode(const RegionId& a, const RegionId& b)
{
    if (a.space != b.space || a.level >= b.level) return false;
    const int d = b.level - a.level;
    return (a.x >> d) == b.x && (a.z >> d) == b.z;
}

RegionId ancestorOf(const RegionId& a, int level)
{
    RegionId r  = a;
    const int d = level - a.level;
    r.level     = uint8_t(level);
    r.x         = a.x >> d;
    r.z         = a.z >> d;
    return r;
}

bool keyLess(const TierOneInstance& t, const InstanceKey& k)
{
    return t.key < k;
}
}  // namespace

FarContentSystem::FarContentSystem(World& world) : w(world) {}

// The World declares this system before its TerrainSystem: the streaming pool (and the completions that reference this
// system) is destroyed first; the jobs hold only shared values
FarContentSystem::~FarContentSystem() = default;

void FarContentSystem::setSettings(const FarContentSettings& s)
{
    auto finitePositive = [](double v) { return std::isfinite(v) && v > 0; };
    if (!(s.levelRatio > 1 && s.levelRatio <= 2))
        SAIGA_EXIT_ERROR("FarContentSettings: levelRatio must be in (1, 2] (is " + std::to_string(s.levelRatio) + ")");
    if (!(std::isfinite(s.fullDistance) && s.fullDistance >= 0))
        SAIGA_EXIT_ERROR("FarContentSettings: fullDistance must be finite and not negative");
    if (!finitePositive(s.viewDistance)) SAIGA_EXIT_ERROR("FarContentSettings: viewDistance must be positive");
    if (!(s.hysteresis >= 0 && s.hysteresis <= 1)) SAIGA_EXIT_ERROR("FarContentSettings: hysteresis must be in [0, 1]");
    if (s.nodesPerUpdate < 1 || s.resnapsPerUpdate < 1 || s.installBytesPerUpdate < 1 || s.maxResidentInstances < 1)
        SAIGA_EXIT_ERROR("FarContentSettings: the budgets must be at least 1");
    const Vulkan::FarRenderParameters& r = s.render;
    if (!(r.fadeBand >= 0 && r.fadeBand <= 1) || !(r.compensationMax >= 1 && std::isfinite(r.compensationMax)) ||
        !(r.compensationStrength >= 0 && std::isfinite(r.compensationStrength)) ||
        !(r.compensationReferenceKeep > 0 && r.compensationReferenceKeep <= 1) ||
        !(r.minPixels >= 0 && std::isfinite(r.minPixels)))
        SAIGA_EXIT_ERROR(
            "FarContentSettings::render: fadeBand in [0, 1], compensationMax >= 1, compensationStrength >= 0, "
            "compensationReferenceKeep in (0, 1], minPixels >= 0");
    config = s;
    dropAll();
}

void FarContentSystem::setSink(RenderSink* s)
{
    dropAll();
    sink           = s;
    sentParameters = false;
    reserved       = false;
}

void FarContentSystem::dropAll()
{
    for (auto& [id, p] : pending)
        if (p.request) p.request->cancel(w.terrain().streamingPool());
    pending.clear();
    built.clear();
    std::vector<RegionId> ids;
    for (const auto& kv : nodes) ids.push_back(kv.first);
    for (const RegionId& id : ids) removeNode(id);
    desired.clear();
    capSkipped.clear();
    capRefusedAt = 0;
    haveSpace    = false;
    keptCache.clear();
    meshCache.clear();
    lastKept     = nullptr;
    haveLastMesh = false;
}

bool FarContentSystem::servesSpace(SpaceId s) const
{
    if (!config.enabled || !sink || s >= w.spaceCount()) return false;
    if (w.contentRender().settings().centres != ContentCentres::View) return false;
    const SpaceTemplate& t = w.spaceTemplate(s);
    // S27b: also on a streaming client (the levels >= 1 from the region summaries)
    return t.farLevels > 0 && t.kind == SpaceKind::OpenWorld;
}

bool FarContentSystem::remoteNode(const RegionId& id) const
{
    return id.level > 0 && w.streaming() && !w.isHost();
}

bool FarContentSystem::inputsReady(const RegionId& node) const
{
    if (w.isHost() || !w.streaming()) return true;
    if (node.level > 0) return w.replication().regionSync().summary(node) != nullptr;
    ChunkId c;
    c.space = node.space;
    c.x     = node.x;
    c.z     = node.z;
    return w.replication().chunkSync().state(c) == ClientChunkSync::State::Synced;
}

bool FarContentSystem::runsOf(const RegionId& node, std::vector<VersionRun>& out) const
{
    if (!remoteNode(node))
    {
        out = farVersionRuns(w, node);
        return true;
    }
    const FarSummary* s = w.replication().regionSync().summary(node);
    if (!s) return false;
    out = s->runs;
    return true;
}

const FarSummary* FarContentSystem::summaryFor(const RegionId& node, FarSummary& scratch) const
{
    if (remoteNode(node)) return w.replication().regionSync().summary(node);
    scratch = deriveFarSummary(w, node);
    return &scratch;
}

std::vector<InstanceKey> FarContentSystem::tombstonesOf(const Node& n, int32_t k) const
{
    std::vector<InstanceKey> out;
    if (remoteNode(n.id))
    {
        if (const FarSummary* s = w.replication().regionSync().summary(n.id))
            if (const FarChunkState* st = s->find(k)) out = st->tombstones;
        return out;
    }
    const ChunkId c          = n.base->chunk(k);
    const uint16_t v         = n.base->versions[size_t(k)];
    const SpaceGeneration& g = w.generation().space(c.space);
    if (const ChunkRecord* r = w.contentRecords().find(c))
        for (const InstanceKey& key : r->tombstones)
            if (key.generatorSlot < 200 && key.counter < g.generator->keptCount(v, key.generatorSlot, n.id.level))
                out.push_back(key);
    return out;
}

double FarContentSystem::fullDistance(SpaceId s) const
{
    return config.fullDistance > 0 ? config.fullDistance : w.spaceTemplate(s).fullRadius;
}

double FarContentSystem::visibleDistance(SpaceId s, int level) const
{
    return fullDistance(s) * std::pow(config.levelRatio, double(level));
}

double FarContentSystem::nodeDistance(const RegionId& node, const Vec3& p) const
{
    const FarNodeChunks n = farNodeChunks(node, w.spaceTemplate(node.space).sizeChunks);
    const double x0 = n.x0 * chunkSize, z0 = n.z0 * chunkSize;
    const double x1 = (n.x0 + n.nx) * chunkSize, z1 = (n.z0 + n.nz) * chunkSize;
    const double dx = std::max({x0 - p.x(), 0.0, p.x() - x1});
    const double dz = std::max({z0 - p.z(), 0.0, p.z() - z1});
    return std::sqrt(dx * dx + dz * dz);
}

uint64_t FarContentSystem::effectiveCap() const
{
    const uint64_t limit = sink ? sink->staticInstanceLimit() : std::numeric_limits<uint64_t>::max();
    const double clamped = 0.8 * double(limit);
    return std::min<uint64_t>(uint64_t(config.maxResidentInstances),
                              clamped >= 1.8e19 ? std::numeric_limits<uint64_t>::max() : uint64_t(clamped));
}

std::vector<RegionId> FarContentSystem::select(SpaceId s, const Vec3& camera) const
{
    std::vector<RegionId> out;
    if (!camera.allFinite()) return out;
    const SpaceTemplate& t = w.spaceTemplate(s);
    const int top          = t.farLevels;
    std::set<RegionId> refined;
    uint64_t resident = 0;
    for (const auto& [id, n] : nodes)
    {
        resident += n.instances;
        for (int l = id.level + 1; l <= top; ++l) refined.insert(ancestorOf(id, l));
    }
    // At the cap, or a refinement was refused at this resident count (swap): no node is refined further (a removal
    // lowers the count and lets the selection try again)
    const bool capped  = resident > effectiveCap() || (capRefusedAt > 0 && resident >= capRefusedAt);
    const int32_t size = t.sizeChunks;
    const double h     = config.hysteresis;
    std::function<void(const RegionId&)> visit = [&](const RegionId& n)
    {
        const double dh = nodeDistance(n, camera);
        if (dh > config.viewDistance) return;
        if (n.level > 0)
        {
            const bool isRefined = refined.count(n) != 0;
            const double limit   = visibleDistance(s, n.level - 1) * (1 + (isRefined ? 2 * h : h));
            if (dh < limit && (isRefined || !capped))
            {
                for (int c = 0; c < 4; ++c)
                {
                    RegionId child;
                    child.space = s;
                    child.level = uint8_t(n.level - 1);
                    child.x     = n.x * 2 + (c & 1);
                    child.z     = n.z * 2 + (c >> 1);
                    if (farNodeChunks(child, size).count() > 0) visit(child);
                }
                return;
            }
        }
        out.push_back(n);
    };
    const int32_t roots = (size + (int32_t(1) << top) - 1) >> top;
    for (int32_t z = 0; z < roots; ++z)
        for (int32_t x = 0; x < roots; ++x)
        {
            RegionId r;
            r.space = s;
            r.level = uint8_t(top);
            r.x     = x;
            r.z     = z;
            visit(r);
        }
    // Nearest first, the coarse first at an equal distance
    std::vector<std::pair<std::pair<double, int>, RegionId>> order;
    for (const RegionId& id : out) order.push_back({{nodeDistance(id, camera), -int(id.level)}, id});
    std::sort(order.begin(), order.end());
    for (size_t i = 0; i < order.size(); ++i) out[i] = order[i].second;
    return out;
}

void FarContentSystem::sendParameters(SpaceId s)
{
    if (!sink) return;
    Vulkan::FarRenderParameters p = config.render;
    if (servesSpace(s))
    {
        p.fullDistance = float(fullDistance(s));
        p.levelRatio   = float(config.levelRatio);
        p.viewDistance = float(config.viewDistance);
    }
    else
        p.fullDistance = 0;
    if (sentParameters && p == lastParameters) return;
    sink->setFarParameters(p);
    lastParameters = p;
    sentParameters = true;
}

void FarContentSystem::drainPool()
{
    try
    {
        w.terrain().streamingPool().drain();
    }
    catch (const std::exception& e)
    {
        // As TerrainSystem::drainPool: a generator is pure and has no recoverable failure (§3)
        SAIGA_EXIT_ERROR(std::string("FarContentSystem: ") + e.what());
    }
}

void FarContentSystem::removeNode(const RegionId& id)
{
    auto it = nodes.find(id);
    if (it == nodes.end()) return;
    if (sink)
        for (const Set& s : it->second.sets)
            if (s.handle) sink->removeInstanceSet(s.handle);
    nodes.erase(it);
    statistics.removals++;
}

void FarContentSystem::cancelPending(const RegionId& id)
{
    auto it = pending.find(id);
    if (it == pending.end()) return;
    if (it->second.request) it->second.request->cancel(w.terrain().streamingPool());
    pending.erase(it);
    statistics.resultsDropped++;
}

std::shared_ptr<const FarBase> FarContentSystem::parentBase(const RegionId& node) const
{
    if (node.level + 1 > w.spaceTemplate(node.space).farLevels) return nullptr;
    const RegionId parent = ancestorOf(node, node.level + 1);
    auto p                = nodes.find(parent);
    if (p != nodes.end() && !p->second.stale) return p->second.base;
    // A parent base in the memory cache (its key at the current versions; none without the parent's runs)
    std::vector<VersionRun> runs;
    if (!runsOf(parent, runs)) return nullptr;
    const SpaceGeneration& g = w.generation().space(node.space);
    const uint64_t farHash   = w.generators().find(g.generatorId)->farHash;
    return w.generation().cache().findFar(FarBaseBuilder::key(g, parent, runs, farHash, retiredBasesOf(parent).get()));
}

std::shared_ptr<const FarBase> FarContentSystem::farBaseNow(const RegionId& node)
{
    const SpaceGeneration& g = w.generation().space(node.space);
    const uint64_t farHash   = w.generators().find(g.generatorId)->farHash;
    std::vector<VersionRun> runs;
    const bool ready = runsOf(node, runs);
    SAIGA_ASSERT(ready, "FarContentSystem::farBaseNow: a far node without its region summary");
    // S27d: a streaming client's received far bases of retired chunks (part of the key)
    const std::shared_ptr<const FarRetiredBases> retired = retiredBasesOf(node);
    const uint64_t key                                   = FarBaseBuilder::key(g, node, runs, farHash, retired.get());
    std::shared_ptr<const FarBase> found                 = w.generation().cache().findFar(key);
    if (found) return found;
    const std::shared_ptr<const FarBase> parent = parentBase(node);
    return w.generation().cache().insertFar(
        std::make_shared<const FarBase>(FarBaseBuilder::build(g, node, runs, farHash, parent.get(), retired.get())));
}

std::shared_ptr<const FarRetiredBases> FarContentSystem::retiredBasesOf(const RegionId& node) const
{
    if (!remoteNode(node)) return nullptr;
    const FarSummary* s = w.replication().regionSync().summary(node);
    return s ? s->farBases : nullptr;
}

bool FarContentSystem::request(const RegionId& node)
{
    const SpaceGeneration& g = w.generation().space(node.space);
    const uint64_t farHash   = w.generators().find(g.generatorId)->farHash;
    std::vector<VersionRun> runs;
    if (!runsOf(node, runs)) return false;
    const std::shared_ptr<const FarRetiredBases> retired = retiredBasesOf(node);
    const uint64_t key                                   = FarBaseBuilder::key(g, node, runs, farHash, retired.get());
    statistics.requests++;
    if (std::shared_ptr<const FarBase> b = w.generation().cache().findFar(key))
    {
        built[node] = {b, runs};
        statistics.memoryHits++;
        return false;
    }
    // The parent's base (installed: a refinement, or in the memory cache): the node's base is its restriction plus the
    // bands (an unusable parent, e.g. of other versions, is ignored by the build)
    const std::shared_ptr<const FarBase> parent = parentBase(node);
    const uint64_t counter                      = ++requestCounter;
    Pending& p                                  = pending[node];
    p.counter                                   = counter;
    p.runs                                      = runs;
    p.key                                       = key;
    p.request                                   = w.generation()
                    .contentSource(node.space)
                    .requestFarBase(
                        w.terrain().streamingPool(), node, runs, farHash, parent, disk, kFarPriority,
                        [this, node, counter](std::shared_ptr<const FarBase> base)
                        {
                            auto it = pending.find(node);
                            if (it == pending.end() || it->second.counter != counter)
                            {
                                statistics.resultsDropped++;
                                return;
                            }
                            const std::shared_ptr<FarBuildRequest> r = it->second.request;
                            built[node]                              = {std::move(base), std::move(it->second.runs)};
                            pending.erase(it);
                            statistics.builds++;
                            if (r && r->fromDisk) statistics.diskHits++;
                            if (r) statistics.buildMs += r->buildMs;
                        },
                        jobHookForTests, retired);
    statistics.maxPending = std::max(statistics.maxPending, int(pending.size()));
    return true;
}

int FarContentSystem::importanceLevel(SpaceId s, uint16_t version, uint32_t slot, uint32_t counter)
{
    const auto key = std::make_tuple(s, version, slot);
    if (!lastKept || key != lastKeptKey)
    {
        auto it = keptCache.find(key);
        if (it == keptCache.end())
        {
            const SpaceGeneration& g = w.generation().space(s);
            std::array<uint32_t, kMaxFarLevels + 1> kept{};
            for (int l = 0; l <= kMaxFarLevels; ++l) kept[size_t(l)] = g.generator->keptCount(version, slot, l);
            it = keptCache.emplace(key, kept).first;
        }
        lastKeptKey = key;
        lastKept    = &it->second;  // std::map nodes are stable
    }
    const int top = w.spaceTemplate(s).farLevels;
    int level     = 0;
    while (level < top && counter < (*lastKept)[size_t(level) + 1]) level++;
    return level;
}

StaticInstance FarContentSystem::convertTier(const Node& n, int32_t k, uint32_t baseIndex, const FarSummary& summary,
                                             bool tombstoned)
{
    const FarBase& b         = *n.base;
    const TierOneInstance& t = b.instances[baseIndex];
    const ChunkId c          = b.chunk(k);
    const RegionId& region   = n.sets[size_t(n.chunks[size_t(k)].set)].region;
    const SpaceGeneration& g = w.generation().space(c.space);
    const auto& slots        = w.generators().find(g.generatorId)->slots;
    const GeneratorSlot& gs  = slots[t.key.generatorSlot];
    // The slot's mesh (cached per space, slot and mesh slot until dropAll)
    const auto meshKey = std::make_tuple(c.space, t.key.generatorSlot, t.meshSlot);
    if (!haveLastMesh || meshKey != lastMeshKey)
    {
        auto mit = meshCache.find(meshKey);
        if (mit == meshCache.end())
        {
            const std::string mesh = t.meshSlot < gs.meshes.size() ? gs.meshes[t.meshSlot] : std::string();
            mit                    = meshCache
                      .emplace(meshKey,
                               w.contentRenderForUpdate().meshes().meshOf(g.generatorName, t.key.generatorSlot, mesh))
                      .first;
        }
        lastMeshKey  = meshKey;
        lastMesh     = mit->second;
        haveLastMesh = true;
    }
    const MeshId meshId = lastMesh;
    StaticInstance si;
    const int64_t rx = int64_t(region.x) << region.level, rz = int64_t(region.z) << region.level;
    // Exact in float: below 2^19 units of 1/256 m (a level-2 region) and |y| <= 2^23 height units
    si.position[0] = float((int64_t(c.x) - rx) * 65536 + t.x) / 256.0f;
    si.position[2] = float((int64_t(c.z) - rz) * 65536 + t.z) / 256.0f;
    int32_t y      = t.y;
    if ((gs.flags & ReSnapOnEdit) && w.spaceHasTerrain(c.space))
    {
        if (n.id.level == 0)
        {
            // S23b's exact re-snap over the level-0 samples
            if (w.terrainEdits().hasDeltas(c)) y = tierOneSurface(w, c, t.x, t.z);
        }
        else if (const FarChunkState* st = summary.find(k))
        {
            if (!st->deltas.empty())
            {
                const int64_t v = int64_t(t.y) + farDeltaAt(summary, *st, t.x, t.z);
                y = int32_t(std::min<int64_t>(std::max<int64_t>(v, -kTerrainHeightLimit), kTerrainHeightLimit));
            }
        }
    }
    si.position[1] = float(y) / 1024.0f;
    const Quat r   = contentRotation(t.yaw);
    si.setRotation(quat(float(r.w()), float(r.x()), float(r.y()), float(r.z())));
    si.mesh          = meshId;
    si.scale         = meshId == 0 || tombstoned ? 0.0f : float(contentScale(t.scale));
    si.key           = uint32_t(t.key.generatorSlot) << 24 | (t.key.counter & 0xFFFFFFu);
    const int lambda = importanceLevel(c.space, b.versions[size_t(k)], t.key.generatorSlot, t.key.counter);
    const int top    = w.spaceTemplate(c.space).farLevels;
    si.flags         = uint16_t(Vulkan::kFarManagedFlag | (lambda >= top ? Vulkan::kFarTopLevel : uint16_t(lambda)));
    return si;
}

void FarContentSystem::convertNode(Node& n, std::vector<std::vector<StaticInstance>>& inst)
{
    const RegionId& id  = n.id;
    const FarBase& base = *n.base;
    FarSummary scratch;
    const FarSummary* received = summaryFor(id, scratch);
    if (!received)
    {
        // A remote node whose summary went (not reached: the summary lives while the node is wanted)
        const SpaceTemplate& t = w.spaceTemplate(id.space);
        scratch  = emptyFarSummary(id, t.sizeChunks, t.baseSpacing, w.generation().space(id.space).current);
        received = &scratch;
    }
    const FarSummary& summary = *received;
    std::map<RegionId, int32_t> setIndex;
    n.chunks.assign(size_t(base.chunkCount()), Chunk());
    n.sets.clear();
    inst.clear();
    const SpaceGeneration& g = w.generation().space(id.space);
    for (int32_t k = 0; k < base.chunkCount(); ++k)
    {
        const ChunkId c                        = base.chunk(k);
        const std::vector<StaticPart>& statics = w.generation().staticList(c);
        const uint32_t tier                    = base.chunkFirst[size_t(k) + 1] - base.chunkFirst[size_t(k)];
        if (tier + statics.size() == 0) continue;
        // Level >= 3: one sub-set per level-2 block
        const RegionId region = id.level > 2 ? ancestorOf(farNodeOf(c, 0), 2) : id;
        auto it               = setIndex.find(region);
        if (it == setIndex.end())
        {
            it = setIndex.emplace(region, int32_t(n.sets.size())).first;
            n.sets.push_back(Set{region, InstanceSetHandle(), {}});
            inst.emplace_back();
        }
        Chunk& ch        = n.chunks[size_t(k)];
        ch.set           = it->second;
        ch.first         = uint32_t(inst[size_t(ch.set)].size());
        ch.tier          = tier;
        ch.statics       = uint32_t(statics.size());
        const auto first = base.instances.begin() + base.chunkFirst[size_t(k)];
        const auto last  = base.instances.begin() + base.chunkFirst[size_t(k) + 1];
        if (const FarChunkState* st = summary.find(k))
            for (const InstanceKey& key : st->tombstones)
            {
                auto f = std::lower_bound(first, last, key, keyLess);
                if (f != last && f->key == key) ch.applied.push_back(key);
            }
        for (uint32_t i = base.chunkFirst[size_t(k)]; i < base.chunkFirst[size_t(k) + 1]; ++i)
        {
            const bool dead = std::binary_search(ch.applied.begin(), ch.applied.end(), base.instances[i].key);
            inst[size_t(ch.set)].push_back(convertTier(n, k, i, summary, dead));
        }
        const int64_t rx = int64_t(region.x) << region.level, rz = int64_t(region.z) << region.level;
        for (uint32_t i = 0; i < uint32_t(statics.size()); ++i)
        {
            const StaticPart& p = statics[i];
            StaticInstance si;
            si.position[0] = float(p.x - rx * 65536) / 256.0f;
            si.position[1] = float(p.y) / 1024.0f;
            si.position[2] = float(p.z - rz * 65536) / 256.0f;
            const Quat r   = contentRotation(p.yaw);
            si.setRotation(quat(float(r.w()), float(r.x()), float(r.y()), float(r.z())));
            si.mesh  = w.contentRenderForUpdate().meshes().meshOf(g.generatorName, 255, p.mesh);
            si.scale = si.mesh == 0 ? 0.0f : 1.0f;
            si.key   = uint32_t(255) << 24 | (i & 0xFFFFFFu);
            si.flags = uint16_t(Vulkan::kFarManagedFlag | Vulkan::kFarAlwaysLevel);
            inst[size_t(ch.set)].push_back(si);
        }
    }
}

std::vector<std::pair<RegionId, std::vector<StaticInstance>>> FarContentSystem::buildNodeInstances(const RegionId& node)
{
    Node n;
    n.id   = node;
    n.base = farBaseNow(node);
    std::vector<std::vector<StaticInstance>> inst;
    convertNode(n, inst);
    std::vector<std::pair<RegionId, std::vector<StaticInstance>>> out;
    for (size_t i = 0; i < n.sets.size(); ++i) out.push_back({n.sets[i].region, std::move(inst[i])});
    return out;
}

void FarContentSystem::install(const RegionId& id, const Built& b)
{
    // The conversion over the delivered base (no second fetch) with the overlays of the current state
    Node n;
    n.id   = id;
    n.base = b.base;
    n.runs = b.runs;
    std::vector<std::vector<StaticInstance>> inst;
    convertNode(n, inst);
    for (size_t i = 0; i < n.sets.size(); ++i)
    {
        n.instances += inst[i].size();
        n.sets[i].handle  = sink->addInstanceSet(n.sets[i].region, inst[i], uint32_t(inst[i].size()));
        n.sets[i].current = std::move(inst[i]);
    }
    nodes[id] = std::move(n);
    statistics.installs++;
}

void FarContentSystem::applyTombstones(Node& n, int32_t k)
{
    Chunk& ch = n.chunks[size_t(k)];
    if (ch.set < 0 || ch.tier == 0) return;
    const FarBase& b = *n.base;
    const auto first = b.instances.begin() + b.chunkFirst[size_t(k)];
    const auto last  = b.instances.begin() + b.chunkFirst[size_t(k) + 1];
    std::vector<InstanceKey> now;
    // S27b: a remote node's from its summary
    for (const InstanceKey& key : tombstonesOf(n, k))
    {
        auto it = std::lower_bound(first, last, key, keyLess);
        if (it != last && it->key == key) now.push_back(key);
    }
    Set& s = n.sets[size_t(ch.set)];
    for (const InstanceKey& key : now)
        if (!std::binary_search(ch.applied.begin(), ch.applied.end(), key))
        {
            const uint32_t pos = ch.first + uint32_t(std::lower_bound(first, last, key, keyLess) - first);
            sink->removeInstance(s.handle, pos);
            s.current[pos].scale = 0;
            statistics.tombstonesHidden++;
        }
    std::unique_ptr<FarSummary> scratch;
    const FarSummary* summary = nullptr;
    for (const InstanceKey& key : ch.applied)
        if (!std::binary_search(now.begin(), now.end(), key))
        {
            if (!summary)
            {
                scratch = std::make_unique<FarSummary>();
                summary = summaryFor(n.id, *scratch);
                if (!summary)
                {
                    const SpaceTemplate& t = w.spaceTemplate(n.id.space);
                    *scratch =
                        emptyFarSummary(n.id, t.sizeChunks, t.baseSpacing, w.generation().space(n.id.space).current);
                    summary = scratch.get();
                }
            }
            const uint32_t index = uint32_t(std::lower_bound(first, last, key, keyLess) - b.instances.begin());
            const uint32_t pos   = ch.first + (index - b.chunkFirst[size_t(k)]);
            s.current[pos]       = convertTier(n, k, index, *summary, false);
            sink->updateInstances(s.handle, pos, {s.current[pos]});
            statistics.instancesRestored++;
        }
    ch.applied = std::move(now);
}

void FarContentSystem::recordChanged(const ChunkId& chunk)
{
    if (!haveSpace || chunk.space != space || !sink) return;
    const uint16_t v   = w.effectivePlacementVersion(chunk);
    const int top      = w.spaceTemplate(space).farLevels;
    const int32_t size = w.spaceTemplate(space).sizeChunks;
    auto versionIn     = [](const std::vector<VersionRun>& runs, int32_t index)
    {
        for (const VersionRun& r : runs)
        {
            if (index < int32_t(r.length)) return r.version;
            index -= int32_t(r.length);
        }
        return uint16_t(0);
    };
    for (int level = 0; level <= top; ++level)
    {
        const RegionId id = farNodeOf(chunk, level);
        const int32_t k   = farNodeChunks(id, size).indexOf(chunk.x, chunk.z);
        // S27b: a remote node follows its summary (summaryChanged), not the local records
        if (k < 0 || remoteNode(id)) continue;
        auto p = pending.find(id);
        if (p != pending.end() && versionIn(p->second.runs, k) != v) cancelPending(id);
        auto b = built.find(id);
        if (b != built.end() && versionIn(b->second.runs, k) != v) built.erase(b);
        auto n = nodes.find(id);
        if (n == nodes.end()) continue;
        if (n->second.base->versions[size_t(k)] != v)
        {
            // Another placement: rebuilt (the installed node stays until the new one is built)
            if (!n->second.stale) statistics.rebuilds++;
            n->second.stale = true;
        }
        else if (!n->second.stale)
            applyTombstones(n->second, k);
    }
}

void FarContentSystem::storedBaseChanged(const ChunkId& chunk)
{
    if (!haveSpace || chunk.space != space || !sink) return;
    const SpaceGeneration& g = w.generation().space(space);
    const uint64_t farHash   = w.generators().find(g.generatorId)->farHash;
    const int top            = w.spaceTemplate(space).farLevels;
    for (int level = 0; level <= top; ++level)
    {
        const RegionId id = farNodeOf(chunk, level);
        std::vector<VersionRun> runs;
        if (!runsOf(id, runs)) continue;
        const uint64_t key = FarBaseBuilder::key(g, id, runs, farHash, retiredBasesOf(id).get());
        auto p             = pending.find(id);
        if (p != pending.end() && p->second.key != key) cancelPending(id);
        auto b = built.find(id);
        if (b != built.end() && b->second.base->key != key) built.erase(b);
        auto n = nodes.find(id);
        if (n != nodes.end() && n->second.base->key != key && !n->second.stale)
        {
            statistics.rebuilds++;
            n->second.stale = true;
        }
    }
}

void FarContentSystem::summaryChanged(const RegionId& node, const std::vector<int32_t>& chunks)
{
    if (!haveSpace || node.space != space || !sink) return;
    std::vector<VersionRun> runs;
    if (!runsOf(node, runs)) return;
    // The key with the received far bases (CodeRabbit: a change of only the far bases kept the base built without them)
    const SpaceGeneration& g = w.generation().space(node.space);
    const uint64_t key =
        FarBaseBuilder::key(g, node, runs, w.generators().find(g.generatorId)->farHash, retiredBasesOf(node).get());
    auto p = pending.find(node);
    if (p != pending.end() && (p->second.runs != runs || p->second.key != key)) cancelPending(node);
    auto b = built.find(node);
    if (b != built.end() && (b->second.runs != runs || b->second.base->key != key)) built.erase(b);
    auto it = nodes.find(node);
    if (it == nodes.end()) return;
    Node& n = it->second;
    if (n.runs != runs || n.base->key != key)
    {
        // Another placement: rebuilt (the installed node stays until the new one is built)
        if (!n.stale) statistics.rebuilds++;
        n.stale = true;
        return;
    }
    if (n.stale) return;
    const SpaceTemplate& t = w.spaceTemplate(node.space);
    const int64_t S        = 256 / t.baseSpacing;
    for (int32_t k : chunks)
    {
        if (k < 0 || k >= n.base->chunkCount()) continue;
        applyTombstones(n, k);
        // The re-snap of the chunk's instances with the new deltas (drained by the view updates)
        const ChunkId c = n.base->chunk(k);
        SampleRect box;
        box.i0 = int64_t(c.x) * S;
        box.k0 = int64_t(c.z) * S;
        box.i1 = box.i0 + S;
        box.k1 = box.k0 + S;
        // A partly done re-snap starts over (CodeRabbit #98 round 2: the cursor skipped the changed instances)
        n.resnapCursor = 0;
        if (n.dirty.empty())
            n.dirty.push_back(box);
        else
        {
            SampleRect& d = n.dirty.front();
            d.i0          = std::min(d.i0, box.i0);
            d.k0          = std::min(d.k0, box.k0);
            d.i1          = std::max(d.i1, box.i1);
            d.k1          = std::max(d.k1, box.k1);
        }
    }
}

void FarContentSystem::terrainChanged(SpaceId s, const SampleRect& box)
{
    if (!haveSpace || s != space || box.empty() || nodes.empty()) return;
    const SpaceTemplate& t = w.spaceTemplate(s);
    const int64_t S        = 256 / t.baseSpacing;
    for (auto& [id, n] : nodes)
    {
        // S27b: a remote node's deltas come with its summary (summaryChanged)
        if (remoteNode(id)) continue;
        const FarNodeChunks c = farNodeChunks(id, t.sizeChunks);
        // The node's samples grown by one level-L step (Δ_L reaches one step cell)
        const int64_t grow = farDeltaStep(t.baseSpacing, id.level) / t.baseSpacing;
        const int64_t i0 = int64_t(c.x0) * S - grow, i1 = int64_t(c.x0 + c.nx) * S + grow;
        const int64_t k0 = int64_t(c.z0) * S - grow, k1 = int64_t(c.z0 + c.nz) * S + grow;
        if (box.i1 < i0 || box.i0 > i1 || box.k1 < k0 || box.k0 > k1) continue;
        n.resnapCursor = 0;
        if (n.dirty.empty())
            n.dirty.push_back(box);
        else
        {
            SampleRect& d = n.dirty.front();
            d.i0          = std::min(d.i0, box.i0);
            d.k0          = std::min(d.k0, box.k0);
            d.i1          = std::max(d.i1, box.i1);
            d.k1          = std::max(d.k1, box.k1);
        }
    }
}

void FarContentSystem::drainResnaps(bool all)
{
    if (!w.spaceHasTerrain(space)) return;
    int64_t budget           = all ? std::numeric_limits<int64_t>::max() : config.resnapsPerUpdate;
    const SpaceTemplate& t   = w.spaceTemplate(space);
    const SpaceGeneration& g = w.generation().space(space);
    const auto& slots        = w.generators().find(g.generatorId)->slots;
    for (auto& [id, n] : nodes)
    {
        // A stale node waits for its replacement, except one the cap keeps (its re-snaps still apply; CodeRabbit #97
        // round 3)
        if (n.dirty.empty() || (n.stale && !capSkipped.count(id))) continue;
        if (budget <= 0) break;
        const SampleRect box = n.dirty.front();
        FarSummary scratch;
        const FarSummary* received = summaryFor(id, scratch);
        // No summary yet (a streaming client): the area stays dirty until it arrives
        if (!received) continue;
        const FarSummary& summary = *received;
        const int64_t cell        = int64_t(t.baseSpacing) * 256;
        const int64_t grow        = int64_t(farDeltaStep(t.baseSpacing, id.level)) * 256;
        const int64_t x0 = box.i0 * cell - grow, x1 = box.i1 * cell + grow;
        const int64_t z0 = box.k0 * cell - grow, z1 = box.k1 * cell + grow;
        const FarBase& b = *n.base;
        std::vector<std::pair<uint32_t, uint32_t>> ranges(n.sets.size(), {UINT32_MAX, 0});
        // The budget counts instances (CodeRabbit #97: it was checked per node only); an unfinished node keeps its
        // area and resumes at the cursor in the next update
        bool finished = true;
        for (int32_t k = 0; k < b.chunkCount() && finished; ++k)
        {
            if (b.chunkFirst[size_t(k) + 1] <= n.resnapCursor) continue;
            const Chunk& ch = n.chunks[size_t(k)];
            if (ch.set < 0 || ch.tier == 0) continue;
            const ChunkId c = b.chunk(k);
            if (int64_t(c.x + 1) * 65536 < x0 || int64_t(c.x) * 65536 > x1 || int64_t(c.z + 1) * 65536 < z0 ||
                int64_t(c.z) * 65536 > z1)
                continue;
            Set& s = n.sets[size_t(ch.set)];
            for (uint32_t i = std::max(b.chunkFirst[size_t(k)], n.resnapCursor); i < b.chunkFirst[size_t(k) + 1]; ++i)
            {
                const TierOneInstance& ti = b.instances[i];
                if (!(slots[ti.key.generatorSlot].flags & ReSnapOnEdit)) continue;
                const int64_t gx = int64_t(c.x) * 65536 + ti.x, gz = int64_t(c.z) * 65536 + ti.z;
                if (gx < x0 || gx > x1 || gz < z0 || gz > z1) continue;
                if (budget <= 0)
                {
                    n.resnapCursor = i;
                    finished       = false;
                    break;
                }
                budget--;
                const uint32_t pos      = ch.first + (i - b.chunkFirst[size_t(k)]);
                const bool dead         = std::binary_search(ch.applied.begin(), ch.applied.end(), ti.key);
                const StaticInstance si = convertTier(n, k, i, summary, dead);
                if (si.position[1] == s.current[pos].position[1]) continue;
                s.current[pos]                = si;
                ranges[size_t(ch.set)].first  = std::min(ranges[size_t(ch.set)].first, pos);
                ranges[size_t(ch.set)].second = std::max(ranges[size_t(ch.set)].second, pos);
            }
        }
        for (size_t si = 0; si < ranges.size(); ++si)
        {
            if (ranges[si].first > ranges[si].second) continue;
            const Set& s = n.sets[si];
            sink->updateInstances(
                s.handle, ranges[si].first,
                std::vector<StaticInstance>(s.current.begin() + std::ptrdiff_t(ranges[si].first),
                                            s.current.begin() + std::ptrdiff_t(ranges[si].second + 1)));
            statistics.resnapped += ranges[si].second - ranges[si].first + 1;
        }
        if (finished)
        {
            n.dirty.clear();
            n.resnapCursor = 0;
        }
    }
}

bool FarContentSystem::hasDesiredAncestor(const RegionId& id, const std::set<RegionId>& desiredSet) const
{
    const int top = w.spaceTemplate(id.space).farLevels;
    for (int l = id.level + 1; l <= top; ++l)
        if (desiredSet.count(ancestorOf(id, l))) return true;
    return false;
}

bool FarContentSystem::hasInstalledAncestor(const RegionId& id) const
{
    const int top = w.spaceTemplate(id.space).farLevels;
    for (int l = id.level + 1; l <= top; ++l)
        if (nodes.count(ancestorOf(id, l))) return true;
    return false;
}

void FarContentSystem::swap(bool complete)
{
    const std::set<RegionId> desiredSet(desired.begin(), desired.end());
    size_t budget = complete ? std::numeric_limits<size_t>::max() : config.installBytesPerUpdate;
    bool any      = false;
    bool late     = false;
    // The instances an install submits: the base's tier-1 instances and the plan's static parts of its chunks
    // (CodeRabbit #97: the budgets and the cap counted only the tier-1 instances)
    auto nodeInstances = [&](const RegionId& id)
    {
        const FarBase& base = *built.at(id).base;
        uint64_t c          = base.instances.size();
        for (int32_t k = 0; k < base.chunkCount(); ++k) c += w.generation().staticList(base.chunk(k)).size();
        return c;
    };
    auto cost = [&](const std::vector<RegionId>& ids)
    {
        size_t c = 0;
        for (const RegionId& id : ids) c += size_t(nodeInstances(id)) * sizeof(StaticInstance);
        return c;
    };
    auto allowed = [&](size_t c) { return complete || !any || c <= budget; };
    // The resident cap (H6): a swap that adds instances must stay below effectiveCap (the sink's device limit), else
    // the replaced node stays (a refinement) or the area stays empty (a new area, nearest first); a refused desired
    // node counts as done for allInstalled (also a refused rebuild: its stale node is the best content within the cap)
    uint64_t resident = 0;
    for (const auto& kv : nodes) resident += kv.second.instances;
    const uint64_t cap = effectiveCap();
    capSkipped.clear();
    auto builtInstances = [&](const std::vector<RegionId>& ids)
    {
        uint64_t c = 0;
        for (const RegionId& id : ids) c += nodeInstances(id);
        return c;
    };
    auto fits = [&](uint64_t removed, uint64_t added, const std::vector<RegionId>& ids)
    {
        if (added <= removed || resident - removed + added <= cap) return true;
        for (const RegionId& id : ids) capSkipped.insert(id);
        statistics.capLimited++;
        if (capRefusedAt == 0 || resident < capRefusedAt) capRefusedAt = std::max<uint64_t>(resident, 1);
        if (!loggedCap)
        {
            loggedCap = true;
            SAIGA_LOG("far", "far content: %llu resident instances, a swap to %llu would pass the cap %llu",
                      static_cast<unsigned long long>(resident),
                      static_cast<unsigned long long>(resident - removed + added),
                      static_cast<unsigned long long>(cap));
        }
        return false;
    };
    auto installedInstances = [&](const RegionId& id)
    {
        auto it = nodes.find(id);
        return it == nodes.end() ? uint64_t(0) : it->second.instances;
    };
    auto consume = [&](size_t c)
    {
        any = true;
        budget -= std::min(budget, c);
        statistics.swaps++;
    };
    // 1. Installed nodes that are not desired and have no desired ancestor: refined (all desired nodes inside them
    // built) or beyond the view distance (nothing desired inside: removed)
    std::vector<RegionId> installedIds;
    for (const auto& kv : nodes) installedIds.push_back(kv.first);
    for (const RegionId& x : installedIds)
    {
        if (!nodes.count(x) || desiredSet.count(x) || hasDesiredAncestor(x, desiredSet)) continue;
        std::vector<RegionId> inner;
        for (const RegionId& d : desired)
            if (insideNode(d, x)) inner.push_back(d);
        if (inner.empty())
        {
            // The removed node's instances leave the resident count (CodeRabbit #97 round 2)
            resident -= std::min(resident, installedInstances(x));
            removeNode(x);
            continue;
        }
        bool ready = true;
        for (const RegionId& d : inner) ready = ready && built.count(d);
        if (!ready)
        {
            late = true;
            continue;
        }
        const size_t c = cost(inner);
        if (!allowed(c)) continue;
        if (!fits(installedInstances(x), builtInstances(inner), inner)) continue;
        resident -= installedInstances(x);
        removeNode(x);
        for (const RegionId& d : inner)
        {
            install(d, built.at(d));
            resident += installedInstances(d);
            built.erase(d);
        }
        consume(c);
    }
    // 2. Desired nodes: new areas, coarsenings (their installed descendants removed) and rebuilds
    for (const RegionId& d : desired)
    {
        auto it            = nodes.find(d);
        const bool rebuild = it != nodes.end() && it->second.stale;
        if (it != nodes.end() && !rebuild) continue;
        auto b = built.find(d);
        if (b == built.end())
        {
            late = late || rebuild;
            continue;
        }
        if (!rebuild && hasInstalledAncestor(d)) continue;
        const size_t c = cost({d});
        if (!allowed(c)) continue;
        std::vector<RegionId> covered;
        if (rebuild)
            covered.push_back(d);
        else
            for (const auto& kv : nodes)
                if (insideNode(kv.first, d)) covered.push_back(kv.first);
        uint64_t removed = 0;
        for (const RegionId& x : covered) removed += installedInstances(x);
        if (!fits(removed, builtInstances({d}), {d})) continue;
        for (const RegionId& x : covered) removeNode(x);
        resident -= removed;
        install(d, b->second);
        resident += installedInstances(d);
        built.erase(d);
        consume(c);
    }
    if (late) statistics.lateSwaps++;
    // Results no longer desired are dropped (the ContentCache keeps their bases)
    for (auto it = built.begin(); it != built.end();)
        it = desiredSet.count(it->first) ? std::next(it) : built.erase(it);
}

bool FarContentSystem::resnapsPending() const
{
    for (const auto& kv : nodes)
        if (!kv.second.dirty.empty() && (!kv.second.stale || capSkipped.count(kv.first))) return true;
    return false;
}

bool FarContentSystem::allInstalled() const
{
    for (const RegionId& d : desired)
    {
        // S27b: a node waiting for its network inputs does not hold up completeView
        if (!inputsReady(d)) continue;
        auto it = nodes.find(d);
        if ((it == nodes.end() || it->second.stale) && !capSkipped.count(d) && !blockedBySibling(d)) return false;
    }
    return true;
}

bool FarContentSystem::blockedBySibling(const RegionId& d) const
{
    // A refinement of an installed ancestor waits for every desired node inside it (an atomic swap): one of them
    // without its network inputs blocks the ready ones too, so they do not hold up completeView either (CodeRabbit
    // #98: completeView waited for its deadline)
    const int top = w.spaceTemplate(d.space).farLevels;
    for (int l = d.level + 1; l <= top; ++l)
    {
        const RegionId a = ancestorOf(d, l);
        if (!nodes.count(a)) continue;
        for (const RegionId& e : desired)
            if (insideNode(e, a) && !inputsReady(e)) return true;
        return false;
    }
    return false;
}

void FarContentSystem::update(SpaceId s, const Vec3& camera, bool complete)
{
    statistics.updates++;
    if (haveSpace && space != s) dropAll();
    haveSpace = true;
    space     = s;
    sendParameters(s);
    if (!reserved && sink)
    {
        // The instance buffer's capacity up front (installs never grow and copy it during a flight)
        const uint64_t cap   = effectiveCap();
        const uint64_t limit = sink->staticInstanceLimit();
        sink->reserveStaticInstances(std::min<uint64_t>(cap + cap / 5, limit));
        reserved = true;
    }
    drainPool();
    drainResnaps(complete);
    {
        // A removal below the refused count lets the selection refine again
        uint64_t resident = 0;
        for (const auto& kv : nodes) resident += kv.second.instances;
        if (capRefusedAt > 0 && resident < capRefusedAt) capRefusedAt = 0;
    }
    desired = select(s, camera);
    const std::set<RegionId> desiredSet(desired.begin(), desired.end());
    // Requests of nodes no longer desired are cancelled
    std::vector<RegionId> stalePending;
    for (const auto& kv : pending)
        if (!desiredSet.count(kv.first)) stalePending.push_back(kv.first);
    for (const RegionId& id : stalePending) cancelPending(id);
    // S27b: built results whose inputs went (a summary dropped meanwhile) wait for them again
    for (auto it = built.begin(); it != built.end();) it = inputsReady(it->first) ? std::next(it) : built.erase(it);
    int budget = complete ? std::numeric_limits<int>::max() : config.nodesPerUpdate;
    for (const RegionId& d : desired)
    {
        if (budget <= 0) break;
        auto it = nodes.find(d);
        if (it != nodes.end() && !it->second.stale) continue;
        if (built.count(d) || pending.count(d) || !inputsReady(d)) continue;
        if (request(d)) budget--;
    }
    swap(complete);
}

bool FarContentSystem::viewUpdate(SpaceId s, const Vec3& camera, bool complete, double deadline)
{
    if (!sink || !camera.allFinite()) return true;
    if (!servesSpace(s))
    {
        if (!nodes.empty() || !pending.empty()) dropAll();
        sendParameters(s);
        return true;
    }
    if (!complete || !config.completeWithView)
    {
        update(s, camera, false);
        return true;
    }
    // Past the deadline: a budgeted update only (CodeRabbit #97: the complete update requested and installed every
    // missing node before the deadline was checked); an already complete view still succeeds
    if (nowSeconds() >= deadline)
    {
        update(s, camera, false);
        // Complete only with the re-snaps done too (CodeRabbit #97 round 2: the budgeted update left some dirty)
        return allInstalled() && !resnapsPending();
    }
    update(s, camera, true);
    StreamingPool& pool = w.terrain().streamingPool();
    while (!allInstalled())
    {
        if (nowSeconds() >= deadline) return false;
        if (!pool.runOneOnCaller()) pool.waitIdleFor(std::min(0.005, std::max(0.0, deadline - nowSeconds())));
        drainPool();
        // A dropped result (a record change during the wait) is requested again
        for (const RegionId& d : desired)
        {
            auto it = nodes.find(d);
            if (it != nodes.end() && !it->second.stale) continue;
            if (!built.count(d) && !pending.count(d) && inputsReady(d)) request(d);
        }
        swap(true);
    }
    return true;
}

double FarContentSystem::readiness(SpaceId s, const Vec3& camera, double radius) const
{
    if (!servesSpace(s) || !camera.allFinite()) return 1;
    const std::vector<RegionId> want = select(s, camera);
    size_t n = 0, ready = 0;
    for (const RegionId& id : want)
    {
        if (nodeDistance(id, camera) > radius) continue;
        n++;
        auto it = nodes.find(id);
        if (it != nodes.end() && !it->second.stale) ready++;
    }
    return n == 0 ? 1.0 : double(ready) / double(n);
}

std::vector<RegionId> FarContentSystem::installedNodes() const
{
    std::vector<RegionId> out;
    for (const auto& kv : nodes) out.push_back(kv.first);
    return out;
}

std::vector<InstanceSetHandle> FarContentSystem::setsOf(const RegionId& node) const
{
    std::vector<InstanceSetHandle> out;
    auto it = nodes.find(node);
    if (it == nodes.end()) return out;
    for (const Set& s : it->second.sets) out.push_back(s.handle);
    return out;
}

std::shared_ptr<const FarBase> FarContentSystem::baseOf(const RegionId& node) const
{
    auto it = nodes.find(node);
    return it == nodes.end() ? nullptr : it->second.base;
}

FarContentSystem::Stats FarContentSystem::stats() const
{
    Stats s = statistics;
    s.nodesPerLevel.fill(0);
    s.residentInstances = 0;
    for (const auto& [id, n] : nodes)
    {
        if (id.level < kMaxFarLevels) s.nodesPerLevel[id.level]++;
        s.residentInstances += n.instances;
    }
    s.desiredNodes = desired.size();
    return s;
}

}  // namespace Engine
}  // namespace Saiga
