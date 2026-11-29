/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// FarContentSystem (docs/engine_design.md §10.4; S27a, H4-H9 of docs/stages/S27_far_content.plan.md), owned by the
// World (World::farContent()): the far nodes of the view camera's space. Active in a space with
// SpaceTemplate::farLevels > 0 while the content render centres are View and a sink is set; the ContentRenderSystem
// then builds no View sets there. S27b (H11): on a streaming client (whose local state covers only its subscribed
// chunks) the nodes of levels >= 1 are built from the region summaries the host sends (ClientRegionSync: the version
// runs, tombstones and level-L deltas) and the level-0 nodes from the held chunks' synced state; a node without its
// inputs is not built and waits (completeView does not wait for it; readiness counts it as missing).
//
// A far node RegionId{space, L, x, z} (L in 0..farLevels; 0: one chunk) holds the tier-1 instances of its chunks with
// counter < keptCount(v, slot, L) (the subset property: tombstones and re-snaps apply at every level) plus the plan's
// static parts of its chunks (λ 15). Every instance carries its importance level λ = max {L <= farLevels: counter <
// keptCount(v, slot, L)} in StaticInstance::flags (kFarManagedFlag | λ, the top level farLevels as kFarTopLevel), so
// the GPU draws it while its origin is within V(λ) = D0 * levelRatio^λ (and the view distance) of the main camera.
//
// Selection (per view update, H5): from the roots (level farLevels), a node of level L is refined while its horizontal
// distance to the camera is below V(L - 1) * (1 + h) (1 + 2h once refined; h = hysteresis), nodes beyond the view
// distance are dropped. Missing nodes are built on the streaming pool (ContentSource::requestFarBase: the far disk
// cache, else per 4 x 4-chunk block from the parent's base or directly; nodesPerUpdate requests per update, nearest
// first), the results applied at the pool's drain (a result whose version runs changed meanwhile is dropped). Swaps are
// atomic per area: the replacement nodes are installed and the replaced ones removed in the same update, only when all
// replacement nodes are built (an area never has two installed nodes or a hole; installBytesPerUpdate, one swap per
// update always allowed). Installed nodes of level >= 3 are split into sub-sets of 4 x 4 chunks (RegionId{space, 2, bx,
// bz}, one per level-2 block). The overlays at install (H7): the chunk records' tombstones (scale 0), the re-snap of
// ReSnapOnEdit instances of edited chunks (level 0: the exact surface rule over the level-0 samples, S23b; level >= 1:
// y + Δ_L, the deltas at the node's level-L samples interpolated, FarSummary), the static parts, the conversion to
// node-relative StaticInstances. Live changes: a record of another version rebuilds the nodes containing the chunk (the
// installed one stays until the new one is built), a tombstone change is diffed (removeInstance / updateInstances),
// terrain edits queue re-snaps (resnapsPerUpdate instances per update).

#pragma once

#include "saiga/core/math/ChunkId.h"
#include "saiga/core/math/Types.h"
#include "saiga/engine/content/ChunkContent.h"
#include "saiga/engine/content/FarBaseBuilder.h"
#include "saiga/engine/content/gen/FarThinning.h"
#include "saiga/engine/sync/RenderSink.h"
#include "saiga/engine/terrain/SampleRect.h"
#include "saiga/export.h"
#include "saiga/vulkan/scene/RenderSceneTypes.h"

#include <array>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace Saiga
{
namespace Engine
{
class World;
class FarCache;
struct FarBuildRequest;
struct FarSummary;

// The far content settings of a World (runtime, not saved; World::setFarContentSettings between steps; S37 maps quality
// tiers to them). Which instances exist at a level is content (the generator's keptCount); where they show is this
struct FarContentSettings
{
    // Far content in spaces with farLevels > 0 and ContentCentres::View
    bool enabled = true;
    // D0, the full-detail distance (0: the space template's fullRadius)
    double fullDistance = 0;
    // r in (1, 2]: V(λ) = D0 * r^λ (the live thinning control: a smaller r thins faster)
    double levelRatio   = 2;
    double viewDistance = 30000, hysteresis = 0.15;
    // Pool requests per update and re-snapped instances per update (completeView: no limit)
    int nodesPerUpdate = 8, resnapsPerUpdate = 4096;
    // The bytes of instances installed per update (one swap is always allowed); the resident instances' cap (clamped
    // to the device: 0.8 of the sink's static instance limit)
    size_t installBytesPerUpdate = size_t(4) << 20, maxResidentInstances = 6000000;
    // completeView also completes the far nodes (false: a budgeted update)
    bool completeWithView = true;
    // Sent with RenderSink::setFarParameters (fullDistance, levelRatio and viewDistance from the fields above)
    Vulkan::FarRenderParameters render;
};

class SAIGA_ENGINE_API FarContentSystem
{
   public:
    explicit FarContentSystem(World& world);
    ~FarContentSystem();
    FarContentSystem(const FarContentSystem&)            = delete;
    FarContentSystem& operator=(const FarContentSystem&) = delete;

    // Checked (every build, SAIGA_EXIT_ERROR): levelRatio in (1, 2], positive finite distances, hysteresis in [0, 1],
    // budgets >= 1. A change drops every node (the next update selects again)
    void setSettings(const FarContentSettings& settings);
    const FarContentSettings& settings() const { return config; }
    // World::setRenderSink: the old sink's sets are removed (no sink: nothing is drawn)
    void setSink(RenderSink* sink);
    // The far disk cache (World construction; null: memory only)
    void setDiskCache(std::shared_ptr<FarCache> cache) { disk = std::move(cache); }
    const FarCache* diskCache() const { return disk.get(); }
    // A load or a pin change: every node is removed and selected again
    void dropAll();

    // The far system draws the space (enabled, a sink, View centres, farLevels > 0)
    bool servesSpace(SpaceId space) const;
    // View (TerrainSystem::updateView / completeView through the World): complete requests every desired node and runs
    // the pool with the caller until they are installed (false at the deadline: steady_clock seconds)
    bool viewUpdate(SpaceId space, const Vec3& camera, bool complete,
                    double deadline = std::numeric_limits<double>::infinity());
    // World::onRecordChanged: another version marks the nodes containing the chunk for a rebuild, tombstones are
    // diffed at once
    void recordChanged(const ChunkId& chunk);
    // A stored base of the chunk was set (a client's chunk snapshot): the nodes whose far key changed with it (a
    // retired chunk this build cannot generate, without a received base) are rebuilt (CodeRabbit, S27d round 3)
    void storedBaseChanged(const ChunkId& chunk);
    // World::onTerrainChanged: the re-snap queue of the installed nodes
    void terrainChanged(SpaceId space, const SampleRect& box);
    // S27b: the received summary of a node changed (ClientRegionSync; the indices of the chunks whose state changed):
    // other version runs rebuild the node (the installed one stays until then), tombstones are diffed, the chunks'
    // instances are re-snapped
    void summaryChanged(const RegionId& node, const std::vector<int32_t>& chunks);
    // S27b: the node's inputs are present (a streaming client: the received summary of a level >= 1 node, the Synced
    // chunk of a level-0 node; otherwise always)
    bool inputsReady(const RegionId& node) const;
    // The installed fraction of the desired nodes whose square lies within radius of the camera (1 when the space is
    // not served)
    double readiness(SpaceId space, const Vec3& camera, double radius) const;

    // D0 of the space and V(λ) = D0 * levelRatio^λ
    double fullDistance(SpaceId space) const;
    double visibleDistance(SpaceId space, int level) const;
    // The horizontal distance from a point to a node's square (clipped to the space)
    double nodeDistance(const RegionId& node, const Vec3& p) const;
    // The nodes the selection wants for a camera (the installed state's hysteresis)
    std::vector<RegionId> select(SpaceId space, const Vec3& camera) const;

    // ---- state (tests, tools)
    std::vector<RegionId> installedNodes() const;
    bool installed(const RegionId& node) const { return nodes.count(node) != 0; }
    // The sets of an installed node (level <= 2: one set of the node's region; level >= 3: one per level-2 block with
    // instances; an empty node has none)
    std::vector<InstanceSetHandle> setsOf(const RegionId& node) const;
    // The FarBase of an installed node (null: not installed)
    std::shared_ptr<const FarBase> baseOf(const RegionId& node) const;
    // The desired nodes of the last update
    const std::vector<RegionId>& desiredNodes() const { return desired; }
    int pendingRequests() const { return int(pending.size()); }
    // The resident instance cap (maxResidentInstances clamped to 0.8 of the sink's limit: the rest is the margin of the
    // other static sets and the far nodes' static parts). Every swap stays below it (a refused refinement keeps the
    // coarser node, a refused new area stays empty)
    uint64_t effectiveCap() const;
    // The instances of a node as an install would give them now (the base from the cache, else built synchronously):
    // per set region its instances (the sets of a node in install order)
    std::vector<std::pair<RegionId, std::vector<StaticInstance>>> buildNodeInstances(const RegionId& node);
    // The far key and base of a node at the current versions (the cache, else built synchronously; tests, the hash
    // file's far block)
    std::shared_ptr<const FarBase> farBaseNow(const RegionId& node);

    struct Stats
    {
        std::array<uint32_t, kMaxFarLevels> nodesPerLevel{};
        uint64_t residentInstances = 0, desiredNodes = 0;
        uint64_t updates = 0, requests = 0, builds = 0, memoryHits = 0, diskHits = 0, resultsDropped = 0;
        uint64_t installs = 0, removals = 0, swaps = 0, lateSwaps = 0, rebuilds = 0, capLimited = 0;
        uint64_t tombstonesHidden = 0, instancesRestored = 0, resnapped = 0;
        int maxPending = 0;
        double buildMs = 0;  // the band evaluations of the finished builds (summed over the jobs)
    };
    Stats stats() const;
    // Tests: runs in every pool job of a far build (e.g. waits on a latch)
    std::function<void()> jobHookForTests;
    // The streaming pool's priority of far jobs: after the residency's bases (required -100000 + d, prefetch 50000 +
    // d), the terrain tiles (1 .. ~8000) and the grass masks (100000 + d); lower values run first
    static constexpr int kFarPriority = 2000000;

   private:
    struct Set
    {
        RegionId region;
        InstanceSetHandle handle;
        std::vector<StaticInstance> current;  // what the sink holds
    };
    struct Chunk
    {
        int32_t set    = -1;
        uint32_t first = 0;  // the chunk's first instance in its set
        uint32_t tier = 0, statics = 0;
        std::vector<InstanceKey> applied;  // the tombstones applied (sorted)
    };
    struct Node
    {
        RegionId id;
        std::shared_ptr<const FarBase> base;
        std::vector<VersionRun> runs;
        bool stale = false;
        std::vector<Set> sets;
        std::vector<Chunk> chunks;  // per chunk index of the base
        std::vector<SampleRect> dirty;
        // The next base instance of the dirty area's re-snap (the budget stops inside a node; a new edit restarts)
        uint32_t resnapCursor = 0;
        uint64_t instances    = 0;
    };
    struct Pending
    {
        uint64_t counter = 0;
        std::vector<VersionRun> runs;
        uint64_t key = 0;  // the base's far key (with the received far bases)
        std::shared_ptr<FarBuildRequest> request;
    };
    struct Built
    {
        std::shared_ptr<const FarBase> base;
        std::vector<VersionRun> runs;
    };

    World& w;
    FarContentSettings config;
    RenderSink* sink = nullptr;
    std::shared_ptr<FarCache> disk;
    std::map<RegionId, Node> nodes;
    std::map<RegionId, Pending> pending;
    std::map<RegionId, Built> built;
    std::vector<RegionId> desired;
    bool haveSpace = false;
    SpaceId space  = 0;
    Stats statistics;
    uint64_t requestCounter = 0;
    bool sentParameters = false, reserved = false, loggedCap = false;
    // The desired nodes the last swap refused at the cap, and the resident count of the first refusal (0: none; the
    // selection refines no further while the count is not below it)
    std::set<RegionId> capSkipped;
    uint64_t capRefusedAt = 0;
    Vulkan::FarRenderParameters lastParameters;
    // keptCount per (space, version, slot) at the levels 0..kMaxFarLevels; the slots' meshes per (space, slot, mesh
    // slot); both cleared by dropAll
    std::map<std::tuple<SpaceId, uint16_t, uint32_t>, std::array<uint32_t, kMaxFarLevels + 1>> keptCache;
    std::map<std::tuple<SpaceId, uint32_t, uint16_t>, MeshId> meshCache;
    // S27f: one-entry memos in front of both caches (a chunk's instances come in slot order: most lookups repeat the
    // previous key); reset with the caches
    std::tuple<SpaceId, uint16_t, uint32_t> lastKeptKey{};
    const std::array<uint32_t, kMaxFarLevels + 1>* lastKept = nullptr;
    std::tuple<SpaceId, uint32_t, uint16_t> lastMeshKey{};
    MeshId lastMesh   = 0;
    bool haveLastMesh = false;

    // S27b: a streaming client's node of level >= 1 (its inputs come from the region summary)
    bool remoteNode(const RegionId& id) const;
    // The version runs of a node (false: a remote node without its summary)
    // S27d: the far bases of a remote node's retired chunks (its received summary; null: none)
    std::shared_ptr<const FarRetiredBases> retiredBasesOf(const RegionId& node) const;
    bool runsOf(const RegionId& node, std::vector<VersionRun>& out) const;
    // The summary of a node: the received one of a remote node (null: none), else derived into scratch
    const FarSummary* summaryFor(const RegionId& node, FarSummary& scratch) const;
    // The tombstones of a chunk of the node (counter < keptCount at the node's level), sorted
    std::vector<InstanceKey> tombstonesOf(const Node& n, int32_t chunk) const;
    void sendParameters(SpaceId space);
    void drainPool();
    void removeNode(const RegionId& id);
    void cancelPending(const RegionId& id);
    bool request(const RegionId& node);
    // The parent node's base: installed and current, else from the memory cache (null: none)
    std::shared_ptr<const FarBase> parentBase(const RegionId& node) const;
    // The installed node of the base: the conversion with the overlays of the current state, then the sink calls
    void install(const RegionId& id, const Built& b);
    // The instance of a chunk's base instance with the overlays (tombstone, re-snap)
    StaticInstance convertTier(const Node& n, int32_t chunk, uint32_t baseIndex, const FarSummary& summary,
                               bool tombstoned);
    int importanceLevel(SpaceId space, uint16_t version, uint32_t slot, uint32_t counter);
    // The sets and chunks of a node over its base with the overlays of the current state (inst: per set)
    void convertNode(Node& n, std::vector<std::vector<StaticInstance>>& inst);
    void applyTombstones(Node& n, int32_t chunk);
    void drainResnaps(bool all);
    // The swaps of an update (complete: no budget)
    void swap(bool complete);
    bool allInstalled() const;
    // An installed node still has a dirty re-snap area
    bool resnapsPending() const;
    // A desired node whose installed ancestor's refinement waits for a node inside it without its network inputs
    bool blockedBySibling(const RegionId& node) const;
    bool hasDesiredAncestor(const RegionId& id, const std::set<RegionId>& desiredSet) const;
    bool hasInstalledAncestor(const RegionId& id) const;
    // One update's selection, requests and swaps (complete: no budgets)
    void update(SpaceId space, const Vec3& camera, bool complete);
};

}  // namespace Engine
}  // namespace Saiga
