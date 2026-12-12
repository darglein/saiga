/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The chunk colliders' life cycle (S28 P12, P13): the residency part PartColliders of streaming worlds, the synchronous
// and pooled builds (the request snapshots the chunk's deltas on the main thread; the result applies what changed since
// the request), the drops and resets, the patches of terrain changes on every peer, the readiness.

#include "saiga/engine/physics/internal/JoltIncludes.h"
#ifndef JPH_DOUBLE_PRECISION
#    error "the physics sources need JPH_DOUBLE_PRECISION"
#endif

#include "saiga/engine/content/ChunkContent.h"
#include "saiga/engine/content/GenerationPipeline.h"
#include "saiga/engine/core/Log.h"
#include "saiga/engine/core/StreamingPool.h"
#include "saiga/engine/physics/internal/Convert.h"
#include "saiga/engine/physics/internal/PhysicsWorldImpl.h"
#include "saiga/engine/physics/internal/TerrainCollider.h"
#include "saiga/engine/streaming/ChunkResidency.h"
#include "saiga/engine/terrain/TerrainEditStore.h"
#include "saiga/engine/terrain/TerrainSystem.h"
#include "saiga/engine/world/World.h"

#include <algorithm>
#include <cmath>

namespace Saiga
{
namespace Engine
{
using namespace PhysicsDetail;

namespace
{
SampleRect unite(const SampleRect& a, const SampleRect& b)
{
    if (a.empty()) return b;
    if (b.empty()) return a;
    SampleRect r;
    r.i0 = std::min(a.i0, b.i0);
    r.k0 = std::min(a.k0, b.k0);
    r.i1 = std::max(a.i1, b.i1);
    r.k1 = std::max(a.k1, b.k1);
    return r;
}

// The build of a chunk from its base and a delta snapshot (pool or main thread)
void buildTerrainPart(const ChunkBase* base, const TerrainEditStore::FrozenTerrain& deltas, const PhysicsConfig& config,
                      double margin, ChunkBuild& out)
{
    out.terrain = true;
    ChunkHeights h;
    if (!base || !chunkHeights(*base, deltas, h))
    {
        out.error = "no base heights";
        return;
    }
    out.heightField = buildHeightField(h, config, margin, out.error);
    out.ref         = h.ref;
    out.samples     = h.samples;
    out.spacing     = h.spacing;
}
}  // namespace

bool PhysicsWorld::Impl::wantsColliders(const ChunkId& chunk)
{
    // A streaming world with terrainColliders off builds no chunk colliders: nothing to wait for (else every body
    // would be held forever, review round 3)
    if (w.streaming() && !cfg.terrainColliders) return false;
    return spaceHasTerrainColliders(chunk.space) || spaceHasCells(chunk.space);
}

bool PhysicsWorld::Impl::chunkReady(const ChunkId& chunk)
{
    if (!wantsColliders(chunk)) return true;
    auto it = chunkColliders.find(chunk);
    return it != chunkColliders.end() && !it->second.incomplete;
}

void PhysicsWorld::Impl::chunksAround(SpaceId s, double x, double z, double r, std::vector<ChunkId>& out) const
{
    out.clear();
    if (s >= w.spaceCount() || !std::isfinite(x) || !std::isfinite(z)) return;
    const int64_t n = w.spaceTemplate(s).sizeChunks;
    auto range      = [&](double v, int64_t& lo, int64_t& hi)
    {
        // Clamped in double before the conversion (CodeRabbit: a far endpoint overflowed int64_t)
        const double top = double(n);
        lo               = int64_t(std::clamp(std::floor((v - r) / chunkSize), -1.0, top));
        hi               = int64_t(std::clamp(std::floor((v + r) / chunkSize), -1.0, top));
        lo               = std::max<int64_t>(0, lo);
        hi               = std::min<int64_t>(n - 1, hi);
    };
    int64_t x0, x1, z0, z1;
    range(x, x0, x1);
    range(z, z0, z1);
    for (int64_t cx = x0; cx <= x1; ++cx)
        for (int64_t cz = z0; cz <= z1; ++cz)
        {
            ChunkId c;
            c.space = s;
            c.x     = int32_t(cx);
            c.z     = int32_t(cz);
            out.push_back(c);
        }
}

bool PhysicsWorld::Impl::currentHeights(const ChunkId& chunk, ChunkHeights& out) const
{
    std::shared_ptr<const ChunkBase> base = w.generation().chunkBase(chunk);
    if (!base) return false;
    TerrainEditStore::FrozenTerrain deltas;
    w.terrainEdits().freeze(chunk, deltas);
    return chunkHeights(*base, deltas, out);
}

void PhysicsWorld::Impl::buildChunkNow(const ChunkId& chunk)
{
    // A pending request is superseded (its late result is discarded by the token)
    pendingChunks.erase(chunk);
    if (chunkColliders.count(chunk) || !wantsColliders(chunk)) return;
    ChunkBuild b;
    if (w.spaceHasTerrain(chunk.space))
    {
        std::shared_ptr<const ChunkBase> base = w.generation().chunkBase(chunk);
        TerrainEditStore::FrozenTerrain deltas;
        w.terrainEdits().freeze(chunk, deltas);
        buildTerrainPart(base.get(), deltas, cfg, w.spaceTemplate(chunk.space).terrainEditMargin, b);
    }
    if (spaceHasCells(chunk.space))
    {
        CellInputs in;
        prepareCells(chunk, in);
        std::shared_ptr<const ChunkPlacement> placement;
        if (!in.slots.empty()) placement = placementNow(chunk, in.version);
        const SpaceId s = chunk.space;
        buildCells(in, placement.get(), [&](int64_t i, int64_t k) { return w.terrainSample(s, i, k); }, {}, b.cells);
        b.placementVersion = in.version;
        b.tombstones       = in.tombstones;
    }
    applyChunkBuild(chunk, std::move(b));
}

void PhysicsWorld::Impl::requestChunk(const ChunkId& chunk, int priority, std::function<void()> done)
{
    if (chunkColliders.count(chunk) || !wantsColliders(chunk))
    {
        if (done) done();
        return;
    }
    const uint64_t token       = nextToken++;
    PendingChunk& p            = pendingChunks[chunk];
    p                          = PendingChunk();
    p.token                    = token;
    const bool terrain         = w.spaceHasTerrain(chunk.space);
    const ContentSource source = w.generation().contentSource(chunk.space);
    TerrainEditStore::FrozenTerrain deltas;
    if (terrain) w.terrainEdits().freeze(chunk, deltas);
    const PhysicsConfig config = cfg;
    const double margin        = w.spaceTemplate(chunk.space).terrainEditMargin;
    auto result                = std::make_shared<ChunkBuild>();
    // The cells' inputs (asset shapes, slots, tombstones, the static list) on the main thread
    const bool cells = spaceHasCells(chunk.space);
    auto inputs      = std::make_shared<CellInputs>();
    if (cells) prepareCells(chunk, *inputs);
    // Streaming worlds: the residency's delivered base and placement (the part is requested after them: afterCore), so
    // the job generates nothing; the collision sets generate through the cache
    std::shared_ptr<const ChunkBase> heldBase;
    std::shared_ptr<const ChunkPlacement> heldPlacement;
    if (w.streaming())
    {
        heldBase = w.residency().heldBase(chunk);
        if (cells && !inputs->slots.empty()) heldPlacement = w.residency().heldPlacement(chunk, inputs->version);
    }
    StreamingPool::Job job = [source, chunk, deltas, config, margin, terrain, cells, inputs, heldBase, heldPlacement,
                              result](const std::atomic<bool>&)
    {
        std::shared_ptr<const ChunkBase> base;
        ChunkHeights heights;
        if (terrain)
        {
            base = heldBase ? heldBase : source.baseInJob(chunk);
            buildTerrainPart(base.get(), deltas, config, margin, *result);
            if (base) chunkHeights(*base, deltas, heights);
        }
        if (!cells) return;
        std::shared_ptr<const ChunkPlacement> placement = heldPlacement;
        if (!placement && !inputs->slots.empty()) placement = source.placementInJob(chunk, inputs->version);
        // The re-snapped instances on the snapshot's surface (the chunk's closed sample range)
        const int64_t S  = int64_t(heights.samples) - 1;
        const int64_t i0 = int64_t(chunk.x) * S, k0 = int64_t(chunk.z) * S;
        auto sample = [&](int64_t i, int64_t k)
        {
            const int64_t x = std::min(std::max<int64_t>(i - i0, 0), S), z = std::min(std::max<int64_t>(k - k0, 0), S);
            return heights.heights[size_t(z * heights.samples + x)];
        };
        std::function<int32_t(int64_t, int64_t)> fn;
        if (heights.samples > 1) fn = sample;
        buildCells(*inputs, placement.get(), fn, {}, result->cells);
        result->placementVersion = inputs->version;
        result->tombstones       = inputs->tombstones;
    };
    std::shared_ptr<bool> live           = alive;
    Impl* self                           = this;
    StreamingPool::Completion completion = [live, self, chunk, token, result, done](bool)
    {
        if (*live)
        {
            auto it = self->pendingChunks.find(chunk);
            if (it != self->pendingChunks.end() && it->second.token == token)
            {
                const PendingChunk pending = it->second;
                self->pendingChunks.erase(it);
                self->applyChunkBuild(chunk, std::move(*result));
                // What changed since the request (P12): the terrain patched (or rebuilt), the cells re-snapped or
                // rebuilt
                auto built = self->chunkColliders.find(chunk);
                if (built != self->chunkColliders.end())
                {
                    if (!pending.box.empty())
                    {
                        self->patchTerrain(chunk, built->second, pending.box);
                        self->reSnapCells(chunk, built->second, pending.box);
                    }
                    if (pending.recordChanged) self->recordChanged(chunk);
                    // S30 (Q12): pieces changed while the build ran (its inputs were copied at the request)
                    if (pending.piecesChanged)
                    {
                        auto again = self->chunkColliders.find(chunk);
                        if (again != self->chunkColliders.end() && again->second.incomplete)
                        {
                            self->dropChunk(chunk);
                            self->buildChunkNow(chunk);
                        }
                        else if (again != self->chunkColliders.end())
                            self->rebuildCells(chunk, again->second, {});
                        // The pieces' reach into the neighbours, as a change after the build (PR review)
                        self->wakePieceReach(chunk);
                    }
                }
            }
        }
        if (done) done();
    };
    // A prefetch chunk's request (50000 + d) is not re-prioritized when the chunk becomes required (the residency only
    // resubmits its own jobs), and at prefetch priority it waited behind the visual tiles: the flight crossing stalled
    // (S28a). Every collider job runs at the required class by distance (-100000 + d): before the visual tiles, nearer
    // first; a required core job still goes before a farther prefetch collider
    const int colliderPriority = priority >= 50000 ? -100000 + (priority - 50000) : priority;
    w.terrain().streamingPool().submit(std::move(job), colliderPriority, std::move(completion));
}

void PhysicsWorld::Impl::applyChunkBuild(const ChunkId& chunk, ChunkBuild&& b)
{
    if (chunkColliders.count(chunk)) return;
    SpaceSystem& sys = ensureSpace(chunk.space);
    ChunkColliders c;
    if (b.terrain)
    {
        if (!b.heightField)
            SAIGA_LOG("physics", "the terrain collider of chunk (%d, %d, %d) could not be built: %s", int(chunk.space),
                      chunk.x, chunk.z, b.error.c_str());
        else
        {
            ColliderKey key;
            key.kind      = HitKind::Terrain;
            key.space     = chunk.space;
            key.x         = chunk.x;
            key.z         = chunk.z;
            c.terrain     = addStaticCollider(sys, b.heightField.GetPtr(), heightFieldPosition(chunk, b.ref),
                                              JPH::Quat::sIdentity(), key);
            c.heightField = b.heightField;
            c.ref         = b.ref;
            c.samples     = b.samples;
            c.spacing     = b.spacing;
            statistics.terrainColliders++;
            // The bodies over the chunk wake (a held body resumes on it)
            if (!c.terrain.IsInvalid())
            {
                const double x = double(chunk.x) * chunkSize, z = double(chunk.z) * chunkSize;
                sys.system->GetBodyInterfaceNoLock().ActivateBodiesInAABox(
                    JPH::AABox(JPH::Vec3(float(x), -1e6f, float(z)),
                               JPH::Vec3(float(x + chunkSize), 1e6f, float(z + chunkSize))),
                    {}, {});
            }
        }
    }
    c.placementVersion       = b.placementVersion;
    c.tombstones             = std::move(b.tombstones);
    c.incomplete             = b.terrain && b.heightField && c.terrain.IsInvalid();
    ChunkColliders& stored   = chunkColliders[chunk];
    stored                   = std::move(c);
    const size_t cellsWanted = b.cells.size();
    if (!addCells(chunk, stored, std::move(b.cells))) stored.incomplete = true;
    if (stored.cells.size() < cellsWanted) stored.incomplete = true;
    if (stored.incomplete) incompleteChunks.insert(chunk);
}

void PhysicsWorld::Impl::retryIncomplete()
{
    if (!capacityFreed) return;
    capacityFreed = false;
    if (incompleteChunks.empty()) return;
    const std::vector<ChunkId> chunks(incompleteChunks.begin(), incompleteChunks.end());
    for (const ChunkId& c : chunks)
    {
        incompleteChunks.erase(c);
        auto it = chunkColliders.find(c);
        if (it == chunkColliders.end() || !it->second.incomplete) continue;
        // The retry's own teardown frees the bodies it then needs again: it does not count as freed capacity
        // (CodeRabbit: an over-capacity chunk was rebuilt every step)
        dropChunk(c);
        capacityFreed = false;
        buildChunkNow(c);
        // A retried chunk may now hold pieces overhanging its neighbours (PR review)
        wakePieceReach(c);
    }
    capacityFreed = false;
}

void PhysicsWorld::Impl::dropChunk(const ChunkId& chunk)
{
    pendingChunks.erase(chunk);
    incompleteChunks.erase(chunk);
    auto it = chunkColliders.find(chunk);
    if (it == chunkColliders.end()) return;
    if (SpaceSystem* sys = space(chunk.space))
    {
        if (!it->second.terrain.IsInvalid())
        {
            removeStaticCollider(*sys, it->second.terrain);
            statistics.terrainColliders--;
        }
    }
    removeCells(chunk, it->second, {});
    chunkColliders.erase(it);
}

void PhysicsWorld::Impl::resetColliders()
{
    std::vector<ChunkId> chunks;
    for (const auto& kv : chunkColliders) chunks.push_back(kv.first);
    for (const ChunkId& c : chunks) dropChunk(c);
    pendingChunks.clear();
    incompleteChunks.clear();
    setChunks.clear();
    touching.clear();
    subToPair.clear();
    lastContacts.clear();
    lastContactsStep = ~uint64_t(0);
    // The plans may change (replaceGeneration, a load): the spaces' flags are evaluated again at the next step start
    // (or the next serial use), after the path installed the new plans
    spaceFlagsDirty = true;
    statistics.resets++;
}

void PhysicsWorld::Impl::terrainChanged(SpaceId s, const SampleRect& box)
{
    if (box.empty() || (chunkColliders.empty() && pendingChunks.empty())) return;
    if (s >= w.spaceCount() || !w.spaceHasTerrain(s)) return;
    const TerrainEditStore& edits = w.terrainEdits();
    if (s >= edits.spaceCount()) return;
    const int64_t S = edits.chunkSamples(s), n = edits.sizeChunks(s);
    // The chunks whose closed range [x S, x S + S] intersects the box (a corner edit: four)
    const int64_t x0 = std::max<int64_t>(0, (box.i0 + S - 1) / S - 1), x1 = std::min<int64_t>(n - 1, box.i1 / S);
    const int64_t z0 = std::max<int64_t>(0, (box.k0 + S - 1) / S - 1), z1 = std::min<int64_t>(n - 1, box.k1 / S);
    for (int64_t x = x0; x <= x1; ++x)
        for (int64_t z = z0; z <= z1; ++z)
        {
            ChunkId c;
            c.space = s;
            c.x     = int32_t(x);
            c.z     = int32_t(z);
            if (int64_t(c.x) * S > box.i1 || int64_t(c.x) * S + S < box.i0 || int64_t(c.z) * S > box.k1 ||
                int64_t(c.z) * S + S < box.k0)
                continue;
            auto built = chunkColliders.find(c);
            if (built != chunkColliders.end())
            {
                patchTerrain(c, built->second, box);
                // P13: the re-snapped tier-1 instances in the box (grown by one sample) move with the surface
                reSnapCells(c, built->second, box);
            }
            else
            {
                auto pending = pendingChunks.find(c);
                if (pending != pendingChunks.end()) pending->second.box = unite(pending->second.box, box);
            }
        }
}

void PhysicsWorld::Impl::attachResidency()
{
    // The spaces' flags and the held check's anyTerrain with the collision assets known now
    refreshSpaceFlags();
    if (!w.streaming() || !cfg.terrainColliders) return;
    ResidencyPartInfo part;
    part.bit     = PartColliders;
    part.wanted  = [this](const ChunkId& c) { return wantsColliders(c); };
    part.build   = [this](const ChunkId& c) { buildChunkNow(c); };
    part.request = [this](const ChunkId& c, int priority, std::function<void()> done)
    { requestChunk(c, priority, std::move(done)); };
    part.drop = [this](const ChunkId& c) { dropChunk(c); };
    // Built from the delivered base and placement (no second generation on the pool)
    part.afterCore = true;
    // resetColliders runs before every dropAll (load, replaceGeneration, Resync): nothing left to reset here
    part.reset = []() {};
    w.residency().addPart(std::move(part));
}

// ---- PhysicsWorld (engine-internal)
// ----------------------------------------------------------------------------------

void PhysicsWorld::terrainChanged(SpaceId space, const SampleRect& box)
{
    // S29a: the characters over the edited samples check their feet against the new surface before their next update
    // (review: every character of the space was lifted onto the surface by any edit, e.g. out of a site asset below it)
    const TerrainEditStore& edits = impl->w.terrainEdits();
    if (!box.empty() && space < edits.spaceCount() && edits.chunkSamples(space) > 0)
    {
        const double m = chunkSize / double(edits.chunkSamples(space));
        for (auto& [index, c] : impl->characters)
        {
            if (c.space != space) continue;
            const double x = c.lastPos.x(), z = c.lastPos.z();
            if (x + c.radius >= double(box.i0) * m && x - c.radius <= double(box.i1) * m &&
                z + c.radius >= double(box.k0) * m && z - c.radius <= double(box.k1) * m)
            {
                c.edits.push_back(Vec4(double(box.i0) * m, double(box.k0) * m, double(box.i1) * m, double(box.k1) * m));
                c.terrainCheck = true;
            }
        }
    }
    impl->terrainChanged(space, box);
}

void PhysicsWorld::resetColliders()
{
    impl->resetColliders();
}

void PhysicsWorld::dropAllBodies()
{
    std::vector<uint32_t> indices;
    for (const auto& kv : impl->bodies) indices.push_back(kv.first);
    for (uint32_t i : indices) impl->removeBody(i);
    // S29a (C11): the characters too (recreated from the loaded components in the next phase 5)
    indices.clear();
    for (const auto& kv : impl->characters) indices.push_back(kv.first);
    for (uint32_t i : indices) impl->removeCharacter(i);
    impl->characterOverflow.clear();
    impl->pushQueue.clear();
    // S29b: the proxies (recreated in the next phase 5)
    indices.clear();
    for (const auto& kv : impl->proxies) indices.push_back(kv.first);
    for (uint32_t i : indices) impl->removeProxy(i);
    impl->marked.clear();
    impl->markedSet.clear();
}

void PhysicsWorld::attachResidency()
{
    impl->attachResidency();
}

bool PhysicsWorld::colliderBuilt(const ChunkId& chunk) const
{
    return impl->chunkColliders.count(chunk) != 0;
}

bool PhysicsWorld::colliderPending(const ChunkId& chunk) const
{
    return impl->pendingChunks.count(chunk) != 0;
}

bool PhysicsWorld::collisionReady(SpaceId space, double x, double z) const
{
    impl->w.checkResourceAccess(SystemResource::Physics, false, "physics().collisionReady");
    if (space >= impl->w.spaceCount()) return false;
    return impl->chunkReady(impl->w.chunkAt(space, x, z));
}

}  // namespace Engine
}  // namespace Saiga
