/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The compound cells of chunks (S28 P14): the build from the placement and the static list (pool or main thread), the
// cells' bodies, their rebuilds after tombstones, placement version changes (onRecordChanged) and re-snaps of terrain
// edits (P13).

#include "saiga/engine/physics/internal/JoltIncludes.h"
#ifndef JPH_DOUBLE_PRECISION
#    error "the physics sources need JPH_DOUBLE_PRECISION"
#endif

#include "saiga/engine/content/ChunkContent.h"
#include "saiga/engine/content/ContentConvert.h"
#include "saiga/engine/content/GenerationPipeline.h"
#include "saiga/engine/content/GeneratorList.h"
#include "saiga/engine/content/Tombstones.h"
#include "saiga/engine/physics/CollisionAssets.h"
#include "saiga/engine/physics/internal/ColliderCells.h"
#include "saiga/engine/physics/internal/Convert.h"
#include "saiga/engine/physics/internal/PhysicsWorldImpl.h"
#include "saiga/engine/pieces/PieceStore.h"
#include "saiga/engine/pieces/PieceTypeList.h"
#include "saiga/engine/streaming/ChunkResidency.h"
#include "saiga/engine/world/World.h"

#include <algorithm>
#include <cmath>
#include <map>

namespace Saiga
{
namespace Engine
{
namespace PhysicsDetail
{
namespace
{
struct Member
{
    JPH::RefConst<JPH::Shape> shape;
    JPH::Vec3 position;
    JPH::Quat rotation;
    float scale   = 1;
    uint32_t user = 0;  // S30: 1 + the piece index in the cell, 0 for tier 1 and static parts
};

JPH::RefConst<JPH::Shape> makeCompound(const std::vector<Member>& members, bool mutableCells)
{
    auto add = [&](JPH::CompoundShapeSettings& s)
    {
        for (const Member& m : members)
        {
            JPH::RefConst<JPH::Shape> child = m.shape;
            if (m.scale != 1) child = new JPH::ScaledShape(child, JPH::Vec3::sReplicate(m.scale));
            s.AddShape(m.position, m.rotation, child, m.user);
        }
    };
    JPH::ShapeSettings::ShapeResult r;
    if (mutableCells)
    {
        JPH::MutableCompoundShapeSettings s;
        add(s);
        r = s.Create();
    }
    else
    {
        JPH::StaticCompoundShapeSettings s;
        add(s);
        r = s.Create();
    }
    return r.HasError() ? nullptr : r.Get();
}
}  // namespace

void buildCells(const CellInputs& in, const ChunkPlacement* placement,
                const std::function<int32_t(int64_t, int64_t)>& sample, const std::vector<uint32_t>& only,
                std::vector<CellBuild>& out)
{
    out.clear();
    const int K = in.cellsPerSide;
    // The cell corner in 1/256 m of the chunk: exact for a power-of-two cell count
    auto cornerX256 = [&](uint32_t index) { return double(index % uint32_t(K)) * 65536.0 / double(K); };
    auto cornerZ256 = [&](uint32_t index) { return double(index / uint32_t(K)) * 65536.0 / double(K); };
    auto cellAt     = [&](double x256, double z256) { return cellOf(K, x256, z256); };
    auto wanted = [&](uint32_t index) { return only.empty() || std::binary_search(only.begin(), only.end(), index); };
    std::map<uint32_t, std::vector<Member>> members;
    std::map<uint32_t, CellBuild> builds;
    if (placement)
    {
        for (const TierOneInstance& t : placement->instances)
        {
            if (t.key.generatorSlot >= in.slots.size()) continue;
            const SlotShapes& slot = in.slots[t.key.generatorSlot];
            if (slot.cosmetic || t.meshSlot >= slot.meshes.size() || !slot.meshes[t.meshSlot]) continue;
            if (std::binary_search(in.tombstones.begin(), in.tombstones.end(), t.key)) continue;
            const uint32_t cell = cellAt(double(t.x), double(t.z));
            if (!wanted(cell)) continue;
            const bool reSnap = slot.reSnap && in.terrain && sample;
            const int32_t y   = reSnap ? tierOneSurface(in.chunk, in.spacing, t.x, t.z, sample) : t.y;
            Member m;
            m.shape    = slot.meshes[t.meshSlot];
            m.position = JPH::Vec3(float((double(t.x) - cornerX256(cell)) / 256.0), float(double(y) * kHeightUnit),
                                   float((double(t.z) - cornerZ256(cell)) / 256.0));
            m.rotation = t.yaw == 0 ? JPH::Quat::sIdentity() : toQ(contentRotation(t.yaw));
            m.scale    = float(contentScale(t.scale));
            members[cell].push_back(m);
            CellBuild& b = builds[cell];
            b.keys.push_back(t.key);
            b.hasReSnap = b.hasReSnap || reSnap;
        }
    }
    const int64_t originX256 = int64_t(in.chunk.x) * 65536, originZ256 = int64_t(in.chunk.z) * 65536;
    for (const CellInputs::Static& s : in.statics)
    {
        const double lx = double(s.x - originX256), lz = double(s.z - originZ256);
        const uint32_t cell = cellAt(lx, lz);
        if (!wanted(cell)) continue;
        Member m;
        m.shape    = s.shape;
        m.position = JPH::Vec3(float((lx - cornerX256(cell)) / 256.0), float(double(s.y) * kHeightUnit),
                               float((lz - cornerZ256(cell)) / 256.0));
        m.rotation = s.yaw == 0 ? JPH::Quat::sIdentity() : toQ(contentRotation(s.yaw));
        members[cell].push_back(m);
        builds[cell];
    }
    // S30 (Q12): the pieces after tier 1 and the statics (stamped, then placed), binned by the cell of their position
    for (const CellInputs::Piece& p : in.pieces)
    {
        const double lx = p.position.x() * 256.0, lz = p.position.z() * 256.0;
        const uint32_t cell = cellAt(lx, lz);
        if (!wanted(cell)) continue;
        CellBuild& b = builds[cell];
        Member m;
        m.shape    = p.shape;
        m.position = JPH::Vec3(float((lx - cornerX256(cell)) / 256.0), float(p.position.y()),
                               float((lz - cornerZ256(cell)) / 256.0));
        m.rotation = toQ(p.rotation);
        b.pieceKeys.push_back(p.key);
        m.user = uint32_t(b.pieceKeys.size());
        members[cell].push_back(m);
    }
    for (auto& [cell, list] : members)
    {
        CellBuild b = std::move(builds[cell]);
        b.index     = cell;
        b.members   = uint32_t(list.size());
        b.shape     = makeCompound(list, in.mutableCells);
        std::sort(b.keys.begin(), b.keys.end());
        if (b.shape) out.push_back(std::move(b));
    }
}

}  // namespace PhysicsDetail

using namespace PhysicsDetail;

void PhysicsWorld::Impl::refreshSpaceFlags()
{
    const CollisionAssetList& assets = w.collisionAssets();
    spaceFlags.assign(w.spaceCount(), 0);
    anyTerrain = false;
    for (size_t i = 0; i < w.spaceCount(); ++i)
    {
        const SpaceId s = SpaceId(i);
        bool cells      = false;
        if (!assets.assets().empty())
        {
            const SpaceGeneration& g = w.generation().space(s);
            if (const GeneratorList::Entry* e = w.generators().find(g.generatorId))
                for (const GeneratorSlot& slot : e->slots)
                    if (!(slot.flags & Cosmetic))
                        for (const std::string& m : slot.meshes) cells = cells || assets.find(m) != nullptr;
            for (const auto& prefab : g.prefabs)
                if (prefab)
                    for (const PrefabStatic& st : prefab->statics) cells = cells || assets.find(st.mesh) != nullptr;
        }
        // S30 (Q12): piece colliders can be anywhere (placed at run time): every space has cells
        if (w.pieceTypes().anyCollider()) cells = true;
        spaceFlags[i] = uint8_t((w.spaceHasTerrain(s) ? 1 : 0) | (cells ? 2 : 0));
        if (spaceFlags[i]) anyTerrain = true;
    }
    spaceFlagsDirty = false;
}

bool PhysicsWorld::Impl::spaceHasCells(SpaceId s)
{
    if (spaceFlagsDirty) refreshSpaceFlags();
    return s < spaceFlags.size() && (spaceFlags[s] & 2) != 0;
}

bool PhysicsWorld::Impl::spaceHasTerrainColliders(SpaceId s)
{
    if (spaceFlagsDirty) refreshSpaceFlags();
    return s < spaceFlags.size() && (spaceFlags[s] & 1) != 0;
}

void PhysicsWorld::Impl::prepareCells(const ChunkId& chunk, CellInputs& in)
{
    in                               = CellInputs();
    in.chunk                         = chunk;
    in.cellsPerSide                  = cfg.cellsPerChunkSide;
    in.mutableCells                  = cfg.mutableCells;
    const SpaceGeneration& g         = w.generation().space(chunk.space);
    in.spacing                       = g.settings.baseSpacing;
    in.terrain                       = g.hasTerrain;
    const CollisionAssetList& assets = w.collisionAssets();
    if (const GeneratorList::Entry* e = w.generators().find(g.generatorId))
    {
        bool anySlot = false;
        for (const GeneratorSlot& slot : e->slots)
        {
            SlotShapes s;
            s.cosmetic = (slot.flags & Cosmetic) != 0;
            s.reSnap   = (slot.flags & ReSnapOnEdit) != 0;
            for (const std::string& m : slot.meshes)
            {
                const int index = assets.index(m);
                s.meshes.push_back(index >= 0 && !s.cosmetic ? JPH::RefConst<JPH::Shape>(assetShape(index)) : nullptr);
                anySlot = anySlot || s.meshes.back() != nullptr;
            }
            in.slots.push_back(std::move(s));
        }
        if (!anySlot) in.slots.clear();
    }
    const ChunkRecord record               = w.effectiveRecord(chunk);
    in.version                             = record.placementVersion;
    in.tombstones                          = record.tombstones;
    const std::vector<StaticPart>& statics = w.generation().staticList(chunk);
    for (size_t i = 0; i < statics.size(); ++i)
    {
        const int index = assets.index(statics[i].mesh);
        if (index < 0) continue;
        CellInputs::Static s;
        s.shape = assetShape(index);
        if (!s.shape) continue;
        s.x    = statics[i].x;
        s.z    = statics[i].z;
        s.y    = statics[i].y;
        s.yaw  = statics[i].yaw;
        s.part = uint32_t(i);
        in.statics.push_back(s);
    }
    // S30 (Q12): the chunk's pieces with a collider (copied here: pool jobs never read the World)
    if (w.pieceTypes().anyCollider())
    {
        const Vec3 origin = chunkOrigin(chunk);
        w.forEachPiece(chunk,
                       [&](const PieceView& v)
                       {
                           const PieceTypeList::Entry* t = w.pieceTypes().find(v.type);
                           if (!t || t->info.collider.empty()) return;
                           const int index = assets.index(t->info.collider);
                           if (index < 0) return;
                           CellInputs::Piece p;
                           p.shape = assetShape(index);
                           if (!p.shape) return;
                           p.position = v.position - origin;
                           p.rotation = v.rotation;
                           p.key      = v.key;
                           in.pieces.push_back(p);
                       });
    }
}

std::shared_ptr<const ChunkPlacement> PhysicsWorld::Impl::placementNow(const ChunkId& chunk, uint16_t version) const
{
    std::shared_ptr<const ChunkPlacement> p = w.residency().heldPlacement(chunk, version);
    if (!p) p = w.generation().chunkPlacement(chunk, version);
    return p;
}

bool PhysicsWorld::Impl::addCells(const ChunkId& chunk, ChunkColliders& c, std::vector<CellBuild>&& cells)
{
    bool ok = true;
    if (cells.empty()) return true;
    SpaceSystem& sys = ensureSpace(chunk.space);
    for (CellBuild& b : cells)
    {
        ColliderKey key;
        key.kind  = HitKind::Cell;
        key.space = chunk.space;
        key.x     = chunk.x;
        key.z     = chunk.z;
        key.cell  = b.index;
        ChunkColliders::Cell cell;
        cell.index     = b.index;
        cell.keys      = std::move(b.keys);
        cell.hasReSnap = b.hasReSnap;
        cell.members   = b.members;
        cell.pieceKeys = std::move(b.pieceKeys);
        cell.body      = addStaticCollider(sys, b.shape.GetPtr(), cellPosition(chunk, cfg.cellsPerChunkSide, b.index),
                                           JPH::Quat::sIdentity(), key);
        if (cell.body.IsInvalid())
        {
            ok = false;
            continue;
        }
        statistics.cells++;
        // Keep the cells sorted by index
        auto at = std::lower_bound(c.cells.begin(), c.cells.end(), cell.index,
                                   [](const ChunkColliders::Cell& x, uint32_t i) { return x.index < i; });
        c.cells.insert(at, std::move(cell));
    }
    return ok;
}

void PhysicsWorld::Impl::removeCells(const ChunkId& chunk, ChunkColliders& c, const std::vector<uint32_t>& only)
{
    SpaceSystem* sys = space(chunk.space);
    for (auto it = c.cells.begin(); it != c.cells.end();)
    {
        if (!only.empty() && !std::binary_search(only.begin(), only.end(), it->index))
        {
            ++it;
            continue;
        }
        if (sys && !it->body.IsInvalid())
        {
            removeStaticCollider(*sys, it->body);
            statistics.cells--;
        }
        it = c.cells.erase(it);
    }
}

void PhysicsWorld::Impl::rebuildCells(const ChunkId& chunk, ChunkColliders& c, const std::vector<uint32_t>& only)
{
    CellInputs in;
    prepareCells(chunk, in);
    std::shared_ptr<const ChunkPlacement> placement;
    if (!in.slots.empty()) placement = placementNow(chunk, in.version);
    std::vector<CellBuild> cells;
    const SpaceId s = chunk.space;
    buildCells(in, placement.get(), [&](int64_t i, int64_t k) { return w.terrainSample(s, i, k); }, only, cells);
    // The bodies over the rebuilt cells wake (their touching sets start empty, P9)
    removeCells(chunk, c, only);
    if (SpaceSystem* sys = space(chunk.space))
    {
        const double x = double(chunk.x) * chunkSize, z = double(chunk.z) * chunkSize;
        sys->system->GetBodyInterfaceNoLock().ActivateBodiesInAABox(
            JPH::AABox(JPH::Vec3(float(x), -1e6f, float(z)),
                       JPH::Vec3(float(x + chunkSize), 1e6f, float(z + chunkSize))),
            {}, {});
    }
    c.placementVersion = in.version;
    c.tombstones       = in.tombstones;
    statistics.cellRebuilds += only.empty() ? 1 : only.size();
    w.piecesForUpdate().stats.cellRebuilds += only.empty() ? 1 : only.size();
    // A cell whose body could not be created (the body limit): the chunk is incomplete and retried as a failed build
    // (PR review: a piece placed into a new cell at the limit had no collider and the chunk stayed ready)
    if (!addCells(chunk, c, std::move(cells)))
    {
        c.incomplete = true;
        incompleteChunks.insert(chunk);
    }
}

void PhysicsWorld::Impl::recordChanged(const ChunkId& chunk)
{
    auto pending = pendingChunks.find(chunk);
    if (pending != pendingChunks.end()) pending->second.recordChanged = true;
    auto built = chunkColliders.find(chunk);
    if (built == chunkColliders.end() || !spaceHasCells(chunk.space)) return;
    // An incomplete build (a body could not be created) is built again against the changed record: its readiness is
    // recomputed (CodeRabbit: a tombstone of the failed cell's only instance left the chunk incomplete for ever)
    if (built->second.incomplete)
    {
        dropChunk(chunk);
        buildChunkNow(chunk);
        return;
    }
    ChunkColliders& c        = built->second;
    const ChunkRecord record = w.effectiveRecord(chunk);
    if (record.placementVersion != c.placementVersion)
    {
        rebuildCells(chunk, c, {});
        return;
    }
    // The tombstones added or removed since the build: the cells that hold (or held) those instances
    std::vector<InstanceKey> diff;
    std::set_symmetric_difference(record.tombstones.begin(), record.tombstones.end(), c.tombstones.begin(),
                                  c.tombstones.end(), std::back_inserter(diff));
    if (diff.empty()) return;
    std::shared_ptr<const ChunkPlacement> placement = placementNow(chunk, record.placementVersion);
    std::vector<uint32_t> cells;
    const int K = cfg.cellsPerChunkSide;
    for (const InstanceKey& k : diff)
        for (const TierOneInstance& t : placement->instances)
            if (t.key == k)
            {
                cells.push_back(cellOf(K, double(t.x), double(t.z)));
            }
    std::sort(cells.begin(), cells.end());
    cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
    if (cells.empty())
    {
        c.tombstones = record.tombstones;
        return;
    }
    rebuildCells(chunk, c, cells);
}

void PhysicsWorld::Impl::piecesChanged(const ChunkId& chunk, PieceChange kind, const Vec3& position)
{
    // A pending build was prepared before the change: rebuilt after it applies (Q12)
    auto pending = pendingChunks.find(chunk);
    if (pending != pendingChunks.end()) pending->second.piecesChanged = true;
    auto built = chunkColliders.find(chunk);
    if (built == chunkColliders.end() || !spaceHasCells(chunk.space)) return;
    if (built->second.incomplete)
    {
        dropChunk(chunk);
        buildChunkNow(chunk);
        wakePieceReach(chunk);
        return;
    }
    if (kind == PieceChange::Replaced)
        rebuildCells(chunk, built->second, {});
    else
    {
        const Vec3 local = position - chunkOrigin(chunk);
        rebuildCells(chunk, built->second, {cellOf(cfg.cellsPerChunkSide, local.x() * 256.0, local.z() * 256.0)});
    }
    wakePieceReach(chunk);
}

void PhysicsWorld::Impl::wakePieceReach(const ChunkId& chunk)
{
    // A piece reaches up to kMaxPieceRadius into a neighbouring chunk: the bodies there wake too (rebuildCells wakes
    // only the chunk's own box)
    if (SpaceSystem* sys = space(chunk.space))
    {
        const double x    = double(chunk.x) * chunkSize - kMaxPieceRadius,
                     z    = double(chunk.z) * chunkSize - kMaxPieceRadius;
        const double size = chunkSize + 2 * kMaxPieceRadius;
        sys->system->GetBodyInterfaceNoLock().ActivateBodiesInAABox(
            JPH::AABox(JPH::Vec3(float(x), -1e6f, float(z)), JPH::Vec3(float(x + size), 1e6f, float(z + size))), {},
            {});
    }
}

void PhysicsWorld::Impl::reSnapCells(const ChunkId& chunk, ChunkColliders& c, const SampleRect& box)
{
    if (c.cells.empty()) return;
    const int64_t S = c.samples > 1 ? c.samples - 1 : 256 / std::max(1, w.spaceTemplate(chunk.space).baseSpacing);
    const int K     = cfg.cellsPerChunkSide;
    // The box grown by one sample, in the chunk's sample coordinates
    const int64_t x0 = box.i0 - 1 - int64_t(chunk.x) * S, x1 = box.i1 + 1 - int64_t(chunk.x) * S;
    const int64_t z0 = box.k0 - 1 - int64_t(chunk.z) * S, z1 = box.k1 + 1 - int64_t(chunk.z) * S;
    std::vector<uint32_t> cells;
    for (const ChunkColliders::Cell& cell : c.cells)
    {
        if (!cell.hasReSnap) continue;
        const int64_t cx = cell.index % uint32_t(K), cz = cell.index / uint32_t(K);
        const int64_t a0 = cx * S / K, a1 = (cx + 1) * S / K, b0 = cz * S / K, b1 = (cz + 1) * S / K;
        if (a1 < x0 || a0 > x1 || b1 < z0 || b0 > z1) continue;
        cells.push_back(cell.index);
    }
    if (!cells.empty()) rebuildCells(chunk, c, cells);
}

// ---- PhysicsWorld (engine-internal)
// ----------------------------------------------------------------------------------

void PhysicsWorld::recordChanged(const ChunkId& chunk)
{
    impl->recordChanged(chunk);
}

void PhysicsWorld::piecesChanged(const ChunkId& chunk, PieceChange kind, const Vec3& position)
{
    impl->piecesChanged(chunk, kind, position);
}

uint32_t PhysicsWorld::cellMembers(const ChunkId& chunk) const
{
    auto it = impl->chunkColliders.find(chunk);
    if (it == impl->chunkColliders.end()) return 0;
    uint32_t n = 0;
    for (const auto& cell : it->second.cells) n += cell.members;
    return n;
}

}  // namespace Engine
}  // namespace Saiga
