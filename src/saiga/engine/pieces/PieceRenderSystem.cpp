/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/engine/pieces/PieceRenderSystem.h"

#include "saiga/engine/components/Player.h"
#include "saiga/engine/components/Transform.h"
#include "saiga/engine/core/Hash.h"
#include "saiga/engine/core/Log.h"
#include "saiga/engine/pieces/PieceStore.h"
#include "saiga/engine/pieces/PieceTypeList.h"
#include "saiga/engine/sync/ExtractSystem.h"
#include "saiga/engine/sync/RenderSink.h"
#include "saiga/engine/world/World.h"

#include <algorithm>
#include <cmath>

namespace Saiga
{
namespace Engine
{
namespace
{
double chunkDistance(const ChunkId& c, const Vec3& p)
{
    const double x0 = c.x * chunkSize, z0 = c.z * chunkSize;
    const double dx = std::max({x0 - p.x(), 0.0, p.x() - (x0 + chunkSize)});
    const double dz = std::max({z0 - p.z(), 0.0, p.z() - (z0 + chunkSize)});
    return std::sqrt(dx * dx + dz * dz);
}

// The chunks of a space within r of a centre (as ContentRenderSystem::chunksAround, without its content check)
void chunksAround(const World& w, SpaceId space, const Vec3& centre, double r, std::set<ChunkId>& out)
{
    if (space >= w.spaceCount() || !centre.allFinite()) return;
    const int32_t size = w.spaceTemplate(space).sizeChunks;
    auto clamped       = [&](double i) { return int64_t(std::min(std::max(i, -1.0), double(size))); };
    auto lower         = [&](double v) { return clamped(std::ceil(v / chunkSize) - 1); };
    auto upper         = [&](double v) { return clamped(std::floor(v / chunkSize)); };
    const int64_t x0   = std::max<int64_t>(0, lower(centre.x() - r));
    const int64_t x1   = std::min<int64_t>(size - 1, upper(centre.x() + r));
    const int64_t z0   = std::max<int64_t>(0, lower(centre.z() - r));
    const int64_t z1   = std::min<int64_t>(size - 1, upper(centre.z() + r));
    for (int64_t z = z0; z <= z1; ++z)
        for (int64_t x = x0; x <= x1; ++x)
        {
            ChunkId c;
            c.space = space;
            c.x     = int32_t(x);
            c.z     = int32_t(z);
            if (chunkDistance(c, centre) <= r) out.insert(c);
        }
}
}  // namespace

PieceRenderSystem::PieceRenderSystem(World& world) : w(world) {}

PieceRenderSystem::~PieceRenderSystem() = default;

void PieceRenderSystem::setSink(RenderSink* s)
{
    removeAll();
    sink = s;
}

void PieceRenderSystem::dropAll()
{
    removeAll();
}

void PieceRenderSystem::removeAll()
{
    for (auto& [c, e] : entries) remove(e, false);
    entries.clear();
}

void PieceRenderSystem::remove(ChunkEntry& e, bool lightsOnly)
{
    if (!lightsOnly)
    {
        if (e.live && sink) sink->removeInstanceSet(e.set);
        e.live      = false;
        e.set       = Vulkan::InstanceSetHandle();
        e.instances = 0;
        e.keys.clear();
    }
    if (e.lit && sink) sink->removeLights(e.lights);
    e.lit        = false;
    e.lights     = Vulkan::LightListHandle();
    e.lightCount = 0;
}

void PieceRenderSystem::build(const ChunkId& chunk, ChunkEntry& e, bool lightsOnly)
{
    remove(e, lightsOnly);
    if (!sink) return;
    const Vec3 origin = chunkOrigin(chunk);
    std::vector<Vulkan::StaticInstance> instances;
    std::vector<Vulkan::LightData> lights;
    std::vector<PieceKey> keys;
    w.forEachPiece(
        chunk,
        [&](const PieceView& v)
        {
            const PieceTypeList::Entry* t = w.pieceTypes().find(v.type);
            if (!lightsOnly)
            {
                Vulkan::StaticInstance si;
                si.setPosition((v.position - origin).cast<float>());
                const Quat& r = v.rotation;
                si.setRotation(quat(float(r.w()), float(r.x()), float(r.y()), float(r.z())));
                si.mesh = w.findMesh(t->mesh);
                if (si.mesh == 0 &&
                    std::find(unknownMeshLogged.begin(), unknownMeshLogged.end(), t->id) == unknownMeshLogged.end())
                {
                    unknownMeshLogged.push_back(t->id);
                    SAIGA_LOG("pieces", "piece type '%s': the mesh '%s' is not registered (drawn at scale 0)",
                              t->name.c_str(), t->mesh.c_str());
                }
                si.scale = si.mesh == 0 ? 0.0f : 1.0f;
                si.key   = v.key.key.generatorSlot << 24 | (v.key.key.counter & 0xFFFFFFu);
                instances.push_back(si);
                keys.push_back(v.key);
            }
            if (t->info.light && v.lightOn)
            {
                const LightSource& l = *t->info.light;
                const Vec3 at        = v.position + v.rotation * l.offset - origin;
                // The flicker seed of (chunk, key): the same on every peer and after a load
                Hasher h;
                h.addU32(chunk.space).addI32(chunk.x).addI32(chunk.z);
                h.addU32(v.key.key.generatorSlot).addU32(v.key.key.counter);
                const uint64_t seed = h.value();
                lights.push_back(lightDataOf(l, at, v.rotation * l.unitRotation(), uint32_t(seed ^ (seed >> 32))));
            }
        });
    PieceStats& stats = w.piecesForUpdate().stats;
    if (!lightsOnly)
    {
        stats.setRebuilds++;
        if (!instances.empty())
        {
            RegionId region;
            region.space = chunk.space;
            region.level = 0;
            region.x     = chunk.x;
            region.z     = chunk.z;
            e.set        = sink->addInstanceSet(region, instances, uint32_t(instances.size()));
            e.live       = true;
            e.instances  = uint32_t(instances.size());
            e.keys       = std::move(keys);
        }
    }
    stats.lightListRebuilds++;
    if (!lights.empty())
    {
        e.lights     = sink->addLights(chunk, lights);
        e.lit        = true;
        e.lightCount = uint32_t(lights.size());
    }
}

void PieceRenderSystem::piecesChanged(const ChunkId& chunk, PieceChange kind)
{
    auto it = entries.find(chunk);
    if (it == entries.end() || !sink) return;
    if (kind == PieceChange::State) return;
    build(chunk, it->second, kind == PieceChange::Light);
}

void PieceRenderSystem::update(const std::vector<std::pair<SpaceId, Vec3>>& centres)
{
    // Beyond fullRadius + 256 m of every centre: removed
    for (auto it = entries.begin(); it != entries.end();)
    {
        bool keep = false;
        for (const auto& [space, p] : centres)
            if (space == it->first.space &&
                chunkDistance(it->first, p) <= w.spaceTemplate(space).fullRadius + chunkSize)
            {
                keep = true;
                break;
            }
        if (keep)
        {
            ++it;
            continue;
        }
        remove(it->second, false);
        it = entries.erase(it);
    }
    std::set<ChunkId> desired;
    for (const auto& [space, p] : centres) chunksAround(w, space, p, w.spaceTemplate(space).fullRadius, desired);
    for (const ChunkId& c : desired)
    {
        auto [it, added] = entries.emplace(c, ChunkEntry());
        if (added) build(c, it->second, false);
    }
}

void PieceRenderSystem::viewUpdate(SpaceId space, const Vec3& camera)
{
    if (w.contentRender().settings().centres != ContentCentres::View || !sink) return;
    update({{space, camera}});
}

void PieceRenderSystem::playersPass()
{
    if (w.contentRender().settings().centres != ContentCentres::Players || !sink) return;
    std::vector<std::pair<SpaceId, Vec3>> centres;
    w.viewAll<const Transform, const Player>().each([&](Entity, const Transform& t, const Player&)
                                                    { centres.push_back({t.space(), t.position()}); });
    update(centres);
}

const PieceRenderSystem::ChunkEntry* PieceRenderSystem::setOf(const ChunkId& chunk) const
{
    auto it = entries.find(chunk);
    return it == entries.end() ? nullptr : &it->second;
}

size_t PieceRenderSystem::liveSets() const
{
    size_t n = 0;
    for (const auto& [c, e] : entries) n += e.live ? 1 : 0;
    return n;
}

size_t PieceRenderSystem::liveLightLists() const
{
    size_t n = 0;
    for (const auto& [c, e] : entries) n += e.lit ? 1 : 0;
    return n;
}

}  // namespace Engine
}  // namespace Saiga
