/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The piece render sets (docs/engine_design.md §10.1, §12.5; S30 Q10, Q11): per chunk with pieces near the content
// render centres (ContentRenderSettings::centres: View = the camera's space within the space's fullRadius, Players =
// every Player's) one static instance set at RegionId{space, 0, x, z} (beside the chunk's content set) and one light
// list of its lit pieces; both go beyond fullRadius + 256 m. Built synchronously from the World's effective piece view
// (the store is in memory: no pool, no readiness term) and rebuilt wholesale on a change (Q2). Driven by the World's
// two content-render call sites (the view update and the phase-8 players pass), so far-content spaces and spaces
// without tier-1 content get piece sets too. Far nodes draw no pieces (deferred).

#pragma once

#include "saiga/core/math/ChunkId.h"
#include "saiga/engine/pieces/PieceTypes.h"
#include "saiga/export.h"
#include "saiga/vulkan/scene/RenderSceneTypes.h"

#include <map>
#include <set>
#include <utility>
#include <vector>

namespace Saiga
{
namespace Engine
{
class World;
class RenderSink;

class SAIGA_ENGINE_API PieceRenderSystem
{
   public:
    explicit PieceRenderSystem(World& world);
    ~PieceRenderSystem();
    PieceRenderSystem(const PieceRenderSystem&)            = delete;
    PieceRenderSystem& operator=(const PieceRenderSystem&) = delete;

    // World::setRenderSink: the old sink's sets and lists are removed (the next pass builds them on the new one)
    void setSink(RenderSink* sink);
    // Every set and list is removed (a centres change, replaceGeneration, a load); the next pass builds them again
    void dropAll();
    // World::onPiecesChanged: Placed / Removed / Replaced rebuild a considered chunk's set and list, Light its list
    void piecesChanged(const ChunkId& chunk, PieceChange kind);
    // The View centres (the World's view update): the camera's space within fullRadius
    void viewUpdate(SpaceId space, const Vec3& camera);
    // The Players centres (phase 8, after the content sets)
    void playersPass();

    struct ChunkEntry
    {
        Vulkan::InstanceSetHandle set;
        Vulkan::LightListHandle lights;
        bool live = false, lit = false;
        uint32_t instances = 0, lightCount = 0;
        // The instance order of the set (stamped by counter, then placed by counter)
        std::vector<PieceKey> keys;
    };
    // The chunks the last passes considered (within fullRadius of a centre; null: none)
    const ChunkEntry* setOf(const ChunkId& chunk) const;
    const std::map<ChunkId, ChunkEntry>& chunks() const { return entries; }
    size_t liveSets() const;
    size_t liveLightLists() const;

   private:
    World& w;
    RenderSink* sink = nullptr;
    std::map<ChunkId, ChunkEntry> entries;
    std::vector<PieceTypeId> unknownMeshLogged;
    void update(const std::vector<std::pair<SpaceId, Vec3>>& centres);
    void build(const ChunkId& chunk, ChunkEntry& e, bool lightsOnly);
    void remove(ChunkEntry& e, bool lightsOnly);
    void removeAll();
};

}  // namespace Engine
}  // namespace Saiga
