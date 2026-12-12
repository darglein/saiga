/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// RecordingRenderSink (docs/engine_design.md §10.1, §17.2; S19b): a RenderSink without a device for tests and
// scenarios. It keeps state (the registered meshes and materials, the live dynamic instances with their last poses,
// counters), not a history, so long scenarios do not grow; an opt-in call log records every call for tests. It never
// changes the World (its hash).

#pragma once

#include "saiga/engine/sync/RenderSink.h"
#include "saiga/export.h"

#include <algorithm>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace Saiga
{
namespace Engine
{
class SAIGA_ENGINE_API RecordingRenderSink : public RenderSink
{
   public:
    struct Dynamic
    {
        MeshId mesh = 0;
        bool set    = false;  // setDynamic was called
        ChunkId chunk;
        DynamicPose prev, curr;
        uint64_t updates = 0;  // setDynamic calls
    };
    struct Counters
    {
        uint64_t registerMesh = 0, registerMaterial = 0, addDynamic = 0, setDynamic = 0, removeDynamic = 0;
        uint64_t addInstanceSet = 0, updateInstances = 0, removeInstance = 0, removeInstanceSet = 0;
        uint64_t setCamera = 0, setInterpolation = 0, setSpaceSettings = 0;
        uint64_t setEnvironment   = 0;                         // S36
        uint64_t setFarParameters = 0;                         // S27a
        uint64_t addLight = 0, setLight = 0, removeLight = 0;  // S36b
        uint64_t addLights = 0, removeLights = 0;              // S30
        // Terrain (S20)
        uint64_t setTerrainPyramid = 0, setTerrainTile = 0, removeTerrainTile = 0, setGrassMask = 0,
                 removeGrassMask = 0, clearTerrain = 0, patchTerrainTile = 0, patchTerrainPyramid = 0;
    };

    void registerMaterial(MaterialId id, const std::string& name, const MaterialData& data) override;
    void registerMesh(MeshId id, const std::string& name, std::shared_ptr<const MeshLods> lods,
                      MaterialId material) override;
    InstanceSetHandle addInstanceSet(const RegionId& region, const std::vector<StaticInstance>& instances,
                                     uint32_t capacity = 0) override;
    void updateInstances(InstanceSetHandle set, uint32_t first, const std::vector<StaticInstance>& v) override;
    void removeInstance(InstanceSetHandle set, uint32_t index) override;
    void removeInstanceSet(InstanceSetHandle set) override;
    InstanceHandle addDynamic(MeshId mesh) override;
    void setDynamic(InstanceHandle h, const ChunkId& chunk, const DynamicPose& prev, const DynamicPose& curr,
                    uint32_t boneOffset = 0) override;
    void removeDynamic(InstanceHandle h) override;
    void setSpaceSettings(SpaceId space, const SpaceRenderSettings& settings) override;
    void setCamera(SpaceId space, const Vec3& position, const Quat& rotation, double fovy) override;
    void setInterpolation(float alpha) override;
    void setEnvironment(const EnvironmentState& environment) override;
    LightHandle addLight(const ChunkId& chunk, const LightData& light) override;
    void setLight(LightHandle h, const ChunkId& chunk, const LightData& light) override;
    void removeLight(LightHandle h) override;
    LightListHandle addLights(const ChunkId& chunk, const std::vector<LightData>& lights) override;
    void removeLights(LightListHandle list) override;
    void setFarParameters(const Vulkan::FarRenderParameters& parameters) override;
    uint64_t staticInstanceLimit() const override { return instanceLimitForTests; }
    void reserveStaticInstances(uint64_t count) override { reservedInstances = count; }
    // S27a: the last far parameters (null before the first setFarParameters), the limit staticInstanceLimit returns and
    // the last reservation
    const Vulkan::FarRenderParameters* farParameters() const { return lastFar ? &*lastFar : nullptr; }
    uint64_t instanceLimitForTests = uint64_t(1) << 32;
    uint64_t reservedInstances     = 0;
    void setTerrainPyramid(SpaceId space, const TerrainPyramidData& pyramid) override;
    void setTerrainTile(const RegionId& region, const TerrainTileData& tile) override;
    void removeTerrainTile(const RegionId& region) override;
    void setGrassMask(const ChunkId& chunk, const GrassMaskData& mask) override;
    void removeGrassMask(const ChunkId& chunk) override;
    void clearTerrain() override;
    void patchTerrainTile(const RegionId& region, int x0, int z0, int w, int h, const int32_t* heights) override;
    void patchTerrainPyramid(SpaceId space, int x0, int z0, int w, int h, const int32_t* heights) override;
    size_t terrainUploadsPending() const override { return uploadsPendingForTests; }
    // The value terrainUploadsPending returns (tests pin the forwarding with it)
    size_t uploadsPendingForTests = 0;

    // ---- terrain state (S20): the live set as RenderScene keeps it (cleared on a pyramid of another space or layout
    // and on clearTerrain); patches change the copies
    bool hasTerrainSet() const { return terrainSet; }
    SpaceId terrainSpace() const { return terrainSetSpace; }
    const TerrainLayout& terrainLayout() const { return terrainSetLayout; }
    const TerrainPyramidData* terrainPyramid() const { return terrainSet ? &pyramidData : nullptr; }
    const std::map<RegionId, TerrainTileData>& terrainTiles() const { return tiles; }
    const std::map<ChunkId, GrassMaskData>& grassMasks() const { return masks; }
    int terrainTilesAtLevel(int level) const;
    uint64_t terrainPatchesIgnored() const { return patchesIgnored; }
    // The memory of the set RenderScene would allocate (TerrainAtlas::memoryEstimate of the layout; 0 without a set)
    size_t terrainGpuBytes() const;
    size_t terrainSceneCpuBytes() const;

    // ---- static instance sets (S23b): the live sets with their region and full instance array (updateInstances and
    // removeInstance applied)
    struct InstanceSet
    {
        RegionId region;
        uint32_t capacity = 0;
        std::vector<StaticInstance> instances;
    };
    const InstanceSet* instanceSet(InstanceSetHandle h) const;
    // The live content set of a region (null: none; the piece sets of S30 are not counted); asserts at most one live
    // set per region
    const InstanceSet* instanceSetAt(const RegionId& region) const;
    // S30: the live piece set of a region (its keys are all of the slots 253 / 254); asserts at most one
    const InstanceSet* pieceSetAt(const RegionId& region) const;
    static bool isPieceSet(const InstanceSet& set);
    const std::map<uint32_t, InstanceSet>& instanceSets() const { return sets; }

    // ---- the space settings (S21): the last per space and the calls per space
    const std::map<SpaceId, SpaceRenderSettings>& spaceSettings() const { return spaces; }
    const std::map<SpaceId, int>& spaceSettingsCalls() const { return spaceCalls; }

    // ---- the environment (S36): the last one (null before the first setEnvironment)
    const EnvironmentState* environment() const { return lastEnvironment ? &*lastEnvironment : nullptr; }

    // ---- the local lights (S36b): the live lights by handle ID with their last chunk and data
    struct Light
    {
        ChunkId chunk;
        LightData data;
        uint64_t updates = 0;  // setLight calls
        // The world position (chunk origin + position)
        Vec3 worldPosition() const { return chunkOrigin(chunk) + data.position.cast<double>(); }
    };
    const std::map<uint32_t, Light>& lights() const { return liveLights; }
    const Light* light(LightHandle h) const;
    // ---- the light lists (S30): the live lists by handle ID with their chunk and lights
    struct LightList
    {
        ChunkId chunk;
        std::vector<LightData> lights;
    };
    const std::map<uint32_t, LightList>& lightLists() const { return liveLightLists; }
    const LightList* lightList(LightListHandle h) const;
    // The lights of every live list
    size_t lightListLights() const;

    // ---- state ----
    // Live dynamic instances by handle ID
    const std::map<uint32_t, Dynamic>& dynamics() const { return live; }
    const Dynamic* dynamic(InstanceHandle h) const;
    size_t liveDynamics() const { return live.size(); }
    // Registered names by ID
    const std::map<MeshId, std::string>& meshes() const { return meshNames; }
    const std::map<MaterialId, std::string>& materials() const { return materialNames; }
    // The material of a registered mesh (0: none)
    MaterialId meshMaterial(MeshId id) const;
    const Counters& counters() const { return count; }
    size_t liveInstanceSets() const { return sets.size(); }
    float interpolation() const { return alpha; }

    // ---- opt-in call log (tests): one line per call, e.g. "addDynamic 256 -> 1", "setDynamic 1", "removeDynamic 1"
    void setLogging(bool on) { logging = on; }
    const std::vector<std::string>& log() const { return calls; }
    void clearLog() { calls.clear(); }

   private:
    // Callers check logging first (no message is formatted while the log is off)
    void note(const std::string& line) { calls.push_back(line); }
    // The dynamic calls build their log line and reserve its storage before the change, so nothing can throw after it
    // (RenderSink's failure contract)
    std::string prepareNote(std::string line)
    {
        if (calls.size() == calls.capacity()) calls.reserve(std::max<size_t>(16, 2 * calls.capacity()));
        return line;
    }
    std::map<uint32_t, Dynamic> live;
    std::map<MeshId, std::string> meshNames;
    std::map<MeshId, MaterialId> meshMaterials;
    std::map<MaterialId, std::string> materialNames;
    std::map<uint32_t, InstanceSet> sets;  // by set ID
    bool terrainSet         = false;
    SpaceId terrainSetSpace = 0;
    TerrainLayout terrainSetLayout;
    TerrainPyramidData pyramidData;
    std::map<RegionId, TerrainTileData> tiles;
    std::map<ChunkId, GrassMaskData> masks;
    uint64_t patchesIgnored = 0;
    std::map<SpaceId, SpaceRenderSettings> spaces;
    std::map<SpaceId, int> spaceCalls;
    std::optional<EnvironmentState> lastEnvironment;
    std::optional<Vulkan::FarRenderParameters> lastFar;
    std::map<uint32_t, Light> liveLights;
    std::map<uint32_t, LightList> liveLightLists;
    uint32_t nextLightList = 1;
    uint32_t nextLight     = 1;
    uint32_t nextHandle = 1, nextSet = 1;
    Counters count;
    float alpha  = 0;
    bool logging = false;
    std::vector<std::string> calls;
};

}  // namespace Engine
}  // namespace Saiga
