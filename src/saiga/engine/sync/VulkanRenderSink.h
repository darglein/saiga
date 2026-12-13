/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// VulkanRenderSink (docs/engine_design.md §10.1; S19b): the RenderSink over a RenderScene. The World's registrations
// take the IDs from Vulkan::kGameReservedIds upward; content the game registers directly on the scene (the
// prototype's trees, level geometry; scene()) takes IDs of the game range through RenderScene::reserveIds. S27c: the
// impostor files of the registered meshes (setImpostorLoading).

#pragma once

#include "saiga/engine/sync/RenderSink.h"
#include "saiga/export.h"

#include <memory>
#include <string>
#include <vector>

namespace Saiga
{
namespace Vulkan
{
class RenderScene;
}
namespace Engine
{
class StreamingPool;

// S27c: the impostor files the sink read (VulkanRenderSink::impostorLoads)
struct ImpostorLoadStats
{
    // Reads started, uploaded files, missing files, files of another source hash or layout (stale), unreadable ones
    uint64_t requested = 0, loaded = 0, missing = 0, stale = 0, invalid = 0;
    // Reads in flight
    uint32_t pending = 0;
};

class SAIGA_ENGINE_API VulkanRenderSink : public RenderSink
{
   public:
    explicit VulkanRenderSink(Vulkan::RenderScene& scene);
    ~VulkanRenderSink() override;

    // S27c (docs/engine_design.md §10.4, H14): every mesh registered from now on with an impostor reads
    // <directory>/<impostorFileName> in a job of the sink's streaming pool (one worker; its completion on the main
    // thread in update(): RenderScene::setImpostor if the file's source hash and layout are the mesh's); its run-time
    // bake waits for the read (RenderScene::deferImpostorBake); a missing, stale or unreadable file is baked at run
    // time and logged once ("run --bake-impostors"). strict (--benchmark): such a file is an error (impostorErrors).
    // Without a directory (the default) nothing is read: RenderScene bakes at run time
    void setImpostorLoading(const std::string& directory, bool strict = false);
    // The completions of the finished reads (main thread, outside of renderFrame; the app calls it every frame)
    void update();
    // Waits until no read is queued or running and runs their completions (tests, --bake-impostors)
    void finishImpostorLoads();
    const ImpostorLoadStats& impostorLoads() const { return loadStats; }
    // The strict mode's errors (a file per line)
    const std::vector<std::string>& impostorErrors() const { return loadErrors; }

    // An identical (ID, name) registration again is a no-op (a second setRenderSink of this sink); another one asserts
    void registerMaterial(MaterialId id, const std::string& name, const MaterialData& data) override;
    void setSpaceSettings(SpaceId space, const SpaceRenderSettings& settings) override;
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
    void setCamera(SpaceId space, const Vec3& position, const Quat& rotation, double fovy) override;
    void setInterpolation(float alpha) override;
    void setEnvironment(const EnvironmentState& environment) override;
    LightHandle addLight(const ChunkId& chunk, const LightData& light) override;
    void setLight(LightHandle h, const ChunkId& chunk, const LightData& light) override;
    void removeLight(LightHandle h) override;
    LightListHandle addLights(const ChunkId& chunk, const std::vector<LightData>& lights) override;
    void removeLights(LightListHandle list) override;
    void setFarParameters(const Vulkan::FarRenderParameters& parameters) override;
    uint64_t staticInstanceLimit() const override;
    void reserveStaticInstances(uint64_t count) override;
    void setTerrainPyramid(SpaceId space, const TerrainPyramidData& pyramid) override;
    void setTerrainTile(const RegionId& region, const TerrainTileData& tile) override;
    void removeTerrainTile(const RegionId& region) override;
    void setGrassMask(const ChunkId& chunk, const GrassMaskData& mask) override;
    void removeGrassMask(const ChunkId& chunk) override;
    void clearTerrain() override;
    void patchTerrainTile(const RegionId& region, int x0, int z0, int w, int h, const int32_t* heights) override;
    void patchTerrainPyramid(SpaceId space, int x0, int z0, int w, int h, const int32_t* heights) override;
    size_t terrainUploadsPending() const override;

    // The scene (the game's own content: instance sets of level geometry, cosmetic dynamics)
    Vulkan::RenderScene& scene() { return renderScene; }

   private:
    Vulkan::RenderScene& renderScene;
    // S27c: the impostor reads (the pool is destroyed first: its completions are discarded with it)
    std::unique_ptr<StreamingPool> impostorPool;
    std::string impostorDirectory;
    bool impostorStrict = false, impostorHintLogged = false;
    ImpostorLoadStats loadStats;
    std::vector<std::string> loadErrors;
    void loadImpostor(MeshId id, const std::string& name, Vulkan::ImpostorKind kind);
};

}  // namespace Engine
}  // namespace Saiga
