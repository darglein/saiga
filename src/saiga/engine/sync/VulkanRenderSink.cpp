/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// VulkanRenderSink: the RenderSink over RenderScene.

#include "saiga/engine/sync/VulkanRenderSink.h"

#include "saiga/core/util/assert.h"
#include "saiga/engine/core/Log.h"
#include "saiga/engine/core/StreamingPool.h"
#include "saiga/vulkan/scene/ImpostorFile.h"
#include "saiga/vulkan/scene/RenderScene.h"

#include <algorithm>
#include <fstream>
#include <iterator>

namespace Saiga
{
namespace Engine
{
void VulkanRenderSink::registerMaterial(MaterialId id, const std::string& name, const MaterialData& data)
{
    const MaterialId existing = renderScene.findMaterial(name);
    if (existing == id) return;
    SAIGA_ASSERT(existing == 0, "VulkanRenderSink: the material \"" + name + "\" is registered with the ID " +
                                    std::to_string(existing) + ", not " + std::to_string(id));
    renderScene.addMaterial(id, name, data);
}

void VulkanRenderSink::registerMesh(MeshId id, const std::string& name, std::shared_ptr<const MeshLods> lods,
                                    MaterialId material)
{
    SAIGA_ASSERT(lods, "VulkanRenderSink: the mesh \"" + name + "\" has no data");
    const MeshId existing = renderScene.findMesh(name);
    if (existing == id) return;
    SAIGA_ASSERT(existing == 0, "VulkanRenderSink: the mesh \"" + name + "\" is registered with the ID " +
                                    std::to_string(existing) + ", not " + std::to_string(id));
    renderScene.addMesh(id, name, *lods, material);
    if (lods->impostor.kind != Vulkan::ImpostorKind::None) loadImpostor(id, name, lods->impostor.kind);
}

VulkanRenderSink::VulkanRenderSink(Vulkan::RenderScene& scene) : renderScene(scene) {}

VulkanRenderSink::~VulkanRenderSink()
{
    // Joins the reads; their completions are discarded
    impostorPool.reset();
}

void VulkanRenderSink::setImpostorLoading(const std::string& directory, bool strict)
{
    impostorDirectory = directory;
    impostorStrict    = strict;
    if (!directory.empty() && !impostorPool) impostorPool = std::make_unique<StreamingPool>(1);
}

void VulkanRenderSink::update()
{
    if (impostorPool) impostorPool->drain();
}

void VulkanRenderSink::finishImpostorLoads()
{
    if (!impostorPool) return;
    impostorPool->waitIdle();
    impostorPool->drain();
}

namespace
{
// The outcome of an impostor read (written by the job, read by its completion)
struct ImpostorRead
{
    bool found = false, decoded = false;
    std::string error;
    Vulkan::ImpostorAtlasData data;
};
}  // namespace

void VulkanRenderSink::loadImpostor(MeshId id, const std::string& name, Vulkan::ImpostorKind kind)
{
    if (!impostorPool || impostorDirectory.empty()) return;
    renderScene.deferImpostorBake(id, true);
    loadStats.requested++;
    loadStats.pending++;
    const std::string path = impostorDirectory + "/" + Vulkan::impostorFileName(name, kind);
    auto result            = std::make_shared<ImpostorRead>();
    impostorPool->submit(
        [path, result](const std::atomic<bool>&)
        {
            std::ifstream in(path, std::ios::binary);
            if (!in) return;
            result->found = true;
            // A read that throws (CodeRabbit: a directory at the path) is an unreadable file, not a pool exception
            // that skips the completion
            try
            {
                const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                                                 std::istreambuf_iterator<char>());
                result->decoded = Vulkan::decodeImpostorFile(bytes.data(), bytes.size(), result->data, result->error);
            }
            catch (const std::exception& e)
            {
                result->decoded = false;
                result->error   = std::string("cannot read: ") + e.what();
            }
        },
        0,
        [this, result, id, path](bool cancelled)
        {
            loadStats.pending--;
            std::string problem;
            if (cancelled)
                problem = "cancelled";
            else if (!result->found)
            {
                loadStats.missing++;
                problem = "missing";
            }
            else if (!result->decoded)
            {
                loadStats.invalid++;
                problem = "unreadable (" + result->error + ")";
            }
            else if (result->data.sourceHash != renderScene.impostorSourceHash(id) ||
                     !(result->data.layout == renderScene.impostorLayoutOf(id)))
            {
                loadStats.stale++;
                problem = "stale (another source hash or layout)";
            }
            if (problem.empty())
            {
                renderScene.setImpostor(id, result->data);
                renderScene.deferImpostorBake(id, false);
                loadStats.loaded++;
                return;
            }
            // Baked at run time
            renderScene.deferImpostorBake(id, false);
            if (cancelled) return;
            if (impostorStrict) loadErrors.push_back(path + ": " + problem);
            if (!impostorHintLogged)
            {
                impostorHintLogged = true;
                SAIGA_LOG("render", "impostor file %s is %s: baked at run time (run --bake-impostors)", path.c_str(),
                          problem.c_str());
            }
        });
}

InstanceSetHandle VulkanRenderSink::addInstanceSet(const RegionId& region, const std::vector<StaticInstance>& instances,
                                                   uint32_t capacity)
{
    return renderScene.addInstanceSet(region, instances, capacity);
}

void VulkanRenderSink::updateInstances(InstanceSetHandle set, uint32_t first, const std::vector<StaticInstance>& v)
{
    renderScene.updateInstances(set, first, v);
}

void VulkanRenderSink::removeInstance(InstanceSetHandle set, uint32_t index)
{
    renderScene.removeInstance(set, index);
}

void VulkanRenderSink::removeInstanceSet(InstanceSetHandle set)
{
    renderScene.removeInstanceSet(set);
}

InstanceHandle VulkanRenderSink::addDynamic(MeshId mesh)
{
    return renderScene.addDynamic(mesh);
}

void VulkanRenderSink::setDynamic(InstanceHandle h, const ChunkId& chunk, const DynamicPose& prev,
                                  const DynamicPose& curr, uint32_t boneOffset)
{
    renderScene.setDynamic(h, chunk, prev, curr, boneOffset);
}

void VulkanRenderSink::removeDynamic(InstanceHandle h)
{
    renderScene.removeDynamic(h);
}

void VulkanRenderSink::setCamera(SpaceId space, const Vec3& position, const Quat& rotation, double fovy)
{
    renderScene.setCamera(space, position, rotation, fovy);
}

void VulkanRenderSink::setInterpolation(float alpha)
{
    renderScene.setInterpolation(alpha);
}

// ---- terrain (S20): forwarded to the scene's GPU terrain set

void VulkanRenderSink::setTerrainPyramid(SpaceId space, const TerrainPyramidData& pyramid)
{
    renderScene.setTerrainPyramid(space, pyramid);
}

void VulkanRenderSink::setTerrainTile(const RegionId& region, const TerrainTileData& tile)
{
    renderScene.setTerrainTile(region, tile);
}

void VulkanRenderSink::removeTerrainTile(const RegionId& region)
{
    renderScene.removeTerrainTile(region);
}

void VulkanRenderSink::setGrassMask(const ChunkId& chunk, const GrassMaskData& mask)
{
    renderScene.setGrassMask(chunk, mask);
}

void VulkanRenderSink::removeGrassMask(const ChunkId& chunk)
{
    renderScene.removeGrassMask(chunk);
}

void VulkanRenderSink::setSpaceSettings(SpaceId space, const SpaceRenderSettings& settings)
{
    renderScene.setSpaceSettings(space, settings);
}

void VulkanRenderSink::setFarParameters(const Vulkan::FarRenderParameters& parameters)
{
    renderScene.setFarParameters(parameters);
}

uint64_t VulkanRenderSink::staticInstanceLimit() const
{
    return renderScene.staticInstanceLimit();
}

void VulkanRenderSink::reserveStaticInstances(uint64_t count)
{
    renderScene.reserveInstances(uint32_t(std::min<uint64_t>(count, UINT32_MAX)));
}

void VulkanRenderSink::setEnvironment(const EnvironmentState& environment)
{
    renderScene.setEnvironment(environment);
}

LightHandle VulkanRenderSink::addLight(const ChunkId& chunk, const LightData& light)
{
    return renderScene.addLight(chunk, light);
}

void VulkanRenderSink::setLight(LightHandle h, const ChunkId& chunk, const LightData& light)
{
    renderScene.setLight(h, chunk, light);
}

void VulkanRenderSink::removeLight(LightHandle h)
{
    renderScene.removeLight(h);
}

LightListHandle VulkanRenderSink::addLights(const ChunkId& chunk, const std::vector<LightData>& lights)
{
    return renderScene.addLights(chunk, lights);
}

void VulkanRenderSink::removeLights(LightListHandle list)
{
    renderScene.removeLights(list);
}

void VulkanRenderSink::clearTerrain()
{
    renderScene.clearTerrain();
}

void VulkanRenderSink::patchTerrainTile(const RegionId& region, int x0, int z0, int w, int h, const int32_t* heights)
{
    renderScene.patchTerrainTile(region, x0, z0, w, h, heights);
}

void VulkanRenderSink::patchTerrainPyramid(SpaceId space, int x0, int z0, int w, int h, const int32_t* heights)
{
    renderScene.patchTerrainPyramid(space, x0, z0, w, h, heights);
}

size_t VulkanRenderSink::terrainUploadsPending() const
{
    return renderScene.terrainUploadsPending();
}

}  // namespace Engine
}  // namespace Saiga
