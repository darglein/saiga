/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/vulkan/scene/MeshPool.h"

#include "saiga/vulkan/scene/UploadBatch.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>

namespace Saiga
{
namespace Vulkan
{
namespace
{
// shader/vulkan/scene/instance_common.glsl: MeshRecord (128 bytes)
struct GpuMeshLod
{
    uint32_t firstIndex  = 0;
    uint32_t indexCount  = 0;
    int32_t vertexOffset = 0;
    float endDistance    = 0;
};
// S27c: the impostor of a mesh: its bucket (in a view), atlas layer (0xFFFFFFFF none), the word kindGrid (bits 0-7 the
// kind, 8-15 the grid or view count, 16 hemisphere, 17 top view, 18 PrototypeFoliage albedo, 19-23 the tiles per side,
// 31 MeshLods::farCompensate) and its end distance
struct GpuImpostorRecord
{
    uint32_t bucket   = 0;
    uint32_t layer    = 0xFFFFFFFFu;
    uint32_t kindGrid = 0;
    float endDistance = 0;
};
struct GpuMeshRecord
{
    uint32_t material      = 0;
    uint32_t lodCount      = 0;
    uint32_t bucketBase    = 0;
    uint32_t pipelineClass = 0;
    float sphere[4]        = {0, 0, 0, 0};
    // x: boundsPadding, y: 0, z: the billboard's capture elevation (radians), w: a frame's side in layer uv
    float padding[4] = {0, 0, 0, 0};
    GpuMeshLod lods[4];
    GpuImpostorRecord impostor;
};
static_assert(sizeof(GpuMeshRecord) == 128, "MeshRecord of instance_common.glsl");

// The card quad of the impostor buckets (a key beyond the MeshIds)
constexpr uint64_t kQuadKey = 0x10000;

// instance_common.glsl / flat.frag: Material (48 bytes)
struct GpuMaterial
{
    float baseColor[4]         = {1, 1, 1, 1};
    float emissiveRoughness[4] = {0, 0, 0, 0.8f};
    uint32_t model             = 0;
    uint32_t flags             = 0;
    float metalness            = 0;
    uint32_t pad               = 0;
};
static_assert(sizeof(GpuMaterial) == 48, "Material of flat.frag");

GpuMaterial toGpu(const MaterialData& m)
{
    GpuMaterial g;
    for (int i = 0; i < 4; ++i) g.baseColor[i] = m.baseColor(i);
    for (int i = 0; i < 3; ++i) g.emissiveRoughness[i] = m.emissive(i);
    g.emissiveRoughness[3] = m.roughness;
    g.model                = m.model == ShadingModel::SmoothTextured ? 1 : 0;
    g.flags                = (m.usePalette ? 1u : 0u) | (m.alphaMask ? 2u : 0u) | (m.twoSided ? 4u : 0u);
    g.metalness            = m.metalness;
    return g;
}

const vk::BufferUsageFlags tableUsage = vk::BufferUsageFlagBits::eStorageBuffer |
                                        vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eTransferSrc;

// Recreates the table when it is smaller than size bytes (max(2x, size); the old buffer through deferDelete)
void ensureTable(VulkanBase& base, Buffer& table, size_t size)
{
    if (table && table.size() >= size) return;
    size_t capacity = std::max<size_t>(size, size_t(table.size()) * 2);
    table.createBuffer(base, std::max<size_t>(capacity, 256), tableUsage, vk::MemoryPropertyFlagBits::eDeviceLocal);
}
}  // namespace

void MeshPool::init(VulkanBase& b, uint32_t vertexCapacity, uint32_t indexCapacity, int impostorLayerSize)
{
    destroy();
    base      = &b;
    layerSize = impostorLayerSize;
    vertices.init(b, sizeof(MeshVertex), vertexCapacity, vk::BufferUsageFlagBits::eVertexBuffer);
    indices.init(b, sizeof(uint32_t), indexCapacity, vk::BufferUsageFlagBits::eIndexBuffer);
    meshes.resize(1);
    materials.resize(1);
    vertexGeneration = vertices.generation();
    indexGeneration  = indices.generation();
    recordsDirty = materialsDirty = paletteDirty = true;
    rebuildLayout();
}

void MeshPool::destroy()
{
    vertices.destroy();
    indices.destroy();
    meshRecords.destroy();
    materialTable.destroy();
    paletteTable.destroy();
    meshes.clear();
    order.clear();
    meshNames.clear();
    materials.clear();
    materialNames.clear();
    paletteEntries.clear();
    bucketList.clear();
    bucketBase.clear();
    impostorBucket.clear();
    registeredMeshes = 0;
    quadAllocated = quadPending = false;
}

uint8_t MeshPool::pipelineClassIndex(const MaterialData& m)
{
    if (m.pipelineClass != 0)
    {
        // S27c: the impostor classes are internal
        SAIGA_ASSERT(m.pipelineClass <= materialClassCount, "MaterialData::pipelineClass: unknown class");
        uint8_t c = uint8_t(m.pipelineClass - 1);
        // An alpha-masked material in an opaque class: its masked class (the same draw; the depth pre-pass of the
        // opaque classes would write depth where flat.frag discards)
        if (m.alphaMask && (c == 0 || c == 2)) c++;
        return c;
    }
    return uint8_t((m.alphaMask ? 1 : 0) + (m.twoSided ? 2 : 0));
}

void MeshPool::addMaterial(MaterialId id, const std::string& name, const MaterialData& data)
{
    SAIGA_ASSERT(id != 0, "addMaterial: MaterialId 0 is none");
    SAIGA_ASSERT(id >= materials.size() || !materials[id].registered, "addMaterial: the MaterialId is registered");
    SAIGA_ASSERT(materialNames.count(name) == 0, "addMaterial: the material name is registered");
    pipelineClassIndex(data);
    if (id >= materials.size()) materials.resize(size_t(id) + 1);
    materials[id]       = MaterialEntry{true, name, data};
    materialNames[name] = id;
    materialsDirty      = true;
}

void MeshPool::setMaterial(MaterialId id, const MaterialData& data)
{
    SAIGA_ASSERT(hasMaterial(id), "setMaterial: the material is not registered");
    const bool classChanged = pipelineClassIndex(materials[id].data) != pipelineClassIndex(data);
    materials[id].data      = data;
    materialsDirty          = true;
    if (classChanged) rebuildLayout();
}

void MeshPool::setPalette(const std::vector<PaletteEntry>& palette)
{
    SAIGA_ASSERT(palette.size() <= 4096, "setPalette: at most 4096 entries");
    paletteEntries = palette;
    paletteDirty   = true;
}

const MeshPool::Mesh* MeshPool::mesh(MeshId id) const
{
    if (id == 0 || id >= meshes.size() || meshes[id].lods.empty()) return nullptr;
    return &meshes[id];
}

void MeshPool::addMesh(MeshId id, const std::string& name, const MeshLods& lods, MaterialId material)
{
    SAIGA_ASSERT(id != 0, "addMesh: MeshId 0 is none");
    SAIGA_ASSERT(!mesh(id), "addMesh: the MeshId is registered");
    SAIGA_ASSERT(meshNames.count(name) == 0, "addMesh: the mesh name is registered");
    SAIGA_ASSERT(hasMaterial(material), "addMesh: the material is not registered");
    SAIGA_ASSERT(!lods.lods.empty() && lods.lods.size() <= 4, "addMesh: 1 to 4 LODs");
    Mesh m;
    m.name          = name;
    m.material      = material;
    m.order         = uint32_t(order.size());
    m.sphereCenter  = lods.sphereCenter;
    m.sphereRadius  = lods.sphereRadius;
    m.boundsPadding = lods.boundsPadding;
    m.farCompensate = lods.farCompensate;
    // S27c: the impostor LOD starts at the last geometric LOD's end (finite, below the impostor's end)
    if (lods.impostor.kind != ImpostorKind::None)
    {
        std::string error;
        // Outside of the assert (a build without asserts would never compute the layout; S27 review)
        const bool layoutValid = impostorLayout(lods.impostor, layerSize, m.impostorLayout, error);
        SAIGA_ASSERT(layoutValid, "addMesh: the impostor of \"" + name + "\": " + error);
        const float last     = lods.lods.back().endDistance;
        const bool distances = std::isfinite(last) && last < lods.impostor.endDistance;
        SAIGA_ASSERT(distances,
                     "addMesh: an impostor starts at the last LOD's end distance, which must be finite and below the "
                     "impostor's endDistance (\"" +
                         name + "\")");
        SAIGA_ASSERT(lods.sphereRadius > 0, "addMesh: an impostor needs the bounding sphere (\"" + name + "\")");
        if (layoutValid && distances && lods.sphereRadius > 0)
        {
            m.impostor     = lods.impostor;
            m.assetVersion = lods.assetVersion;
            m.bakeSource   = std::make_shared<const MeshLod>(lods.lods[0]);
        }
        else
        {
            // Without asserts (S27 review): the mesh has no impostor instead of a degenerate layout
            std::cerr << "MeshPool::addMesh: the impostor of \"" << name << "\" is invalid and dropped: " << error
                      << std::endl;
            m.impostorLayout = ImpostorLayout();
        }
    }
    float previous = 0;
    for (const MeshLod& l : lods.lods)
    {
        // Non-decreasing: an end distance equal to the previous one is an empty LOD (never selected)
        SAIGA_ASSERT(l.endDistance >= previous, "addMesh: the LODs' end distances must be >= 0 and non-decreasing");
        SAIGA_ASSERT(!l.indices.empty() && l.indices.size() % 3 == 0, "addMesh: a LOD needs triangles");
        previous = l.endDistance;
        Lod lod;
        lod.firstIndex  = m.indexCount;
        lod.indexCount  = uint32_t(l.indices.size());
        lod.firstVertex = m.vertexCount;
        lod.endDistance = l.endDistance;
        for (uint32_t i : l.indices) SAIGA_ASSERT(i < l.vertices.size(), "addMesh: index out of range");
        m.pendingVertices.insert(m.pendingVertices.end(), l.vertices.begin(), l.vertices.end());
        m.pendingIndices.insert(m.pendingIndices.end(), l.indices.begin(), l.indices.end());
        m.vertexCount += uint32_t(l.vertices.size());
        m.indexCount += lod.indexCount;
        m.lods.push_back(lod);
    }
    if (id >= meshes.size()) meshes.resize(size_t(id) + 1);
    meshes[id] = std::move(m);
    vertices.allocate(id, meshes[id].vertexCount);
    indices.allocate(id, meshes[id].indexCount);
    order.push_back(id);
    meshNames[name] = id;
    registeredMeshes++;
    // S27c: the shared card quad with the first impostor
    if (meshes[id].hasImpostor() && !quadAllocated)
    {
        vertices.allocate(kQuadKey, 4);
        indices.allocate(kQuadKey, 6);
        quadAllocated = quadPending = true;
    }
    rebuildLayout();
}

void MeshPool::setImpostorLayer(MeshId id, uint32_t layer)
{
    SAIGA_ASSERT(mesh(id) && meshes[id].hasImpostor(), "setImpostorLayer: no impostor mesh");
    meshes[id].impostorLayer = layer;
    recordsDirty             = true;
}

std::vector<MeshId> MeshPool::impostorMeshes() const
{
    std::vector<MeshId> r;
    for (MeshId id : order)
        if (meshes[id].hasImpostor()) r.push_back(id);
    return r;
}

std::vector<uint8_t> MeshPool::gpuMaterial(MaterialId id) const
{
    const GpuMaterial g = toGpu(materials[id].data);
    std::vector<uint8_t> r(sizeof(GpuMaterial));
    std::memcpy(r.data(), &g, sizeof(g));
    return r;
}

std::vector<uint32_t> MeshPool::gpuPalette() const
{
    std::vector<uint32_t> table(std::max<size_t>(paletteEntries.size(), 1) * 2, 0);
    table[0] = 0xFFFFFFFFu;
    table[1] = 204;
    for (size_t i = 0; i < paletteEntries.size(); ++i)
    {
        table[2 * i]     = packColor(paletteEntries[i].color);
        table[2 * i + 1] = uint32_t(paletteEntries[i].roughness) | (uint32_t(paletteEntries[i].metalness) << 8);
    }
    return table;
}

void MeshPool::setLodDistances(MeshId id, const std::vector<float>& endDistances, float boundsPadding)
{
    SAIGA_ASSERT(mesh(id), "setMeshLodDistances: the mesh is not registered");
    Mesh& m = meshes[id];
    SAIGA_ASSERT(endDistances.size() == m.lods.size(), "setMeshLodDistances: the LOD count must stay the same");
    SAIGA_ASSERT(boundsPadding >= 0, "setMeshLodDistances: the bounds padding must be >= 0");
    // Validated before anything is written, in every build (CodeRabbit: without asserts an end at the impostor's end
    // was stored and the impostor never drawn): an invalid call changes nothing
    bool ordered   = endDistances.size() == m.lods.size() && boundsPadding >= 0;
    float previous = 0;
    for (size_t l = 0; ordered && l < endDistances.size(); ++l)
    {
        ordered  = endDistances[l] >= previous;
        previous = endDistances[l];
    }
    SAIGA_ASSERT(ordered, "setMeshLodDistances: the end distances must be >= 0 and non-decreasing");
    // As addMesh: the impostor starts at the last LOD's end (else it is never selected)
    const bool belowImpostor = !m.hasImpostor() || (std::isfinite(previous) && previous < m.impostor.endDistance);
    SAIGA_ASSERT(belowImpostor,
                 "setMeshLodDistances: the last LOD's end distance must stay finite and below the impostor's end");
    if (!ordered || !belowImpostor) return;
    for (size_t l = 0; l < endDistances.size(); ++l) m.lods[l].endDistance = endDistances[l];
    m.boundsPadding = boundsPadding;
    // Only the record (end distances, padding); the commands and the bucket layout stay
    recordsDirty = true;
}

void MeshPool::rebuildLayout()
{
    bucketList.clear();
    bucketBase.assign(meshes.size(), 0);
    impostorBucket.assign(meshes.size(), 0);
    for (int c = 0; c < pipelineClassCount; ++c)
    {
        ranges[c].first = uint32_t(bucketList.size());
        for (MeshId id : order)
        {
            const Mesh& m = meshes[id];
            // S27c: the impostor classes hold the impostor bucket of each mesh of their kind
            if (c == impostorOctahedralClass || c == impostorBillboardClass)
            {
                const ImpostorKind k =
                    c == impostorOctahedralClass ? ImpostorKind::Octahedral : ImpostorKind::Billboard;
                if (m.impostor.kind != k) continue;
                impostorBucket[id] = uint32_t(bucketList.size());
                bucketList.push_back(Bucket{id, uint8_t(kImpostorLod), uint8_t(c)});
                continue;
            }
            if (pipelineClassIndex(materials[m.material].data) != c) continue;
            bucketBase[id] = uint32_t(bucketList.size());
            for (size_t l = 0; l < m.lods.size(); ++l) bucketList.push_back(Bucket{id, uint8_t(l), uint8_t(c)});
        }
        ranges[c].count = uint32_t(bucketList.size()) - ranges[c].first;
    }
    version++;
    recordsDirty = true;
}

void MeshPool::checkGrowth()
{
    // A growth moved the meshes: new first indices and vertex offsets in the records and the commands
    if (vertices.generation() != vertexGeneration || indices.generation() != indexGeneration)
    {
        vertexGeneration = vertices.generation();
        indexGeneration  = indices.generation();
        version++;
        recordsDirty = true;
    }
}

vk::DrawIndexedIndirectCommand MeshPool::command(uint32_t b) const
{
    const Bucket& bucket = bucketList[b];
    vk::DrawIndexedIndirectCommand c;
    if (bucket.lod == kImpostorLod)
    {
        // S27c: the card quad
        c.indexCount    = 6;
        c.instanceCount = 0;
        c.firstIndex    = uint32_t(indices.offset(kQuadKey));
        c.vertexOffset  = int32_t(vertices.offset(kQuadKey));
        c.firstInstance = 0;
        return c;
    }
    const Mesh& m   = meshes[bucket.mesh];
    const Lod& l    = m.lods[bucket.lod];
    c.indexCount    = l.indexCount;
    c.instanceCount = 0;
    c.firstIndex    = uint32_t(indices.offset(bucket.mesh)) + l.firstIndex;
    c.vertexOffset  = int32_t(vertices.offset(bucket.mesh) + l.firstVertex);
    c.firstInstance = 0;
    return c;
}

bool MeshPool::recordGrowth(vk::CommandBuffer cmd)
{
    checkGrowth();
    bool copied = vertices.recordGrowth(cmd);
    copied      = indices.recordGrowth(cmd) || copied;
    return copied;
}

void MeshPool::queueUploads(UploadBatch& batch)
{
    checkGrowth();
    for (MeshId id : order)
    {
        Mesh& m = meshes[id];
        if (m.pendingVertices.empty()) continue;
        batch.add(vertices.buffer(), vertices.offset(id) * sizeof(MeshVertex), m.pendingVertices.data(),
                  m.pendingVertices.size() * sizeof(MeshVertex));
        batch.add(indices.buffer(), indices.offset(id) * sizeof(uint32_t), m.pendingIndices.data(),
                  m.pendingIndices.size() * sizeof(uint32_t));
        vertices.setResident(id);
        indices.setResident(id);
        // Released (`= {}` would pick the initializer_list assignment, which keeps the capacity)
        std::vector<MeshVertex>().swap(m.pendingVertices);
        std::vector<uint32_t>().swap(m.pendingIndices);
    }
    if (quadPending)
    {
        // The card quad: the corners (-1, -1) .. (1, 1) in x and y
        std::array<MeshVertex, 4> quad;
        const float corners[4][2] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
        for (int k = 0; k < 4; ++k) quad[size_t(k)].position = vec3(corners[k][0], corners[k][1], 0);
        const std::array<uint32_t, 6> quadIndices = {0, 1, 2, 0, 2, 3};
        batch.add(vertices.buffer(), vertices.offset(kQuadKey) * sizeof(MeshVertex), quad.data(),
                  sizeof(MeshVertex) * 4);
        batch.add(indices.buffer(), indices.offset(kQuadKey) * sizeof(uint32_t), quadIndices.data(),
                  sizeof(uint32_t) * 6);
        vertices.setResident(kQuadKey);
        indices.setResident(kQuadKey);
        quadPending = false;
    }
    if (recordsDirty || !meshRecords)
    {
        std::vector<GpuMeshRecord> records(std::max<size_t>(meshes.size(), 1));
        for (MeshId id : order)
        {
            const Mesh& m    = meshes[id];
            GpuMeshRecord& r = records[id];
            r.material       = m.material;
            r.lodCount       = uint32_t(m.lods.size());
            r.bucketBase     = bucketBase[id];
            r.pipelineClass  = pipelineClassIndex(materials[m.material].data);
            for (int i = 0; i < 3; ++i) r.sphere[i] = m.sphereCenter(i);
            r.sphere[3]  = m.sphereRadius;
            r.padding[0] = m.boundsPadding;
            // S27a: the far size compensation of the mesh (S27c: bit 31 of the impostor word)
            r.impostor.kindGrid = m.farCompensate ? 0x80000000u : 0u;
            if (m.hasImpostor())
            {
                const ImpostorLayout& il = m.impostorLayout;
                const bool foliage =
                    pipelineClassIndex(materials[m.material].data) == int(PipelineClass::PrototypeFoliage) - 1;
                r.impostor.bucket = impostorBucket[id];
                r.impostor.layer  = m.impostorLayer;
                r.impostor.kindGrid |= uint32_t(il.kind) | (uint32_t(il.grid) << 8) | (il.hemisphere ? 1u << 16 : 0u) |
                                       (il.topView ? 1u << 17 : 0u) | (foliage ? 1u << 18 : 0u) |
                                       (uint32_t(il.tilesPerSide()) << 19);
                r.impostor.endDistance = std::isfinite(m.impostor.endDistance) ? m.impostor.endDistance : 3.0e38f;
                r.padding[2]           = il.captureElevationDeg * 3.14159265358979323846f / 180.0f;
                r.padding[3]           = float(il.frameSize) / float(il.layerSize);
            }
            for (size_t l = 0; l < m.lods.size(); ++l)
            {
                r.lods[l].firstIndex   = uint32_t(indices.offset(id)) + m.lods[l].firstIndex;
                r.lods[l].indexCount   = m.lods[l].indexCount;
                r.lods[l].vertexOffset = int32_t(vertices.offset(id) + m.lods[l].firstVertex);
                r.lods[l].endDistance  = m.lods[l].endDistance;
            }
        }
        const size_t bytes = records.size() * sizeof(GpuMeshRecord);
        ensureTable(*base, meshRecords, bytes);
        batch.add(meshRecords, 0, records.data(), bytes);
        recordsDirty = false;
    }
    if (materialsDirty || !materialTable)
    {
        std::vector<GpuMaterial> table(std::max<size_t>(materials.size(), 1));
        for (size_t i = 0; i < materials.size(); ++i)
            if (materials[i].registered) table[i] = toGpu(materials[i].data);
        const size_t bytes = table.size() * sizeof(GpuMaterial);
        ensureTable(*base, materialTable, bytes);
        batch.add(materialTable, 0, table.data(), bytes);
        materialsDirty = false;
    }
    if (paletteDirty || !paletteTable)
    {
        // x: sRGB8 RGB + linear alpha, y: roughness | metalness << 8; at least one (white) entry
        const std::vector<uint32_t> table = gpuPalette();
        // The shader clamps the index to the descriptor's range (paletteCount() entries)
        const size_t bytes = table.size() * sizeof(uint32_t);
        ensureTable(*base, paletteTable, bytes);
        batch.add(paletteTable, 0, table.data(), bytes);
        paletteDirty = false;
    }
}

}  // namespace Vulkan
}  // namespace Saiga
