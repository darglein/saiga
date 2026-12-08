/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/vulkan/scene/ImpostorBaker.h"

#include "saiga/core/util/assert.h"
#include "saiga/vulkan/scene/SceneCulling.h"
#include "saiga/vulkan/scene/SceneLightingSet.h"

#include <cstring>
#include <tuple>

namespace Saiga
{
namespace Vulkan
{
namespace
{
// shader/vulkan/scene/impostor_bake.vert: BakePush
struct BakePush
{
    mat4 viewProj;
    vec4 dirRadius;
    vec4 centre;
};
static_assert(sizeof(BakePush) == 96, "BakePush of impostor_bake.vert");

vk::Buffer handle(Buffer& b)
{
    Memory::SafeAccessor acc(*b.memoryLocation());
    return b.memoryLocation()->data;
}

// A host visible buffer with the bytes (at least 256)
void hostBuffer(VulkanBase& base, Buffer& b, const void* data, size_t size, vk::BufferUsageFlags usage)
{
    b.createBuffer(base, std::max<size_t>(size, 256), usage,
                   vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
    std::memset(b.getMappedPointer(), 0, std::max<size_t>(size, 256));
    if (size > 0) std::memcpy(b.getMappedPointer(), data, size);
}

// The orthographic camera of a frame (mesh space -> clip): x, y over c +- R along the frame's basis, depth 0 at the
// sphere's front (towards the capture camera, d) and 1 at its back
mat4 frameMatrix(const vec3& c, float r, const vec3& d)
{
    vec3 x, y;
    impostorFrameBasis(d, x, y);
    mat4 m = mat4::Zero();
    for (int i = 0; i < 3; ++i)
    {
        m(0, i) = x(i) / r;
        m(1, i) = y(i) / r;
        m(2, i) = -d(i) / (2 * r);
    }
    m(0, 3) = -x.dot(c) / r;
    m(1, 3) = -y.dot(c) / r;
    m(2, 3) = 0.5f + d.dot(c) / (2 * r);
    m(3, 3) = 1;
    return m;
}
}  // namespace

void ImpostorBaker::init(VulkanBase& b)
{
    destroy();
    base = &b;
}

void ImpostorBaker::destroy()
{
    if (!base) return;
    if (flatPipeline) flatPipeline->destroy();
    if (foliagePipeline) foliagePipeline->destroy();
    if (flatCulledPipeline) flatCulledPipeline->destroy();
    flatPipeline.reset();
    flatCulledPipeline.reset();
    foliagePipeline.reset();
    target.destroy();
    targetSize = 0;
    base       = nullptr;
}

Pipeline& ImpostorBaker::pipeline(bool foliage, bool twoSided)
{
    twoSided                     = twoSided || foliage;
    std::unique_ptr<Pipeline>& p = foliage ? foliagePipeline : twoSided ? flatPipeline : flatCulledPipeline;
    if (p) return *p;
    p = std::make_unique<Pipeline>();
    PipelineInfo info;
    info.depthStencilState.depthCompareOp   = vk::CompareOp::eLess;
    info.depthStencilState.depthWriteEnable = VK_TRUE;
    info.rasterizationState.cullMode        = twoSided ? vk::CullModeFlagBits::eNone : vk::CullModeFlagBits::eBack;
    // The frames' (X, Y, -d) is mirrored against a camera's (right, down, forward): the winding flips (the
    // fragment shaders' gl_FrontFacing of two-sided faces)
    info.rasterizationState.frontFace = vk::FrontFace::eClockwise;
    info.addVertexBinding(0, sizeof(MeshVertex), vk::VertexInputRate::eVertex,
                          {{0, 0, vk::Format::eR32G32B32Sfloat, uint32_t(offsetof(MeshVertex, position))},
                           {1, 0, vk::Format::eR32Uint, uint32_t(offsetof(MeshVertex, normal))},
                           {2, 0, vk::Format::eR32Uint, uint32_t(offsetof(MeshVertex, color))},
                           {3, 0, vk::Format::eR32G32Sfloat, uint32_t(offsetof(MeshVertex, uv))}});
    // Set 0: the scene's layout (the materials and the palette of flat.frag), set 1: the shadow set's (the block and
    // the foliage texture of prototype_foliage.frag)
    p->init(*base);
    p->addDescriptorSetLayout(SceneCulling::setLayout(), 0);
    p->addDescriptorSetLayout(SceneLightingSet::shadowLayout(), 1);
    const std::string defines  = foliage ? "#define IMPOSTOR_BAKE\n#define BAKE_FOLIAGE\n" : "#define IMPOSTOR_BAKE\n";
    const std::string fragment = foliage ? "vulkan/scene/prototype_foliage.frag" : "vulkan/scene/flat.frag";
    p->shaderPipeline.loadGLSL(base->device,
                               {{"vulkan/scene/impostor_bake.vert", vk::ShaderStageFlagBits::eVertex, defines},
                                {fragment, vk::ShaderStageFlagBits::eFragment, defines}});
    p->create(target.renderingFormats(), info);
    p->checkBlockSize("BakePush", sizeof(BakePush));
    return *p;
}

bool ImpostorBaker::bake(const Input& in, ImpostorAtlasData& out, std::string& error)
{
    SAIGA_ASSERT(base, "ImpostorBaker: not initialized");
    const ImpostorLayout& l = in.layout;
    if (!in.geometry || in.geometry->indices.empty())
    {
        error = "the mesh has no geometry to bake";
        return false;
    }
    if (!(in.radius > 0))
    {
        error = "the mesh has no bounding sphere";
        return false;
    }
    if (in.foliage && !in.foliageTexture)
    {
        error = "a PrototypeFoliage mesh needs the foliage texture (RenderScene::setFoliageTexture)";
        return false;
    }
    if (targetSize != l.layerSize)
    {
        target.destroy();
        RenderTargetParameters tp;
        tp.colorFormats = {vk::Format::eR8G8B8A8Srgb, vk::Format::eR8G8B8A8Unorm, vk::Format::eR8G8Unorm};
        tp.depthFormat  = vk::Format::eD32Sfloat;
        target.create(*base, uint32_t(l.layerSize), uint32_t(l.layerSize), tp);
        targetSize = l.layerSize;
    }
    Pipeline& p = pipeline(in.foliage, in.twoSided);

    // The geometry and the tables of this bake (host visible, released after the wait)
    Buffer vertices, indices, materials, palette, block;
    hostBuffer(*base, vertices, in.geometry->vertices.data(), in.geometry->vertices.size() * sizeof(MeshVertex),
               vk::BufferUsageFlagBits::eVertexBuffer);
    hostBuffer(*base, indices, in.geometry->indices.data(), in.geometry->indices.size() * sizeof(uint32_t),
               vk::BufferUsageFlagBits::eIndexBuffer);
    hostBuffer(*base, materials, in.material.data(), in.material.size(), vk::BufferUsageFlagBits::eStorageBuffer);
    hostBuffer(*base, palette, in.palette.data(), in.palette.size() * sizeof(uint32_t),
               vk::BufferUsageFlagBits::eStorageBuffer);
    hostBuffer(*base, block, &in.foliageBlock, sizeof(SceneLighting), vk::BufferUsageFlagBits::eUniformBuffer);

    // The sets: 0 the materials and the palette, 1 the block and the foliage texture
    auto binding = [&](uint32_t set, const char* name)
    {
        const DescriptorSetLayout& layout = p.descriptorSetLayout(set);
        auto index                        = layout.indexOf(name);
        SAIGA_ASSERT(index, std::string("ImpostorBaker: the bake shaders have no ") + name);
        return layout.getBindingForIndex(*index).binding;
    };
    vk::DescriptorSet set0 = p.createRawDescriptorSet(0);
    vk::DescriptorSet set1 = p.createRawDescriptorSet(1);
    {
        std::vector<vk::WriteDescriptorSet> writes;
        const vk::DescriptorBufferInfo m(handle(materials), 0, VK_WHOLE_SIZE);
        const vk::DescriptorBufferInfo pal(handle(palette), 0,
                                           std::max<size_t>(in.palette.size(), 2) * sizeof(uint32_t));
        const vk::DescriptorBufferInfo b(handle(block), 0, sizeof(SceneLighting));
        writes.emplace_back(set0, binding(0, "Materials"), 0, 1, vk::DescriptorType::eStorageBuffer, nullptr, &m);
        writes.emplace_back(set0, binding(0, "Palette"), 0, 1, vk::DescriptorType::eStorageBuffer, nullptr, &pal);
        writes.emplace_back(set1, binding(1, "SceneLightingBlock"), 0, 1, vk::DescriptorType::eUniformBuffer, nullptr,
                            &b);
        vk::DescriptorImageInfo foliage;
        if (in.foliage)
        {
            foliage = in.foliageTexture->getDescriptorInfo();
            writes.emplace_back(set1, binding(1, "foliage"), 0, 1, vk::DescriptorType::eCombinedImageSampler, &foliage);
        }
        base->device.updateDescriptorSets(writes, nullptr);
    }

    auto& q               = base->mainQueue;
    vk::CommandBuffer cmd = q.commandPool.createAndBeginOneTimeBuffer();
    target.begin(cmd, true, vec4(0, 0, 0, 0), 1.0f);
    if (p.bind(cmd))
    {
        p.bindRawDescriptorSet(cmd, set0, 0);
        if (in.foliage) p.bindRawDescriptorSet(cmd, set1, 1);
        cmd.bindVertexBuffers(0, handle(vertices), vk::DeviceSize(0));
        cmd.bindIndexBuffer(handle(indices), 0, vk::IndexType::eUint32);
        for (int k = 0; k < l.frameCount(); ++k)
        {
            const ivec2 t = l.tile(k);
            const vk::Rect2D rect({t(0) * l.frameSize, t(1) * l.frameSize},
                                  {uint32_t(l.frameSize), uint32_t(l.frameSize)});
            cmd.setViewport(0, vk::Viewport(float(rect.offset.x), float(rect.offset.y), float(l.frameSize),
                                            float(l.frameSize), 0, 1));
            cmd.setScissor(0, rect);
            const vec3 d = l.direction(k);
            BakePush push;
            push.viewProj  = frameMatrix(in.sphereCenter, in.radius, d);
            push.dirRadius = vec4(d(0), d(1), d(2), in.radius);
            push.centre    = vec4(in.sphereCenter(0), in.sphereCenter(1), in.sphereCenter(2), 0);
            p.pushConstant(cmd, push);
            cmd.drawIndexed(uint32_t(in.geometry->indices.size()), 1, 0, 0, 0);
        }
    }
    target.end(cmd);
    cmd.end();
    q.submitAndWait(cmd);
    q.commandPool.freeCommandBuffer(cmd);
    auto* pool = &base->descriptorPool;
    pool->freeDescriptorSet(set0);
    pool->freeDescriptorSet(set1);
    for (Buffer* b : {&vertices, &indices, &materials, &palette, &block}) b->destroyImmediately();

    out                 = ImpostorAtlasData();
    out.layout          = l;
    out.sphereCenter    = in.sphereCenter;
    out.radius          = in.radius;
    out.albedo          = target.colorTexture(0).download();
    out.normalDepth     = target.colorTexture(1).download();
    out.material        = target.colorTexture(2).download();
    const size_t texels = size_t(l.layerSize) * size_t(l.layerSize);
    if (out.albedo.size() != texels * 4 || out.normalDepth.size() != texels * 4 || out.material.size() != texels * 2)
    {
        error = "the bake's readback has an unexpected size";
        return false;
    }
    dilateImpostor(out);
    count++;
    return true;
}

}  // namespace Vulkan
}  // namespace Saiga
