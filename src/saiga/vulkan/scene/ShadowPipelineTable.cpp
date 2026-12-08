/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/vulkan/scene/ShadowPipelineTable.h"

#include "saiga/vulkan/scene/ImpostorAtlas.h"
#include "saiga/vulkan/scene/SceneCulling.h"
#include "saiga/vulkan/scene/SceneLightingSet.h"

#include <tuple>
#include <vector>

namespace Saiga
{
namespace Vulkan
{
namespace
{
// shader/vulkan/scene/lighting/shadow_depth.vert, shadow_foliage.vert: Push
struct ShadowPush
{
    mat4 viewProj;
    float alpha;
    float pad[3];
    // S36b, the atlas variant: xyz the light (camera-relative), w 1 / range
    vec4 light;
};
static_assert(sizeof(ShadowPush) == 96, "Push of the shadow shaders");
}  // namespace

ShadowPipelineTable::Entry ShadowPipelineTable::defaultEntry(int klass)
{
    // MeshPool::pipelineClassIndex: opaque, alpha-masked, two-sided, alpha-masked two-sided, prototype foliage; S27c:
    // the impostor classes
    Entry e;
    if (klass == impostorOctahedralClass || klass == impostorBillboardClass)
    {
        e.vertexShader   = "vulkan/scene/lighting/shadow_impostor.vert";
        e.fragmentShader = "vulkan/scene/lighting/shadow_impostor.frag";
        e.twoSided       = true;
        e.impostorSet    = true;
        return e;
    }
    e.vertexShader = "vulkan/scene/lighting/shadow_depth.vert";
    e.twoSided     = klass >= 2;
    if (klass == 1 || klass == 3) e.fragmentShader = "vulkan/scene/lighting/shadow_alpha.frag";
    if (klass == int(PipelineClass::PrototypeFoliage) - 1)
    {
        e.vertexShader   = "vulkan/scene/lighting/shadow_foliage.vert";
        e.fragmentShader = "vulkan/scene/lighting/shadow_foliage.frag";
    }
    return e;
}

void ShadowPipelineTable::init(VulkanBase& b)
{
    destroy();
    base = &b;
    for (int c = 0; c < pipelineClassCount; ++c) setEntry(c, defaultEntry(c));
}

void ShadowPipelineTable::destroy()
{
    if (!base) return;
    for (auto* list : {&pipelines, &atlasPipelines, &cardPipelines})
    {
        for (auto& p : *list)
            if (p) p->destroy();
        for (auto& p : *list) p.reset();
    }
    for (auto& e : entries) e.reset();
    base = nullptr;
}

void ShadowPipelineTable::setEntry(int klass, std::optional<Entry> entry)
{
    SAIGA_ASSERT(klass >= 0 && klass < pipelineClassCount, "ShadowPipelineTable::setEntry: no such class");
    // Pipeline::destroy releases the pipeline after the frames in flight
    if (pipelines[size_t(klass)]) pipelines[size_t(klass)]->destroy();
    pipelines[size_t(klass)].reset();
    if (atlasPipelines[size_t(klass)]) atlasPipelines[size_t(klass)]->destroy();
    atlasPipelines[size_t(klass)].reset();
    if (cardPipelines[size_t(klass)]) cardPipelines[size_t(klass)]->destroy();
    cardPipelines[size_t(klass)].reset();
    // Both variants on first use (bind, bindAtlas): a scene without shadows compiles none (S36 review round 2,
    // finding 4a)
    entries[size_t(klass)] = std::move(entry);
}

void ShadowPipelineTable::createVariant(int klass, Variant v)
{
    const bool atlas = v == Variant::Atlas;
    const Entry& e   = *entries[size_t(klass)];
    auto p           = std::make_unique<Pipeline>();
    PipelineInfo info;
    info.depthStencilState.depthCompareOp   = vk::CompareOp::eLessOrEqual;
    info.depthStencilState.depthWriteEnable = VK_TRUE;
    info.rasterizationState.cullMode        = e.twoSided ? vk::CullModeFlagBits::eNone : vk::CullModeFlagBits::eBack;
    if (!atlas && !e.impostorSet)
    {
        // The slope bias (constant factor 0: the receivers' bias is in texels, shadows.glsl); S27f: not for the
        // impostor casters (they write their depth; their depth_greater promise compares with the unbiased card)
        info.rasterizationState.depthBiasEnable = VK_TRUE;
        info.dynamicStateEnables.push_back(vk::DynamicState::eDepthBias);
    }
    // S27c: the impostor cards read only the quad's corner
    if (e.impostorSet)
        info.addVertexBinding(0, sizeof(MeshVertex), vk::VertexInputRate::eVertex,
                              {{0, 0, vk::Format::eR32G32B32Sfloat, uint32_t(offsetof(MeshVertex, position))}});
    else
        info.addVertexBinding(0, sizeof(MeshVertex), vk::VertexInputRate::eVertex,
                              {{0, 0, vk::Format::eR32G32B32Sfloat, uint32_t(offsetof(MeshVertex, position))},
                               {1, 0, vk::Format::eR32Uint, uint32_t(offsetof(MeshVertex, normal))},
                               {2, 0, vk::Format::eR32Uint, uint32_t(offsetof(MeshVertex, color))},
                               {3, 0, vk::Format::eR32G32Sfloat, uint32_t(offsetof(MeshVertex, uv))}});
    p->init(*base);
    p->addDescriptorSetLayout(SceneCulling::setLayout(), 0);
    p->addDescriptorSetLayout(SceneLightingSet::shadowLayout(), 1);
    if (e.impostorSet) p->addDescriptorSetLayout(ImpostorAtlas::layout(), 2);
    // The push constants of every registered class: a shader may declare only the first members of ShadowPush (e.g.
    // viewProj). create() checks that the range covers what each stage declares.
    p->addPushConstantRange(
        {vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment, 0, sizeof(ShadowPush)});
    // S36b, the atlas variant: ATLAS_DEPTH (the linear depth of the fragment shader; atlas_depth.frag for a class
    // without a fragment shader), D16
    const std::string defines = atlas ? "#define ATLAS_DEPTH\n" : v == Variant::Card ? "#define IMPOSTOR_CARD\n" : "";
    std::vector<std::tuple<std::string, vk::ShaderStageFlagBits, std::string>> modules = {
        {e.vertexShader, vk::ShaderStageFlagBits::eVertex, defines}};
    const std::string fragment =
        e.fragmentShader.empty() && atlas ? std::string("vulkan/scene/lighting/atlas_depth.frag") : e.fragmentShader;
    if (!fragment.empty()) modules.emplace_back(fragment, vk::ShaderStageFlagBits::eFragment, defines);
    p->shaderPipeline.loadGLSL(base->device, modules);
    {
        // bind() and bindAtlas() bind sets 0 and 1 (and 2, the impostor atlas): a shader must not use more.
        ShaderReflection shaders;
        const uint32_t bound = e.impostorSet ? 3 : 2;
        if (p->shaderPipeline.reflection(shaders))
            SAIGA_ASSERT(shaders.setCount() <= bound,
                         "ShadowPipelineTable: the shaders of a class use descriptor set " +
                             std::to_string(shaders.setCount() - 1) + ", the table binds the sets up to " +
                             std::to_string(bound - 1));
    }
    RenderingFormats formats;
    formats.depth = atlas ? kAtlasFormat : kDepthFormat;
    p->create(formats, info);
    (atlas ? atlasPipelines : v == Variant::Card ? cardPipelines : pipelines)[size_t(klass)] = std::move(p);
    creations++;
}

bool ShadowPipelineTable::bind(vk::CommandBuffer cmd, int klass, vk::DescriptorSet sceneSet,
                               vk::DescriptorSet shadowSet, const mat4& viewProj, float alpha, float slopeBias,
                               vk::DescriptorSet impostorSet, float impostorBias, bool card)
{
    if (!entries[size_t(klass)]) return false;
    if (entries[size_t(klass)]->impostorSet && !impostorSet) return false;
    card      = card && entries[size_t(klass)]->impostorSet;
    auto& set = card ? cardPipelines : pipelines;
    if (!set[size_t(klass)]) createVariant(klass, card ? Variant::Card : Variant::Cascade);
    Pipeline* p = set[size_t(klass)].get();
    if (!p || !p->bind(cmd)) return false;
    ShadowPush push;
    push.viewProj = viewProj;
    push.alpha    = alpha;
    push.pad[0] = push.pad[1] = push.pad[2] = 0;
    push.pad[0]                             = impostorBias;
    push.light                              = vec4(0, 0, 0, 0);
    p->bindRawDescriptorSet(cmd, sceneSet, 0);
    p->bindRawDescriptorSet(cmd, shadowSet, 1);
    if (entries[size_t(klass)]->impostorSet) p->bindRawDescriptorSet(cmd, impostorSet, 2);
    p->pushConstant(cmd, push);
    if (!entries[size_t(klass)]->impostorSet) cmd.setDepthBias(0.0f, 0.0f, slopeBias);
    return true;
}

bool ShadowPipelineTable::bindAtlas(vk::CommandBuffer cmd, int klass, vk::DescriptorSet sceneSet,
                                    vk::DescriptorSet shadowSet, const mat4& viewProj, float alpha, const vec4& light,
                                    vk::DescriptorSet impostorSet)
{
    if (!entries[size_t(klass)]) return false;
    if (entries[size_t(klass)]->impostorSet && !impostorSet) return false;
    if (!atlasPipelines[size_t(klass)]) createVariant(klass, Variant::Atlas);
    Pipeline* p = atlasPipelines[size_t(klass)].get();
    if (!p || !p->bind(cmd)) return false;
    ShadowPush push;
    push.viewProj = viewProj;
    push.alpha    = alpha;
    push.pad[0] = push.pad[1] = push.pad[2] = 0;
    push.light                              = light;
    p->bindRawDescriptorSet(cmd, sceneSet, 0);
    p->bindRawDescriptorSet(cmd, shadowSet, 1);
    if (entries[size_t(klass)]->impostorSet) p->bindRawDescriptorSet(cmd, impostorSet, 2);
    p->pushConstant(cmd, push);
    return true;
}

}  // namespace Vulkan
}  // namespace Saiga
