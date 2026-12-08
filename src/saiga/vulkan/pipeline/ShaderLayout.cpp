/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "ShaderLayout.h"

#include <algorithm>

namespace Saiga::Vulkan
{
vk::ShaderStageFlags toVulkanStages(GLSLStageFlags stages)
{
    vk::ShaderStageFlags result;
    const std::pair<GLSLStage, vk::ShaderStageFlagBits> map[] = {
        {GLSLStage::Vertex, vk::ShaderStageFlagBits::eVertex},
        {GLSLStage::TessControl, vk::ShaderStageFlagBits::eTessellationControl},
        {GLSLStage::TessEvaluation, vk::ShaderStageFlagBits::eTessellationEvaluation},
        {GLSLStage::Geometry, vk::ShaderStageFlagBits::eGeometry},
        {GLSLStage::Fragment, vk::ShaderStageFlagBits::eFragment},
        {GLSLStage::Compute, vk::ShaderStageFlagBits::eCompute},
    };
    for (auto& [stage, flag] : map)
        if (stages & glslStageBit(stage)) result |= flag;
    return result;
}

vk::DescriptorType toVulkanDescriptorType(ShaderResourceKind kind)
{
    switch (kind)
    {
        case ShaderResourceKind::CombinedImageSampler:
            return vk::DescriptorType::eCombinedImageSampler;
        case ShaderResourceKind::SampledImage:
            return vk::DescriptorType::eSampledImage;
        case ShaderResourceKind::Sampler:
            return vk::DescriptorType::eSampler;
        case ShaderResourceKind::StorageImage:
            return vk::DescriptorType::eStorageImage;
        case ShaderResourceKind::UniformTexelBuffer:
            return vk::DescriptorType::eUniformTexelBuffer;
        case ShaderResourceKind::StorageTexelBuffer:
            return vk::DescriptorType::eStorageTexelBuffer;
        case ShaderResourceKind::InputAttachment:
            return vk::DescriptorType::eInputAttachment;
        case ShaderResourceKind::UniformBlock:
            return vk::DescriptorType::eUniformBuffer;
        case ShaderResourceKind::StorageBlock:
            return vk::DescriptorType::eStorageBuffer;
    }
    return vk::DescriptorType::eCombinedImageSampler;
}

DescriptorSetLayout::BindingMapType descriptorBindings(const ShaderReflection& reflection, uint32_t set)
{
    DescriptorSetLayout::BindingMapType bindings;
    for (const auto& res : reflection.resources)
    {
        if (res.set != set) continue;
        // A runtime sized array would need descriptor indexing; one descriptor until then.
        bindings[res.binding] = vk::DescriptorSetLayoutBinding(res.binding, toVulkanDescriptorType(res.kind),
                                                               std::max(res.arraySize, 1u), toVulkanStages(res.stages));
    }
    return bindings;
}

std::vector<vk::PushConstantRange> shaderPushConstantRanges(const ShaderReflection& reflection)
{
    if (!reflection.pushConstants || reflection.pushConstants->block.size == 0) return {};
    const auto& block = reflection.pushConstants->block;
    uint32_t begin    = block.size;
    for (const auto& m : block.members) begin = std::min(begin, m.offset);
    return {vk::PushConstantRange(toVulkanStages(reflection.pushConstants->stages), begin, block.size - begin)};
}

static bool compatible(vk::DescriptorType layout, vk::DescriptorType shader)
{
    if (layout == shader) return true;
    if (shader == vk::DescriptorType::eUniformBuffer) return layout == vk::DescriptorType::eUniformBufferDynamic;
    if (shader == vk::DescriptorType::eStorageBuffer) return layout == vk::DescriptorType::eStorageBufferDynamic;
    return false;
}

bool checkDescriptorSetLayout(const DescriptorSetLayout::BindingMapType& layout, const ShaderReflection& reflection,
                              uint32_t set, std::string* error)
{
    for (const auto& res : reflection.resources)
    {
        if (res.set != set) continue;
        const std::string where =
            res.name + " (set " + std::to_string(set) + ", binding " + std::to_string(res.binding) + ")";
        auto it = std::find_if(layout.begin(), layout.end(),
                               [&](const auto& entry) { return entry.second.binding == res.binding; });
        if (it == layout.end())
        {
            if (error) *error = "the layout has no binding for " + where;
            return false;
        }
        const auto& b = it->second;
        if (!compatible(b.descriptorType, toVulkanDescriptorType(res.kind)))
        {
            if (error)
                *error = "the layout has a " + vk::to_string(b.descriptorType) + " for " + where + ", the shaders a " +
                         to_string(res.kind);
            return false;
        }
        if (b.descriptorCount < res.arraySize)
        {
            if (error)
                *error = "the layout has " + std::to_string(b.descriptorCount) + " descriptors for " + where +
                         ", the shaders " + std::to_string(res.arraySize);
            return false;
        }
        const vk::ShaderStageFlags stages = toVulkanStages(res.stages);
        if ((b.stageFlags & stages) != stages)
        {
            if (error)
                *error = "the layout has the stages " + vk::to_string(b.stageFlags) + " for " + where +
                         ", the shaders use it in " + vk::to_string(stages);
            return false;
        }
    }
    return true;
}

bool checkPushConstantRanges(const std::vector<vk::PushConstantRange>& ranges, const ShaderReflection& reflection,
                             std::string* error)
{
    auto needed = shaderPushConstantRanges(reflection);
    if (needed.empty()) return true;
    const auto& need = needed.front();
    for (auto stage : {vk::ShaderStageFlagBits::eVertex, vk::ShaderStageFlagBits::eTessellationControl,
                       vk::ShaderStageFlagBits::eTessellationEvaluation, vk::ShaderStageFlagBits::eGeometry,
                       vk::ShaderStageFlagBits::eFragment, vk::ShaderStageFlagBits::eCompute})
    {
        if (!(need.stageFlags & stage)) continue;
        // The ranges of the stage must cover [offset, offset + size) without a gap.
        std::vector<std::pair<uint32_t, uint32_t>> covered;
        for (const auto& r : ranges)
            if (r.stageFlags & stage) covered.push_back({r.offset, r.offset + r.size});
        std::sort(covered.begin(), covered.end());
        uint32_t reached = need.offset;
        for (auto& [begin, end] : covered)
            if (begin <= reached) reached = std::max(reached, end);
        if (reached < need.offset + need.size)
        {
            if (error)
                *error = "the push constant ranges for the stage " + vk::to_string(stage) + " cover the bytes up to " +
                         std::to_string(reached) + ", the shaders use " + std::to_string(need.offset) + " to " +
                         std::to_string(need.offset + need.size);
            return false;
        }
    }
    return true;
}

}  // namespace Saiga::Vulkan
