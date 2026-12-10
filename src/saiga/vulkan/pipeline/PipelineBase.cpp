/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "PipelineBase.h"

#include "saiga/vulkan/Vertex.h"
#include "saiga/vulkan/VulkanInitializers.hpp"
#include "saiga/vulkan/buffer/FrameUniformAllocator.h"

#include "DefaultDescriptors.h"
#include "ShaderLayout.h"

#include <algorithm>
#include <iostream>
#include <map>

namespace Saiga
{
namespace Vulkan
{
PipelineBase::PipelineBase(vk::PipelineBindPoint type) : type(type) {}

void PipelineBase::init(VulkanBase& base)
{
    init(base, 0);
    layoutFromShaders = true;
}

void PipelineBase::init(VulkanBase& base, uint32_t numDescriptorSetLayouts)
{
    this->base = &base;
    device     = base.device;
    descriptorSetLayouts.resize(numDescriptorSetLayouts);
    layoutFromShaders = false;
    givenSets.assign(numDescriptorSetLayouts, false);
    rawSets.assign(numDescriptorSetLayouts, false);
    givenPushConstants = false;
    pushSets.clear();
    shaderReflection = ShaderReflection();
}

void PipelineBase::setPushDescriptorSet(uint32_t set)
{
    SAIGA_ASSERT(isInitialized() && layoutFromShaders,
                 "PipelineBase::setPushDescriptorSet: for the layout from the shaders (init(base)), before create()");
    // VUID-VkPipelineLayoutCreateInfo-pSetLayouts-00293: one push descriptor set per pipeline layout
    for (uint32_t other = 0; other < pushSets.size(); ++other)
        SAIGA_ASSERT(other == set || !pushSets[other], "PipelineBase::setPushDescriptorSet: set " +
                                                           std::to_string(other) +
                                                           " is the push descriptor set already; a pipeline has only "
                                                           "one push descriptor set");
    if (set >= pushSets.size()) pushSets.resize(set + 1, false);
    pushSets[set] = true;
}

const DescriptorSetLayout& PipelineBase::descriptorSetLayout(uint32_t id) const
{
    SAIGA_ASSERT(id < descriptorSetLayouts.size(), "PipelineBase: no descriptor set " + std::to_string(id));
    return descriptorSetLayouts[id];
}

static bool sameBindings(const DescriptorSetLayout::BindingMapType& a, const DescriptorSetLayout::BindingMapType& b)
{
    if (a.size() != b.size()) return false;
    for (auto& [index, binding] : a)
    {
        auto it = b.find(index);
        if (it == b.end() || it->second.binding != binding.binding ||
            it->second.descriptorType != binding.descriptorType ||
            it->second.descriptorCount != binding.descriptorCount || it->second.stageFlags != binding.stageFlags)
            return false;
    }
    return true;
}

static bool sameImage(const ShaderImage& a, const ShaderImage& b)
{
    return a.dim == b.dim && a.arrayed == b.arrayed && a.multisampled == b.multisampled && a.depth == b.depth &&
           a.sampledType == b.sampledType && a.format == b.format;
}

// The reflected image types of a set's image bindings, by binding (the index of a layout from the shaders)
static std::map<uint32_t, ShaderImage> imagesOf(const ShaderReflection& reflection, uint32_t set)
{
    std::map<uint32_t, ShaderImage> images;
    for (const auto& res : reflection.resources)
        if (res.set == set && !res.isBlock()) images[res.binding] = res.image;
    return images;
}

static bool sameImages(const std::map<uint32_t, ShaderImage>& a, const std::map<uint32_t, ShaderImage>& b)
{
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](const auto& x, const auto& y)
                                              { return x.first == y.first && sameImage(x.second, y.second); });
}

bool PipelineBase::updateLayouts(const ShaderPipelineBase& shaders, bool reloading, bool& changed, std::string* error)
{
    changed = false;
    ShaderReflection merged;
    std::string reason;
    if (!shaders.reflection(merged, &reason))
    {
        // Only SPIR-V without names is not checked: stages that don't fit each other are an error
        bool reflectable = true;
        for (size_t i = 0; const ShaderModule* module = shaders.moduleAt(i); ++i)
            reflectable = reflectable && module->reflectionValid();
        if (!layoutFromShaders && !reflectable)
        {
            // A layout by hand for SPIR-V without names: not checked
            shaderReflection = ShaderReflection();
            return true;
        }
        if (error) *error = (reflectable ? "" : "the layout can't be read from the shaders: ") + reason;
        return false;
    }

    const uint32_t shaderSets = merged.setCount();
    if (!layoutFromShaders && shaderSets > descriptorSetLayouts.size())
    {
        if (error)
            *error = "the shaders use " + std::to_string(shaderSets) + " descriptor sets, the layout has " +
                     std::to_string(descriptorSetLayouts.size());
        return false;
    }
    if (reloading && shaderSets > descriptorSetLayouts.size())
    {
        if (error) *error = "the shaders use a new descriptor set; it needs a new pipeline (create())";
        return false;
    }

    // Check everything before changing anything.
    const uint32_t setCount = std::max<uint32_t>(shaderSets, uint32_t(descriptorSetLayouts.size()));
    for (uint32_t set = 0; set < descriptorSetLayouts.size(); ++set)
    {
        const bool given = !layoutFromShaders || givenSets[set];
        if (given && !checkDescriptorSetLayout(descriptorSetLayouts[set].getBindings(), merged, set, &reason))
        {
            if (error) *error = (layoutFromShaders ? "the given set: " : "") + reason;
            return false;
        }
    }
    if (!layoutFromShaders || givenPushConstants)
    {
        // Per stage: a stage may use another part of the push constants than the others.
        for (size_t i = 0; const ShaderModule* module = shaders.moduleAt(i); ++i)
        {
            if (!checkPushConstantRanges(pushConstantRanges, module->reflection(), &reason))
            {
                if (error) *error = reason;
                return false;
            }
        }
    }

    // A raw descriptor set (createRawDescriptorSet) can't be allocated again with the new layout like a DescriptorSet
    // (DescriptorSet::refresh): its set keeps the layout.
    if (layoutFromShaders && reloading)
    {
        for (uint32_t set = 0; set < descriptorSetLayouts.size(); ++set)
        {
            if (givenSets[set] || !rawSets[set] || !descriptorSetLayouts[set].is_created()) continue;
            if (!sameBindings(descriptorSetLayouts[set].getBindings(), descriptorBindings(merged, set)))
            {
                if (error)
                    *error = "the layout of set " + std::to_string(set) +
                             " changes, but it has raw descriptor sets, which can't follow";
                return false;
            }
            // Nor can it get the default descriptor of another image type (sampler2D -> samplerCube)
            if (!sameImages(descriptorSetLayouts[set].getImages(), imagesOf(merged, set)))
            {
                if (error)
                    *error = "the image type of a binding of set " + std::to_string(set) +
                             " changes, but it has raw descriptor sets, which can't follow";
                return false;
            }
        }
    }

    if (layoutFromShaders)
    {
        if (setCount > descriptorSetLayouts.size())
        {
            descriptorSetLayouts.resize(setCount);
            givenSets.resize(setCount, false);
            rawSets.resize(setCount, false);
        }
        for (uint32_t set = 0; set < setCount; ++set)
        {
            if (givenSets[set]) continue;
            auto bindings = descriptorBindings(merged, set);
            auto& layout  = descriptorSetLayouts[set];
            if (!layout.is_created())
            {
                for (auto& [index, binding] : bindings) layout.addBinding(index, binding);
                layout.setPushDescriptor(set < pushSets.size() && pushSets[set]);
                layout.create(base);
                changed = true;
            }
            else if (!sameBindings(layout.getBindings(), bindings))
            {
                layout.recreate(std::move(bindings));
                changed = true;
            }
        }
        if (!givenPushConstants)
        {
            auto ranges = shaderPushConstantRanges(merged);
            if (ranges != pushConstantRanges)
            {
                pushConstantRanges = ranges;
                changed            = true;
            }
        }
    }

    // The names for DescriptorSet::assign(name, ...)
    for (uint32_t set = 0; set < descriptorSetLayouts.size(); ++set)
    {
        auto& layout                                 = descriptorSetLayouts[set];
        const std::map<std::string, uint32_t> before = layout.getNames();
        const std::map<uint32_t, ShaderImage> imagesBefore = layout.getImages();
        // A given set keeps the names it came with (e.g. of all shaders that use a shared set)
        if (layoutFromShaders && !givenSets[set]) layout.clearNames();
        if (layoutFromShaders && !givenSets[set]) layout.clearImages();
        for (const auto& res : merged.resources)
        {
            if (res.set != set) continue;
            for (const auto& [index, binding] : layout.getBindings())
            {
                if (binding.binding != res.binding) continue;
                layout.setName(res.name, index);
                if (res.isBlock()) layout.setName(res.block.blockName, index);
                if (!res.isBlock()) layout.setImage(index, res.image);
            }
        }
        // Resources that swapped bindings of the same type: the same Vulkan layout, but the sets must map again. An
        // image binding of another image type (sampler2D -> samplerCube) needs another default descriptor.
        const bool imagesChanged = !sameImages(imagesBefore, layout.getImages());
        if (reloading && layout.is_created() && (layout.getNames() != before || imagesChanged)) layout.namesChanged();
    }
    shaderReflection = std::move(merged);
    return true;
}

void PipelineBase::prepareLayouts(const ShaderPipelineBase& shaders)
{
    bool changed = false;
    std::string error;
    // Not inside the assertion: SAIGA_ASSERT doesn't evaluate its expression without SAIGA_ASSERTS.
    const bool fits = updateLayouts(shaders, false, changed, &error);
    SAIGA_ASSERT(fits, "PipelineBase::create: " + error);
    uint32_t pushLayouts = 0;
    for (uint32_t set = 0; set < descriptorSetLayouts.size(); ++set)
    {
        if (!descriptorSetLayouts[set].isPushDescriptor()) continue;
        pushLayouts++;
        SAIGA_ASSERT(base->pushDescriptors,
                     "PipelineBase::create: set " + std::to_string(set) +
                         " is a push descriptor set, but the device has no VK_KHR_push_descriptor");
    }
    // Also with given layouts (VUID-VkPipelineLayoutCreateInfo-pSetLayouts-00293)
    SAIGA_ASSERT(pushLayouts <= 1, "PipelineBase::create: " + std::to_string(pushLayouts) +
                                       " push descriptor sets; a pipeline has only one push descriptor set");
    createPipelineLayout();
}

void PipelineBase::applyReload(const ShaderPipelineBase& shaders,
                               const std::function<vk::Pipeline(vk::PipelineLayout)>& make)
{
    bool changed = false;
    std::string error;
    if (!updateLayouts(shaders, true, changed, &error))
    {
        std::cout << "Reloaded shaders don't fit the pipeline: " << error << ". Keeping the previous pipeline."
                  << std::endl;
        return;
    }
    if (changed) createPipelineLayout();
    // The old pipeline is destroyed when the frames in flight are done with it.
    replacePipeline(make(pipelineLayout));
}

uint32_t PipelineBase::bindingOf(const std::string& name) const
{
    const ShaderResource* res = shaderReflection.resource(name);
    SAIGA_ASSERT(res, "PipelineBase::bindingOf: the shaders have no resource '" + name + "'");
    return res->binding;
}

bool PipelineBase::blockSizeMatches(const std::string& name, size_t bytes, std::string* error) const
{
    const ShaderBlock* block = nullptr;
    if (const ShaderResource* res = shaderReflection.resource(name); res && res->isBlock()) block = &res->block;
    if (!block && shaderReflection.pushConstants &&
        (shaderReflection.pushConstants->block.blockName == name || shaderReflection.pushConstants->name == name))
        block = &shaderReflection.pushConstants->block;
    if (!block)
    {
        if (error) *error = "the shaders have no block '" + name + "'";
        return false;
    }
    const size_t rounded = (block->size + 15) / 16 * 16;
    if (bytes < block->size || bytes > rounded)
    {
        if (error)
            *error = "the block '" + name + "' has " + std::to_string(block->size) +
                     " bytes in the shaders, the struct " + std::to_string(bytes);
        return false;
    }
    return true;
}

void PipelineBase::checkBlockSize(const std::string& name, size_t bytes) const
{
    std::string error;
    SAIGA_ASSERT(blockSizeMatches(name, bytes, &error), "PipelineBase::checkBlockSize: " + error);
}

void PipelineBase::pushConstantBytes(vk::CommandBuffer cmd, const void* data, size_t size, size_t offset)
{
    // Vulkan needs every byte pushed with exactly the stages of the ranges that contain it: one command per part of
    // the bytes with the same stages.
    std::vector<size_t> cuts = {offset, offset + size};
    for (const auto& r : pushConstantRanges)
        for (size_t p : {size_t(r.offset), size_t(r.offset + r.size)})
            if (p > offset && p < offset + size) cuts.push_back(p);
    std::sort(cuts.begin(), cuts.end());
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());

    auto stagesOf = [&](size_t begin, size_t end)
    {
        vk::ShaderStageFlags stages;
        for (const auto& r : pushConstantRanges)
            if (r.offset <= begin && end <= r.offset + r.size) stages |= r.stageFlags;
        return stages;
    };
    const auto* bytes = static_cast<const uint8_t*>(data);
    size_t begin      = offset;
    vk::ShaderStageFlags stages;
    for (size_t i = 0; i + 1 < cuts.size(); ++i)
    {
        const vk::ShaderStageFlags part = stagesOf(cuts[i], cuts[i + 1]);
        if (!part)
        {
            // A C++ struct may end with padding the shaders don't declare (to 16 bytes): not pushed
            SAIGA_ASSERT(cuts[i + 1] == offset + size && cuts[i + 1] - cuts[i] < 16,
                         "PipelineBase::pushConstant: the bytes " + std::to_string(cuts[i]) + " to " +
                             std::to_string(cuts[i + 1]) + " are not in the push constant ranges");
            if (stages) cmd.pushConstants(pipelineLayout, stages, begin, cuts[i] - begin, bytes + (begin - offset));
            return;
        }
        if (part != stages && stages)
        {
            cmd.pushConstants(pipelineLayout, stages, begin, cuts[i] - begin, bytes + (begin - offset));
            begin = cuts[i];
        }
        stages = part;
    }
    if (stages) cmd.pushConstants(pipelineLayout, stages, begin, offset + size - begin, bytes + (begin - offset));
}

void PipelineBase::destroy()
{
    if (!device) return;
    VLOG(3) << "Destroying pipeline " << pipeline;

    // Command buffers in flight may still use the pipeline and its layouts. The lambda gets copies of the layouts
    // (they share the handle, only the copies are destroyed): the descriptor sets created from them point to the
    // elements of descriptorSetLayouts, which stay valid as long as this object.
    replacePipeline(nullptr);
    auto dev     = device;
    auto layout  = pipelineLayout;
    auto layouts = descriptorSetLayouts;
    base->deferDelete(
        [dev, layout, layouts]() mutable
        {
            if (layout) dev.destroyPipelineLayout(layout);
            for (auto& l : layouts) l.destroy();
        });

    pipeline       = nullptr;
    pipelineLayout = nullptr;
    pushConstantRanges.clear();
    device = nullptr;
}

void PipelineBase::replacePipeline(vk::Pipeline newPipeline)
{
    if (pipeline)
    {
        auto dev         = device;
        auto old         = pipeline;
        auto oldLayout   = pooledLayout;
        auto key         = pooledKey;
        VulkanBase* pool = base;
        base->deferDelete(
            [dev, old, oldLayout, key, pool]()
            {
                if (oldLayout)
                    pool->returnPooledPipeline(key, old, oldLayout);
                else
                    dev.destroyPipeline(old);
            });
    }
    pipeline     = newPipeline;
    pooledLayout = nullptr;
    pooledKey.clear();
}

void PipelineBase::setPipeline(const std::string& key, const std::function<vk::Pipeline(vk::PipelineLayout)>& make)
{
    if (key.empty())
    {
        replacePipeline(make(pipelineLayout));
        return;
    }
    vk::Pipeline p;
    vk::PipelineLayout l;
    if (!base->takePooledPipeline(key, p, l))
    {
        l = newPipelineLayout();
        p = make(l);
    }
    replacePipeline(p);
    pooledLayout = l;
    pooledKey    = key;
}

void PipelineBase::writeLayoutKey(std::string& key) const
{
    auto raw = [&](uint64_t v) { key.append(reinterpret_cast<const char*>(&v), sizeof(v)); };
    raw(descriptorSetLayouts.size());
    for (const DescriptorSetLayout& l : descriptorSetLayouts)
    {
        raw(l.isPushDescriptor() ? 1 : 0);
        raw(l.getBindings().size());
        for (const auto& [index, b] : l.getBindings())
        {
            raw(index);
            raw(b.binding);
            raw(uint64_t(b.descriptorType));
            raw(b.descriptorCount);
            raw(uint64_t(VkShaderStageFlags(b.stageFlags)));
            // Immutable samplers by handle (another scene's samplers: no reuse)
            raw(b.pImmutableSamplers ? 1 : 0);
            if (b.pImmutableSamplers)
                for (uint32_t i = 0; i < b.descriptorCount; ++i)
                    raw(uint64_t(reinterpret_cast<uintptr_t>(static_cast<VkSampler>(b.pImmutableSamplers[i]))));
        }
    }
    raw(pushConstantRanges.size());
    for (const auto& r : pushConstantRanges)
    {
        raw(uint64_t(VkShaderStageFlags(r.stageFlags)));
        raw(r.offset);
        raw(r.size);
    }
}

vk::DescriptorSet PipelineBase::createRawDescriptorSet(uint32_t id)
{
    SAIGA_ASSERT(isInitialized());
    SAIGA_ASSERT(id >= 0 && id < descriptorSetLayouts.size());
    rawSets[id] = true;
    return descriptorSetLayouts[id].createRawDescriptorSet();
}

StaticDescriptorSet PipelineBase::createDescriptorSet(uint32_t id)
{
    SAIGA_ASSERT(isInitialized());
    SAIGA_ASSERT(id >= 0 && id < descriptorSetLayouts.size());
    return descriptorSetLayouts[id].createDescriptorSet();
}

DynamicDescriptorSet PipelineBase::createDynamicDescriptorSet(uint32_t id)
{
    SAIGA_ASSERT(isInitialized());
    SAIGA_ASSERT(id >= 0 && id < descriptorSetLayouts.size());
    return descriptorSetLayouts[id].createDynamicDescriptorSet();
}

bool PipelineBase::bind(vk::CommandBuffer cmd)
{
    if (!checkShader()) return false;
    cmd.bindPipeline(type, pipeline);
    // The bindings a draw doesn't push must still be valid.
    for (uint32_t set = 0; set < descriptorSetLayouts.size(); ++set)
    {
        const auto& layout = descriptorSetLayouts[set];
        if (!layout.is_created() || !layout.isPushDescriptor()) continue;
        DefaultDescriptors::Writes defaults;
        base->defaultDescriptors().writes(layout, nullptr, defaults);
        if (defaults.writes.empty()) continue;
        base->cmdPushDescriptorSet(cmd, VkPipelineBindPoint(type), pipelineLayout, set,
                                   uint32_t(defaults.writes.size()),
                                   reinterpret_cast<const VkWriteDescriptorSet*>(defaults.writes.data()));
    }
    return true;
}

std::pair<uint32_t, uint32_t> PipelineBase::pushTarget(const std::string& name, vk::DescriptorType& type) const
{
    const ShaderResource* res = shaderReflection.resource(name);
    SAIGA_ASSERT(res, "PipelineBase::push: the shaders have no resource '" + name + "'");
    SAIGA_ASSERT(res->set < descriptorSetLayouts.size() && descriptorSetLayouts[res->set].isPushDescriptor(),
                 "PipelineBase::push: '" + name + "' is in set " + std::to_string(res->set) +
                     ", which is no push descriptor set (setPushDescriptorSet)");
    const auto& layout = descriptorSetLayouts[res->set];
    for (const auto& [index, binding] : layout.getBindings())
    {
        if (binding.binding != res->binding) continue;
        type = binding.descriptorType;
        return {res->set, index};
    }
    SAIGA_EXIT_ERROR("PipelineBase::push: the layout has no binding for '" + name + "'");
    return {0, 0};
}

void PipelineBase::pushWrite(vk::CommandBuffer cmd, uint32_t set, const vk::WriteDescriptorSet& write)
{
    base->cmdPushDescriptorSet(cmd, VkPipelineBindPoint(type), pipelineLayout, set, 1,
                               reinterpret_cast<const VkWriteDescriptorSet*>(&write));
}

void PipelineBase::pushImage(vk::CommandBuffer cmd, const std::string& name, const vk::DescriptorImageInfo& info,
                             uint32_t arrayElement)
{
    vk::DescriptorType descriptorType;
    auto [set, index] = pushTarget(name, descriptorType);
    const auto& b     = descriptorSetLayouts[set].getBindingForIndex(index);
    const bool isImage =
        descriptorType == vk::DescriptorType::eCombinedImageSampler ||
        descriptorType == vk::DescriptorType::eSampledImage || descriptorType == vk::DescriptorType::eStorageImage ||
        descriptorType == vk::DescriptorType::eSampler || descriptorType == vk::DescriptorType::eInputAttachment;
    SAIGA_ASSERT(isImage, "PipelineBase::pushImage: '" + name + "' is a " + vk::to_string(descriptorType));
    SAIGA_ASSERT(arrayElement < b.descriptorCount, "PipelineBase::pushImage: element " + std::to_string(arrayElement) +
                                                       " of '" + name + "' is past its array");
    vk::WriteDescriptorSet write(nullptr, b.binding, arrayElement, 1, descriptorType, &info);
    pushWrite(cmd, set, write);
}

void PipelineBase::pushTexture(vk::CommandBuffer cmd, const std::string& name, Texture* texture, uint32_t arrayElement)
{
    SAIGA_ASSERT(texture && texture->memoryLocation, "PipelineBase::pushTexture: no texture for '" + name + "'");
    pushImage(cmd, name, texture->getDescriptorInfo(), arrayElement);
}

void PipelineBase::pushTexture(vk::CommandBuffer cmd, const std::string& name, Texture* texture, const Sampler& sampler,
                               uint32_t arrayElement)
{
    SAIGA_ASSERT(texture && texture->memoryLocation, "PipelineBase::pushTexture: no texture for '" + name + "'");
    pushImage(cmd, name, texture->getDescriptorInfo(sampler), arrayElement);
}

void PipelineBase::pushBuffer(vk::CommandBuffer cmd, const std::string& name, const vk::DescriptorBufferInfo& info)
{
    vk::DescriptorType descriptorType;
    auto [set, index] = pushTarget(name, descriptorType);
    SAIGA_ASSERT(
        descriptorType == vk::DescriptorType::eUniformBuffer || descriptorType == vk::DescriptorType::eStorageBuffer,
        "PipelineBase::pushBuffer: '" + name + "' is a " + vk::to_string(descriptorType));
    const auto& b = descriptorSetLayouts[set].getBindingForIndex(index);
    vk::WriteDescriptorSet write(nullptr, b.binding, 0, 1, descriptorType, nullptr, &info);
    pushWrite(cmd, set, write);
}

void PipelineBase::pushBuffer(vk::CommandBuffer cmd, const std::string& name, Buffer& buffer)
{
    pushBuffer(cmd, name, buffer.createInfo());
}

void PipelineBase::pushUniforms(vk::CommandBuffer cmd, const std::string& name, const void* data, size_t size)
{
    pushBuffer(cmd, name, base->frameUniforms().upload(data, size).info());
}

void PipelineBase::pushUniforms(vk::CommandBuffer cmd, const std::string& name, const ShaderBlockData& data)
{
    pushUniforms(cmd, name, data.data(), data.size());
}

ShaderBlockData PipelineBase::blockData(const std::string& name) const
{
    if (const ShaderResource* res = shaderReflection.resource(name); res && res->isBlock())
        return ShaderBlockData(res->block);
    const auto& pc = shaderReflection.pushConstants;
    SAIGA_ASSERT(pc && (pc->name == name || pc->block.blockName == name),
                 "PipelineBase::blockData: the shaders have no block '" + name + "'");
    return ShaderBlockData(pc->block);
}

void PipelineBase::pushConstants(vk::CommandBuffer cmd, const ShaderBlockData& data)
{
    // The block's bytes from its first member (a stage's range may start after 0)
    auto ranges = shaderPushConstantRanges(shaderReflection);
    SAIGA_ASSERT(!ranges.empty(), "PipelineBase::pushConstants: the shaders have no push constants");
    const size_t begin = ranges.front().offset;
    SAIGA_ASSERT(data.size() > begin, "PipelineBase::pushConstants: the data is not of the push constant block");
    pushConstantBytes(cmd, static_cast<const uint8_t*>(data.data()) + begin, data.size() - begin, begin);
}



void PipelineBase::pushConstant(vk::CommandBuffer cmd, vk::ShaderStageFlags stage, size_t size, const void* data,
                                size_t offset)
{
    cmd.pushConstants(pipelineLayout, stage, offset, size, data);
}

void PipelineBase::addDescriptorSetLayout(const DescriptorSetLayout& layout, uint32_t id)
{
    SAIGA_ASSERT(isInitialized());
    if (layoutFromShaders && id >= descriptorSetLayouts.size())
    {
        descriptorSetLayouts.resize(id + 1);
        givenSets.resize(id + 1, false);
        rawSets.resize(id + 1, false);
    }
    SAIGA_ASSERT(id >= 0 && id < descriptorSetLayouts.size());

    SAIGA_ASSERT(!layout.is_created(), "Creation must not be done beforehand");

    descriptorSetLayouts[id] = layout;

    descriptorSetLayouts[id].create(base);
    givenSets[id] = true;
}

void PipelineBase::addPushConstantRange(vk::PushConstantRange pcr)
{
    SAIGA_ASSERT(isInitialized());
    pushConstantRanges.push_back(pcr);
    givenPushConstants = true;
}



vk::PipelineLayout PipelineBase::newPipelineLayout() const
{
    std::vector<vk::DescriptorSetLayout> layouts(descriptorSetLayouts.size());

    std::transform(descriptorSetLayouts.begin(), descriptorSetLayouts.end(), layouts.begin(),
                   [](auto& entry) { return static_cast<vk::DescriptorSetLayout>(entry); });
    vk::PipelineLayoutCreateInfo pPipelineLayoutCreateInfo(vk::PipelineLayoutCreateFlags(), layouts.size(),
                                                           layouts.data(), pushConstantRanges.size(),
                                                           pushConstantRanges.data());
    vk::PipelineLayout l = device.createPipelineLayout(pPipelineLayoutCreateInfo);
    SAIGA_ASSERT(l);
    return l;
}

void PipelineBase::createPipelineLayout()
{
    SAIGA_ASSERT(isInitialized());
    if (pipelineLayout)
    {
        // create() called again
        auto dev = device;
        auto old = pipelineLayout;
        base->deferDelete([dev, old]() { dev.destroyPipelineLayout(old); });
    }
    pipelineLayout = newPipelineLayout();
}


}  // namespace Vulkan
}  // namespace Saiga
