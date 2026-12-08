/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "DescriptorSet.h"

#include "DescriptorSetLayout.h"

#include <optional>

namespace Saiga::Vulkan
{
DescriptorSet::DescriptorSet(VulkanBase* _base, DescriptorSetLayout* _layout, vk::DescriptorSet _descriptorSet)
    : base(_base), layout(_layout), descriptorSet(_descriptorSet)
{
    if (layout) layoutGeneration = layout->generation();
}

uint32_t DescriptorSet::indexOf(const std::string& name) const
{
    SAIGA_ASSERT(layout);
    auto index = layout->indexOf(name);
    SAIGA_ASSERT(index, "DescriptorSet::assign: the shaders have no resource '" + name + "' in this set");
    return *index;
}

void DescriptorSet::assign(const std::string& name, Buffer* buffer)
{
    refresh();
    const uint32_t index = indexOf(name);
    assign(index, buffer);
    assigned_names[index] = name;
}

void DescriptorSet::assign(const std::string& name, Texture* texture)
{
    refresh();
    const uint32_t index = indexOf(name);
    assign(index, texture);
    assigned_names[index] = name;
}

void DescriptorSet::assign(const std::string& name, Texture* texture, const Sampler& sampler)
{
    refresh();
    const uint32_t index = indexOf(name);
    assign(index, texture, sampler);
    assigned_names[index] = name;
}

void DescriptorSet::refresh()
{
    if (!descriptorSet || !layout || layout->generation() == layoutGeneration) return;

    // A resource assigned by name goes to the binding of that name in the new layout (it may have moved).
    auto newIndex = [&](uint32_t index) -> std::optional<uint32_t>
    {
        auto name = assigned_names.find(index);
        return name == assigned_names.end() ? std::optional<uint32_t>(index) : layout->indexOf(name->second);
    };
    std::map<uint32_t, AssignedTexture> textures;
    std::map<uint32_t, std::pair<Buffer*, TimePoint>> buffers;
    std::map<uint32_t, std::string> names;
    for (auto& [index, entry] : assigned_textures)
    {
        if (auto to = newIndex(index))
        {
            textures[*to] = entry;
            if (assigned_names.count(index)) names[*to] = assigned_names[index];
        }
    }
    for (auto& [index, entry] : assigned_buffers)
    {
        if (auto to = newIndex(index))
        {
            buffers[*to] = entry;
            if (assigned_names.count(index)) names[*to] = assigned_names[index];
        }
    }
    assigned_textures = std::move(textures);
    assigned_buffers  = std::move(buffers);
    assigned_names    = std::move(names);

    auto newSet       = layout->createRawDescriptorSet();
    const auto& binds = layout->getBindings();
    auto exists       = [&](uint32_t index, bool image)
    {
        auto it = binds.find(index);
        if (it == binds.end()) return false;
        auto t             = it->second.descriptorType;
        const bool isImage = t == vk::DescriptorType::eCombinedImageSampler || t == vk::DescriptorType::eSampledImage ||
                             t == vk::DescriptorType::eStorageImage || t == vk::DescriptorType::eInputAttachment;
        return isImage == image;
    };
    for (auto it = assigned_textures.begin(); it != assigned_textures.end();)
    {
        auto& entry = it->second;
        if (!exists(it->first, true) || !entry.texture->memoryLocation)
        {
            assigned_names.erase(it->first);
            it = assigned_textures.erase(it);
            continue;
        }
        entry.time = entry.texture->memoryLocation->modifiedTime();
        auto info  = entry.texture->getDescriptorInfo();
        if (entry.sampler) info.sampler = entry.sampler;
        base->device.updateDescriptorSets(layout->getWriteForBinding(it->first, newSet, info), nullptr);
        ++it;
    }
    for (auto it = assigned_buffers.begin(); it != assigned_buffers.end();)
    {
        auto& [buffer, time] = it->second;
        if (!exists(it->first, false) || !buffer->memoryLocation())
        {
            assigned_names.erase(it->first);
            it = assigned_buffers.erase(it);
            continue;
        }
        time      = buffer->memoryLocation()->modifiedTime();
        auto info = buffer->createInfo();
        base->device.updateDescriptorSets(layout->getWriteForBinding(it->first, newSet, info), nullptr);
        ++it;
    }
    release();
    descriptorSet    = newSet;
    layoutGeneration = layout->generation();
}

void DescriptorSet::assign(uint32_t index, Buffer* buffer)
{
    // A set of a layout that changed (shader reload) is allocated again first.
    refresh();
    SAIGA_ASSERT(descriptorSet && layout && buffer && buffer->memoryLocation());
    auto binding = layout->getBindingForIndex(index);
    auto time    = Clock::now();
    auto info    = buffer->createInfo();
    base->device.updateDescriptorSets(
        {vk::WriteDescriptorSet{descriptorSet, binding.binding, 0, 1, binding.descriptorType, nullptr, &info, nullptr}},
        nullptr);
    assigned_buffers[index] = std::make_pair(buffer, time);
    assigned_names.erase(index);
    assigned_textures.erase(index);
}

void DescriptorSet::assign(uint32_t index, Texture* texture)
{
    refresh();
    SAIGA_ASSERT(descriptorSet && layout && texture && texture->memoryLocation);
    auto binding = layout->getBindingForIndex(index);
    auto time    = Clock::now();
    auto info    = texture->getDescriptorInfo();
    base->device.updateDescriptorSets(
        {vk::WriteDescriptorSet{descriptorSet, binding.binding, 0, 1, binding.descriptorType, &info, nullptr, nullptr}},
        nullptr);
    assigned_textures[index] = AssignedTexture{texture, nullptr, time};
    assigned_names.erase(index);
    assigned_buffers.erase(index);
}

void DescriptorSet::assign(uint32_t index, Texture* texture, const Sampler& sampler)
{
    refresh();
    SAIGA_ASSERT(descriptorSet && layout && texture && texture->memoryLocation);
    auto binding = layout->getBindingForIndex(index);
    auto time    = Clock::now();
    auto info    = texture->getDescriptorInfo(sampler);
    base->device.updateDescriptorSets(
        {vk::WriteDescriptorSet{descriptorSet, binding.binding, 0, 1, binding.descriptorType, &info, nullptr, nullptr}},
        nullptr);
    assigned_textures[index] = AssignedTexture{texture, sampler, time};
    assigned_names.erase(index);
    assigned_buffers.erase(index);
}

void DescriptorSet::release()
{
    // The pool is gone after VulkanBase::destroy().
    if (base && base->device && descriptorSet)
    {
        VLOG(3) << "~DescriptorSet(): " << descriptorSet;
        // Command buffers in flight may still use the set (VUID-vkFreeDescriptorSets-pDescriptorSets-00309).
        auto pool = &base->descriptorPool;
        auto set  = descriptorSet;
        base->deferDelete([pool, set]() { pool->freeDescriptorSet(set); });
    }
    descriptorSet = nullptr;
}

DescriptorSet::~DescriptorSet()
{
    release();
}

DescriptorSet::DescriptorSet(DescriptorSet&& other) noexcept
    : base(other.base),
      layout(other.layout),
      descriptorSet(other.descriptorSet),
      layoutGeneration(other.layoutGeneration),
      assigned_textures(std::move(other.assigned_textures)),
      assigned_buffers(std::move(other.assigned_buffers)),
      assigned_names(std::move(other.assigned_names))
{
    other.base          = nullptr;
    other.layout        = nullptr;
    other.descriptorSet = nullptr;
    other.assigned_textures.clear();
    other.assigned_buffers.clear();
    other.assigned_names.clear();
}

DescriptorSet& DescriptorSet::operator=(DescriptorSet&& other) noexcept
{
    if (this != &other)
    {
        release();

        base              = other.base;
        layout            = other.layout;
        descriptorSet     = other.descriptorSet;
        layoutGeneration  = other.layoutGeneration;
        assigned_textures = std::move(other.assigned_textures);
        assigned_buffers  = std::move(other.assigned_buffers);
        assigned_names    = std::move(other.assigned_names);

        other.base          = nullptr;
        other.layout        = nullptr;
        other.descriptorSet = nullptr;
        other.assigned_textures.clear();
        other.assigned_buffers.clear();
        other.assigned_names.clear();
    }

    return *this;
}

void DynamicDescriptorSet::update()
{
    if (!descriptorSet) return;

    bool moved = false;
    for (auto& entry : assigned_textures)
    {
        auto& location = entry.second.texture->memoryLocation;
        if (location && location->modifiedTime() > entry.second.time) moved = true;
    }
    for (auto& entry : assigned_buffers)
    {
        auto* location = entry.second.first->memoryLocation();
        if (location && location->modifiedTime() > entry.second.second) moved = true;
    }
    if (!moved) return;

    // The current set may be used by frames in flight, so it is not updated in place. The assigned resources are
    // written again instead of copied: the old set still refers to the image, view, sampler or buffer a moved
    // resource had before, which may be destroyed already.
    std::set<uint32_t> assigned;
    for (auto& entry : assigned_textures) assigned.insert(entry.first);
    for (auto& entry : assigned_buffers) assigned.insert(entry.first);
    vk::DescriptorSet new_set = layout->createDuplicateSet(descriptorSet, assigned);

    for (auto& entry : assigned_textures)
    {
        auto& texture = entry.second.texture;
        if (!texture->memoryLocation) continue;

        // The time before the handles are read: a move in between is detected by the next update.
        entry.second.time = texture->memoryLocation->modifiedTime();
        auto info         = texture->getDescriptorInfo();
        if (entry.second.sampler) info.sampler = entry.second.sampler;
        base->device.updateDescriptorSets(layout->getWriteForBinding(entry.first, new_set, info), nullptr);
    }

    for (auto& entry : assigned_buffers)
    {
        auto& [buffer, time] = entry.second;
        auto* location       = buffer->memoryLocation();
        if (!location) continue;

        time      = location->modifiedTime();
        auto info = buffer->createInfo();
        base->device.updateDescriptorSets(layout->getWriteForBinding(entry.first, new_set, info), nullptr);
    }

    // Free the old set once the frames that may use it have completed.
    release();
    descriptorSet = new_set;
}
}  // namespace Saiga::Vulkan
