//
// Created by Peter Eichinger on 2019-03-04.
//

#pragma once
#include "saiga/core/rendering/ShaderReflection.h"
#include "saiga/vulkan/svulkan.h"

#include "DescriptorSet.h"

#include <exception>
#include <map>
#include <optional>
#include <set>
#include <string>
namespace Saiga::Vulkan
{
struct VulkanBase;

/**
 * The bindings of a descriptor set layout and (after create()) the vk::DescriptorSetLayout handle.
 *
 * The handle is not owned in the RAII sense: there is no destructor, destroy() must be called explicitly and is
 * idempotent. A copy shares the handle, so destroy() must be called on exactly one of the copies (PipelineBase copies
 * the layouts into a deferred deletion and destroys them there).
 */
class SAIGA_VULKAN_API DescriptorSetLayout
{
   public:
    using BindingMapType  = std::map<uint32_t, vk::DescriptorSetLayoutBinding>;
    using BindingMapEntry = BindingMapType::value_type;

   private:
    VulkanBase* base = nullptr;
    BindingMapType bindings;
    vk::DescriptorSetLayout layout = nullptr;
    // The names of the shaders' resources: the index of their binding
    std::map<std::string, uint32_t> names;
    // The image types of the shaders' image bindings, for their default descriptors
    std::map<uint32_t, ShaderImage> images;
    bool pushDescriptor       = false;
    uint64_t layoutGeneration = 0;

    // A new set with the default descriptors (DefaultDescriptors) in all bindings
    vk::DescriptorSet allocateSet();

   public:
    void destroy();

    DescriptorSetLayout();
    DescriptorSetLayout(std::initializer_list<BindingMapEntry> bindings);
    void addBinding(uint32_t index, vk::DescriptorSetLayoutBinding binding);
    void create(VulkanBase* base);

    inline bool is_created() const { return static_cast<bool>(layout); }
    const BindingMapType& getBindings() const { return bindings; }

    // The resources of the shaders by name (filled by the pipelines that reflect their shaders, see
    // PipelineBase::init), for DescriptorSet::assign(name, ...).
    void setName(const std::string& name, uint32_t index) { names[name] = index; }
    void clearNames() { names.clear(); }
    std::optional<uint32_t> indexOf(const std::string& name) const
    {
        auto it = names.find(name);
        return it == names.end() ? std::nullopt : std::optional<uint32_t>(it->second);
    }
    const std::map<std::string, uint32_t>& getNames() const { return names; }

    // The image type the shaders declare for the binding of index (set by the pipelines that reflect their shaders),
    // nullptr if unknown
    void setImage(uint32_t index, const ShaderImage& image) { images[index] = image; }
    void clearImages() { images.clear(); }
    const std::map<uint32_t, ShaderImage>& getImages() const { return images; }
    const ShaderImage* imageOf(uint32_t index) const
    {
        auto it = images.find(index);
        return it == images.end() ? nullptr : &it->second;
    }

    /**
     * A push descriptor set (VK_KHR_push_descriptor, see PipelineBase::setPushDescriptorSet): its descriptors are
     * pushed with the commands instead of written to descriptor sets, so it has none. Set before create().
     */
    void setPushDescriptor(bool push);
    bool isPushDescriptor() const { return pushDescriptor; }

    /**
     * Replaces the bindings of a created layout (a shader reload that changed them). The old layout is destroyed once
     * the frames in flight are done with it; generation() changes, so the descriptor sets of the layout are created
     * again when they are bound next (see DescriptorSet::refresh).
     */
    void recreate(BindingMapType newBindings);
    uint64_t generation() const { return layoutGeneration; }
    // The same layout with other names (a reload that swapped resources of the same type) or image types: the
    // descriptor sets map their resources assigned by name again and get the new default descriptors
    // (DescriptorSet::refresh).
    void namesChanged() { layoutGeneration++; }

    vk::DescriptorSet createRawDescriptorSet();
    StaticDescriptorSet createDescriptorSet();
    DynamicDescriptorSet createDynamicDescriptorSet();

    inline operator vk::DescriptorSetLayout() const
    {
        SAIGA_ASSERT(layout);
        return layout;
    }

    inline const vk::DescriptorSetLayoutBinding& getBindingForIndex(uint32_t index) const { return bindings.at(index); }

    /**
     * A new set with the same descriptors as set, except for the bindings with the given indices: these are left
     * unwritten and must be written by the caller. A descriptor whose image, view, sampler or buffer was destroyed
     * (e.g. of a resource the defragmenter moved) must not be copied.
     */
    vk::DescriptorSet createDuplicateSet(vk::DescriptorSet set, const std::set<uint32_t>& skipIndices = {})
    {
        auto duplicate = base->descriptorPool.allocateDescriptorSet(layout);

        std::vector<vk::CopyDescriptorSet> copies;
        for (auto& binding : bindings)
        {
            if (skipIndices.count(binding.first)) continue;
            copies.emplace_back(set, binding.second.binding, 0, duplicate, binding.second.binding, 0,
                                binding.second.descriptorCount);
        }

        if (!copies.empty()) base->device.updateDescriptorSets(nullptr, copies);

        return duplicate;
    }

    inline vk::WriteDescriptorSet getWriteForBinding(uint32_t index, vk::DescriptorSet set,
                                                     const vk::DescriptorImageInfo& imageInfo) const
    {
        auto binding = getBindingForIndex(index);

        return {set, binding.binding, 0, 1, binding.descriptorType, &imageInfo};
    }

    inline vk::WriteDescriptorSet getWriteForBinding(uint32_t index, vk::DescriptorSet set,
                                                     const vk::DescriptorBufferInfo& bufferInfo) const
    {
        auto binding = getBindingForIndex(index);

        return {set, binding.binding, 0, 1, binding.descriptorType, nullptr, &bufferInfo};
    }
};

}  // namespace Saiga::Vulkan
