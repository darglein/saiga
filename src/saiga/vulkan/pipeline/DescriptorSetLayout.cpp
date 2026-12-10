//
// Created by Peter Eichinger on 2019-03-04.
//

#include "DescriptorSetLayout.h"

#include "saiga/core/util/assert.h"
#include "saiga/vulkan/Base.h"

#include "DefaultDescriptors.h"

namespace Saiga::Vulkan
{
DescriptorSetLayout::DescriptorSetLayout() : base(nullptr) {}

DescriptorSetLayout::DescriptorSetLayout(std::initializer_list<DescriptorSetLayout::BindingMapEntry> bindings)
    : base(nullptr)
{
    for (auto& entry : bindings)
    {
        addBinding(entry.first, entry.second);
    }
}

void DescriptorSetLayout::addBinding(uint32_t index, vk::DescriptorSetLayoutBinding binding)
{
    if (layout)
    {
        throw std::logic_error("If layout was created another binding cannot be added. Destroy it first.");
    }
    auto found = std::find_if(bindings.begin(), bindings.end(), [=](const auto& entry)
                              { return entry.first == index || entry.second.binding == binding.binding; });

    if (found != bindings.end())
    {
        throw std::invalid_argument("Binding for this index or location already exists");
    }

    bindings.emplace(index, binding);
}

void DescriptorSetLayout::destroy()
{
    if (layout && base && base->device)
    {
        base->device.destroy(layout);
        layout = nullptr;
    }
}


void DescriptorSetLayout::setPushDescriptor(bool push)
{
    SAIGA_ASSERT(!layout, "DescriptorSetLayout::setPushDescriptor: the layout was already created");
    pushDescriptor = push;
}

vk::DescriptorSet DescriptorSetLayout::allocateSet()
{
    if (!layout)
    {
        throw std::logic_error("Must call create() before creating descriptor sets.");
    }
    SAIGA_ASSERT(!pushDescriptor, "A push descriptor set layout has no descriptor sets: push its descriptors");
    vk::DescriptorSet set = base->descriptorPool.allocateDescriptorSet(layout);
    DefaultDescriptors::Writes defaults;
    base->defaultDescriptors().writes(*this, set, defaults);
    if (!defaults.writes.empty()) base->device.updateDescriptorSets(defaults.writes, nullptr);
    return set;
}

vk::DescriptorSet DescriptorSetLayout::createRawDescriptorSet()
{
    return allocateSet();
}

StaticDescriptorSet DescriptorSetLayout::createDescriptorSet()
{
    if (!layout)
    {
        throw std::logic_error("Must call create() before creating descriptor sets.");
    }
    return StaticDescriptorSet(base, this, allocateSet());
}

DynamicDescriptorSet DescriptorSetLayout::createDynamicDescriptorSet()
{
    if (!layout)
    {
        throw std::logic_error("Must call create() before creating descriptor sets.");
    }

    return DynamicDescriptorSet(base, this, allocateSet());
}



void DescriptorSetLayout::recreate(BindingMapType newBindings)
{
    SAIGA_ASSERT(layout && base, "DescriptorSetLayout::recreate: the layout was not created");
    auto dev = base->device;
    auto old = layout;
    base->deferDelete([dev, old]() { dev.destroy(old); });
    layout   = nullptr;
    bindings = std::move(newBindings);
    create(base);
    layoutGeneration++;
}

void DescriptorSetLayout::create(VulkanBase* _base)
{
    SAIGA_ASSERT(!layout, "DescriptorSetLayout::create: the layout was already created");
    base                 = _base;
    auto bindings_vector = std::vector<vk::DescriptorSetLayoutBinding>(bindings.size());

    std::transform(bindings.begin(), bindings.end(), bindings_vector.begin(),
                   [](const auto& entry) { return entry.second; });

    vk::DescriptorSetLayoutCreateInfo createInfo{pushDescriptor
                                                     ? vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR
                                                     : vk::DescriptorSetLayoutCreateFlags(),
                                                 static_cast<uint32_t>(bindings_vector.size()), bindings_vector.data()};
    layout = base->device.createDescriptorSetLayout(createInfo);
}



}  // namespace Saiga::Vulkan
