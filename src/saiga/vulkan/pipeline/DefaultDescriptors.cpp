/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "DefaultDescriptors.h"

#include "saiga/core/util/assert.h"
#include "saiga/vulkan/Base.h"
#include "saiga/vulkan/buffer/Buffer.h"
#include "saiga/vulkan/texture/Sampler.h"
#include "saiga/vulkan/texture/Texture.h"

#include "DescriptorSetLayout.h"

namespace Saiga::Vulkan
{
static constexpr vk::DeviceSize zeroBytes = 64 * 1024;

DefaultDescriptors::DefaultDescriptors(VulkanBase& base) : base(base)
{
    zeros = std::make_unique<Buffer>();
    zeros->createBuffer(base, zeroBytes,
                        vk::BufferUsageFlagBits::eUniformBuffer | vk::BufferUsageFlagBits::eStorageBuffer |
                            vk::BufferUsageFlagBits::eTransferDst,
                        vk::MemoryPropertyFlagBits::eDeviceLocal);
    std::vector<unsigned char> data(zeroBytes, 0);
    zeros->stagedUpload(base, data.size(), data.data());
    uniformRange =
        std::min<vk::DeviceSize>(zeroBytes, base.physicalDevice.getProperties().limits.maxUniformBufferRange);

    SamplerParameters params;
    params.setFilter(vk::Filter::eNearest);
    params.setAddressMode(vk::SamplerAddressMode::eClampToEdge);
    sampler = std::make_unique<Sampler>();
    sampler->create(base, params);
    // Shadow samplers (Dref sampling) need depth comparison enabled, or their results are undefined.
    params.compareOp = vk::CompareOp::eLessOrEqual;
    compareSampler   = std::make_unique<Sampler>();
    compareSampler->create(base, params);
}

DefaultDescriptors::~DefaultDescriptors() = default;

Texture* DefaultDescriptors::texture(const ShaderImage& image)
{
    if (image.multisampled) return nullptr;
    const bool cube = image.dim == ShaderImageDim::Cube;
    if (!(image.dim == ShaderImageDim::Dim2D || image.dim == ShaderImageDim::Dim3D || cube)) return nullptr;
    if ((cube || image.dim == ShaderImageDim::Dim3D) && image.arrayed) return nullptr;

    // Shadow samplers compare with a depth texture; the sampled type of other images decides the numeric format.
    const ShaderScalarType sampled = image.depth ? ShaderScalarType::Float : image.sampledType;
    auto key                       = std::make_tuple(image.dim, image.arrayed, sampled, image.depth);
    std::scoped_lock lock(mutex);
    auto& slot = textures[key];
    if (slot) return slot.get();

    vk::Format format = vk::Format::eR8G8B8A8Unorm;
    if (image.depth)
        format = vk::Format::eD32Sfloat;
    else if (sampled == ShaderScalarType::Int)
        format = vk::Format::eR8G8B8A8Sint;
    else if (sampled == ShaderScalarType::UInt)
        format = vk::Format::eR8G8B8A8Uint;
    const vk::ImageUsageFlags usage = vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferDst;

    std::unique_ptr<Texture> t;
    if (cube)
    {
        auto c = std::make_unique<TextureCube>();
        c->create(base, 1, format, usage);
        t = std::move(c);
    }
    else if (image.dim == ShaderImageDim::Dim3D)
    {
        auto v = std::make_unique<Texture3D>();
        v->create(base, 1, 1, 1, format, usage);
        t = std::move(v);
    }
    else if (image.arrayed)
    {
        auto a = std::make_unique<Texture2DArray>();
        a->create(base, 1, 1, 1, format, usage);
        t = std::move(a);
    }
    else
    {
        auto p = std::make_unique<Texture2D>();
        p->create(base, 1, 1, format, usage);
        t = std::move(p);
    }

    auto& queue           = base.mainQueue;
    vk::CommandBuffer cmd = queue.commandPool.createAndBeginOneTimeBuffer();
    t->transitionImageLayout(cmd, vk::ImageLayout::eTransferDstOptimal);
    if (image.depth)
    {
        cmd.clearDepthStencilImage(t->image(), vk::ImageLayout::eTransferDstOptimal, vk::ClearDepthStencilValue(0, 0),
                                   vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eDepth, 0, 1, 0, t->layerCount));
    }
    else
    {
        cmd.clearColorImage(t->image(), vk::ImageLayout::eTransferDstOptimal,
                            vk::ClearColorValue(std::array<uint32_t, 4>{0, 0, 0, 0}),
                            vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, t->layerCount));
    }
    t->transitionImageLayout(cmd, vk::ImageLayout::eShaderReadOnlyOptimal);
    cmd.end();
    queue.submitAndWait(cmd);
    queue.commandPool.freeCommandBuffer(cmd);

    slot = std::move(t);
    return slot.get();
}

std::optional<vk::DescriptorImageInfo> DefaultDescriptors::image(vk::DescriptorType type, const ShaderImage& image)
{
    if (type == vk::DescriptorType::eSampler) return vk::DescriptorImageInfo(*sampler, nullptr, {});
    if (type != vk::DescriptorType::eCombinedImageSampler && type != vk::DescriptorType::eSampledImage)
        return std::nullopt;
    Texture* t = texture(image);
    if (!t) return std::nullopt;
    return vk::DescriptorImageInfo(image.depth ? *compareSampler : *sampler, t->view(),
                                   vk::ImageLayout::eShaderReadOnlyOptimal);
}

std::optional<vk::DescriptorBufferInfo> DefaultDescriptors::buffer(vk::DescriptorType type) const
{
    vk::Buffer handle = zeros->createInfo().buffer;
    switch (type)
    {
        case vk::DescriptorType::eUniformBuffer:
            return vk::DescriptorBufferInfo(handle, 0, uniformRange);
        case vk::DescriptorType::eStorageBuffer:
            return vk::DescriptorBufferInfo(handle, 0, zeroBytes);
        default:
            return std::nullopt;
    }
}

void DefaultDescriptors::writes(const DescriptorSetLayout& layout, vk::DescriptorSet set, Writes& out)
{
    out = Writes();
    struct Pending
    {
        uint32_t binding, count;
        vk::DescriptorType type;
        bool image;
        size_t info;
    };
    std::vector<Pending> pending;
    for (const auto& [index, b] : layout.getBindings())
    {
        // A sampler binding with immutable samplers has nothing to write (a combined one still needs its images)
        if (b.descriptorCount == 0 || (b.pImmutableSamplers && b.descriptorType == vk::DescriptorType::eSampler))
            continue;
        const ShaderImage* declared = layout.imageOf(index);
        if (auto info = image(b.descriptorType, declared ? *declared : ShaderImage()))
        {
            pending.push_back({b.binding, b.descriptorCount, b.descriptorType, true, out.images.size()});
            out.images.emplace_back(b.descriptorCount, *info);
        }
        else if (auto binfo = buffer(b.descriptorType))
        {
            pending.push_back({b.binding, b.descriptorCount, b.descriptorType, false, out.buffers.size()});
            out.buffers.emplace_back(b.descriptorCount, *binfo);
        }
    }
    // After all infos exist: their vectors don't move any more.
    for (const auto& p : pending)
    {
        vk::WriteDescriptorSet w(set, p.binding, 0, p.count, p.type);
        if (p.image)
            w.pImageInfo = out.images[p.info].data();
        else
            w.pBufferInfo = out.buffers[p.info].data();
        out.writes.push_back(w);
    }
}

}  // namespace Saiga::Vulkan
