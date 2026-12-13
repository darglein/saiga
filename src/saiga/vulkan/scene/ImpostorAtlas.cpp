/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/vulkan/scene/ImpostorAtlas.h"

#include "saiga/core/util/assert.h"
#include "saiga/vulkan/buffer/StagingBuffer.h"
#include "saiga/vulkan/pipeline/ShaderLayout.h"

#include <algorithm>
#include <cstring>

namespace Saiga
{
namespace Vulkan
{
using Stage  = vk::PipelineStageFlagBits2;
using Access = vk::AccessFlagBits2;

namespace
{
constexpr std::array<vk::Format, 3> kFormats = {vk::Format::eR8G8B8A8Srgb, vk::Format::eR8G8B8A8Unorm,
                                                vk::Format::eR8G8Unorm};

vk::ImageMemoryBarrier2 barrier(vk::Image image, vk::ImageLayout from, vk::ImageLayout to, vk::PipelineStageFlags2 src,
                                vk::AccessFlags2 srcAccess, vk::PipelineStageFlags2 dst, vk::AccessFlags2 dstAccess,
                                uint32_t firstLayer, uint32_t layerCount, uint32_t mips)
{
    return vk::ImageMemoryBarrier2(
        src, srcAccess, dst, dstAccess, from, to, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, image,
        vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, mips, firstLayer, layerCount));
}
// The readers of the arrays (the impostor draws, the shadow casters)
constexpr auto kReaders = Stage::eVertexShader | Stage::eFragmentShader;
}  // namespace

DescriptorSetLayout ImpostorAtlas::layout()
{
    return sharedDescriptorSetLayout("vulkan/scene/impostor.frag", 2,
                                     vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment);
}

void ImpostorAtlas::init(VulkanBase& b, int layerSize, int layerCapacity)
{
    destroy();
    base     = &b;
    size     = layerSize;
    capacity = layerCapacity;
    // Down to 8 texels per layer side (a 64-texel frame of a 512 layer: one texel)
    mips = 1;
    while ((size >> mips) >= 8) mips++;
    SamplerParameters sp;
    sp.setFilter(vk::Filter::eLinear);
    sp.setAddressMode(vk::SamplerAddressMode::eClampToEdge);
    sampler.create(*base, sp);
    ownLayout = layout();
    ownLayout.create(base);
    for (Frame& f : frames)
    {
        f.set     = ownLayout.createRawDescriptorSet();
        f.written = 0;
    }
}

void ImpostorAtlas::destroy()
{
    if (!base) return;
    for (auto& a : arrays) a.reset();
    sampler.destroy();
    auto* pool = &base->descriptorPool;
    for (Frame& f : frames)
    {
        auto set = f.set;
        if (set) base->deferDelete([pool, set]() { pool->freeDescriptorSet(set); });
        f.set = nullptr;
    }
    DescriptorSetLayout l = ownLayout;
    base->deferDelete([l]() mutable { l.destroy(); });
    ownLayout   = DescriptorSetLayout();
    arrayLayers = 0;
    layers.clear();
    base = nullptr;
}

void ImpostorAtlas::grow(uint32_t count)
{
    // Before the command buffer: a failed allocation throws and leaves the atlas as it was
    std::array<std::unique_ptr<Texture2DArray>, 3> next;
    for (int k = 0; k < 3; ++k)
    {
        next[size_t(k)] = std::make_unique<Texture2DArray>();
        next[size_t(k)]->create(*base, uint32_t(size), uint32_t(size), count, kFormats[size_t(k)],
                                vk::ImageUsageFlagBits::eSampled, uint32_t(mips));
    }
    auto& q               = base->mainQueue;
    vk::CommandBuffer cmd = q.commandPool.createAndBeginOneTimeBuffer();
    for (int k = 0; k < 3; ++k)
    {
        const vk::Image dst = next[size_t(k)]->image();
        std::vector<vk::ImageMemoryBarrier2> before;
        before.push_back(barrier(dst, vk::ImageLayout::eUndefined, vk::ImageLayout::eTransferDstOptimal, Stage::eNone,
                                 Access::eNone, Stage::eAllTransfer, Access::eTransferWrite, 0, count, uint32_t(mips)));
        Texture2DArray* old = arrays[size_t(k)].get();
        if (old)
            // The frames before this submission read it (the queue order: the barrier waits for them)
            before.push_back(barrier(old->image(), vk::ImageLayout::eShaderReadOnlyOptimal,
                                     vk::ImageLayout::eTransferSrcOptimal, kReaders, Access::eNone, Stage::eAllTransfer,
                                     Access::eTransferRead, 0, arrayLayers, uint32_t(mips)));
        cmd.pipelineBarrier2(vk::DependencyInfo({}, nullptr, nullptr, before));
        // Zeros in every layer (the unused layers are sampled by no draw, but the whole array is in one layout)
        cmd.clearColorImage(dst, vk::ImageLayout::eTransferDstOptimal,
                            vk::ClearColorValue(std::array<float, 4>{0, 0, 0, 0}),
                            vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, uint32_t(mips), 0, count));
        if (old)
        {
            vk::MemoryBarrier2 clearDone(Stage::eAllTransfer, Access::eTransferWrite, Stage::eAllTransfer,
                                         Access::eTransferWrite);
            cmd.pipelineBarrier2(vk::DependencyInfo({}, clearDone, nullptr, nullptr));
            std::vector<vk::ImageCopy> regions;
            for (int m = 0; m < mips; ++m)
            {
                const vk::ImageSubresourceLayers sub(vk::ImageAspectFlagBits::eColor, uint32_t(m), 0, arrayLayers);
                const uint32_t s = uint32_t(std::max(size >> m, 1));
                regions.emplace_back(sub, vk::Offset3D(0, 0, 0), sub, vk::Offset3D(0, 0, 0), vk::Extent3D(s, s, 1));
            }
            cmd.copyImage(old->image(), vk::ImageLayout::eTransferSrcOptimal, dst, vk::ImageLayout::eTransferDstOptimal,
                          regions);
        }
        std::vector<vk::ImageMemoryBarrier2> after;
        after.push_back(barrier(dst, vk::ImageLayout::eTransferDstOptimal, vk::ImageLayout::eShaderReadOnlyOptimal,
                                Stage::eAllTransfer, Access::eTransferWrite, kReaders, Access::eShaderSampledRead, 0,
                                count, uint32_t(mips)));
        if (old)
            after.push_back(barrier(old->image(), vk::ImageLayout::eTransferSrcOptimal,
                                    vk::ImageLayout::eShaderReadOnlyOptimal, Stage::eAllTransfer, Access::eNone,
                                    kReaders, Access::eNone, 0, arrayLayers, uint32_t(mips)));
        cmd.pipelineBarrier2(vk::DependencyInfo({}, nullptr, nullptr, after));
    }
    cmd.end();
    q.submitAndWait(cmd);
    q.commandPool.freeCommandBuffer(cmd);
    for (int k = 0; k < 3; ++k)
    {
        next[size_t(k)]->setImageLayout(vk::ImageLayout::eShaderReadOnlyOptimal);
        // The old arrays are released after the frames in flight (Texture::destroy defers)
        arrays[size_t(k)] = std::move(next[size_t(k)]);
    }
    arrayLayers = count;
    version++;
}

uint32_t ImpostorAtlas::upload(uint32_t mesh, const ImpostorAtlasData& data)
{
    SAIGA_ASSERT(base, "ImpostorAtlas: not initialized");
    SAIGA_ASSERT(data.layout.layerSize == size, "ImpostorAtlas: the data's layer size differs from the atlas's");
    uint32_t layer = 0;
    auto it        = layers.find(mesh);
    if (it != layers.end())
        layer = it->second;
    else
    {
        layer = uint32_t(layers.size());
        if (int(layer) >= capacity)
        {
            SAIGA_EXIT_ERROR("RenderScene: more than " + std::to_string(capacity) +
                             " meshes with impostors (RenderSceneParameters::impostorCapacity)");
        }
        if (layer >= arrayLayers)
            grow(std::min<uint32_t>(uint32_t(capacity), std::max<uint32_t>(arrayLayers * 2, std::min(4, capacity))));
        layers[mesh] = layer;
    }

    // The mip chain on the CPU (coverage-preserving), one staging buffer for the three images
    const std::vector<ImpostorMip> chain = impostorMipChain(data, mips);
    size_t bytes                         = 0;
    for (const ImpostorMip& m : chain) bytes += m.albedo.size() + m.normalDepth.size() + m.material.size();
    StagingBuffer staging;
    staging.init(*base, bytes);
    auto* dst = static_cast<uint8_t*>(staging.getMappedPointer());
    std::array<std::vector<vk::BufferImageCopy>, 3> regions;
    size_t offset = 0;
    for (size_t level = 0; level < chain.size(); ++level)
    {
        const ImpostorMip& m                                  = chain[level];
        const std::array<const std::vector<uint8_t>*, 3> imgs = {&m.albedo, &m.normalDepth, &m.material};
        for (int k = 0; k < 3; ++k)
        {
            std::memcpy(dst + offset, imgs[size_t(k)]->data(), imgs[size_t(k)]->size());
            regions[size_t(k)].emplace_back(
                vk::DeviceSize(offset), 0, 0,
                vk::ImageSubresourceLayers(vk::ImageAspectFlagBits::eColor, uint32_t(level), layer, 1),
                vk::Offset3D(0, 0, 0), vk::Extent3D(uint32_t(m.size), uint32_t(m.size), 1));
            offset += imgs[size_t(k)]->size();
        }
    }
    auto& q               = base->mainQueue;
    vk::CommandBuffer cmd = q.commandPool.createAndBeginOneTimeBuffer();
    for (int k = 0; k < 3; ++k)
    {
        const vk::Image img = arrays[size_t(k)]->image();
        // The frames before this submission may read the layer (a re-upload): the queue order and the barrier
        vk::ImageMemoryBarrier2 toDst =
            barrier(img, vk::ImageLayout::eShaderReadOnlyOptimal, vk::ImageLayout::eTransferDstOptimal, kReaders,
                    Access::eNone, Stage::eAllTransfer, Access::eTransferWrite, layer, 1, uint32_t(mips));
        cmd.pipelineBarrier2(vk::DependencyInfo({}, nullptr, nullptr, toDst));
        Memory::SafeAccessor acc(*staging.memoryLocation());
        cmd.copyBufferToImage(staging.memoryLocation()->data, img, vk::ImageLayout::eTransferDstOptimal,
                              regions[size_t(k)]);
        vk::ImageMemoryBarrier2 toRead = barrier(
            img, vk::ImageLayout::eTransferDstOptimal, vk::ImageLayout::eShaderReadOnlyOptimal, Stage::eAllTransfer,
            Access::eTransferWrite, kReaders, Access::eShaderSampledRead, layer, 1, uint32_t(mips));
        cmd.pipelineBarrier2(vk::DependencyInfo({}, nullptr, nullptr, toRead));
    }
    cmd.end();
    q.submitAndWait(cmd);
    q.commandPool.freeCommandBuffer(cmd);
    staging.destroyImmediately();
    return layer;
}

vk::DescriptorSet ImpostorAtlas::set(uint32_t frameIndex)
{
    Frame& f = frames[frameIndex];
    if (f.written != version && ready())
    {
        std::array<vk::DescriptorImageInfo, 3> infos;
        std::array<vk::WriteDescriptorSet, 3> writes;
        // The arrays in the order of their names
        const char* names[3] = {"impostorAlbedo", "impostorNormalDepth", "impostorMaterial"};
        for (uint32_t i = 0; i < 3; ++i)
        {
            auto binding = ownLayout.indexOf(names[i]);
            SAIGA_ASSERT(binding, std::string("ImpostorAtlas: the impostor shaders have no ") + names[i]);
            infos[i] = arrays[i]->getDescriptorInfo(sampler);
            writes[i] =
                vk::WriteDescriptorSet(f.set, *binding, 0, 1, vk::DescriptorType::eCombinedImageSampler, &infos[i]);
        }
        base->device.updateDescriptorSets(writes, nullptr);
        f.written = version;
    }
    return f.set;
}

std::vector<uint8_t> ImpostorAtlas::download(int image, uint32_t layer, uint32_t mip)
{
    SAIGA_ASSERT(ready() && image >= 0 && image < 3, "ImpostorAtlas::download");
    return arrays[size_t(image)]->download(mip, layer);
}

}  // namespace Vulkan
}  // namespace Saiga
