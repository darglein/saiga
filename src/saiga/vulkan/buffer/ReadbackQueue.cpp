/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "ReadbackQueue.h"

#include "saiga/core/util/assert.h"
#include "saiga/vulkan/Base.h"
#include "saiga/vulkan/texture/Texture.h"

namespace Saiga
{
namespace Vulkan
{
ReadbackQueue::ReadbackQueue(VulkanBase& base) : base(base) {}

ReadbackQueue::~ReadbackQueue()
{
    std::scoped_lock lock(mutex);
    // A frame in flight may still copy into the buffers.
    for (auto& read : reads)
    {
        std::shared_ptr<StagingBuffer> staging(std::move(read.staging));
        base.deferDelete([staging]() { staging->destroyImmediately(); });
    }
    reads.clear();
}

StagingBuffer& ReadbackQueue::addRead(vk::DeviceSize size, Callback callback)
{
    SAIGA_ASSERT(size > 0, "ReadbackQueue: nothing to read");
    Read read;
    read.frameValue = base.currentFrameSignalValue();
    read.size       = size;
    read.callback   = std::move(callback);
    read.staging    = std::make_unique<StagingBuffer>();
    read.staging->init(base, size);
    StagingBuffer& staging = *read.staging;
    std::scoped_lock lock(mutex);
    reads.push_back(std::move(read));
    return staging;
}

void ReadbackQueue::readTexture(vk::CommandBuffer cmd, Texture& texture, Callback callback, ivec2 offset, ivec2 size,
                                uint32_t mipLevel, uint32_t layer)
{
    SAIGA_ASSERT(texture.memoryLocation && texture.memoryLocation->data);
    SAIGA_ASSERT(mipLevel < texture.mipLevels && layer < texture.layerCount);
    SAIGA_ASSERT(texture.mipDepth(mipLevel) == 1, "ReadbackQueue::readTexture: 2D textures only");
    SAIGA_ASSERT(texture.samples == vk::SampleCountFlagBits::e1,
                 "ReadbackQueue::readTexture: resolve multisampled images first");
    SAIGA_ASSERT(texture.type.usageFlags & vk::ImageUsageFlagBits::eTransferSrc,
                 "ReadbackQueue::readTexture: the image was created without the transfer src usage");
    const vk::ImageLayout layout = texture.memoryLocation->data.layout;
    SAIGA_ASSERT(layout != vk::ImageLayout::eUndefined, "ReadbackQueue::readTexture: the image has no content");

    const int levelWidth = (int)texture.mipWidth(mipLevel), levelHeight = (int)texture.mipHeight(mipLevel);
    if (size.x() < 0 || size.y() < 0) size = ivec2(levelWidth, levelHeight);
    SAIGA_ASSERT(offset.x() >= 0 && offset.y() >= 0 && size.x() > 0 && size.y() > 0 &&
                     offset.x() + size.x() <= levelWidth && offset.y() + size.y() <= levelHeight,
                 "ReadbackQueue::readTexture: the rectangle is outside the mip level");

    auto aspect = Memory::ImageData::aspectFlags(texture.format);
    if (aspect & vk::ImageAspectFlagBits::eDepth) aspect = vk::ImageAspectFlagBits::eDepth;

    const size_t texel     = texture.mipByteSize(mipLevel) / (size_t(levelWidth) * levelHeight);
    StagingBuffer& staging = addRead(vk::DeviceSize(texel) * size.x() * size.y(), std::move(callback));

    texture.transitionImageLayout(cmd, vk::ImageLayout::eTransferSrcOptimal);
    vk::BufferImageCopy region = staging.getBufferImageCopy(0);
    region.imageSubresource    = vk::ImageSubresourceLayers(aspect, mipLevel, layer, 1);
    region.imageOffset         = vk::Offset3D(offset.x(), offset.y(), 0);
    region.imageExtent         = vk::Extent3D(size.x(), size.y(), 1);
    cmd.copyImageToBuffer(texture.memoryLocation->data.image, vk::ImageLayout::eTransferSrcOptimal,
                          staging.createInfo().buffer, region);
    staging.barrier(cmd, vk::PipelineStageFlagBits2::eAllTransfer, vk::AccessFlagBits2::eTransferWrite,
                    vk::PipelineStageFlagBits2::eHost, vk::AccessFlagBits2::eHostRead);
    texture.transitionImageLayout(cmd, layout);
}

void ReadbackQueue::readBuffer(vk::CommandBuffer cmd, vk::Buffer buffer, vk::DeviceSize offset, vk::DeviceSize size,
                               Callback callback)
{
    SAIGA_ASSERT(buffer, "ReadbackQueue::readBuffer: no buffer");
    StagingBuffer& staging = addRead(size, std::move(callback));

    vk::MemoryBarrier2 before(vk::PipelineStageFlagBits2::eAllCommands, vk::AccessFlagBits2::eMemoryWrite,
                              vk::PipelineStageFlagBits2::eAllTransfer, vk::AccessFlagBits2::eTransferRead);
    cmd.pipelineBarrier2(vk::DependencyInfo({}, before, nullptr, nullptr));
    cmd.copyBuffer(buffer, staging.createInfo().buffer, vk::BufferCopy(offset, 0, size));
    staging.barrier(cmd, vk::PipelineStageFlagBits2::eAllTransfer, vk::AccessFlagBits2::eTransferWrite,
                    vk::PipelineStageFlagBits2::eHost, vk::AccessFlagBits2::eHostRead);
}

size_t ReadbackQueue::complete(uint64_t value)
{
    // The completed reads leave the list first, so that a callback may request new reads.
    std::vector<Read> done;
    {
        std::scoped_lock lock(mutex);
        size_t n = 0;
        while (n < reads.size() && reads[n].frameValue <= value) ++n;
        done.assign(std::make_move_iterator(reads.begin()), std::make_move_iterator(reads.begin() + n));
        reads.erase(reads.begin(), reads.begin() + n);
    }
    std::vector<unsigned char> bytes;
    for (auto& read : done)
    {
        bytes.resize(read.size);
        read.staging->download(bytes.data(), read.size);
        read.staging->destroyImmediately();
        if (read.callback) read.callback(bytes.data(), read.size);
    }
    return done.size();
}

size_t ReadbackQueue::poll()
{
    {
        std::scoped_lock lock(mutex);
        if (reads.empty()) return 0;
    }
    return complete(base.completedFrameValue());
}

size_t ReadbackQueue::flush()
{
    uint64_t last = 0;
    {
        std::scoped_lock lock(mutex);
        if (reads.empty()) return 0;
        last = reads.back().frameValue;
    }
    // The frame of a read must have been submitted (ended), or the wait would never return.
    SAIGA_ASSERT(last < base.currentFrameSignalValue(),
                 "ReadbackQueue::flush: end the frame of the reads first (a renderer's frame or VulkanBase::endFrame)");
    base.waitFrameValue(last);
    return complete(last);
}

size_t ReadbackQueue::pending() const
{
    std::scoped_lock lock(mutex);
    return reads.size();
}

}  // namespace Vulkan
}  // namespace Saiga
