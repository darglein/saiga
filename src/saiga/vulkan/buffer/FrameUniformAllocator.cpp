/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "FrameUniformAllocator.h"

#include "saiga/core/rendering/ShaderBlockData.h"
#include "saiga/core/util/assert.h"

#include <cstring>

namespace Saiga::Vulkan
{
void FrameUniformAllocator::init(VulkanBase& _base, vk::DeviceSize _blockSize)
{
    destroy();
    std::scoped_lock lock(mutex);
    base            = &_base;
    blockSize       = std::max<vk::DeviceSize>(_blockSize, 256);
    const auto& lim = base->physicalDevice.getProperties().limits;
    minAlignment =
        std::max<vk::DeviceSize>({1, lim.minUniformBufferOffsetAlignment, lim.minStorageBufferOffsetAlignment});
    maxBytes = std::max<vk::DeviceSize>(lim.maxUniformBufferRange, lim.maxStorageBufferRange);
}

void FrameUniformAllocator::destroy()
{
    std::scoped_lock lock(mutex);
    // Buffer::destroy keeps the memory until the frames in flight have completed.
    blocks.clear();
    current = nullptr;
    base    = nullptr;
}

void FrameUniformAllocator::reset()
{
    std::scoped_lock lock(mutex);
    for (auto& b : blocks)
    {
        b->used  = 0;
        b->frame = 0;
    }
    current = nullptr;
}

vk::DeviceSize FrameUniformAllocator::capacity() const
{
    std::scoped_lock lock(mutex);
    vk::DeviceSize sum = 0;
    for (auto& b : blocks) sum += b->buffer.size();
    return sum;
}

FrameUniformAllocation FrameUniformAllocator::allocate(vk::DeviceSize bytes, vk::DeviceSize alignment)
{
    std::scoped_lock lock(mutex);
    SAIGA_ASSERT(base, "FrameUniformAllocator: init() was not called");
    SAIGA_ASSERT(bytes > 0, "FrameUniformAllocator::allocate: 0 bytes");
    SAIGA_ASSERT(bytes <= maxBytes, "FrameUniformAllocator::allocate: " + std::to_string(bytes) +
                                        " bytes, more than a uniform or storage buffer range can have");
    // The requested alignment itself (0: the device's): the larger of two powers of 2 is a multiple of both.
    SAIGA_ASSERT((alignment & (alignment - 1)) == 0,
                 "FrameUniformAllocator::allocate: the alignment " + std::to_string(alignment) + " is no power of 2");
    const vk::DeviceSize align = alignment ? std::max(alignment, minAlignment) : minAlignment;
    SAIGA_ASSERT(align <= maxAlignment, "FrameUniformAllocator::allocate: an alignment of " + std::to_string(align) +
                                            " bytes, more than " + std::to_string(maxAlignment));
    const uint64_t frame = base->currentFrameSignalValue();

    // All bounds without unsigned overflow: the padding to the alignment and the bytes are compared with what is
    // free, never added to the offset first.
    auto padding = [&](const Block& b) -> vk::DeviceSize
    {
        const vk::DeviceSize rest = b.used % align;
        return rest ? align - rest : 0;
    };
    auto fits = [&](const Block& b)
    {
        const vk::DeviceSize size = b.buffer.size();
        if (b.used > size) return false;
        const vk::DeviceSize free = size - b.used, pad = padding(b);
        return pad <= free && bytes <= free - pad;
    };

    if (!current || current->frame != frame || !fits(*current))
    {
        // A block no frame in flight uses any more, else a new one
        current                  = nullptr;
        const uint64_t completed = base->completedFrameValue();
        for (auto& b : blocks)
        {
            if ((b->frame == 0 || b->frame <= completed) && b->buffer.size() >= bytes)
            {
                current       = b.get();
                current->used = 0;
                break;
            }
        }
        if (!current)
        {
            auto b = std::make_unique<Block>();
            b->buffer.createBuffer(
                *base, std::max(blockSize, bytes),
                vk::BufferUsageFlagBits::eUniformBuffer | vk::BufferUsageFlagBits::eStorageBuffer,
                vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
            SAIGA_ASSERT(b->buffer.isMapped(), "FrameUniformAllocator: the memory is not mapped");
            current = b.get();
            blocks.push_back(std::move(b));
        }
        current->frame = frame;
    }

    FrameUniformAllocation result;
    result.offset = current->used + padding(*current);
    result.size   = bytes;
    result.buffer = current->buffer.createInfo().buffer;
    result.mapped = static_cast<char*>(current->buffer.getMappedPointer()) + result.offset;
    current->used = result.offset + bytes;
    return result;
}

FrameUniformAllocation FrameUniformAllocator::upload(const void* data, size_t bytes, vk::DeviceSize alignment)
{
    auto range = allocate(bytes, alignment);
    std::memcpy(range.mapped, data, bytes);
    return range;
}

FrameUniformAllocation FrameUniformAllocator::upload(const ShaderBlockData& data, vk::DeviceSize alignment)
{
    SAIGA_ASSERT(data.size() > 0, "FrameUniformAllocator::upload: an empty ShaderBlockData");
    return upload(data.data(), data.size(), alignment);
}

}  // namespace Saiga::Vulkan
