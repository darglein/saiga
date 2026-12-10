/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "saiga/vulkan/buffer/Buffer.h"

#include <memory>
#include <mutex>
#include <vector>

namespace Saiga
{
class ShaderBlockData;

namespace Vulkan
{
// A range of a FrameUniformAllocator's memory: valid for the frame it was allocated in.
struct SAIGA_VULKAN_API FrameUniformAllocation
{
    vk::Buffer buffer;
    vk::DeviceSize offset = 0;
    vk::DeviceSize size   = 0;
    // The host visible (coherent) bytes, written before the commands that read them are submitted
    void* mapped = nullptr;

    vk::DescriptorBufferInfo info() const { return {buffer, offset, size}; }
    explicit operator bool() const { return static_cast<bool>(buffer); }
};

/**
 * Memory for the uniforms of the frame being recorded: values that change from draw to draw within a frame, which a
 * single uniform buffer can't hold (a frame in flight may still read it). Each allocation is a new range of
 * host-visible memory with the uniform and storage buffer usage, valid until the frame it was allocated in (see
 * VulkanBase::current_frame) has completed on the GPU:
 *
 *   auto range = base.frameUniforms().upload(params);   // a ShaderBlockData
 *   pipeline.pushBuffer(cmd, "Params", range.info());   // or a descriptor set write, or a dynamic offset
 *
 * The memory is a list of blocks. A block holds the allocations of one frame and is used again once that frame
 * signalled VulkanBase::frameTimeline; a frame that needs more gets another block, so the memory grows to what the
 * frames in flight use. Headless code that ends its frames with VulkanBase::endFrame() gets its blocks reused the same
 * way; only blocking submits without frames (that never signal the frame timeline) must call reset() when the GPU has
 * finished all commands that read the allocations.
 * Thread safe.
 */
class SAIGA_VULKAN_API FrameUniformAllocator
{
   public:
    FrameUniformAllocator() = default;
    ~FrameUniformAllocator() { destroy(); }
    FrameUniformAllocator(const FrameUniformAllocator&)            = delete;
    FrameUniformAllocator& operator=(const FrameUniformAllocator&) = delete;

    // blockSize: the size of a block (an allocation larger than that gets a block of its own size)
    void init(VulkanBase& base, vk::DeviceSize blockSize = 256 * 1024);
    // The memory is released once the frames in flight have completed.
    void destroy();

    /**
     * A range of `bytes` at an offset that is a multiple of `alignment` (0: the device's alignment of uniform and
     * storage buffer offsets, which dynamic offsets and descriptor writes need). Asserts that bytes is at most the
     * largest uniform or storage buffer range of the device and that the alignment is a power of 2 of at most 64 KiB.
     */
    FrameUniformAllocation allocate(vk::DeviceSize bytes, vk::DeviceSize alignment = 0);
    // A range with a copy of the bytes
    FrameUniformAllocation upload(const void* data, size_t bytes, vk::DeviceSize alignment = 0);
    FrameUniformAllocation upload(const ShaderBlockData& data, vk::DeviceSize alignment = 0);

    // All memory is free again. Only when the GPU has finished every command that reads an allocation.
    void reset();

    // The memory of all blocks
    vk::DeviceSize capacity() const;

   private:
    struct Block
    {
        Buffer buffer;
        vk::DeviceSize used = 0;
        // VulkanBase::currentFrameSignalValue() of the frame that allocated from the block last (0: none)
        uint64_t frame = 0;
    };

    VulkanBase* base            = nullptr;
    vk::DeviceSize blockSize    = 0;
    vk::DeviceSize minAlignment = 1;
    // The largest alignment allocate() accepts
    static constexpr vk::DeviceSize maxAlignment = 64 * 1024;
    // The largest range a descriptor can have
    vk::DeviceSize maxBytes = 0;
    std::vector<std::unique_ptr<Block>> blocks;
    Block* current = nullptr;
    mutable std::mutex mutex;
};

}  // namespace Vulkan
}  // namespace Saiga
