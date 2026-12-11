/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "saiga/core/math/math.h"
#include "saiga/vulkan/buffer/StagingBuffer.h"

#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

namespace Saiga
{
namespace Vulkan
{
struct Texture;

/**
 * Reads of GPU data without a stall, as glReadPixels into a pixel buffer object with a fence: the copy into a
 * host-visible buffer is recorded into a command buffer of the current frame, and the callback gets the bytes once
 * that frame has completed (VulkanBase::frameTimeline), usually a frame or two later.
 *
 * The command buffer must be submitted to the main queue as part of the current frame (a renderer's frame, or before
 * VulkanBase::endFrame of a device without a renderer). poll() calls the callbacks of the completed reads without
 * waiting; VulkanBase::finish_frame calls it after every frame, so with a renderer nothing else is needed. flush()
 * waits for all pending reads. Callbacks run on the thread that calls poll() or flush(), in request order, also when a
 * callback requests and completes new reads. An exception of a callback leaves poll() or flush(); the reads after it
 * stay queued.
 *
 *   base.readbacks().readTexture(cmd, idBuffer, [&](const void* data, size_t) { picked = *(const int*)data; },
 *                                mouse, ivec2(1, 1));
 */
class SAIGA_VULKAN_API ReadbackQueue
{
   public:
    // The read bytes (valid during the call)
    using Callback = std::function<void(const void* data, size_t size)>;

    explicit ReadbackQueue(VulkanBase& base);
    // Pending reads are dropped: their callbacks are not called.
    ~ReadbackQueue();

    ReadbackQueue(const ReadbackQueue&)            = delete;
    ReadbackQueue& operator=(const ReadbackQueue&) = delete;

    /**
     * Reads a rectangle of a mip level and layer of a 2D texture (size (-1, -1): the whole level) as tightly packed
     * texels of its format (the depth aspect for depth formats, as Texture::download). The image is transitioned to
     * the transfer source layout and back to its layout. Needs the transfer src usage, a single sample and an
     * uncompressed format.
     */
    void readTexture(vk::CommandBuffer cmd, Texture& texture, Callback callback, ivec2 offset = ivec2(0, 0),
                     ivec2 size = ivec2(-1, -1), uint32_t mipLevel = 0, uint32_t layer = 0);

    /**
     * Reads bytes of a buffer (needs the transfer src usage). Records a barrier from all earlier writes of the
     * command buffer's queue to the copy.
     */
    void readBuffer(vk::CommandBuffer cmd, vk::Buffer buffer, vk::DeviceSize offset, vk::DeviceSize size,
                    Callback callback);

    // Calls the callbacks of the reads whose frames have completed, without waiting. Returns their number.
    size_t poll();
    // Waits for the frames of all pending reads (submit them first) and calls their callbacks.
    size_t flush();
    // The reads whose callbacks have not been called yet
    size_t pending() const;

   private:
    struct Read
    {
        // VulkanBase::currentFrameSignalValue() when the copy was recorded
        uint64_t frameValue = 0;
        std::unique_ptr<StagingBuffer> staging;
        size_t size = 0;
        Callback callback;
    };

    // The reads up to the frame value, in request order
    size_t complete(uint64_t value);
    StagingBuffer& addRead(vk::DeviceSize size, Callback callback);

    VulkanBase& base;
    mutable std::mutex mutex;
    std::deque<Read> reads;
};

}  // namespace Vulkan
}  // namespace Saiga
