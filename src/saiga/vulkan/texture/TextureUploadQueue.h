/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "saiga/vulkan/buffer/StagingBuffer.h"
#include "saiga/vulkan/svulkan.h"

#include <memory>
#include <mutex>
#include <vector>

namespace Saiga
{
namespace Vulkan
{
struct Texture;

/**
 * Texture uploads without a stall, as glTexSubImage2D from client memory: the texels are copied into a staging buffer
 * when the upload is queued, and the copy into the image is recorded at the start of the next frame's command buffer
 * (VulkanRenderer::beginCommands), before everything the frame draws. Texture2D::upload instead submits its own
 * command buffer and waits for it, which costs a round trip to the GPU for each update of a texture that changes every
 * frame (a video, a preview that follows a slider).
 *
 * Queue them through Texture2D::queueUpload, queueUploadRegion and Texture3D's. The texture keeps its old content until
 * the frame that records them, and every draw of that frame sees the new texels. Mipmaps are regenerated once per frame
 * for all uploads of a texture into level 0; uploads into other levels keep their texels (see record()).
 *
 * Without a renderer, record() them into a command buffer that is submitted as part of the current frame (see
 * VulkanBase::endFrame), or flush() them (blocking). Texture::download and the blocking uploads flush the queue first,
 * so a download reads what was queued and a later blocking upload isn't overwritten by an earlier queued one. That
 * covers only the uploads still in the queue: once a frame has recorded them, they run when that frame is submitted.
 * So don't download or upload a texture with the blocking functions while a frame is recorded (in a renderer's
 * transfer() or render(), or between record() and the submission): a download would read the old texels, and the
 * frame would overwrite a blocking upload with the queued one. Queued uploads of a destroyed texture are dropped. An
 * upload that covers the whole image replaces the texture's earlier queued uploads, so a texture that is updated every
 * frame while no frame is recorded (a minimized window) keeps only one staging buffer.
 */
class SAIGA_VULKAN_API TextureUploadQueue
{
   public:
    explicit TextureUploadQueue(VulkanBase& base);
    // Pending uploads are dropped.
    ~TextureUploadQueue();

    TextureUploadQueue(const TextureUploadQueue&)            = delete;
    TextureUploadQueue& operator=(const TextureUploadQueue&) = delete;

    /**
     * Queues the upload of tightly packed texels of the texture's format into a region of mip level 0 of one layer. The
     * data is copied before this returns.
     */
    void add(Texture& texture, uint32_t layer, vk::Offset3D offset, vk::Extent3D extent, const void* data);
    // The same into a region of a mip level (offset and extent within that level's size).
    void add(Texture& texture, uint32_t mipLevel, uint32_t layer, vk::Offset3D offset, vk::Extent3D extent,
             const void* data);

    /**
     * Records the queued uploads (outside of rendering) and empties the queue. Each texture is transitioned to the
     * transfer destination layout (after its earlier uses on the queue), copied into, and left in
     * Texture::uploadedLayout(). The mipmaps of a texture whose recorded uploads all go into level 0 are regenerated;
     * those of a texture with uploads into other levels keep the uploaded texels. The staging buffers are freed once
     * the current frame has completed, so the command buffer must be submitted to the main queue as part of the current
     * frame.
     */
    void record(vk::CommandBuffer cmd);
    // Records the queued uploads into a command buffer of the main queue, submits it and waits.
    void flush();
    // The number of queued uploads
    size_t pending() const;

    // Drops the queued uploads of the texture (Texture::destroy).
    void remove(const Texture& texture);
    // The queued uploads of from now go to to (a moved texture).
    void retarget(const Texture& from, Texture& to);

   private:
    struct Upload
    {
        Texture* texture  = nullptr;
        uint32_t mipLevel = 0;
        uint32_t layer    = 0;
        vk::Offset3D offset;
        vk::Extent3D extent;
        std::unique_ptr<StagingBuffer> staging;
    };

    VulkanBase& base;
    mutable std::mutex mutex;
    std::vector<Upload> uploads;
};

}  // namespace Vulkan
}  // namespace Saiga
