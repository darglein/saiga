/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "TextureUploadQueue.h"

#include "saiga/core/util/assert.h"
#include "saiga/vulkan/Base.h"
#include "saiga/vulkan/texture/Texture.h"

#include <algorithm>

#include <vulkan/vulkan_format_traits.hpp>

namespace Saiga
{
namespace Vulkan
{
namespace
{
bool overlap(uint32_t layer_a, vk::Offset3D a, vk::Extent3D a_extent, uint32_t layer_b, vk::Offset3D b,
             vk::Extent3D b_extent)
{
    auto axis = [](int32_t a0, uint32_t a_size, int32_t b0, uint32_t b_size)
    { return a0 < b0 + int32_t(b_size) && b0 < a0 + int32_t(a_size); };
    return layer_a == layer_b && axis(a.x, a_extent.width, b.x, b_extent.width) &&
           axis(a.y, a_extent.height, b.y, b_extent.height) && axis(a.z, a_extent.depth, b.z, b_extent.depth);
}
}  // namespace

TextureUploadQueue::TextureUploadQueue(VulkanBase& base) : base(base) {}

TextureUploadQueue::~TextureUploadQueue()
{
    std::scoped_lock lock(mutex);
    // No command buffer uses the staging buffers yet.
    for (auto& upload : uploads) upload.staging->destroyImmediately();
    uploads.clear();
}

void TextureUploadQueue::add(Texture& texture, uint32_t layer, vk::Offset3D offset, vk::Extent3D extent,
                             const void* data)
{
    add(texture, 0, layer, offset, extent, data);
}

void TextureUploadQueue::add(Texture& texture, uint32_t mipLevel, uint32_t layer, vk::Offset3D offset,
                             vk::Extent3D extent, const void* data)
{
    SAIGA_ASSERT(texture.memoryLocation, "TextureUploadQueue: the texture was not created");
    SAIGA_ASSERT(data, "TextureUploadQueue: no data");
    SAIGA_ASSERT(texture.samples == vk::SampleCountFlagBits::e1,
                 "TextureUploadQueue: multisampled images can not be uploaded");
    const auto blockExtent = vk::blockExtent(texture.format);
    SAIGA_ASSERT(blockExtent[0] == 1 && blockExtent[1] == 1 && blockExtent[2] == 1,
                 "TextureUploadQueue: tightly packed uploads need a format with one texel per block, not " +
                     vk::to_string(texture.format));
    SAIGA_ASSERT(Memory::ImageData::aspectFlags(texture.format) !=
                     (vk::ImageAspectFlagBits::eDepth | vk::ImageAspectFlagBits::eStencil),
                 "TextureUploadQueue: uploads to the combined depth-stencil format " + vk::to_string(texture.format) +
                     " are not supported");
    SAIGA_ASSERT(layer < texture.layerCount, "TextureUploadQueue: the layer is outside of the texture");
    SAIGA_ASSERT(mipLevel < texture.mipLevels, "TextureUploadQueue: the mip level is outside of the texture");
    SAIGA_ASSERT(extent.width > 0 && extent.height > 0 && extent.depth > 0, "TextureUploadQueue: empty region");
    const uint32_t width = texture.mipWidth(mipLevel), height = texture.mipHeight(mipLevel),
                   depth = texture.mipDepth(mipLevel);
    SAIGA_ASSERT(offset.x >= 0 && offset.y >= 0 && offset.z >= 0 && offset.x + extent.width <= width &&
                     offset.y + extent.height <= height && offset.z + extent.depth <= depth,
                 "TextureUploadQueue: the region is outside of the image");

    const size_t size = size_t(extent.width) * extent.height * extent.depth * vk::blockSize(texture.format);
    Upload upload;
    upload.texture  = &texture;
    upload.mipLevel = mipLevel;
    upload.layer    = layer;
    upload.offset  = offset;
    upload.extent  = extent;
    upload.staging = std::make_unique<StagingBuffer>();
    upload.staging->init(base, size, data);

    const bool whole = offset.x == 0 && offset.y == 0 && offset.z == 0 && extent.width == width &&
                       extent.height == height && extent.depth == depth;

    std::scoped_lock lock(mutex);
    if (whole)
    {
        // Their texels would be overwritten.
        auto overwritten = [&](const Upload& u)
        { return u.texture == &texture && u.mipLevel == mipLevel && u.layer == layer; };
        for (auto& u : uploads)
            if (overwritten(u)) u.staging->destroyImmediately();
        uploads.erase(std::remove_if(uploads.begin(), uploads.end(), overwritten), uploads.end());
    }
    uploads.push_back(std::move(upload));
    texture.queuedUploads = true;
}

void TextureUploadQueue::record(vk::CommandBuffer cmd)
{
    std::vector<Upload> recorded;
    {
        std::scoped_lock lock(mutex);
        recorded.swap(uploads);
    }
    if (recorded.empty()) return;

    // One transition and one mipmap generation per texture; its uploads keep their order.
    std::vector<Texture*> textures;
    for (auto& upload : recorded)
    {
        if (std::find(textures.begin(), textures.end(), upload.texture) == textures.end())
            textures.push_back(upload.texture);
    }
    for (Texture* texture : textures)
    {
        // Keeps the content outside of the regions, and waits for the earlier uses of the image on the queue.
        texture->transitionImageLayout(cmd, vk::ImageLayout::eTransferDstOptimal);
        // The copies since the last barrier: copies that write the same texels need a barrier between them, or the
        // later one isn't guaranteed to win.
        std::vector<const Upload*> unordered;
        // Uploads into levels other than 0 keep the levels as uploaded.
        bool uploadedLevels = false;
        for (auto& upload : recorded)
        {
            if (upload.texture != texture) continue;
            for (const Upload* earlier : unordered)
            {
                if (earlier->mipLevel != upload.mipLevel || !overlap(earlier->layer, earlier->offset, earlier->extent,
                                                                     upload.layer, upload.offset, upload.extent))
                    continue;
                vk::MemoryBarrier2 waw(vk::PipelineStageFlagBits2::eAllTransfer, vk::AccessFlagBits2::eTransferWrite,
                                       vk::PipelineStageFlagBits2::eAllTransfer, vk::AccessFlagBits2::eTransferWrite);
                cmd.pipelineBarrier2(vk::DependencyInfo({}, waw, nullptr, nullptr));
                unordered.clear();
                break;
            }
            texture->recordCopyFromStaging(cmd, *upload.staging, upload.mipLevel, upload.layer, upload.offset,
                                           upload.extent);
            unordered.push_back(&upload);
            uploadedLevels |= upload.mipLevel > 0;
        }
        if (texture->mipLevels > 1 && !uploadedLevels)
            texture->recordGenerateMipmaps(cmd, texture->uploadedLayout());
        else
            texture->transitionImageLayout(cmd, texture->uploadedLayout());
    }
    // The staging buffers are freed once the current frame has completed (Buffer::destroy).
    recorded.clear();
}

void TextureUploadQueue::flush()
{
    if (pending() == 0) return;
    vk::CommandBuffer cmd = base.mainQueue.commandPool.createAndBeginOneTimeBuffer();
    record(cmd);
    cmd.end();
    base.mainQueue.submitAndWait(cmd);
    base.mainQueue.commandPool.freeCommandBuffer(cmd);
}

size_t TextureUploadQueue::pending() const
{
    std::scoped_lock lock(mutex);
    return uploads.size();
}

void TextureUploadQueue::remove(const Texture& texture)
{
    std::scoped_lock lock(mutex);
    auto queued = [&](const Upload& u) { return u.texture == &texture; };
    for (auto& u : uploads)
        if (queued(u)) u.staging->destroyImmediately();
    uploads.erase(std::remove_if(uploads.begin(), uploads.end(), queued), uploads.end());
}

void TextureUploadQueue::retarget(const Texture& from, Texture& to)
{
    std::scoped_lock lock(mutex);
    for (auto& u : uploads)
        if (u.texture == &from) u.texture = &to;
}

}  // namespace Vulkan
}  // namespace Saiga
