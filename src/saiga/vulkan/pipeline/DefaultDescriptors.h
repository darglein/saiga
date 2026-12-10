/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "saiga/core/rendering/ShaderReflection.h"
#include "saiga/vulkan/svulkan.h"

#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <tuple>
#include <vector>

namespace Saiga::Vulkan
{
struct VulkanBase;
struct Texture;
class Buffer;
class Sampler;
class DescriptorSetLayout;

/**
 * Vulkan needs every descriptor a pipeline's shaders use to be written, also those a draw doesn't read (OpenGL leaves
 * a texture unit or binding point unbound). These are the stand-ins: a 1x1 (one layer, 6 faces for a cube) texture
 * of zeros per image type, a zero buffer and a sampler. One per device, see VulkanBase::defaultDescriptors().
 *
 * Every descriptor set a DescriptorSetLayout creates starts with them, and PipelineBase::bind pushes them for its push
 * descriptor sets, so a set only needs the resources its draws read. The image type of a binding comes from the
 * shaders' reflection (DescriptorSetLayout::setImage); a layout written by hand gets 2D float textures.
 *
 * There are defaults for samplers, sampled images and combined image samplers of 2D, 2D array, cube and 3D images
 * (float, int and uint; depth with a comparison sampler for shadow samplers) and for uniform and storage buffers.
 * Storage images, texel buffers, input attachments, dynamic buffers, multisampled and 1D images have none: they must be
 * written. The buffer is shared, so shaders must not write the default storage buffer.
 */
class SAIGA_VULKAN_API DefaultDescriptors
{
   public:
    explicit DefaultDescriptors(VulkanBase& base);
    ~DefaultDescriptors();
    DefaultDescriptors(const DefaultDescriptors&)            = delete;
    DefaultDescriptors& operator=(const DefaultDescriptors&) = delete;

    // The default of an image binding, nullopt if there is none (see above).
    std::optional<vk::DescriptorImageInfo> image(vk::DescriptorType type, const ShaderImage& image);
    // The default of a uniform or storage buffer binding, nullopt for other types (also the dynamic ones: their
    // offsets are given at binding, so they must be written).
    std::optional<vk::DescriptorBufferInfo> buffer(vk::DescriptorType type) const;

    // The writes of the defaults for all bindings of a layout (all elements of arrays), with the infos they point to.
    struct Writes
    {
        std::vector<vk::WriteDescriptorSet> writes;
        std::vector<std::vector<vk::DescriptorImageInfo>> images;
        std::vector<std::vector<vk::DescriptorBufferInfo>> buffers;
    };
    // set: the dstSet of the writes (ignored by a push)
    void writes(const DescriptorSetLayout& layout, vk::DescriptorSet set, Writes& out);

   private:
    VulkanBase& base;
    std::mutex mutex;
    // By dimension, arrayed, sampled type and depth
    std::map<std::tuple<ShaderImageDim, bool, ShaderScalarType, bool>, std::unique_ptr<Texture>> textures;
    std::unique_ptr<Buffer> zeros;
    std::unique_ptr<Sampler> sampler, compareSampler;
    vk::DeviceSize uniformRange = 0;

    Texture* texture(const ShaderImage& image);
};

}  // namespace Saiga::Vulkan
