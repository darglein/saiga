/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "saiga/vulkan/pipeline/DescriptorSetLayout.h"
#include "saiga/vulkan/scene/ImpostorFile.h"
#include "saiga/vulkan/texture/Sampler.h"
#include "saiga/vulkan/texture/Texture.h"

#include <array>
#include <map>
#include <memory>

namespace Saiga
{
namespace Vulkan
{
/**
 * The impostor atlases of RenderScene (S27c, docs/engine_design.md §10.4, H13): three Texture2DArrays with one layer
 * per mesh (layerSize^2 texels; RenderSceneParameters::impostorLayerSize): albedo + coverage (RGBA8 sRGB), object-space
 * normal + depth (RGBA8 unorm), roughness + metalness (RG8), each with the coverage-preserving mip chain of
 * impostorMipChain. The arrays are created at the first upload and grow by doubling their layers (the old layers are
 * copied) up to the capacity (RenderSceneParameters::impostorCapacity; a mesh beyond it is a fatal error naming the
 * parameter). Uploads are blocking on the main queue (outside of a frame's recording; the queue order keeps the frames
 * in flight before them). The descriptor set (set 2 of the impostor pipelines: 0 albedo, 1 normal + depth, 2 material,
 * sampler2DArray with trilinear filtering) exists per frame slot and is rewritten at the frame's start after a growth.
 */
class SAIGA_VULKAN_API ImpostorAtlas
{
   public:
    void init(VulkanBase& base, int layerSize, int capacity);
    void destroy();
    ~ImpostorAtlas() { destroy(); }

    // The layout of set 2 (identically defined: compatible with every set of set())
    static DescriptorSetLayout layout();

    // Uploads the data into the mesh's layer (a new layer for a new mesh; the same layer again for a known one) and
    // returns the layer. The data's layer size must be the atlas's (asserted)
    uint32_t upload(uint32_t mesh, const ImpostorAtlasData& data);
    // The layers in use and the arrays' layer count
    uint32_t layersUsed() const { return uint32_t(layers.size()); }
    uint32_t layerCapacity() const { return arrayLayers; }
    int layerSize() const { return size; }
    int mipLevels() const { return mips; }
    // The arrays exist (at least one upload)
    bool ready() const { return arrayLayers > 0; }
    // The frame slot's set (rewritten if the arrays changed since its last write); only when ready()
    vk::DescriptorSet set(uint32_t frameIndex);
    // Tests: the uploaded texels of a mip level of a layer (blocking): albedo (0), normal + depth (1), material (2)
    std::vector<uint8_t> download(int image, uint32_t layer, uint32_t mip);

   private:
    VulkanBase* base = nullptr;
    int size = 512, capacity = 64, mips = 1;
    uint32_t arrayLayers = 0;
    std::array<std::unique_ptr<Texture2DArray>, 3> arrays;
    Sampler sampler;
    DescriptorSetLayout ownLayout;
    std::map<uint32_t, uint32_t> layers;  // mesh -> layer
    uint64_t version = 0;
    struct Frame
    {
        vk::DescriptorSet set;
        uint64_t written = 0;
    };
    std::array<Frame, 2> frames;
    // Creates arrays of `count` layers and copies the old ones (blocking)
    void grow(uint32_t count);
};

}  // namespace Vulkan
}  // namespace Saiga
