/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "saiga/vulkan/pipeline/Pipeline.h"
#include "saiga/vulkan/scene/ImpostorFile.h"
#include "saiga/vulkan/scene/SceneLighting.h"
#include "saiga/vulkan/texture/RenderTarget.h"

#include <memory>
#include <string>
#include <vector>

namespace Saiga
{
namespace Vulkan
{
struct Texture2DArray;

/**
 * The impostor bake on the device (S27c, docs/engine_design.md §10.4, §14, H14): LOD 0 of a mesh rendered with the MRT
 * bake variants of its class's own fragment shader (IMPOSTOR_BAKE of flat.frag: the flat colours with the palette and
 * the alpha mask; of prototype_foliage.frag: the foliage texture's cutoff and the prototype's albedo; no lighting) in
 * the orthographic frames of its layout around the bounding sphere, one tile per frame in a layer-sized target (albedo
 * + coverage RGBA8 sRGB, normal + depth RGBA8, roughness + metalness RG8, D32), read back and dilated (dilateImpostor).
 * Blocking on the main queue (outside of a frame's recording); the target and the pipelines are created at the first
 * bake.
 */
class SAIGA_VULKAN_API ImpostorBaker
{
   public:
    struct Input
    {
        ImpostorLayout layout;
        vec3 sphereCenter = vec3(0, 0, 0);
        float radius      = 0;
        std::shared_ptr<const MeshLod> geometry;
        // The material's record (MeshPool::gpuMaterial) and the palette's words (MeshPool::gpuPalette)
        std::vector<uint8_t> material;
        std::vector<uint32_t> palette;
        // The PrototypeFoliage class: the foliage texture and the block's alpha cutoff and albedo colours
        bool foliage = false;
        // The class's face culling: a one-sided class's back faces are not captured (CodeRabbit: flat.frag flipped
        // them into coverage the mesh does not have)
        bool twoSided                  = true;
        Texture2DArray* foliageTexture = nullptr;
        SceneLighting foliageBlock;
    };

    void init(VulkanBase& base);
    void destroy();
    ~ImpostorBaker() { destroy(); }

    // The baked layer (the data's source hash is the caller's); false and an error if it cannot be baked
    bool bake(const Input& in, ImpostorAtlasData& out, std::string& error);
    uint64_t bakes() const { return count; }

   private:
    VulkanBase* base = nullptr;
    RenderTarget target;
    int targetSize = 0;
    std::unique_ptr<Pipeline> flatPipeline, flatCulledPipeline, foliagePipeline;
    uint64_t count = 0;
    Pipeline& pipeline(bool foliage, bool twoSided);
};

}  // namespace Vulkan
}  // namespace Saiga
