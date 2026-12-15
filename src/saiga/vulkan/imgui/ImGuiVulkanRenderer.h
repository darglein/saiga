/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */
/*
 * UI overlay class using ImGui
 *
 * Copyright (C) 2017 by Sascha Willems - www.saschawillems.de
 *
 * This code is licensed under the MIT license (MIT) (http://opensource.org/licenses/MIT)
 */

#pragma once

#include "saiga/core/imgui/imgui.h"
#include "saiga/core/imgui/imgui_renderer.h"
#include "saiga/core/math/math.h"
#include "saiga/vulkan/Base.h"
#include "saiga/vulkan/buffer/IndexBuffer.h"
#include "saiga/vulkan/buffer/VertexBuffer.h"
#include "saiga/vulkan/pipeline/Pipeline.h"
#include "saiga/vulkan/texture/Sampler.h"
#include "saiga/vulkan/texture/Texture.h"

#include <memory>

#include <unordered_map>


namespace Saiga
{
namespace Vulkan
{
class SAIGA_VULKAN_API ImGuiVulkanRenderer : public Pipeline, public ImGuiRenderer
{
   private:
    struct FrameData
    {
        VertexBuffer<ImDrawVert> vertexBuffer;
        IndexBuffer<ImDrawIdx> indexBuffer;
        ImDrawVert* vertexData;
        ImDrawIdx* indexData;

        FrameData(VulkanBase& base, uint32_t maxVertexCount, uint32_t maxIndexCount);

        FrameData(const FrameData& other) = delete;
        FrameData(FrameData&& other)      = default;

        FrameData& operator=(const FrameData& other) = delete;
        FrameData& operator=(FrameData&& other)      = default;

        void destroy(VulkanBase& base);

        void resizeIfNecessary(VulkanBase& base, uint32_t vertexCount, uint32_t indexCount)
        {
            if (vertexCount > vertexBuffer.vertexCount)
            {
                uint32_t currentCount = vertexBuffer.vertexCount;
                while (currentCount < vertexCount)
                {
                    currentCount = currentCount << 1;
                }
                vertexBuffer.destroy();
                vertexBuffer.init(base, currentCount,
                                  vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);

                vertexData = static_cast<ImDrawVert*>(vertexBuffer.getMappedPointer());
                VLOG(3) << "Resizing imgui vertex buffer: " << currentCount << " vertices";
            }
            if (indexCount > indexBuffer.indexCount)
            {
                uint32_t currentCount = indexBuffer.indexCount;
                while (currentCount < indexCount)
                {
                    currentCount = currentCount << 1;
                }
                indexBuffer.destroy();
                indexBuffer.init(base, currentCount,
                                 vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);

                indexData = static_cast<ImDrawIdx*>(indexBuffer.getMappedPointer());
                VLOG(3) << "Resizing imgui index buffer: " << currentCount << " vertices";
            }
        }
    };

    size_t frameCount;
    std::vector<FrameData> frameData;

   public:
    ImGuiVulkanRenderer(size_t _frameCount, const ImGuiParameters& params);
    virtual ~ImGuiVulkanRenderer();


    void initResources(Saiga::Vulkan::VulkanBase& vulkanDevice, const RenderingFormats& formats);
    virtual void beginFrame() = 0;
    void endFrame();

    void updateBuffers(vk::CommandBuffer cmd, size_t frameIndex);

    /**
     * Creates, updates and destroys ImGui's own textures as the frame's ImDrawData asks (recorded into cmd, outside of
     * rendering). updateBuffers calls it; the renderers call it before transfer(), so passes recorded there can sample
     * the frame's textures (imguiTexture). Another call in the same frame does nothing.
     */
    void updateTextures(vk::CommandBuffer cmd);

    /**
     * ImGui's own texture of the ID, e.g. the font atlas (ImGui::GetIO().Fonts->TexRef.GetTexID()), for passes that
     * draw with it, such as text in a 3D scene; null for other IDs. After updateTextures it holds the frame's content
     * in eShaderReadOnlyOptimal. It is valid while the frame is recorded: ImGui may replace it in a later frame.
     */
    Texture2D* imguiTexture(ImTextureID id);
    using ImGuiRenderer::render;
    void render(vk::CommandBuffer commandBuffer, size_t frameIndex);

    // Textures for ImGui::Image (S36): each draw command binds the descriptor set of its ImDrawCmd::GetTexID(). The
    // view and the sampler stay the caller's: the image must be in layout whenever ImGui draws it, and after
    // removeTexture the caller destroys the view through VulkanBase::deferDelete (a frame in flight may still draw it).
    // Returns the ID for ImGui::Image
    ImTextureID addTexture(vk::ImageView view, vk::Sampler sampler, vk::ImageLayout layout);
    // Releases the texture's descriptor set through deferDelete; its ID is not used again
    void removeTexture(ImTextureID id);
    // The textures added and not removed (without ImGui's own, e.g. the font atlas)
    size_t textureCount() const { return textures.size() - imguiTextureCount; }
    // Reserved (the ID of the font atlas before ImGui created its textures itself)
    static constexpr ImTextureID kFontTexture = 1;

    /**
     * A texture for the ImGui frame being built only, as an OpenGL texture name is passed to ImGui::Image: valid in
     * this frame's draw commands and released without removeTexture. The same view, sampler and layout give the same
     * ID within a frame. The image must be in layout when the frame's commands run; the view must live until the frame
     * is done (destroy it through VulkanBase::deferDelete). The descriptors are written in updateBuffers, into sets of
     * the frame slot (reused once the slot's previous frame is done: no allocation per frame).
     */
    ImTextureID frameTexture(vk::ImageView view, vk::Sampler sampler, vk::ImageLayout layout);
    // With the texture's sampler and its current layout (Texture::getDescriptorInfo)
    ImTextureID frameTexture(Texture& texture);
    ImTextureID frameTexture(Texture& texture, const Sampler& sampler);
    // The renderers call it before each ImGui frame: the frame textures of the previous frame are no longer valid.
    void clearFrameTextures();
    // The frame textures of the current frame
    size_t frameTextureCount() const { return pendingFrameTextures.size(); }
    // The IDs of frameTexture are kFrameTextureBase + their index in the frame.
    static constexpr ImTextureID kFrameTextureBase = ImTextureID(1) << 62;

   protected:
    struct PushConstBlock
    {
        vec2 scale;
        vec2 translate;
    } pushConstBlock;

    int32_t vertexCount = 0;
    int32_t indexCount  = 0;

    uint32_t initialMaxVertexCount = 64 * 1024;
    uint32_t initialMaxIndexCount  = 64 * 1024;


    /**
     * ImGui's own textures (ImGuiBackendFlags_RendererHasTextures: the font atlas, which ImGui 1.92 grows and rebuilds
     * at run time, e.g. for new font sizes or after io.Fonts->Clear()). updateBuffers creates, updates and destroys
     * them as ImDrawData::Textures asks, recorded into the frame's command buffer; each is an added texture
     * (addTexture) with a bilinear clamp-to-edge sampler.
     */
    struct ImGuiTexture
    {
        Texture2D texture;
        ImTextureID id = ImTextureID_Invalid;
    };
    void createTexture(vk::CommandBuffer cmd, ImTextureData* tex);
    // Records the copy of the rectangles of tex's pixels into the image (back in eShaderReadOnlyOptimal)
    void uploadRects(vk::CommandBuffer cmd, Texture2D& texture, ImTextureData* tex, const ImTextureRect* rects,
                     int count);
    void destroyTexture(ImTextureData* tex);
    Sampler imguiSampler;
    // ImGui's textures among `textures`
    size_t imguiTextureCount = 0;
    // addTexture's descriptor sets by ID (also those of ImGui's own textures)
    std::unordered_map<ImTextureID, vk::DescriptorSet> textures;

    // frameTexture's images of the frame being built, by index
    std::vector<vk::DescriptorImageInfo> pendingFrameTextures;
    // The raw descriptor sets of the frame textures, per frame slot; updateBuffers writes the pending images into the
    // slot's sets and render binds them
    std::vector<std::vector<vk::DescriptorSet>> frameTextureSets;
    // The number of frame textures each slot's sets hold for its current frame
    std::vector<size_t> frameTextureCounts;
    ImTextureID nextTexture = kFontTexture + 1;
    Saiga::Vulkan::VulkanBase* vulkanDevice;

    double g_Time = 0.0f;
    bool g_MousePressed[3];
    float g_MouseWheel = 0.0f;
};

}  // namespace Vulkan
}  // namespace Saiga
