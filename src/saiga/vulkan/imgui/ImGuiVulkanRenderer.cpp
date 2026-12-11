/*
 * UI overlay class using ImGui
 *
 * Copyright (C) 2017 by Sascha Willems - www.saschawillems.de
 *
 * This code is licensed under the MIT license (MIT) (http://opensource.org/licenses/MIT)
 */

#include "ImGuiVulkanRenderer.h"

#include "saiga/core/imgui/imgui.h"
#include "saiga/core/math/imath.h"
#include "saiga/core/util/fileChecker.h"

#if defined(SAIGA_OPENGL_INCLUDED)
#    error OpenGL was included somewhere.
#endif

namespace Saiga
{
namespace Vulkan
{
template <>
void VKVertexAttribBinder<ImDrawVert>::getVKAttribs(
    vk::VertexInputBindingDescription& vi_binding,
    std::vector<vk::VertexInputAttributeDescription>& attributeDescriptors)
{
    vi_binding.binding   = 0;
    vi_binding.inputRate = vk::VertexInputRate::eVertex;
    vi_binding.stride    = sizeof(ImDrawVert);

    attributeDescriptors.resize(3);

    attributeDescriptors[0].binding  = 0;
    attributeDescriptors[0].location = 0;
    attributeDescriptors[0].format   = vk::Format::eR32G32Sfloat;
    attributeDescriptors[0].offset   = 0;

    attributeDescriptors[1].binding  = 0;
    attributeDescriptors[1].location = 1;
    attributeDescriptors[1].format   = vk::Format::eR32G32Sfloat;
    attributeDescriptors[1].offset   = 1 * sizeof(vec2);

    attributeDescriptors[2].binding  = 0;
    attributeDescriptors[2].location = 2;
    attributeDescriptors[2].format   = vk::Format::eR8G8B8A8Unorm;
    attributeDescriptors[2].offset   = 2 * sizeof(vec2);
}


ImGuiVulkanRenderer::ImGuiVulkanRenderer(size_t _frameCount, const ImGuiParameters& params)
    : ImGuiRenderer(params), frameCount(_frameCount), frameData()
{
}

ImGuiVulkanRenderer::~ImGuiVulkanRenderer()
{
    for (auto& t : textures)
    {
        auto* pool = &base->descriptorPool;
        auto set   = t.second;
        base->deferDelete([pool, set]() { pool->freeDescriptorSet(set); });
    }
    textures.clear();
    for (auto& sets : frameTextureSets)
    {
        for (auto set : sets)
        {
            auto* pool = &base->descriptorPool;
            base->deferDelete([pool, set]() { pool->freeDescriptorSet(set); });
        }
    }
    frameTextureSets.clear();
    for (auto& data : frameData)
    {
        data.destroy(*base);
    }
    fontTexture.destroy();
    Pipeline::destroy();
}


void ImGuiVulkanRenderer::initResources(VulkanBase& _base, const RenderingFormats& formats)
{
    this->base         = &_base;
    this->vulkanDevice = &_base;


    PipelineBase::init(_base);

    ImGuiIO& io = ImGui::GetIO();
    io.BackendFlags |= ImGuiBackendFlags_RendererHasVtxOffset;



    // Create font texture
    unsigned char* fontData;
    int texWidth, texHeight;
    io.Fonts->GetTexDataAsRGBA32(&fontData, &texWidth, &texHeight);



    ImageView<ucvec4> v(texHeight, texWidth, fontData);

    TemplatedImage<ucvec4> img(texHeight, texWidth);
    v.copyTo(img.getImageView());



    fontTexture.fromImage(_base, img, vk::ImageUsageFlagBits::eSampled, false);
    // The legacy font upload (no ImGuiBackendFlags_RendererHasTextures): the atlas keeps this ID, which selects the
    // font's descriptor set per draw command
    io.Fonts->SetTexID(kFontTexture);

    {
        device = this->vulkanDevice->device;
        shaderPipeline.load(device, {"vulkan/ui.vert", "vulkan/ui.frag"});

        PipelineInfo info;
        // Disable depth test and enable blending
        info.rasterizationState.cullMode        = vk::CullModeFlagBits::eNone;
        info.depthStencilState.depthTestEnable  = VK_FALSE;
        info.depthStencilState.depthWriteEnable = VK_FALSE;
        info.blendAttachmentState.blendEnable   = VK_TRUE;
        info.addVertexInfo<ImDrawVert>();
        create(formats, info);
        checkBlockSize("PushConstants", sizeof(PushConstBlock));

        descriptorSet = createDescriptorSet();
        descriptorSet.assign("fontSampler", &fontTexture);
    }

    frameData.reserve(frameCount);
    for (auto i = 0UL; i < frameCount; ++i)
    {
        frameData.emplace_back(*base, initialMaxVertexCount, initialMaxIndexCount);
    }

    std::cout << "Vulkan imgui created." << std::endl;
}

void ImGuiVulkanRenderer::updateBuffers(vk::CommandBuffer cmd, size_t index)
{
    ImDrawData* imDrawData = ImGui::GetDrawData();
    SAIGA_ASSERT(imDrawData);

    // The frame textures, into the slot's sets: the slot's previous frame is done (the renderer waited for it).
    if (frameTextureSets.size() < frameCount)
    {
        frameTextureSets.resize(frameCount);
        frameTextureCounts.resize(frameCount, 0);
    }
    auto& sets = frameTextureSets[index];
    while (sets.size() < pendingFrameTextures.size()) sets.push_back(createRawDescriptorSet());
    if (!pendingFrameTextures.empty())
    {
        const uint32_t binding = reflection().resource("fontSampler")->binding;
        std::vector<vk::WriteDescriptorSet> writes;
        writes.reserve(pendingFrameTextures.size());
        for (size_t i = 0; i < pendingFrameTextures.size(); ++i)
        {
            writes.emplace_back(sets[i], binding, 0, 1, vk::DescriptorType::eCombinedImageSampler,
                                &pendingFrameTextures[i], nullptr, nullptr);
        }
        device.updateDescriptorSets(writes, nullptr);
    }
    frameTextureCounts[index] = pendingFrameTextures.size();

    vertexCount = imDrawData->TotalVtxCount;
    indexCount  = imDrawData->TotalIdxCount;

    if (vertexCount == 0 || indexCount == 0)
    {
        return;
    }


    auto& currentFrameData = frameData[index];

    currentFrameData.resizeIfNecessary(*base, vertexCount, indexCount);

    ImDrawVert* vtxDst = currentFrameData.vertexData;
    ImDrawIdx* idxDst  = currentFrameData.indexData;

    for (int n = 0; n < imDrawData->CmdListsCount; n++)
    {
        const ImDrawList* cmd_list = imDrawData->CmdLists[n];
        memcpy(vtxDst, cmd_list->VtxBuffer.Data, cmd_list->VtxBuffer.Size * sizeof(ImDrawVert));
        memcpy(idxDst, cmd_list->IdxBuffer.Data, cmd_list->IdxBuffer.Size * sizeof(ImDrawIdx));
        vtxDst += cmd_list->VtxBuffer.Size;
        idxDst += cmd_list->IdxBuffer.Size;
    }
    // Flush to make writes visible to GPU
    // currentFrameData.vertexBuffer.flush(*base);
    // currentFrameData.indexBuffer.flush(*base);
}

void ImGuiVulkanRenderer::render(vk::CommandBuffer commandBuffer, size_t frameIndex)
{
    if (vertexCount == 0 || indexCount == 0) return;

    ImGuiIO& io = ImGui::GetIO();

    vk::CommandBuffer cmd = commandBuffer;

    if (!Pipeline::bind(commandBuffer)) return;
    // After a reload that changed the layout (the sets of addTexture are raw: their layout never changes)
    descriptorSet.refresh();
    vk::DescriptorSet fontSet = descriptorSet;
    vk::DescriptorSet bound   = fontSet;
    cmd.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, pipelineLayout, 0, bound, nullptr);
    //    cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, pipeline);

    //    vertexBuffer.bind(commandBuffer);
    //    indexBuffer.bind(commandBuffer);

    // ImGui works in window coordinates (DisplaySize), the swap chain has the framebuffer size, which is larger with
    // display scaling. The viewport covers the framebuffer and the clip rects are scaled to it.
    ImVec2 fb_scale = io.DisplayFramebufferScale;
    float fb_width  = io.DisplaySize.x * fb_scale.x;
    float fb_height = io.DisplaySize.y * fb_scale.y;
    if (fb_width <= 0 || fb_height <= 0) return;

    VkViewport viewport = vks::initializers::viewport(fb_width, fb_height, 0.0f, 1.0f);
    vkCmdSetViewport(commandBuffer, 0, 1, &viewport);

    // UI scale and translate via push constants (in window coordinates)
    pushConstBlock.scale     = vec2(2.0f / io.DisplaySize.x, 2.0f / io.DisplaySize.y);
    pushConstBlock.translate = make_vec2(-1.0f);
    pushConstant(cmd, pushConstBlock);

    // Render commands
    ImDrawData* imDrawData = ImGui::GetDrawData();
    int32_t vertexOffset   = 0;
    uint32_t indexOffset   = 0;

    if (imDrawData->CmdListsCount > 0)
    {
        auto& currentFrameData = frameData[frameIndex];
        currentFrameData.vertexBuffer.bind(commandBuffer);
        currentFrameData.indexBuffer.bind(commandBuffer);
        for (int32_t i = 0; i < imDrawData->CmdListsCount; i++)
        {
            const ImDrawList* cmd_list = imDrawData->CmdLists[i];
            for (int32_t j = 0; j < cmd_list->CmdBuffer.Size; j++)
            {
                const ImDrawCmd* pcmd = &cmd_list->CmdBuffer[j];

                float x0 = std::max(pcmd->ClipRect.x * fb_scale.x, 0.0f);
                float y0 = std::max(pcmd->ClipRect.y * fb_scale.y, 0.0f);
                float x1 = std::min(pcmd->ClipRect.z * fb_scale.x, fb_width);
                float y1 = std::min(pcmd->ClipRect.w * fb_scale.y, fb_height);
                if (x1 <= x0 || y1 <= y0)
                {
                    // Completely clipped. Without this check the extent underflows.
                    indexOffset += pcmd->ElemCount;
                    continue;
                }

                // The command's texture (S36): the font, a frame texture or an added texture; an unknown ID is not
                // drawn
                const ImTextureID id  = pcmd->GetTexID();
                vk::DescriptorSet set = fontSet;
                if (id >= kFrameTextureBase)
                {
                    const size_t n = size_t(id - kFrameTextureBase);
                    if (frameIndex >= frameTextureCounts.size() || n >= frameTextureCounts[frameIndex])
                    {
                        indexOffset += pcmd->ElemCount;
                        continue;
                    }
                    set = frameTextureSets[frameIndex][n];
                }
                else if (id != kFontTexture)
                {
                    auto it = textures.find(id);
                    if (it == textures.end())
                    {
                        indexOffset += pcmd->ElemCount;
                        continue;
                    }
                    set = it->second;
                }
                if (set != bound)
                {
                    cmd.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, pipelineLayout, 0, set, nullptr);
                    bound = set;
                }

                VkRect2D scissorRect;
                scissorRect.offset.x      = (int32_t)x0;
                scissorRect.offset.y      = (int32_t)y0;
                scissorRect.extent.width  = (uint32_t)(x1 - x0);
                scissorRect.extent.height = (uint32_t)(y1 - y0);
                vkCmdSetScissor(commandBuffer, 0, 1, &scissorRect);
                vkCmdDrawIndexed(commandBuffer, pcmd->ElemCount, 1, indexOffset,
                                 vertexOffset + (int32_t)pcmd->VtxOffset, 0);
                indexOffset += pcmd->ElemCount;
            }
            vertexOffset += cmd_list->VtxBuffer.Size;
        }
    }
}


ImTextureID ImGuiVulkanRenderer::addTexture(vk::ImageView view, vk::Sampler sampler, vk::ImageLayout layout)
{
    SAIGA_ASSERT(base, "ImGuiVulkanRenderer::addTexture before initResources");
    // A raw set: the view and sampler may belong to no Texture
    vk::DescriptorSet set = createRawDescriptorSet();
    vk::DescriptorImageInfo info(sampler, view, layout);
    const uint32_t binding = reflection().resource("fontSampler")->binding;
    device.updateDescriptorSets(
        {vk::WriteDescriptorSet(set, binding, 0, 1, vk::DescriptorType::eCombinedImageSampler, &info, nullptr, nullptr)},
        nullptr);
    const ImTextureID id = nextTexture++;
    textures.emplace(id, set);
    return id;
}

void ImGuiVulkanRenderer::removeTexture(ImTextureID id)
{
    auto it = textures.find(id);
    SAIGA_ASSERT(it != textures.end(), "ImGuiVulkanRenderer::removeTexture: unknown texture");
    if (it == textures.end()) return;
    auto* pool = &base->descriptorPool;
    auto set   = it->second;
    base->deferDelete([pool, set]() { pool->freeDescriptorSet(set); });
    textures.erase(it);
}

ImTextureID ImGuiVulkanRenderer::frameTexture(vk::ImageView view, vk::Sampler sampler, vk::ImageLayout layout)
{
    SAIGA_ASSERT(base, "ImGuiVulkanRenderer::frameTexture before initResources");
    for (size_t i = 0; i < pendingFrameTextures.size(); ++i)
    {
        const auto& info = pendingFrameTextures[i];
        if (info.imageView == view && info.sampler == sampler && info.imageLayout == layout)
        {
            return kFrameTextureBase + ImTextureID(i);
        }
    }
    pendingFrameTextures.emplace_back(sampler, view, layout);
    return kFrameTextureBase + ImTextureID(pendingFrameTextures.size() - 1);
}

ImTextureID ImGuiVulkanRenderer::frameTexture(Texture& texture)
{
    const vk::DescriptorImageInfo info = texture.getDescriptorInfo();
    return frameTexture(info.imageView, info.sampler, info.imageLayout);
}

ImTextureID ImGuiVulkanRenderer::frameTexture(Texture& texture, const Sampler& sampler)
{
    const vk::DescriptorImageInfo info = texture.getDescriptorInfo(sampler);
    return frameTexture(info.imageView, info.sampler, info.imageLayout);
}

void ImGuiVulkanRenderer::clearFrameTextures()
{
    pendingFrameTextures.clear();
}

void ImGuiVulkanRenderer::endFrame()
{
    ImGui::Render();
}



ImGuiVulkanRenderer::FrameData::FrameData(VulkanBase& base, const uint32_t maxVertexCount, const uint32_t maxIndexCount)
{
    indexBuffer.init(base, maxIndexCount,
                     vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
    vertexBuffer.init(base, maxVertexCount,
                      vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);

    SAIGA_ASSERT(vertexBuffer.isMapped() && indexBuffer.isMapped(), "ImGui buffers must be mapped");

    vertexData = (ImDrawVert*)vertexBuffer.getMappedPointer();
    indexData  = (ImDrawIdx*)indexBuffer.getMappedPointer();
}

void ImGuiVulkanRenderer::FrameData::destroy(VulkanBase& base)
{
    vertexBuffer.destroy();
    indexBuffer.destroy();
}
}  // namespace Vulkan
}  // namespace Saiga
