/*
 * UI overlay class using ImGui
 *
 * Copyright (C) 2017 by Sascha Willems - www.saschawillems.de
 *
 * This code is licensed under the MIT license (MIT) (http://opensource.org/licenses/MIT)
 */

#include "ImGuiVulkanRenderer.h"

#include "saiga/core/imgui/imgui.h"
#include "saiga/core/imgui/imgui_internal.h"
#include "saiga/core/math/imath.h"
#include "saiga/core/util/fileChecker.h"

#include <cstring>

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
    // ImGui's textures first: they are added textures too. Of this renderer's context (destroyed after this, by
    // ImGuiRenderer), which need not be the current one when several renderers are destroyed in turn.
    for (ImTextureData* tex : ImGui::GetPlatformIO(imguiContext()).Textures)
    {
        if (tex->BackendUserData) destroyTexture(tex);
    }
    for (auto& t : textures)
    {
        auto* pool = &base->descriptorPool;
        auto set   = t.second;
        base->deferDelete([pool, set]() { pool->freeDescriptorSet(set); });
    }
    textures.clear();
    frameData.clear();
    imguiSampler.destroy();
    Pipeline::destroy();
}


void ImGuiVulkanRenderer::initResources(VulkanBase& _base, const RenderingFormats& formats)
{
    this->base         = &_base;
    this->vulkanDevice = &_base;


    PipelineBase::init(_base);

    ImGuiIO& io = ImGui::GetIO();
    io.BackendFlags |= ImGuiBackendFlags_RendererHasVtxOffset;
    // ImGui asks for its textures (the font atlas) in ImDrawData::Textures, see updateTextures
    io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures;

    {
        // Bilinear: ImGui's baked lines and anti-aliased edges need it
        SamplerParameters samplerParameters;
        samplerParameters.setFilter(vk::Filter::eLinear);
        samplerParameters.setAddressMode(vk::SamplerAddressMode::eClampToEdge);
        imguiSampler.create(_base, samplerParameters);
    }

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
    }

    frameData.reserve(frameCount);
    for (auto i = 0UL; i < frameCount; ++i) frameData.push_back(createDrawData());

    std::cout << "Vulkan imgui created." << std::endl;
}

std::unique_ptr<ImGuiVulkanRenderer::DrawData> ImGuiVulkanRenderer::createDrawData()
{
    SAIGA_ASSERT(base, "ImGuiVulkanRenderer::createDrawData before initResources");
    return std::make_unique<DrawData>(*base, initialMaxVertexCount, initialMaxIndexCount);
}

void ImGuiVulkanRenderer::updateBuffers(vk::CommandBuffer cmd, size_t index)
{
    updateBuffers(cmd, *frameData[index]);
}

void ImGuiVulkanRenderer::updateBuffers(vk::CommandBuffer cmd, DrawData& draw)
{
    ImDrawData* imDrawData = ImGui::GetDrawData();
    SAIGA_ASSERT(imDrawData);

    // Outside of rendering, before the draws that sample the textures
    updateTextures(cmd);

    // The frame textures, into the draw's sets: its previous draw is done (the renderer waited for the frame slot).
    auto& sets = draw.textureSets;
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
    draw.textureCount = pendingFrameTextures.size();

    vertexCount = imDrawData->TotalVtxCount;
    indexCount  = imDrawData->TotalIdxCount;

    if (vertexCount == 0 || indexCount == 0)
    {
        return;
    }

    draw.resizeIfNecessary(vertexCount, indexCount);

    ImDrawVert* vtxDst = draw.vertexData;
    ImDrawIdx* idxDst  = draw.indexData;

    for (int n = 0; n < imDrawData->CmdListsCount; n++)
    {
        const ImDrawList* cmd_list = imDrawData->CmdLists[n];
        memcpy(vtxDst, cmd_list->VtxBuffer.Data, cmd_list->VtxBuffer.Size * sizeof(ImDrawVert));
        memcpy(idxDst, cmd_list->IdxBuffer.Data, cmd_list->IdxBuffer.Size * sizeof(ImDrawIdx));
        vtxDst += cmd_list->VtxBuffer.Size;
        idxDst += cmd_list->IdxBuffer.Size;
    }
}

void ImGuiVulkanRenderer::render(vk::CommandBuffer commandBuffer, size_t frameIndex)
{
    render(commandBuffer, *frameData[frameIndex]);
}

void ImGuiVulkanRenderer::render(vk::CommandBuffer commandBuffer, DrawData& draw)
{
    // A frame without geometry may still have user callbacks
    ImDrawData* imDrawData = ImGui::GetDrawData();
    if (!imDrawData || imDrawData->CmdListsCount == 0) return;

    ImGuiIO& io = ImGui::GetIO();

    vk::CommandBuffer cmd = commandBuffer;

    // ImGui works in window coordinates (DisplaySize), the swap chain has the framebuffer size, which is larger with
    // display scaling. The viewport covers the framebuffer and the clip rects are scaled to it.
    ImVec2 fb_scale = io.DisplayFramebufferScale;
    float fb_width  = io.DisplaySize.x * fb_scale.x;
    float fb_height = io.DisplaySize.y * fb_scale.y;
    if (fb_width <= 0 || fb_height <= 0) return;

    // Each command binds the set of its texture (the sets of addTexture are raw: their layout never changes)
    vk::DescriptorSet bound;
    // The pipeline, viewport, UI scale and buffers: at the start and again after a user callback asked for it
    // (ImDrawCallback_ResetRenderState)
    auto setupRenderState = [&]() -> bool
    {
        if (!Pipeline::bind(commandBuffer)) return false;
        VkViewport viewport = vks::initializers::viewport(fb_width, fb_height, 0.0f, 1.0f);
        vkCmdSetViewport(commandBuffer, 0, 1, &viewport);
        // UI scale and translate via push constants (in window coordinates)
        pushConstBlock.scale     = vec2(2.0f / io.DisplaySize.x, 2.0f / io.DisplaySize.y);
        pushConstBlock.translate = make_vec2(-1.0f);
        pushConstant(cmd, pushConstBlock);
        draw.vertexBuffer.bind(commandBuffer);
        draw.indexBuffer.bind(commandBuffer);
        bound = vk::DescriptorSet();
        return true;
    };
    if (!setupRenderState()) return;

    // The lists lie one after the other in the buffers (updateBuffers). Each command draws from its own offsets into
    // its list: the commands need not be in the order of their indices (ImGui moves the dimmed background of a modal
    // window to the front of the window's list, while its indices stay at the end).
    int32_t listVertexOffset = 0;
    uint32_t listIndexOffset = 0;
    for (int32_t i = 0; i < imDrawData->CmdListsCount; i++)
    {
        const ImDrawList* cmd_list = imDrawData->CmdLists[i];
        for (int32_t j = 0; j < cmd_list->CmdBuffer.Size; j++)
        {
            const ImDrawCmd* pcmd = &cmd_list->CmdBuffer[j];

            if (pcmd->UserCallback)
            {
                if (pcmd->UserCallback == ImDrawCallback_ResetRenderState)
                {
                    if (!setupRenderState()) return;
                }
                else
                {
                    RenderState state{commandBuffer, vec2(fb_width, fb_height)};
                    ImGuiPlatformIO& platform     = ImGui::GetPlatformIO();
                    platform.Renderer_RenderState = &state;
                    pcmd->UserCallback(cmd_list, pcmd);
                    platform.Renderer_RenderState = nullptr;
                }
                continue;
            }

            float x0 = std::max(pcmd->ClipRect.x * fb_scale.x, 0.0f);
            float y0 = std::max(pcmd->ClipRect.y * fb_scale.y, 0.0f);
            float x1 = std::min(pcmd->ClipRect.z * fb_scale.x, fb_width);
            float y1 = std::min(pcmd->ClipRect.w * fb_scale.y, fb_height);
            // Completely clipped. Without this check the extent underflows.
            if (x1 <= x0 || y1 <= y0) continue;

            // The command's texture: a frame texture or an added texture (also ImGui's own, e.g. the font
            // atlas); an unknown ID is not drawn
            const ImTextureID id = pcmd->GetTexID();
            vk::DescriptorSet set;
            if (id >= kFrameTextureBase)
            {
                const size_t n = size_t(id - kFrameTextureBase);
                if (n >= draw.textureCount) continue;
                set = draw.textureSets[n];
            }
            else
            {
                auto it = textures.find(id);
                if (it == textures.end()) continue;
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
            vkCmdDrawIndexed(commandBuffer, pcmd->ElemCount, 1, listIndexOffset + pcmd->IdxOffset,
                             listVertexOffset + (int32_t)pcmd->VtxOffset, 0);
        }
        listVertexOffset += cmd_list->VtxBuffer.Size;
        listIndexOffset += cmd_list->IdxBuffer.Size;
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

void ImGuiVulkanRenderer::updateTextures(vk::CommandBuffer cmd)
{
    ImDrawData* drawData = ImGui::GetDrawData();
    if (!drawData || !drawData->Textures) return;
    for (ImTextureData* tex : *drawData->Textures)
    {
        switch (tex->Status)
        {
            case ImTextureStatus_WantCreate:
                createTexture(cmd, tex);
                break;
            case ImTextureStatus_WantUpdates:
            {
                auto* data = static_cast<ImGuiTexture*>(tex->BackendUserData);
                SAIGA_ASSERT(data, "ImGuiVulkanRenderer: an update of a texture that was not created");
                uploadRects(cmd, data->texture, tex, tex->Updates.Data, tex->Updates.Size);
                tex->SetStatus(ImTextureStatus_OK);
                break;
            }
            case ImTextureStatus_WantDestroy:
                // Frames in flight may still sample it: destroyTexture defers the deletions.
                if (tex->UnusedFrames > 0) destroyTexture(tex);
                break;
            default:
                break;
        }
    }
}

Texture2D* ImGuiVulkanRenderer::imguiTexture(ImTextureID id)
{
    if (id == ImTextureID_Invalid) return nullptr;
    for (ImTextureData* tex : ImGui::GetPlatformIO().Textures)
    {
        auto* data = static_cast<ImGuiTexture*>(tex->BackendUserData);
        if (data && data->id == id) return &data->texture;
    }
    return nullptr;
}

void ImGuiVulkanRenderer::createTexture(vk::CommandBuffer cmd, ImTextureData* tex)
{
    SAIGA_ASSERT(tex->TexID == ImTextureID_Invalid && tex->BackendUserData == nullptr);
    SAIGA_ASSERT(tex->Format == ImTextureFormat_RGBA32, "ImGuiVulkanRenderer: only RGBA32 textures");
    auto* data = new ImGuiTexture();
    data->texture.create(*base, (uint32_t)tex->Width, (uint32_t)tex->Height, vk::Format::eR8G8B8A8Unorm,
                         vk::ImageUsageFlagBits::eSampled);
    ImTextureRect whole;
    whole.x = 0;
    whole.y = 0;
    whole.w = (unsigned short)tex->Width;
    whole.h = (unsigned short)tex->Height;
    uploadRects(cmd, data->texture, tex, &whole, 1);

    const vk::DescriptorImageInfo info = data->texture.getDescriptorInfo(imguiSampler);
    data->id                           = addTexture(info.imageView, info.sampler, info.imageLayout);
    imguiTextureCount++;
    tex->BackendUserData = data;
    tex->SetTexID(data->id);
    tex->SetStatus(ImTextureStatus_OK);
}

void ImGuiVulkanRenderer::uploadRects(vk::CommandBuffer cmd, Texture2D& texture, ImTextureData* tex,
                                      const ImTextureRect* rects, int count)
{
    if (count <= 0) return;

    // The rectangles' rows, tightly packed one after the other in one staging buffer
    size_t bytes = 0;
    for (int i = 0; i < count; ++i) bytes += size_t(rects[i].w) * rects[i].h * tex->BytesPerPixel;
    auto staging = std::make_shared<StagingBuffer>();
    staging->init(*base, bytes);
    std::vector<unsigned char> packed(bytes);
    std::vector<vk::BufferImageCopy> regions;
    size_t offset = 0;
    for (int i = 0; i < count; ++i)
    {
        const ImTextureRect& r     = rects[i];
        const size_t rowBytes      = size_t(r.w) * tex->BytesPerPixel;
        vk::BufferImageCopy region = staging->getBufferImageCopy(offset);
        region.imageSubresource    = vk::ImageSubresourceLayers(vk::ImageAspectFlagBits::eColor, 0, 0, 1);
        region.imageOffset         = vk::Offset3D(r.x, r.y, 0);
        region.imageExtent         = vk::Extent3D(r.w, r.h, 1);
        regions.push_back(region);
        for (int y = 0; y < r.h; ++y)
        {
            std::memcpy(packed.data() + offset + y * rowBytes, tex->GetPixelsAt(r.x, r.y + y), rowBytes);
        }
        offset += rowBytes * r.h;
    }
    staging->upload(packed.data(), bytes);

    // Earlier frames sampled the texture: the transition orders the copy after them (same queue).
    texture.transitionImageLayout(cmd, vk::ImageLayout::eTransferDstOptimal);
    cmd.copyBufferToImage(staging->createInfo().buffer, texture.memoryLocation->data.image,
                          vk::ImageLayout::eTransferDstOptimal, regions);
    texture.transitionImageLayout(cmd, vk::ImageLayout::eShaderReadOnlyOptimal);
    // The copy runs with this frame
    base->deferDelete([staging]() { staging->destroyImmediately(); });
}

void ImGuiVulkanRenderer::destroyTexture(ImTextureData* tex)
{
    auto* data = static_cast<ImGuiTexture*>(tex->BackendUserData);
    if (data)
    {
        removeTexture(data->id);
        imguiTextureCount--;
        // Frames in flight may still sample the image
        std::shared_ptr<ImGuiTexture> owned(data);
        base->deferDelete([owned]() { owned->texture.destroy(); });
    }
    tex->BackendUserData = nullptr;
    tex->SetTexID(ImTextureID_Invalid);
    tex->SetStatus(ImTextureStatus_Destroyed);
}

void ImGuiVulkanRenderer::endFrame()
{
    ImGui::Render();
}



ImGuiVulkanRenderer::DrawData::DrawData(VulkanBase& base, const uint32_t maxVertexCount, const uint32_t maxIndexCount)
    : base(base)
{
    indexBuffer.init(base, maxIndexCount,
                     vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
    vertexBuffer.init(base, maxVertexCount,
                      vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);

    SAIGA_ASSERT(vertexBuffer.isMapped() && indexBuffer.isMapped(), "ImGui buffers must be mapped");

    vertexData = (ImDrawVert*)vertexBuffer.getMappedPointer();
    indexData  = (ImDrawIdx*)indexBuffer.getMappedPointer();
}

ImGuiVulkanRenderer::DrawData::~DrawData()
{
    for (auto set : textureSets)
    {
        auto* pool = &base.descriptorPool;
        base.deferDelete([pool, set]() { pool->freeDescriptorSet(set); });
    }
    vertexBuffer.destroy();
    indexBuffer.destroy();
}

void ImGuiVulkanRenderer::DrawData::resizeIfNecessary(uint32_t vertexCount, uint32_t indexCount)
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
}  // namespace Vulkan
}  // namespace Saiga
