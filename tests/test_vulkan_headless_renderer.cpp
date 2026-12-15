/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/core/imgui/imgui.h"
#include "saiga/vulkan/FrameTimings.h"
#include "saiga/vulkan/VulkanAsset.h"
#include "saiga/vulkan/buffer/ReadbackQueue.h"
#include "saiga/vulkan/imgui/ImGuiVulkanRenderer.h"
#include "saiga/vulkan/renderModules/AssetRenderer.h"
#include "saiga/vulkan/renderModules/TextureDisplay.h"
#include "saiga/vulkan/texture/RenderTarget.h"

#include <chrono>
#include <thread>

#include "vulkan_test_context.h"

using namespace Saiga;

// The forward renderer with a HeadlessWindow: it renders into offscreen images, which are read back.
class VulkanHeadlessRenderer : public VulkanTest
{
};

// Regression (CodeRabbit, S13): durations were computed from converted timestamps without the mask of the valid bits,
// so a section across a wrap of a 36-bit counter became huge (no device needed)
TEST(FrameTimings, TimestampDifferenceAcrossAWrap)
{
    const uint64_t mask = (uint64_t(1) << 36) - 1;
    EXPECT_DOUBLE_EQ(Vulkan::timestampDifferenceMs(mask - 9, 10, mask, 1.0), 20 * 1e-6);
    EXPECT_DOUBLE_EQ(Vulkan::timestampDifferenceMs(1000, 3000, mask, 2.0), 4000 * 1e-6);
}

TEST_F(VulkanHeadlessRenderer, ClearColor)
{
    auto img = RenderFrame();
    ASSERT_EQ(img.w, width);
    ASSERT_EQ(img.h, height);
    for (int y = 0; y < img.h; ++y)
        for (int x = 0; x < img.w; ++x) ASSERT_EQ(img(y, x), ClearColor()) << "at " << x << "," << y;
}

// More frames than frames in flight, so every offscreen image is reused.
TEST_F(VulkanHeadlessRenderer, ManyFrames)
{
    int rendered   = 0;
    app.onRender   = [&](vk::CommandBuffer) { rendered++; };
    int transfered = 0;
    app.onTransfer = [&](vk::CommandBuffer) { transfered++; };

    for (int i = 0; i < 5; ++i)
    {
        auto img = RenderFrame();
        ASSERT_EQ(img.w, width);
        EXPECT_EQ(img(0, 0), ClearColor());
    }
    window->renderFrames(4);

    EXPECT_EQ(rendered, 9);
    EXPECT_EQ(transfered, 9);
    EXPECT_EQ(app.updates, 9);
}

TEST_F(VulkanHeadlessRenderer, TextureDisplay)
{
    Vulkan::Texture2D texture;
    {
        TemplatedImage<ucvec4> img(4, 4);
        img.getImageView().set(ucvec4(255, 0, 0, 255));
        texture.fromImage(base(), img);
    }

    Vulkan::TextureDisplay display;
    display.init(base(), renderer->renderingFormats());
    auto set = display.createAndUpdateDescriptorSet(texture);

    // A red rectangle at [8,24) x [4,20)
    bool bound   = false;
    app.onRender = [&](vk::CommandBuffer cmd)
    {
        bound = display.bind(cmd);
        if (bound) display.renderTexture(cmd, set, vec2(8, 4), vec2(16, 16));
    };

    auto img = RenderFrame();
    ASSERT_TRUE(bound);
    ASSERT_EQ(img.w, width);

    ucvec4 red(255, 0, 0, 255);
    EXPECT_EQ(img(4, 8), red);
    EXPECT_EQ(img(12, 16), red);
    EXPECT_EQ(img(19, 23), red);

    EXPECT_EQ(img(3, 8), ClearColor());
    EXPECT_EQ(img(4, 7), ClearColor());
    EXPECT_EQ(img(20, 23), ClearColor());
    EXPECT_EQ(img(19, 24), ClearColor());
    EXPECT_EQ(img(40, 50), ClearColor());
}

TEST_F(VulkanHeadlessRenderer, ColoredAsset)
{
    // A triangle around the center in clip space (identity view and projection). Both windings, so it is visible
    // independent of the culling.
    Vulkan::VulkanVertexColoredAsset triangle;
    for (vec3 p : {vec3(-0.5f, -0.5f, 0.5f), vec3(0.5f, -0.5f, 0.5f), vec3(0, 0.5f, 0.5f)})
    {
        VertexNC v(p, vec3(0, 0, 1), vec3(0, 1, 0));
        triangle.addVertex(v);
    }
    triangle.addFace(0, 1, 2);
    triangle.addFace(0, 2, 1);
    triangle.init(base());

    Vulkan::AssetRenderer assetRenderer;
    assetRenderer.init(base(), renderer->renderingFormats());

    app.onTransfer = [&](vk::CommandBuffer cmd)
    { assetRenderer.updateUniformBuffers(cmd, mat4::Identity(), mat4::Identity()); };

    bool bound   = false;
    app.onRender = [&](vk::CommandBuffer cmd)
    {
        bound = assetRenderer.bind(cmd);
        if (bound)
        {
            assetRenderer.pushModel(cmd, mat4::Identity());
            triangle.render(cmd);
        }
    };

    auto img = RenderFrame();
    ASSERT_TRUE(bound);
    ASSERT_EQ(img.w, width);

    // The shaded color depends on the lighting, but green is the only channel of the vertex color.
    ucvec4 center = img(height / 2, width / 2);
    EXPECT_NE(center, ClearColor());
    EXPECT_GT(center(1), center(0));
    EXPECT_GT(center(1), center(2));

    EXPECT_EQ(img(0, 0), ClearColor());
    EXPECT_EQ(img(height - 1, 0), ClearColor());
    EXPECT_EQ(img(0, width - 1), ClearColor());
    EXPECT_EQ(img(height - 1, width - 1), ClearColor());
}

// S36 (A8): ImGui::Image of a texture added to the ImGui renderer appears in the frame (each draw command binds the
// descriptor set of its texture ID; the font keeps its own); a removed texture is released through deferDelete and the
// frames go on without it
namespace
{
struct ImageGuiApp : public Vulkan::VulkanForwardRenderingInterface, public Updating
{
    ImTextureID texture = ImTextureID_Invalid;
    // Called in renderGUI if set: the frame's texture (e.g. a frame texture)
    std::function<ImTextureID()> frameTexture;
    // > 0: the text in this font size (ImGui rasterizes the glyphs of a new size into its atlas)
    float fontSize = 0;
    std::function<void(vk::CommandBuffer)> onTransfer;
    void transfer(vk::CommandBuffer cmd) override
    {
        if (onTransfer) onTransfer(cmd);
    }
    void render(vk::CommandBuffer) override {}
    void update(float) override {}
    void renderGUI() override
    {
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
        ImGui::Begin("image", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings);
        if (fontSize > 0) ImGui::PushFont(nullptr, fontSize);
        ImGui::Text("text");
        if (fontSize > 0) ImGui::PopFont();
        if (frameTexture) texture = frameTexture();
        if (texture != ImTextureID_Invalid)
        {
            ImGui::SetCursorPos(ImVec2(16, 16));
            ImGui::Image(texture, ImVec2(16, 16));
        }
        ImGui::End();
        ImGui::PopStyleVar(2);
    }
};
}  // namespace

TEST(VulkanImGui, ImageDraws)
{
    if (!Vulkan::Instance::suitableDeviceAvailable()) GTEST_SKIP() << "No Vulkan 1.3 device available";
    WindowParameters wp;
    wp.width  = 64;
    wp.height = 48;
    wp.saigaParameters.shaderDirectory.push_back(SAIGA_PROJECT_SOURCE_DIR "/shader");
    wp.imguiParameters.enable = true;
    Vulkan::VulkanParameters vp;
    vp.enableImgui = true;
    auto window    = std::make_unique<Vulkan::HeadlessWindow>(wp);
    auto renderer  = std::make_unique<Vulkan::VulkanForwardRenderer>(*window, vp);
    ImageGuiApp app;
    renderer->setRenderObject(app);
    window->setUpdateObject(app);
    renderer->should_render_imgui      = true;
    Vulkan::ImGuiVulkanRenderer* imgui = renderer->imguiRenderer();
    ASSERT_NE(imgui, nullptr);

    Vulkan::Texture2D texture;
    {
        TemplatedImage<ucvec4> img(4, 4);
        img.getImageView().set(ucvec4(255, 0, 0, 255));
        texture.fromImage(renderer->base(), img);
    }
    const vk::DescriptorImageInfo info = texture.getDescriptorInfo();
    app.texture                        = imgui->addTexture(info.imageView, info.sampler, info.imageLayout);
    EXPECT_NE(app.texture, Vulkan::ImGuiVulkanRenderer::kFontTexture);
    EXPECT_EQ(imgui->textureCount(), 1u);

    auto frame = [&]()
    {
        TemplatedImage<ucvec4> result;
        renderer->requestScreenshot([&](const TemplatedImage<ucvec4>& img) { result = img; });
        window->renderFrames(1);
        return result;
    };
    // The text "text" in the top-left corner is drawn with the font's set (the per-command binding of kFontTexture):
    // some pixel of its rows differs from the window's background (a corner without content)
    auto hasText = [](const TemplatedImage<ucvec4>& img)
    {
        const ucvec4 background = img(img.h - 2, img.w - 2);
        for (int y = 0; y < 13; ++y)
            for (int x = 0; x < 31; ++x)
                if (img(y, x) != background) return true;
        return false;
    };
    // ImGui shows a new window from its second frame on
    frame();
    auto img = frame();
    ASSERT_EQ(img.w, 64);
    const ucvec4 red(255, 0, 0, 255);
    EXPECT_EQ(img(24, 24), red);
    EXPECT_EQ(img(17, 17), red);
    EXPECT_NE(img(40, 40), red);
    EXPECT_NE(img(24, 40), red);
    EXPECT_TRUE(hasText(img));

    // Removed: the command of the unknown ID is not drawn, the frames continue (the set is freed after its frames)
    imgui->removeTexture(app.texture);
    EXPECT_EQ(imgui->textureCount(), 0u);
    auto after = frame();
    ASSERT_EQ(after.w, 64);
    EXPECT_NE(after(24, 24), red);
    EXPECT_TRUE(hasText(after));
    app.texture = ImTextureID_Invalid;
    frame();
    renderer->waitIdle();
    texture.destroy();
}

namespace
{
// A background window with an image and a modal popup with two images, between which a user callback and
// ImDrawCallback_ResetRenderState are recorded. ImGui moves the dimmed background behind a modal window to the front
// of the modal's draw list, while its indices stay at the end of the list: the commands aren't in index order.
struct ModalGuiApp : public Vulkan::VulkanForwardRenderingInterface, public Updating
{
    ImTextureID background = ImTextureID_Invalid, first = ImTextureID_Invalid, second = ImTextureID_Invalid;
    int callbacks = 0;
    void render(vk::CommandBuffer) override {}
    void update(float) override {}
    void renderGUI() override
    {
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_PopupBorderSize, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(0, 0));
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
        ImGui::Begin("background", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings);
        ImGui::SetCursorPos(ImVec2(4, 24));
        ImGui::Image(background, ImVec2(16, 16));
        ImGui::End();

        if (!ImGui::IsPopupOpen("modal")) ImGui::OpenPopup("modal");
        ImGui::SetNextWindowPos(ImVec2(32, 8));
        ImGui::SetNextWindowSize(ImVec2(16, 32));
        if (ImGui::BeginPopupModal(
                "modal", nullptr,
                ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoMove))
        {
            ImGui::Image(first, ImVec2(16, 16));
            ImDrawList* drawList = ImGui::GetWindowDrawList();
            // Counted only with the render state, through which a callback records its own draws
            drawList->AddCallback(
                [](const ImDrawList*, const ImDrawCmd* cmd)
                {
                    auto* state = static_cast<Vulkan::ImGuiVulkanRenderer::RenderState*>(
                        ImGui::GetPlatformIO().Renderer_RenderState);
                    if (state && state->commandBuffer && state->framebufferSize.x() > 0 &&
                        state->framebufferSize.y() > 0)
                        ++*static_cast<int*>(cmd->UserCallbackData);
                },
                &callbacks);
            drawList->AddCallback(ImDrawCallback_ResetRenderState, nullptr);
            ImGui::Image(second, ImVec2(16, 16));
            ImGui::EndPopup();
        }
        ImGui::PopStyleVar(4);
    }
};
}  // namespace

// Each command draws from its own index offset, also when ImGui reorders the commands (the dimmed background of a
// modal window); user callbacks are called and ImDrawCallback_ResetRenderState restores the renderer's state.
TEST(VulkanImGui, ModalAndCallbacksDraw)
{
    if (!Vulkan::Instance::suitableDeviceAvailable()) GTEST_SKIP() << "No Vulkan 1.3 device available";
    WindowParameters wp;
    wp.width  = 64;
    wp.height = 48;
    wp.saigaParameters.shaderDirectory.push_back(SAIGA_PROJECT_SOURCE_DIR "/shader");
    wp.imguiParameters.enable = true;
    Vulkan::VulkanParameters vp;
    vp.enableImgui = true;
    auto window    = std::make_unique<Vulkan::HeadlessWindow>(wp);
    auto renderer  = std::make_unique<Vulkan::VulkanForwardRenderer>(*window, vp);
    ModalGuiApp app;
    renderer->setRenderObject(app);
    window->setUpdateObject(app);
    renderer->should_render_imgui      = true;
    Vulkan::ImGuiVulkanRenderer* imgui = renderer->imguiRenderer();
    ASSERT_NE(imgui, nullptr);

    const ucvec4 red(255, 0, 0, 255), green(0, 255, 0, 255), blue(0, 0, 255, 255);
    Vulkan::Texture2D textures[3];
    const ucvec4 colors[3] = {red, green, blue};
    ImTextureID* ids[3]    = {&app.background, &app.first, &app.second};
    for (int i = 0; i < 3; ++i)
    {
        TemplatedImage<ucvec4> img(4, 4);
        img.getImageView().set(colors[i]);
        textures[i].fromImage(renderer->base(), img);
        const vk::DescriptorImageInfo info = textures[i].getDescriptorInfo();
        *ids[i]                            = imgui->addTexture(info.imageView, info.sampler, info.imageLayout);
    }

    auto frame = [&]()
    {
        TemplatedImage<ucvec4> result;
        renderer->requestScreenshot([&](const TemplatedImage<ucvec4>& img) { result = img; });
        window->renderFrames(1);
        return result;
    };
    // ImGui shows new windows and popups after a few frames and fades the dimmed background in (in 1/6 s)
    for (int i = 0; i < 6; ++i)
    {
        frame();
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    const int callbacksBefore = app.callbacks;
    auto img                  = frame();
    ASSERT_EQ(img.w, 64);
    EXPECT_EQ(app.callbacks, callbacksBefore + 1);
    // The modal's images, the second after the reset of the render state
    EXPECT_EQ(img(16, 40), green);
    EXPECT_EQ(img(32, 40), blue);
    // The background's image behind the dimmed background: still reddish, but no longer pure red
    const ucvec4 dimmed = img(32, 12);
    EXPECT_NE(dimmed, red);
    EXPECT_GT(dimmed.x(), dimmed.y());
    EXPECT_GT(dimmed.x(), dimmed.z());

    renderer->waitIdle();
    for (auto& texture : textures) texture.destroy();
}

// A frame whose only command is a user callback (no geometry) still calls it.
TEST(VulkanImGui, CallbackWithoutGeometry)
{
    if (!Vulkan::Instance::suitableDeviceAvailable()) GTEST_SKIP() << "No Vulkan 1.3 device available";
    struct CallbackGuiApp : public Vulkan::VulkanForwardRenderingInterface, public Updating
    {
        int callbacks = 0;
        void render(vk::CommandBuffer) override {}
        void update(float) override {}
        void renderGUI() override
        {
            ImGui::GetBackgroundDrawList()->AddCallback([](const ImDrawList*, const ImDrawCmd* cmd)
                                                        { ++*static_cast<int*>(cmd->UserCallbackData); }, &callbacks);
        }
    };
    WindowParameters wp;
    wp.width  = 64;
    wp.height = 48;
    wp.saigaParameters.shaderDirectory.push_back(SAIGA_PROJECT_SOURCE_DIR "/shader");
    wp.imguiParameters.enable = true;
    Vulkan::VulkanParameters vp;
    vp.enableImgui = true;
    auto window    = std::make_unique<Vulkan::HeadlessWindow>(wp);
    auto renderer  = std::make_unique<Vulkan::VulkanForwardRenderer>(*window, vp);
    CallbackGuiApp app;
    renderer->setRenderObject(app);
    window->setUpdateObject(app);
    renderer->should_render_imgui = true;

    window->renderFrames(1);
    const int before = app.callbacks;
    window->renderFrames(2);
    EXPECT_EQ(app.callbacks, before + 2);
    renderer->waitIdle();
}

TEST(VulkanImGui, FrameTexturesDraw)
{
    if (!Vulkan::Instance::suitableDeviceAvailable()) GTEST_SKIP() << "No Vulkan 1.3 device available";
    WindowParameters wp;
    wp.width  = 64;
    wp.height = 48;
    wp.saigaParameters.shaderDirectory.push_back(SAIGA_PROJECT_SOURCE_DIR "/shader");
    wp.imguiParameters.enable = true;
    Vulkan::VulkanParameters vp;
    vp.enableImgui = true;
    auto window    = std::make_unique<Vulkan::HeadlessWindow>(wp);
    auto renderer  = std::make_unique<Vulkan::VulkanForwardRenderer>(*window, vp);
    ImageGuiApp app;
    renderer->setRenderObject(app);
    window->setUpdateObject(app);
    renderer->should_render_imgui      = true;
    Vulkan::ImGuiVulkanRenderer* imgui = renderer->imguiRenderer();
    ASSERT_NE(imgui, nullptr);

    const ucvec4 red(255, 0, 0, 255), blue(0, 0, 255, 255);
    auto makeTexture = [&](Vulkan::Texture2D& texture, ucvec4 color)
    {
        TemplatedImage<ucvec4> img(4, 4);
        img.getImageView().set(color);
        texture.fromImage(renderer->base(), img);
    };
    Vulkan::Texture2D redTexture, blueTexture;
    makeTexture(redTexture, red);
    makeTexture(blueTexture, blue);

    auto frame = [&]()
    {
        TemplatedImage<ucvec4> result;
        renderer->requestScreenshot([&](const TemplatedImage<ucvec4>& img) { result = img; });
        window->renderFrames(1);
        return result;
    };

    // Each frame names its texture anew (no addTexture/removeTexture); the same texture twice gives the same ID.
    bool useRed      = true;
    app.frameTexture = [&]()
    {
        Vulkan::Texture2D& texture = useRed ? redTexture : blueTexture;
        const ImTextureID id       = imgui->frameTexture(texture);
        EXPECT_EQ(imgui->frameTexture(texture), id);
        EXPECT_GE(id, Vulkan::ImGuiVulkanRenderer::kFrameTextureBase);
        // Another texture that the frame doesn't draw
        EXPECT_NE(imgui->frameTexture(useRed ? blueTexture : redTexture), id);
        EXPECT_EQ(imgui->frameTextureCount(), 2u);
        return id;
    };
    // ImGui shows a new window from its second frame on
    frame();
    // More frames than frames in flight, so the sets of every frame slot are written again.
    for (int i = 0; i < 6; ++i)
    {
        useRed   = i % 2 == 0;
        auto img = frame();
        ASSERT_EQ(img.w, 64);
        EXPECT_EQ(img(24, 24), useRed ? red : blue) << "frame " << i;
    }
    EXPECT_EQ(imgui->textureCount(), 0u);

    // A frame without frame textures: the previous frame's IDs are gone.
    const ImTextureID old = imgui->frameTexture(redTexture);
    app.frameTexture      = [&]() { return old; };
    auto img              = frame();
    EXPECT_EQ(imgui->frameTextureCount(), 0u);
    EXPECT_NE(img(24, 24), red);
    EXPECT_NE(img(24, 24), blue);

    renderer->waitIdle();
    redTexture.destroy();
    blueTexture.destroy();
}

// ImGui creates and updates its own textures (the font atlas, ImGuiBackendFlags_RendererHasTextures): glyphs of a new
// size are added to the atlas, and an atlas rebuilt at run time (io.Fonts->Clear(), as for another language or UI
// scale) is a new texture; the old one is destroyed once unused.
TEST(VulkanImGui, FontAtlasUpdatesAndRebuilds)
{
    if (!Vulkan::Instance::suitableDeviceAvailable()) GTEST_SKIP() << "No Vulkan 1.3 device available";
    WindowParameters wp;
    wp.width  = 96;
    wp.height = 64;
    wp.saigaParameters.shaderDirectory.push_back(SAIGA_PROJECT_SOURCE_DIR "/shader");
    wp.imguiParameters.enable = true;
    Vulkan::VulkanParameters vp;
    vp.enableImgui = true;
    auto window    = std::make_unique<Vulkan::HeadlessWindow>(wp);
    auto renderer  = std::make_unique<Vulkan::VulkanForwardRenderer>(*window, vp);
    ImageGuiApp app;
    renderer->setRenderObject(app);
    window->setUpdateObject(app);
    renderer->should_render_imgui      = true;
    Vulkan::ImGuiVulkanRenderer* imgui = renderer->imguiRenderer();
    ASSERT_NE(imgui, nullptr);
    EXPECT_TRUE(ImGui::GetIO().BackendFlags & ImGuiBackendFlags_RendererHasTextures);

    auto frame = [&]()
    {
        TemplatedImage<ucvec4> result;
        renderer->requestScreenshot([&](const TemplatedImage<ucvec4>& img) { result = img; });
        window->renderFrames(1);
        return result;
    };
    // Some pixel of the text's rows differs from the background
    auto hasText = [](const TemplatedImage<ucvec4>& img, int rows)
    {
        const ucvec4 background = img(img.h - 2, img.w - 2);
        for (int y = 0; y < rows && y < img.h; ++y)
            for (int x = 0; x < img.w; ++x)
                if (img(y, x) != background) return true;
        return false;
    };
    auto atlasOk = []()
    {
        for (ImTextureData* tex : ImGui::GetPlatformIO().Textures)
            if (tex->Status != ImTextureStatus_OK && tex->Status != ImTextureStatus_Destroyed) return false;
        return true;
    };

    frame();
    auto img = frame();
    EXPECT_TRUE(hasText(img, 13));
    EXPECT_TRUE(atlasOk());

    // A new size: its glyphs go into the atlas (an update, or a larger atlas)
    app.fontSize = 40;
    frame();
    img = frame();
    EXPECT_TRUE(hasText(img, 40));
    EXPECT_TRUE(atlasOk());

    // Rebuilt at run time
    ImGui::GetIO().Fonts->Clear();
    ImGui::GetIO().Fonts->AddFontDefault();
    app.fontSize = 0;
    for (int i = 0; i < 4; ++i) frame();
    img = frame();
    EXPECT_TRUE(hasText(img, 13));
    EXPECT_TRUE(atlasOk());
    // ImGui's textures are not counted as added ones
    EXPECT_EQ(imgui->textureCount(), 0u);

    renderer->waitIdle();
}

// The font atlas holds the frame's glyphs during transfer(), also those of a new font size that ImGui rasterized in
// this frame, so passes recorded there can draw text with it.
TEST(VulkanImGui, FontAtlasInTransfer)
{
    if (!Vulkan::Instance::suitableDeviceAvailable()) GTEST_SKIP() << "No Vulkan 1.3 device available";
    WindowParameters wp;
    wp.width  = 96;
    wp.height = 64;
    wp.saigaParameters.shaderDirectory.push_back(SAIGA_PROJECT_SOURCE_DIR "/shader");
    wp.imguiParameters.enable = true;
    Vulkan::VulkanParameters vp;
    vp.enableImgui = true;
    auto window    = std::make_unique<Vulkan::HeadlessWindow>(wp);
    auto renderer  = std::make_unique<Vulkan::VulkanForwardRenderer>(*window, vp);
    ImageGuiApp app;
    renderer->setRenderObject(app);
    window->setUpdateObject(app);
    renderer->should_render_imgui      = true;
    Vulkan::ImGuiVulkanRenderer* imgui = renderer->imguiRenderer();
    ASSERT_NE(imgui, nullptr);

    // In transfer(): the atlas's texture and the atlas's pixels as ImGui has them in this frame, then the texture's
    // texels once the frame has completed
    int transfers = 0;
    bool found    = false;
    vk::ImageLayout layout;
    std::vector<unsigned char> expected, read;
    app.onTransfer = [&](vk::CommandBuffer cmd)
    {
        transfers++;
        ImTextureData* data      = ImGui::GetIO().Fonts->TexData;
        Vulkan::Texture2D* atlas = imgui->imguiTexture(ImGui::GetIO().Fonts->TexRef.GetTexID());
        found                    = atlas != nullptr;
        if (!atlas) return;
        layout = atlas->getImageLayout();
        expected.assign((const unsigned char*)data->GetPixels(),
                        (const unsigned char*)data->GetPixels() + data->GetSizeInBytes());
        renderer->base().readbacks().readTexture(
            cmd, *atlas, [&](const void* bytes, size_t size)
            { read.assign((const unsigned char*)bytes, (const unsigned char*)bytes + size); });
    };
    auto frame = [&]()
    {
        read.clear();
        window->renderFrames(1);
        renderer->waitIdle();
        renderer->base().readbacks().flush();
    };

    // The first frame creates the atlas
    frame();
    EXPECT_EQ(transfers, 1);
    ASSERT_TRUE(found);
    EXPECT_EQ(layout, vk::ImageLayout::eShaderReadOnlyOptimal);
    ASSERT_FALSE(expected.empty());
    EXPECT_TRUE(read == expected);

    // A new size: its glyphs are added to the atlas in this frame
    app.fontSize = 40;
    frame();
    ASSERT_TRUE(found);
    EXPECT_EQ(layout, vk::ImageLayout::eShaderReadOnlyOptimal);
    EXPECT_TRUE(read == expected);

    // Also while the overlay isn't drawn: the GUI still runs and adds glyphs.
    renderer->should_render_imgui = false;
    app.fontSize                  = 60;
    frame();
    ASSERT_TRUE(found);
    EXPECT_EQ(layout, vk::ImageLayout::eShaderReadOnlyOptimal);
    EXPECT_TRUE(read == expected);
    renderer->should_render_imgui = true;

    // Other IDs are not ImGui's textures
    EXPECT_EQ(imgui->imguiTexture(ImTextureID_Invalid), nullptr);
    EXPECT_EQ(imgui->imguiTexture(ImTextureID(12345)), nullptr);

    app.onTransfer = nullptr;
    renderer->waitIdle();
}

// A second ImGui context (e.g. one laid out for a screenshot) draws into a render target with its own draw data, while
// the window's frames go on with theirs.
TEST(VulkanImGui, SecondContextDrawsIntoARenderTarget)
{
    if (!Vulkan::Instance::suitableDeviceAvailable()) GTEST_SKIP() << "No Vulkan 1.3 device available";
    WindowParameters wp;
    wp.width  = 64;
    wp.height = 48;
    wp.saigaParameters.shaderDirectory.push_back(SAIGA_PROJECT_SOURCE_DIR "/shader");
    wp.imguiParameters.enable = true;
    Vulkan::VulkanParameters vp;
    vp.enableImgui = true;
    auto window    = std::make_unique<Vulkan::HeadlessWindow>(wp);
    auto renderer  = std::make_unique<Vulkan::VulkanForwardRenderer>(*window, vp);
    ImageGuiApp app;
    renderer->setRenderObject(app);
    window->setUpdateObject(app);
    renderer->should_render_imgui      = true;
    Vulkan::ImGuiVulkanRenderer* imgui = renderer->imguiRenderer();
    ASSERT_NE(imgui, nullptr);
    Vulkan::VulkanBase& base = renderer->base();
    window->renderFrames(1);

    Vulkan::Texture2D texture;
    {
        TemplatedImage<ucvec4> img(4, 4);
        img.getImageView().set(ucvec4(0, 255, 0, 255));
        texture.fromImage(base, img);
    }
    const vk::DescriptorImageInfo info = texture.getDescriptorInfo();
    const ImTextureID green            = imgui->addTexture(info.imageView, info.sampler, info.imageLayout);

    const Vulkan::RenderingFormats formats = renderer->renderingFormats();
    Vulkan::RenderTargetParameters parameters;
    parameters.colorFormats = formats.color;
    parameters.depthFormat  = formats.depth;
    parameters.samples      = formats.samples;
    Vulkan::RenderTarget target;
    target.create(base, 32, 32, parameters);
    auto draw = imgui->createDrawData();

    ImGuiContext* main               = ImGui::GetCurrentContext();
    const ImGuiBackendFlags backends = ImGui::GetIO().BackendFlags;
    ImGuiContext* second             = ImGui::CreateContext(ImGui::GetIO().Fonts);
    ImGui::SetCurrentContext(second);
    ImGui::GetIO().BackendFlags = backends;
    ImGui::GetIO().DisplaySize  = ImVec2(32, 32);
    ImGui::GetIO().IniFilename  = nullptr;
    // ImGui shows a new window from its second frame on
    for (int i = 0; i < 2; ++i)
    {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(ImVec2(32, 32));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
        ImGui::Begin("second", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoBackground);
        ImGui::SetCursorPos(ImVec2(8, 8));
        ImGui::Image(green, ImVec2(16, 16));
        ImGui::End();
        ImGui::PopStyleVar();
        ImGui::Render();
    }
    vk::CommandBuffer cmd = base.mainQueue.commandPool.createAndBeginOneTimeBuffer();
    imgui->updateBuffers(cmd, *draw);
    target.begin(cmd, true, vec4(0, 0, 0, 0));
    imgui->render(cmd, *draw);
    target.end(cmd);
    cmd.end();
    base.mainQueue.submitAndWait(cmd);
    base.mainQueue.commandPool.freeCommandBuffer(cmd);
    ImGui::SetCurrentContext(main);
    ImGui::DestroyContext(second);

    const std::vector<uint8_t> pixels = target.colorTexture().download();
    ASSERT_EQ(pixels.size(), 32u * 32u * 4u);
    auto at = [&](int x, int y)
    {
        return ucvec4(pixels[(y * 32 + x) * 4], pixels[(y * 32 + x) * 4 + 1], pixels[(y * 32 + x) * 4 + 2],
                      pixels[(y * 32 + x) * 4 + 3]);
    };
    // Green in both RGBA and BGRA
    EXPECT_EQ(at(16, 16), ucvec4(0, 255, 0, 255));
    EXPECT_EQ(at(9, 22), ucvec4(0, 255, 0, 255));
    EXPECT_EQ(at(28, 28), ucvec4(0, 0, 0, 0));
    EXPECT_EQ(at(4, 16), ucvec4(0, 0, 0, 0));

    // The window's frames are unaffected
    TemplatedImage<ucvec4> result;
    renderer->requestScreenshot([&](const TemplatedImage<ucvec4>& img) { result = img; });
    window->renderFrames(1);
    EXPECT_EQ(result.w, 64);

    renderer->waitIdle();
    imgui->removeTexture(green);
    draw.reset();
    target.destroy();
    texture.destroy();
}

// Each renderer destroys the textures of its own ImGui context, whichever context is current (here none) when
// several renderers are destroyed in turn.
TEST(VulkanImGui, RenderersDestroyTheirOwnTextures)
{
    if (!Vulkan::Instance::suitableDeviceAvailable()) GTEST_SKIP() << "No Vulkan 1.3 device available";
    WindowParameters wp;
    wp.width  = 64;
    wp.height = 48;
    wp.saigaParameters.shaderDirectory.push_back(SAIGA_PROJECT_SOURCE_DIR "/shader");
    wp.imguiParameters.enable = true;
    Vulkan::VulkanParameters vp;
    vp.enableImgui = true;

    struct App
    {
        std::unique_ptr<Vulkan::HeadlessWindow> window;
        std::unique_ptr<Vulkan::VulkanForwardRenderer> renderer;
        ImageGuiApp gui;
    };
    std::vector<std::unique_ptr<App>> apps;
    for (int i = 0; i < 2; ++i)
    {
        auto app      = std::make_unique<App>();
        app->window   = std::make_unique<Vulkan::HeadlessWindow>(wp);
        app->renderer = std::make_unique<Vulkan::VulkanForwardRenderer>(*app->window, vp);
        app->renderer->setRenderObject(app->gui);
        app->window->setUpdateObject(app->gui);
        app->renderer->should_render_imgui = true;
        // Each frame with its renderer's context: the font atlas of each context becomes a texture of its renderer
        ImGui::SetCurrentContext(app->renderer->imguiRenderer()->imguiContext());
        app->window->renderFrames(2);
        apps.push_back(std::move(app));
    }
    for (auto& app : apps) app->renderer->waitIdle();

    ImGui::SetCurrentContext(nullptr);
    for (auto& app : apps)
    {
        app->renderer.reset();
        app->window.reset();
    }
}
