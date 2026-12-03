/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// StandaloneWindow with the headless backend: an OffscreenWindow with ImGui and no window system.
// Every test is skipped without an EGL display. On Mesa's software renderer, as CI does:
//   __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json ctest -R test_opengl_window

#include "saiga/core/imgui/imgui.h"
#include "saiga/core/imgui/imgui_main_menu.h"
#include "saiga/opengl/egl/offscreen_window.h"
#include "saiga/opengl/imgui/imgui_opengl.h"
#include "saiga/opengl/opengl.h"
#include "saiga/opengl/rendering/empty_renderer.h"
#include "saiga/opengl/texture/Texture.h"
#include "saiga/opengl/window/StandaloneWindow.h"

#include "gtest/gtest.h"

#include <cstdio>
#include <fstream>
#include <memory>
#include <vector>

using namespace Saiga;

namespace
{
const ucvec4 background(200, 30, 40, 255);

// As ints, so that a failure prints numbers instead of characters.
ivec4 Pixel(const TemplatedImage<ucvec4>& image, int row, int col)
{
    return image(row, col).cast<int>();
}

// Draws a window that fills the display with the background color and a button in its top left corner.
class HeadlessApp : public StandaloneWindow
{
   public:
    explicit HeadlessApp(const WindowParameters& windowParameters)
        : StandaloneWindow(windowParameters, OpenGLParameters())
    {
        renderer = CreateRenderer<EmptyRenderer>();
        // The editor layout and the log window would cover the test's window.
        editor_gui.enabled    = false;
        console.should_render = false;
    }

    void render(RenderInfo render_info) override
    {
        if (render_info.render_pass != RenderPass::GUI) return;

        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
        ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(background(0) / 255.f, background(1) / 255.f,
                                                        background(2) / 255.f, background(3) / 255.f));
        ImGui::Begin("test", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings);
        if (ImGui::Button("press", ImVec2(100, 50))) presses++;
        if (image != ImTextureID_Invalid)
        {
            ImGui::SetCursorPos(ImVec2(150, 100));
            ImGui::Image(image, ImVec2(50, 50));
        }
        ImGui::End();
        ImGui::PopStyleColor();
        ImGui::PopStyleVar(2);
    }

    // Renders one frame into the default framebuffer and returns it, row 0 at the top.
    TemplatedImage<ucvec4> Frame()
    {
        window->render();
        window->swap();
        glViewport(0, 0, window->getWidth(), window->getHeight());
        return window->ScreenshotDefaultFramebuffer();
    }

    OpenGLWindow& Window() { return *window; }

    ImGuiOpenGLRenderer& ImGuiGL()
    {
        auto* imgui = dynamic_cast<ImGuiOpenGLRenderer*>(renderer->imgui.get());
        SAIGA_ASSERT(imgui);
        return *imgui;
    }

    EmptyRenderer* renderer = nullptr;
    int presses             = 0;
    // Drawn at (150, 100) with a size of 50x50 unless invalid.
    ImTextureID image = ImTextureID_Invalid;
};

// A raw EGL context, created once and released again, tells whether this machine has an EGL display at all.
bool EGLAvailable()
{
    static const bool available = []()
    {
        if (!CreateEGLContext()) return false;
        TerminateEGLContext();
        return true;
    }();
    return available;
}

class OpenGLWindowTest : public ::testing::Test
{
   protected:
    void SetUp() override
    {
        WindowParameters params;
        params.backend = WindowParameters::Backend::Headless;
        params.width   = 320;
        params.height  = 240;
        // Needs SAIGA_WRITE_PROJECT_DIR_TO_HEADER, as the other tests that load files.
        params.saigaParameters.shaderDirectory.push_back(SAIGA_PROJECT_SOURCE_DIR "/shader");
        if (!EGLAvailable()) GTEST_SKIP() << "No EGL display available";
        // On a machine with EGL, a window that can't be created fails the test.
        app = std::make_unique<HeadlessApp>(params);
        // ImGui shows a new window from its second frame on.
        app->Frame();
    }

    void TearDown() override
    {
        // As the OpenGLTest fixture: a test must not leave a GL error behind.
        if (app)
        {
            EXPECT_EQ(glGetError(), GL_NO_ERROR);
        }
        app.reset();
    }

    std::unique_ptr<HeadlessApp> app;
};

}  // namespace

TEST_F(OpenGLWindowTest, CreatesAHeadlessWindow)
{
    OpenGLWindow& window = app->Window();
    EXPECT_TRUE(window.isCreated());
    EXPECT_TRUE(window.isShown());
    EXPECT_EQ(window.getWidth(), 320);
    EXPECT_EQ(window.getHeight(), 240);
    EXPECT_EQ(window.getContentScale(), 1.0f);
    ASSERT_TRUE(app->renderer->imgui);
    EXPECT_STREQ(ImGui::GetIO().BackendPlatformName, "saiga_headless");
    // Viewports would need a platform backend that opens OS windows.
    EXPECT_FALSE(ImGui::GetIO().ConfigFlags & ImGuiConfigFlags_ViewportsEnable);

    window.setWindowTitle("title");
    EXPECT_EQ(window.getWindowTitle(), "title");
}

TEST_F(OpenGLWindowTest, RendersImGuiIntoTheDefaultFramebuffer)
{
    auto frame = app->Frame();
    ASSERT_EQ(frame.width, 320);
    ASSERT_EQ(frame.height, 240);
    // Away from the button.
    EXPECT_EQ(Pixel(frame, 200, 300), background.cast<int>());
    EXPECT_EQ(Pixel(frame, 10, 200), background.cast<int>());
    // The button has its own color.
    EXPECT_NE(Pixel(frame, 25, 50), background.cast<int>());
}

TEST_F(OpenGLWindowTest, TakesInputFromImGuisQueue)
{
    // One event per frame: ImGui spreads a move and a button change of the same frame over two frames.
    auto click = [this](float x, float y)
    {
        ImGuiIO& io = ImGui::GetIO();
        io.AddMousePosEvent(x, y);
        app->Frame();
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
        app->Frame();
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
        app->Frame();
    };

    click(50, 25);
    EXPECT_EQ(app->presses, 1);

    // Away from the button.
    click(250, 200);
    EXPECT_EQ(app->presses, 1);
}

TEST_F(OpenGLWindowTest, Resizes)
{
    app->Window().setSize(400, 100);
    EXPECT_EQ(app->Window().getWidth(), 400);
    EXPECT_EQ(app->Window().getHeight(), 100);

    auto frame = app->Frame();
    ASSERT_EQ(frame.width, 400);
    ASSERT_EQ(frame.height, 100);
    EXPECT_EQ(ImGui::GetIO().DisplaySize.x, 400);
    EXPECT_EQ(ImGui::GetIO().DisplaySize.y, 100);
    EXPECT_EQ(Pixel(frame, 90, 390), background.cast<int>());
    EXPECT_NE(Pixel(frame, 25, 50), background.cast<int>());
}

// A 2x2 texture of a single color.
std::shared_ptr<Texture> SolidTexture(ucvec4 color)
{
    std::vector<ucvec4> texels(4, color);
    auto texture = std::make_shared<Texture>();
    texture->create(2, 2, GL_RGBA, GL_RGBA8, GL_UNSIGNED_BYTE, texels.data());
    return texture;
}

TEST_F(OpenGLWindowTest, DrawsAnAddedTexture)
{
    const ucvec4 green(0, 255, 0, 255);
    auto texture               = SolidTexture(green);
    ImGuiOpenGLRenderer& imgui = app->ImGuiGL();
    imgui.requireAddedTextures = true;
    app->image                 = imgui.addTexture(*texture);
    EXPECT_EQ(imgui.textureCount(), 1u);

    auto frame = app->Frame();
    EXPECT_EQ(Pixel(frame, 125, 175), green.cast<int>());
    EXPECT_TRUE(imgui.unknownTextures().empty());

    app->image = ImTextureID_Invalid;
    imgui.removeTexture(imgui.addTexture(*texture));
    EXPECT_EQ(imgui.textureCount(), 1u);
    imgui.removeTexture(static_cast<ImTextureID>(texture->getId()));
    EXPECT_EQ(imgui.textureCount(), 0u);
}

// A texture name handed to ImGui directly works with OpenGL but draws nothing with Vulkan.
TEST_F(OpenGLWindowTest, FindsTexturesThatWereNotAdded)
{
    auto texture = SolidTexture(ucvec4(0, 0, 255, 255));
    app->image   = static_cast<ImTextureID>(texture->getId());
    app->Frame();
    const std::vector<ImTextureID> unknown = app->ImGuiGL().unknownTextures();
    ASSERT_EQ(unknown.size(), 1u);
    EXPECT_EQ(unknown.front(), app->image);
}

// A glyph rasterized before ImGui renders the frame is on the GPU only after uploadFontAtlas().
TEST_F(OpenGLWindowTest, UploadsNewGlyphsBeforeTheFrameIsRendered)
{
    ImFontAtlas* atlas = ImGui::GetIO().Fonts;
    // A size no frame drew, so its glyphs are new.
    const ImFontGlyph* glyph = atlas->Fonts[0]->GetFontBaked(57.f)->FindGlyph('W');
    ASSERT_TRUE(glyph != nullptr && glyph->Visible);
    const float u0 = glyph->U0, v0 = glyph->V0, u1 = glyph->U1, v1 = glyph->V1;
    EXPECT_NE(atlas->TexData->Status, ImTextureStatus_OK);

    app->ImGuiGL().uploadFontAtlas();
    ImTextureData* tex = atlas->TexData;
    ASSERT_EQ(tex->Status, ImTextureStatus_OK);
    ASSERT_NE(tex->TexID, ImTextureID_Invalid);

    // RGBA, 4 bytes per pixel, as the atlas keeps its pixels.
    std::vector<unsigned char> gpu(static_cast<size_t>(tex->Width) * tex->Height * 4);
    glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(tex->TexID));
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, gpu.data());
    glBindTexture(GL_TEXTURE_2D, 0);

    const int x0 = static_cast<int>(u0 * tex->Width), x1 = static_cast<int>(u1 * tex->Width);
    const int y0 = static_cast<int>(v0 * tex->Height), y1 = static_cast<int>(v1 * tex->Height);
    int covered = 0;
    for (int y = y0; y < y1; ++y)
    {
        for (int x = x0; x < x1; ++x)
        {
            const unsigned char* cpu      = static_cast<const unsigned char*>(tex->GetPixelsAt(x, y));
            const unsigned char* uploaded = &gpu[(static_cast<size_t>(y) * tex->Width + x) * 4];
            for (int c = 0; c < 4; ++c)
            {
                ASSERT_EQ(int(uploaded[c]), int(cpu[c])) << "at " << x << ", " << y;
            }
            if (cpu[3] > 0) covered++;
        }
    }
    EXPECT_GT(covered, 0);
}

TEST_F(OpenGLWindowTest, KeepsTheClipboardInTheProcess)
{
    ImGui::SetClipboardText("copied");
    EXPECT_STREQ(ImGui::GetClipboardText(), "copied");
}

TEST(WindowParameters, ReadsTheBackendFromTheConfigFile)
{
    const char* file = "test_opengl_window_config.ini";
    auto read        = [file](const std::string& value, WindowParameters::Backend before)
    {
        {
            std::ofstream out(file);
            out << "[window]\nwindow_backend = " << value << "\n";
        }
        WindowParameters params;
        params.backend = before;
        params.fromConfigFile(file);
        return params.backend;
    };

    EXPECT_EQ(read("headless", WindowParameters::Backend::GLFW), WindowParameters::Backend::Headless);
    EXPECT_EQ(read("Headless", WindowParameters::Backend::GLFW), WindowParameters::Backend::Headless);
    EXPECT_EQ(read("glfw", WindowParameters::Backend::Headless), WindowParameters::Backend::GLFW);
    // An unknown name keeps the backend.
    EXPECT_EQ(read("egl", WindowParameters::Backend::Headless), WindowParameters::Backend::Headless);
    std::remove(file);
}
