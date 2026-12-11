/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The Vulkan GLFW window: what a window of the window system can do (as the OpenGL glfw_Window) and a swap chain that
// follows its size. Needs a display (X11 or Wayland) and a Vulkan 1.3 driver, else every test is skipped.

#include "saiga/core/glfw/glfw_eventhandler.h"
#include "saiga/core/glfw/glfw_window_util.h"
#include "saiga/core/glfw/saiga_glfw.h"
#include "saiga/core/image/templatedImage.h"
#include "saiga/core/util/env.h"
#include "saiga/vulkan/Instance.h"
#include "saiga/vulkan/SwapChain.h"
#include "saiga/vulkan/VulkanForwardRenderer.h"
#include "saiga/vulkan/window/GLFWWindow.h"

#include "gtest/gtest.h"

#include <chrono>
#include <cstring>
#include <vector>


using namespace Saiga;

namespace
{
bool DisplayAvailable()
{
#ifdef WIN32
    return true;
#else
    return GetEnvIfSet("DISPLAY") || GetEnvIfSet("WAYLAND_DISPLAY");
#endif
}

WindowParameters Parameters()
{
    WindowParameters params;
    params.name   = "saiga glfw window test";
    params.width  = 320;
    params.height = 240;
    params.hidden = true;
    params.saigaParameters.shaderDirectory.push_back(SAIGA_PROJECT_SOURCE_DIR "/shader");
    return params;
}

class Rendering : public Vulkan::VulkanForwardRenderingInterface
{
};

class VulkanGLFWWindow : public ::testing::Test
{
   protected:
    void SetUp() override
    {
        if (!DisplayAvailable()) GTEST_SKIP() << "No display";
        if (!Vulkan::Instance::suitableDeviceAvailable()) GTEST_SKIP() << "No Vulkan 1.3 device available";
        window = std::make_unique<Vulkan::GLFWWindow>(Parameters());
    }

    void TearDown() override
    {
        renderer.reset();
        window.reset();
    }

    // A renderer without vsync (a hidden window is never shown, which FIFO may wait for)
    void CreateRenderer(uint32_t acquireTimeoutMs = Vulkan::VulkanParameters().acquireTimeoutMs)
    {
        Vulkan::VulkanParameters vulkanParameters;
        vulkanParameters.vsync            = false;
        vulkanParameters.acquireTimeoutMs = acquireTimeoutMs;
        Vulkan::VulkanForwardRenderer::ParameterType params;
        renderer = std::make_unique<Vulkan::VulkanForwardRenderer>(*window, vulkanParameters, params);
        renderer->setRenderObject(rendering);
    }

    // Renders frames until one is captured (a frame that recreates the swap chain captures nothing).
    TemplatedImage<ucvec4> Frame()
    {
        TemplatedImage<ucvec4> result;
        for (int i = 0; i < 10 && result.width == 0; ++i)
        {
            renderer->requestScreenshot([&](const TemplatedImage<ucvec4>& img) { result = img; });
            window->update(0);
            static_cast<Vulkan::VulkanRenderer&>(*renderer).render(RenderInfo());
            renderer->waitIdle();
            renderer->takeScreenshotRequests();
        }
        return result;
    }

    std::unique_ptr<Vulkan::GLFWWindow> window;
    Rendering rendering;
    std::unique_ptr<Vulkan::VulkanForwardRenderer> renderer;
};

}  // namespace

TEST_F(VulkanGLFWWindow, HasTheParametersHints)
{
    ASSERT_TRUE(window->window);
    EXPECT_TRUE(glfwGetWindowAttrib(window->window, GLFW_RESIZABLE));
    EXPECT_TRUE(glfwGetWindowAttrib(window->window, GLFW_DECORATED));
    EXPECT_FALSE(glfwGetWindowAttrib(window->window, GLFW_VISIBLE));
    EXPECT_EQ(glfwGetWindowAttrib(window->window, GLFW_CLIENT_API), GLFW_NO_API);
    // The stored size is the drawable area's
    EXPECT_EQ(window->getFramebufferSize(), ivec2(window->getWidth(), window->getHeight()));
}

TEST_F(VulkanGLFWWindow, InstallsTheEventHandlersCallbacks)
{
    // glfwSet*Callback returns the callback it replaces.
    GLFWwindow* w = window->window;
    EXPECT_EQ(glfwSetFramebufferSizeCallback(w, nullptr), &glfw_EventHandler::window_size_callback);
    EXPECT_EQ(glfwSetCursorPosCallback(w, nullptr), &glfw_EventHandler::cursor_position_callback);
    EXPECT_EQ(glfwSetMouseButtonCallback(w, nullptr), &glfw_EventHandler::mouse_button_callback);
    EXPECT_EQ(glfwSetScrollCallback(w, nullptr), &glfw_EventHandler::scroll_callback);
    EXPECT_EQ(glfwSetCharCallback(w, nullptr), &glfw_EventHandler::character_callback);
    EXPECT_EQ(glfwSetKeyCallback(w, nullptr), &glfw_EventHandler::key_callback);
    EXPECT_EQ(glfwSetDropCallback(w, nullptr), &glfw_EventHandler::drop_callback);
    EXPECT_EQ(glfwSetWindowCloseCallback(w, nullptr), &glfw_EventHandler::close_callback);
    EXPECT_EQ(glfwSetWindowContentScaleCallback(w, nullptr), &glfw_EventHandler::content_scale_callback);
}

TEST_F(VulkanGLFWWindow, WindowOperations)
{
    EXPECT_EQ(window->getWindowTitle(), "saiga glfw window test");
    window->setWindowTitle("renamed");
    EXPECT_EQ(window->getWindowTitle(), "renamed");

    // A hidden window shows nothing of its own.
    EXPECT_FALSE(window->isShown());
    EXPECT_GT(window->getContentScale(), 0.f);

    TemplatedImage<ucvec4> icon(16, 16);
    icon.getImageView().set(ucvec4(255, 0, 0, 255));
    window->setWindowIcon(&icon);

    GLFWcursor* cursor = window->createGLFWcursor(&icon, 8, 8);
    ASSERT_TRUE(cursor);
    window->setGLFWcursor(cursor);
    window->setGLFWcursor(nullptr);
    glfwDestroyCursor(cursor);

    // An image with padded rows (16-byte rows for 3 texels): GLFW gets them packed.
    Image padded;
    padded.create(5, 3, 16, UC4);
    ASSERT_EQ(padded.pitchBytes, 16);
    std::memset(padded.data8(), 255, size_t(padded.pitchBytes) * padded.height);
    window->setWindowIcon(&padded);
    GLFWcursor* paddedCursor = window->createGLFWcursor(&padded, 1, 1);
    ASSERT_TRUE(paddedCursor);
    glfwDestroyCursor(paddedCursor);

    window->hideMouseCursor();
    EXPECT_EQ(glfwGetInputMode(window->window, GLFW_CURSOR), GLFW_CURSOR_HIDDEN);
    window->showMouseCursor();
    EXPECT_EQ(glfwGetInputMode(window->window, GLFW_CURSOR), GLFW_CURSOR_NORMAL);
}

namespace
{
class VetoClose : public glfw_CloseListener
{
   public:
    bool window_close_callback() override { return allow; }
    bool allow = false;
};
}  // namespace

TEST_F(VulkanGLFWWindow, CloseListenerCanVetoClosing)
{
    VetoClose veto;
    glfwSetWindowShouldClose(window->window, GLFW_TRUE);
    glfw_EventHandler::close_callback(window->window);
    EXPECT_FALSE(glfwWindowShouldClose(window->window));

    veto.allow = true;
    glfwSetWindowShouldClose(window->window, GLFW_TRUE);
    glfw_EventHandler::close_callback(window->window);
    EXPECT_TRUE(glfwWindowShouldClose(window->window));
}

TEST_F(VulkanGLFWWindow, SwapChainFollowsTheWindowSize)
{
    CreateRenderer();
    auto first = Frame();
    EXPECT_EQ(first.width, window->getWidth());
    EXPECT_EQ(first.height, window->getHeight());

    // The window manager may resize asynchronously or clamp: the frames follow the drawable area.
    window->setSize(200, 150);
    for (int i = 0; i < 100 && window->getFramebufferSize() == ivec2(first.width, first.height); ++i)
    {
        glfwWaitEventsTimeout(0.01);
    }
    const ivec2 size = window->getFramebufferSize();
    if (size == ivec2(first.width, first.height)) GTEST_SKIP() << "The window system didn't resize the hidden window";

    auto resized = Frame();
    EXPECT_EQ(resized.width, size.x());
    EXPECT_EQ(resized.height, size.y());
    EXPECT_EQ(window->getWidth(), size.x());
    EXPECT_EQ(window->getHeight(), size.y());
}

// Icons and cursors: GLFW reads packed RGBA8 rows, an image with padded rows is packed (no display needed)
TEST(GLFWWindowUtil, PacksPaddedRows)
{
    Image padded;
    padded.create(3, 2, 12, UC4);
    ASSERT_EQ(padded.pitchBytes, 12);
    // Row y: texels (y, x, 0, 255); the padding 0xEE
    std::memset(padded.data8(), 0xEE, size_t(padded.pitchBytes) * padded.height);
    for (int y = 0; y < 3; ++y)
        for (int x = 0; x < 2; ++x)
        {
            unsigned char* p = padded.data8() + y * padded.pitchBytes + x * 4;
            p[0]             = (unsigned char)y;
            p[1]             = (unsigned char)x;
            p[2]             = 0;
            p[3]             = 255;
        }
    std::vector<unsigned char> storage;
    const unsigned char* packed = GLFWWindowUtil::packedRGBA8(padded, storage);
    ASSERT_EQ(packed, storage.data());
    ASSERT_EQ(storage.size(), 3u * 2 * 4);
    for (int y = 0; y < 3; ++y)
        for (int x = 0; x < 2; ++x)
        {
            const unsigned char* p = packed + (y * 2 + x) * 4;
            EXPECT_EQ(p[0], y);
            EXPECT_EQ(p[1], x);
            EXPECT_EQ(p[2], 0);
            EXPECT_EQ(p[3], 255);
        }

    // Tightly packed: the image's own pixels
    TemplatedImage<ucvec4> tight(3, 2);
    std::vector<unsigned char> unused;
    EXPECT_EQ(GLFWWindowUtil::packedRGBA8(tight, unused), tight.data8());
    EXPECT_TRUE(unused.empty());
}

TEST(VulkanSwapChain, ChoosesThePresentMode)
{
    using SC                                = ::VulkanSwapChain;
    const std::vector<VkPresentModeKHR> all = {VK_PRESENT_MODE_FIFO_KHR, VK_PRESENT_MODE_IMMEDIATE_KHR,
                                               VK_PRESENT_MODE_MAILBOX_KHR};
    EXPECT_EQ(SC::choosePresentMode(all, true), VK_PRESENT_MODE_FIFO_KHR);
    EXPECT_EQ(SC::choosePresentMode(all, false), VK_PRESENT_MODE_MAILBOX_KHR);
    EXPECT_EQ(SC::choosePresentMode({VK_PRESENT_MODE_FIFO_KHR, VK_PRESENT_MODE_IMMEDIATE_KHR}, false),
              VK_PRESENT_MODE_IMMEDIATE_KHR);
    // e.g. some Wayland drivers: no IMMEDIATE, and FIFO is the only mode every driver has
    EXPECT_EQ(SC::choosePresentMode({VK_PRESENT_MODE_FIFO_KHR}, false), VK_PRESENT_MODE_FIFO_KHR);
}

// A window the compositor doesn't show must not stop the frame loop (the renderer skips frames when no image comes).
TEST_F(VulkanGLFWWindow, KeepsRenderingWhileHiddenOrMinimized)
{
    // Shown first, so that the window has been mapped by the compositor.
    glfwShowWindow(window->window);
    // A short acquire timeout, so that frames without an image don't take long (the default is 100 ms)
    constexpr uint32_t timeoutMs = 20;
    constexpr int frames         = 20;
    CreateRenderer(timeoutMs);
    ASSERT_GT(Frame().width, 0);

    for (bool minimize : {true, false})
    {
        if (minimize)
            glfwIconifyWindow(window->window);
        else
            glfwHideWindow(window->window);
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < frames; ++i)
        {
            window->update(0);
            static_cast<Vulkan::VulkanRenderer&>(*renderer).render(RenderInfo());
        }
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        // Frames that each waited at most for the acquire timeout, with slack for the rendering and the scheduling
        EXPECT_LT(seconds, frames * timeoutMs / 1000.0 + 2) << (minimize ? "minimized" : "hidden");
        glfwRestoreWindow(window->window);
        glfwShowWindow(window->window);
    }
}
