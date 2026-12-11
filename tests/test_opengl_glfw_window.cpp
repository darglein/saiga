/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The OpenGL GLFW window: the parameters' hints, glfw_EventHandler's callbacks and the window operations. Needs a
// display (X11 or Wayland) and an OpenGL driver, else every test is skipped.

#include "saiga/core/glfw/glfw_eventhandler.h"
#include "saiga/core/glfw/saiga_glfw.h"
#include "saiga/core/image/templatedImage.h"
#include "saiga/core/util/env.h"
#include "saiga/opengl/opengl.h"
#include "saiga/opengl/window/glfw_window.h"

#include "gtest/gtest.h"

#include <memory>
#include <stdexcept>

using namespace Saiga;

namespace
{
class OpenGLGLFWWindow : public ::testing::Test
{
   protected:
    void SetUp() override
    {
#ifndef WIN32
        if (!GetEnvIfSet("DISPLAY") && !GetEnvIfSet("WAYLAND_DISPLAY")) GTEST_SKIP() << "No display";
#endif
        WindowParameters params;
        params.name   = "saiga glfw window test";
        params.width  = 320;
        params.height = 240;
        params.hidden = true;
        params.saigaParameters.shaderDirectory.push_back(SAIGA_PROJECT_SOURCE_DIR "/shader");
        try
        {
            window = std::make_unique<glfw_Window>(params, OpenGLParameters());
        }
        catch (const std::runtime_error& e)
        {
            GTEST_SKIP() << "No OpenGL window: " << e.what();
        }
        if (!window->isCreated()) GTEST_SKIP() << "No OpenGL window";
        // Clear the errors of the window's creation, as OpenGLTest does
        while (glGetError() != GL_NO_ERROR)
        {
        }
    }

    // As OpenGLTest: a test must not leave a GL error behind (the window's context is current until it is destroyed).
    void TearDown() override
    {
        if (window && window->isCreated())
        {
            EXPECT_EQ(glGetError(), GL_NO_ERROR);
        }
        window.reset();
    }

    std::unique_ptr<glfw_Window> window;
};
}  // namespace

TEST_F(OpenGLGLFWWindow, HasTheParametersHintsAndCallbacks)
{
    GLFWwindow* w = window->window;
    ASSERT_TRUE(w);
    EXPECT_TRUE(glfwGetWindowAttrib(w, GLFW_RESIZABLE));
    EXPECT_TRUE(glfwGetWindowAttrib(w, GLFW_DECORATED));
    EXPECT_FALSE(glfwGetWindowAttrib(w, GLFW_VISIBLE));
    EXPECT_EQ(glfwGetWindowAttrib(w, GLFW_CLIENT_API), GLFW_OPENGL_API);

    // glfwSet*Callback returns the callback it replaces.
    EXPECT_EQ(glfwSetFramebufferSizeCallback(w, nullptr), &glfw_EventHandler::window_size_callback);
    EXPECT_EQ(glfwSetKeyCallback(w, nullptr), &glfw_EventHandler::key_callback);
    EXPECT_EQ(glfwSetDropCallback(w, nullptr), &glfw_EventHandler::drop_callback);
    EXPECT_EQ(glfwSetWindowCloseCallback(w, nullptr), &glfw_EventHandler::close_callback);
    EXPECT_EQ(glfwSetWindowContentScaleCallback(w, nullptr), &glfw_EventHandler::content_scale_callback);
}

TEST_F(OpenGLGLFWWindow, WindowOperations)
{
    EXPECT_EQ(window->getWindowTitle(), "saiga glfw window test");
    window->setWindowTitle("renamed");
    EXPECT_EQ(window->getWindowTitle(), "renamed");
    EXPECT_FALSE(window->isShown());
    EXPECT_GT(window->getContentScale(), 0.f);

    TemplatedImage<ucvec4> icon(16, 16);
    icon.getImageView().set(ucvec4(255, 0, 0, 255));
    window->setWindowIcon(&icon);
    GLFWcursor* cursor = window->createGLFWcursor(&icon, 8, 8);
    ASSERT_TRUE(cursor);
    window->setGLFWcursor(nullptr);
    glfwDestroyCursor(cursor);
}
