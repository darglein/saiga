/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "glfw_window_util.h"

#include "saiga/core/glfw/glfw_eventhandler.h"
#include "saiga/core/glfw/saiga_glfw.h"
#include "saiga/core/image/image.h"
#include "saiga/core/math/math.h"
#include "saiga/core/util/assert.h"

#include "internal/noGraphicsAPI.h"

#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace Saiga
{
namespace GLFWWindowUtil
{
GLFWwindow* createWindow(WindowParameters& params)
{
    int monitorCount        = 0;
    GLFWmonitor** monitors  = glfwGetMonitors(&monitorCount);
    GLFWmonitor* monitor    = nullptr;
    const GLFWvidmode* mode = nullptr;
    if (monitorCount > 0)
    {
        params.monitorId = clamp(params.monitorId, 0, monitorCount - 1);
        monitor          = monitors[params.monitorId];
        mode             = glfwGetVideoMode(monitor);
    }

    // Without a monitor (e.g. a session without a display) only windowed modes can work.
    if (!mode && params.fullscreen())
    {
        std::cerr << "No monitor found, falling back to windowed mode." << std::endl;
        params.mode =
            params.borderLess() ? WindowParameters::Mode::WindowedBorderless : WindowParameters::Mode::Windowed;
    }

    // Full screen modes have the monitor's resolution.
    if (params.fullscreen())
    {
        params.width  = mode->width;
        params.height = mode->height;
    }

    glfwWindowHint(GLFW_VISIBLE, params.hidden ? GLFW_FALSE : GLFW_TRUE);
    glfwWindowHint(GLFW_MAXIMIZED, params.mode == WindowParameters::Mode::FullscreenWindowed && params.resizeAble
                                       ? GLFW_TRUE
                                       : GLFW_FALSE);
    glfwWindowHint(GLFW_DECORATED, params.borderLess() ? GLFW_FALSE : GLFW_TRUE);
    glfwWindowHint(GLFW_FLOATING, params.alwaysOnTop ? GLFW_TRUE : GLFW_FALSE);
    glfwWindowHint(GLFW_RESIZABLE, params.resizeAble ? GLFW_TRUE : GLFW_FALSE);
    // The highest refresh rate in full screen
    glfwWindowHint(GLFW_REFRESH_RATE, GLFW_DONT_CARE);

    std::cout << "Creating GLFW Window. " << params.width << "x" << params.height << " Mode=" << (int)params.mode
              << " Fullscreen=" << params.fullscreen() << " Borderless=" << params.borderLess() << std::endl;

    GLFWwindow* window = nullptr;
    switch (params.mode)
    {
        case WindowParameters::Mode::Windowed:
        case WindowParameters::Mode::FullscreenWindowed:
        case WindowParameters::Mode::WindowedBorderless:
            window = glfwCreateWindow(params.width, params.height, params.name.c_str(), nullptr, nullptr);
            break;
        case WindowParameters::Mode::Fullscreen:
            window = glfwCreateWindow(params.width, params.height, params.name.c_str(), monitor, nullptr);
            break;
        case WindowParameters::Mode::FullscreenBorderless:
        {
#ifndef WIN32
            std::cerr << "Windowed Fullscreen may not work on your system." << std::endl;
#endif
            glfwWindowHint(GLFW_RED_BITS, mode->redBits);
            glfwWindowHint(GLFW_GREEN_BITS, mode->greenBits);
            glfwWindowHint(GLFW_BLUE_BITS, mode->blueBits);
            glfwWindowHint(GLFW_REFRESH_RATE, mode->refreshRate);
            window = glfwCreateWindow(params.width, params.height, params.name.c_str(), nullptr, nullptr);
            if (window)
            {
                int xpos, ypos;
                glfwGetMonitorPos(monitor, &xpos, &ypos);
                glfwSetWindowPos(window, xpos, ypos);
            }
            break;
        }
        default:
            SAIGA_EXIT_ERROR("Invalid Window mode");
    }

    if (!window)
    {
        const char* description = nullptr;
        if (glfwGetError(&description) == GLFW_NO_ERROR || !description) description = "Unknown error";
        std::cerr << "glfwCreateWindow failed: " << description << std::endl;
        throw std::runtime_error(description);
    }

    glfwGetFramebufferSize(window, &params.width, &params.height);
    return window;
}

void installEventCallbacks(GLFWwindow* window)
{
    glfwSetFramebufferSizeCallback(window, glfw_EventHandler::window_size_callback);
    glfwSetCursorPosCallback(window, glfw_EventHandler::cursor_position_callback);
    glfwSetMouseButtonCallback(window, glfw_EventHandler::mouse_button_callback);
    glfwSetScrollCallback(window, glfw_EventHandler::scroll_callback);
    glfwSetCharCallback(window, glfw_EventHandler::character_callback);
    glfwSetKeyCallback(window, glfw_EventHandler::key_callback);
    glfwSetDropCallback(window, glfw_EventHandler::drop_callback);
    glfwSetWindowCloseCallback(window, glfw_EventHandler::close_callback);
    glfwSetWindowContentScaleCallback(window, glfw_EventHandler::content_scale_callback);
}

const unsigned char* packedRGBA8(const Image& image, std::vector<unsigned char>& storage)
{
    SAIGA_ASSERT(image.type == UC4, "GLFWWindowUtil::packedRGBA8: the image must be RGBA8 (UC4)");
    const size_t rowBytes = size_t(image.width) * 4;
    if (size_t(image.pitchBytes) == rowBytes) return image.data8();
    storage.resize(rowBytes * image.height);
    for (int y = 0; y < image.height; ++y)
    {
        std::memcpy(storage.data() + y * rowBytes, image.data8() + size_t(y) * image.pitchBytes, rowBytes);
    }
    return storage.data();
}

// `packed` must live until GLFW has read the pixels.
static GLFWimage toGLFWImage(Image* image, const char* function, std::vector<unsigned char>& packed)
{
    if (image->type != UC4)
    {
        std::cout << function << ": the image must be RGBA8 (UC4)." << std::endl;
        SAIGA_ASSERT(0);
    }
    GLFWimage glfwImage;
    glfwImage.width  = image->width;
    glfwImage.height = image->height;
    // GLFW doesn't write the pixels
    glfwImage.pixels = const_cast<unsigned char*>(packedRGBA8(*image, packed));
    return glfwImage;
}

void setIcon(GLFWwindow* window, Image* image)
{
    SAIGA_ASSERT(window);
    std::vector<unsigned char> packed;
    GLFWimage glfwImage = toGLFWImage(image, "GLFWWindowUtil::setIcon", packed);
    glfwSetWindowIcon(window, 1, &glfwImage);
}

GLFWcursor* createCursor(Image* image, int midX, int midY)
{
    std::vector<unsigned char> packed;
    GLFWimage glfwImage = toGLFWImage(image, "GLFWWindowUtil::createCursor", packed);
    return glfwCreateCursor(&glfwImage, midX, midY);
}

void bringToFront(GLFWwindow* window)
{
    if (glfwGetWindowAttrib(window, GLFW_ICONIFIED)) glfwRestoreWindow(window);
    glfwShowWindow(window);
}

float contentScale(GLFWwindow* window)
{
    float xscale, yscale;
    glfwGetWindowContentScale(window, &xscale, &yscale);
    return (xscale + yscale) * 0.5f;
}

bool isShown(GLFWwindow* window)
{
    if (!window) return false;
    return glfwGetWindowAttrib(window, GLFW_VISIBLE) && !glfwGetWindowAttrib(window, GLFW_ICONIFIED);
}

void setFramebufferSize(GLFWwindow* window, int width, int height)
{
    int window_w, window_h, framebuffer_w, framebuffer_h;
    glfwGetWindowSize(window, &window_w, &window_h);
    glfwGetFramebufferSize(window, &framebuffer_w, &framebuffer_h);
    if (framebuffer_w > 0 && framebuffer_h > 0)
    {
        width  = (int)std::lround(double(width) * window_w / framebuffer_w);
        height = (int)std::lround(double(height) * window_h / framebuffer_h);
    }
    glfwSetWindowSize(window, width, height);
}
}  // namespace GLFWWindowUtil
}  // namespace Saiga
