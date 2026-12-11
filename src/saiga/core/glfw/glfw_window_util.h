/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "saiga/config.h"
#include "saiga/core/window/windowParameters.h"

#include <string>
#include <vector>

struct GLFWwindow;
struct GLFWcursor;

namespace Saiga
{
class Image;

/**
 * The operations on a GLFW window that the OpenGL window (glfw_Window) and the Vulkan window (Vulkan::GLFWWindow)
 * share: creating it in the parameters' mode, the event callbacks, and what a window of the window system can do.
 */
namespace GLFWWindowUtil
{
/**
 * Creates the window in the parameters' mode (windowed, maximized, borderless or full screen on monitorId) with the
 * hints of the parameters (visible, decorated, floating, resizable). Set the hints of the graphics API (client API,
 * context version) before. A full screen mode takes the monitor's size; without a monitor it falls back to windowed.
 * Afterwards the parameters' size is the framebuffer size, which differs from the window size with display scaling.
 * Throws std::runtime_error with GLFW's description if the window can't be created.
 */
SAIGA_CORE_API GLFWwindow* createWindow(WindowParameters& params);

/**
 * Installs glfw_EventHandler's callbacks: framebuffer size (the resize listeners), cursor, mouse buttons, scroll, keys,
 * characters, dropped files, close (a close listener can veto) and content scale. An ImGui backend created afterwards
 * chains its own callbacks to these.
 */
SAIGA_CORE_API void installEventCallbacks(GLFWwindow* window);

/**
 * The pixels of an RGBA8 (UC4) image as GLFW reads them for icons and cursors: tightly packed rows. An image with
 * padded rows (pitchBytes > 4 * width) is packed into `storage`, which must live while the pointer is used.
 */
SAIGA_CORE_API const unsigned char* packedRGBA8(const Image& image, std::vector<unsigned char>& storage);

// The image must be RGBA8 (UC4).
SAIGA_CORE_API void setIcon(GLFWwindow* window, Image* image);
// A cursor from an RGBA8 (UC4) image with the hot spot (midX, midY); destroy it with glfwDestroyCursor.
SAIGA_CORE_API GLFWcursor* createCursor(Image* image, int midX, int midY);

// Restores a minimized window and shows it.
SAIGA_CORE_API void bringToFront(GLFWwindow* window);
// The mean of the x and y content scale (display scaling).
SAIGA_CORE_API float contentScale(GLFWwindow* window);
// False while the window is hidden or minimized (also for null).
SAIGA_CORE_API bool isShown(GLFWwindow* window);
// Resizes the window so that its drawable area gets the given size in pixels (GLFW sizes windows in screen
// coordinates, which differ from pixels with display scaling).
SAIGA_CORE_API void setFramebufferSize(GLFWwindow* window, int width, int height);
}  // namespace GLFWWindowUtil
}  // namespace Saiga
