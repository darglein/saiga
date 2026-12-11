/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */


#pragma once

#include "saiga/vulkan/window/Window.h"

#ifndef SAIGA_USE_GLFW
#    error Saiga was compiled without GLFW.
#endif

#ifdef WIN32
// HWND as <Windows.h> declares it (STRICT), without including it here
struct HWND__;
typedef HWND__* HWND;
#endif

struct GLFWwindow;
struct GLFWcursor;

namespace Saiga
{
namespace Vulkan
{
class SAIGA_VULKAN_API GLFWWindow : public VulkanWindow
{
   public:
    GLFWwindow* window = nullptr;

    GLFWWindow(WindowParameters _windowParameters);
    ~GLFWWindow();

    virtual std::unique_ptr<ImGuiVulkanRenderer> createImGui(size_t frameCount) override;

    ivec2 getFramebufferSize() override;
    double refreshRateHz() override;

    void setWindowTitle(const std::string& title) override;
    void setWindowIcon(Image* image) override;
    void requestAttention() override;
    void bringToFront() override;
    void maximize() override;
    float getContentScale() override;
    bool isShown() override;
    void setSize(int width, int height) override;

    void setCursorPosition(int x, int y);
    void showMouseCursor();
    void hideMouseCursor();
    void disableMouseCursor();
    // A cursor of createGLFWcursor or of GLFW (glfwCreateStandardCursor); null: the default arrow
    void setGLFWcursor(GLFWcursor* cursor);
    // From an RGBA8 (UC4) image with the hot spot (midX, midY)
    GLFWcursor* createGLFWcursor(Image* image, int midX, int midY);

#ifdef WIN32
    HWND getNative();
#endif
    std::vector<std::string> getRequiredInstanceExtensions() override;
    void createSurface(VkInstance instance, VkSurfaceKHR* surface) override;
    virtual void update(float dt) override;

   private:
    void create();
};


}  // namespace Vulkan
}  // namespace Saiga
