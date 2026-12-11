/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/config.h"
#ifdef SAIGA_USE_GLFW

#    include "saiga/core/glfw/glfw_window_util.h"
#    include "saiga/core/glfw/saiga_glfw.h"
#    include "saiga/core/imgui/imgui_main_menu.h"
#    include "saiga/opengl/imgui/imgui_impl_glfw_gl3.h"

#    include <stdexcept>

#    include "glfw_window.h"


#ifdef WIN32
#include <Windows.h>

#define GLFW_EXPOSE_NATIVE_WIN32
#define GLFW_EXPOSE_NATIVE_WGL
#define GLFW_NATIVE_INCLUDE_NONE
#include <GLFW/glfw3native.h>
#endif

namespace Saiga
{
glfw_Window::glfw_Window(WindowParameters windowParameters, OpenGLParameters openglParameters)
    : OpenGLWindow(windowParameters, openglParameters)
{
    create();
    if (windowParameters.createWindowMenuItem)
    {
        main_menu.AddItem(
            "Saiga", "Window", [this]() { showImgui = !showImgui; }, 295, "F6");
    }
}

glfw_Window::~glfw_Window()
{
    destroy();
}

void glfw_Window::destroy()
{
    cleanupSaiga();
    freeContext();
}



void glfw_Window::loadGLFunctions()
{
    initOpenGL(glfwGetProcAddress);
}


void glfw_Window::getCurrentPrimaryMonitorResolution(int* width, int* height)
{
    GLFWmonitor* primary    = glfwGetPrimaryMonitor();
    const GLFWvidmode* mode = primary ? glfwGetVideoMode(primary) : nullptr;
    if (!mode)
    {
        *width  = 0;
        *height = 0;
        return;
    }

    std::cout << "Video Mode: " << mode->width << " x " << mode->height << " @" << mode->refreshRate << "Hz"
              << std::endl;

    *width  = mode->width;
    *height = mode->height;
}

void glfw_Window::getMaxResolution(int* width, int* height)
{
    GLFWmonitor* primary = glfwGetPrimaryMonitor();
    // get max video mode resolution
    int count               = 0;
    const GLFWvidmode* mode = primary ? glfwGetVideoModes(primary, &count) : nullptr;
    if (!mode || count == 0)
    {
        *width  = 0;
        *height = 0;
        return;
    }
    //    std::cout << "Video modes:" << std::endl;
    //    for (int i = 0; i < count; i++){
    //        std::cout << "Mode "<< i << ": " << mode[i].width << " x "<< mode[i].height << " @" << mode[i].refreshRate
    //        << "Hz" << std::endl;
    //    }

    std::cout << "Native Video Mode: " << mode[count - 1].width << " x " << mode[count - 1].height << " @"
              << mode[count - 1].refreshRate << "Hz" << std::endl;
    *width  = mode[count - 1].width;
    *height = mode[count - 1].height;
}

std::shared_ptr<ImGuiRenderer> glfw_Window::createImGui()
{
    if (windowParameters.imguiParameters.enable)
    {
        return std::make_shared<ImGui_GLFW_Renderer>(window, windowParameters.imguiParameters);
    }
    return {};
}

void glfw_Window::setCursorPosition(int x, int y)
{
    glfwSetCursorPos(window, x, y);
}


void glfw_Window::hideMouseCursor()
{
    glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_HIDDEN);
}

void glfw_Window::showMouseCursor()
{
    glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
}

void glfw_Window::disableMouseCursor()
{
    glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
}

bool glfw_Window::initGlfw()
{
    glfwSetErrorCallback(glfw_Window::error_callback);
    std::cout << "Initializing GLFW." << std::endl;
    /* Initialize the library */
    if (!glfwInit()) return false;
    std::cout << "Initializing GLFW sucessfull!" << std::endl;
    return true;
}



bool glfw_Window::initWindow()
{
    if (!glfw_Window::initGlfw())
    {
        std::cout << "Could not initialize GLFW" << std::endl;
        return false;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, openglParameters.versionMajor);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, openglParameters.versionMinor);

    switch (openglParameters.profile)
    {
        case OpenGLParameters::Profile::ANY:
            // that is the default value
            break;
        case OpenGLParameters::Profile::CORE:
            glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
            break;
        case OpenGLParameters::Profile::COMPATIBILITY:
            glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_COMPAT_PROFILE);
            break;
    }

    glfwWindowHint(GLFW_OPENGL_DEBUG_CONTEXT, openglParameters.debug);
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, openglParameters.forwardCompatible);



    glfwWindowHint(GLFW_DOUBLEBUFFER, 1);

    try
    {
        window = GLFWWindowUtil::createWindow(windowParameters);
    }
    catch (const std::runtime_error&)
    {
        glfwTerminate();
        throw;
    }

    glfwMakeContextCurrent(window);
    window_title = getName();

    // vsync
    glfwSwapInterval(windowParameters.vsync ? 1 : 0);


    // not needed but makes start cleaner
    glfwPollEvents();
    glfwSwapBuffers(window);


    if (windowParameters.updateJoystick)
    {
        glfwSetJoystickCallback(glfw_Joystick::joystick_callback);
        glfw_Joystick::enableFirstJoystick();
    }


    return true;
}

bool glfw_Window::initInput()
{
    GLFWWindowUtil::installEventCallbacks(window);
    return true;
}



void glfw_Window::freeContext()
{
    glfwDestroyWindow(window);
    window = nullptr;
    glfwTerminate();
    // Also called when create() failed before the OpenGL functions were loaded (e.g. without a display).
    if (OpenGLisInitialized()) terminateOpenGL();
    std::cout << "GLFW: Terminated." << std::endl;
}



void glfw_Window::window_size_callback(int width, int height)
{
    this->resize(width, height);
}

void glfw_Window::error_callback(int error, const char* description)
{
    if (error == 65548) return;
    std::cout << "glfw error: " << error << " " << description << std::endl;
}

void glfw_Window::setGLFWcursor(GLFWcursor* cursor)
{
    glfwSetCursor(window, cursor);
}


GLFWcursor* glfw_Window::createGLFWcursor(Image* image, int midX, int midY)
{
    return GLFWWindowUtil::createCursor(image, midX, midY);
}

bool glfw_Window::shouldClose()
{
    return glfwWindowShouldClose(window) || !running;
}

void glfw_Window::swapBuffers()
{
    glfwSwapBuffers(window);
}

void glfw_Window::checkEvents()
{
    glfwPollEvents();
    if (windowParameters.updateJoystick) glfw_Joystick::update();
}


void glfw_Window::setWindowIcon(Image* image)
{
    GLFWWindowUtil::setIcon(window, image);
}

void glfw_Window::setWindowTitle(const std::string& title)
{
    window_title = title;
    glfwSetWindowTitle(window, title.c_str());
}

void glfw_Window::requestAttention()
{
    glfwRequestWindowAttention(window);
}

void glfw_Window::bringToFront()
{
    GLFWWindowUtil::bringToFront(window);
}

void glfw_Window::maximize()
{
    glfwMaximizeWindow(window);
}

float glfw_Window::getContentScale()
{
    return GLFWWindowUtil::contentScale(window);
}

bool glfw_Window::isShown()
{
    // Destroyed by freeContext.
    return GLFWWindowUtil::isShown(window);
}

void glfw_Window::setSize(int width, int height)
{
    GLFWWindowUtil::setFramebufferSize(window, width, height);
}

#ifdef WIN32
HWND glfw_Window::getNative()
{
    return glfwGetWin32Window(window);
}
#endif


}  // namespace Saiga
#endif
