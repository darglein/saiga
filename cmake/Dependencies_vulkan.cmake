# Defines the following output variables:
#
# VULKAN_INCLUDES:    The list of required include directories
# VULKAN_LIBS:        The list of required libraries for link_target
# VULKAN_TARGETS:     The list of required targets
# VMA_INCLUDE_DIR:    The include directory of the Vulkan Memory Allocator (private to saiga_vulkan)
# MODULE_VULKAN:      True if all required dependencies are found.
#

unset(PACKAGE_INCLUDES)
unset(LIB_TARGETS)
unset(LIBS)
unset(MODULE_VULKAN)

if(NOT MODULE_CORE)
    return()
endif()

##### Vulkan #####
if(SAIGA_MODULE_VULKAN)
    find_package(Vulkan QUIET)
    PackageHelperTarget(Vulkan::Vulkan VULKAN_FOUND)

    # The shaders are compiled by saiga_core's GLSL compiler (saiga/core/rendering/GLSLCompiler.h, with glslang from
    # submodules/glslang, see Dependencies_core.cmake).
    if(SAIGA_USE_GLSLANG)
        set(GLSLANG_FOUND 1)
    else()
        set(GLSLANG_FOUND 0)
        message(STATUS "Package glslang::glslang           No")
    endif()

    # The Vulkan Memory Allocator (header only) from submodules/VulkanMemoryAllocator. No saiga header includes it.
    set(VMA_INCLUDE_DIR "${PROJECT_SOURCE_DIR}/submodules/VulkanMemoryAllocator/include")
    if(EXISTS "${VMA_INCLUDE_DIR}/vk_mem_alloc.h")
        set(VMA_FOUND 1)
        message(STATUS "Package VulkanMemoryAllocator      Yes, submodule")
    else()
        set(VMA_FOUND 0)
        message(WARNING "The VulkanMemoryAllocator submodule is missing (git submodule update --init). The vulkan module is disabled.")
    endif()

    if(${VULKAN_FOUND} AND ${GLSLANG_FOUND} AND ${VMA_FOUND})
        message(STATUS "Saiga vulkan enabled.")
        SET(SAIGA_USE_VULKAN 1)
    endif()
else()
    UNSET(SAIGA_USE_VULKAN)
endif()


set(VULKAN_INCLUDES ${PACKAGE_INCLUDES})
set(VULKAN_LIBS ${LIBS})
set(VULKAN_TARGETS saiga_core ${LIB_TARGETS})

if(SAIGA_USE_VULKAN)
    set(MODULE_VULKAN 1)
endif()
