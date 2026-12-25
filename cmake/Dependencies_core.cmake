# Defines the following output variables:
#
# CORE_INCLUDES:    The list of required include directories
# CORE_LIBS:        The list of required libraries for link_target
# CORE_TARGETS:     The list of required targets
# MODULE_CORE:      True if all required dependencies are found.
#

unset(PACKAGE_INCLUDES)
unset(LIB_TARGETS)
unset(LIBS)
unset(MODULE_CORE)


# The submodule setup is defined in submodules/CMakeLists.txt
# After that we can just use the generated targets in our build
add_subdirectory(submodules/)

PackageHelperTarget(Eigen3::Eigen EIGEN3_FOUND)
PackageHelperTarget(glfw GLFW_FOUND)
PackageHelperTarget(zlibstatic ZLIB_FOUND)
PackageHelperTarget(png_static PNG_FOUND)
PackageHelperTarget(assimp ASSIMP_FOUND)
PackageHelperTarget(zip LIBZIP_FOUND)
PackageHelperTarget(glog::glog GLOG_FOUND)
PackageHelperTarget(TIFF::CXX LIBTIFF_FOUND)
PackageHelperTarget(TinyTIFF TINYTIFF_FOUND)
PackageHelperTarget(avif LIBAVIF_FOUND)

# glslang from submodules/glslang (with the vulkan module or SAIGA_WITH_GLSLANG, see submodules/CMakeLists.txt): the GLSL
# compiler of saiga/core/rendering/GLSLCompiler.h. No saiga header includes it, so it is linked privately.
unset(CORE_PRIVATE_TARGETS)
if (TARGET glslang::glslang)
    SET(SAIGA_USE_GLSLANG 1)
    set(CORE_PRIVATE_TARGETS glslang::glslang)
    message(STATUS "Package glslang::glslang           Yes, submodule")
endif ()

#openmp
unset(SAIGA_USE_OPENMP)
if (SAIGA_OPENMP)
    if (CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND SAIGA_CXX_FLAGS_MSVC)
        # with clang-cl don't pass the OpenMP_CXX_FLAGS flags because they point to the clang-style flags
        find_library(OMP_LIB libomp PATH_SUFFIXES lib)
        message(STATUS ${OMP_LIB})
        if (OMP_LIB)
            SET(LIBS ${LIBS} ${OMP_LIB})
            set(SAIGA_USE_OPENMP 1)
        endif ()
    else ()
        if (APPLE)
            find_package(OpenMP QUIET)
        else ()
            find_package(OpenMP REQUIRED)
        endif ()

        PackageHelper(OpenMP ${OPENMP_FOUND} "${OPENMP_INCLUDE_DIRS}" "${OpenMP_CXX_LIB_NAMES}")
        if (OPENMP_FOUND)
            set(SAIGA_USE_OPENMP 1)
            list(APPEND SAIGA_CXX_FLAGS ${OpenMP_CXX_FLAGS})
            # MSVC's linker does not know /openmp (LNK4044); the compile flag alone links the OpenMP runtime there
            if (SAIGA_CXX_FLAGS_GNU)
                list(APPEND SAIGA_LD_FLAGS ${OpenMP_CXX_FLAGS})
            endif ()
        endif ()
    endif ()
endif ()
if (NOT SAIGA_USE_OPENMP AND SAIGA_CXX_FLAGS_GNU)
    # Without -fopenmp, GCC/Clang warn on #pragma omp under -Wall (which fails SAIGA_WARNINGS_AS_ERRORS builds)
    list(APPEND SAIGA_CXX_FLAGS "-Wno-unknown-pragmas")
endif ()


#dbghelp for crash.cpp
#if (WIN32)
if ("${CMAKE_CXX_COMPILER_FRONTEND_VARIANT}" MATCHES "MSVC")
    SET(LIBS ${LIBS} DbgHelp)
endif ()

############# Optional Libraries ###############


if (SAIGA_WITH_OPENAL)
    #openal
    find_package(OpenAL QUIET)
    if (OPENAL_FOUND)
        SET(SAIGA_USE_OPENAL 1)
    endif ()
    PackageHelper(OpenAL ${OPENAL_FOUND} "${OPENAL_INCLUDE_DIR}" "${OPENAL_LIBRARY}")


    #alut
    find_package(ALUT QUIET)
    if (ALUT_FOUND)
        SET(SAIGA_USE_ALUT 1)
    endif ()
    PackageHelper(ALUT ${ALUT_FOUND} "${ALUT_INCLUDE_DIRS}" "${ALUT_LIBRARIES}")


    #opus
    find_package(Opus QUIET)
    if (OPUS_FOUND)
        SET(SAIGA_USE_OPUS 1)
    endif ()
    PackageHelper(Opus ${OPUS_FOUND} "${OPUS_INCLUDE_DIRS}" "${OPUS_LIBRARIES}")
endif ()

if (SAIGA_WITH_FREEIMAGE)
    find_package(FreeImage QUIET)
    PackageHelper(FreeImage ${FREEIMAGE_FOUND} "${FREEIMAGE_INCLUDE_DIRS}" "${FREEIMAGE_LIBRARIES}")
    if (FREEIMAGE_FOUND)
        SET(SAIGA_USE_FREEIMAGE 1)
    endif ()
endif ()

if (SAIGA_WITH_LIBTIFF)
    SET(SAIGA_USE_LIBTIFF 1 PARENT_SCOPE)
endif ()

if (SAIGA_WITH_TINYTIFF)
    SET(SAIGA_USE_TINYTIFF 1 PARENT_SCOPE)
endif ()

if (SAIGA_WITH_SVTAV1)
    set(SAIGA_USE_SVTAV1 1 PARENT_SCOPE)
    
    list(APPEND CORE_INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/submodules/SVT-AV1/Source/API")
endif ()

if (SAIGA_WITH_LIBAOM)
    set(SAIGA_USE_LIBAOM 1 PARENT_SCOPE)
endif ()

if (SAIGA_WITH_LIBAVIF)
    SET(SAIGA_USE_LIBAVIF 1 PARENT_SCOPE)
endif ()


if (SAIGA_WITH_OPENMESH)
#openmesh
find_package(OpenMesh QUIET)
if (OPENMESH_FOUND)
    SET(SAIGA_USE_OPENMESH 1)
endif ()
PackageHelper(OpenMesh ${OPENMESH_FOUND} "${OPENMESH_INCLUDE_DIRS}" "${OPENMESH_LIBRARIES}")
endif()

SET(LIBS ${LIBS} libzstd_static)

if (WIN32)
    # Sockets of the MCP server (saiga/core/util/mcp)
    SET(LIBS ${LIBS} ws2_32)
endif ()

set(CORE_INCLUDES ${PACKAGE_INCLUDES})
set(CORE_LIBS ${LIBS})
set(CORE_TARGETS ${LIB_TARGETS})
set(MODULE_CORE 1)

#message(STATUS "${LIBS}")
