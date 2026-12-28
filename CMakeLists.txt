cmake_minimum_required(VERSION 3.16 FATAL_ERROR)

set(LIB_NAME saiga)
set(LIB_EXPORT saiga-export)

set(SAIGA_VERSION_MAJOR 1)
set(SAIGA_VERSION_MINOR 3)
set(SAIGA_VERSION_PATCH 2)
set(SAIGA_VERSION ${SAIGA_VERSION_MAJOR}.${SAIGA_VERSION_MINOR}.${SAIGA_VERSION_PATCH})

project(Saiga VERSION ${SAIGA_VERSION} LANGUAGES C CXX)

set(CMAKE_MODULE_PATH "${CMAKE_CURRENT_LIST_DIR}/cmake" ${CMAKE_MODULE_PATH})
include(helper_macros)


# Turn on the ability to create folders to organize projects (.vcproj)
# It creates "CMakePredefinedTargets" folder by default and adds CMake
# defined projects like INSTALL.vcproj and ZERO_CHECK.vcproj
set_property(GLOBAL PROPERTY USE_FOLDERS ON)

enable_testing()

############# Build Options ###############

message(STATUS "\nBuild Options")


#option (SAIGA_BUILD_SHARED "Build this library as a shared library" ON)
OptionsHelper(SAIGA_BUILD_SHARED "Build this library as a shared library" ON)

OptionsHelper(SAIGA_DEBUG "alot of error checks and more console output" OFF)
OptionsHelper(SAIGA_ASSERTS "enable the SAIGA_ASSERT makro" ON)
OptionsHelper(SAIGA_BUILD_SAMPLES "build samples" ON)
OptionsHelper(SAIGA_BUILD_TESTS "build tests" ON)
OptionsHelper(SAIGA_STRICT_FP "strict ieee floating point" OFF)
OptionsHelper(SAIGA_FAST_MATH "enable fast-math compiler flag" OFF)
OptionsHelper(SAIGA_FULL_OPTIMIZE "finds and enables all possible optimizations" OFF)
OptionsHelper(SAIGA_ARCHNATIVE "adds the -march=native compile flag" ON)
OptionsHelper(SAIGA_CUDA_DEBUG "enables CUDA_SYNC_CHECK_ERROR and CUDA_ASSERT" ON)
OptionsHelper(SAIGA_CUDA_BLSP "enables cublas and cusparse" OFF)
OptionsHelper(SAIGA_CUDA_RDC "cuda relocateable device code" OFF)
OptionsHelper(SAIGA_CUDA_WITH_NVTOOLS "Enable the cuda nv tools" OFF)

OptionsHelper(SAIGA_BUILD_DOC "Build documentation" OFF)
OptionsHelper(SAIGA_NO_INSTALL "The build directory can be used for external projects." OFF)
OptionsHelper(SAIGA_LEGACY_GLM "Use GLM instead of eigen. This feature will be removed in the near future" OFF)
OptionsHelper(SAIGA_PCH "Generate a precompiled header" OFF)
OptionsHelper(SAIGA_OPENMP "Enable OPENMP" ON)
OptionsHelper(SAIGA_LIBSTDCPP "Use the GCC std lib for the clang compiler" OFF)
OptionsHelper(SAIGA_DEBUG_ASAN "Enable the address sanitizer. Does not work in combination with TSAN." OFF)
OptionsHelper(SAIGA_DEBUG_MSAN "Enable the memory sanitizer. Does not work in combination with TSAN." OFF)
OptionsHelper(SAIGA_DEBUG_TSAN "Enable the thread sanitizer. Does not work in combination with ASAN." OFF)
OptionsHelper(SAIGA_WARNINGS_AS_ERRORS "Treat compiler and linker warnings in the saiga code (libraries, tests, samples; not the submodules) as errors (CI)" OFF)
OptionsHelper(SAIGA_CONTENT_UBSAN "Compile the content generation code (src/saiga/engine/content/, test_engine_content) with trapping UBSan (Clang, or GCC 13 or newer for -fsanitize-trap=all; the Clang CI job)" OFF)
OptionsHelper(SAIGA_HEADER_DIR "Writes the directory of the project dir to headers so that for example the Saiga shaders are always found correctly" ON)

set(SAIGA_CUDA_ARCH "" CACHE STRING "Compile for a specific CUDA Arch. If empty the systems Arch is used. Archs are dotless numbers matching the nvcc flags, e.g. 75, 86, 90a or 89+PTX. Example: \"75;80;86;89;89+PTX\"")

OptionsHelper(SAIGA_BUILD_GLFW "Build the GLFW as a submodule" ON)
OptionsHelper(SAIGA_GLFW_STATIC "Use static linking of the glfw library" OFF)

OptionsHelper(SAIGA_MODULE_CORE "Build the core module, if possible." ON)
OptionsHelper(SAIGA_MODULE_OPENGL "Build the opengl module, if possible." ON)
OptionsHelper(SAIGA_MODULE_VULKAN "Build the vulkan module, if possible." ON)
OptionsHelper(SAIGA_MODULE_VISION "Build the vision module, if possible." ON)
OptionsHelper(SAIGA_MODULE_CUDA "Build the cuda module, if possible." ON)
OptionsHelper(SAIGA_MODULE_ENGINE "Build the game engine module (needs the vulkan module), if possible." ON)
OptionsHelper(SAIGA_WITH_GLSLANG "Build glslang from the submodule (glslang::glslang) also without the vulkan module, e.g. to compile or check shaders in tests." OFF)


OptionsHelper(SAIGA_WITH_GTEST "Include the GTEST library, if possible." ON)
OptionsHelper(SAIGA_WITH_ASSIMP "Include the ASSIMP library, if possible." ON)
OptionsHelper(SAIGA_WITH_LIBZIP "Include the libzip library, if possible." ON)
OptionsHelper(SAIGA_WITH_MKL "Include the MKL library, if possible." OFF)
OptionsHelper(SAIGA_WITH_FFMPEG "Include the FFMPEG library, if possible." ON)
OptionsHelper(SAIGA_WITH_FREETYPE "Include the Freetype library, if possible." ON)
OptionsHelper(SAIGA_WITH_FREEIMAGE "Include the Freeimage library, if possible." ON)
OptionsHelper(SAIGA_WITH_TINYTIFF "Include the TinyTIFF library, if possible." OFF)
OptionsHelper(SAIGA_WITH_LIBTIFF "Include the libtiff library, if possible." ON)
OptionsHelper(SAIGA_WITH_LIBAVIF "Include the libavif library, if possible." OFF)
OptionsHelper(SAIGA_WITH_SVTAV1 "Include the SVT-AV1 library, if possible." OFF)
OptionsHelper(SAIGA_WITH_LIBAOM "Include the aom library, if possible." OFF)
OptionsHelper(SAIGA_WITH_YAMLCPP "Include the yaml-cpp library, if possible." ON)
OptionsHelper(SAIGA_WITH_OPENAL "Include the OPENAL and other Sound libraries, if possible." ON)
OptionsHelper(SAIGA_WITH_OPENMESH "Include the openmesh library, if possible." ON)
OptionsHelper(SAIGA_WITH_G2O "Include the openmesh library, if possible." ON)
OptionsHelper(SAIGA_WITH_CHOLMOD "Include the openmesh library, if possible." ON)
OptionsHelper(SAIGA_WITH_OPENNI "Include the openmesh library, if possible." ON)
OptionsHelper(SAIGA_WITH_K4A "Include the openmesh library, if possible." ON)
OptionsHelper(SAIGA_WITH_JOLT "Download and build the Jolt physics library (FetchContent): required by the engine module, used by the physics samples." ${SAIGA_MODULE_ENGINE})
OptionsHelper(SAIGA_WITH_OPENVR "Include the openmesh library, if possible." ON)
OptionsHelper(SAIGA_WITH_OPENCV "Include the opencv library, if possible." OFF)
OptionsHelper(SAIGA_WITH_TINY_EIGEN "Use the tiny-eigen library instead of the real Eigen" ON)
OptionsHelper(SAIGA_WITH_TINY_GLOG "Use the tiny-glog library instead of the real glog" ON)


DefaultBuildType(RelWithDebInfo)

add_definitions()


set(EXTERNAL_DIR ${PROJECT_SOURCE_DIR}/External)


############# OUTPUT ###############

set(SAIGA_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}")

# Make to cache variable so it can be overwritten by the user of saiga
#set(SAIGA_RUNTIME_OUTPUT_DIRECTORY "${SAIGA_OUTPUT_DIR}/bin" CACHE PATH "Output dir of executables and dynamic libraries")
#set(SAIGA_LIBRARY_OUTPUT_DIRECTORY "${SAIGA_OUTPUT_DIR}/lib" CACHE PATH "Output dir of static libraries")
#set(SAIGA_ARCHIVE_OUTPUT_DIRECTORY "${SAIGA_OUTPUT_DIR}/lib" CACHE PATH "Output dir of static libraries")


#set(CMAKE_RUNTIME_OUTPUT_DIRECTORY  "${SAIGA_RUNTIME_OUTPUT_DIRECTORY}")
#set(CMAKE_LIBRARY_OUTPUT_DIRECTORY  "${SAIGA_LIBRARY_OUTPUT_DIRECTORY}")
#set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY  "${SAIGA_ARCHIVE_OUTPUT_DIRECTORY}")


############# COMPILER FLAGS ###############

include(Saiga_compiler_flags)

####### Dependencies #######
# Build Submodules first


unset(MODULE_CORE)
unset(MODULE_CUDA)
unset(MODULE_EXTRA)
unset(MODULE_OPENGL)
unset(MODULE_VISION)
unset(MODULE_VULKAN)
unset(MODULE_ENGINE)

if (SAIGA_MODULE_CORE)
    include(Dependencies_core)
endif ()

if (MODULE_CORE)
    if (SAIGA_MODULE_OPENGL)
        include(Dependencies_opengl)
    endif ()
    if (SAIGA_MODULE_VISION AND NOT SAIGA_WITH_TINY_EIGEN)
        include(Dependencies_vision)
    endif ()
    if (SAIGA_MODULE_VULKAN)
        include(Dependencies_vulkan)
    endif ()
    if (SAIGA_MODULE_CUDA)
        include(Dependencies_cuda)
    endif ()
    # Jolt only where it is used (the engine, the samples): the core-only Eigen check does not download it
    if (SAIGA_WITH_JOLT AND ((SAIGA_MODULE_ENGINE AND MODULE_VULKAN) OR SAIGA_BUILD_SAMPLES))
        # Jolt requires CMake 3.20 (its cmake_minimum_required is FATAL_ERROR); the engine fails below that
        if (CMAKE_VERSION VERSION_LESS 3.20)
            message(WARNING "Jolt needs CMake >= 3.20: Jolt, the engine module and the physics samples are skipped")
        else ()
            include(Dependencies_jolt)
        endif ()
    endif ()
    if (SAIGA_MODULE_ENGINE)
        include(Dependencies_engine)
    endif ()
endif ()

unset(PACKAGE_INCLUDES)
unset(LIB_TARGETS)
unset(LIBS)

############# INSTALL PATHS ###############

#This part is partly copied from the CMakeLists.txt of glbinding.
#If a relative path is given it is interpreted relative to the value of the CMAKE_INSTALL_PREFIX variable.
#if(UNIX)

set(INSTALL_INCLUDE "include/${LIB_NAME}")
set(INSTALL_BIN "bin")
set(INSTALL_SHARED "lib")
set(INSTALL_LIB "lib")
set(INSTALL_SHARE "share/${LIB_NAME}")
set(INSTALL_SHADER "share/${LIB_NAME}/shader")
set(INSTALL_DOC "share/${LIB_NAME}/doc")
set(INSTALL_SAMPLES "share/${LIB_NAME}/bin")


message(STATUS "\nCompiler Flags:")

message(STATUS "SAIGA_CXX_FLAGS: ${SAIGA_CXX_FLAGS}")
message(STATUS "SAIGA_PRIVATE_CXX_FLAGS: ${SAIGA_PRIVATE_CXX_FLAGS}")
message(STATUS "SAIGA_LD_FLAGS: ${SAIGA_LD_FLAGS}")

message(STATUS "CMAKE_EXE_LINKER_FLAGS: ${CMAKE_EXE_LINKER_FLAGS}")
message(STATUS "CMAKE_SHARED_LINKER_FLAGS: ${CMAKE_SHARED_LINKER_FLAGS}")

message(STATUS "CMAKE_CXX_FLAGS: ${CMAKE_CXX_FLAGS}")
message(STATUS "CMAKE_CXX_FLAGS_DEBUG: ${CMAKE_CXX_FLAGS_DEBUG}")
message(STATUS "CMAKE_CXX_FLAGS_RELWITHDEBINFO: ${CMAKE_CXX_FLAGS_RELWITHDEBINFO}")
message(STATUS "CMAKE_CXX_FLAGS_RELEASE: ${CMAKE_CXX_FLAGS_RELEASE}")

if (CUDA_FOUND)
    message(STATUS "\nCUDA Compiler Flags:")
    message(STATUS "CMAKE_CUDA_FLAGS: ${CMAKE_CUDA_FLAGS}")
    message(STATUS "CMAKE_CUDA_FLAGS_DEBUG: ${CMAKE_CUDA_FLAGS_DEBUG}")
    message(STATUS "CMAKE_CUDA_FLAGS_RELWITHDEBINFO: ${CMAKE_CUDA_FLAGS_RELWITHDEBINFO}")
    message(STATUS "CMAKE_CUDA_FLAGS_RELEASE: ${CMAKE_CUDA_FLAGS_RELEASE}")
endif ()


############# Generate config file ###############




if (SAIGA_WRITE_PROJECT_DIR_TO_HEADER)
    set(SAIGA_INSTALL_PREFIX ${CMAKE_INSTALL_PREFIX})
    set(SAIGA_PROJECT_SOURCE_DIR ${PROJECT_SOURCE_DIR})

    if (SAIGA_NO_INSTALL)
        set(SAIGA_SHADER_PREFIX "${PROJECT_SOURCE_DIR}/shader")
        set(SAIGA_INSTALL_PREFIX "-")
    else ()
        set(SAIGA_SHADER_PREFIX "${SAIGA_INSTALL_PREFIX}/share/saiga/shader")
        set(SAIGA_LIB_INSTALL_PREFIX "${SAIGA_INSTALL_PREFIX}/lib")
    endif ()


    STRING(REGEX REPLACE "\\\\" "/" SAIGA_SHADER_PREFIX ${SAIGA_SHADER_PREFIX})
    STRING(REGEX REPLACE "\\\\" "/" SAIGA_INSTALL_PREFIX ${SAIGA_INSTALL_PREFIX})
endif ()


if (SAIGA_NO_INSTALL)
    set(SAIGA_INCLUDE_INSTALL_PREFIX "${PROJECT_SOURCE_DIR}/src")
    set(SAIGA_LIB_INSTALL_PREFIX "${PROJECT_BINARY_DIR}/bin")
    set(SAIGA_BUILD_INCLUDE_INSTALL_PREFIX "${PROJECT_BINARY_DIR}/include")
    set(SAIGA_CONFIG_CMAKE_FILE_NO_INSTALL "${CMAKE_CURRENT_BINARY_DIR}/SAIGAConfig.cmake")
    configure_file(
            "${CMAKE_CURRENT_SOURCE_DIR}/cmake/SAIGAConfigNoInstall.cmake.in"
            "${SAIGA_CONFIG_CMAKE_FILE_NO_INSTALL}"
            @ONLY
    )
else ()
    set(SAIGA_INCLUDE_INSTALL_PREFIX "${SAIGA_INSTALL_PREFIX}/include")
    set(SAIGA_BUILD_INCLUDE_INSTALL_PREFIX "${SAIGA_INSTALL_PREFIX}/include")
endif ()


## Generate source file with git commit
include(GetGitRevisionDescription)
get_git_head_revision(GIT_REFSPEC SAIGA_GIT_SHA1)
include(saiga_version_resource)

set(SAIGA_BUILDCONFIG_DIR "${CMAKE_CURRENT_BINARY_DIR}/include" CACHE PATH "Path to the build config files")
set(SAIGA_BUILDCONFIG_FILE "${SAIGA_BUILDCONFIG_DIR}/saiga/saiga_buildconfig.h")
set(SAIGA_MODULES_FILE "${SAIGA_BUILDCONFIG_DIR}/saiga/saiga_modules.h")
set(SAIGA_GIT_FILE "${SAIGA_BUILDCONFIG_DIR}/saiga/saiga_git_sha1.h")
set(SAIGA_CONFIGURED_FILES ${SAIGA_BUILDCONFIG_FILE} ${SAIGA_MODULES_FILE} ${SAIGA_GIT_FILE})
#INCLUDE_DIRECTORIES(${SAIGA_BUILDCONFIG_DIR})
configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/src/${LIB_NAME}/saiga_buildconfig.h.in"
        "${SAIGA_BUILDCONFIG_FILE}"
)
configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/src/${LIB_NAME}/saiga_modules.h.in"
        "${SAIGA_MODULES_FILE}"
)
configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/src/${LIB_NAME}/saiga_git_sha1.h.in"
        "${SAIGA_GIT_FILE}"
        @ONLY
)


set(SAIGA_CONFIG_CMAKE_FILE "${CMAKE_CURRENT_BINARY_DIR}/cmake/SAIGAConfig.cmake")
configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/SAIGAConfig.cmake.in"
        "${SAIGA_CONFIG_CMAKE_FILE}"
        @ONLY
)


# Generate Version File
set(SAIGA_VERSION_CMAKE_FILE "${CMAKE_CURRENT_BINARY_DIR}/cmake/SAIGAConfigVersion.cmake")
include(CMakePackageConfigHelpers)
write_basic_package_version_file(
        ${SAIGA_VERSION_CMAKE_FILE}
        VERSION ${SAIGA_VERSION}
        COMPATIBILITY AnyNewerVersion
)


############# SOURCE ###############


add_subdirectory(src)
add_subdirectory(shader)

if (SAIGA_BUILD_SAMPLES)
    message(STATUS " ")
    add_subdirectory(samples)
    message(STATUS " ")
else ()
    message(STATUS "\nNo samples.")
endif ()

if (SAIGA_BUILD_TESTS)
    message(STATUS " ")
    set(GTEST_TARGETS gtest gtest_main)
    add_subdirectory(tests)
    message(STATUS " ")
else ()
    message(STATUS "\nNo tests.")
endif ()

#set_target_properties (saiga PROPERTIES FOLDER lib)

############# INSTALL ###############

#install config file to share/
if (NOT SAIGA_NO_INSTALL)
    install(
            FILES "${SAIGA_CONFIG_CMAKE_FILE}" "${SAIGA_VERSION_CMAKE_FILE}"
            DESTINATION ${INSTALL_SHARE}
    )
endif ()

#install buildconfig include/
install(
        FILES "${SAIGA_BUILDCONFIG_FILE}"
        DESTINATION ${INSTALL_INCLUDE}
)

install(
        FILES "${SAIGA_MODULES_FILE}"
        DESTINATION ${INSTALL_INCLUDE}
)

install(
        DIRECTORY ./src/saiga/
        DESTINATION ${INSTALL_INCLUDE}
        FILES_MATCHING PATTERN "*.h"
        PATTERN "*.inl"
        PATTERN "*.hpp"
        # The private Jolt glue of the physics sources (S28 P4): no installed header includes it
        REGEX "engine/physics/internal" EXCLUDE
)


############# UNINSTALL ###############

configure_file(
        ${CMAKE_CURRENT_SOURCE_DIR}/cmake/uninstall.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/cmake/uninstall.cmake
        IMMEDIATE @ONLY)

add_custom_target(uninstall_saiga
        COMMAND ${CMAKE_COMMAND} -P
        ${CMAKE_CURRENT_BINARY_DIR}/cmake/uninstall.cmake)

set_target_properties(uninstall_saiga PROPERTIES FOLDER CMakePredefinedTargets)

############# Doxygen ###############

# first we can indicate the documentation build as an option and set it to ON by default


# check if Doxygen is installed
find_package(Doxygen)
if (DOXYGEN_FOUND AND SAIGA_BUILD_DOC)
    # set input and output files
    set(DOXYGEN_IN ${CMAKE_CURRENT_LIST_DIR}/docs/Doxyfile.in)
    set(DOXYGEN_OUT ${CMAKE_CURRENT_BINARY_DIR}/Doxyfile)
    set(DOXYGEN_MAIN ${CMAKE_CURRENT_LIST_DIR}/docs/main.md)
    # request to configure the file
    configure_file(${DOXYGEN_IN} ${DOXYGEN_OUT} @ONLY)
    message(STATUS "Doxygen found. Generate with 'make saiga_doc'.")

    # note the option ALL which allows to build the docs together with the application
    add_custom_target(saiga_doc
            COMMAND ${DOXYGEN_EXECUTABLE} ${DOXYGEN_OUT}
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
            COMMENT "Generating API documentation with Doxygen"
            VERBATIM)

    file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/html)

    install(
            DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/html
            DESTINATION ${INSTALL_DOC}
            FILES_MATCHING PATTERN "*"

    )
endif ()








