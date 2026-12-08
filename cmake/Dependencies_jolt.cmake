# Jolt Physics (https://github.com/jrouwe/JoltPhysics), downloaded and built with FetchContent when SAIGA_WITH_JOLT is
# ON (the default with the engine module, docs/engine_design.md §5.3; S28). It is not a submodule: the release tarball of
# one commit, checked by its SHA256 (offline: -DFETCHCONTENT_SOURCE_DIR_JOLTPHYSICS=<a checkout of that commit>).
# saiga_engine links the static, position-independent library privately: only the engine's physics sources
# (src/saiga/engine/physics/, an object library) see Jolt's headers, definitions and ISA flags, and Jolt's symbols stay
# hidden inside libsaiga_engine (S28 P2, P3). The samples may link the target `Jolt` themselves.
#
# Defines the following output variables:
#
# JOLT_FOUND:  True if the target Jolt exists.
#
# The compile definitions of Jolt (JPH_DOUBLE_PRECISION, JPH_USE_AVX2, ...) are PUBLIC on the target. Code that includes
# Jolt headers must therefore link the target, otherwise it is compiled with different definitions than the library.

unset(JOLT_FOUND)

if (NOT SAIGA_WITH_JOLT)
    return()
endif ()

include(FetchContent)

# Jolt's own options are cache variables, so they can be overridden on the command line. The defaults below differ from
# Jolt's defaults so that it builds inside saiga (S28 P2).

# Static library (saiga sets BUILD_SHARED_LIBS, which Jolt would follow); position independent, see below.
set(JPH_BUILD_SHARED_LIBS OFF CACHE BOOL "Compile Jolt as a shared library")
# Jolt's default turns on -Wall -Werror.
set(ENABLE_ALL_WARNINGS OFF CACHE BOOL "Enable all warnings and warnings as errors")
# Saiga uses the dynamic MSVC runtime; mixing both fails to link.
set(USE_STATIC_MSVC_RUNTIME_LIBRARY OFF CACHE BOOL "Use the static MSVC runtime library")
# LTO objects in a static library only link with the same compiler and an LTO-aware linker.
set(INTERPROCEDURAL_OPTIMIZATION OFF CACHE BOOL "Enable interprocedural optimizations")
# Do not add Jolt's own install (a static saiga installs the archive into its export set below).
set(ENABLE_INSTALL OFF CACHE BOOL "Generate installation target")
# The GPU compute backends are only used by Jolt's hair simulation and need the dxc shader compiler.
set(JPH_USE_VK OFF CACHE BOOL "Use Vulkan")
set(JPH_USE_DX12 OFF CACHE BOOL "Use DirectX")
set(JPH_USE_MTL OFF CACHE BOOL "Use Metal")
set(JPH_USE_CPU_COMPUTE OFF CACHE BOOL "Use CPU Compute")
# Positions in double (docs/engine_design.md §9.1: spaces are many kilometres large)
set(DOUBLE_PRECISION ON CACHE BOOL "Use double precision math")
# Only scenarios with one binary must be reproducible (§8.6, S28 P10)
set(CROSS_PLATFORM_DETERMINISTIC OFF CACHE BOOL "Cross platform deterministic")
# No debug drawing, Jolt profiler or object streams are used (less to compile)
set(DEBUG_RENDERER_IN_DEBUG_AND_RELEASE OFF CACHE BOOL "Enable debug renderer in Debug and Release builds")
set(PROFILER_IN_DEBUG_AND_RELEASE OFF CACHE BOOL "Enable the profiler in Debug and Release builds")
set(ENABLE_OBJECT_STREAM OFF CACHE BOOL "Compile the ObjectStream class and RTTI attribute information")
# The build type's flags decide (Jolt's own /Zi would write a shared PDB that ccache cannot cache on MSVC)
set(GENERATE_DEBUG_SYMBOLS OFF CACHE BOOL "Generate debug symbols")
# Jolt's asserts follow saiga's on every configure (a normal variable: CMP0077 is NEW in Jolt's CMakeLists)
if (SAIGA_ASSERTS)
    set(USE_ASSERTS ON)
else ()
    set(USE_ASSERTS OFF)
endif ()

# x86-64: Jolt and the physics sources require an x86-64-v3 CPU (AVX2, FMA, BMI, LZCNT, F16C; S28 user decision 3),
# enforced at run time by physics/CpuCheck.cpp
if (CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64)$")
    set(SAIGA_JOLT_X64 ON)
else ()
    set(SAIGA_JOLT_X64 OFF)
endif ()
if (SAIGA_JOLT_X64 AND DEFINED USE_AVX2 AND NOT USE_AVX2)
    message(FATAL_ERROR "Jolt: USE_AVX2=OFF is not supported; saiga's engine needs an x86-64-v3 CPU (AVX2)")
endif ()

# v5.7.0 plus the height-field fixes of 2026-11 (S28a: HeightFieldShape::SetHeights of v5.6.0 corrupted the range block
# hierarchy of a height field whose block count is not a power of 2, #2119 / #2200, and a flat one collided beyond its
# edges, #2234; the terrain colliders' patches depend on them)
set(SAIGA_JOLT_COMMIT 46d7ecd3ae48566c1202ffe044ee17f76f517bc5)
# The extracted files get the extraction time (not the archive's): a new commit's headers are newer than the objects
# built with the old ones, so they rebuild (the archive's timestamps would be older and leave stale objects)
set(SAIGA_JOLT_TIMESTAMP)
if (CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
    set(SAIGA_JOLT_TIMESTAMP DOWNLOAD_EXTRACT_TIMESTAMP FALSE)
endif ()
FetchContent_Declare(
        JoltPhysics
        URL https://github.com/jrouwe/JoltPhysics/archive/${SAIGA_JOLT_COMMIT}.tar.gz
        URL_HASH SHA256=37e7ce6a2092b3eb8c43d2352d03fcdb14f7d4ad8865f158805c5a31adca635b
        ${SAIGA_JOLT_TIMESTAMP}
        SOURCE_SUBDIR Build
)
FetchContent_MakeAvailable(JoltPhysics)

if (TARGET Jolt)
    # Linked into libsaiga_engine (and possibly a game's own shared module): position independent, symbols hidden (as
    # glslang inside saiga_core; JPH_EXPORT is empty for a static Jolt)
    set_target_properties(Jolt PROPERTIES POSITION_INDEPENDENT_CODE ON FOLDER external CXX_VISIBILITY_PRESET hidden
                                          VISIBILITY_INLINES_HIDDEN ON)
    # Jolt's headers are system headers for its users: -Werror / /WX do not apply to them
    get_target_property(SAIGA_JOLT_INCLUDES Jolt INTERFACE_INCLUDE_DIRECTORIES)
    set_target_properties(Jolt PROPERTIES INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${SAIGA_JOLT_INCLUDES}")
    # ccache does not cache translation units that use a precompiled header
    if (CMAKE_CXX_COMPILER_LAUNCHER)
        set_target_properties(Jolt PROPERTIES DISABLE_PRECOMPILE_HEADERS ON)
    endif ()
    # Windows with Ninja: Jolt.cmake applies /arch:AVX2 and the JPH_USE_* definitions only for a Visual Studio
    # generator (CMAKE_VS_PLATFORM_NAME x64); without them Jolt would build as SSE2 (S28 P2)
    if (MSVC AND SAIGA_JOLT_X64 AND "${CMAKE_VS_PLATFORM_NAME}" STREQUAL "")
        target_compile_options(Jolt PUBLIC /arch:AVX2)
        target_compile_definitions(Jolt PUBLIC JPH_USE_AVX2 JPH_USE_AVX JPH_USE_SSE4_1 JPH_USE_SSE4_2 JPH_USE_LZCNT
                                               JPH_USE_TZCNT JPH_USE_F16C JPH_USE_FMADD)
    endif ()
    # Jolt adds /MP to its MSVC options; ccache caches MSVC translation units only without it (tests.yml)
    if (MSVC)
        get_target_property(SAIGA_JOLT_OPTIONS Jolt COMPILE_OPTIONS)
        if (SAIGA_JOLT_OPTIONS)
            list(REMOVE_ITEM SAIGA_JOLT_OPTIONS /MP)
            set_target_properties(Jolt PROPERTIES COMPILE_OPTIONS "${SAIGA_JOLT_OPTIONS}")
        endif ()
    endif ()
    set(JOLT_FOUND 1)
    message(STATUS "Package Jolt                       Yes, FetchContent v5.7.0+ 46d7ecd3ae (double precision)")
else ()
    message(WARNING "SAIGA_WITH_JOLT is ON, but the Jolt target was not created.")
endif ()
