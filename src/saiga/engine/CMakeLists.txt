set(MODULE_NAME "saiga_engine")

FILE(GLOB_RECURSE ENGINE_SRC "*.cpp")
FILE(GLOB_RECURSE ENGINE_HEADER "*.h")
# The physics sources (S28 P3): their own object library, the only translation units that see Jolt. physics/CpuCheck.cpp
# stays in the main sources (compiled without AVX: it checks the CPU before Jolt's static initializers run)
FILE(GLOB ENGINE_PHYSICS_SRC "physics/*.cpp")
list(REMOVE_ITEM ENGINE_PHYSICS_SRC "${CMAKE_CURRENT_SOURCE_DIR}/physics/CpuCheck.cpp")
list(REMOVE_ITEM ENGINE_SRC ${ENGINE_PHYSICS_SRC})

SET(SAIGA_ALL_FILES
    ${ENGINE_SRC}
    ${ENGINE_HEADER}
    )

if(SAIGA_BUILD_SHARED)
    add_definitions(-DSAIGA_DLL_EXPORTS)
    add_library(${MODULE_NAME} SHARED ${SAIGA_ALL_FILES})
else ()
    add_library(${MODULE_NAME} STATIC ${SAIGA_ALL_FILES})
endif()
saiga_add_version_resource(${MODULE_NAME} "Saiga Engine")

# The content generation code with trapping UBSan (SAIGA_CONTENT_UBSAN, S23a; the Clang CI job)
if (SAIGA_CONTENT_UBSAN)
    FILE(GLOB_RECURSE ENGINE_CONTENT_SRC "content/*.cpp")
    set_source_files_properties(${ENGINE_CONTENT_SRC} PROPERTIES COMPILE_OPTIONS "${SAIGA_CONTENT_UBSAN_FLAGS}")
endif ()

target_link_libraries(${MODULE_NAME} PUBLIC ${ENGINE_TARGETS} ${ENGINE_LIBS})
target_compile_options(${MODULE_NAME} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${SAIGA_PRIVATE_CXX_FLAGS}>")

target_include_directories(
    ${MODULE_NAME}
    PUBLIC
    $<INSTALL_INTERFACE:include>
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/src/>
    "$<BUILD_INTERFACE:${ENGINE_INCLUDES}>"
    )

# The physics object library (S28 P3): Jolt's definitions, its (system) include directory and its ISA flags reach only
# these sources; every other engine source keeps the default codegen (no AVX2, no FMA contraction: the exact double
# conversions of R-CONTENT-1). saiga_engine_EXPORTS: CMake defines it only for the shared target's own sources, and
# without it SAIGA_ENGINE_API would be dllimport here. -ffp-contract=off: the inline and template functions of saiga
# headers these sources emit must not be FMA-contracted copies the linker could pick for the whole library (MSVC's
# /fp:precise does not contract).
add_library(saiga_engine_physics OBJECT ${ENGINE_PHYSICS_SRC})
set_target_properties(saiga_engine_physics PROPERTIES POSITION_INDEPENDENT_CODE ON FOLDER lib)
if(SAIGA_BUILD_SHARED)
    target_compile_definitions(saiga_engine_physics PRIVATE SAIGA_DLL_EXPORTS saiga_engine_EXPORTS)
endif()
target_compile_options(saiga_engine_physics PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${SAIGA_PRIVATE_CXX_FLAGS}>")
if (NOT MSVC)
    target_compile_options(saiga_engine_physics PRIVATE -ffp-contract=off)
endif ()
target_include_directories(saiga_engine_physics PRIVATE ${PROJECT_SOURCE_DIR}/src/ ${ENGINE_INCLUDES})
target_link_libraries(saiga_engine_physics PRIVATE Jolt ${ENGINE_TARGETS} ${ENGINE_LIBS})
# Linking the object library adds its objects; its PRIVATE Jolt reaches saiga_engine as $<LINK_ONLY:Jolt> (the archive
# and -pthread, none of Jolt's compile options or definitions)
target_link_libraries(${MODULE_NAME} PRIVATE saiga_engine_physics)

install(
    TARGETS ${MODULE_NAME}
    EXPORT ${LIB_EXPORT}
    RUNTIME DESTINATION ${INSTALL_BIN}
    LIBRARY DESTINATION ${INSTALL_SHARED}
    ARCHIVE DESTINATION ${INSTALL_LIB}
    )
# A static saiga_engine needs the physics objects and Jolt in its export set (the archive only: no installed header
# includes Jolt)
if (NOT SAIGA_BUILD_SHARED)
    install(TARGETS saiga_engine_physics Jolt EXPORT ${LIB_EXPORT} ARCHIVE DESTINATION ${INSTALL_LIB}
            OBJECTS DESTINATION ${INSTALL_LIB}/saiga_engine_physics)
endif ()
