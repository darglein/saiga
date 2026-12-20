




if (NOT GTEST_FOUND)
    message(STATUS "GTest not found. Tests disabled.")
    return()
else ()
endif ()

# Process settings of every test executable (tests/test_process_setup.cpp: no core dumps of death test children; with
# saiga_vulkan also the reuse of headless Vulkan devices)
add_library(saiga_test_setup OBJECT test_process_setup.cpp)
target_link_libraries(saiga_test_setup PRIVATE saiga_core ${GTEST_TARGETS})
target_compile_definitions(saiga_test_setup PRIVATE GTEST_LINKED_AS_SHARED_LIBRARY=1)
target_compile_options(saiga_test_setup PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${SAIGA_WARNING_CXX_FLAGS}>")
set_target_properties(saiga_test_setup PROPERTIES FOLDER tests)
if (MODULE_VULKAN)
    add_library(saiga_test_setup_vulkan OBJECT test_process_setup.cpp)
    target_link_libraries(saiga_test_setup_vulkan PRIVATE saiga_vulkan ${GTEST_TARGETS})
    target_compile_definitions(saiga_test_setup_vulkan PRIVATE SAIGA_TEST_VULKAN=1 GTEST_LINKED_AS_SHARED_LIBRARY=1)
    target_compile_options(saiga_test_setup_vulkan PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${SAIGA_WARNING_CXX_FLAGS}>")
    set_target_properties(saiga_test_setup_vulkan PROPERTIES FOLDER tests)
endif ()

function(saiga_test FILE_NAME)
    string(REGEX REPLACE "\\.[^.]*$" "" NAME ${FILE_NAME})

    set(TARGET_NAME ${NAME})


    # cuda architecture
    #cmake_policy(SET CMP0104 OLD)
    set(SETUP_TARGET saiga_test_setup)
    if (MODULE_VULKAN AND ("saiga_vulkan" IN_LIST ARGN OR "saiga_engine" IN_LIST ARGN))
        set(SETUP_TARGET saiga_test_setup_vulkan)
    endif ()
    add_executable(${TARGET_NAME} ${FILE_NAME} $<TARGET_OBJECTS:${SETUP_TARGET}>)
    message(STATUS "Test enabled:      ${NAME}")


    target_link_libraries(${TARGET_NAME} PUBLIC saiga_core ${GTEST_TARGETS})
    # gtest is a shared library (submodules/CMakeLists.txt): the tests import its symbols, e.g. the GTEST_FLAG variables
    # on Windows (not set on gtest itself, gtest_main would then import its own main)
    target_compile_definitions(${TARGET_NAME} PRIVATE GTEST_LINKED_AS_SHARED_LIBRARY=1)
    target_compile_options(${TARGET_NAME} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${SAIGA_WARNING_CXX_FLAGS}>")
    target_link_libraries(${TARGET_NAME} PUBLIC ${ARGN})
    # The engine-only part of the shared test headers (tests/terrain_test_hooks.h, S20)
    if ("saiga_engine" IN_LIST ARGN)
        target_compile_definitions(${TARGET_NAME} PRIVATE SAIGA_TEST_ENGINE=1)
    endif ()

    add_test(
            NAME ${TARGET_NAME}
            COMMAND ${TARGET_NAME}
    )
    # A binary whose tests all skipped (e.g. the Vulkan tests without a driver) is reported as skipped, not passed.
    # The pattern is gtest's summary when no test ran and none failed: "[  PASSED  ] 0 tests." followed only by the
    # list of skipped tests up to the end of the output (a failure list after it does not match, so failures stay
    # failures; binaries where only some tests skip count as passed)
    set_tests_properties(${TARGET_NAME} PROPERTIES SKIP_REGULAR_EXPRESSION
            "\\[  PASSED  \\] 0 tests\\.\n\\[  SKIPPED \\] [0-9]+ tests?, listed below:\n(\\[  SKIPPED \\] [^\n]+\n?)+$")


    #set_property(TARGET ${TARGET_NAME} PROPERTY CUDA_ARCHITECTURES ${SAIGA_CUDA_ARCH})
    target_compile_options(${TARGET_NAME} PUBLIC $<$<COMPILE_LANGUAGE:CUDA>:${SAIGA_CUDA_FLAGS}>)

    set_target_properties(${TARGET_NAME} PROPERTIES FOLDER tests/${PREFIX})
endfunction()


if (MODULE_CORE)
    saiga_test(test_core_align.cpp)
    saiga_test(test_core_bitops.cpp)
    if (NOT SAIGA_WITH_TINY_EIGEN)
        saiga_test(test_core_normal_packing.cpp)
        saiga_test(test_core_clusterer.cpp)
        saiga_test(test_core_math.cpp)
        saiga_test(test_core_vectorization.cpp)
        saiga_test(test_vision_derivative_chain_rule.cpp)
    else ()
        saiga_test(test_core_tiny_eigen.cpp)
    endif ()
    saiga_test(test_core_frustum.cpp)
    saiga_test(test_core_kdtree.cpp)
    saiga_test(test_core_math_functions.cpp)
    saiga_test(test_core_terrain_surface.cpp)
    saiga_test(test_core_file_io.cpp)
    saiga_test(test_core_ini.cpp)
    saiga_test(test_core_json.cpp)
    saiga_test(test_core_image_decode.cpp)
    saiga_test(test_core_image_view.cpp)
    saiga_test(test_core_thread_util.cpp)
    saiga_test(test_core_util.cpp)
    saiga_test(test_core_mcp_server.cpp)
    saiga_test(test_core_shader_parser.cpp)
    if (SAIGA_USE_GLSLANG)
        # The GLSL compiler of saiga_core, without a GPU
        saiga_test(test_core_glsl_compiler.cpp)
        # The reflection of SPIR-V: descriptors, blocks and push constants
        saiga_test(test_core_shader_reflection.cpp)
        # Blocks written by member name at the reflected offsets
        saiga_test(test_core_shader_block_data.cpp)
    endif ()
    saiga_test(test_core_tiny_exif.cpp)
    if (SAIGA_USE_ZLIB)
        saiga_test(test_core_zlib.cpp)
    endif ()
    if (SAIGA_USE_ZLIB AND SAIGA_USE_LIBZIP)
        saiga_test(test_core_zip_stream.cpp)
    endif ()
    saiga_test(test_core_progressbar.cpp)
    saiga_test(test_core_rectangular_decomposition.cpp)
    saiga_test(test_core_plane_intersecting_circle.cpp)
    saiga_test(test_core_imgui_cursors.cpp)
    saiga_test(test_core_geometry.cpp)
    saiga_test(test_core_model.cpp)

    if (OpenCV_FOUND AND MODULE_EXTRA)
        saiga_test(test_core_image_load_store.cpp ${EXTRA_LIBS})
    else ()
        saiga_test(test_core_image_load_store.cpp)
    endif ()
endif ()
if (MODULE_VISION)
    if (CERES_FOUND)
        saiga_test(test_vision_bundle_adjustment.cpp "saiga_vision")
        saiga_test(test_vision_bundle_adjustment_relpose.cpp "saiga_vision")
        saiga_test(test_vision_pose_graph_optimization.cpp "saiga_vision")
        saiga_test(test_vision_pose_alignment.cpp "saiga_vision")
        saiga_test(test_vision_imu_decoupled_solver.cpp "saiga_vision")
        saiga_test(test_vision_pose_estimation.cpp "saiga_vision")
    endif ()
    saiga_test(test_vision_bow.cpp "saiga_vision")
    saiga_test(test_vision_nearest_neighbor.cpp "saiga_vision")
    saiga_test(test_vision_poisson_surface.cpp "saiga_vision")
    saiga_test(test_vision_distortion.cpp "saiga_vision")
    saiga_test(test_vision_motion_model.cpp "saiga_vision")
    saiga_test(test_vision_derivative_ba.cpp "saiga_vision")
    saiga_test(test_vision_derivative_relpose.cpp "saiga_vision")
    saiga_test(test_vision_derivative_numeric.cpp "saiga_vision")
    saiga_test(test_vision_derivative_ocam.cpp "saiga_vision")
    saiga_test(test_vision_derivative_dualquat.cpp "saiga_vision")
    saiga_test(test_vision_sophus.cpp "saiga_vision")
    saiga_test(test_vision_two_view_reconstruction.cpp "saiga_vision")
    saiga_test(test_vision_feature_grid.cpp "saiga_vision")
    saiga_test(test_vision_five_eight_point.cpp "saiga_vision")
    saiga_test(test_vision_imu.cpp "saiga_vision")
    saiga_test(test_vision_imu_derivatives.cpp "saiga_vision")
    saiga_test(test_vision_robust_cost_function.cpp "saiga_vision")
    saiga_test(test_vision_tsdf.cpp "saiga_vision")
    saiga_test(test_vision_tsdf_fuse.cpp "saiga_vision")
    saiga_test(test_vision_recursive_linear_systems.cpp "saiga_vision")
    if (K4A_FOUND)
        saiga_test(test_vision_azure.cpp "saiga_vision")
    endif ()
endif ()

if (MODULE_OPENGL AND EGL_FOUND)
    # Headless: an EGL context without a window (see opengl_test_context.h)
    saiga_test(test_opengl_context.cpp "saiga_opengl")
    saiga_test(test_opengl_texture.cpp "saiga_opengl")
    saiga_test(test_opengl_framebuffer.cpp "saiga_opengl")
    saiga_test(test_opengl_buffer.cpp "saiga_opengl")
    saiga_test(test_opengl_shader.cpp "saiga_opengl")
    if (SAIGA_USE_GLSLANG)
        # The reflection of SPIR-V against the OpenGL driver's for the same shaders
        saiga_test(test_opengl_shader_reflection.cpp "saiga_opengl")
    endif ()
    saiga_test(test_opengl_query.cpp "saiga_opengl")
    saiga_test(test_opengl_pipeline.cpp "saiga_opengl")
    saiga_test(test_opengl_renderers.cpp "saiga_opengl")
    # A StandaloneWindow with the headless backend (OffscreenWindow with ImGui)
    saiga_test(test_opengl_window.cpp "saiga_opengl")
    if (GLFW_FOUND)
        # The GLFW window of the window system (skipped without a display; label "display", see below)
        saiga_test(test_opengl_glfw_window.cpp "saiga_opengl")
        set_tests_properties(test_opengl_glfw_window PROPERTIES LABELS display)
    endif ()
endif ()

if (MODULE_VULKAN)
    # Headless: a HeadlessWindow without a window system or swap chain (see vulkan_test_context.h)
    saiga_test(test_vulkan_device.cpp "saiga_vulkan")
    saiga_test(test_vulkan_headless_device.cpp "saiga_vulkan")
    saiga_test(test_vulkan_buffer.cpp "saiga_vulkan")
    saiga_test(test_vulkan_texture.cpp "saiga_vulkan")
    saiga_test(test_vulkan_texture_upload_queue.cpp "saiga_vulkan")
    saiga_test(test_vulkan_shader.cpp "saiga_vulkan")
    # Layouts from the shaders' reflection, resources by name, layouts by hand checked, reloads that change the layout
    saiga_test(test_vulkan_pipeline_layout.cpp "saiga_vulkan")
    # The pipeline cache file of a device (VulkanParameters::pipelineCacheDirectory)
    saiga_test(test_vulkan_pipeline_cache.cpp "saiga_vulkan")
    # Uniforms and textures pushed by name, the frame's uniform memory and the default descriptors
    saiga_test(test_vulkan_push_descriptors.cpp "saiga_vulkan")
    # Reads of textures and buffers without a stall (ReadbackQueue)
    saiga_test(test_vulkan_readback.cpp "saiga_vulkan")
    saiga_test(test_vulkan_glsl_single_file.cpp "saiga_vulkan")
    if (MODULE_OPENGL AND EGL_FOUND)
        saiga_test(test_glsl_both_backends.cpp "saiga_opengl" "saiga_vulkan")
    endif ()
    saiga_test(test_vulkan_compute.cpp "saiga_vulkan")
    saiga_test(test_vulkan_headless_renderer.cpp "saiga_vulkan")
    if (GLFW_FOUND)
        # A window of the window system and its swap chain (skipped without a display; CI runs the tests with the
        # label "display" in Xvfb)
        saiga_test(test_vulkan_glfw_window.cpp "saiga_vulkan")
        set_tests_properties(test_vulkan_glfw_window PROPERTIES LABELS display)
    endif ()
    saiga_test(test_vulkan_sampler.cpp "saiga_vulkan")
    saiga_test(test_vulkan_render_target.cpp "saiga_vulkan")
    saiga_test(test_vulkan_draw.cpp "saiga_vulkan")
    saiga_test(test_vulkan_pipeline_state.cpp "saiga_vulkan")
    saiga_test(test_vulkan_memory.cpp "saiga_vulkan")
    saiga_test(test_vulkan_world.cpp "saiga_vulkan")
    saiga_test(test_vulkan_scene.cpp "saiga_vulkan")
    saiga_test(test_vulkan_lighting.cpp "saiga_vulkan")
    saiga_test(test_vulkan_shadows.cpp "saiga_vulkan")
    saiga_test(test_vulkan_sync.cpp "saiga_vulkan")
    saiga_test(test_vulkan_local_lights.cpp "saiga_vulkan")
    # S27a: the far rules of the culling and the instance shaders
    saiga_test(test_vulkan_far_content.cpp "saiga_vulkan")
    saiga_test(test_vulkan_impostors.cpp "saiga_vulkan")
    saiga_test(test_vulkan_terrain.cpp "saiga_vulkan")
    saiga_test(test_vulkan_standalone_window.cpp "saiga_vulkan")
endif ()

if (MODULE_ENGINE)
    # Engine tests: test_engine_<area>.cpp (docs/engine_design.md §18.1)
    saiga_test(test_engine_smoke.cpp "saiga_engine")
    saiga_test(test_engine_core.cpp "saiga_engine")
    saiga_test(test_engine_ecs.cpp "saiga_engine")
    saiga_test(test_engine_ecs_benchmark.cpp "saiga_engine")
    saiga_test(test_engine_ecs_storage.cpp "saiga_engine")
    saiga_test(test_engine_scheduler.cpp "saiga_engine")
    saiga_test(test_engine_world.cpp "saiga_engine")
    # A second translation unit: types of the same name in unnamed namespaces (event type check)
    target_sources(test_engine_world PRIVATE engine_world_second_tu.cpp)
    saiga_test(test_engine_spatial_grid.cpp "saiga_engine")
    saiga_test(test_engine_gameobject.cpp "saiga_engine")
    saiga_test(test_engine_world_api.cpp "saiga_engine")
    saiga_test(test_engine_save.cpp "saiga_engine")
    saiga_test(test_engine_data.cpp "saiga_engine")
    saiga_test(test_engine_scenarios.cpp "saiga_engine")
    saiga_test(test_engine_app.cpp "saiga_engine")
    saiga_test(test_engine_debug_ui.cpp "saiga_engine")
    saiga_test(test_engine_inspector.cpp "saiga_engine")
    saiga_test(test_engine_net.cpp "saiga_engine")
    saiga_test(test_engine_replication.cpp "saiga_engine")
    saiga_test(test_engine_net_benchmark.cpp "saiga_engine")
    saiga_test(test_engine_extract.cpp "saiga_engine")
    saiga_test(test_engine_lighting.cpp "saiga_engine")
    saiga_test(test_engine_lighting_tools.cpp "saiga_engine")
    saiga_test(test_engine_terrain.cpp "saiga_engine")
    saiga_test(test_engine_terrain_edit.cpp "saiga_engine")
    saiga_test(test_engine_terrain_net.cpp "saiga_engine")
    saiga_test(test_engine_terrain_benchmark.cpp "saiga_engine")
    saiga_test(test_engine_terrain_render.cpp "saiga_engine")
    saiga_test(test_engine_lighting_render.cpp "saiga_engine")
    saiga_test(test_engine_spaces.cpp "saiga_engine")
    # The content generation (S23a): the toolkit, the integer lint, the pipeline and the committed content hashes; with
    # SAIGA_CONTENT_UBSAN its own unit (the toolkit's inline functions, the test generator) with trapping UBSan
    saiga_test(test_engine_content.cpp "saiga_engine")
    if (SAIGA_CONTENT_UBSAN)
        target_compile_options(test_engine_content PRIVATE ${SAIGA_CONTENT_UBSAN_FLAGS})
    endif ()
    saiga_test(test_engine_content_benchmark.cpp "saiga_engine")
    # Far content (S27a): the toolkit, far bands and bases, the far cache, the far system and the committed far block
    # (content code: with SAIGA_CONTENT_UBSAN as test_engine_content); the non-gating far benchmark
    # (SAIGA_FAR_BENCHMARK=full: the local form)
    saiga_test(test_engine_far_content.cpp "saiga_engine")
    if (SAIGA_CONTENT_UBSAN)
        target_compile_options(test_engine_far_content PRIVATE ${SAIGA_CONTENT_UBSAN_FLAGS})
    endif ()
    saiga_test(test_engine_far_benchmark.cpp "saiga_engine")
    # Streaming (S24): the residency, Simulated, arrivals; the streaming scenarios (S25 and S26 add theirs); the
    # non-gating streaming benchmark (SAIGA_STREAMING_BENCHMARK=full: the local form)
    saiga_test(test_engine_streaming.cpp "saiga_engine")
    saiga_test(test_engine_streaming_scenarios.cpp "saiga_engine")
    saiga_test(test_engine_streaming_benchmark.cpp "saiga_engine")
    # World save directory (S25): entity unloading and reloading, the save directory (memory file system), the crash
    # enumeration of commits (G9), the non-gating save benchmark
    saiga_test(test_engine_unload.cpp "saiga_engine")
    saiga_test(test_engine_save_directory.cpp "saiga_engine")
    saiga_test(test_engine_save_crash.cpp "saiga_engine")
    saiga_test(test_engine_save_benchmark.cpp "saiga_engine")
    # World over the network (S26): the network schema, the handshake, chunk subscriptions and snapshots
    saiga_test(test_engine_world_net.cpp "saiga_engine")
    # S27b: the region levels over the network (far content on streaming clients, the coarse terrain of far edits)
    saiga_test(test_engine_far_net.cpp "saiga_engine")
    # S27c: far content with impostors through the render path (the golden far_forest), the impostor files
    saiga_test(test_engine_far_render.cpp "saiga_engine")
    # S27d: retiring a generator version (stored bases, their conversion, BASE / RBAS / CIDX 2, the snapshots)
    saiga_test(test_engine_retired_versions.cpp "saiga_engine")
    # S28a: the physics core (Jolt runtime, lint, bodies, contacts, queries)
    saiga_test(test_engine_physics.cpp "saiga_engine")
    saiga_test(test_engine_physics_terrain.cpp "saiga_engine")
    saiga_test(test_engine_physics_content.cpp "saiga_engine")
    # The physics scenarios in every variant (plain, repeat, save/load, host + client)
    saiga_test(test_engine_physics_scenarios.cpp "saiga_engine")
    # The non-gating physics benchmark (SAIGA_PHYSICS_BENCHMARK=full: the local form)
    saiga_test(test_engine_physics_benchmark.cpp "saiga_engine")
    # S28b: wheeled vehicles (WheeledVehicle on Jolt's VehicleConstraint)
    saiga_test(test_engine_vehicle.cpp "saiga_engine")
    # S29a: characters (CharacterBody on Jolt's CharacterVirtual, the character_physics mover)
    saiga_test(test_engine_character.cpp "saiga_engine")
    # The character scenarios in every variant (plain, repeat, save/load, host + client)
    saiga_test(test_engine_character_scenarios.cpp "saiga_engine")
    # S29b: proxies, PushImpulse and ownerImpulse on client-owned characters (a host and a client over loopback)
    saiga_test(test_engine_character_net.cpp "saiga_engine")
    # The non-gating host_step benchmark (SAIGA_HOST_STEP_BENCHMARK=full: the local form)
    saiga_test(test_engine_host_step_benchmark.cpp "saiga_engine")
    # S30a: placed pieces in one world (types, store, queries, stamped pieces, saves, render sets, colliders, tools)
    saiga_test(test_engine_pieces.cpp "saiga_engine")
    # The piece scenarios in every variant (plain, repeat, save/load, S30b: host + client)
    saiga_test(test_engine_piece_scenarios.cpp "saiga_engine")
    # S30b: pieces over the network (PieceModification, the snapshot's pieces, the client's sync, the schema section)
    saiga_test(test_engine_piece_net.cpp "saiga_engine")
    # The piece render path (the golden pieces_wall, the piece lights in the scene)
    saiga_test(test_engine_piece_render.cpp "saiga_engine")

    # Compile-fail tests of the visit field rules (docs/engine_design.md §7.2): case 0 must compile, the others must
    # fail with their static_assert message. The targets are not built by default; ctest builds them one at a time.
    set(ECS_FIELD_RULE_MESSAGES
        "ecs_field_rules_ok"
        "float fields only in components with allowFloat"
        "enum fields need EnumNames"
        "unsupported field type"
        "unsupported field type"
        "only in components with allowFloat"
        "float fields only in components with allowFloat"
        "is not supported \\(use std::vector<uint8_t>\\)"
        "allowFloat only in Render"
        "unsupported field type")
    foreach (FIELD_CASE RANGE 0 9)
        set(FIELD_TARGET compile_fail_ecs_field_${FIELD_CASE})
        add_executable(${FIELD_TARGET} EXCLUDE_FROM_ALL compile_fail/ecs_field_rules.cpp)
        target_link_libraries(${FIELD_TARGET} saiga_engine)
        target_compile_definitions(${FIELD_TARGET} PRIVATE FIELD_CASE=${FIELD_CASE})
        set_target_properties(${FIELD_TARGET} PROPERTIES FOLDER tests/compile_fail)
        list(GET ECS_FIELD_RULE_MESSAGES ${FIELD_CASE} FIELD_MESSAGE)
        if (FIELD_CASE EQUAL 0)
            # The control case must build (exit code 0)
            add_test(NAME ${FIELD_TARGET}
                     COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target ${FIELD_TARGET} --config $<CONFIG>)
        else ()
            # The build must fail and print the static_assert message
            add_test(NAME ${FIELD_TARGET}
                     COMMAND ${CMAKE_COMMAND} -DBUILD_DIR=${CMAKE_BINARY_DIR} -DTARGET=${FIELD_TARGET}
                             -DCONFIG=$<CONFIG> -DEXPECT=${FIELD_MESSAGE}
                             -P ${CMAKE_CURRENT_SOURCE_DIR}/compile_fail/expect_build_failure.cmake)
        endif ()
        # One build at a time in the build directory
        set_tests_properties(${FIELD_TARGET} PROPERTIES RESOURCE_LOCK cmake_build_dir)
    endforeach ()
endif ()

if (MODULE_CUDA)
    saiga_test(test_cuda_image.cu "saiga_cuda")
    saiga_test(test_cuda_simple.cu "saiga_cuda")
    saiga_test(test_cuda_thrust.cu "saiga_cuda")
    saiga_test(test_cuda_bvh.cu "saiga_cuda")
    saiga_test(test_cuda_algorithms.cu "saiga_cuda")
    saiga_test(test_cuda_image_processing.cu "saiga_cuda")
    if (MODULE_VISION)
        saiga_test(test_cuda_orb.cu "saiga_cuda" "saiga_vision")
    endif ()
    if (MODULE_OPENGL AND EGL_FOUND)
        saiga_test(test_cuda_opengl_interop.cpp "saiga_cuda" "saiga_opengl")
    endif ()
endif ()








