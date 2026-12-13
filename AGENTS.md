# AGENTS.md

Guidance for AI coding agents (and humans) working in this repository.

## Project Overview

**Saiga** is a C++ utility, rendering and computer-vision framework (OpenGL and Vulkan
renderers, a CUDA module, and a vision module for SLAM, reconstruction, registration and
optimization).

- Language: C++17 (`cxx_std_17` on `saiga_core`), CUDA code is compiled as C++17 and needs CUDA 12.0 or newer
- Build system: CMake (>= 3.16; the engine module needs >= 3.20 for Jolt), version 1.3.2 (root `CMakeLists.txt`)
- Namespace: `Saiga`
- Libraries: one shared library per module — `saiga_core`, `saiga_opengl`, `saiga_vulkan`, `saiga_engine`,
  `saiga_vision`, `saiga_cuda` (exported as `Saiga::<name>`); games are samples in `samples/games/<name>/` (`game_<name>`)
- `saiga_engine` links Jolt Physics (static, private, symbols hidden; downloaded by the configure with FetchContent, S28)
- Tests: googletest (`submodules/googletest`), one executable per test file, run with `ctest`
- License: MIT

## Repository Layout

```
CMakeLists.txt          Root build: all SAIGA_* options, dependency includes, configured headers, subdirs
cmake/
  Dependencies_<module>.cmake   Finds each module's dependencies; sets MODULE_<NAME> if the module can be built
  Module_CMakeLists.txt         Unused old module recipe; each module's own CMakeLists.txt globs its sources
  Saiga_compiler_flags.cmake    Warning / optimization / sanitizer flags
  select_compute_arch.cmake     CUDA arch selection (SAIGA_CUDA_ARCH, else autodetect)
  Find*.cmake                   Find modules for the optional dependencies
src/
  saiga/
    core/               saiga_core: math, image (load/store/decode), util (threads, ini, file io), geometry,
                        camera, imgui, window, sound, model, time, sophus, ...
                        util/mcp/: McpServer (MCP over HTTP JSON-RPC on loopback; tools run in poll())
                        image/stb_image.h and image/stb_image_write.h export stb (vendored in image/stb/)
    vision/             saiga_vision: ba, pgo, imu, features, reconstruction, slam, recursive solvers, ceres/g2o glue
    cuda/               saiga_cuda: device helpers, reduce/scan/shfl, memory, streams, imageProcessing, thrust helpers
    opengl/             saiga_opengl: buffers, shaders, textures, rendering, window, imgui, ffmpeg, vr
                        window/StandaloneWindow: the base of OpenGL apps; its window backend is chosen at runtime
                        (WindowParameters::backend, `window_backend` in config.ini): glfw_Window or, headless, the
                        OffscreenWindow (egl/, an EGL pbuffer with ImGui and no window system), or without EGL (Windows) the
                        HiddenGLFWWindow (a GLFW window that is never shown, with the same ImGui)
                        imgui/imgui_opengl.h: ImGuiOpenGLRenderer, the base of the OpenGL ImGui renderers;
                        addTexture/removeTexture give the ImTextureID of a texture as the Vulkan ImGui renderer does,
                        requireAddedTextures asserts when ImGui draws a texture that wasn't added
                        pipeline.h: applyPipelineState sets the complete fixed-function state of a PipelineState
                        (core/rendering/PipelineState.h, API independent; Vulkan: PipelineInfo::setState),
                        GraphicsPipeline pairs it with a shader. Every pass of the renderers applies its state before
                        drawing or calling the application, and clears with clearFramebuffer; code that draws inside
                        someone else's pass changes a copy of currentPipelineState(). PipelineStateCache (off by
                        default) skips unchanged values; its validation mode finds code that bypasses it.
                        setClipSpace(ClipSpace::Vulkan) (glClipControl) renders in Vulkan's clip space with the
                        projections of a Camera with vulkanTransform: images have Vulkan's rows in memory
                        tests/test_opengl_renderers.cpp renders every renderer configuration; with
                        SAIGA_RENDERER_TEST_OUTPUT=<dir> it writes the images to compare them before and after a change
    vulkan/             saiga_vulkan: instance, swapchain, pipelines, memory, renderer (VulkanForwardRenderer with
                        ForwardRenderingParameters: MSAA, reversed-Z with an infinite far plane). Vulkan 1.3 core only
                        (instance/device API version 1.3 also on 1.4 drivers; extensions: only surface/swapchain and
                        debug_utils for validation) and uses its core
                        features: dynamic rendering (pipelines take RenderingFormats, no VkRenderPass),
                        synchronization2 (pipelineBarrier2/submit2), timeline semaphores
                        (VulkanBase::frameTimeline; VulkanBase::deferDelete for objects in use by frames in flight) and
                        shaderDemoteToHelperInvocation (shaders are compiled for SPIR-V 1.6: discard is a demote).
                        Renderer (VulkanRenderer): the base of VulkanForwardRenderer and RenderScene's frame (swap chain
                        or offscreen images in VulkanParameters::offscreenFormat, command buffers and submit, ImGui
                        frame, screenshots, selectSampleCount, the GPU sections). Without vsync the swap chain takes
                        MAILBOX, else IMMEDIATE, else FIFO (VulkanSwapChain::choosePresentMode); the image acquire waits
                        at most VulkanParameters::acquireTimeoutMs (100 ms; 0: without a limit) and skips the frame
                        then (a window the compositor doesn't show must not stop the main loop).
                        Barrier.h: shaderWriteBarrier(cmd, uses), the counterpart of glMemoryBarrier (one global
                        barrier from shader storage writes to the uses, named after GL's bits).
                        Resources: buffer/ (vertex, index, uniform, staging, indirect; ReadbackQueue, VulkanBase::
                        readbacks(): reads of textures and buffers whose callbacks run once their frame completed), texture/ (Texture2D, 2DArray,
                        Cube, 3D with mipmaps and download; fromImage flips by default, fromData/upload/uploadRegion
                        take tightly packed texels unflipped; setSwizzle for the view's component mapping; Sampler;
                        RenderTarget for offscreen passes incl. MSAA and multiple color attachments)
                        pipeline/: PipelineBase::init(base) takes the descriptor set layouts and push constant ranges
                        from the shaders (ShaderLayout.h, the reflection of core/rendering/ShaderReflection.h);
                        DescriptorSet::assign(name, ...) by the resources' names, checkBlockSize, pushConstant(cmd,
                        value). Sets given with addDescriptorSetLayout (shared sets) and layouts by hand (init(base, n))
                        are checked against the shaders in create() (an assertion: not without SAIGA_ASSERTS; layouts by
                        hand for SPIR-V without names are not checked). A reload that changes the layout rebuilds it; a
                        DescriptorSet is allocated again when it is bound or assigned next (DescriptorSet::refresh). A
                        reload that would change a set with raw descriptor sets (createRawDescriptorSet) or doesn't fit
                        a given layout keeps the previous pipeline. Shared sets (SceneLightingSet, SceneCulling,
                        TerrainPass, ImpostorAtlas) come from sharedDescriptorSetLayout(file(s), set, stages), e.g. from
                        a file that only declares the set (shader/vulkan/scene/lighting/lighting_set.frag); no binding
                        number is written in C++. setPushDescriptorSet(set) makes a set a push descriptor set
                        (VK_KHR_push_descriptor, VulkanBase::pushDescriptors): pushUniforms / pushTexture / pushBuffer
                        by name, uniforms from blockData(name) (ShaderBlockData) in the frame's uniform memory
                        (buffer/FrameUniformAllocator, VulkanBase::frameUniforms()); bind() pushes the defaults.
                        Every descriptor set starts with the default descriptors (DefaultDescriptors.h, zero textures
                        of the reflected image type and a zero buffer), so unassigned bindings are valid
                        memory/: VulkanMemory allocates every buffer/image with VMA (submodules/VulkanMemoryAllocator,
                        own vk::Buffer per allocation, offset 0); mark_dynamic() moves a resource into VMA pools that
                        VMA's defragmentation compacts (full_defrag(), or incremental passes in update() per frame);
                        moved handles reach descriptors through DynamicDescriptorSet, images keep the layout tracked in
                        ImageData::layout (Texture::transitionImageLayout / setImageLayout)
                        world/: the game side of the world prototype (S19a; used by game_world, flight, racing): the
                        prototype height hook PrototypeTerrain (prototypeHeight, prototypeSurfaceHeight; S20) and the
                        generators, WorldSettings (GUI, game_* MCP tools), PrototypeForest (the trees as RenderScene
                        instance sets), PrototypeScene (attach to the scene, settings widgets, statistics; no GPU
                        resources), benchmark paths and samples WorldBenchmark
                        scene/RenderScene: the engine app's HDR frame (S17; shader/vulkan/scene/): fp16 MSAA scene pass
                        with reversed-Z D32, clay mode (identity tone map, hardware average resolve) or ACES (tone-map
                        weighted resolve), pre-exposure (sceneWritesLinear/preExposure), post + ImGui in one pass;
                        scene content (S18): MeshPool (meshes, materials, palette; vertex/index buffers sub-allocated
                        with VMA virtual blocks, SubAllocatedBuffer), InstanceBuffer (static instance sets per region,
                        dynamic instances; S27a: the far rules of far-managed instances, StaticInstance flags,
                        FarRenderParameters, the FarFrame block), SceneCulling (offset table, GPU culling count/scan/write passes, indexed
                        indirect draws per pipeline class, flat shading), MeshImport (glTF via assimp, flat colors);
                        S27c impostors (§10.4): MeshLods::impostor (billboard or octahedral per mesh, the fifth LOD in the
                        internal classes ImpostorOctahedral / ImpostorBillboard), ImpostorAtlas (three arrays, one layer
                        per mesh), ImpostorFile (the .impostor codec, the source hash, the frame math's CPU reference),
                        ImpostorBaker (the classes' IMPOSTOR_BAKE variants), impostor*.vert/.frag/.glsl and
                        lighting/shadow_impostor.* (the shadow pipeline table's impostor entries);
                        terrain (S20): TerrainAtlas (the GPU terrain set: int32 storage buffers of tiles, pyramid, page
                        table and grass masks, the upload queue with a per-frame byte cap), TerrainPass (CDLOD in
                        double with a 64 m frame anchor, skirts, the water plane, the sky, TerrainFrame), GrassPass
                        (chunk-relative grass from masks), TerrainTiles (pure tile / pyramid / mask generation);
                        prototype passes (S19a): setFoliageTexture (S36; the foliage texture and the S20 sky), the
                        PrototypeFoliage pipeline class of the trees, the depth pre-pass (off for the prototype) and the
                        SAMPLE_ZERO depth resolve; GPU sections with sub-sections (scene.terrain, scene.instances, ...; S27f:
                        scene.instances.meshes / .impostors, shadow.cascades.c0-c3 with .terrain);
                        lighting (S36, shader/vulkan/scene/lighting/): SceneLighting (the block) and its owner
                        SceneLightingSet (the set-1 layout of every scene pipeline incl. terrain, grass and sky, 1x1
                        dummies), lighting.glsl (shadeSurface, the one light model: clay's studio environment, which
                        reproduces S19a, or GGX in lux with an environment), BrdfLut, AmbientProvider / SkyAmbient
                        (the environment map's SH), Atmosphere (Hillaire LUTs, the sky with sun, moon and stars),
                        EnvironmentMap (capture, prefilter, SH; front / back), CloudLayer (the 2D clouds and their
                        shadows); the environment GPU section (atmosphere, environment map), scene.clouds; the debug
                        core: LightingDebug (debug views, previews with their reduction, pixel readbacks, the probe
                        frames), DebugLines (sections scene.debug, lighting.preview); S36a2 the sun and moon shadows:
                        CascadedShadows (fitting, staggering, the shared depth range, the D32 array), ShadowPipelineTable
                        (the classes' shadow pipelines, lighting/shadow_*.vert/.frag; a class without an entry casts
                        nothing), the shadow views of SceneCulling (view masks per work chunk), TerrainPass::
                        selectForShadow (terrain casters), HorizonShadows (the far terrain horizon map, horizon_*.comp);
                        receivers in lighting/shadows.glsl (the grass per vertex); sections shadow, shadow.cascades,
                        shadow.horizon; S36b the local lights: LocalLights (the CPU table, the frame's selection and
                        light buffer; addLight / addLights), LightClusters (light_cluster_bounds.comp, light_cluster.comp:
                        clustered light culling, section lights; clusters.glsl), ShadowAtlas (the cached two-layer D16
                        atlas of the shadowed local lights, faces as SceneCulling views, the shadow pipelines' and the
                        terrain's ATLAS_DEPTH variants, atlas_depth.frag, atlas_shadow.glsl; section shadow.atlas)
                        VulkanDevice/createVulkanDevice: instance, surface and device (VulkanRenderer and the app;
                        createHeadlessVulkanDevice: without window or renderer, frames end with VulkanBase::endFrame;
                        setHeadlessDeviceReuse: the tests' pool of headless devices)
                        window/StandaloneWindow: the base of Vulkan apps (VulkanExampleBase); the window backend is
                        chosen at runtime as in opengl/: GLFWWindow or HeadlessWindow (offscreen images, ImGui through
                        ImGuiHeadlessRenderer; core/imgui/imgui_headless_platform.h is shared with OpenGL).
                        The window operations (title, icon, attention, bringToFront, maximize, content scale, isShown,
                        setSize) are WindowBase's, so OpenGL and Vulkan windows offer the same; the GLFW windows of both
                        share core/glfw/glfw_window_util.h (GLFWWindowUtil: creation in the parameters' mode, the
                        glfw_EventHandler callbacks incl. resize, drops, close and content scale, icons, cursors)
                        imgui/ImGuiVulkanRenderer: textures for ImGui::Image with addTexture/removeTexture, or for one
                        frame with frameTexture (released after the frame; descriptor sets per frame slot, rewritten).
                        ImGui's own textures (the font atlas, which ImGui 1.92 grows and rebuilds at run time) come
                        through ImGuiBackendFlags_RendererHasTextures: updateBuffers records their creation and updates
    engine/             saiga_engine (namespace Saiga::Engine, needs the vulkan module): the game engine of
                        docs/engine_design.md; core/: EngineVersion, JobPool (parallelFor, the caller
                        participates), Rng (PCG32), Hash (FNV-1a 64), LogRing and SAIGA_LOG (Log.h), Profiler, StreamingPool (S20:
                        background generation jobs, drained on the main thread); terrain/ (S20): TerrainSystem (the
                        World's terrain: terrainHeight, visual streaming of the view camera's space, completeView,
                        readiness, the single send point to the sink), TerrainStore, TerrainGeneration; S22
                        terraforming: TerrainBrush and the integer BrushKernel, applyTerrainEdit (World::editTerrain),
                        TerrainEditStore (delta blocks, per-chunk sequence, World::terrainEdits / terrainSample),
                        TerrainDeltaCodec, TerrainMessages (TerrainModification), the visual path
                        (TerrainVisualPatch: merge at the send point and edited grass masks, TerrainDirtyQueue: the
                        patch step); tests/test_engine_terrain_edit.cpp, _net.cpp, _benchmark.cpp; S23a: HookGenerator
                        (an S20 height hook as a Generator: the games' prototype fixture, the tests' hooks);
                        content/ (S23a, docs/engine_design.md §12.1): GenerationPipeline (phase A: generators, space
                        list, plans of every space instance, sitesByChunk, plan hashes; phase B: prefab entities
                        against classes, components, meshes; heights with the composed site patches, chunkBase /
                        chunkPlacement, ContentSource for pool jobs, stampList / staticList), GeneratorList, Generator.h
                        / WorldPlan.h / ChunkContent.h (the interface), Prefab / PrefabStore (versioned prefab files),
                        ContentCache (WorldSetup::sharedContent), ContentHash (plan hashes), ContentHashFile
                        (checkContentHashes), ContentConvert (exact conversions), ChunkRecords (CREC state: placement
                        versions and, S23b, tombstones), chunkStampSystem (phase 7, host); S23b: Tombstones
                        (World::tombstone's checks and apply, tombstone-on-edit inside applyTerrainEdit,
                        tierOneSurface), ContentMessages (TombstoneModification),
                        ContentRenderSystem (the content render sets: one instance set per chunk, centres None / View
                        (EngineApp) / Players (ScenarioWorld), the re-snap queue); S27a far content (§10.4):
                        FarContentSystem (World::farContent: the far nodes of the view, selection by V(λ), swaps,
                        overlays), FarBaseBuilder, FarSummary (derived; S27b: its canonical encoding, the streaming client's far nodes of levels >= 1 from the host's summaries), FarCache (the far disk cache,
                        WorldSetup::farCache), ContentMeshes (the slots' meshes, shared); S27d: StoredBases (the World's
                        stored placement bases of retired versions, Generator::retirement), StoredBaseCodec (also the
                        far cache's per-chunk instance form), StoredBaseConversion (the background conversion after a
                        load or open); content/gen/ (integer only,
                        linted): FixedMath.h, TrigTable,
                        IntNoise, SitePatch, ChunkGeneration, SectionHash, FlatGenerator (GeneratorId 0),
                        AuthoredSpaceGenerator, S27a HierarchicalOrder, FarThinning.h, FarGeneration; api/ComponentJson (the component-JSON path of spawn and stamping);
                        net/GenerationInfo (S26: the generation info of JoinAccept and Resync); tests/test_engine_content.cpp (+ content_lint.h, the fixture in
                        tests/content_lint_fixture/, content_test_generator.h, content_test_setup.h),
                        _content_benchmark.cpp; tests/test_engine_far_content.cpp (+ far_test_setup.h),
                        _far_benchmark.cpp, tests/test_vulkan_far_content.cpp (S27a), tests/test_vulkan_impostors.cpp and
                        tests/test_engine_far_render.cpp (S27c), tests/test_engine_retired_versions.cpp (S27d);
                        streaming/ (S24, §12.3; worlds with WorldConfig::streaming):
                        ChunkResidency (the resident chunk set around the streaming centres: pinned level-0 base tiles,
                        held placements, residency jobs on the streaming pool applied in phase 7, the step-start
                        refresh, synchronous mode for ScenarioWorld, completeResidency, dropAll), SimulationSet (the
                        Simulated tag by 32 m cells), Islands (IslandLimitEvent, IslandState), StreamingStats /
                        StreamingSettings, the systems streaming and simulation (phase 7), Arrivals.cpp
                        (requestArrival, checkArrival, arrivalProgress, the held state) and WorldStreaming.cpp (the
                        World's streaming members); tests/test_engine_streaming.cpp, _streaming_scenarios.cpp,
                        _streaming_benchmark.cpp (SAIGA_STREAMING_BENCHMARK=full: the local form), streaming_test_setup.h;
                        ecs/: Registry,
                        View, ComponentPool (S26b: paged components, no stored component mask, the hot state and the
                        Transform change tracking by blocks; tests/test_engine_ecs_storage.cpp), BitOps.h in core/util, visit rules and binary visitors (Visit.h, VisitBinary.h, FieldList.h),
                        VisitJson.h (JSON form of visit), SAIGA_LOG_E; components/: EngineIds.h, Transform, Parent,
                        LocalTransform, Player, Health, PlayerInput, CharacterIntent, Persistent, RenderInstance
                        (S19b: the mesh name an entity renders), SpaceLink (S21: an entrance to another space),
                        PendingTransition (S21: a requested transition; S24: an arrival, Replicate::Host),
                        StreamingAnchor / IslandState (S24), LightSource (S36b: an entity's local light,
                        sent by the extract: ExtractSystem::updateLights), WorldTime / Weather (S36: the time of day
                        (global) and the weather (space state) with WorldSetup::environment.enabled, else plain
                        components); lighting/ (S36): EnvironmentSetup, EnvironmentFile (environment.json), the
                        celestial model (Celestial), worldTimeSystem (addEnvironmentSystems), the validated writes
                        setWorldTime / setWeather (EnvironmentWrites), the environment extract (EnvironmentExtract),
                        set_lighting's key table and validateLightingValues (LightingKeys; tool, tab and file);
                        physics/ (S28a; Jolt only in physics/*.cpp and physics/internal/, checked by
                        PhysicsLint.JoltOnlyInPhysics; the .cpp files except CpuCheck.cpp are the object library
                        saiga_engine_physics, the only sources with Jolt's flags): PhysicsWorld (World::physics(): one
                        Jolt system per space, bodies of Collider + RigidBody (components/) from the structural log,
                        the phase-5 physicsSystem (Systems.h), frozen and held bodies, sorted ContactEvents per pair,
                        sorted raycast / overlapSphere behind SystemResource::Physics), PhysicsConfig
                        (WorldConfig::physics), CollisionAssets (WorldSetup::collisionAssets, addStatic, the collision
                        hash of the handshake), terrain height fields per chunk patched by every terrain change
                        (TerrainCollider.cpp), the floor plane of terrain-less spaces, compound cells of tier 1 and
                        static parts (ColliderCells.cpp), the residency part PartColliders (ColliderPart.cpp), the
                        collision sets of worlds without streaming (CollisionSet.cpp), CpuCheck (x86-64-v3 at load
                        time), JoltRuntime; tests/test_engine_physics.cpp, _terrain.cpp, _content.cpp, _scenarios.cpp,
                        _benchmark.cpp, tests/physics_test_setup.h; S28b: WheeledVehicle (components/; Jolt's
                        VehicleConstraint on the body, VehicleBodies.cpp: input before the update, state written back
                        and restored on recreation, disabled while frozen), tests/test_engine_vehicle.cpp;
                        S29a: CharacterBody (components/; characterCapsule) on Jolt's CharacterVirtual
                        (CharacterBodies.cpp, physics/internal/CharacterBodies.h: created on the owner, the inner body
                        in the layer CharacterInner, objectLayerOf, the per-space character list, the phase-5 mover
                        characterPhysicsSystem with holds and the write-back), SpaceTemplate::floorPlane;
                        tests/test_engine_character.cpp, _character_scenarios.cpp, tests/character_test_setup.h,
                        tests/test_engine_host_step_benchmark.cpp; pieces/ (S30a, §12.5, simplified: placed pieces in one
                        world): PieceTypes.h (PieceKey, PieceView, PieceTypeInfo, the slots 253 / 254, the caps),
                        PieceTypeList (WorldSetup::pieceTypes, the state structs), PieceStore (World::pieces: per chunk
                        the placed pieces, removed stamped pieces, overrides; the step-scoped counter reservations,
                        PieceStats), Pieces.cpp (the World's writes and reads, onPiecesChanged), PieceQueries.cpp
                        (piecesInBox, pieceNeighbours: the SAT), PieceRenderSystem (one set and one light list per chunk
                        near the content centres), PieceCodec (the per-chunk form of PIEC, RPCE and the snapshot);
                        the pieces in the compound cells (ColliderCells.cpp, PhysicsWorld::piecesChanged, RayHit::piece);
                        S30b: pieces over the network (net/PieceMessages: PieceModification; ChunkSnapshot bit 4, the
                        client's sync in ClientChunkSync, the network schema's pieces section, protocol 6);
                        tests/test_engine_pieces.cpp, _piece_scenarios.cpp, _piece_render.cpp, _piece_net.cpp,
                        tests/piece_test_setup.h;
                        S29b: client proxies (Proxies.cpp,
                        physics/internal/Proxies.h: kinematic bodies of the replicated roots around the client's
                        players and characters on the interpolation timeline, InterpolationBuffer::peek,
                        SpaceTemplate::clientPhysicsRadius; the client's collision sets centred on them), PushImpulse
                        (CharacterPush.cpp: the client's deepest contacts, the host's validation, queue and Jolt's
                        push rule; WorldConfig::clientPush in JoinAccept / Resync, protocol 5), OwnerCommand v3
                        kImpulse (ownerImpulse on client-owned characters), CharacterBody::moveVelocity (what remote
                        characters push with); tests/test_engine_character_net.cpp;
                        world/: World (also the mesh and material name
                        tables, WorldSetup::renderAssets, setRenderSink; S20: SpaceTemplate and
                        WorldConfig::spaceTemplates, terrainHeight, spaceSeed; S21: several spaces incl.
                        SpaceTemplate::enclosed, moveToSpace and the space primitive setSubtreeSpace/teleportTo, a
                        space-state entity per space, requestTransition, spaceReadiness; SpaceTransitionSystem: phase 1,
                        completes the PendingTransitions; tests/test_engine_spaces.cpp)
                        (step loop, the setup's context WorldSetup::setContext / World::context, phases, SystemList;
                        S26c the parallel schedule: SystemAccess (declared access), SystemSchedule (the levels per
                        phase), SystemTask (routed calls), ecs/AccessCheck (validation); tests/test_engine_scheduler.cpp,
                        commands, StructuralLog, EventQueues, transformSystem, SpatialGrid and spatialGridSystem for
                        World::queryRadius, Events.h); gameplay/: GameObject,
                        Behaviour (+ World::spawn), ClassList, TickPolicy, the gameplay systems (Systems.h; S21: the
                        optional spaceLinkSystem, SpaceLinkSystem.cpp); api/:
                        WorldApi (the world as JSON by names, for MCP, scenarios, editors; snapshots); tools/:
                        registerWorldTools (MCP world tools), ScenarioWorld/ScenarioList/ScenarioRunner
                        (scenario tests, §17.2); save/: World::save/tryLoad (SaveFormat.h, SchemaTable,
                        MigrationList, SaveDecoder, diffSaves; S21: the optional sections of kSaveSections, SPCE with the
                        space table and its prefix rule; S25: the world save directory: SaveFileSystem (disk) and
                        MemorySaveFileSystem (the crash model of the tests), SaveDirectoryFormat.h / ChunkRecordCodec
                        (records RTER / RREC / RGRP / RSPC, the index CIDX, header, world-state file), ChunkStore (stored
                        entity groups, unloaded spaces, the index of the newest commit), SaveDirectory (open, commits on
                        the SaveIoQueue lane, compaction, retention), EntityGroup (the group form) and GroupLoader on the
                        StagingCore shared with the world loader, EntityUnloading (the step-start hook and the phase-7
                        systems of Systems.h: space_load, chunk_entities, space_unload), EGRP; tests/test_engine_unload.cpp,
                        _save_directory.cpp, _save_crash.cpp, _save_benchmark.cpp, tests/unload_test_setup.h); data/: data files (DataTypeList, DataStore, DataRef,
                        readDataFile); net/: Transport, LoopbackTransport, Fragmenter, MessageList (network messages,
                        World::send), the replication (S16: Replication with the host's NetId table and the client
                        handlers, NetVisitors.h, EngineMessages, NetOwner.h, HostClock, InterpolationSystem;
                        tests/test_engine_replication.cpp; the host + client scenario variants in ScenarioWorld;
                        S26 the world over the network: the handshake JoinRequest / JoinReject / JoinAccept and Resync
                        v2 (JoinMessages, JoinCheck, kProtocolVersion; admission gates the peer lists), NetSchema (the
                        wire's registration, section hashes), GenerationInfo (the adoption of the host's pins,
                        World::replaceGeneration), ChunkMessages (ChunkInterest, ChunkSnapshot, ChunkIndex),
                        ClientChunkSync (per chunk Pending / Synced, the queue, re-requests, unload drops, the `all`
                        subscription of worlds without streaming), HostChunkSubscriptions (subscriptions, the budgeted
                        snapshot queue, per-peer filtering of the live modifications), WireFormat.h;
                        tests/test_engine_world_net.cpp, tests/world_net_test_setup.h; S27b the region levels:
                        RegionMessages (RegionInterest, RegionSnapshot; protocol 2 with the far hash in the
                        handshake), HostRegionSubscriptions (far-node subscriptions, chunk revisions, full and partial
                        snapshots, resends), ClientRegionSync (the far system's interest, the holds of level-0 chunks,
                        the received summaries, the FarDeltaSource of the coarse terrain); tests/test_engine_far_net.cpp;
                        S27d protocol 3: storeBelow in the handshake, ChunkSnapshot bit 3 (stored bases), the far bases
                        of RegionSnapshot bit 2; S30b protocol 6: PieceModification, ChunkSnapshot bit 4 (pieces));
                        sync/ (S19b, depends on saiga_vulkan): RenderSink, VulkanRenderSink (over RenderScene),
                        RecordingRenderSink (tests, every scenario world), ExtractSystem (render instances from the
                        structural log, pose pairs from Transform or RenderPose, the catch-up between steps,
                        interpolatedPose; tests/test_engine_extract.cpp); app/: EngineApp (the engine's frame loop:
                        window or headless, RenderScene and the World's VulkanRenderSink, the view camera
                        setViewCamera, the render hooks init/shutdown/beforeRender/gui, MCP,
                        input map, frame/GPU profiles; S19c: the debug UI DebugUi with its tabs F1-F6 (S36: F5 the
                        LightingTab; S19d: F6 Entities; game tabs F7-F10), DebugConsole whose
                        commands are the MCP tools, McpCallLog of every tool call, set_ui_tab; S21: LoadingScreen, the
                        load of a view space switch, EngineApp::spaceLoading), engineMain and the command line of engine
                        games, InputMap, the app tools (quit, app_status, set_input; screenshot, set_camera (S21: space)
                        /move_camera with the camera hold, list_scenarios/run_scenario); S19d: the debug UI tools: EntityInspector (the
                        Entities tab F6, game tabs F7-F10: list_entities / inspect / set_component, undo), CameraCommand
                        (copy / paste camera as a set_camera line), ProfileFreeze (the Performance tab's freeze and
                        freeze on spike, the tool freeze_profile), the console's argument completion, set_ui_tab(entity),
                        describe_world.structs; S36: the app's
                        EnvironmentSettings, LightingTools (get_lighting, set_time_of_day, set_weather, set_lighting;
                        S36a1b: set_lighting_debug, capture_lighting, probe_lighting, screenshot lighting_view /
                        overlays)
    export.h            SAIGA_<MODULE>_API dll export/import macros
    *.h.in              Configured into build/include/saiga/ (saiga_buildconfig.h, saiga_modules.h, git sha)
  internal/             stb_image wrappers, precompiled-header lists
docs/                   engine_design.md: design and implementation stages of the game engine;
                        stages/Sxx_<name>.plan.md: one plan per stage (template: S05_math_additions.plan.md)
shader/                 GLSL shaders (OpenGL / Vulkan)
                        One file for both backends: the OpenGL format (##GL_*_SHADER markers) compiles for Vulkan
                        with GLSLANG::loadGLSLStage / ShaderPipelineBase::loadGLSLFile; bindings move to
                        vulkanBinding(kind, OpenGL binding), saiga/backend.glsl has VERTEX_ID and DRAW_BLOCK, and
                        GLSL::crossCompileGLSL (saiga_core, saiga/core/rendering/GLSLCompiler.h) checks a shader for
                        both without a GPU or the vulkan module (test_glsl_both_backends draws one with both).
                        reflectSPIRV (saiga_core, saiga/core/rendering/ShaderReflection.h, no glslang needed) reads the
                        descriptors, blocks with their members (by their OpenGL names) and push constants from SPIR-V;
                        test_opengl_shader_reflection compares it with the OpenGL driver's reflection;
                        ShaderBlockData (same directory) writes a block by member name at the reflected offsets
data/                   Sample assets (textures, models); test goldens in data/tests/golden/, benchmark baselines per
                        GPU in data/tests/benchmarks.json; the glTF files of the mesh import tests in data/tests/scene/
                        (generated by its make_gltf.py); engine test data in data/tests/engine/ (data files, the
                        golden save save_v1.bin/.json and the engine schema schema.json, R-SAVE-1): after a deliberate
                        version change regenerate only the schema (SAIGA_UPDATE_GOLDEN=1 ./build/tests/test_engine_save
                        --gtest_filter='SaveFormat.EngineSchemaIsCommitted'); the golden save is rewritten only for a new
                        save format version (it must keep loading otherwise); S23a: the test prefabs in prefabs/, the
                        committed content hashes content_hashes.json (see Tests) and the golden save save_s23a.bin
                        (GENR, CREC; rewritten with SAIGA_UPDATE_GOLDEN=1 ./build/tests/test_engine_content
                        --gtest_filter='ContentSave.CommittedSaveLoads' only for a new GENR / CREC format version);
                        S23b: save_s23b.bin (CREC format 2 with tombstones; the same way with
                        --gtest_filter='ChunkRecords.CommittedSaveLoads'); S25: the save directory save_dir_s25/ (a stored
                        group, edited chunks, an unloaded space; rewritten only for a new directory format version with
                        SAIGA_UPDATE_GOLDEN=1 ./build/tests/test_engine_save_directory
                        --gtest_filter='SaveDirectory.CommittedDirectoryOpens', in a dedicated commit); S27d: save_s27d.bin
                        (BASE: stored bases of a retired v1) and save_dir_s27d/ (RBAS, CIDX format 2), rewritten only for
                        a new BASE / RBAS / CIDX format version or a new engine component (their re-save carries the
                        engine schema table; S28a) with SAIGA_UPDATE_GOLDEN=1
                        ./build/tests/test_engine_retired_versions --gtest_filter='Retirement.Committed*', in a
                        dedicated commit; S30a: save_s30.bin (PIEC) and save_dir_s30/ (RPCE, CIDX format 3): the content
                        test world v4 with placed pieces, a removed stamped piece and an override, rewritten only for a
                        new PIEC / RPCE / CIDX format version with SAIGA_UPDATE_GOLDEN=1 ./build/tests/test_engine_pieces
                        --gtest_filter='PieceSave.Committed*', in a dedicated commit; the test prefab
                        prefabs/test_piece_wall.json (stamped pieces, the test generator v4); S30b: prefabs/
                        test_piece_cellar.json (its pieces without the terrain patch: the enclosed authored space of
                        the scenario enclosed_stamped_pieces, not in the committed hash file)
samples/<module>/       One sample executable per sample_<module>_*.cpp/.cu
samples/games/          Games on saiga_engine, one executable per samples/games/<name>/ (game_<name>, built with samples,
                        the engine and GLFW): the world game world/ (the world prototype on
                        EngineApp: game_world, --benchmark, --lamps (S36b: Lamps.*), --fort (S30a: Fort.*, a fort of
                        placed pieces; S30b: also with --coop), --scenarios (the lamp policy, fort_is_built), MCP of .mcp.json), the tech demos flight/, platformer/, racing/
                        (on EngineApp: simulation in a World, <Game>World.* and <Game>Render.*; data in data/<game>/;
                        S23c: flight's integer OverworldGenerator in flight/content/ (linted), its prefab
                        data/flight/prefabs/ruin.json and hash file data/flight/content_hashes.json; S27e: v2 with
                        far content to the horizon, the baked impostors data/flight/impostors/, FlightCrossing (the
                        crossing benchmark)) and
                        their shared common/, compiled into each game (docs/engine_design.md §18.4). Not tested by tests/
                        (the tests test the engine; the games' scenarios run with --scenarios)
tests/                  test_<module>_*.cpp/.cu + CMakeLists.txt (explicit saiga_test(...) list); test_process_setup.cpp
                        (linked into every test: no core dumps, Vulkan device reuse; see Tests, "Test speed")
submodules/             Vendored git submodules: eigen, glog, googletest, glfw, assimp, zlib, zstd, libpng,
                        libtiff, libzip, libavif, aom, SVT-AV1, TinyTIFF, glslang (built from submodules/CMakeLists.txt),
                        VulkanMemoryAllocator (header only, included by saiga_vulkan), plus tiny-eigen and tiny-glog, which are plain files maintained in this repository
.mcp.json               MCP server "saiga-world" (http://127.0.0.1:8765/mcp) of the running game_world
scripts/setup_worktree.sh   Submodule init for a git worktree (borrows objects from the main checkout)
.github/workflows/tests.yml The CI: Ubuntu 24.04 with GCC and with Clang, CPU-only build (OpenGL on Mesa llvmpipe, Vulkan on
                        Mesa lavapipe) + ctest; Windows MSVC (Ninja + ccache, shared libraries, Core + Vulkan + Engine, no samples;
                        OpenGL and Vision are not built there; the Vulkan tests skip without a driver) + ctest. The
                        Ubuntu jobs fail on any skipped gtest case; the Clang job also builds the samples (incl. the
                        tech demo games, not run) and compiles the content code with SAIGA_CONTENT_UBSAN=ON. Changes of
                        only docs/ and Markdown files skip it
travis/, .travis.yml    Legacy Travis CI — unused
```

## Setup

```shell
git submodule update --init --recursive      # in a git worktree: scripts/setup_worktree.sh
```

System packages (what CI installs on Ubuntu 24.04):

```shell
sudo apt-get install -y --no-install-recommends \
  build-essential cmake ninja-build ccache \
  xorg-dev libwayland-dev libxkbcommon-dev wayland-protocols extra-cmake-modules \
  libgl-dev libegl-dev libegl-mesa0 libgl1-mesa-dri \
  libvulkan-dev mesa-vulkan-drivers vulkan-validationlayers locales
sudo locale-gen de_DE.UTF-8   # Ini.IndependentOfCLocale, Json.NumbersIndependentOfCLocale and
                              # Prefab.IndependentOfCLocale skip without a decimal-comma locale (CI fails on skips);
                              # without sudo: localedef -i de_DE -f UTF-8 <dir>/de_DE.UTF-8 and LOCPATH=<dir>
```

The dependency list in `README.md` is partly outdated (e.g. GLM is no longer used — Eigen is the
math backend); most image/compression libraries come from `submodules/`.

## Build (Linux)

The canonical build is the CI recipe — no GPU, no samples (the OpenGL and Vulkan modules are built and tested on
Mesa's software renderers). Use it unless the change needs CUDA:

```shell
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DSAIGA_BUILD_SAMPLES=OFF \
  -DSAIGA_ARCHNATIVE=OFF \
  -DSAIGA_WRITE_PROJECT_DIR_TO_HEADER=ON
cmake --build build --parallel -- -k 0
```

- `SAIGA_WRITE_PROJECT_DIR_TO_HEADER=ON` writes the source dir into the generated headers so the
  tests find `shader/` and `data/` from the build dir.
- Without Ninja, drop `-G Ninja` and `-- -k 0` (Makefiles: `cmake --build build --parallel $(nproc)`).
- **CMake >= 4.0** refuses the `cmake_minimum_required(VERSION 3.0)` of `submodules/glog`; add
  `-DCMAKE_POLICY_VERSION_MINIMUM=3.5` to the configure. (CI uses CMake 3.28 and does not need it.)
- The configure downloads Jolt Physics (FetchContent, a release tarball checked by its SHA256; network needed once per
  build directory; offline: `-DFETCHCONTENT_SOURCE_DIR_JOLTPHYSICS=<a checkout of the commit in
  cmake/Dependencies_jolt.cmake>`). The engine requires it: a build directory configured before S28 has
  `SAIGA_WITH_JOLT=OFF` cached and fails the configure once; add `-DSAIGA_WITH_JOLT=ON`.
- **GCC 15** fails on warnings in `submodules/assimp`; add `-DASSIMP_WARNINGS_AS_ERRORS=OFF` to the configure. (CI uses
  GCC 13 and does not need it.)
- **Eigen backend check** (math code must also compile with real Eigen, R-MATH-2 of `docs/engine_design.md`; not in CI):
  a separate build directory with only the core module:
  ```shell
  cmake -S . -B build-eigen -DCMAKE_BUILD_TYPE=RelWithDebInfo -DSAIGA_ARCHNATIVE=OFF \
    -DSAIGA_WRITE_PROJECT_DIR_TO_HEADER=ON -DSAIGA_BUILD_SAMPLES=OFF \
    -DSAIGA_WITH_TINY_EIGEN=OFF -DSAIGA_WITH_TINY_GLOG=OFF \
    -DSAIGA_MODULE_VULKAN=OFF -DSAIGA_MODULE_OPENGL=OFF -DSAIGA_MODULE_CUDA=OFF -DSAIGA_MODULE_VISION=OFF
  cmake --build build-eigen --parallel --target test_core_math_functions
  (cd build-eigen && ctest -R test_core_math_functions --output-on-failure)
  ```
  (`test_core_vectorization` and `test_core_geometry` fail with Eigen on `master` too.)
- The CUDA module needs a GPU / CUDA toolkit and is **not covered by CI**. The Vulkan module is covered
  through its headless tests (no window, swap chain or samples); it needs the Vulkan headers. glslang comes from `submodules/glslang`, is linked
  statically into `saiga_core` (the compiler in `saiga/core/rendering/GLSLCompiler.h`, which `saiga_vulkan` wraps; also
  without the vulkan module with `SAIGA_WITH_GLSLANG=ON`) and needs CMake >= 3.22.1 (the module is skipped with a
  warning below that). The Vulkan Memory
  Allocator (header only) comes from `submodules/VulkanMemoryAllocator`; no saiga header includes it (the handles are forward declared). The OpenGL module is covered, but only through its
  headless tests (an EGL context or the headless OffscreenWindow with ImGui; no window system or samples). For a CUDA build leave `SAIGA_MODULE_CUDA=ON` and pin the archs with
  `-DSAIGA_CUDA_ARCH="86;89"` (dotless, e.g. `75;80;86;89+PTX`), otherwise the installed GPU is
  autodetected.
- The first build also compiles the submodules (their tests are off) and takes a while; later builds
  are incremental.

### Build options (CMake)

| Option | Default | Effect |
|--------|---------|--------|
| `SAIGA_MODULE_CORE` / `_VISION` / `_CUDA` / `_OPENGL` / `_VULKAN` / `_ENGINE` | ON | Build the module *if its dependencies are found* (silently skipped otherwise) |
| `SAIGA_BUILD_TESTS` | ON | Build the gtest executables + register them with ctest |
| `SAIGA_BUILD_SAMPLES` | ON | Build `samples/` |
| `SAIGA_BUILD_SHARED` | ON | Shared libraries (the export macros in `export.h` matter) |
| `SAIGA_ARCHNATIVE` | ON | `-march=native` (CI turns it OFF) |
| `SAIGA_ASSERTS` | ON | Enable `SAIGA_ASSERT` |
| `SAIGA_WARNINGS_AS_ERRORS` | OFF | Compiler and linker warnings in the saiga code (libraries, tests, samples; not the submodules) are errors (`-Werror` / `/WX`); all three CI jobs turn it ON, so a change must build without warnings on GCC, Clang and MSVC |
| `SAIGA_DEBUG_ASAN` / `_MSAN` / `_TSAN` | OFF | Sanitizers (TSAN excludes ASAN/MSAN) |
| `SAIGA_CUDA_ARCH` | "" | CUDA archs; empty = autodetect |
| `SAIGA_WITH_<LIB>` | mostly ON | Use an optional library if found (ASSIMP, LIBZIP, FFMPEG, FREETYPE, LIBTIFF, YAMLCPP, OPENAL, OPENMESH, G2O, CHOLMOD, ...) |
| `SAIGA_CONTENT_UBSAN` | OFF | Trapping UBSan (`-fsanitize=signed-integer-overflow,shift,integer-divide-by-zero,bounds,null,alignment,bool,enum,return,unreachable -fsanitize-trap=all`, no runtime) on the content generation sources (`src/saiga/engine/content/`) and `test_engine_content` (S23a); Clang and GCC (an error with MSVC); the Clang CI job turns it ON; undefined behaviour aborts the test (SIGILL) |
| `SAIGA_WITH_JOLT` | the value of `SAIGA_MODULE_ENGINE` | Download Jolt Physics (v5.7.0 plus the height-field fixes of commit 46d7ecd3ae) with FetchContent (`cmake/Dependencies_jolt.cmake`, not a submodule) and build the target `Jolt` (static, PIC, hidden symbols, `DOUBLE_PRECISION`, asserts with `SAIGA_ASSERTS`) and `sample_vulkan_jolt`. Required by the engine (S28: with the vulkan module and Jolt off the configure fails). Jolt and the physics sources need an x86-64-v3 CPU (AVX2; checked at load time). Jolt's own options can be set with `-D` (not below AVX2) |
| `SAIGA_WITH_TINY_EIGEN` / `_TINY_GLOG` | ON | Use the tiny replacements instead of Eigen / glog (disables vision + some tests) |

The configure prints `Module enabled: <Name>` and `Test enabled: <name>` lines — check them to see
what is actually built. With the CI options on a plain Ubuntu 24.04, that is **Core + Opengl + Vulkan + Engine** and
117 tests (incl. 10 compile-fail cases of the ECS field rules, `tests/compile_fail/`; a test binary whose tests all skip, e.g. the Vulkan tests without a driver, is reported by ctest as skipped). The Vision module and its tests need `-DSAIGA_WITH_TINY_EIGEN=OFF` (real Eigen); the Ceres-based vision tests (`test_vision_bundle_adjustment*`, `test_vision_pose_*`,
`test_vision_imu_decoupled_solver`) are only built when Ceres is installed.

## Tests

```shell
cd build && ctest --output-on-failure --parallel 4     # what CI runs
ctest -R test_core_ini --output-on-failure             # one test
./build/tests/test_core_ini --gtest_filter='Ini.*'    # the binary directly (binaries are in build/tests/)
```

- Each `tests/test_*.cpp/.cu` is its own executable, registered in `tests/CMakeLists.txt` with
  `saiga_test(<file> [extra libs])` (links `saiga_core` + gtest; vision tests pass `"saiga_vision"`,
  CUDA tests `"saiga_cuda"`, engine tests (`test_engine_<area>.cpp`) `"saiga_engine"` inside
  `if (MODULE_ENGINE)`; there are no game tests, the games are samples). Compile-time rules are tested with
  compile-fail cases (`tests/compile_fail/`, targets excluded from the build, built by ctest one at a time with
  `tests/compile_fail/expect_build_failure.cmake`: the build must fail and print the `static_assert` message). Build before running ctest (as CI does): on a stale build
  the first compile-fail case rebuilds the libraries while other tests run. **Tests are not globbed** — a new test file must be added there,
  inside the matching `MODULE_*` / dependency guard (e.g. the bundle-adjustment tests need
  `CERES_FOUND`).
- Test style: `using namespace Saiga;`, plain `TEST(Suite, Name)`, `EXPECT_*`/`ASSERT_*`; a
  regression test carries a short comment describing the bug it guards against.
- **Test speed**: a test binary should take about a second, at most a few (budget below). Every test executable links
  `tests/test_process_setup.cpp` (an object library in `tests/CMakeLists.txt`): no core dumps (a soft `RLIMIT_CORE` of
  1 byte; each `EXPECT_DEATH` child aborts, and its dump to systemd-coredump / apport took 0.1-0.3 s per death test;
  `SAIGA_TEST_CORE_DUMPS=1` keeps the shell's limit) and, in executables that link `saiga_vulkan`, the reuse of
  headless Vulkan devices (`Vulkan::setHeadlessDeviceReuse` in `VulkanDevice.h`: the instance and the logical device
  of a destroyed `HeadlessWindow` renderer or `createHeadlessVulkanDevice` device stay in a pool, everything on the device is created per renderer; an
  instance and a device cost 0.25 s per test on the NVIDIA driver; leaked objects are reported by the validation layer
  when the pool is released after the last test; `SAIGA_TEST_NEW_DEVICES=1` creates a device per renderer). On a
  reused device the pipeline objects are reused as well (`VulkanBase::reusePipelines`: a destroyed pipeline returns to
  a pool on the device, keyed by the content of its create info with the shaders by their SPIR-V; a RenderScene's ~25
  pipelines cost ~55 ms on lavapipe, its construction now ~15 ms). A pooled pipeline creates no shader module (the key
  needs only the SPIR-V hashes; `vkCreateShaderModule` validates the SPIR-V with the validation layer, ~0.4 ms per
  lighting shader), and RenderScene creates its lighting subsystems and draw pipelines on first use (a clay scene
  without an environment, lights or shadows creates none of them; S36 review round 2). The process also caches the
  SPIR-V of compiled shaders (keyed by the file contents incl. includes) and glslang's tables.
  Every test still gets its own RenderScene / EngineApp / World (no suite-wide renderer with a reset between tests:
  the pipeline pool makes a new scene cheap, and test independence stays structural). What is shared between tests is
  pure, deterministic data, opt-in per test:
  - `TerrainTestHooks::fillTestTerrain(hook, seed, ...)` caches the pyramid and tiles of a height hook per process.
  - Content: a `ContentCache` shared by several worlds (`WorldSetup::sharedContent`) generates their plans, chunks and
    terrain pyramids once (the cache keeps a space's pyramid per plan; `ContentCache::grid`). The content tests share
    one per version (`sharedTestCache` in `test_engine_content.cpp`), the content scenarios one for all their variants
    (as `runScenarios` does), `test_engine_terrain_render` one for its hook worlds, and `checkContentHashes(..., cache)`
    one for the committed file and the small hash-file test. Only tests that do not count generations, cache hits or
    in-flight jobs opt in (their assertions must not depend on what an earlier test generated).
  Rules for new tests:
  - No dependence on wall-clock time: whether a test passes must not depend on how fast the machine runs (the CI
    runners are loaded; such tests flaked and were removed). No assertions on measured durations, frame or step times;
    no tests of real-time deadlines, timeouts or time budgets (MCP tool timeouts and `answerMarginFraction`, scenario
    deadlines, the timeouts of `completeView` / `completeResidency`); no sleeps that make something happen. Background
    work is waited for by polling its condition (no fixed sleeps), with a generous bound (tens of seconds or more) that
    only ends a hang; where the code has a synchronous mode, the test uses it (`World::setStreamingSynchronous`, jobs
    run on the caller as in `StoredBaseConversion::complete`). A time constant that a test would wait out becomes a
    setting the test sets to zero (`ShaderModule::autoReloadInterval`). ImGui input that depends on ImGui's clock
    (whose headless frames advance by the real time) widens ImGui's limit for the test (`doubleClickAt` in
    `test_engine_app.cpp` raises `MouseDoubleClickTime`).
  - Rendering on lavapipe costs CPU (its vertex stage is single-threaded, sub-pixel triangles are expensive; a CDLOD
    terrain frame is ~100k triangles, 50 ms): small targets (the fixtures' 64 x 48 / 96 x 64), few frames
    (`RenderScene::statistics()` is the newest frame's: one frame after a change, not three; a terrain tile is
    GPU-resident from the frame its copy is recorded, so two frames after `renderUntilUploaded`), small scenes
    (instances, LOD 0 distances, grass radius, terrain tiles: `fillTestTerrain(..., range0)`) unless size is what is
    tested. A test that reads the terrain selection, vertex probes, streaming or loading state but no terrain pixels
    switches the terrain draws off (`PrototypeSettings::terrain` / `water`; the selection, the node data and the
    uploads run anyway: `NoTerrainDraws` in `test_vulkan_terrain.cpp`, `noTerrainDraws` in `test_engine_app.cpp`).
    Goldens keep their setup (§17.6). Record the reason for a reduction in the test's comment.
  - Death tests are cheap (fork, no dump); `GTEST_FLAG_SET(death_test_style, "threadsafe")` re-runs the binary up
    to the death test (incl. its Vulkan device): only where the forked child would deadlock.
  - Measure with `./build/tests/<binary> --gtest_print_time=1` (or the gtest XML of `GTEST_OUTPUT=xml:<dir>/`) on
    lavapipe; a new test case above 0.5 s needs a reason in its comment. Budget per binary, alone on lavapipe (24
    threads, a RelWithDebInfo build with Makefiles; all binaries: 207 s before the first pass, 89 s after it, now 54 s):
    `test_vulkan_world` 9.5 s (prototype scenes with terrain and trees; S36: their frames shade with the lighting's
    `shadeSurface` and per-vertex light terms, ~1.5x lavapipe's frame cost of S19a's shaders), `test_engine_app` 8.8 s
    (78 tests; measured 6.4-6.6 s alone after the removal of the wall-clock tests (the MCP deadline tests had waited
    ~3 s of real time); S24: the streaming app tests 0.6 s, an app whose complete
    point and arrival generate the residency of a terrain space; measured 8.1-8.3 s alone after S26, 6.9 s before S24; S19d: 8.8 s, +0.2 s for the inspector, camera and freeze tests, the sixth tab's render test at 2 frames per tab), `test_engine_terrain_render` 6 s (goldens at 512 x 512 in
    the S36 golden mode: cascades at 1024, the horizon map, ACES), `test_engine_content` 6.7 s (the test generator's
    pyramids and the committed hashes; S30a's v4 entry generates its 79 site chunks: +0.3 s), `test_vulkan_scene` 5.5 s, `test_vulkan_terrain` 5 s, the S36 lighting
    binaries `test_vulkan_shadows` 4 s (39 tests: cascade and horizon maps rendered per test), `test_engine_lighting_tools`
    4.7 s (34 tests: an EngineApp per test, the tab tests drive ImGui; measured 4.6-4.75 s after S36's UI rounds, the
    earlier 3.5 s line was stale), `test_engine_lighting_render` 3 s (goldens),
    `test_vulkan_lighting` 2.5 s (38 tests: the atmosphere and environment-map tests), S25's `test_engine_save_crash` 1 s
    (the crash enumeration: every operation of a commit in four image kinds), `test_engine_save_directory` 1 s and
    `test_engine_unload` 0.5 s (memory file system, flat worlds), S26's `test_engine_world_net` 1.5 s (a host and up
    to 8 clients per test over loopback; the join data of 50 edited 1 m chunks), S27a's `test_engine_far_content` 1.5 s
    (the test generator v3's 16 384 tree candidates per chunk, a level-4 node of 256 chunks for the tombstone test, the
    far block's nodes; one ContentCache per version, the full chunks of a check generated on a JobPool(3)),
    `test_vulkan_far_content` 0.5 s and `test_engine_far_benchmark` 0.3 s (the quick form), S27b's `test_engine_far_net`
    1 s (a host and a client over loopback on the far test setup with streaming; one ContentCache, the far bases built
    once), S27c's `test_vulkan_impostors` 1.6 s (14 tests: the bakes of the test meshes shared by the process, the
    impostor pipelines' first compiles, the shadow scenes with 1024 cascades) and `test_engine_far_render` 1.5 s (the
    golden far_forest 1.25 s: the far nodes within 2.5 km, the first frame's pipelines and bakes, one 512 x 512 frame of
    about 25 k impostors), S27d's `test_engine_retired_versions` 1 s (measured 0.35 s: six recorded chunks of the far
    test setup, one ContentCache per generator build, the counting tests on their own caches), S28a's physics binaries
    (no GPU; measured alone, RelWithDebInfo with asserts): `test_engine_physics` 0.5 s (0.1 s: flat worlds, the floor
    plane), `test_engine_physics_terrain` 1 s (0.28 s: 2 m hook worlds of 16 chunks, one 1 m world, a host and a client
    over loopback), `test_engine_physics_content` 1 s (0.27 s: the content test setup with one shared ContentCache),
    `test_engine_physics_scenarios` 1.5 s (0.39 s: 7 scenarios in 6 variants; S28b: 0.45 s with `vehicle_drives`),
    `test_engine_physics_benchmark` 0.5 s (0.19 s, the quick form), S28b's `test_engine_vehicle` 0.5 s (0.03 s: one car
    on a floor plane per test), S29a's `test_engine_character` 0.5 s (0.1 s: 29 tests on flat worlds with test statics,
    one 2 m hook world, two host + client pairs), `test_engine_character_scenarios` 1 s (0.63 s: 16 scenarios in 6
    variants, S29b's with a client's proxies and pushes), S29b's `test_engine_character_net` 0.5 s (0.06 s: 14 tests, a
    host and a client per test), `test_engine_host_step_benchmark` 0.3 s (0.13 s, the quick form), `test_engine_terrain_benchmark` 2 s (1.23 s: S28b's `ColliderPatches` 0.57 s, the
    600-edit schedule with and without colliders); the residency part PartColliders made the streaming binaries slower (measured before /
    after: `test_engine_streaming` 1.34 / 1.67 s, `test_engine_streaming_scenarios` 0.47 / 0.74 s,
    `test_engine_world_net` 0.99 / 1.08 s, `test_engine_scenarios` 1.19 / 1.37 s; within their budgets), S30a's
    `test_engine_pieces` 1.5 s (measured 0.1 s: flat worlds of 16 chunks, the v4 content world on one shared cache),
    `test_engine_piece_scenarios` 1.5 s (S30b: 0.2 s: 4 scenarios in 21 variants, incl. host + client),
    `test_engine_piece_render` 1.5 s (0.3 s on lavapipe: the 128 x 96 golden) and S30b's `test_engine_piece_net` 1 s
    (0.08 s: 11 tests, a host and a client per test on the flat piece setup or the v4 content world on one shared
    cache), every other binary <= 2 s. These
    are ceilings: a change that makes a binary slower than its budget makes it
    faster again or explains why. `ctest --parallel 4` on lavapipe: 14 s (before: 60 s, 30 s after the first pass); the
    10 compile-fail cases run one at a time (one build directory) and cost ~0.75 s each with Makefiles (most of it the
    dependency check; less with Ninja).
- Shared helpers: `tests/compare_numbers.h`, `tests/numeric_derivative.h` (numeric Jacobians for the
  vision derivative tests), `tests/opengl_test_context.h` (the `OpenGLTest` fixture),
  `tests/vulkan_test_context.h` (the `VulkanTest` fixture with a renderer, `VulkanDeviceTest` with only a device), `tests/render_scene_test_context.h` (`RenderSceneTest`: a
  `RenderScene` per test, also in the lighting binaries), `tests/golden_image.h` (`compareGolden`, golden images),
  `tests/mcp_test_helper.h` (`McpRequest`, the `Poller` that runs `McpServer::poll` in the background for
  `handleMessage` tests of MCP tools).
- **OpenGL tests** (`test_opengl_*`, built when OpenGL + EGL are found) need no window or X server: the
  `OpenGLTest` fixture creates a headless EGL context (`CreateEGLContext()`, from the first EGL device —
  e.g. the NVIDIA GPU — else Mesa) and **skips** every test if there is no EGL display. Derive the
  suite from `OpenGLTest` and use `TEST_F`; it fails a test that leaves a GL error behind. The core
  profile needs a bound VAO to draw. To run them on Mesa's software renderer as CI does:
  `__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json LIBGL_ALWAYS_SOFTWARE=1 ctest -R test_opengl`.
- **Window tests**: `test_opengl_window` and `test_vulkan_standalone_window` run a `StandaloneWindow` with the
  headless backend (ImGui drawn into the frame, clicks through ImGui's input queue, resizing). They create a window per
  test instead of using the `OpenGLTest` / `VulkanTest` fixtures; the OpenGL one checks for GL errors in `TearDown` as
  the fixture does. So do `test_opengl_glfw_window` and `test_vulkan_glfw_window`, which test the GLFW windows of the
  window system (and the swap chain): they need a display, skip without one and have the ctest label `display`, which CI
  runs in Xvfb (`xvfb-run`). ImGui shows a new window
  from its second frame on, and spreads a mouse move and a button change of one frame over two frames, so they send one
  input event per frame.
- **Vulkan tests** (`test_vulkan_*`) need no window system either: the `VulkanTest` fixture creates a
  `Vulkan::HeadlessWindow` with the forward renderer (no surface or swap chain, the frames are rendered into offscreen
  images; `RenderFrame()` returns one) and **skips** every test without a Vulkan 1.3 driver. Derive the suite from
  `VulkanTest` and use `TEST_F`. `test_vulkan_scene` (RenderScene's HDR frame and, S18, its scene content and culling
  against a CPU reference) and the world goldens create a
  `HeadlessWindow` with a `RenderScene` per test instead (`tests/render_scene_test_context.h`: `RenderSceneTest`, golden
  mode `forceFullUpdates` so frames compare; `goldenSceneParameters`, the goldens' lighting: golden mode, the
  cascades at 1024 and the horizon map at 256 texels). The validation layer is used if installed (`vulkan-validationlayers`); a validation
  error fails an assertion and aborts the test. The best device is used (e.g. the NVIDIA GPU); to run them on Mesa's
  software driver lavapipe as CI does: `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json ctest -R test_vulkan`.
- **Golden images** (`tests/golden_image.h`, `compareGolden`; PNGs in `data/tests/golden/`): a render test compares its
  image with a golden; the comparison (and the committed counts of the world goldens) gates only on lavapipe (device
  name `llvmpipe`), other devices print the metrics. A gating failure writes `golden_failed/<name>_actual.png` and
  `_diff.png` (the diff only when a readable golden of the same size exists) into the working directory (`build/tests/` under ctest; CI uploads them as the artifact `golden-failed-<job>`, e.g. `golden-failed-ubuntu`, and
  prints the metrics of every run in the step "Golden image metrics"). The committed goldens are rendered by a local
  lavapipe (Mesa with LLVM 21.1.8); CI's lavapipe (Mesa 25.2.8, LLVM 20.1.2) differs slightly and passes within the
  tolerance (run 43754502053: `world_forest` mean 0.14/255, 0.19% of the pixels > 16/255; a Mesa update on the CI
  runner may need the recipe below). Create or update goldens only on lavapipe, in a dedicated commit:
  `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json SAIGA_UPDATE_GOLDEN=1 ./build/tests/test_engine_terrain_render
  --gtest_filter='VulkanWorldGolden.*'` (the counts are not checked in this run; the goldens are written to the source tree, gray images as 8-bit grayscale
  PNGs); then copy the printed `trees per lod` counts into the `ExpectCounts` calls of `tests/test_engine_terrain_render.cpp`.
  The tone-map golden `hdr_tonemap` (S17) the same way with `./build/tests/test_vulkan_scene
  --gtest_filter='VulkanScene.AcesGolden'`, the imported-mesh golden `scene_flat_box` (S18) with
  `--gtest_filter='VulkanSceneContent.ImportedMeshGolden'`, the terraformed crater `terrain_edit_crater` (S22) with
  `./build/tests/test_engine_terrain_render --gtest_filter='TerrainRenderTest.EditCraterGolden'`, the generated content
  `generated_site` (S23b: the content test generator's site with tier-1 instances, static parts and a tombstone; its
  count delta and set check run on every device) with `--gtest_filter='TerrainRenderTest.GeneratedSite'`. These five
  clay goldens use clay's studio environment (S36), so the atmosphere, the clouds and the exposure do not move them
  (S36a2: they show the studio sun's cascade and horizon shadows; the tree counts are unchanged by shadows). The
  lighting goldens (S36a1c: `lighting_noon`, `lighting_sunset`, `lighting_night`, `lighting_clouds`; ACES, a fixed
  EV100, golden mode with the sun and moon shadows, `goldenSceneParameters`; S36b: `lighting_local_lights` and
  `lighting_enclosed_lights`, the local lights with the shadow atlas) with
  `./build/tests/test_engine_lighting_render --gtest_filter='LightingGolden.*'`. The impostor goldens (S27c:
  `impostor_kinds`, the test tree as the mesh | billboard | octahedral impostor; `far_forest`, the far test world's
  far nodes as impostors with their shadows; both ACES at a fixed EV100 in golden mode, the impostors baked in process)
  with `./build/tests/test_vulkan_impostors --gtest_filter='ImpostorGolden.*'` and
  `./build/tests/test_engine_far_render --gtest_filter='FarGolden.*'`. The piece golden (S30a: `pieces_wall`, clay,
  128 x 96: a wall of blocks and slabs with a removed block through a VulkanRenderSink) with
  `./build/tests/test_engine_piece_render --gtest_filter='PieceRenderTest.PiecesWallGolden'`.
  If CI fails after a Mesa update, take the actual images of the failed run (the artifact exists only for a run
  whose comparison failed; the actual images are saved like goldens):
  `gh run download <run-id> -n golden-failed-ubuntu -D /tmp/golden`, then
  `for f in /tmp/golden/*_actual.png; do cp "$f" data/tests/golden/$(basename "$f" _actual.png).png; done`, and copy
  the counts from the `trees per lod` lines of the step "Golden image metrics" into the `ExpectCounts` calls of
  `tests/test_engine_terrain_render.cpp`; then update the Mesa/LLVM versions named here and in `docs/engine_design.md` §17.6
  (the goldens now come from CI's lavapipe). See `docs/engine_design.md` §17.6.
- **Content hashes** (S23a, `docs/engine_design.md` §12.1): `ContentHash.CommittedHashesReproduce`
  (`test_engine_content`) regenerates the engine test generator's content (`tests/content_test_generator.h`, the setup
  of `tests/content_test_setup.h`) and compares it with `data/tests/engine/content_hashes.json` (plan hashes, chunk
  sections, a digest, the toolkit); every CI compiler must reproduce it (the Clang job with `SAIGA_CONTENT_UBSAN=ON`).
  A difference is a determinism bug, not a reason to update. Only for a new generator version (a new entry) or a
  deliberate format change: `SAIGA_UPDATE_CONTENT_HASHES=1 ./build/tests/test_engine_content
  --gtest_filter='ContentHash.*'` rewrites the file in the source tree and fails the run; commit it in a dedicated
  commit whose message gives the reason. An entry of a released version is never regenerated. Generator code (the
  files under `src/saiga/engine/content/gen/`, the interface headers, `tests/content_test_generator.h`, games'
  `content/` directories) is integer only: `ContentLint.*` refuses floating point, libm, `long`, `size_t`, unordered
  containers, sequential RNGs and the template header there.
  The games keep their own hash file (S23c): flight's `data/flight/content_hashes.json` (its `OverworldGenerator` of
  `samples/games/flight/content/`) is checked by the local game scenario `flight_content_hashes`
  (`./build/samples/games/game_flight --scenarios flight_content_hashes`; not run by CI). The same rule applies; the
  update (with `SAIGA_WRITE_PROJECT_DIR_TO_HEADER=ON`, it writes only the source tree's file) is
  `SAIGA_UPDATE_CONTENT_HASHES=1 ./build/samples/games/game_flight --scenarios flight_content_hashes`, again in a
  dedicated commit with the reason.
  S27a: an entry may carry a far block (the far hash and the far bases of a few nodes; the v3 entry of the engine file),
  checked by `FarHash.CommittedFarBlockReproduces` in `test_engine_far_content` and rewritten by the same variable with
  `./build/tests/test_engine_far_content --gtest_filter='FarHash.*'` (the same rules). The far disk cache
  (`WorldSetup::farCache`) is memory only in the tests; a development cache directory must be deleted after a change of
  an unreleased version's `candidate()` (its key holds the far hash and the plan hash, not the candidate code; flight's
  default `~/.cache/saiga/flight/far`). S27e: flight's v2 entry carries a far block too; `flight_content_hashes` checks
  both entries and the far block and rewrites both with the variable above.
  S30a: stamped pieces (a prefab's `"pieces"`) have their own section `pieces` per chunk, **outside** the chunk total
  (stored bases pin the total's formula), listed only for chunks with stamped pieces; the engine file's v4 entry (the
  test generator v4 with the site of `test_piece_wall`) covers it, v1-v3 are unchanged.
- **Benchmarks** (local, GPU and display; `docs/engine_design.md` §17.7). Baselines are measured in a separate release
  build without asserts (§17.10) and without `-march=native` (§17.7):
  ```shell
  cmake -S . -B build-bench -DCMAKE_BUILD_TYPE=Release -DSAIGA_ASSERTS=OFF -DSAIGA_ARCHNATIVE=OFF \
    -DSAIGA_WRITE_PROJECT_DIR_TO_HEADER=ON -DSAIGA_BUILD_TESTS=OFF -DSAIGA_BUILD_SAMPLES=ON
  # CMake >= 4: add -DCMAKE_POLICY_VERSION_MINIMUM=3.5; GCC 15: add -DASSIMP_WARNINGS_AS_ERRORS=OFF (see above)
  cmake --build build-bench --target game_world sample_vulkan_scene_benchmark --parallel
  (cd build-bench/samples/games && ./game_world --benchmark flyover)   # and --benchmark forest, --benchmark terraform
  (cd build-bench/samples/games && ./game_world --benchmark night)     # S36b: 400 lamps at 22:00, reported only
  (cd build-bench/samples/vulkan && ./sample_vulkan_scene_benchmark)     # culling benchmark (S18), headless
  # S24: the streaming benchmark (headless, no window; configure build-bench with -DSAIGA_BUILD_TESTS=ON for it):
  cmake --build build-bench --target test_engine_streaming_benchmark --parallel
  SAIGA_STREAMING_BENCHMARK=full ./build-bench/tests/test_engine_streaming_benchmark      # full-off: without streaming
  # S28a: the physics benchmark (terrain collider builds and patches, static vs mutable cells, 1000 boxes; S29a: the
  # character mover with 10, 100 and 1000 characters, CharacterStep; S29b: a client with 100 and 1000 moving proxies,
  # ProxyStep), reported only:
  cmake --build build-bench --target test_engine_physics_benchmark --parallel
  SAIGA_PHYSICS_BENCHMARK=full ./build-bench/tests/test_engine_physics_benchmark
  # S29a: host_step (8 player characters in 4 islands, 50 edited chunks, 30 containers, 20 NPCs; headless, writes
  # benchmark_host_step.json to the working directory; 0 streaming stalls is the acceptance):
  cmake --build build-bench --target test_engine_host_step_benchmark --parallel
  SAIGA_HOST_STEP_BENCHMARK=full ./build-bench/tests/test_engine_host_step_benchmark
  # S27a: the far content benchmark (bands, node builds, the far lag of a 30 km path), reported only:
  cmake --build build-bench --target test_engine_far_benchmark --parallel
  SAIGA_FAR_BENCHMARK=full ./build-bench/tests/test_engine_far_benchmark
  # S27e: the flight crossing (32 km at 200 m/s; also --headless; the far cache cold: a fresh temporary directory;
  # warm: --far-cache <dir> filled by an earlier run), committed as the baseline `crossing`; exit code 1 only on
  # streaming stalls in the measured frames or an unfinished run (the frame times are reported):
  # S27f: the crossing at noon (the default) and at 16:00 (--time-of-day 16: a low sun, the baseline `crossing_16`)
  cmake --build build-bench --target game_flight --parallel
  (cd build-bench/samples/games && ./game_flight --headless --benchmark crossing)
  (cd build-bench/samples/games && ./game_flight --headless --benchmark crossing --time-of-day 16)
  # S25: the save benchmark (memory file system; freeze, unload / reload, save(), open), reported only:
  cmake --build build-bench --target test_engine_save_benchmark --parallel
  SAIGA_SAVE_BENCHMARK=full ./build-bench/tests/test_engine_save_benchmark
  # S26b: the ECS benchmark (Registry operations as warm medians at 10^5 and 10^6 entities, in creation order and
  # shuffled; World::step at 10^6), reported only; pin it to one core:
  cmake --build build-bench --target test_engine_ecs_benchmark --parallel
  SAIGA_ECS_BENCHMARK=full taskset -c 2 ./build-bench/tests/test_engine_ecs_benchmark
  ```
  It flies a fixed path at 1920 x 1080 (validation, vsync, ImGui, defragmentation and MCP off; `SAIGA_SCREENSHOT` is
  ignored) and writes
  `benchmark_<name>.json` to the working directory (here `build-bench/samples/games/`); the exit code is non-zero if it
  did not finish, could not write the result, or the rendered size changed or a frame stalled (e.g. a minimized window)
  during the measured frames. The JSON
  records the build (`build: {type, asserts, archnative}`: the CMake configuration, `SAIGA_ASSERTS` and whether
  `-march=native` was really used) and the rendered size. Compare with the baseline of the GPU in
  `data/tests/benchmarks.json` (run each benchmark twice: the frame interval `cpu_ms` median varies below 1% between
  runs, the GPU pass medians about 1%, passes below 0.1 ms up to 5%); a regression of more than 5% must be explained
  (R-TEST-2), and a new baseline is committed when a change is accepted. Since S19a the `gpu_ms` keys (S03's names) come
  from RenderScene's sections: `trees` = `scene.instances`, `upload + cull` = `transfer` + `cull`, `terrain + water` =
  `depth.terrain` + `scene.terrain`, `grass`, `sky`; `cpu_work_ms` is the app's recording and submit (not comparable
  with the S03 value). Since S20 the benchmark world is `game_world`'s 32 km space at 1 m (the trees in the 8 km area
  at its centre, `kPrototypeAreaOrigin`; until S36 in its corner `[0, 8192]^2`: older baselines are not comparable);
  the terrain is completed in every frame (`completeView`), its time is excluded from the frame interval and reported
  as `terrain_stream_ms` with a `terrain` block; `--base-spacing 2` runs the same benchmark on a 2 m template (to
  separate code changes from the 1 m content). `terraform` (S22) edits the terrain once per frame from a static camera
  (one step per frame, no per-frame `completeView`; the game's `TerraformBenchmark`; S28b: four kinematic marker bodies
  give the corners colliders, patched inside `terrain_edit_ms`: `collider_patches`, `collider_rebuilds` asserted 0,
  `collider_patch_samples`; its headless acceptance is `TerrainEditBenchmark.ColliderPatches`) and adds the terraform keys
  (`terrain_edit_ms`, `terrain_visual_ms`, `edit_bytes_per_second`, ...; it fails on a broken assertion, e.g. a hook read
  or a tile send in the measured frames); `tests/test_engine_terrain_benchmark.cpp` is its headless, non-gating
  counterpart. The culling benchmark (S18) renders the
  prototype's 200k trees as flat instances through RenderScene over the flyover path (headless, 1920 x 1080) and writes
  `benchmark_scene_cull.json` (the `cull` section and the instance draw time; not in `benchmarks.json`).

## Game Engine

The game engine (`src/saiga/engine/`, from stage S04; the world renderer in `src/saiga/vulkan/scene/` and `src/saiga/vulkan/world/` and the games built on it) is
designed in `docs/engine_design.md`. Read its Section 1 (Rules) before changing engine or game code.

Tech demo games (§18.4): `game_flight`, `game_platformer`, `game_racing` in `samples/games/` (with samples ON), on
`EngineApp` (the engine app's command line, no `config.ini`). `--demo` plays by itself (autopilot, demo runner, AI
driver) and simulates a few seconds before the first frame, so `SAIGA_SCREENSHOT=<file.png>` shows the action:
`SAIGA_SCREENSHOT=/tmp/racing.png ./build/samples/games/game_racing --demo`. S28b: the racing car drives on Jolt's
vehicle constraint (`Collider` + `RigidBody` + the engine's `WheeledVehicle` from `data/racing/vehicle_parameters.json`,
`VehicleParameters` v2; the track is the setup static `racing/track` built from `Track::surfaceMesh`, the mesh it
draws). S29a: the platformer's hero is a character of the engine (`CharacterBody` on Jolt's `CharacterVirtual`, a
capsule; the level boxes and ramps are setup statics per space, the outdoor space has no floor plane; a staircase and
a ramp beside the start; co-op heroes block and push each other; `CharacterMotion` v2, `CharacterParameters` v2 with
`stepHeight`). S29b: three crates on the start island; with `--coop --demo` the client's hero pushes the first one
through `PushImpulse` before it runs the level (`--crates`: pre-simulated to the push, so
`SAIGA_SCREENSHOT=/tmp/crate.png ./build/samples/games/game_platformer --coop --demo --crates --headless --screenshot-frame
3` shows it at any frame rate). Their scenarios run with
`./build/samples/games/game_<name> --scenarios` (headless, exit code 0 if all pass; also in the host + client
variants); they have no tests in `tests/` (the saiga tests test the engine). `--coop [delay]` (any engine game, S16b)
runs co-op in one process: a hidden host world and the rendered client world over loopback (default delay 2 steps), the
client's plane, car or character next to the host's demo one, the MCP tools on the client world:
`SAIGA_SCREENSHOT=/tmp/racing_coop.png ./build/samples/games/game_racing --coop --demo`. `--save <dir>` (any engine game,
S25; not with `--scenarios` or `--benchmark`) keeps the world in a save directory: opened after the game's start (an
existing one is loaded), committed every 300 s of world time, at the `quit` tool and at the window's close
(`./build/samples/games/game_world --headless --save /tmp/my_world`; `save_status` / `commit_save` over MCP). In
`game_flight` (the only streaming game) entities beyond the kept distance of every player unload into their chunk's
stored groups and reload when the chunk is ready again. The platformer's `--cellar`
(S21) runs its demo through the enclosed cellar (the screenshot shows the cellar, solo and with `--coop`):
`SAIGA_SCREENSHOT=/tmp/cellar.png ./build/samples/games/game_platformer --demo --cellar`. Impostors (S27c): a mesh
with `MeshLods::impostor` reads `<data directory>/impostors/<name with '/' as '_', '_' as '-_', '-' as '--'>.<kind>.impostor`; a missing or stale
file (another source hash: a changed mesh builder bumps `MeshLods::assetVersion`) is baked at run time and logged
once, and `--benchmark` refuses it; `--bake-impostors [dir]` (any engine game, headless) writes the files of every such
mesh and exits; the app tool `set_far_render` (the GPU far rules, `impostor_debug`: a tint per impostor frame) and the
Engine tab's Far content section show the impostors. S27e: flight draws forests, rocks and ruins to the horizon (far
content with its committed impostors; after a change of a flight mesh or its impostor options re-bake with
`./build/samples/games/game_flight --bake-impostors` and `--impostors billboard --bake-impostors`, in a dedicated
commit); `--impostors octahedral|billboard|off` compares the impostor kinds (off: the meshes' last LOD to 30 km),
`--far-cache <dir>` sets the far disk cache (default `~/.cache/saiga/flight/far`; `--scenarios` and screenshot runs keep
it in memory), `--benchmark crossing` (also `--headless`) flies across the world:
`SAIGA_SCREENSHOT=/tmp/flight_far.png ./build/samples/games/game_flight --demo --headless --time-of-day 12`. Stages that change the
renderer, physics, animation or camera keep the demos working, run their scenarios and show their feature in them.
The demos enable the environment (S36a1c, `samples/games/common/Environment.*`: `data/<game>/environment.json` if it
exists) and render **ACES by default** (`--tonemap identity`: the clay view with the studio light); flight's `--demo`
day passes in 10 minutes from 6:00, `game_world` is at 10:00 frozen. Every engine game takes `--time-of-day h` and
`--day-length s` (S36: the world's `WorldTime`, an error for a game without `EnvironmentSetup::enabled`), e.g.
`SAIGA_SCREENSHOT=/tmp/flight_sunset.png ./build/samples/games/game_flight --demo --time-of-day 19`, and `--exposure x`
(a multiplier on top of the EV100); `--world-threads N` (S26c) runs the game world's declared systems on the parallel schedule
(default 1: the serial loop); `SAIGA_DEBUG_TAB=5` opens the debug UI's Lighting tab (F1 Game, F2 Performance, F3 Engine, F4 Console,
F5 Lighting, F6 Entities; game tabs F7-F10). S36a2: the sun and moon cast shadows (cascades to `lighting.shadowDistance`, flight 2500
m in `data/flight/environment.json`; the far terrain horizon map) in every engine game; the environment file's `lighting`
key takes every `LightingParameters` field (e.g. `"sunShadows": false`), the Lighting tab's Cascades and Far terrain
shadows sections and `set_lighting` change them at run time. S36b: local point and spot lights (`LightSource` entities,
scene lights; clustered, the most important shadowed ones in the cached shadow atlas): `game_world --lamps N` (default
400 lamps in front of the start camera; on while the sun is below 4 degrees: `--time-of-day 22` shows them),
`--benchmark night`; the flight demo's navigation and landing lights below 5 degrees sun elevation
(`SAIGA_SCREENSHOT=/tmp/flight_night.png ./build/samples/games/game_flight --demo --time-of-day 23`). S30a: placed
pieces (tier 1p): `game_world --fort` places a fort of walls, pillars and torches in front of the start camera
(`SAIGA_SCREENSHOT=/tmp/fort_noon.png ./build/samples/games/game_world --headless --fort --time-of-day 12`, at night the
torches: `--time-of-day 22`); S30b: with `--coop` the fort is placed in the hidden host world and replicates to the
rendered client (`SAIGA_SCREENSHOT=/tmp/fort_coop.png ./build/samples/games/game_world --headless --coop --fort
--time-of-day 22`).

## Code Conventions

- Formatting: `.clang-format` (Google base): 4-space indent, **Allman braces**, 120-column limit,
  left-aligned pointers (`int* x`), aligned consecutive assignments, `#  ` indented preprocessor
  directives. Include groups in order: `"saiga/..."`, `"internal/..."`, other `"..."`, `<...>`.
  Run `clang-format -i <file>` on the files you change (only those).
- Every source file starts with the MIT header block:
  ```cpp
  /**
   * Copyright (c) 2021 Darius Rückert
   * Licensed under the MIT License.
   * See LICENSE file for more information.
   */
  ```
- `#pragma once` in headers; everything in `namespace Saiga { ... }  // namespace Saiga`.
- Includes use the full path from `src/`: `#include "saiga/core/util/ini/ini.h"`.
- Exported (non-template, non-inline) symbols need the module's export macro from
  `src/saiga/export.h` — `SAIGA_CORE_API`, `SAIGA_VISION_API`, `SAIGA_CUDA_API`, `SAIGA_OPENGL_API`,
  `SAIGA_VULKAN_API` — or the Windows (DLL) build fails to link.
- Error checks: `SAIGA_ASSERT(cond)` / `SAIGA_ASSERT(cond, "msg")` (`saiga/core/util/assert.h`) —
  the norm across the library (glog `CHECK*` is used only in a few places). The message is only evaluated on failure
  and printed to stderr, so death tests can match it (`EXPECT_DEATH(stmt, "already has Health")`, inside
  `#ifdef SAIGA_ASSERTS`).
- Keep the code portable and free of warnings: it must build with GCC, Clang and MSVC (Linux and Windows); CI builds
  with `SAIGA_WARNINGS_AS_ERRORS=ON`. The MSVC CI job covers Core, Vulkan and Engine only (OpenGL, Vision and the
  samples are not built there).
  MSVC compiles the saiga targets at warning level 3 (`SAIGA_WARNING_CXX_FLAGS`), where the CRT deprecations (C4996)
  are warnings: use `Saiga::GetEnvIfSet` (`saiga/core/util/env.h`) instead of `std::getenv`, and the `_s` or `_r`
  variants of `localtime`/`gmtime`.

## Gotchas

- Module sources are **globbed** by the module's `CMakeLists.txt` files (per directory): after adding or removing a
  `.cpp`/`.cu` file, re-run the CMake configure.
- Jolt headers may be included only in `src/saiga/engine/physics/*.cpp` and `physics/internal/` (the lint
  `PhysicsLint.JoltOnlyInPhysics`); include `physics/internal/JoltIncludes.h` (Jolt.h first, the precision checks).
  Engine code outside `physics/` is compiled without AVX2 and FMA contraction (exact content conversions).
- The `saiga-world` MCP server of `.mcp.json` is only reachable while `game_world` runs (it fails to connect
  otherwise; that is expected).
- A missing optional dependency silently disables a module, a feature or a test rather than failing
  the configure — a change can "build" while its code was never compiled. Check the
  `Module enabled` / `Test enabled` lines.
- Generated headers live in `build/include/saiga/` (`saiga_buildconfig.h`, `saiga_modules.h`) — do not
  edit them; change the `src/saiga/*.h.in` templates.
- Do not modify the git submodules under `submodules/` (third-party code pinned by commit). The exceptions are
  `submodules/tiny-eigen` and `submodules/tiny-glog`: they are regular files of this repository and are edited here
  (tests: `tests/test_core_tiny_eigen.cpp`). They keep their own formatting: do not clang-format them as a whole; new
  lines follow the house style.
- `build*/` and `cmake-build-*/` are git-ignored; build in-tree in `build/`.

## Verification

```shell
cmake -S . -B build <CI options above> && cmake --build build --parallel   # must compile
cd build && ctest --output-on-failure --parallel 4                         # all tests must pass
```

Changes to RenderScene, culling, terrain or streaming are performance relevant (R-TEST-2): run the benchmarks of the
recipe above before and after (`game_world --benchmark flyover|forest` and `sample_vulkan_scene_benchmark`; terrain
edits also `--benchmark terraform`).

For changes in the CUDA module, which CI does not build, also build that module locally (with a GPU) and say so
if it could not be built. CI covers the OpenGL and Vulkan modules only through the headless
`test_opengl_*` and `test_vulkan_*` tests; for rendering changes also run a sample on a GPU (Vulkan: `samples/vulkan`, they use GLFW). The Vulkan samples save a
screenshot of frame 60 and exit when the environment variable `SAIGA_SCREENSHOT=<file.png>` is set, which allows checking
the output without looking at the window (F12 saves `screenshot.png` interactively).

## Pull Requests

PRs are squash merged (one commit on `master` per PR; `gh pr merge <n> --squash`). For stacked PRs: after the lower PR
is squash merged, rebase the next branch onto `master` without the merged commits
(`git rebase --onto origin/master <last commit of the merged branch> <next branch>`), force-push it and retarget its PR
to `master`.
