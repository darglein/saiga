# Saiga Engine Design

Status: living design document; changes follow R-DOC-2. This document is the single reference for the game engine built
on saiga: rules, architecture, object model, ECS, simulation, rendering, terrain, physics, streaming, multiplayer,
persistence, tooling and verification. It is written for humans and coding agents.

## 0. How to use this document

- **Read Section 1 (Rules) before changing engine or game code.** The rules are self-contained; the other sections
  explain the design behind them.
- **Status markers.** APIs, tools and files are marked **[exists]** (implemented) or **[planned: Sxx]** (designed, to be
  implemented in stage Sxx, §22; "Sxx, extended in Syy" when two stages contribute). Code blocks are design sketches
  unless marked [exists]. A section heading marked [planned: Sxx] applies to its whole content unless an item says
  otherwise. §3 lists the current state and is updated with every stage.
- **The document and the code change together.** A change that deviates from this document updates it in the same
  change and says why. References use `§n.m`.
- **Existing saiga code is a starting point, not a constraint.** Classes such as `MainLoop`, `StandaloneWindow`,
  `VulkanForwardRenderer`, the window classes and the world prototype may be rewritten, replaced or removed when the
  engine needs it. Conditions: the other modules (core, OpenGL, vision, CUDA) and their tests keep working; existing
  samples and tests that depend on changed classes are updated in the same change (or removed if obsolete).
- All conventions of `AGENTS.md` apply (MIT header, `.clang-format`, `SAIGA_ASSERT`, `#pragma once`, includes from
  `src/`, export macros, GCC/Clang/MSVC portability, explicit test registration).

## 1. Rules

Each rule has a stable ID and the stage from which it applies. Rules are checked in review and, where noted,
automatically.

**Principle and documentation**

- **R-MECH-1** (now) The engine provides mechanisms; games decide policies. The engine does not decide game-level
  questions (which terrain kinds a game uses, what happens far from players, how fast time passes, how buildings
  behave). If engine code needs such a decision, it becomes a parameter, a hook or an optional module that the game
  configures (§2.3).
- **R-DOC-1** (now) Before using an API from this document, grep for it (`src/saiga/engine/` exists from S04). If it
  does not exist, it is planned: implement it as specified in its section, or stop and report. Never invent a
  signature that differs from this document.
- **R-DOC-2** (now) A design change updates this document in the same change.

**Math and precision**

- **R-MATH-1** (from S07) Simulation state is double. Components store `double`, `Vec2/3/4`, `Quat`, `Mat3/4`, integers,
  `bool`, enums, `Entity`, `PersistentId`, `ChunkId`, strings, never `float`, `vec*`, `quat`, `mat*`. Exception:
  components whose name starts with `Render` (render-only data) and that declare `static constexpr bool allowFloat =
  true` (both checked at compile time by `registerComponent`). Float exists only in the render path (extract, §10.3) and
  in render data relative to a chunk or region origin (§9.1). Simulation time and `dt` are `double`.
- **R-MATH-2** (from S05) Engine and game code compile with tiny-eigen (`SAIGA_WITH_TINY_EIGEN=ON`, the default and the
  CI configuration). Use the API subset of §7.10 and saiga's helpers in `core/math/EigenGLMInterface.h`; missing
  functions are added to tiny-eigen (part of this repository, tested in `tests/test_core_tiny_eigen.cpp`) and, where
  needed, as double overloads to the helpers (tested in `tests/test_core_math_functions.cpp`: run with tiny-eigen in
  CI; with Eigen built and run locally with the "Eigen backend check" of AGENTS.md; tiny-eigen accepts more than
  Eigen, so only that check proves Eigen compatibility). Every
  `Vec*`/`Quat`/`Mat*` field has an initializer (`= Vec3::Zero()`, `= Quat::Identity()`): default constructors leave
  them uninitialized.

**State**

- **R-STATE-1** (from S10) All game state lives in components. A `GameObject` subclass has no constructor parameters
  and may only have (a) members set in `configure()` and never changed afterwards and (b) one member named `cache`
  that `onLoad()` and `onReplicatedSpawn()` rebuild. Per-instance spawn parameters are initial components of `spawn`
  (§7.6). Checked automatically by the save/load variant of every scenario (§17.4): a game object whose state lives in
  members loses it on load and fails the scenario's checks.
- **R-STATE-2** (from S07) Entities refer to each other by `Entity` and check `world.alive(e)`; references that must
  survive chunk unloading or saving across sessions use `PersistentId` (§9.6). No pointers or references to components
  or game objects are kept across a structural change or across steps.
- **R-STATE-3** (from S08) `Transform` is written only through its setters (fields are private).

**Registration and structure**

- **R-REG-1** (from S07) Components, events, systems, game object classes, scenarios, data file types, network messages
  and MCP tools are registered in explicit lists, one list per kind and module (§18.2). Components, events and classes
  have IDs from an explicit enum per module (§7.2). No registration by static initializers or macros.
- **R-REG-2** (from S07) No string lookups of components, systems or classes in C++ code. Strings only at the data,
  save, network and MCP boundaries, through the registries.
- **R-FILE-1** (from S04) One class or one system per file. Exceptions: `Events.h` (all event structs of a module),
  `<area>/Systems.h` (system declarations of an area), `<Module>Ids.h` (the ID enums) and headers of small related value
  types (e.g. `Collision.h`). Each file starts with a comment: what it does and, for systems, which components it reads
  and writes.
- **R-OO-1** (from S10) At most three inheritance levels below `GameObject`; `override` on every override; leaf
  classes `final`. Capabilities shared across the hierarchy (burnable, lootable) are components.

**Systems and concurrency**

- **R-SYS-1** (from S08) A system is a free function `void <name>System(World& world, double dt)` registered with its
  phase, its order inside the phase and `RunOn` (§8.2). S26c: optionally with a `SystemAccess` (the types of its views,
  its other reads and writes, the World resources it uses): a declared system may run concurrently with the other
  declared systems of its level; without one it is exclusive (alone, everything allowed). Any system that runs
  `GameObject` code, creates or spawns entities, or uses World services that are not resources stays exclusive.
- **R-SYS-2** (from S08) Structural changes during a step (spawn, destroy, add, remove), from systems and from
  `GameObject` code, are commands (§7.6). Events only for broadcasts (§7.7).
- **R-PAR-1** (from S06) Parallelism only through `parallelEach` inside a system, engine-internal per-frame jobs on the
  frame `JobPool` (`JobPool::parallelFor`: pose evaluation, extract; they write no components), Jolt's pool (S28a: its
  own `JobSystemThreadPool` sized by the world's worker count, §8.5), the streaming pool
  (generation, meshing, IO), the network thread and the audio thread (S47). No OpenMP, no raw threads in engine or game
  code. A `parallelEach` body writes only components of its own entity, reads components of other entities only if the
  view does not write that component type, and makes no structural changes, commands, events or RNG calls (asserted with
  `SAIGA_ASSERTS`); no reductions (do them in a serial pass). S26c: and the declared systems of a level, which run
  concurrently on the frame `JobPool` (§8.2: levels monotone in registration order, routed calls replayed after the
  level in registration order, so the result equals the serial order). A declared system's access is validated in
  builds with asserts, also with 1 thread; the exclusive-only APIs stop the program inside a declared system in every
  build. Inside a level that runs concurrently (workers, the flag on, two or more systems) a system's own `parallelEach`
  is nested and runs serially on its thread (a level run serially leaves it the whole pool):
  a system whose main work is a large `parallelEach` stays exclusive, so it keeps the whole pool.
- **R-DET-1** (from S08) Simulation code uses `world.random()` (§8.6) and the step `dt`. Never wall-clock time, never
  `rand()`. A scenario in `ScenarioWorld` gives the same result on every run (§8.6); the live game is not required to be
  reproducible.
- **R-CONTENT-1** (from S23a) Content generators (world plan, terrain heights, placement, prefab stamping, collider
  shapes) compute in integer and fixed-point arithmetic. The content hash is computed over this integer output. The
  conversion to float/double uses only exact operations and integer lookup tables (e.g. sin/cos tables indexed by
  fixed-point angles), never libm functions, so every machine and compiler produces identical chunks (§12.1). This
  includes re-snapping tier-1 instances after terrain edits (the terrain surface rule of §12.2 on the edited tile), so
  host and clients agree on their colliders. Generators and stamping read only their code, the world plan and versioned
  prefabs (§15.3), never tunable data files (§14).

**Networking**

- **R-NET-1** (from S16) Every gameplay feature also passes its scenarios in the host + client variant (§17.3), unless
  it is registered as local-only.
- **R-NET-2** (from S16, convention, checked in review and by the host + client variant) Client-side code writes only
  (a) components registered `Replicate::Never`, (b) components of client-local entities, (c)
  `Replicate::OwnerAuthoritative` components of entities owned by this peer. On the host, systems do not write
  `OwnerAuthoritative` components of client-owned entities (except the engine's pose receiver in phase 5, §13.3).
  Systems that write such components iterate `world.ownedBy<...>(world.localPeer())`. Entities without `NetOwner` count
  as owned by the host (peer 0) (§13.3). The two engine exceptions on the host (S16): `World::ownerTeleport` (it applies
  the pose with `teleport()` and sends the `OwnerCommand`) and `ownerPoseSystem` (phase 5, the owners' received
  states); the host + client variant's write detector reports every other write to a component of a remote authority
  (§17.3).

**Verification**

- **R-TEST-1** (from S12 for engine scenarios, S13b for game scenarios, now for the rest) The saiga tests (`tests/`) test
  the engine, not the games (samples). Every engine gameplay mechanism has an engine scenario with test-only game
  objects (§17.2), every game feature a game scenario (`--scenarios`, run locally); every engine feature a unit test;
  every render feature a headless Vulkan test, and a golden image if it changes the image (§17.6; golden images start
  with S02, the S01 prototype tests check pixel relations only).
- **R-TEST-2** (from S03) Changes under `engine/ecs/`, `engine/sync/`, `engine/net/`, `RenderScene`, culling, terrain,
  streaming or physics are performance relevant: run the relevant benchmarks before and after and report the numbers
  (ECS: `tests/test_engine_ecs_benchmark.cpp`; rendering, terrain, streaming: `--benchmark`, §17.7); they must stay
  within the budgets of §17.10.

**MCP, data, saves**

- **R-MCP-1** (from S14) Tools are registered before `McpServer::start`. Engine tools have generic names, game tools
  are prefixed `game_`. Each description states what the tool reads and changes. Each tool has a `handleMessage` test.
- **R-DATA-1** (from S11) Data files (JSON): missing keys keep the struct defaults, unknown keys and malformed values
  are fatal load errors in every build (`SAIGA_EXIT_ERROR` in the `World` constructor, not only with `SAIGA_ASSERTS`;
  tested with death tests) naming file and key. An unknown entry name at run time is a `DataError` (fatal unless a load
  or the world API reports it).
- **R-SAVE-1** (from S11) A change of a component's fields that existing saves contain (rename, type change, meaning
  change) increments the component's version and adds a migration (§15.2). Adding a field with a default needs no
  migration.

## 2. Goals, non-goals and principle

### 2.1 Goals

- Open-world low-poly games: tens of km, massive view distance, millions of vegetation instances, thousands of
  interactive objects, player-built bases.
- **Co-op multiplayer**: 2-8 players, one player hosts. Cheating is not a concern; clients are trusted (§13).
- Worlds that live for months, across game updates (§15).
- Desktop GPUs as the target (§17.10).
- High performance where the cost is: rendering, culling, streaming, physics and replication on flat arrays and the GPU.
- Readable game logic with object-oriented game objects (`class Npc : public Character`).
- Developed mostly by coding agents: features are local, explicit, compile-checked and verifiable without a human.
- Portable C++17, Vulkan 1.3 core, as the rest of saiga.

### 2.2 Non-goals

Cheat protection and server authority over player movement; competitive or large-scale multiplayer (dedicated servers,
MMO); modding; a visual editor (authored content comes as prefab data files, §14); a scripting language (§20); huge
agent simulations (RTS, city builders) as the main target.

### 2.3 Mechanism, not policy

The engine serves several games of the same genre. It offers capabilities; each game configures and combines them
(R-MECH-1). Examples:

| Capability (engine) | Game decides |
|---|---|
| Height-map terrain with runtime edits; separate spaces (caves, dungeons, interiors) entered through a loading screen (§12.4) | what can be dug, which spaces exist and how they connect |
| Placed pieces with per-piece state and support queries (§6, §12.5) | building rules, stability, materials |
| Simulation radius, per-entity `alwaysSimulate` (while the chunk is resident), catch-up hook on chunk reload (§9.6, §12.3) | what happens far from players |
| Time of day and weather as replicated state, lighting that supports any time (§10.7) | day length, weather patterns |
| Generation pipeline: world plan -> chunk generation -> prefab stamps (§12.1) | the generators and prefabs |
| Two material models (flat colors, smooth textured), exposure and tone map, the lighting with time of day, shadows and local lights, the 2D cloud layer (§10.5-§10.11) | the look, which effects are on |

## 3. Current state

| Part | Where | Status |
|---|---|---|
| Forward renderer with MSAA, reversed-Z, infinite far plane; since S17 only for the other samples and the fixtures of `tests/vulkan_test_context.h` (S19a: the world tests moved to `RenderScene`); the shared frame code (command buffers and submit, ImGui frame, screenshots, `selectSampleCount`, GPU sections by name) is in `VulkanRenderer` | `src/saiga/vulkan/VulkanForwardRenderer.*`, `src/saiga/vulkan/Renderer.*` | [exists] |
| `RenderScene` HDR frame (S17): fp16 scene pass with MSAA and reversed-Z D32, clay mode (identity tone map, hardware average resolve) or ACES (tone-map weighted resolve), pre-exposure, post and ImGui in one pass, `--tonemap` / `--exposure` (§10.1, §10.5) | `src/saiga/vulkan/scene/`, `shader/vulkan/scene/`, `tests/test_vulkan_scene.cpp` | [exists] |
| `RenderScene` scene content (S18): materials, meshes and the palette by explicit IDs (`MeshPool`: vertex and index buffers sub-allocated in element units with VMA virtual blocks (`SubAllocatedBuffer`, growth with a GPU copy), the mesh record table, the material buffer), static instance sets per region and dynamic instances with GPU interpolation (`InstanceBuffer`), the offset table (double camera, float hi + lo), GPU culling (count, scan and write passes, buckets per pipeline class, mesh and LOD) with indexed indirect draws and the flat-color shading (`SceneCulling`), statistics, the `cull` GPU section, glTF mesh import (`MeshImport`), `chunkOrigin`/`regionOrigin` (§10.1, §10.2, §10.8, §14); the culling benchmark | `src/saiga/vulkan/scene/`, `shader/vulkan/scene/`, `src/saiga/core/math/ChunkId.h`, `tests/test_vulkan_scene.cpp`, `data/tests/scene/`, `samples/vulkan/sample_vulkan_scene_benchmark.cpp` | [exists] |
| `RenderScene` prototype passes (S19a): the trees as S18 instance sets of the `PrototypeFoliage` pipeline class (`prototype_foliage.vert/.frag`, the shading include `prototype_shading.glsl` shared with the grass), the lighting block of the instance draws, `setTime` (wind phases, no wall clock), `setMeshLodDistances`, `reserveIds` / `kGameReservedIds`, the opaque depth pre-pass (off for the prototype) and the `SAMPLE_ZERO` depth resolve, the sub-sections of the GPU sections (§10.1, §10.5); S20: `setPrototypeEnvironment` (the sky on `TerrainFrame`, the foliage texture; replaces `setPrototypeTerrain`, `PrototypeWorld`, `TerrainRenderer` and `GrassRenderer`); S36a1c: `setFoliageTexture`, the light from the environment (§10.7), no `setTime` | `src/saiga/vulkan/scene/`, `shader/vulkan/scene/` | [exists] |
| `RenderScene` terrain (S20): the GPU terrain set `TerrainAtlas` (int32 storage buffers: atlas, pyramid, page table, grass masks; the upload queue with a per-frame byte cap; rebuild per space or layout; patches; hierarchical node bounds; `memoryEstimate`), the CDLOD `TerrainPass` (selection in double, 64 m frame anchor, integer node origins, skirts, the water plane, `TerrainFrame`, the probe hooks), the chunk-relative `GrassPass` from grass masks, the pure generation `TerrainTiles` (§10.1, §12.2) | `src/saiga/vulkan/scene/Terrain*`, `GrassPass.*`, `shader/vulkan/scene/terrain*`, `grass.*`, `sky.*`, `tests/test_vulkan_terrain.cpp` | [exists: S20] |
| Engine terrain (S20): `SpaceTemplate` and `WorldConfig::spaceTemplates`, `World::terrainHeight` / `spaceSeed` / `spaceTemplate`, the mover on the terrain, `StreamingPool`, `TerrainSystem` (visual streaming of the view camera's space, `completeView`, `readiness`, the single send point), `TerrainStore`, `TerrainGeneration`, the sink terrain calls, the app's complete points and stream time; `TerrainSurface.h` (the surface rule, `TerrainHeightSource`) (§7.9, §8.5, §12.2) | `src/saiga/engine/terrain/`, `src/saiga/engine/world/SpaceTemplate.h`, `src/saiga/engine/core/StreamingPool.*`, `src/saiga/core/math/TerrainSurface.h`, `tests/test_engine_terrain*.cpp`, `tests/test_core_terrain_surface.cpp` | [exists: S20] |
| Spaces and transitions (S21): several space templates (open world, flat, `SpaceTemplate::enclosed` with its site origin and background), `World::moveToSpace` (the space primitive `setSubtreeSpace` / `teleportTo`, children follow at once and on attach), one space-state entity per space, `SpaceLink`, `PendingTransition`, `requestTransition` (S24: an arrival, returns `bool`), `spaceTransitionSystem` (phase 1) and the optional `spaceLinkSystem`, `SpaceTransitionEvent`; the root's space in spawns, snapshots and `OwnerCommand` v2, `RenderPose::space`; optional save sections (`SPCE`); `RenderSink::setSpaceSettings` and the enclosed frame of `RenderScene`; `World::spaceReadiness` and the app's loading screen (`LoadingScreen`); `move_to_space`, `set_camera(space)` (§7.4, §7.8, §10.1, §12.4, §13.3, §15.1, §16.2) | `src/saiga/engine/world/`, `src/saiga/engine/components/`, `src/saiga/engine/save/`, `src/saiga/engine/net/`, `src/saiga/engine/app/LoadingScreen.*`, `src/saiga/vulkan/scene/RenderScene.*`, `tests/test_engine_spaces.cpp` | [exists] |
| Terraforming (S22): `TerrainBrush`, `validateBrush`, the integer `BrushKernel`, `World::editTerrain` / `checkTerrainEdit` / `terrainSample` / `terrainEdits` / `pendingTerrainChanges`, `applyTerrainEdit`, the modification state `TerrainEditStore` (delta blocks, per-chunk sequence, revision, content hash), `TerrainEditedEvent`, the delta codec, the `TERR` save section, `hash()` and `diffSaves` of the state, the message `TerrainModification` (S26: the chunk state is in `ChunkSnapshot`), the host state list, the visual path (merge at the send point, `TerrainDirtyQueue`, the patch step, edited grass masks in `TerrainVisualPatch`), `EngineApp::setFixedFrameTime`, the tools `edit_terrain` / `terrain_height` / `terrain_edits`, `game_world --benchmark terraform` and the terraform mode (§12.1, §12.2, §13.2, §15.1, §16.2, §17.7) | `src/saiga/engine/terrain/`, `src/saiga/engine/save/`, `src/saiga/engine/net/Replication.*`, `samples/games/world/TerraformBenchmark.*`, `tests/test_engine_terrain_edit.cpp`, `tests/test_engine_terrain_net.cpp`, `tests/test_engine_terrain_benchmark.cpp` | [exists: S22] |
| Tombstones and content rendering (S23b): `ChunkRecord {placementVersion, tombstones}` on every peer, effective records, `World::onRecordChanged`, `CREC` format 2; `World::tombstone` / `checkTombstone` / `isTombstoned` / `chunkRecord` / `tierOnePosition` (`content/Tombstones`), the message `TombstoneModification` (`content/ContentMessages`; S26: the records are in `ChunkSnapshot`), the host send-list entries, `clearReplicatedChunkState`; the content render sets (`ContentRenderSystem`, centres `None \| View \| Players`, one set per chunk with tier 1 and static parts, the re-snap queue), `RecordingRenderSink`'s set arrays; grass masks from the generator (`Generator::grassEditRule`); tombstone-on-edit in `applyTerrainEdit`; the tools `chunk_info`, `list_sites`, `tombstone`; the `generated_site` golden (§10.1, §12.1, §12.2, §12.5, §13.2, §16.2, §17.6) | `src/saiga/engine/content/`, `src/saiga/engine/net/Replication.*`, `src/saiga/engine/terrain/`, `src/saiga/engine/sync/RecordingRenderSink.*`, `tests/test_engine_content.cpp`, `tests/test_engine_terrain_render.cpp` | [exists: S23b] |
| Far content, local (S27a): the content toolkit's hierarchical counter order (`gen/HierarchicalOrder`) and thinning curves (`gen/FarThinning`), `Generator::keptCount(version, slot, level)` with the registration checks and the far hash (`GeneratorList::Entry::farHash`), far bands without chunk bases (`gen/FarGeneration`: `evaluateCandidate`, `generateFarBand`), `FarBase` (`ChunkContent.h`), `FarSummary` (derived, not saved), `FarBaseBuilder` (per 4 x 4-chunk block, from the parent's base), the `ContentCache`'s far LRU, `ContentSource::requestFarBase`, the far disk cache (`FarCache`, `WorldSetup::farCache`, `SaveFileSystem::removeTree`), `FarContentSystem` (`World::farContent`: selection with the importance level λ and V(λ), atomic swaps, level-0 far nodes in far spaces, sub-sets of level >= 3 nodes, overlays, live tombstones, rebuilds and re-snaps, readiness), `SpaceTemplate::farLevels`, `ContentMeshes`; the GPU far rules (`StaticInstance` flags, `FarRenderParameters`, the `FarFrame` block, `MeshLods::farCompensate`, `RenderScene::setFarParameters` / `reserveInstances`, `RenderSink::setFarParameters`, `farInstances` / `farFaded`); the tool `far_content`, the Engine tab's Far content section; the test generator v3 and the hash file's far block (§10.1, §10.2, §10.4, §12.1, §12.2, §17.5) | `src/saiga/engine/content/`, `src/saiga/vulkan/scene/`, `shader/vulkan/scene/`, `tests/test_engine_far_content.cpp`, `tests/test_vulkan_far_content.cpp`, `tests/test_engine_far_benchmark.cpp`, `tests/far_test_setup.h` | [exists: S27a] |
| Impostors (S27c): `MeshLods::impostor` (`ImpostorOptions`: billboard or octahedral per mesh, `assetVersion`), the internal pipeline classes `ImpostorOctahedral` / `ImpostorBillboard` (the fifth LOD in its own bucket, the card quad, the 128-byte mesh record, three LOD bits in the culling, `instancesPerLod[4]`), `ImpostorAtlas` (three arrays, one layer per mesh, coverage-preserving mips, grown by doubling to `impostorCapacity`), `ImpostorFile` (the `.impostor` codec, the source hash of the generating inputs, the frame math's CPU reference), `ImpostorBaker` (the classes' `IMPOSTOR_BAKE` variants, dilation), `RenderScene::setImpostor` / `bakeImpostor` / `deferImpostorBake` / `impostorStatistics` and the run-time bakes, `impostor.vert/.frag` (relit with `shadeSurface`, depth written), the shadow pipeline table's impostor entries (cascades and atlas faces), the sink's file reads (`VulkanRenderSink::setImpostorLoading`), `--bake-impostors`, the app tool `set_far_render`, the Engine tab's impostor statistics; the goldens `impostor_kinds`, `far_forest` (§10.1, §10.2, §10.4, §10.7, §14, §17.6) | `src/saiga/vulkan/scene/Impostor*`, `shader/vulkan/scene/impostor*`, `shader/vulkan/scene/lighting/shadow_impostor.*`, `src/saiga/engine/sync/VulkanRenderSink.*`, `src/saiga/engine/app/`, `tests/test_vulkan_impostors.cpp`, `tests/test_engine_far_render.cpp` | [exists: S27c] |
| Region levels over the network (S27b): `RegionInterest` / `RegionSnapshot` (`net/RegionMessages`; EngineMessage 20, 21), the canonical `encodeFarSummary` with per-chunk revisions (`FarSummary`), the host's `HostRegionSubscriptions` (per-peer far-node subscriptions, the revisions, full and partial snapshots, resends) and the client's `ClientRegionSync` (the interest of the far system's desired and installed nodes, the holds of level-0 chunks, the received summaries) in `Replication`; far content on streaming clients from the summaries (`FarContentSystem::summaryChanged`, `inputsReady`); the coarse terrain of far edits (`FarDeltaSource`, `TerrainVisualPatch::applyFar`); the far hash in `JoinRequest` and the generation info (`farThinningRangeHash`), `kProtocolVersion` 2; `NetworkConfig::regionSnapshotBytesPerStep` / `regionResendSteps` / `maxRegionsPerPeer`; `world_status.net.regions` (§10.4, §12.2, §13.2) | `src/saiga/engine/net/`, `src/saiga/engine/content/`, `src/saiga/engine/terrain/`, `tests/test_engine_far_net.cpp` | [exists: S27b] |
| Retired generator versions (S27d): `Generator::retirement()` (`GeneratorRetirement {storeBelow, callableFrom}`, the registration checks, `GeneratorList::Entry::retirement`), stored placement bases (`StoredBases`, `World::storedBases`; the codec `StoredBaseCodec`, shared with the far cache's per-chunk instance form), `generatePlacement` and `FarBaseBuilder` reading them, the background conversion after a load or an open (`StoredBaseConversion`: budgeted pool jobs between steps, resumable, on demand for subscribed chunks), the load checks (a stored base only of a retired record version with its hashes; a record below `callableFrom` needs one; the current versions not retired), the blob section `BASE`, the record section `RBAS`, `CIDX` format 2, `diffSaves` kind `stored_base`, `ChunkSnapshot` bit 3 and the far bases of `RegionSnapshot` bit 2, `storeBelow` in the generation info and `JoinRequest`, `kProtocolVersion` 3, `chunk_info.stored_base`, `world_status.stored_bases`; the goldens `save_s27d.bin`, `save_dir_s27d/` (§10.4, §12.1, §13.2, §15.1, §15.3) | `src/saiga/engine/content/StoredBase*`, `src/saiga/engine/save/`, `src/saiga/engine/net/`, `tests/test_engine_retired_versions.cpp` | [exists: S27d] |
| Flight to the horizon (S27e): `flight_overworld` v2 (the hierarchical counter order: trees 32 x 32 cells, rocks 8 x 8, both tree slots on one cell per counter; the thinning curves: trees keep 0.85 / at least 1/32, rocks 0.7 / 1/16; the hash file's v2 entry with its far block), the flight demo's far content (`fullRadius` 1200 m, `farLevels` 5, `flightFarContentSettings`: D0 1200 m, level ratio 2, view 30 km), the far-content meshes' impostors (`data/flight/impostors/`, `--impostors octahedral\|billboard\|off`), the far disk cache under the user cache (`--far-cache`), `--benchmark crossing` (`FlightCrossing`; `EngineAppSetup::headlessBenchmarks`), the local scenario `flight_far_reaches_horizon` (§17.7, §18.4) | `samples/games/flight/`, `data/flight/`, `src/saiga/engine/app/` | [exists: S27e] |
| World save directory (S25): `SaveFileSystem` (disk, `MemorySaveFileSystem` with the crash model), the formats (`SaveDirectoryFormat.h`, `ChunkRecordCodec`: records, `CIDX`, header, world-state file), `ChunkStore`, `SaveDirectory` (open, commits on the `SaveIoQueue`, compaction, retention), the entity groups (`EntityGroup`, `GroupLoader` on the `StagingCore` shared with the world loader, `EntityFieldVisitor`), `EntityUnloading` (the step-start hook, `spaceLoadSystem`, `chunkEntitySystem`, `spaceUnloadSystem`), `Despawn`, `EGRP`, the records of every resident chunk, `save_status` / `commit_save`, `--save` (§9.6, §12.3, §12.4, §15.1-§15.3) | `src/saiga/engine/save/`, `tests/test_engine_unload.cpp`, `test_engine_save_directory.cpp`, `test_engine_save_crash.cpp`, `test_engine_save_benchmark.cpp`, `tests/unload_test_setup.h` | [exists: S25] |
| World over the network (S26): the handshake (`JoinRequest` / `JoinReject` / `JoinAccept`, `Resync` v2; `JoinMessages`, `JoinCheck`, `kProtocolVersion`), the network schema (`NetSchema`, `World::netSchema` / `netSchemaHash`), admission in the peer lists, `World::joinState` / `joinRejection`, the generation info and the adoption of the host's pins (`GenerationInfo`, `World::replaceGeneration`), chunk interest, index and snapshots (`ChunkMessages`), the client's chunk sync (`ClientChunkSync`: queue, re-requests, unload drops, the `all` subscription of worlds without streaming, holds), the host's subscriptions and snapshot budget (`HostChunkSubscriptions`, `WorldConfig::network`), per-peer filtering of the live modifications, the residency's modification gate and `forEachChunk`, `World::chunkSynced`, the tombstone cap, `world_status.net` / `chunk_info.sync` (§13.2, §13.6, §12.3, §15.3) | `src/saiga/engine/net/`, `src/saiga/engine/tools/ScenarioWorld.*`, `tests/test_engine_world_net.cpp`, `tests/world_net_test_setup.h` | [exists: S26] |
| Streaming (S24): `WorldConfig::streaming` / `maxSimulationIslands` / `hardIslandLimit`, the `SpaceTemplate` radii (`residencyRadius`, `simulationRadius`, `prefetchMargin`, `unloadMargin`), `ChunkResidency` (the resident chunk set: pinned level-0 base tiles in `TerrainStore`, held placements, residency jobs on the streaming pool, phase 7 and the step-start refresh, synchronous mode, `completeResidency`), `SimulationSet` (the `Simulated` tag by 32 m cells), `StreamingAnchor`, the mover hold and the stall counters, arrivals (`requestArrival`, `checkArrival`, `arrivalProgress`; `requestTransition` returns `bool`; `PendingTransition` `Replicate::Host`; held roots hidden by the extract), islands (`Islands`, `IslandLimitEvent`, `IslandState`), stamping on ready chunks, the load's rebuild; the tools `streaming_status` / `request_arrival`, the Engine tab's Streaming section, the arrival's loading screen; `game_flight` streams (§7.9, §7.10, §8.1, §12.3, §12.4, §16.2) | `src/saiga/engine/streaming/`, `src/saiga/engine/components/StreamingAnchor.h`, `IslandState.h`, `tests/test_engine_streaming*.cpp`, `tests/streaming_test_setup.h` | [exists: S24] |
| World prototype, game side (S19a; S20): the prototype hook and its surface (`PrototypeTerrain`: `prototypeHeight`, `prototypeSurfaceHeight`, `prototypeAreaStats`), the generators (`FoliageGenerator`, `ForestRenderer::placeTrees` over a `PrototypeArea`, OpenMP, `WorldNoise`), `WorldSettings` (GUI, MCP; mapped to `PrototypeSettings`), `PrototypeForest` (the trees' meshes, material and instance sets, `prototypeTreeSets`), `PrototypeScene` (`attach`, `update`, the settings widgets as a debug UI section, `statsJson`; replaces `WorldRenderer` and `WorldStatistics.cpp`); `samples/games/common/PrototypeSpace.h` (the 32 km space template of `game_world`, flight and racing) | `src/saiga/vulkan/world/`, `shader/vulkan/world/prototype_shading.glsl`, `samples/games/common/PrototypeSpace.h` | [exists], prototype |
| MCP server (HTTP JSON-RPC, tools run in `poll()`, `handleMessage`, deferred `Respond`; binds 127.0.0.1 only and rejects non-local Origin/Host headers and non-JSON bodies) | `src/saiga/core/util/mcp/McpServer.*` | [exists] |
| Game tools of the world prototype (`game_world`): `game_get_state`, `game_set_camera`, `game_set_settings`, `game_terrain_query` | `src/saiga/vulkan/world/WorldMcp.*`, `tests/test_vulkan_world.cpp` | [exists] (S14: renamed, `handleMessage` tests) |
| Benchmark runner (`game_world --benchmark flyover\|forest\|terraform` (S22: the game's edit schedule `TerraformBenchmark`, a static pose): paths, median/p95, result JSON with the engine's `step`, `recording` and (S17) `gpu_frame_ms`; S19a: its own samples fed by the game, the S03 `gpu_ms` keys from `RenderScene`'s sections; baselines in `data/tests/benchmarks.json`) | `src/saiga/vulkan/world/WorldBenchmark.*` (the paths and statistics), `samples/games/world/` | [exists], prototype (S03, on `EngineApp` since S13) |
| Engine app: `EngineApp` (window or headless or no device, the `RenderScene` frame (S17: its own HDR frame), MCP polling, input map, frame and GPU profiles, statistics window (S19c: the debug UI, `DebugUi`); S19b: the World's `VulkanRenderSink`, the view camera, `beforeRender`), `createVulkanDevice`, command line and `engineMain`, `runGameScenarios`, app tools `quit`/`app_status`/`set_input`; `game_world` (the world prototype on it), `.mcp.json` (`saiga-world`, port 8765) (§8.3) | `src/saiga/engine/app/`, `src/saiga/vulkan/scene/`, `src/saiga/vulkan/VulkanDevice.*`, `samples/games/world/`, `tests/test_engine_app.cpp` | [exists] |
| Tests | `tests/test_vulkan_world.cpp`, `tests/test_core_mcp_server.cpp` (contains `Poller`) | [exists] |
| Golden images: `compareGolden` (lavapipe gating, `SAIGA_UPDATE_GOLDEN`), goldens `world_overview` and `world_forest`, CI upload of failed images | `tests/golden_image.h`, `data/tests/golden/`, `.github/workflows/tests.yml` | [exists] |
| Jolt (required by the engine: `SAIGA_WITH_JOLT` defaults to the engine option; FetchContent release tarball, v5.7.0 plus the height-field fixes of commit 46d7ecd3ae (S28a: v5.6.0's `SetHeights` corrupted the range hierarchy), `DOUBLE_PRECISION`; static, PIC, hidden symbols inside `saiga_engine`; all CI jobs) | `cmake/Dependencies_jolt.cmake` | [exists] |
| Physics core (S28a): `PhysicsWorld` (one Jolt system per space, bodies of `Collider` + `RigidBody` from the structural log, the phase-5 system, sorted contacts and queries), collision assets and setup statics, terrain height fields per chunk with edit patches, floor planes, compound cells of tier 1 and static parts, `PartColliders` and the collision sets of worlds without streaming, the collision hash of the handshake | `src/saiga/engine/physics/`, `src/saiga/engine/components/{Collider,RigidBody}.h`, `tests/test_engine_physics*.cpp` | [exists] |
| Wheeled vehicles (S28b): the component `WheeledVehicle` (settings, input, written-back state) on Jolt's `VehicleConstraint` with a `WheeledVehicleController`, created with the body, disabled while frozen or held | `src/saiga/engine/components/WheeledVehicle.h`, `src/saiga/engine/physics/VehicleBodies.cpp`, `physics/internal/VehicleBodies.h`, `tests/test_engine_vehicle.cpp` | [exists] |
| Characters (S29a): the component `CharacterBody` on Jolt's `CharacterVirtual` (created on the owner, the inner body in `CharacterInner`, the per-space character list, holds), the `character_physics` mover in phase 5, `SpaceTemplate::floorPlane`, `ownerImpulse` on host-owned characters, the `host_step` benchmark | `src/saiga/engine/components/CharacterBody.h`, `src/saiga/engine/physics/CharacterBodies.cpp`, `physics/internal/CharacterBodies.h`, `tests/test_engine_character*.cpp`, `tests/character_test_setup.h`, `tests/test_engine_host_step_benchmark.cpp` | [exists] |
| Placed pieces in one world (S30a, simplified): piece types (`PieceTypeList`, `WorldSetup::pieceTypes`, the state structs in `SCHM`), the piece store (`PieceStore`, `World::pieces`), the host writes `placePiece` / `removePiece` / `setPieceState` / `setPieceLight` (commands with step-scoped counter reservations, S22's chunk sequence, the caps as refusals), the reads `piece` / `forEachPiece` / `piecesInBox` / `pieceNeighbours`, `hash()`; stamped pieces of prefabs (`"pieces"`, `stampedPieceList`, `hashPieces` outside the chunk total, the hash file's `pieces` key, the test generator v4); the per-chunk codec `PieceCodec`, the blob section `PIEC`, the record section `RPCE`, `CIDX` format 3; `RenderSink::addLights` / `removeLights`, `PieceRenderSystem` (one set and one light list per chunk near the content centres), `lightDataOf`; pieces in the compound cells, `PhysicsWorld::piecesChanged`, `RayHit::piece`, `collisionHash`; the tools `place_piece` / `remove_piece` / `set_piece_state` / `list_pieces`; the golden saves `save_s30.bin`, `save_dir_s30/`, the golden `pieces_wall`; `game_world --fort`. (§12.5) | `src/saiga/engine/pieces/`, `src/saiga/engine/save/`, `src/saiga/engine/physics/`, `src/saiga/engine/sync/`, `samples/games/world/Fort.*`, `tests/test_engine_piece*.cpp`, `tests/piece_test_setup.h` | [exists: S30a] |
| Pieces over the network (S30b): `PieceModification` (`net/PieceMessages`, EngineMessage 23; the host state list kind, per-peer filtering, `WireFormat`'s f64), `ChunkSnapshot` bit 4 (the chunk's pieces), `kProtocolVersion` 6, the client's validation, queue, desync re-requests, drop and Resync (`ClientChunkSync`, `PieceStore::insertPlaced` / `remove` / `update` shared with the host), the network schema's pieces section, `compareChunks` with pieces; the piece scenarios in every variant incl. `enclosed_stamped_pieces`, `fort_is_built` in every variant, `game_world --coop --fort` (§12.5, §13.2) | `src/saiga/engine/net/`, `src/saiga/engine/pieces/`, `tests/test_engine_piece_net.cpp`, `tests/test_engine_piece_scenarios.cpp` | [exists: S30b] |
| Proxies and pushing (S29b): client proxy bodies on the interpolation timeline (`SpaceTemplate::clientPhysicsRadius`, `InterpolationBuffer::peek`), the narrowed client collision sets, `PushImpulse` (`WorldConfig::clientPush`), `OwnerCommand` `kImpulse`, `CharacterBody::moveVelocity` | `src/saiga/engine/physics/{Proxies,CharacterPush}.cpp`, `physics/internal/Proxies.h`, `tests/test_engine_character_net.cpp` | [exists] |
| `MainLoop`: `update(float)` at `updatesPerSecond` (default 60), `interpolate(float dt, float alpha)` and `render()` once per frame, `framesPerSecond` (default 60, 0 = unlimited) | `src/saiga/core/window/MainLoop.*` | [exists] |
| `HeadlessWindow` (no surface; `renderFrames` calls `update` and `render`, not `interpolate`; no ImGui) | `src/saiga/vulkan/window/HeadlessWindow.*` | [exists] |
| Double math `Vec3`, `Mat4`, `Quat`, `AngleAxis` (tiny-eigen and Eigen) with the R-MATH-2 subset of §7.10; float helpers and the S05 double overloads in `EigenGLMInterface.h` | `src/saiga/core/math/`, `submodules/tiny-eigen/` | [exists] |
| Shader compiler (glslang, targets Vulkan 1.3 / SPIR-V 1.6 since S17; `discard` is `OpDemoteToHelperInvocation`, the device requires `shaderDemoteToHelperInvocation`) | `src/saiga/core/rendering/GLSLCompiler.cpp` (wrapped by `src/saiga/vulkan/Shader/GLSL.cpp`), `tests/test_core_glsl_compiler.cpp`, `tests/test_vulkan_shader.cpp` | [exists] |
| VMA (supports virtual blocks; submodule, private to `saiga_vulkan`) | `submodules/VulkanMemoryAllocator` | [exists] |
| Engine module `saiga_engine` (CMake module, `SAIGA_ENGINE_API`, `Engine::engineVersion()`, smoke test; CI jobs GCC, Clang, Windows MSVC with shared libraries) | `src/saiga/engine/`, `.github/workflows/tests.yml` | [exists] |
| Engine core utilities: `JobPool` (parallel loops, the caller participates), `Rng` (PCG32), FNV-1a 64 `Hash`/`Hasher`, log ring with `SAIGA_LOG` (§8.5, §7.10, §17.1) | `src/saiga/engine/core/`, `tests/test_engine_core.cpp` | [exists] |
| ECS core: `Registry` (entities with generations, FIFO slot reuse, pools with sparse pages, built-in `Transform`), deterministic views, `visit` with compile-time field checks, binary visitors, field lists, `ChunkId`/`RegionId`/`InstanceKey` (§7.1-§7.5) | `src/saiga/engine/ecs/`, `src/saiga/engine/components/`, `src/saiga/core/math/ChunkId.h`, `tests/test_engine_ecs.cpp`, `tests/test_engine_ecs_benchmark.cpp` | [exists] |
| Transport and network messages: `Transport`, `LoopbackTransport` (star, rounds, delay, seeded loss, per-link budget, fragmentation), `MessageList`, `World::send` / `sendRaw` with coalesced packets and phase-1 delivery (§13.1, §13.6) | `src/saiga/engine/net/`, `tests/test_engine_net.cpp`, `tests/test_engine_net_benchmark.cpp` | [exists] |
| Replication skeleton: roles and `RunOn` filtering, `NetOwner`/`setOwner`/`ownedBy` (cached owner table), `NetLocal`, `NetId`s and epochs, network visitors (`Entity` as `NetId`, `Quantize` as zigzag varints), spawns, destroys, hierarchy and component changes, full-state zstd snapshots every step, owner state and `OwnerCommand` with the teleport counter, `PlayerAction` as a message, `HostClock`, interpolation buffer and `RenderPose`, `stepNetworkOnly`, `Resync` after a host load; the host + client scenario variants with the write detector and the replica comparison (§13.3-§13.5, §17.3) | `src/saiga/engine/net/` (`Replication`, `NetVisitors.h`, `EngineMessages`, `HostClock`, `InterpolationSystem`, `NetOwner.h`), `src/saiga/engine/tools/Scenario*`, `tests/test_engine_replication.cpp` | [exists: S16] |
| World and step loop: `World(WorldSetup)`, phases and `SystemList`, commands with reserved entities, structural log, events, `Parent`/`LocalTransform` hierarchy (`transformSystem`), `advance`/`step`, `random()`, `parallelEach`, `Simulated` filter, `hash()` (§7.6-§7.10, §8.1-§8.3, §8.6) | `src/saiga/engine/world/`, `tests/test_engine_world.cpp` | [exists] |
| Scenarios: `ScenarioWorld` (helpers, step observation, save/load swap), `ScenarioList`, runner with the plain, repeat and save/load variants; engine scenarios with test-only game objects (`Wanderer`) (§17.2, §17.4) | `src/saiga/engine/tools/Scenario*`, `tests/test_engine_scenarios.cpp` | [exists] |
| Game objects (`GameObject`, `Behaviour`, `ClassList`, `spawn`, hooks), ticking by grid-cell rings (`tickSystem`), gameplay basics (`Player`, `Health`, `PlayerInput`, `CharacterIntent`, engine events, `queueAction`, player control, kinematic mover), world-state entities, `Persistent` (§7.8, §8.4, §9.2, §9.3, §9.6) | `src/saiga/engine/gameplay/`, `src/saiga/engine/components/`, `tests/test_engine_gameobject.cpp` | [exists] |
| World API (JSON by names, `WorldApi`), MCP world tools (`registerWorldTools`), JSON visitors, profiler (§16.2, §17.1) | `src/saiga/engine/api/`, `src/saiga/engine/tools/`, `src/saiga/engine/ecs/VisitJson.h`, `src/saiga/engine/core/Profiler.*`, `tests/test_engine_world_api.cpp` | [exists] |
| Saves: `World::save`/`tryLoad`/`load` (schema tables, migrations, removed types, validate-then-commit, game objects recreated with `configure` + `onLoad`), `diffSaves`/`World::diff`, `dumpJson`; data files (`DataTypeList`, `World::data`, `DataRef`, `reloadData`); world API snapshot and data tools (§14, §15.1, §15.2, §16.2) | `src/saiga/engine/save/`, `src/saiga/engine/data/`, `tests/test_engine_save.cpp`, `tests/test_engine_data.cpp`, `data/tests/engine/` | [exists] |
| Spatial grid: 32 m cells per space updated in phase 6 (`spatialGridSystem`), `World::queryRadius` sorted by entity index (§9.5) | `src/saiga/engine/world/SpatialGrid.*`, `SpatialGridSystem.*`, `tests/test_engine_spatial_grid.cpp` | [exists] |
| Tech demo games: flight simulator, platformer, racing (§18.4), sample executables `game_<name>` with `--demo` and `--coop` (not tested by the saiga tests); shared transitional code in `samples/games/common/` (procedural meshes and their `MeshLods` (`RenderAssets`), level geometry as instance sets, cosmetic dynamic instances, chase camera, input helpers, render caches, the driver-entity pattern); S19b: the vehicles render through the extract; S28b: the racing car on Jolt's vehicle constraint; S29a: the platformer's hero on `CharacterVirtual`; S23c: flight on the integer `OverworldGenerator` (`samples/games/flight/content/`, the prefab `data/flight/prefabs/ruin.json`, the hash file `data/flight/content_hashes.json`) | `samples/games/` | [exists], transitional |
| Render sink and extract (S19b): `RenderSink`, `VulkanRenderSink` (over `RenderScene`), `RecordingRenderSink` (tests, every scenario world); the `World`'s mesh and material name tables (`registerMesh`, `registerMaterial`, `registerMeshAlias`, `WorldSetup::renderAssets`, `setRenderSink`); `RenderInstance {mesh name}`; `ExtractSystem` (instances from the structural log, pose pairs from `Transform` or `RenderPose`, the catch-up between steps, `interpolatedPose`); `EngineApp::setViewCamera` (the one double camera) and `GameRenderHooks::beforeRender` (§7.10, §8.3, §10.1, §10.3) | `src/saiga/engine/sync/`, `src/saiga/engine/components/RenderInstance.h`, `src/saiga/engine/world/World.*`, `src/saiga/engine/app/`, `tests/test_engine_extract.cpp` | [exists: S19b] |
| Co-op in one process: `--coop [delay]` (a hidden host world and the rendered client world over a loopback pair, interleaved stepping, the join policy hooks, MCP on both worlds) (§8.3, §16.2) | `src/saiga/engine/app/`, `src/saiga/engine/api/WorldApi.*`, `src/saiga/engine/gameplay/DestroyOwnedBy.*`, `tests/test_engine_app.cpp` | [exists: S16b] |

The rows above describe what exists today; none of it is fixed (§0). **Known deviations in the prototype** (deviation,
rule, where it is accepted; both stay on the prototype fixture permanently):

- `#pragma omp` per-cell loops in `ForestRenderer.cpp` (the hook samples of `placeTrees`; deterministic, the sum is
  serial): R-PAR-1, accepted inside `vulkan/world/`, narrowed to the prototype fixture (`placeTrees` of `game_world`
  and racing; H18 of `docs/stages/S27_far_content.plan.md`).
- Float noise in the prototype height hook (`prototypeHeight`; the surface rule and the tile and pyramid formats are
  integer already): R-CONTENT-1, narrowed in S23a to the prototype fixture: the `HookGenerator` "prototype"
  (`integerOnly()` false, the host warns a networked session) registered by `samples/games/common/`, used by
  `game_world`, racing, the goldens and the benchmarks (H18 of the S27 plan); the flight demo is on the integer
  `OverworldGenerator` since S23c. Every other generator is integer only (the content toolkit, the lint, the committed hashes; §12.1).

## 4. Terms

| Term | Meaning |
|---|---|
| step | one fixed-rate simulation update (default 60 Hz, `dt = 1/60` s, double) |
| frame | one rendered image; contains 0..4 steps |
| phase | a part of a step (§8.1); systems are registered to a phase |
| tick | a call of `GameObject::update`, at most once per step (§8.4) |
| tier | kind of world content: 1 bulk, 1b procedural detail, 1p placed pieces, 2 entities, 3 services (§6) |
| space | an independent world with its own chunk grid, terrain, physics system and spatial grid (overworld, a dungeon); `SpaceId` (`uint16_t`, also used in `ChunkId`/`RegionId`), 0 = overworld; instances defined by the world plan (§12.1); every entity is in exactly one space (`Transform::space`) |
| chunk | 256 m x 256 m square of a space, `ChunkId {uint16 space; int32 x, z}`, origin `(x * 256, 0, z * 256)` in its space (`chunkOrigin`, double, S18); defined in `src/saiga/core/math/ChunkId.h` (namespace `Saiga`, usable by `saiga_vulkan`) |
| region | a square of 2^L x 2^L chunks for far content and terrain levels, `RegionId {uint16 space; uint8 level; int32 x, z}`, x and z in region units of 2^L chunks: origin `(x, 0, z) * 256 m * 2^L` (`regionOrigin`, double, S18) (also in `ChunkId.h`, created in S07 with visitor support; `SpaceId` and `InstanceKey` are defined there too) |
| far node | a region of level L (0..`SpaceTemplate::farLevels`) with its far set: the tier-1 instances of its chunks with `counter < keptCount(v, slot, L)` and the plan's static parts (§10.4; S27a) |
| importance level λ | of a tier-1 instance: the highest far level that keeps it, `max {L <= farLevels: counter < keptCount(v, slot, L)}`; drawn up to `V(λ) = D0 * levelRatio^λ` (§10.4; S27a) |
| host / client / peer | the process that simulates the world / the other players' processes / either (§13) |
| local-only | a feature without network effect (debug views, UI) |

## 5. Architecture

### 5.1 Layers

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ Games  (samples/games/<name>/: one executable per game)                       │
│   GameObject subclasses, game systems, generators, prefabs, data, look       │
├──────────────────────────────────────────────────────────────────────────────┤
│ saiga_engine  (src/saiga/engine/, namespace Saiga::Engine)                   │
│   core/       JobPool, Rng, logging, hashing                                 │
│   ecs/        Entity, Registry, pools, views, commands, events, visit        │
│   components/ engine components (Transform, Health, Player, ...)             │
│   world/      World, phases, GameObject layer, spatial grid, spaces, chunks, │
│               streaming, placed pieces, save/load                            │
│   terrain/    height tiles + edits (CPU side)                                │
│   sync/       extract (ECS -> RenderSink), physics sync                      │
│   physics/    Jolt integration (physics/*.cpp, physics/internal/; S28)     │
│   net/        ownership, replication, messages, transports                   │
│   app/        EngineApp (own main loop), benchmark runner, camera rig        │
│   tools/      engine MCP tools, scenario runner                              │
│   content/    generation pipeline, prefab stamping (integer math)            │
├────────────────────────────────────┬─────────────────────────────────────────┤
│ saiga_vulkan  (no engine types)    │ Jolt  (private to saiga_engine, S28)    │
│   RenderScene, passes, culling     │                                         │
├────────────────────────────────────┴─────────────────────────────────────────┤
│ saiga_core: math (tiny-eigen), ChunkId, McpServer, image, json11, zstd       │
└──────────────────────────────────────────────────────────────────────────────┘
```

### 5.2 Dependency rules

1. `saiga_vulkan` renders arrays and handles; it never includes engine headers.
2. **No public saiga header includes Jolt.** Jolt types appear only in `engine/physics/*.cpp` and the private headers
   `engine/physics/internal/` (several translation units share the Jolt glue; not installed; checked by the lint
   `PhysicsLint.JoltOnlyInPhysics`, S28a). Components store no body handles (the entity -> body table is internal).
   Game code uses physics only through the `PhysicsWorld` API (§11). Reason: Jolt is a static library with global
   state; a second copy in the game binary breaks it.
3. The engine owns the mapping entity <-> render handle <-> body ID <-> network ID; only `sync/`, `physics/` and `net/`
   touch several sides, driven by the structural log (§7.6).
4. Game code goes through `World` for structural changes.

### 5.3 Module setup [exists]

Modeled on `saiga_vulkan` (`cmake/Module_CMakeLists.txt` is not used by the modules):

- Root `CMakeLists.txt`: `OptionsHelper(SAIGA_MODULE_ENGINE ...)`; `unset(MODULE_ENGINE)` next to the other unsets;
  `include(Dependencies_engine)` inside `if (MODULE_CORE)` after `Dependencies_vulkan` and `Dependencies_jolt`.
- Games are samples: `samples/CMakeLists.txt` adds `samples/games/` when `MODULE_ENGINE` is set (with
  `SAIGA_BUILD_SAMPLES` and GLFW, like the Vulkan samples). `samples/games/CMakeLists.txt` defines `saiga_game(<name>)`
  (an executable `game_<name>` from the `.cpp`/`.h` files of `samples/games/<name>/` with its subdirectories and
  `samples/games/common/`, linking `saiga_engine`; include directory `samples/`) and adds the games; S04 added the tech
  demos (§18.4). There are no game libraries, and the saiga tests (`tests/`) test the engine only (§17.2).
- `cmake/Dependencies_engine.cmake`: sets `MODULE_ENGINE` and `SAIGA_USE_ENGINE` if `MODULE_VULKAN` and `JOLT_FOUND`
  [exists: S28a]; `ENGINE_TARGETS` (`saiga_vulkan`). `saiga_engine` requires Jolt: `SAIGA_WITH_JOLT` defaults to the
  value of `SAIGA_MODULE_ENGINE`, `Dependencies_jolt.cmake` is included when `SAIGA_WITH_JOLT AND ((SAIGA_MODULE_ENGINE
  AND MODULE_VULKAN) OR SAIGA_BUILD_SAMPLES)`, and with the vulkan module and without Jolt the configure fails
  (`FATAL_ERROR`; a build directory configured before S28 has `SAIGA_WITH_JOLT=OFF` cached). Every CI job that builds
  the engine builds Jolt. There is no physics-free engine build and no `SAIGA_ENGINE_PHYSICS` define.
- `src/saiga/engine/CMakeLists.txt` like `src/saiga/vulkan/CMakeLists.txt` (without VMA and PCH):
  `add_definitions(-DSAIGA_DLL_EXPORTS)`, SHARED/STATIC, `saiga_add_version_resource`,
  `install(TARGETS ... EXPORT ${LIB_EXPORT})`; `add_subdirectory(engine)` and the `Module enabled: Engine` line in
  `src/saiga/CMakeLists.txt`.
- `src/saiga/export.h`: `SAIGA_ENGINE_API` (`saiga_engine_EXPORTS` branch, empty in the static branch).
- `src/saiga/saiga_modules.h.in`: `#cmakedefine SAIGA_USE_ENGINE`.
- `cmake/SAIGAConfigNoInstall.cmake.in`: the `saiga_engine` entries.
- `tests/CMakeLists.txt`: engine tests (incl. physics tests from S28) in `if (MODULE_ENGINE)`.
- Jolt [exists: S28a]: `Dependencies_jolt.cmake` sets `DOUBLE_PRECISION ON`, `CROSS_PLATFORM_DETERMINISTIC OFF`,
  `USE_ASSERTS` from `SAIGA_ASSERTS`, no debug renderer, profiler or object stream, `GENERATE_DEBUG_SYMBOLS OFF`, hidden
  visibility, Jolt's include directory as a system directory, no PCH under a compiler launcher, and (MSVC with Ninja)
  `/arch:AVX2` with the `JPH_USE_*` definitions. `engine/physics/*.cpp` (except `CpuCheck.cpp`) is the object library
  `saiga_engine_physics` (`SAIGA_DLL_EXPORTS`, `saiga_engine_EXPORTS`, `-ffp-contract=off`, linking `Jolt`
  privately); `saiga_engine` links the object library, so only the physics sources see Jolt's definitions and ISA
  flags (every other engine source keeps the default codegen). Each physics `.cpp` has `#ifndef JPH_DOUBLE_PRECISION
  #error`. The minimum is x86-64-v3 (AVX2, FMA, BMI1, LZCNT, F16C): `physics/CpuCheck.cpp` (compiled without AVX)
  checks it as a load-time initializer before Jolt's (`constructor(101)`, `init_seg(lib)`) and aborts with a message.
  A static saiga installs the physics objects and the Jolt archive into its export set.

## 6. Object model: tiers

| Tier | What | Count per world | Storage | Per-step CPU cost |
|---|---|---|---|---|
| 1 bulk content | terrain, trees, rocks, bushes (generated) | 10^6 - 10^8 | arrays per chunk, far content per region (§12), GPU buffers | none |
| 1b procedural detail | grass, ground clutter | unbounded | not stored; shaders generate it from the chunk's density mask | none |
| 1p placed pieces | player-built walls, floors, roofs, furniture | 10^4 - 10^6 | arrays per chunk with per-piece state (§12.5), one instance set and one light list per chunk near the content centres (S30: near only), compound colliders | only edited pieces |
| 2 entities | players, NPCs, animals, items, projectiles, props, crafting stations with behavior | 10^2 - 10^5 resident | ECS (§7) | only what changes |
| 3 services | renderer, physics, streaming, network, audio, input, MCP | a few | classes owned by `World` | n/a |

- Rule of thumb: what is numerous and does not change by itself is never an entity.

## 7. ECS [exists: S07 (Registry, storage, views, visit), S08 (World, commands, structural log, events, hierarchy), S26b (performance)]

Own implementation (no EnTT or flecs): ~1500 lines an agent can read completely, fitted to <= 10^5 resident entities
and <= 256 component types, DLL safe, with reflection and a deterministic iteration order built in.
S07 implements create/destroy/add/remove/get/read/has/view/mask on `Registry` (`engine/ecs/Registry.h`) with the
signatures of §7.10; `World` (S08) owns a `Registry`, forwards these calls and adds commands, reserved entities and the
`Simulated` filter.

Implemented in S07 (`src/saiga/engine/ecs/`, `src/saiga/engine/components/`) [exists]: `Entity`, `PersistentId`
(value type), `ComponentMask`, `Ids.h` (ID types, `Replicate`, `Saved`, `RunOn`), `Registry` (`registerComponent`,
`validateRegistration`, `componentInfo`, `create`, `destroy`, `alive`, `add`, `remove`, `has`, `get`, `tryGet`,
`read`, `tryRead`, `mask`, `entityMask`, `flags`/`setFlags`, `view`), `View<C...>::each`/`count`, `ComponentPool`,
`Visit.h` (field rules, `EnumNames`, `Quantize`, compile-time checks), `VisitBinary.h` (`BinaryWriter`/`BinaryReader`,
`toBytes`/`fromBytes`), `FieldList.h` (`describeFields<T>()`), `Transform` (§7.4 without the hierarchy),
`SAIGA_LOG_E` (`ecs/EntityLog.h`); `ChunkId`, `RegionId`, `InstanceKey`, `SpaceId` in `src/saiga/core/math/ChunkId.h`.
Structural changes while a view iterates assert; `SAIGA_ASSERT` messages name the entity (`entity i:g`, stale or
invalid) and the component.

### 7.1 Entities

```cpp
struct Entity { uint32_t index = 0; uint32_t generation = 0; };   // {0, 0} is invalid, slot 0 is never used
```

- A stale handle is detected by the generation (`world.alive(e)`). Free slots are reused in FIFO order.
- Per slot: generation, state (free / reserved / alive), flags (e.g. `Simulated`, §12.3; not component IDs). No
  component mask is stored (S26b): `entityMask(e)` is derived from the pools (§7.3).
- `world.mask<A, B>()` builds a `ComponentMask`.

### 7.2 Components and IDs

```cpp
// engine/components/EngineIds.h
enum class EngineComponent : uint8_t { Transform = 0, Parent, LocalTransform, Behaviour, Health, Player, /* ... */ Count };

struct Health
{
    static constexpr const char* name = "Health";
    static constexpr ComponentId id = ComponentId(EngineComponent::Health);
    static constexpr uint32_t version = 1;   // R-SAVE-1
    double hp = 100, maxHp = 100;
    template <class V> void visit(V& v) { v("hp", hp); v("max_hp", maxHp); }
};
```

- **ID types**: `using ComponentId = uint8_t; using EventId = uint16_t; using ClassId = uint16_t;` (engine,
  `ecs/Ids.h`).
- **IDs** come from an explicit enum per module: engine components 0..63, game components 64..255 (the game enum starts
  at 64). Registration (`registry.registerComponent<Health>(Replicate::Host)`; modes §13.4; optionally `Saved::No` for
  derived components that are rebuilt after loading, e.g. `RenderPose`) asserts that the ID is unused;
  `validateRegistration()` (called by the world after the registration lists, S08) asserts that every enum value up to
  the last one registered is registered (the enums grow per stage). `Replicate` and `RunOn` are defined in S07 and
  stored, but only evaluated from S16. Templates use `T::id` directly: no type-to-ID map, no hashing on access. Events
  (`EngineEvent`, game from 64) use the same scheme; every `GameObject` subclass declares `static constexpr ClassId id =
  ClassId(<Game>Class::X); static constexpr const char* name = "...";` (`spawn<T>` and `Behaviour::classId` use
  `T::id`).
- Plain structs with noexcept move construction and assignment (checked by `registerComponent`, so removal cannot throw
  halfway); no pointers; entity references as `Entity` or `PersistentId`. Engine-internal exceptions (not in `visit`,
  rebuilt on load): `Behaviour::object` (`std::unique_ptr<GameObject>`) and `RigidBody::body` (the body is recreated
  from the components on load, §11).
- `visit` lists every field: `v(name, field)` or `v(name, field, options)`. Field types: those of R-MATH-1, plus (only
  in `Render*` components that declare `static constexpr bool allowFloat = true`) `float`, `vec*`, `quat`, `mat*`;
  integers only as the fixed-width types (`int8_t` .. `uint64_t`: `long` differs between platforms); `std::array` and
  `std::vector` of supported types (e.g. an inventory as `std::vector<ItemStack>` of a `visit`-able struct). Enums are
  visited with their names: `v("state", state, EnumNames{WandererStateNames})`; the enum ends with `Count` and the
  visitor checks `std::size(names) == size_t(E::Count)` at compile time; enums inside containers are not supported (wrap
  them in a nested struct). Network option: `Quantize{0.01}` (on double, `Vec`, `Mat` and `Quat` fields; S16: the
  replication sends `round(v / step)` as a zigzag varint (`engine/net/NetVisitors.h`), quaternions are normalized after
  reading, `FieldInfo::quantize` keeps the step, the binary visitors (saves, the hash) ignore it; `Transform` quantizes
  its position to 1e-4 m and its rotation to 1e-5). Other types
  are compile errors (`registerComponent` instantiates `visit` with a checking visitor; `std::vector<bool>` is rejected
  too; compile-fail tests in `tests/compile_fail/`). The binary form (`VisitBinary.h`): little-endian integers, bit
  patterns of doubles, `bool` as one byte, enums as `int64`, strings and vectors with a u64 length, matrices
  column-major, quaternions w, x, y, z. The reader treats its input as untrusted (saves, packets): every check runs in
  every build, `fromBytes` returns false with a message (truncated input, an enum value out of range, a vector longer
  than the input can hold, bytes left over; vectors of zero-byte elements such as empty structs store only their count,
  capped at 2^16). `describeFields<T>()` lists name and type per field, enums with their value names.
- References to data entries: `DataRef<T>` (S11, `engine/data/DataRef.h`), a nested visit struct `{entry}` saved by
  name; `world.data(ref)` resolves it once per data store and then reads without a string lookup (§14). Component fields
  that hold a component, event or class ID are not remapped by a load (store names instead; `Behaviour::classId` is the
  one field the engine remaps, §15.2).
- At 200 registered types registration logs a warning (prefer fields on an existing component or a tag).
- Engine components of S16: `NetOwner {uint8_t peer}` (`Replicate::Host`, saved; read-only through the World, set by
  `setOwner`), `NetLocal` (a tag, `Replicate::Never`, saved: a host entity and its descendants that are never
  replicated, for host-side helpers, cameras, editor objects; adding or removing it after the entity's spawn was sent
  asserts) and `RenderPose` (`Replicate::Never`, `Saved::No`, §10.3).

### 7.3 Storage

- Per type a pool: the components in pages of 1024 elements (S26b; constructed in place, growth never moves them),
  dense `std::vector<Entity>`, sparse pages (4096 entries) entity index -> dense index. Removal moves the last element
  into the gap and leaves the pool before the component's destructor runs; structural changes invalidate references
  (R-STATE-2).
- `Transform` has ID 0, is present on every entity, and is stored in an array indexed by the entity index.
- Per slot (S26b): generation, state, flags (8 bytes) and a separate hot state (alive bit + flags, 2 bytes) that views
  read. No component mask is stored: `has` and `hasId` ask the pool (one sparse lookup), `hasAll` one lookup per requested component other than
  `Transform` (stopping at the first absent one), `entityMask(e)` is
  derived from the registered pools, and `destroy` removes the components of the registered pools that hold the entity
  in ascending ID order. Add and remove touch only the pool (the stored 32-byte mask was the whole gap to EnTT).

### 7.4 Transform and hierarchy

```cpp
class Transform
{
   public:
    static constexpr const char* name = "Transform";
    static constexpr ComponentId id = 0;
    static constexpr uint32_t version = 1;      // schema version (R-SAVE-1)
    SpaceId space() const;                      // changed by World::moveToSpace and the engine's hierarchy and
                                                // replication paths (one World-internal primitive; S21, A6)
    const Vec3& position() const; const Quat& rotation() const; const Vec3& scale() const;
    void setPosition(const Vec3&); void setRotation(const Quat&); void setScale(const Vec3&);
    void teleport(const Vec3&, const Quat&);   // no interpolation from the previous pose
    template <class V> void visit(V& v);        // space, position, rotation, scale
   private:
    SpaceId sp = 0; Vec3 p = Vec3::Zero(); Quat r = Quat::Identity(); Vec3 s = Vec3::Ones();
    uint8_t changedThisStep = 0, changedLastStep = 0, teleported = 0, teleportedLastStep = 0;
};
struct Parent { Entity entity; };                                         // engine component
struct LocalTransform { Vec3 position = Vec3::Zero(); Quat rotation = Quat::Identity(); Vec3 scale = Vec3::Ones(); };
// Parent and LocalTransform have name, id, version and visit like every component.
```

- A setter compares with the stored value and changes the flags only if the value differs (bitwise), so idle entities
  written every step cause no hierarchy, grid or extract work.
- Phase 6 builds the list of changed entity indices (sorted by index); hierarchy, grid and
  extract iterate this list (tick intervals and, S24, `Simulated` are re-evaluated by grid cells, §8.4, §12.3); changes made in phases
  7 and 8 enter the next step's list through `changedLastStep`.
- Change tracking (S26b): the registry marks blocks of 64 slots whose Transforms may have been written (`get` /
  `tryGet<Transform>`, a view with a writable `Transform`, `markAllTransformsChanged`; relaxed atomics, so
  `parallelEach` bodies mark too) and keeps a block marked while one of its Transforms has a flag of the previous step.
  Phase 6's list, the step-end shift and `collectChangedThisStep` visit only the marked blocks: an idle world does no
  per-entity work per step (10^6 idle entities: 12.7 ms -> 0.011 ms). `read` does not mark. A `Transform&` is written
  in the step it was obtained in (a reference kept across a step end and written later is not marked);
  `Registry::checkDerivedState` compares the marks with a full scan and runs at the end of every step in asserts
  builds: it reports a changed flag in an unmarked block, so such a write fails a test unless another access of the same
  step marked its block of 64 slots (the check covers blocks, not references; the rule stays).
- The flags are members of `Transform` (no back pointers; `parallelEach` writes only its own entity). At the end of
  every step `World::step` shifts them (`changedLastStep = changedThisStep`, `changedThisStep = teleported = 0`),
  independent of any `RenderSink`. Readers: hierarchy (phase 6), spatial grid, extract (phase 8); all of them process
  entities with either flag set, so changes made in phases 7 and 8 (chunk reloads, replication) are not missed. Physics
  compares a body's last written pose with `Transform` instead (§11). The flags are excluded from `visit`, the hash and
  saves; `load()` sets `changedThisStep` and `teleported` on every transform and rebuilds the depth list and the spatial
  grid (derived data, no hash change). **Between steps** the flags are not a change signal (S19b): a setter's flag
  stays set until the next step ends and `RenderPose`'s flags stay set after each step, so the extract's catch-up
  compares the poses bitwise with its baseline instead and handles a pending `wasTeleported()` once (§10.3); the extract
  reads the entities changed in phases 7-8 of a step from `changedDuringLastStep()` (`retainStepChanges`).
- `World::moveToSpace(e, space, position, rotation)` moves an entity and its descendants to another space (a teleport:
  the body moves to the other space's physics system, grid and interest are re-evaluated). [exists: S21] A6: a root
  only (a child's parent decides; state entities have no space to change); applied at once, between steps and during a
  step (a pose write, not a structural change: grid queries see the old space until phase 6, §9.5). One World-internal
  primitive writes the space (`setSubtreeSpace`: the root and its descendants at once, their poses in phase 6 because
  the root `wasTeleported()`; `teleportTo`: the subtree's space, then one teleport of the root), and the complete list
  of writers is: `moveToSpace` (on the host for a spawned client-owned root with an `OwnerCommand`, §13.3),
  `ownerTeleport` (`moveToSpace` in the root's space), the owner's `OwnerCommand` apply, the client's spawn and snapshot
  apply of a root (§13.4), attaching a child (`add<Parent>`, `reparentNow`: the child and its subtree take the parent's
  space, flagged as teleported; on a client refused, with an assert, when a local parent would move a replicated
  entity of the subtree into another space, R-NET-2) and the creation of a space-state entity (§7.8). **A child is always in its parent's
  space**, from the moment of the write; phase 6 asserts it and repairs nothing.
- Phase 6 updates children from parents in a depth-sorted list (rebuilt on structural changes); a changed parent marks
  its descendants changed. Destroying a parent destroys its children. `add<Parent>` rejects cycles and a dead parent
  (between steps an assert; during a flush the child is destroyed, like the child of a destroyed parent); `Parent` is
  read-only through the World (`get`, `tryGet` and non-const views; change it with remove + add). Teleports: phase 6
  teleports a child when its parent was teleported in this step; a teleport made in phase 7 reaches the children before
  phase 8 (`propagateTeleportsBeforeExtract`, also a second teleport in the step); after phase 8 the children whose
  parent was teleported after their last update are listed and teleported in the next phase 6.
  `Transform::teleportedLastStep` is shifted like `changedLastStep`, for readers of the next step (S08). The flags are
  shifted at the end of the step, before the step listeners run: a step listener reads the step's teleports (and the
  ones made between the steps before it) with `wasTeleportedLastStep()`, `wasTeleported()` is false there (S13b; the
  tech demos' render-side pose cache snaps the camera with it). Physics bodies
  only on roots; children with colliders are kinematic (§11).
- Replication (S16): a client applies the newest snapshot's poses through the setters (the flags change as for any
  write), with `teleport()` when the root's snap counter changed; the owner applies an `OwnerCommand` teleport with
  `teleport()` and stamps its owner states with the command counter. The host bumps a root's snap counter in phase-8
  replication when its `teleported` flag of this step is set and not yet counted (remembered per step, so
  `stepNetworkOnly`, which does not shift the flags, counts it once). The derived `Transform` of a child is not
  replicated (phase 6 derives it from `Parent` and `LocalTransform` on every peer).

### 7.5 Views

```cpp
world.ownedBy<Transform, PlayerInput>(world.localPeer()).each([](Entity e, Transform& t, PlayerInput& in) { ... });
world.view<const Health, Enemy>().each([](Entity e, const Health& h, Enemy& en) { ... });
world.view<Lifetime>().parallelEach([](Entity e, Lifetime& l) { ... }, 256);   // not owner-authoritative
const Health& h = world.read<Health>(e);   // const access
Health& w = world.get<Health>(e);          // write access
```

- A view iterates the dense array of its smallest pool (or the entity slots for a `Transform`-only view) and looks the
  other components up in their pools; the order follows from the history of structural changes, so a `ScenarioWorld`
  run is reproducible. Reserved entities (§7.6) are skipped; in phases 2-5 entities without the `Simulated` flag are
  skipped (§12.3). S26b: a pool holds only alive entities, so a pooled view tests neither the slot state nor a mask; the
  walked pool's components are read page by page, every other one costs one sparse lookup (also the membership test),
  the flags come from the hot state. Measured against EnTT 3.13.2 on the same workload: the eight benchmarked Registry
  operations (create + adds, four views, random `get`, remove + re-add, destroy) at 10^5 and 10^6 entities, in
  creation order and shuffled, at 0.27-0.89x EnTT's time (docs/stages/S26b).
- `read`/`tryRead` return const references, `get`/`tryGet` mutable ones; for components other than `Transform` the
  difference documents intent; `get<Transform>` marks the change tracking (§7.4).
- `parallelEach(fn, chunk = 256)` runs on the frame `JobPool` (§8.5) with fixed chunks of the candidate list (the
  smallest pool's dense array or the slots), so its result does not depend on the thread count; while it runs,
  structural changes, commands, `events.emit` and `random()` assert. `world.view` passes the `Simulated` flag as a
  required flag in phases 2-5 (`Registry::view(requiredFlags)`); in a streaming world a new entity's flag is evaluated
  when it becomes alive (after its flush, at the step start; S24, §12.3); worlds without streaming keep every entity
  simulated (G1).

### 7.6 Structural changes, commands, structural log [exists: S08]

- Game code calls `world.create/spawn/destroy/add/remove` (or the `GameObject` wrappers); the world decides whether they
  apply immediately or as commands. `commands()` is engine-internal.
- **Between steps** (setup code, tests, loading, scenario helpers, MCP tool handlers): changes apply immediately (not
  inside a view iteration, asserted). Events
  emitted between steps k and k+1 belong to step k and are readable in step k+1.
- **During a step** (systems and `GameObject` code): commands, applied at the end of each phase in recording order.
  - `spawn<T>(position, initial...)` reserves the entity and returns it immediately. When the command is applied:
    `Transform`, `Behaviour` and the initial components are added, then `configure()` and `onSpawn()` run. Reserved
    entities are skipped by views and `queryRadius` until then; `get` on them asserts.
  - `create()` during a step reserves and returns the entity like `spawn`; `add` on a reserved entity is recorded as a
    command; `get`/`read`/`has` on it assert until the phase flush.
  - `add<T>(args...)` on an entity that already has `T` asserts (use `get`/`write`). `add` and `remove` return `void`.
  - `destroy(e)` runs `GameObject::onDestroy()` when applied, then removes the entity and its children.
  - While a flush runs `configure`, `onSpawn` or `onDestroy`, structural changes made by them apply immediately (an
    added component is usable in the next statement).
- **Structural log** (engine-internal): every applied structural change appends `(entity, componentId,
  added/removed)` to the log (destroying an entity appends one record per removed component; changes between steps
  are appended too). The consumers `sync/`, `physics/` and `net/` each keep a read cursor and consume at fixed points
  (physics at the start of phase 5, extract and replication in phase 8) to create and free render instances, bodies
  and network IDs; records appended after a consumer ran are consumed in its next run. At the end of `World::step` the
  log is truncated up to the smallest cursor. Not an observer API; S08 tests it with a recording consumer. S19b: the
  extract's consumer exists while a render sink is set (added and removed by `setRenderSink`); it reads the
  `RenderInstance` records (instances), the **name record** (a remove + add pair of `RenderInstance` that
  `World::renderMeshWritten` appends when an existing name changes; replication presence and `changes_since` report it
  as such) and the `RenderPose`, `Parent` and `NetOwner` records (the pose source, §10.3).
- S25: `Record::unloaded` marks the removal records of an unload (`World::unloadNow`: the entity went into its chunk's
  entity group, §9.6; no `onDestroy`); consumers that do not care treat it as a removal (the grid, the extract), the
  replication sends `Despawn` instead of `Destroy`, `changes_since` reports `unloaded`.
- `load()` appends one add record per loaded component to the structural log; `sync/`, `physics/` and `net/` create
  render instances, bodies (from `Collider`, `RigidBody` and the saved velocities, §11) and network IDs from it.
  The replacement world of `ScenarioWorld` gets its `RecordingRenderSink` like any world (`setRenderSink`, at any time).

S08 implementation (`engine/world/World.h`, `Commands.h`, `StructuralLog.h`): `create()` during a step reserves a slot
(`Registry::reserve`; slots and `Transform`s live in stable pages, so this never moves a `Transform` a view callback
holds); `add` on a reserved entity is a command too; commands are type-erased closures (a component value is moved into
its command) applied in recording order after every phase; commands on an entity destroyed earlier in the same flush are
dropped (e.g. a second `destroy`, or one after the parent's); `add`/`remove` check the entity when recorded and the
component when applied (remove + add of the same component in one phase is valid). A system or command that throws
aborts the step: the pending commands are dropped, the reserved entities released, the step index does not advance (the
changes of the finished phases remain). Creating an entity logs a `Transform` record; destroying it logs one removed
record per component in ID order (`Transform` first). Consumers: `structuralLog().addConsumer()`, `consume(consumer,
fn)`, `unread(consumer)`, `removeConsumer(consumer)` (a consumer that stops reading must be removed, or the log grows).
A cursor moves past a record after the callback returned (a throwing consumer gets it again). Every change reserves its
record before it is made (`prepare`), so a record is never lost after a change; an aborted step leaves the step state
first and cleans up without allocating (the registry's free list always has room for releasing every reserved entity;
the events are restored by a swap: the readable events become pending again, the aborted step's own events are
dropped).

S26c (aborts inside a level of the parallel schedule, §8.2): the systems of a level run concurrently, each catching its
exception; after the level the exception of the lowest system index is rethrown and the step aborts as above, and no
routed call of the level is replayed. Difference from the serial order: the level's later systems ran, so their
effects may remain in the aborted step (component writes, `Random` draws of a sole `Random` user, residency statistics,
log lines). Levels are runs of consecutive systems, so no system registered after the level's last one has run. With
the serial order (1 thread or `parallelSchedule` off) the first exception propagates at once, as before.

S16: the host's replication is a structural log consumer (created with the `World`, before its state entities): in
phase 8 it reads the creations (spawn candidates), destroys and the component and `Parent` changes of spawned entities.
An aborted step rewinds it (`StructuralLog::rewind(consumer, cursor)`, safe because the log is truncated only after a
completed step) together with the staged NetIds, spawned flags and hashes. Clients register no consumer.

### 7.7 Events [exists: S08]

- An event is a struct with `name`, `id` (enum, §7.2) and `visit`; registered in `registerEngineEvents` /
  `WorldSetup::events`; all event structs of a module are in its `Events.h`.
- `world.events.emit(DamageEvent{...})`; `world.events.read<DamageEvent>()` returns the events of the previous step in
  emit order. Events have `name`, `id` (`EventId`), `version` and `visit` (the field rules of §7.2) and noexcept moves;
  `EventRegistry::add<E>(Replicate)` checks unique IDs and names, `validateRegistration` the contiguous ranges
  (`EngineEvent` 0..63, game events from 64). **Events emitted in step k are readable by all phases of step k+1, then
  cleared.** Pending events are part of the save and the hash.
- `TerrainEditedEvent {SpaceId space; double x0, z0, x1, z1;}` [S22] (`EngineEvent::TerrainEdited`, `Replicate::Never`,
  host and clients): one event per applied terrain change (a host edit, a client's received modification or chunk
  state, a client's Resync clear of a chunk with deltas) with the inclusive metre bounds of the changed samples. A change
  between steps is emitted at once; a change inside a step goes to `World::pendingTerrainChanges()` and is emitted when
  the step (or `stepNetworkOnly`) commits; an aborted step keeps the list and the next `runStep` emits it before
  `events.beginStep()` (so it is readable in the retried step); a host load clears the list and emits nothing.

### 7.8 World state

World-level state (time of day, weather, global game flags such as "boss killed") lives in components of special
entities, so saves, hashes, replication and MCP treat it like any other state: one **world-state entity** and one
**space-state entity** per space. The world-state entity is never unloaded and in every client's interest; a
space-state entity is resident while its space is loaded (stored in the space record otherwise; S25: §12.4,
`spaceStateEntity(s)` is `Entity{}` and `World::spaceLoaded(s)` false) and in the interest of the
clients whose player is in that space. Access:
`world.global<T>()` and `world.spaceState<T>(space)` (`T&`; const variants `readGlobal`, `readSpaceState`; a missing
component asserts: world-state components are added at world creation by their registration). Both kinds are flagged
in the slot state and excluded from the spatial grid, chunk membership, chunk unloading and radius interest; their
interest and residency follow only the rules above.
`WorldTime` (global) and `Weather` (per space) exist from S36a1a: both are **always registered** (the engine IDs stay
a registered prefix, `Registry::validateRegistration`), as global / space state only with
`WorldSetup::environment.enabled` (`EnvironmentSetup`), otherwise as plain components that no entity has (plain worlds
keep their entities, hashes and saves; one schema for every world); `registerEngineComponents(Registry&, const
WorldSetup&)` chooses the kind. Host and clients must be built with the same `enabled` (S26: the handshake checks it
before the schema and rejects a difference as "environment", §13.2).
[exists: S10 for the mechanism (`global`, `spaceState`, `readGlobal`, `readSpaceState`); S21: one space-state entity
per space; S36a1a: `WorldTime`, `Weather`]

S10 implementation: the World creates the world-state entity when at least one component is registered with
`registerGlobal`, and the space-state entity of space 0 when one is registered with `registerSpaceState` (a world
without them has neither, so entity counts of plain worlds are unchanged); the slot flags `kWorldState` and
`kSpaceState` keep them out of the grid and ticking; `destroy` asserts on them (the world API returns an error). They
are visible in views and in the world API, so agents read and change them like other entities (`get_global`,
`set_global`). In every build they are not destroyed, get no `Parent` (a parent's cascade would take them along) and
keep their global and space-state components (the refusals assert in builds with asserts).

S21 (A10): one space-state entity per space (in `SpaceId` order after the world-state entity, through
`World::makeStateEntity`, shared with the loader); its identity is its `Transform::space` (saved already, so a load
maps the entities by it, not by slot order: a space added to the setup gets its entity at a free slot with its own
staged defaults). Before S32 every client receives every space-state entity (bound `NetId` 2 + space); the interest
rule above applies from S32.

### 7.9 World setup

```cpp
struct WorldConfig                               // game policies (R-MECH-1)
{
    double stepsPerSecond = 60;                   // S08
    int maxStepsPerAdvance = 4;                   // S08
    TickPolicy ticking;                           // S10: §8.4
    std::vector<SpaceTemplate> spaceTemplates;    // S20, S21: 1..65535 templates, SpaceId = index, append-only for a
                                                  // game's lifetime; space instances come from the world plan (§12.1, S23a)
    bool streaming = false;                       // [exists: S24] the resident chunk set, Simulated, arrivals (§12.3)
    int maxSimulationIslands = 4;                 // [exists: S24] IslandLimitEvent above it (§12.3)
    bool hardIslandLimit = false;                 // [exists: S24] true: requestArrival returns false beyond the limit
    int maxPlayers = 8;                           // [planned: S33]
    bool clientPush = true;                       // [exists: S29b] clients push host bodies with PushImpulse (§11);
                                                  // the host's value reaches clients in JoinAccept / Resync
    PhysicsConfig physics;                        // [exists: S28a] capacities, gravity, Jolt's job threads, the
                                                  // terrain height fields (bits 16, block 4), cells, the collision
                                                  // sets, PartColliders on/off (§11; validatePhysicsConfig)
    int interpolationDelaySteps = 6;              // S16: RenderPose samples the buffer this far behind (§13.4)
};

// [exists: S20, S21] (engine/world/SpaceTemplate.h; A7): name (unique, non-empty, at most 256 bytes; S21), kind,
// baseSpacing, seaLevel, sizeChunks (open world: a multiple of 16 in 16..512), background (S21), generator and
// fullRadius (S23a; the transitional prototypeHeight hook field of S20 is gone: a hook is a HookGenerator, §12.1);
// validated by validateSpaceTemplates in the World constructor (SAIGA_EXIT_ERROR, every build, D1). S21 (A17): an
// enclosed template has no terrain (its generator has none; phase A refuses one with terrain) and 1..512 chunks; its
// seaLevel and baseSpacing are ignored;
// SpaceTemplate::enclosed(name, sizeChunks = 4) builds one; its chunk range is [0, sizeChunks)^2 as for an open world,
// its authored site's origin the centre of the middle chunk, enclosedOrigin(sizeChunks) = (sizeChunks / 2) * 256 + 128
// m on both axes ((640, 0, 640) for 4 chunks). A template with generator 0 (FlatGenerator) is flat. An empty
// spaceTemplates means one flat default template; a space whose generator has no terrain is flat and draws no terrain
// (World::spaceHasTerrain = Generator::hasTerrain(), A22, E6: the single "has terrain" test; S23a). ambient and fog are
// [S36]: until then the game's PrototypeSettings carry them as run-time settings. A3 (D11): space 0's seed is
// WorldSetup::seed; from S23a the space instances and their seeds come from the plan (§12.1; with FlatGenerator and no
// sites: index >= 1 hashCombine(seed, index), World::spaceSeed). Scenario worlds lower fullRadius to at most 128 m
struct SpaceTemplate                              // S20
{
    std::string name;
    SpaceKind kind = SpaceKind::OpenWorld;        // OpenWorld (height map, sky) or Enclosed (authored scene)
    int baseSpacing = 2;                          // metres: 1 (257 x 257 tiles) or 2 (129 x 129 tiles); game_world: 1
    std::optional<int32_t> seaLevel = 0;          // S20: global water plane in height units, none if empty (§10.9)
    int32_t sizeChunks = 128;                     // S20: the space covers chunks [0, sizeChunks)^2 (128 = 32 km);
                                                  // pyramid, tiles and the region quadtree are bounded by it
    double simulationRadius = 384, fullRadius = 1000;   // §12.3; fullRadius exists from S23a (stamping),
                                                  // simulationRadius from S24 (by 32 m cells)
    double residencyRadius = 0;                   // [exists: S24] the required distance (0: fullRadius)
    double clientPhysicsRadius = 384;             // [exists: S29b] client proxy bodies (§11; finite, > 0; removed
                                                  // beyond it + 16 m); ScenarioWorld lowers it to 128 m
    double terrainEditMargin = 64;                // [exists: S28a] metres of padding of a chunk's collision height
                                                  // range (§11; finite, > 0)
    bool floorPlane = true;                       // [exists: S29a] the collision plane at y = 0 of a terrain-less
                                                  // space (§11; false: none, a level over a void; collisionHash)
    double prefetchMargin = 256;                  // [exists: S24] requested = required + prefetchMargin (§12.3)
    double unloadMargin = 128;                    // [exists: S24] kept = requested + unloadMargin (§12.3)
    // S24 validation (SAIGA_EXIT_ERROR naming template and field): the radii and margins finite, fullRadius and
    // simulationRadius positive, margins >= 0; with WorldConfig::streaming also simulationRadius <= fullRadius and
    // residencyRadius 0 or in [simulationRadius, fullRadius]. Runtime (not saved, not policy): StreamingSettings
    // {maxInFlight = 8, synchronous = false}, World::setStreamingSettings / setStreamingSynchronous
    double interestRadius = 512;                  // S32: replication interest (§13.4); asserts >= clientPhysicsRadius
    double interestMargin = 64;                   // S32: hysteresis of leaving the interest set (§13.4)
    AmbientSettings ambient;                      // §10.7: Vec3 skyColor, groundColor; double intensity
    FogSettings fog;                              // §10.5: Vec3 color; double density, heightFalloff, baseHeight
                                                  // (both in saiga/vulkan/scene/RenderSceneTypes.h, prototype values)
    GeneratorId generator = 0;                    // §12.1 (S23a): WorldSetup::generators; 0 = FlatGenerator
    int farLevels = 0;                            // [exists: S27a] §10.4: far content (0: none; 1..9 and at most
                                                  // ceil(log2(sizeChunks)); open world only); in the network schema
    Vec3 background = Vec3(0.02, 0.02, 0.025);    // S21: the clear color of an enclosed space (linear RGB) until S36
};

struct WorldSetup
{
    uint64_t seed = 1;
    int workerThreads = 1;                        // threads of parallelEach incl. the caller (S08)
    WorldConfig config;
    NetRole role = NetRole::Host;                 // [exists: S16] Host or Client (engine/net/NetIds.h)
    uint8_t localPeer = 0;                        // [exists: S16] == transport->localPeer(); the host is peer 0
    Transport* transport = nullptr;               // S15: null: single player (not owned)
    // The game's registration lists; the engine's lists are always registered first.
    void (*components)(Registry&) = nullptr;      // S07
    void (*events)(EventRegistry&) = nullptr;     // S08
    void (*systems)(SystemList&) = nullptr;       // S08
    void (*classes)(ClassList&) = nullptr;        // S10
    void (*actions)(ActionList&) = nullptr;       // S13: player actions (PlayerAction codes) and held buttons
                                                  // (PlayerInput bits) by name; input.json binds keys to the names,
                                                  // the world API accepts them; codes are saved, never renumbered
    bool profiling = true;                        // S10: step, phase, system timings and counters (§17.1)
    void (*dataTypes)(DataTypeList&) = nullptr;   // S11
    std::string dataDirectory;                    // S11 e.g. SAIGA_PROJECT_SOURCE_DIR "/data/world"
    std::shared_ptr<DataStore> sharedData;        // S11: an already loaded store (worlds of one setup, scenario runs)
    void (*messages)(MessageList&) = nullptr;     // S15
    void (*generators)(GeneratorList&) = nullptr; // [exists: S23a] content generators (FlatGenerator is 0)
    std::shared_ptr<ContentCache> sharedContent;  // [exists: S23a] the cache of plans, prefabs and chunks shared by
                                                  // the worlds of a setup (null: the world's own)
    FarCacheSetup farCache;                       // [exists: S27a] §10.4: the far disk cache {directory, fileSystem,
                                                  // memoryBytes = 256 MiB (the in-memory far bases), maxBytes = 1 GiB};
                                                  // an empty directory and no file system: memory only
    void (*pieceTypes)(PieceTypeList&) = nullptr; // [exists: S30] §12.5: the piece types by ID (name, mesh, box,
                                                  // collider, light, state struct); validated after collisionAssets
    void (*migrations)(MigrationList&) = nullptr; // S11 §15.2
    void (*renderAssets)(World&) = nullptr;       // [exists: S19b] registers meshes and materials by name into the
                                                  // World (world.registerMesh/registerMaterial) at the end of its
                                                  // construction; reads data files; MeshLods built once per process
    void (*collisionAssets)(CollisionAssetList&, const World&) = nullptr;   // [exists: S28a] named collision meshes
                                                  // and setup statics (addStatic), after renderAssets (P15)
    // S13b: constant configuration that is not a data file (a level, a track, a height field), built once per process
    // before the worlds and shared by every world of the setup (scenario runs too); read in configure() and systems
    template <class T> void setContext(std::shared_ptr<const T> context);   // also shared_ptr<T> (stored as const)
};
explicit World::World(const WorldSetup& setup);   // registers engine then game lists, loads the data files
template <class T> const T& World::context() const;   // S13b: a missing context or another type stops the program in
                                                  // every build; the context is not saved and never changes after a
                                                  // world exists

template <class T> void Registry::registerComponent(Replicate mode = Replicate::Never, Saved saved = Saved::Yes);  // S07
                                                  // Saved::No: not saved, rebuilt after loading (RenderPose)
template <class T> void Registry::registerGlobal(Replicate mode);       // S10: added to the world-state entity
template <class T> void Registry::registerSpaceState(Replicate mode);   // S10: added to each space-state entity
template <class T> void MigrationList::add(uint32_t fromVersion, void (*fn)(FieldMap& fields));   // [exists: S11]
void MigrationList::add(const char* typeName, uint32_t fromVersion, void (*fn)(FieldMap& fields));   // removed types
void MigrationList::addRemoved(const char* name, RemovedPolicy policy, const char* replacement = nullptr);
                                                  // DropEntity / DropComponent / Replace with `replacement`
                                                  // (components, classes, nested structs; FieldMap: the JSON fields)

template <class T> void ClassList::add();         // uses T::id and T::name; factory std::make_unique<T>()  [S10]
template <class E> void EventRegistry::add(Replicate mode = Replicate::Never);
void ScenarioList::add(const char* name, std::function<void(ScenarioWorld&)> run, bool localOnly = false);  // [S12]
template <class T> void DataTypeList::add();      // file <dataDirectory>/<snake_case(T::name)>.json  [exists: S11]
template <class M> void MessageList::add(Reliability r, void (*handler)(World&, uint8_t fromPeer, const M&));   // [S15]
void MessageList::addRaw(MessageId id, const char* name, Reliability r, Channel channel,
                         void (*handler)(World&, uint8_t fromPeer, const uint8_t* data, size_t size));   // [S15]
                                                  // M: struct with name, id, visit; handlers run in phase 1  [S15]
```

Meshes and materials are registered by name into the `World` in `WorldSetup::renderAssets` (called once at world
creation): the `World` owns the mesh, material and piece type name tables, assigns the IDs and forwards every
registration to the render sink whenever one is set (also when it is set later), so headless worlds have the same name
tables and saving does not depend on a sink; saves store mesh and piece type names (§15.2). [exists: S19b for meshes and
materials: the data is kept by `shared_ptr<const MeshLods>` (no duplicate for a sink set later), the IDs start at
`kGameReservedIds` (§10.1), a name is registered once (a second registration stops the program in every build).]
Collision geometry does not
come from the sink: named collision meshes and shapes (integer vertices and extents in 1/1024 m) are registered in
`WorldSetup::collisionAssets(CollisionAssetList&, const World&)` [exists: S28a] (`CollisionAssetList::add(const char*
name, const CollisionMeshData&)`; parts box, sphere, capsule, cylinder, convex hull, triangle mesh; validated at the
World's construction, fatal in every build), independent of rendering, so headless hosts have the same shapes;
`Collider::mesh` names them. The World passes itself: a game builds its assets from its context or data files.
`addStatic(space, name, position, rotation)` places setup geometry (a level, a track) as a static body in every World
of the setup, on every peer, never saved. Generated content collides by name: a tier-1 slot mesh or a prefab static
part whose mesh name has a collision asset of the same name gets that shape in its chunk's compound cell (§11; slots
and prefabs unchanged).

### 7.10 Core API

```cpp
class World
{
   public:
    Entity create();
    template <class T, class... C> Entity spawn(const Vec3& position, C&&... initial);   // space 0 [exists: S10]
    template <class T, class... C> Entity spawnIn(SpaceId space, const Vec3& position, C&&... initial);  // [S10]
                                                                    // any space < spaceCount() (S21)
    void moveToSpace(Entity e, SpaceId space, const Vec3& position, const Quat& rotation);  // §7.4 [exists: S21]
    size_t spaceCount() const;                                      // [exists: S21] one per space instance of
                                                                    // the plans (§12.1; S23a: one template can have several)
    double spaceReadiness(SpaceId space, const Vec3& camera, double radius) const;
        // §12.4 [exists: S21, E8]: the one readiness the app reads; S21 the terrain's (TerrainSystem::readiness),
        // S23b: the minimum with the content sets' (ContentRenderSystem::readiness), S27a: and the far nodes'
        // (FarContentSystem::readiness: the installed fraction of the desired nodes within the radius)
    void setFarContentSettings(const FarContentSettings& settings);   // [exists: S27a] §10.4, between steps
    const FarContentSystem& farContent() const;     // [exists: S27a] the far nodes of the view camera's space
    void destroy(Entity e);
    bool alive(Entity e) const;
    template <class T, class... A> void add(Entity e, A&&... args);
    template <class T> void remove(Entity e);
    template <class T> T& get(Entity e);              template <class T> T* tryGet(Entity e);
    template <class T> const T& read(Entity e) const; template <class T> const T* tryRead(Entity e) const;
    template <class T> bool has(Entity e) const;
    template <class... C> View<C...> view();          // in phases 2-5: only `Simulated` entities (§12.3)
    template <class... C> View<C...> viewAll();       // all resident entities
    template <class... C> static ComponentMask mask();
    EventQueues events;
    Rng& random();                    // §8.6
    double time() const; uint64_t stepIndex() const;
    void advance(double frameDt);     // §8.3
    void step(int n = 1);
    void setPaused(bool); void setTimeScale(double); void setWorkerThreads(int n);
    uint64_t hash() const;            // debug and scenario repeat checks (§17.4)
    void stepNetworkOnly();           // engine messages only: receive, owner poses (no extrapolation), phase 6's
                                      // transformSystem, replication / owner state, flush; no game systems, listeners,
                                      // actions or events; stepIndex and the transform flags unchanged (§17.3) [S16]
    std::vector<uint8_t> save() const;                    // §15 [exists: S11]
    LoadResult tryLoad(const std::vector<uint8_t>& data); // rejected: unchanged; hook errors per entity [S11]
    void load(const std::vector<uint8_t>& data);          // tryLoad, fatal unless ok() [S11]
    int addLoadListener(std::function<void(const LoadInfo&)> fn);   // log range of the load, load count [S11]
    uint64_t loadCount() const;                           // [S11]
    std::string dumpJson(Entity e = {}) const;            // all entities if e is invalid [exists: S11]
    std::vector<Entity> queryRadius(SpaceId space, const Vec3& center, double radius,
                                    const ComponentMask& mask = {}) const;            // §9.5 [exists: S09]
    void queryRadius(SpaceId space, const Vec3& center, double radius, const ComponentMask& mask,
                     std::vector<Entity>& out) const;     // reuses out's capacity [S09]
    template <class T> T& global();  template <class T> T& spaceState(SpaceId space);  // §7.8 [exists: S10]
    template <class T> const T& readGlobal() const;
    template <class T> const T& readSpaceState(SpaceId space) const;
    PersistentId makePersistent(Entity e);   // §9.6 [exists: S10]
    void queueAction(const PlayerAction& a); // §9.3 [exists: S10]; on a client a PlayerAction message for an
                                             // owned player (S16)
    void setRenderSink(RenderSink* sink);    // §10.1, §10.3; forwards the registered meshes and materials and creates
                                             // the render instances; null allowed; any time between steps [S19b]
    MeshId registerMesh(const std::string& name, std::shared_ptr<const MeshLods> lods, MaterialId material);
    MaterialId registerMaterial(const std::string& name, const MaterialData& data);   // [S19b] IDs from 256 upward
    MeshId findMesh(const std::string& name) const;   // name tables owned by the World (aliases resolved) [S19b]
    void registerMeshAlias(const std::string& oldName, const std::string& name);       // a renamed mesh [S19b]
    void setRenderMesh(Entity e, const std::string& name);   // RenderInstance's name (a command during a step) [S19b]
    ExtractSystem& extract();                // catchUp, interpolatedPose (§10.3) [S19b]
    PhysicsWorld& physics();                 // §11 [exists: S28a]; queries need reads(SystemResource::Physics)
    bool requestTransition(Entity e, Entity link);   // §12.4 [exists: S21, A7; S24: an arrival, returns bool]: any root
                                                     // (players, vehicles, driver entities); the pose copied
    bool requestArrival(Entity e, SpaceId space, const Vec3& position,
                        std::optional<Quat> rotation = {});   // §12.3, §12.4 [exists: S24]; false: refused (logged)
    bool checkArrival(Entity e, SpaceId space, const Vec3& position, std::string* error) const;   // [exists: S24]
    std::optional<double> arrivalProgress(Entity e) const;   // the island progress of a pending arrival [S24]
    int islandCount() const;                 // the islands of players (§12.3) [S24]
    bool simulated(Entity e) const;          // the Simulated tag [S24]; refreshSimulated(e): re-evaluate its root now
    bool chunkReady(SpaceId space, double x, double z) const;   // requested and resident (true without streaming) [S24]
    bool completeResidency(double timeoutSeconds = 120);   // between steps: the required chunks of every centre [S24]
    ChunkResidency& residency();             // engine-internal (tests, tools) [S24]; StreamingAnchor: a centre tag
    template <class M> void send(uint8_t peer, const M& message);   // §13.6 [exists: S15]; also sendRaw, flushOutbox,
                                             // connectedPeers / peersJoined / peersLeft, netStats
    void setOwner(Entity root, uint8_t peer);   // host; before the entity is replicated (player characters at join);
                                                // no runtime ownership transfer (§13.3) [exists: S16]
    void ownerTeleport(Entity e, const Vec3& p, const Quat& r);    // host; a plain teleport before the spawn or for a
                                                // host-owned root, else teleport + OwnerCommand with the counter [S16]
    void ownerImpulse(Entity e, const Vec3& impulse);               // host [exists: S28a: host-owned roots,
                                                // physics().addImpulse; S29a: host-owned characters (J / mass: the
                                                // vertical part in CharacterBody::velocity, the horizontal part in
                                                // externalVelocity); S29b: a client-owned character through
                                                // OwnerCommand kImpulse (its owner applies it the same way); another
                                                // client-owned root is refused]
    static std::string diff(const World& a, const World& b, int maxLines = 20);  // diffSaves of both saves [S11]
    uint8_t localPeer() const; bool isHost() const;   // [exists: S16] WorldSetup::role / localPeer
    uint8_t ownerOf(Entity e) const;                  // the root's owner (0: host) [S16]
    template <class T> const T& data(const std::string& name) const;   // §14 [exists: S11]; DataError if missing
    template <class T> const T& data(const DataRef<T>& ref) const;     // resolved once per store [S11]
    bool reloadData(std::string& error);                               // entries updated in place [S11]
    double terrainHeight(SpaceId space, double x, double z) const;     // §12.2 [exists: S20]; S21 (A2): 0 in an
                                                                       // enclosed space (its floor plane; the
                                                                       // physics floor equals it, S28a);
                                                                       // S23a: from the space's generator (§12.1)
    Entity resolve(PersistentId id) const;                             // §9.6 [exists: S10]
    template <class... C> View<C...> ownedBy(uint8_t peer);   // §13.3 [exists: S16: one lookup per entity in the
                                                              // cached owner table]
    Profiler& profiler();                    // §17.1 [exists: S10]
    // §12.5 [exists: S30]: placed pieces (host writes as commands; reads const, not in declared systems)
    PieceKey placePiece(SpaceId space, PieceTypeId type, const Vec3& position, const Quat& rotation,
                        uint64_t ownerCharacter);                  // an invalid key: refused by a cap
    void removePiece(PieceKey key);
    template <class State> State pieceState(PieceKey key) const;
    template <class State> void setPieceState(PieceKey key, const State& state);
    void setPieceLight(PieceKey key, bool on);
    std::optional<PieceView> piece(PieceKey key) const;
    void forEachPiece(ChunkId chunk, const std::function<void(const PieceView&)>& fn) const;
    std::vector<PieceKey> piecesInBox(SpaceId space, const Vec3& min, const Vec3& max) const;
    std::vector<PieceKey> pieceNeighbours(PieceKey key) const;
    const PieceTypeList& pieceTypes() const;
};

class EventQueues
{
   public:
    template <class E> void emit(const E& e);
    template <class E> const std::vector<E>& read() const;
};

class SystemList
{
   public:
    void add(Phase phase, const char* name, SystemFn fn, RunOn runOn = RunOn::Host);   // runs in registration order
};

class Rng   // PCG32 (pcg32 of pcg-random.org), engine/core/Rng.h [exists]
{
   public:
    explicit Rng(uint64_t seed = 0, uint64_t stream = 0);   // pcg32_srandom: Rng(42, 54) gives the reference values
    uint32_t nextU32(); uint64_t nextU64();
    double uniform();                                         // [0, 1), 53 bits from two outputs
    double uniform(double a, double b);                       // [a, b): fma(b - a, u, a); b -> largest double < b
    int64_t range(int64_t a, int64_t b);                      // [a, b] inclusive, no modulo bias
    struct State { uint64_t state, increment; };              // saved by the world
    State state() const; void setState(const State&);
};
// No std::*_distribution anywhere in simulation or content code: their results differ between standard libraries.
// Hashing: FNV-1a 64 (engine/core/Hash.h) for seeds, content hashes and world.hash(); never std::hash.
//   fnv1a64Bytes(data, size) and constexpr fnv1a64(string_view) (separate names: fnv1a64(str.c_str(), seed) must
//   not hash seed bytes); Hasher (addU8/U32/U64/I32/I64 as little-endian bytes,
//   addDouble as the bit pattern, addString with its length) [exists]; hashCombine(seed, value) for derived seeds.
```

**Math subset (R-MATH-2)** [exists]: `Vec2/3/4`, `Mat3/4`, `Quat`, `AngleAxis`; `+ - *`, `dot`, `cross`, `norm`,
`normalized`, `cast<T>()`, `transpose`, `inverse`, `block`, `Zero/Ones/Identity`, `UnitX/Y/Z/W`, `setIdentity`,
`isApprox` (Eigen semantics and default precision), `cwiseProduct/Min/Max`, `Matrix *=` (scalar and square matrix);
`Quat` `* *= inverse conjugate normalized slerp matrix() isApprox angularDistance`; `AngleAxis` (double, `angle()`,
`axis()`, `toRotationMatrix()`, `Quat(aa)`, `AngleAxis(q)`). Double helpers in `EigenGLMInterface.h` (templates
restricted to double scalars, so float arguments keep using the float functions and Eigen expressions are not
ambiguous): `createTRSmatrix(Vec3 or Vec4, Quat, Vec3 or Vec4)`, `lookAt(Vec3, Vec3, Vec3)` (asserts on
`eye == center` and on `up` parallel to the view direction), `make_quat(Mat3 or Mat4)`,
`quat_cast(Mat3 or Mat4)` (normalized). Added in S05: tiny-eigen tests in `tests/test_core_tiny_eigen.cpp`, tests of the
subset and the double helpers in `tests/test_core_math_functions.cpp` (run with tiny-eigen in CI; with Eigen built and
run locally with the "Eigen backend check" of AGENTS.md). For the S05 additions tiny-eigen rejects at compile time
what Eigen rejects: `isApprox`/`cwise*` need the same scalar type and dimensions and both matrices or both arrays, the
double helpers check the argument shapes (`RowsAtCompileTime`/`ColsAtCompileTime`, Eigen's names),
`AngleAxis` uses its axis as given (like Eigen, also in `toRotationMatrix()`); `UnitX/Y/Z/W`/`Unit(i)` are for column
vectors only (Eigen also allows row vectors; like Eigen the index of `Unit(i)` is not checked in release builds).
In general tiny-eigen accepts more than Eigen (e.g. mixed float/double arithmetic such as `Vec3 + vec3`, and
tiny-eigen-only API like `Quaternion::FromAngleAxis`), so a tiny-eigen build does not prove that code compiles with
Eigen; only the Eigen backend check does. Float overloads with Eigen expressions as arguments can be ambiguous (`vec3`/`vec4`,
`mat3`/`mat4` overloads); pass concrete types.

### 7.11 Not in the ECS

Archetypes, groups, automatic scheduling, observers, runtime-defined component types, relations beyond `Parent`,
generic change detection (only the `Transform` flags), access declarations per system.

## 8. Simulation

### 8.1 One step [exists: S08 (phases, systems, commands after every phase)]

| Phase | Work | Runs on |
|---|---|---|
| 1 Input | local input and received messages (client actions, owner commands, §13.3) in (peer, sequence) order within a receive round (across rounds only per channel and reliability) -> components; each handler's commands are applied before the next handler; S16: spawns, destroys, hierarchy and component changes apply as one unit each, every snapshot goes to the interpolation buffers, then a client applies the newest complete snapshot and slews its host clock; S21: then `spaceTransitionSystem` (host) completes the previous step's `PendingTransition`s | all peers (each for what it owns) |
| 2 Events | `behaviourEventSystem` delivers the previous step's `DamageEvent`, `InteractEvent`, `ContactEvent` to `GameObject` handlers | host |
| 3 Behaviour | `behaviourSystem`: `GameObject::update` for objects whose tick is due (§8.4) | host |
| 4 Gameplay | engine and game systems in registration order (player control; the kinematic mover for entities without `CharacterBody`; S21: the optional `spaceLinkSystem`, registered by the game) | per system (`RunOn`) |
| 5 Physics | owner poses in (S16: `ownerPoseSystem`, host), then `physicsSystem` [exists: S28a]: the structural log (bodies removed at once, (re)created in log order), the collision sets (worlds without streaming), per body in entity order the space, frozen / held state, game moves, kinematic targets, velocity pushes and RigidBody field changes, Jolt's update per space in `SpaceId` order, the write-back of active dynamic bodies in entity order, kinematic children, sorted contacts -> `ContactEvent`s; then `character_physics` [exists: S29a]: the characters this peer owns in entity order (§11) | host; clients consume the log, keep their collision sets and move their own characters |
| 6 Transform | hierarchy, spatial grid, chunk membership | all |
| 7 Streaming | S24 (streaming worlds): the residency update (centres, requests, unloads, the pool's completions applied), the `Simulated` evaluation, then stamping (§12.3; S23a's `chunk_stamp` alone without streaming). Before phase 1 of a streaming world the step-start refresh when the centres changed between steps and the evaluation of the changes made between steps (G5); phase 1's `spaceTransitionSystem` completes arrivals whose island is resident | all |
| 8 Extract | changed transforms -> `RenderSink` (§10.3); host: replication (§13.4); owners: owner-authoritative state (§13.3); structural log consumed. S16: after the phase's systems and their flush the World calls the replication (host) or the owner state and the `Ping` (clients), then the interpolation system (`RenderPose`); the game's phase-8 systems run before them (they are registered after the engine's), and only these calls can abort after the bookkeeping was staged | all |

Commands are applied after every phase; events of this step become readable in the next step. Terrain and piece
edits apply at the flush of the phase that requested them (between steps: immediately) (§12.2, §11);
clients apply received live modifications in phase 1. S22: phase 8 (host) sends the ordered host state list
(`Replication::hostStateList`: the terrain modifications of the step and of the edits between steps; S23b: the
`TombstoneModification`s, a tombstone appended to the last entry if that is one of the same space with fewer than 4096
entries)
after the component changes, also at the `stepNetworkOnly` commit point; the list is cleared when the step commits
(also without peers) and kept by an aborted step.

### 8.2 Registration [exists: S08; declared systems and the parallel schedule: S26c]

```cpp
void registerEngineSystems(SystemList& s)
{
    s.add(Phase::Input, "space_transition", spaceTransitionSystem, RunOn::Host);   // S21 (A8): first; after the
        // received messages of phase 1; revalidates (a child, a state entity, a target out of range: removed with a log
        // line), moveToSpace, SpaceTransitionEvent, removes PendingTransition (a command)
    s.add(Phase::Transform, "transform", transformSystem, RunOn::Both);   // S08: hierarchy, changed list
    s.add(Phase::Events, "behaviour_events", behaviourEventSystem);       // S10
    s.add(Phase::Behaviour, "behaviour", behaviourSystem);                // S10
    s.add(Phase::Gameplay, "player_control", playerControlSystem, RunOn::Both);   // S10: PlayerInput -> intent
    s.add(Phase::Gameplay, "character_move", characterMoveSystem, RunOn::Both);
        // S10: kinematic, phase 4 (position += desiredVelocity * dt; y = terrain height, 0 before S20). S29a (C3): it
        // stays the kinematic mover (§11's cheaper mover for many creatures) for entities without CharacterBody
        // (declared reads<CharacterBody>()); characters move in phase 5 (character_physics below).
    s.add(Phase::Transform, "spatial_grid", spatialGridSystem, RunOn::Both);   // S09: §9.5
    s.add(Phase::Transform, "tick", tickSystem, RunOn::Both);                  // S10: §8.4, after the grid
    // S24: registered by the World constructor with WorldConfig::streaming (as chunk_stamp), in this order, before
    // chunk_stamp: s.add(Phase::Streaming, "streaming", streamingSystem, RunOn::Both);
    //           s.add(Phase::Streaming, "simulation", simulationSystem, RunOn::Both);
    s.add(Phase::Physics, "owner_pose", ownerPoseSystem, RunOn::Host);         // S16: §13.3, owners' states in
    s.add(Phase::Physics, "physics", physicsSystem, RunOn::Both);              // S28a: §11, exclusive
    s.add(Phase::Physics, "character_physics", characterPhysicsSystem, RunOn::Both);   // S29a: exclusive (it mutates
        // Jolt), after physics: the characters this peer owns (ownedBy), in entity order (§11)
    // ...
}
```

- `RunOn::Host` (default), `RunOn::Client`, `RunOn::Both`. Systems that run `GameObject` code are serial. S16:
  `World::runStep` filters by the role (the host runs `Host` and `Both`, a client `Client` and `Both`); the engine's
  `behaviour_events`, `behaviour` and `owner_pose` are `Host`, `player_control` and `character_move` `Both` over
  `ownedBy(localPeer)`, `transform`, `spatial_grid` and `tick` `Both` (ticking only computes the due flags; the
  `update` calls are in the `Host` behaviour system).
- Systems that write `OwnerAuthoritative` components iterate `world.ownedBy<...>(localPeer)` (R-NET-2). Player control
  (input -> `CharacterIntent`) and the movers are such `RunOn::Both` systems, never `GameObject::update`, so they run
  on the owning peer.

**Declared systems and the parallel schedule** [exists: S26c] (`world/SystemAccess.h`, `SystemSchedule.h`,
`SystemTask.h`, `ecs/AccessCheck.h`; `docs/stages/S26c_parallel_scheduler.plan.md`):

```cpp
s.add(Phase::Gameplay, "character_move", characterMoveSystem, RunOn::Both,
      SystemAccess().view<Transform, const CharacterIntent>()          // as written in world.view / ownedBy
          .reads(SystemResource::Terrain).reads(SystemResource::Residency).writes(SystemResource::Residency));
```

- `SystemAccess`: `view<C...>()` (`const C` reads, `C` writes), `reads<C...>()` / `writes<C...>()` (`read` / `get`
  outside the views), `reads(SystemResource)` / `writes(SystemResource)`. Resources: `Random` (`random()`, write),
  `Terrain` (`terrainHeight`, `terrainSample`, `terrainEdits()`, read), `SpatialGrid` (`queryRadius`, `forEachWithin`,
  read), `Outbox` (`send`, write), `Residency` (`chunkReady`, `spaceHasTerrain`, const `residency()`: read;
  `residency()`: write), `Globals` (the state-entity lookup of `global`, `readGlobal`, `spaceState`, `readSpaceState`,
  read; the component itself is declared as usual), `Physics` [exists: S28a] (`physics()` queries: `raycast`,
  `overlapSphere`, `collisionReady`, read; Jolt is mutated only by the exclusive physics system, at flushes and in
  phase 7; `addImpulse` / `setVelocity` write `RigidBody` and need `writes<RigidBody>()`, no resource). A write
  conflicts with every other access to the same component or
  resource; reads overlap. Not declared (a level never changes them): `alive`, `has`, `valid`, `ownerOf` / `ownedBy`
  (the cache is rebuilt before each level), `events.read`, `context`, `localPeer`, `isHost`, `stepDt`, `stepIndex`,
  `resolve`, the const `registry()`. `tierOnePosition` needs `Terrain` (read): a re-snapped instance samples the
  terrain.
- **Levels** (`World::schedule(phase)`, built at the end of the constructor for both roles, `RunOn` filtered): runs of
  consecutive systems, monotone in registration order. An exclusive system is a level of its own; a declared system
  joins the current level if it conflicts with none of its systems and the level is not exclusive, otherwise it opens a
  new one. Never hoisted above an earlier system: the replay order of routed calls is observable (pending events are
  hashed in emit order, the destroy order sets the free list, `remove<T>` then `add<T>` is legal only in that order).
- **Execution** (`World::setParallelSchedule`, `WorldSetup::parallelSchedule`, default on): with workers and the flag a
  level of two or more systems is one `parallelFor` with one chunk per system; otherwise the systems run in registration
  order (and a system's `parallelEach` may then use the whole pool). Either way a declared system runs with its `SystemTask` and `AccessCheck` installed, so routing and validation
  are the same with 1 thread. Counter `schedule.levels` (levels run concurrently per step); the systems' times reach the
  profiler after the level in registration order.
- **Routed calls**: `add`, `remove`, `destroy`, `events.emit` and `recordOrRun` inside a declared system are deferred
  as commands that make the original call; after the level they are replayed on the main thread (tasks in registration
  order, calls in recording order), so their record-time checks run as in the serial order and the commands and events
  land in serial order.
- **Exclusive-only** (a fatal `SAIGA_EXIT_ERROR` in every build: "<op> in the declared system <name>: register it
  exclusive"): `create`, `spawn`, `makePersistent`, `editTerrain`, `tombstone`, `moveToSpace`, `requestTransition`,
  `requestArrival`, `setOwner`, `ownerTeleport`, `reparentNow`, `setRenderMesh`, `queueAction`, `subtree`, `unloadNow`,
  `reloadChunkNow`, `loadSpaceNow`, `unloadSpaceNow`, `refreshSimulated`, `sendRaw`, `flushOutbox`, `onTerrainChanged`,
  `contentHash`, `hash`, and the escape hatches (non-const `registry()`, `profiler()`, `terrain()`, `structuralLog()`,
  `spatialGrid()`, `replication()`, `extract()`, `simulationSet()`, `chunkStore()`, `entityUnloading()`,
  `saveDirectory()`, the `...ForUpdate()` accessors). The public data members (`hierarchyOrder`, `tickPlayerCells`,
  ...) are exclusive-only by documentation.
- **Validation** (`SAIGA_ASSERTS`): every view (`World::view`, `viewAll`, `ownedBy`, `Registry::view`), `get` /
  `tryGet` (write), `read` / `tryRead` (read; S26c: `read` no longer goes through `get`) and resource call is checked
  against the declaration, also on the workers of the system's `parallelEach` chunks. Message: "<system>: view writes
  Health, not declared (SystemAccess::view<Health>)". A process-wide count of installed accesses lets the checks skip
  the thread-local lookup while no declared system runs (one relaxed load in exclusive systems).
- **`parallelEach` inside a level**: only in a level that runs concurrently (workers, the flag on, two or more
  systems) a system's `parallelEach` is nested and runs on its thread; there the task counts its own `parallelEach` depth
  (its loop runs nested on its thread), so another system of the level may still call `random()` or `emit`; elsewhere
  the global depth applies, which the workers of a fanned-out `parallelEach` see.
- Declared in S26c: `player_control`, `character_move`, `world_time`; flight's `flightDemoPilot`, `flightModel`,
  `driverPose`; racing's `racingDemoPilot`, `vehicle`, `driverPose` and (S28b, phase 5 after `physics`) `vehicleVisual`, `lapTimer`; the platformer's `characterController`.
  The other engine systems, `platformerInteract`, `space_link` and `game_world`'s `lampPolicy` are exclusive. The games
  run their world on the parallel schedule with `--world-threads N` (`EngineAppSetup::worldWorkerThreads`; its default 0 keeps
  `WorldSetup::workerThreads`, whose default is 1).

### 8.3 Application and main loop [exists: S13; `World::advance` and `step`: S08]

Implementation (S13, `engine/app/`): `EngineApp`, `EngineAppSetup`, `AppOptions`, `parseCommandLine`, `engineMain`,
`runGameScenarios`, `InputMap`, `registerAppTools` (`quit`, `app_status`, `set_input`). Differences to the sketch below:
the `RenderScene` frame (`saiga/vulkan/scene/`; S13 wrapped the forward renderer's frame, since S17 its own HDR frame
on a `VulkanRenderer` subclass, driven by `renderFrame`, no `MainLoop`; `RenderScene::forwardRenderer()` is removed and
the prototype renderers take `init(VulkanBase&, const RenderingFormats&, ...)` with `RenderScene::formats()` and
`setOutputLinear(sceneWritesLinear(), preExposure())` in their transfer); `createVulkanDevice(VulkanWindow&, VulkanParameters, framesInFlight) ->
std::unique_ptr<VulkanDevice>` (headless is a `HeadlessWindow`, the device owns the surface; `VulkanRenderer` uses it);
`--headless --no-render` runs without a device; the app's frame and GPU numbers are separate profilers (`frame`: one
sample per frame loop; `gpu`: one per completed GPU frame, matched by timeline value) that `get_profile` and
`measure_performance` report next to the step profile; `GameRenderHooks::passTimes` replaces `frameTimes`/`passName`;
the input map writes the local player only when the input is not neutral (an agent's `set_component` stays), moves are
relative to the camera's heading; `set_input` is a virtual device. ESC quits, G toggles ImGui, F12 saves
`screenshot.png`; S19c: F1-F4 select the debug UI's tabs, ` the console, Pause pauses (§17.1); S36: F5 Lighting; S19d: F6
Entities.

S14 (`docs/stages/S14_engine_mcp_tools.plan.md`): the camera hold (`EngineApp::cameraHeldByTool`, `holdCamera`,
`releaseCamera`): `set_camera` / `move_camera` take the app camera from the game; a game that drives the camera (the
tech demos' chase cameras) skips its update while held, renders from `camera()` and resets its own camera on the
release edge (`HeldCamera` in `samples/games/common/GameEngine.h`; S19b: the app ignores the game's `setViewCamera`
while held and calls `EngineAppSetup::onCameraReleased`, `HeldCamera` is gone); relative input moves follow a held
camera.
`restartFrameClock()` after a blocking tool call (`run_scenario`), so the next frame's dt is not the blocked time. The
app's load listener neutralizes the local player's `PlayerInput` (`move`, `heldButtons`) after every load (device
input is transient). `run_scenario` does not replace the live world (the sketch below): it runs the scenario in its own
worlds and brings the end state back as a snapshot (§16.2).

S25: `--save <dir>` (`EngineAppSetup::saveDirectory`, `saveCommitIntervalSeconds` 300, `saveSync`): `engineMain` opens
the directory after the game's start (`EngineApp::openSaveDirectory`; an open error stops the game), the app commits
and waits at quit (`EngineApp::finishSave`: `run()`'s end or the destructor) and closes it. Games keep their entity
handles from the start: after an open that replaces the world they re-find them like after `load_snapshot`.

S16b (`docs/stages/S16b_coop_demos.plan.md`): **co-op in one process**, `--coop [delay]` (`AppOptions::coop`,
`coopDelay` 0..30, default 2; a following argument that is not an integer is not consumed; not with `--scenarios` or
`--benchmark`; `EngineAppSetup::checkOptions` lets a game adjust the parsed options, the tech demos clamp the delay to 8
with `--demo`). The app creates a hidden host world (peer 0) and a client world (peer 1, the host's data store) over a
`LoopbackTransport` pair with that delay and owns the transports (the client world is destroyed first, then the host,
then the transports); `app.world()` is the client world (rendered, input, MCP), `EngineApp::hostWorld()` the host
(nullptr without `--coop`), `startWorld()` the world a game spawns its start state in (the host with `--coop`, else
`world()`), `coop()`. Stepping: one accumulator, the host's; each frame `World::stepsForAdvance(frameDt)` (the time
scale, the cap and the dropped-step rule of `advance` without stepping) gives the step count and `stepAll(n)` runs host
one step, client one step, n times (also the `--demo` prewarm and the step tool), so the client never gets several host
steps in one round and one-step pulses survive; the client's accumulator follows the host's (`alpha`). The join policy
is the game's (R-MECH-1): `EngineAppSetup::onPeerJoined(app, host, peer)` / `onPeerLeft`, called from a host step
listener for the peers of that step's `peersJoined()` / `peersLeft()` (scenario worlds do not run it);
`destroyOwnedBy(host, peer)` (`engine/gameplay/DestroyOwnedBy.h`) destroys a leaving peer's roots. The client's local
player: while there is none the app takes the entity with `Player.peer == localPeer()` (it arrives 1 + delay steps
after the join step) and drops a dead one (a `Resync` destroys the replicas and spawns them again); `setLocalPlayer`
asserts a player of another peer with `--coop`; the load listener's fallback uses `localPeer()`. `app_status` has a
`coop` block (both step counts, the client peer, the delay, the host's dropped steps).

The engine has its own main loop in `EngineApp` (`engine/app/EngineApp.h`); it does not use saiga's `MainLoop`,
`StandaloneWindow` or `VulkanForwardRenderer` (they stay for the other samples, §0). `EngineApp` owns:

- the window: saiga's GLFW `VulkanWindow` subclass, used only for the surface, the size and events (none when headless);
- the Vulkan instance and device: the creation code is factored out of `VulkanRenderer`'s constructor into a function
  (`createVulkanDevice(VulkanWindow* window /* nullptr: headless */, parameters) -> VulkanBase`) that `EngineApp` calls;
- the `RenderScene` (§10.1): **S13 creates its frame shell** (swap chain or offscreen images, frame synchronization,
  one MSAA color + reversed-Z depth pass, ImGui, screenshots); S17 adds the HDR frame, S18 and S19 the scene content;
- the `World`, the `McpServer` and the camera: a `Glfw_Camera<PerspectiveCamera>` (WASD and mouse) until S35 replaces
  it with the camera rig;
- the **input map** (`engine/app/InputMap.h`): devices (keyboard, mouse; gamepad from S35) are mapped to named actions
  (buttons) and axes by a per-game data file (`data/<game>/input.json`; rebinding writes a user copy,
  `input.<game>.user.json` in the working directory). Game code and `PlayerInput`/`PlayerAction` see only actions and
  axes. S13 implements keyboard and mouse, S35 gamepads.

`main` fills `EngineAppSetup` from the command line (`--headless`, `--no-render` (headless without a device),
`--benchmark <name>` (the names of `EngineAppSetup::benchmarks`), `--screenshot <file>` after `--screenshot-frame N`
frames (default 60; not with `--no-render`), `--width/--height`, `--validation`, `--no-vsync`, `--tonemap identity|aces`
and `--exposure x` (S17: `EngineAppSetup::render.toneMap` / `exposure`; also in the debug UI's Engine tab),
`--stats` (the debug UI starts on its Performance tab; `SAIGA_DEBUG_TAB=<n>` on tab n),
`--mcp-port N` (0: off),
`--data <dir>` (default: the source tree's `data/<name>`, else `data/<name>` in the working directory), the game's own
flags, `--scenarios [filter]`: run the game's scenarios with
their variants headless, print the failures and their count, exit with 0 if at least one scenario ran and all pass,
else 1; a filter that matches no scenario prints `no scenarios matched` and fails, §17.2) and `SAIGA_MCP_PORT`; there
is no `config.ini`.

- **One frame** (`EngineApp::frame()`):
  1. poll window events and input (GLFW; nothing when headless);
  2. `mcp.poll()` (tool handlers run between steps);
  3. frame time: `steady_clock`, or the fixed `dt` given to `runFrames` (headless tests are deterministic); the
     terrain stream time of the previous frame (S20: its `completeView` at a complete point or in the benchmark mode,
     §12.2) is subtracted, so a complete point pauses the simulation clock and causes no catch-up steps; S22:
     `EngineApp::setFixedFrameTime(dt)` (> 0) makes the worlds advance by exactly dt per frame also inside `run()` (the
     terraform benchmark: one step per frame), while the frame statistics, the fps counter and the input keep the wall
     clock;
  4. apply look input to the camera immediately (no step latency; the prototype camera before S35, the rig of §10.6
     after);
  5. `world.advance(frameDt)`;
  6. render [exists: S19b]: the extract's catch-up (`ExtractSystem::catchUp`, §10.3), the game's
     `GameRenderHooks::beforeRender(app, alpha)` (the camera from `interpolatedPose` with `setViewCamera`, cosmetic
     instances, the prototype's settings and time), then the sink's `setInterpolation(world.alpha())` and `setCamera`
     with the view camera, then `RenderScene::renderFrame`, which records and submits the frame (ImGui
     included) and presents (no game callbacks in the recording; before S19b the game's `transfer` hook set the camera
     and the demos' meshes drew in the `render` hook). Skipped when rendering is disabled or no frame can be presented
     (`beforeRender` is not called with `--no-render`); frame callbacks registered with `onFrameRendered` run after each
     rendered frame (screenshots, measurements).
- **The host never stalls the session on rendering**: when no frame can be presented (minimized window, swap chain
  unavailable, loading screen, shader compilation), the loop keeps calling `mcp.poll()` and `world.advance()` at least
  at the step rate; rendering work during a transition is budgeted per frame. The dropped-backlog count is a host
  statistic visible to clients. Test: a headless `EngineApp` with rendering disabled still advances.

S19b (`docs/stages/S19b_extract_render_sink.plan.md`): **the view camera** is one double camera, `EngineApp::setViewCamera
(SpaceId, Vec3 position, Quat rotation, double fovy, bool snap = false) -> bool` (`ViewCamera`, `viewCamera()`): the
camera of the next rendered frame, used as is (games set it every frame in `beforeRender`; `snap` is for later
consumers such as the S35 rig). While a tool holds the camera the app ignores the game's calls and returns false (the
games need no branch); `releaseCamera` calls `EngineAppSetup::onCameraReleased` on the release edge (the chase cameras'
`reset()`). `set_camera` / `move_camera` write it through `setViewCameraByTool(..., hold = true)` (the ±1e6 m range
stays; positions are kept in double); `game_set_camera`, `game_set_settings`' `fovy` and `game_world`'s walk mode are
tool writes without a hold (`WorldMcpContext::getCamera` / `setCamera`, set by `game_world`). The free camera (no local
player) turns with the GLFW camera's mouse look and integrates its motion in double. `app.camera()` is `const
PerspectiveCamera&` derived from it (the input map's heading, old GUI code). The app owns the World's
`VulkanRenderSink` (set before `init`; with `--coop` the client world's only) and removes it before the scene goes.

```cpp
struct GameRenderHooks                                        // [exists: S19b]
{
    std::function<void(EngineApp&)> init;                     // after the device and the sink exist (game GPU state:
                                                              // setPrototypeEnvironment, the tree sets, level geometry)
    std::function<void(EngineApp&)> shutdown;                 // after the device is idle (destroy it)
    std::function<void(EngineApp&, double alpha)> beforeRender;   // after the catch-up, before recording; not with
                                                              // --no-render (S19b; transfer, render, passNames and
                                                              // passTimes are removed)
    std::function<void()> gui;
};
// groundHeight (benchmark paths) was planned here until S20; the benchmark reads the height field itself, the hook
// never existed
struct EngineAppSetup
{
    WorldSetup world;
    bool headless = false;                                    // no window, offscreen images, no input
    int width = 1600, height = 900;
    bool vsync = true, validation = false;
    RenderSceneParameters render;                             // MSAA samples (S13), tone map, exposure (S17)
    void (*scenarios)(ScenarioList&) = nullptr;               // for run_scenario
    void (*gameTools)(McpServer&, EngineApp&) = nullptr;      // game_* tools
    GameRenderHooks renderHooks;                              // S19b: init, shutdown, beforeRender, gui
    std::function<void(EngineApp&)> onCameraReleased;         // S19b: the tool's camera hold ended
    int mcpPort = 8765;                                       // 0: no MCP
};
class EngineApp   // engine/app/EngineApp.h
{
   public:
    explicit EngineApp(const EngineAppSetup& setup);
    ~EngineApp();                                             // waits for the device, then destroys in order
    int run();                                                // until quit; returns the exit code
    void runFrames(int count, double dt);                     // fixed frame time (tests, benchmarks)
    void setFixedFrameTime(double dt);                        // S22: worlds advance by dt per frame (0: measured)
    void quit();
    World& world(); McpServer& mcp(); PerspectiveCamera& camera(); VulkanBase& device();
    RenderScene& scene();                                     // frame shell from S13
    void frame();                                             // one iteration of the loop
    void onFrameRendered(std::function<bool()> callback);     // return true to remove it
    void setRenderingEnabled(bool enabled);                   // false: steps and MCP continue, no frames rendered
    // run_scenario (S14): runs in its own scenario worlds; the end state comes back as a snapshot (§16.2)
};
// main: parse the command line (above), fill EngineAppSetup, EngineApp app(setup); return app.run();
// RenderScene frame shell (S13), src/saiga/vulkan/scene/RenderScene.h:
//   RenderingFormats formats() const;   // for the prototype pipelines (MSAA, reversed-Z)
//   void requestScreenshot(std::function<void(const TemplatedImage<ucvec4>&)> callback);
//   void renderFrame(const std::function<void(vk::CommandBuffer)>& transfer,
//                    const std::function<void(vk::CommandBuffer)>& render, const std::function<void()>& gui);
// The prototype WorldRenderer::init changes to (VulkanBase&, const RenderingFormats&, const WorldParameters&) in S13.
```
- `World::advance(frameDt)`: accumulator += `frameDt * timeScale`; runs whole steps, at most 4; then drops the remaining
  backlog (`accumulator = min(accumulator, 0.999 * dt)`, counted in `droppedSteps()`), so `alpha = accumulator / dt` is
  in [0, 1). When paused: no steps. `world.step(n)` runs exactly n steps (also when paused). A NaN frame time is
  ignored, +inf counts as a long frame. [exists: S08]

### 8.4 Ticking game objects [exists: S10]

- `behaviourSystem` (phase 3) calls `update(dtSinceLastTick)` (seconds, double) for objects with `sinceTick >=
  tickInterval` (both seconds; a tolerance of 1e-9 s, so six steps of 1/60 s make 0.1 s), in the dense order of the
  `Behaviour` pool. Policy (R-MECH-1), by grid-cell rings around the players (decided in S10 instead of distances):
  `struct TickPolicy { double ringSize = 32; int nearRing = 1, midRing = 6; double midInterval = 0.1, farInterval =
  0.5; };` in `WorldConfig`. The x/z plane is divided into `ringSize` cells; the ring of an object is the Chebyshev
  distance in cells between its cell and the nearest player's cell in its space: `<= nearRing` every step (3 x 3 cells,
  96 m), `<= midRing` every `midInterval` (13 x 13 cells, about 200 m), else `farInterval` (also without a player in the
  space). A class overrides the rings and intervals with `virtual const TickPolicy* tickPolicy() const { return
  nullptr; }` (the cell size is always the world's); players and objects with `Behaviour::alwaysTickEveryStep` tick
  every step (the flag is read by `behaviourSystem`, not folded into `tickInterval`, so clearing it takes effect at
  once). The first tick of a spawned object is staggered by `Behaviour::tickOffset = (hashCombine(0, index) %
  1024) / 1024.0 * tickInterval` (it ticks when `sinceTick + tickOffset` reaches the interval; `update` gets the real
  `sinceTick`).
- `tickSystem` (phase 6, after the grid) keeps the sorted player cells: when they change (a player crossed a cell
  border, joined or left) every object is re-evaluated, otherwise only the objects of the changed list; `spawn`
  evaluates the new object at once. Exact and deterministic (no round-robin delay); cost per step is the moved objects
  (the S10 benchmark: 10^4 objects 0.09 ms per step with a standing player, 0.21 ms re-tiering all every step).
- `ScenarioWorld` ticks every object every step unless `w.enableDistanceTicking()`.

### 8.5 Threading [exists: S06 (JobPool); streaming pool: S20; parallel schedule: S26c; network thread: S33]

| Thread(s) | Work |
|---|---|
| main | steps (exclusive systems; S26c: the levels' routed calls and profiler times), extract, render recording, MCP |
| frame `JobPool` (`setWorkerThreads`, the caller participates) | `parallelEach`; S26c: the declared systems of a level (one chunk per system, §8.2); per-frame `JobPool::parallelFor` jobs (pose evaluation, extract) |
| Jolt's `JobSystemThreadPool` [exists: S28a, P5] (per World, created on the first update; the caller participates, so its size is the world's worker count, `PhysicsConfig::jobThreads` overrides it; `JobSystemSingleThreaded` for 1) | Jolt's update in the exclusive physics system (the frame `JobPool` is idle meanwhile); no `JobPool` adapter |
| streaming pool (2-3 low-priority workers; S20: per `World`, owned by `TerrainSystem`) | chunk and region generation, terrain tiles / pyramids / grass masks (S20), terrain meshing, file IO, compression |
| network thread | socket IO only, queues to and from the main thread |
| audio (S47) | device callback / mixing; reads a lock-free command queue filled by the main thread, writes no components |

`StreamingPool` (`engine/core/StreamingPool.h`) [exists: S20] (A14, D8): created on the first request (a world whose app
never streams starts no threads), best-effort low priority; `submit(job, priority, completion)` (lower first, FIFO among
equal priorities), `cancel(id)` (a queued job is dropped, a running one sees its `cancelled` flag and reports
`done(true)`), `drain()` on the main thread (the completions in finishing order; a job's exception is rethrown there),
`runOneOnCaller()` (the caller helps, `completeView`), `waitIdle` / `waitIdleFor`. Jobs capture copies (the height
source, the layout), never the World or a store. S24 (G16): the residency's jobs share the pool (required chunks
`-100000 + d` before everything, prefetch chunks `50000 + d` after the visual tiles and before the masks; the visual
pyramid and the content render sets 0, tiles `1..8008`, masks `100000 + d`); phase 7 drains the pool (every completion,
also the visual ones: main thread, outside `parallelEach`). `TerrainStore`'s mutation rule: the main thread, never
inside `parallelEach` (phase 7 pins tiles inside a step).

`JobPool` (`engine/core/JobPool.h`) [exists]: `JobPool(int workerThreads)`, `setWorkerThreads`, `parallelFor(int64_t
begin, int64_t end, int64_t chunk, fn(chunkBegin, chunkEnd))`. The chunk boundaries are fixed (they never depend on the
thread count, only the assignment of chunks to threads does); the caller takes chunks too; with 0 workers or nested
inside a chunk of the same pool the chunks run serially in order (a chunk of another pool calls the pool normally);
calls from different threads are serialized, except nested calls (two chunks of one job that call the pool again run
their nested chunks at the same time); pools that call each other in a cycle from different threads deadlock and are not
allowed; an exception of a chunk is rethrown in the caller (the remaining chunks are skipped from the moment a thread
sees the failure, best effort); more than INT64_MAX chunks throw `std::length_error`. saiga's `ThreadPool` is not used.

### 8.6 Determinism [exists: S08 (world.random(), fixed dt, deterministic commands, events and parallelEach)]

**Only scenarios are reproducible**: the same build and the same scenario (seed, scripted inputs) give the same
result on every run in `ScenarioWorld`, so tests never flake. `ScenarioWorld` runs headless with a fixed `dt`, a fixed
worker thread count (default 1) and synchronous chunk loading (§12.3; S24: `World::setStreamingSynchronous(true)` on
every world it creates; every simulation-visible rule reads the requested set, never pool timing or the unload
hysteresis, G7). Ensured by: fixed `dt`; one PCG32 stream
`world.random()` seeded from the world seed (its state is saved); deterministic iteration (§7.5), commands and events;
`parallelEach` without cross-entity effects. S26c: the parallel schedule gives the same result as the serial order
with any number of threads (levels monotone in registration order, routed calls replayed in registration order); the
Repeat variant compares the serial order (run 1) with the parallel schedule at max(3, the setup's threads) (run 2;
`ScenarioOptions::compareSchedules`, default on; with `varyThreads` run 1 uses 1 thread, so the thread counts differ
and run 2 still runs levels concurrently). Log lines of concurrent systems may interleave: logs are diagnostics,
not state (not saved, not hashed). S28a: Jolt is deterministic for one binary and one call order; the engine calls it
in a fixed order (log order, entity order, `ChunkId` order for colliders, `SpaceId` order for updates, sorted contacts
and query results), and the Repeat variant of the physics scenarios compares 1 and 3 threads (equal, also
`PhysicsSaves.ThreadCountIndependent`). The SaveLoad variant of physics scenarios runs without `strictContinuation`
(bodies, sleeping and contact caches start fresh after a load).

The live game is **not** required to be reproducible: the frame rate, streaming timing and the worker thread count
may change results, and nothing at run time depends on it (clients receive state from the host, §13). A loaded save
restores all saved state but does not continue bit-identically (§15.2). Content generation is a separate requirement:
it is identical on every machine and compiler (R-CONTENT-1), because clients generate chunks themselves and worlds
regenerate chunks after patches.

## 9. World and game objects

### 9.1 Coordinates

- Simulation in double world coordinates of its space (R-MATH-1); Jolt in double precision (positions `RVec3`; Jolt
  computes rotations and velocities in float internally, we store them as double).
- Render data of tier 1/1p and terrain is float relative to its chunk or region origin; rendering is camera relative
  (§10.1).
- Precision [exists: S18]: the offset of a region or chunk (`origin - cameraPosition`) is computed in double and stored
  as two floats, hi = float(offset) and lo = float(offset - hi); a vertex is placed at `((local + hi) + lo) + rotated
  mesh vertex` without reassociation (`precise`). local and hi nearly cancel (their difference is exact), so the error is
  half an ulp of the local position (about 0.5 mm at 8-16 km from the region origin). A single float offset would add
  half an ulp of the offset, which moves with the camera: near content of a large region would step in about 1-2 mm
  increments (`VulkanSceneContent.Precision` fails without lo).

### 9.2 GameObject [exists: S10]

```cpp
class GameObject
{
   public:
    virtual ~GameObject() = default;
    virtual void configure() {}                  // const configuration (data files); on spawn, load, replication
    virtual void onSpawn() {}                    // host, on spawn only; initial components are already present
    virtual void onLoad() {}                     // host, after loading or chunk reload: rebuilds `cache`
    virtual void onCatchUp(double elapsedSeconds) {}   // host, after a chunk reload (§9.6); game policy
    virtual void onReplicatedSpawn() {}          // client: rebuilds `cache` from replicated components only
    virtual void onReplicatedDestroy() {}        // client: cosmetic reaction
    virtual void update(double dtSinceLastTick) {}
    virtual void onDamage(const DamageEvent&) {}
    virtual void onInteract(const InteractEvent&) {}
    virtual void onContact(const ContactEvent&) {}
    virtual void onDestroy() {}                  // host; not called when the entity is unloaded (§9.6)
    virtual const TickPolicy* tickPolicy() const { return nullptr; }   // §8.4

    Entity entity() const;
    World& world();
    template <class T> const T& read() const;
    template <class T> T& write();
    template <class T, class... A> void add(A&&...);
    template <class T> void remove();
    template <class T, class... C> Entity spawn(const Vec3& position, C&&... initial);   // in this object's space
    template <class T, class... C> Entity spawnIn(SpaceId space, const Vec3& position, C&&... initial);
    void destroy(Entity e);   // destroy() without argument destroys this object's entity
    void destroy();
    const Transform& transform() const;
    Transform& transformWrite();
};
```

- Optional per entity, owned by the `Behaviour` component (`std::unique_ptr<GameObject>`, `classId`, `tickInterval`,
  `sinceTick`, `tickOffset`, `alwaysSimulate`, `alwaysTickEveryStep`; `visit` covers all but the pointer; the object is recreated
  through its factory).
  `tickInterval` is recomputed in phase 6 from the grid-cell rings around the players (§8.4; `ScenarioWorld`: all
  objects tick every step).
- S10 implementation (`engine/gameplay/`): `GameObject.h` (the class; `entity()`, `world()`, `read/write/has/add/
  remove<T>`, `spawn`, `spawnIn`, `destroy`, `transform()`, `transformWrite()`), `Behaviour.h` (the component and
  `World::spawn`/`spawnIn`), `ClassList.h` (`add<T>`, IDs contiguous like components: `EngineClass` 0..63, game classes
  from `kFirstGameClass` = 64; names unique; `find(name)` for the world API), `TickPolicy.h`, `Systems.h`.
  `spawn<T>(position, initial...)`: between steps at once; during a step the entity is reserved and returned, the rest
  is a command (dropped if the entity is destroyed earlier in the same flush): `Transform` position, `Behaviour` with
  the object from the factory, the initial components, the tick interval, `configure()`, `onSpawn()` (skipped if
  `configure` destroyed the entity). `Behaviour` and `Persistent` cannot be added with `add` (compile error).
  `destroy` calls `onDestroy()` of the entity and its descendants (children first, while all components are present)
  before any component is removed; a hook may destroy other entities, itself (no second `onDestroy`) or spawn new ones
  (loot). Destroys requested by `onDestroy` hooks are queued and applied after the current destroy, iteratively (no
  recursion per chained destroy). After the hooks the descendants are collected again: entities a hook attached to a
  doomed parent are destroyed with it, without their own `onDestroy` (a hook that keeps respawning children cannot
  loop); an entity a hook released from the cascade (e.g. removed its `Parent`) lives on and gets `onDestroy` again on
  its real destroy. A game object stays valid while one of its hooks runs, also if the hook destroys its entity or
  removes its `Behaviour` (it is released when no hook runs). An exception in `onDestroy` aborts the destroy (nothing
  is destroyed; a later destroy calls the hooks again); an exception in `configure`, `onSpawn` or an initial add
  destroys the half-spawned entity (without `onDestroy`) before it propagates. Two deferred adds of a component, or
  removes of a missing one, are refused when applied in every build (hooks see the state before the flush). During a flush, operations on an entity reserved later in the
  same phase follow its activation (appended to the commands); so does `add<Parent>` with such a parent. `remove<Behaviour>` drops the object without
  `onDestroy`. C++ `spawn<T>` adds the initial components before `configure`/`onSpawn` (a hook that adds one of them
  again asserts: check `has<T>()`); the world API's `spawn` applies them after `onSpawn`, merged into components the
  object added itself. The first tick of a spawned object is staggered by
  `Behaviour::tickOffset`; `update` always gets the real time since the last update. `behaviourEventSystem` skips dead targets,
  entities without a game object and entities without `Simulated`.
- The player's `GameObject` holds only host-side logic (damage, inventory, quests); movement is a system (§8.2).
- Game-specific events reach game objects through the game's own systems, which call methods of the game's own
  subclasses; the engine `GameObject` is not changed for game events.

### 9.3 Engine gameplay basics [exists: S10]

| Type | Fields | Replicate |
|---|---|---|
| `Player` | `uint8_t peer; uint64_t characterId; double moveSpeed = 5` (player characters; used by ticking, streaming, interest, ownership). `peer` is a session slot; `characterId` != 0 is random, created with the character file and stored in it (before S33 set by the game; in `ScenarioWorld::spawnPlayer` numbered 1, 2, ...; from S33 created by the client with its character file and sent on join); everything that names a player across sessions (piece owner, game references) stores `characterId`, never a peer index | Host |
| `Health` | `double hp, maxHp` | Host |
| `PlayerInput` | `Vec3 move; Quat look; uint32_t heldButtons` (latest wins) | OwnerAuthoritative |
| `PlayerAction` (message) | `Entity player; uint32_t action; Vec3 aim`: one-shot actions, reliable, delivered in phase 1 in (peer, sequence) order as `ActionEvent` on the host, exactly once; on the host queued locally; from S16 a client's `queueAction` sends `PlayerActionMessage {NetId player; action; aim}` (only for players it owns), the host's handler drops and counts actions for players the sender does not own and queues the others with (sender, sequence): an `ActionEvent` in the next step | – |
| `ActionEvent` | `Entity player; uint32_t action; Vec3 aim` | Never |
| `CharacterIntent` | `Vec3 desiredVelocity; Entity target; double jumpSpeed` (computed on each peer; S29a: `jumpSpeed` > 0 jumps in this step, consumed by the physics mover; a held character, C9, keeps it and jumps in the step the hold ends) | Never |
| `CharacterBody` | §11 (S29a: the settings and the written-back state of a character on Jolt's `CharacterVirtual`) | OwnerAuthoritative |
| `Transform` | §7.4 | OwnerAuthoritative |
| `DamageEvent` | `Entity target, source; double amount` | Never |
| `InteractEvent` | `Entity target, actor; uint32_t action` | Never |
| `ContactEvent` | `Entity a, b; Vec3 point, normal` | Never |

`ContactEvent` [exists: S28a, P9]: emitted in phase 5 when an entity pair, or an entity and a world collider (terrain,
floor, cell, setup static: `b` is `Entity{}`), starts touching: once per pair, not per Jolt sub-shape (a box sliding
over a compound or across height-field triangles emits one event; Jolt's sleep-caused removals keep the pair), in the
order of (a, b) with `a.index < b.index` and world colliders after entities; `point` a contact point in world
coordinates, `normal` from a to b; sensors (`CollisionLayer::Trigger`) produce it too; readable in the next step.
"Still touching" is a query. The touching state is derived: it starts empty after a load, a chunk reload of the
entity, an unfreeze and a rebuild of the collider it touches, so a resting contact fires once more there. S29a: the
inner body of a character is an entity body here, so a dynamic body hitting a character and a character entering a
sensor produce events; a character's own collisions with the world (and with kinematic or static bodies: Jolt skips
kinematic-vs-non-dynamic pairs) are not events (its ground, `CharacterBody::ground` / `groundEntity`, is the "still
touching" query).

Flat terrain (before S20) is the plane y = 0.

Engine system `playerControlSystem` (phase 4, `RunOn::Both`, over `ownedBy<const Player, const PlayerInput,
CharacterIntent>`): `desiredVelocity = move * Player::moveSpeed` (a `move` longer than 1 is shortened to 1; NaN gives 0);
games add their own control systems for actions.

S10 implementation: the components in `engine/components/` (`Player.h`, `Health.h` (default 100/100), `PlayerInput.h`,
`CharacterIntent.h`), the events in `engine/world/Events.h` (`EngineEvent` 0..3), `PlayerAction` in
`engine/gameplay/PlayerAction.h`. `world.queueAction(action)` (the player must be alive with a `Player`) queues with
the player's peer and a sequence number; at the start of the next step the queue becomes pending `ActionEvent`s in
(peer, sequence) order, readable in that step (an aborted step keeps them like other events); the queue is part of
the hash. `characterMoveSystem` (phase 4) moves entities with a non-zero `desiredVelocity` and does not write idle ones; y is
the entity's space's `terrainHeight` (S20; 0 in a space without terrain). In a space with terrain an idle entity is
written only when its y differs from `terrainHeight` (S20, e.g. after a spawn or an edit; without terrain the idle rule
is unchanged). S24 (G11): in a streaming world it writes nothing for an entity whose current or destination chunk is
not requested and resident on this peer (positions clamped to the space's chunk range; `moverHolds`). S29a: it skips
entities with `CharacterBody` (the physics mover of §11 moves them) and takes the writable `Transform` only when it
writes. The physics mover's velocity rule (C5 of the S29 plan): after `UpdateGroundVelocity`, `base = groundVelocity`
when on ground and not moving away from it (`velocity.y - ground.y < 0.1`), else `(0, velocity.y, 0)`; a jump sets
`base.y = (onGround ? ground.y : 0) + jumpSpeed`; `v = base + gravity · gravityFactor · dt + desiredVelocity.xz +
externalVelocity` (S29b: written back without the step's gravity as `CharacterBody::moveVelocity`, so a standing
character's is zero; zero while frozen or held); acceleration, air control and the jump policy are the game's (what it puts into the intent).

### 9.4 Classes decide, systems execute

Game systems that read events check `world.simulated(target)` before acting on a frozen target (the engine's
`behaviourEventSystem` does; S24, §12.3).

`update` writes intent; movement, physics, damage, replication and rendering are systems over all entities.
Reusable mechanics (telegraphed attacks, projectiles, summons, status effects) are components plus systems.

| Situation | Use |
|---|---|
| Unique or state-machine-heavy behavior (boss, quest NPC, player logic) | `GameObject` subclass, state in `<Name>State` |
| Many similar simple objects (projectiles, props) | components + system |
| Reusable mechanic | component + system |
| Numerous static content | tier 1; player-built: tier 1p |

### 9.5 Spatial grid [exists: S09]

Uniform 32 m grid per space, updated in phase 6 for changed transforms. `queryRadius` returns entities sorted by entity
index (deterministic). Used for ticking, gameplay queries and replication interest.

S09 implementation (`engine/world/SpatialGrid.h`, `SpatialGridSystem.h`): square cells of 32 m in x and z (columns, y
is not divided), per space a hash map from the cell to its items `{Entity, position}`; per entity index the cell and
the slot in it (swap-and-pop removal). `spatialGridSystem` (phase 6, after `transformSystem`) reads its own structural
log consumer (created entities enter, destroyed ones leave, in log order) and the changed list (an update without a
cell change only rewrites the stored position); idle entities cost nothing. `queryRadius` tests the Euclidean distance
in 3D (boundary included) against the position stored at the last phase 6: an entity moved since is found at its old
position, one created since is not found until then (reserved entities never); destroyed entities are never returned
(stale handles are filtered by `alive`); it visits the cells of the radius' square, or every occupied cell of the space
if those are fewer; a negative or NaN radius finds nothing, non-finite positions are never found. `mask` defaults to no
requirement; `Simulated` is not required. Queries only read and are allowed
in `parallelEach`. Engine-internal `world.forEachWithin(space, center, radius, mask, fn(Entity, gridPosition))` is the
unsorted form for order-insensitive callers (S16 interest, the world API): it reports the stored position the decision
was made with, so distances (hysteresis, nearest player) use the same state. The grid is derived data (not saved, not hashed); `rebuildSpatialGrid(world)` (engine-internal)
rebuilds it from all entities (S11 `load`). World-state entities (S10) are excluded.

### 9.6 Far from players: persistence and simulation policy [exists: S10 (PersistentId), S24 (Simulated), S25 (unloading)]

Stages: the `PersistentId` type in S07 (`engine/ecs/PersistentId.h`); `Persistent`, `makePersistent` and `resolve` in
S10; unloading and the rest of this section in S25.

S10 implementation: `Persistent {PersistentId persistentId}` (engine component, `Replicate::Host`); `makePersistent`
returns the existing ID or assigns the next counter value (between steps the component is added at once, during a step
at the flush; the counter is part of the hash). The World keeps the ID -> entity index in `add`, `remove` and `destroy`
of `Persistent` (not from the structural log: resolve is then current between steps); `resolve` returns `Entity{}`
for a destroyed entity (also after its slot is reused). `add<Persistent>` does not compile (use `makePersistent`);
`Persistent` is read-only through `get`, `tryGet` and views. During a step `makePersistent` is idempotent (a second call
in the same phase returns the pending ID) and accepts entities reserved in the step (a fresh `spawn`).

- Player entities of connected players are never unloaded by chunk unloading (leaving players: §13.7). Entities with
  `Behaviour::alwaysSimulate` (game decides: world events, important NPCs) keep ticking while their chunk is resident,
  even outside the simulation radius; they do not keep chunks loaded. [exists: S24] "resident" is "requested and
  resident" (`chunkReady`, G7: the unload hysteresis does not keep it simulated); un-freezing calls no `onCatchUp`
  (`sinceTick` continues; S25's reload calls it). When their chunk unloads they unload like every
  other entity; a game that needs traveling NPCs far from players moves them abstractly (policy, R-MECH-1).
- [exists: S25] **Unloading** (worlds with `WorldConfig::streaming` on the host only, G18: without streaming nothing
  unloads): every unloadable root whose chunk (the `ChunkId` of its `Transform` position, clamped to the space) is not
  `residency().kept` (beyond the kept distance of every current centre: a pure predicate, so the hysteresis band needs
  no history) is serialized with its descendants into an **entity group** of that chunk and removed by the
  engine-internal `unload` command (`World::unloadNow`): no `onDestroy`, the structural log's removal records are
  flagged `unloaded`, slots freed, the `Persistent` index entries removed (`resolve` is `Entity{}` while stored), the
  game objects deleted without hooks; replication sends `Despawn` per entity (the client removes it without
  `onReplicatedDestroy`), none for a bound NetId. **One unload pass in phase 7** (`chunkEntitySystem`, after
  `chunk_stamp`; deviation from the earlier phase-6 pending list, G19 of the S25 plan): the candidates are the roots of
  chunks whose kept coverage flipped to 0 (`onKeptChanged`), the roots moved or created since the last pass, the roots
  whose exclusion ended (a removed `Player`, `PendingTransition`, `NetOwner`, `Parent`), every root after a load or
  open; in root entity-index order, one command each (a root spawned or flung far from players unloads in the same
  step's phase 7). The accumulated state is consumed by the last command at the flush (an aborted phase loses nothing).
- **Never unloaded**: a group with a `Player` (player entities stay in the world-state file until S33), a root owned
  by a client (`NetOwner` of another peer: its owner simulates it), a group with an entity that has
  `PendingTransition`, state entities, a subtree above 65536 entities (logged). `alwaysSimulate` does not prevent it.
- **Group form** (format 1, `engine/save/EntityGroup.h`): the unload step, the entity count, the group's
  `PersistentId`s (checked at loads without decoding) and the saved component blocks in component ID order (the `COMP`
  form). `Entity` fields inside the group are written as `Entity{local + 1, 0}` (one `EntityFieldVisitor` maps them in
  place on the live value and back: no copy), every other `Entity` value as `Entity{}` (counted: `droppedReferences`);
  use `PersistentId` for references that survive unloading. The schema table number is stored next to the bytes.
- **Reload** when the chunk becomes ready (requested and resident; a chunk whose groups are only on disk becomes
  `Resident` only with them read: the residency part `PartStored`): in the step-start hook (after S24's refresh,
  between steps: the entities of an arrival's island exist before the phase 1 that completes it) and in
  `chunkEntitySystem` before its unload pass, in `ChunkId` order. `GroupLoader` validates then commits each group on
  the staging core shared with the world loader (types mapped by the group's schema table: lazy migration, `Removed`
  policies; local indices, `Parent` only to an earlier entity, known classes, the chunk's space, `PersistentId`s not in
  use); a group that fails is kept (logged, `failedGroups`) and retried at the next reload. The groups of one chunk are
  created at free slots, then in passes over all their game objects: `configure()`, `onLoad()` (load rules), then
  `onCatchUp(elapsed)` with `elapsed = (step - unloadStep) * dt` (no load rules, like `onSpawn`); `onSpawn` is not
  called; a throwing hook removes its entity with its descendants without hooks (`reloadHookErrors`). Reloaded entities
  are created entities (S24's `evaluateCreated` sets their `Simulated` flag). A reload consumes the groups: an entity
  is in the world-state file or in one record of a commit, never both (G4).
- The stored groups are part of `save()` (`EGRP`, §15.1) and of `world.hash()` (§17.4).

## 10. Rendering

### 10.1 RenderScene [exists: S13 frame shell, S17 HDR frame, S18 instances, S19a prototype passes, S20 terrain]

The interface between the engine and `saiga_vulkan`; knows meshes, materials, regions and instances, not entities. Class
`RenderScene` in `src/saiga/vulkan/scene/RenderScene.h`, value types (`MeshLods`, `MaterialData`, `StaticInstance`,
`DynamicPose`, `RenderSceneParameters`, `EnvironmentState`, `LightData`, `TerrainTileData`, `TerrainPyramidData`, `GrassMaskData`, `MeshId`, `MaterialId` and the handle types)
in `src/saiga/vulkan/scene/RenderSceneTypes.h`; `ChunkId`/`RegionId` from `saiga_core`. Constructed with
`RenderScene(VulkanWindow&, const VulkanParameters&, const RenderSceneParameters&)` (S17 keeps the S13 constructor
instead of `(VulkanBase&, VulkanWindow*, ...)`: its `VulkanRenderer` creates the device; a `HeadlessWindow` gives
offscreen images); it owns the swap chain or offscreen images, frame synchronization, the HDR targets, all passes and
ImGui (§10.5); it replaces `VulkanForwardRenderer` for engine apps.

The frame API [exists: S17] (the frame is an internal `VulkanRenderer` subclass in `RenderScene.cpp`, which shares the
command buffers, submit, ImGui frame, screenshots and `selectSampleCount` with the forward renderer):

```cpp
enum class ToneMap : uint8_t { Identity, Aces };          // Identity: clay mode (display values, no exposure)
struct RenderSceneParameters { int msaaSamples = 4; vec4 clearColor; bool imgui = true;
                               ToneMap toneMap = ToneMap::Identity; float exposure = 1;
                               float nearPlane = 0.1f;                       // S18: the camera's near plane
                               uint32_t vertexCapacity, indexCapacity, staticInstanceCapacity, dynamicCapacity;
                                                           // S18: initial capacities in elements (grown when needed,
                                                           // storage buffers up to maxStorageBufferRange)
                               uint64_t storageBufferLimit = 0; uint32_t workGroupLimit = 0;
                                                           // S18: lower limits for tests (0: the device's)
                               bool allowMultiDrawIndirect = true; };        // S18: false draws bucket by bucket
bool renderFrame(const Callback& transfer, const Callback& render, const std::function<void()>& gui);
RenderingFormats formats() const;      // the scene pass: R16G16B16A16 float, D32 (reversed-Z), the sample count
vk::Format colorFormat() const;        // the output (swap chain / offscreen image)
void setToneMap(ToneMap); void setExposure(float);       // from the next frame (latched at renderFrame's start)
ToneMap toneMap() const; float exposure() const;         // the latched values (exposure 1 with Identity)
bool sceneWritesLinear() const;        // toneMap() != Identity
float preExposure() const;             // the previous frame's effective exposure (1 after Identity; this frame's after
                                       // a change by more than a factor of 16)
void requestScreenshot(VulkanRenderer::ScreenshotCallback); void setImguiVisible(bool);
bool takeGpuFrameTimes(FrameTimes&); static const std::vector<const char*>& gpuSectionNames();
                                       // transfer, cull (S18), depth, depth.terrain (S19a), scene, scene.terrain,
                                       // scene.instances, scene.grass, scene.sky (S19a), resolve, post, imgui; the
                                       // dotted names are sub-sections (consecutive ALL_COMMANDS marks inside the pass)
const FrameTimes& lastGpuFrameTimes() const;   // S19a: the newest frame takeGpuFrameTimes returned
```

**Pre-exposure contract** (S17): while `sceneWritesLinear()` every scene shader writes linear radiance multiplied by
`preExposure()` and clamps only negatives (the sky's sun glow above 1 reaches the tone map); the clear value is
`linear(clearColor) * preExposure()`; post scales by `exposure / preExposure`, so an exposure change shows in the next
frame without a flash. Otherwise (Identity) the scene shaders write display values clamped to [0, 1] (their own sRGB
encoding, as the clay prototype). The prototype (`finalColor` in `shading.glsl`, `WorldUniforms::shading.w`) and the
demos (`mesh.frag`) took it through `WorldRenderer::setOutputLinear(bool, float)` / `MeshRenderer::setOutputLinear`
(S19a: the prototype's shaders read it from `RenderScene`'s frame, `setOutputLinear` of `WorldRenderer` is gone; S19b:
the demos' meshes are instances, `MeshRenderer` and `mesh.frag` are gone).

The scene content [exists: S18] (types in `RenderSceneTypes.h`; explicit IDs, asserted free and with unique names: the
`World`'s name tables assign them in S19's `RenderSink`, S30's generated meshes take IDs from the top of the range;
ID 0 is none; main thread; the calls take effect in the next `renderFrame`):

```cpp
void addMaterial(MaterialId id, const std::string& name, const MaterialData& data);              // §10.8
void setMaterial(MaterialId id, const MaterialData& data);  // a class change (alphaMask, twoSided, pipelineClass)
                                                            // rebuilds the bucket layout
void addMesh(MeshId id, const std::string& name, const MeshLods& lods, MaterialId material);
                            // 1..4 LODs, non-decreasing endDistance (asserted; equal: an empty LOD, never
                            // selected); one material; MeshLods::farCompensate (S27a: the far size compensation
                            // of far-managed instances, a bit of the mesh record); the impostor LOD: MeshLods::impostor
                            // (S27c, §10.4: it starts at the last LOD's end, finite and below its endDistance)
void setMeshLodDistances(MeshId id, const std::vector<float>& endDistances, float boundsPadding);
                            // S19a: rewrites only the mesh record (same LOD count; no geometry upload, no bucket
                            // rebuild); the sets keep their unpadded AABB and largest scale, so their bounds follow
uint16_t reserveIds(SceneIdKind kind, uint32_t count);   // S19a: IDs of the game range 1 .. kGameReservedIds - 1
                            // (RenderSceneTypes.h, 256) for content the game registers directly on the scene (the
                            // prototype's tree meshes and material, "prototype/" names; S19b: level geometry); the
                            // World's name tables assign from kGameReservedIds upward, S30 from the top
void setPalette(const std::vector<PaletteEntry>& palette); // at most 4096 entries (one palette per game)
InstanceSetHandle addInstanceSet(const RegionId& region, const std::vector<StaticInstance>& instances,
                                 uint32_t capacity = 0);   // tier 1, 1p, far; capacity >= size (0: size); the
                                                           // meshes must be registered (asserted)
void updateInstances(InstanceSetHandle set, uint32_t first, const std::vector<StaticInstance>& instances);
                                                           // first + size <= capacity (appends up to it)
void removeInstance(InstanceSetHandle set, uint32_t index);         // tombstone (scale 0)
void removeInstanceSet(InstanceSetHandle set);                      // chunk or region unloaded
// S30 (simplified): a piece set is rebuilt wholesale on a change (PieceRenderSystem: one set per chunk beside the content
// set in the same region); partial updates of piece sets are deferred
MeshId addGeneratedMesh(RegionId region, const MeshLods& lods, MaterialId material);   // [deferred: S30] merged far meshes
void removeGeneratedMesh(MeshId mesh);                                                 // [deferred: S30]
InstanceHandle addDynamic(MeshId mesh);                    // drawn after its first setDynamic
void setDynamic(InstanceHandle h, const ChunkId& chunk, const DynamicPose& prev, const DynamicPose& curr,
                uint32_t boneOffset = 0);                  // poses relative to the chunk; boneOffset unused
void removeDynamic(InstanceHandle h);
void setCamera(SpaceId space, const Vec3& position, const Quat& rotation, double fovy);   // double; fovy in radians;
                            // looks along -z; aspect from size(), nearPlane from the parameters (reversed-Z, infinite
                            // far); nothing is culled or drawn before the first setCamera; S19a: also from the
                            // transfer callback (the frame being recorded uses it, the matrices follow at once)
void setInterpolation(float alpha);
void setSpaceSettings(SpaceId space, const SpaceRenderSettings& settings);   // [exists: S21] (A12) SpaceRenderSettings
                            // {bool openWorld; vec3 background} (RenderSceneTypes.h); the camera space's settings decide
                            // the frame: an enclosed space draws no terrain, grass, water or sky (a terrain set of it
                            // is ignored), clears to background (linear, through the HDR path; sRGB-encoded in clay
                            // mode); S36: lit by the environment's enclosed values (the template's ambient and EV100,
                            // §10.7) or in clay by prototypeStudio() without fog; a space without settings is open
                            // world (S20's frame)
template <typename T> InstancePose<T> interpolatePose(const InstancePose<T>& prev, const InstancePose<T>& curr, T alpha);
                            // RenderSceneTypes.h: the shaders' dynamic pose on the CPU (lerp, slerp with curr negated
                            // if dot < 0, nlerp if dot > 0.9995); DynamicPose = InstancePose<double>
const mat4& viewMatrix() const; const mat4& projectionMatrix() const; mat4 viewProjection() const;
                            // the frame's camera-relative matrices for the game's render callback (one camera for the
                            // shared depth buffer); the view matrix holds only the camera rotation
const RenderStatistics& statistics();    // the newest completed frame, tagged with its frame number
bool takeStatistics(RenderStatistics&);  // every completed frame in frame order (the oldest not taken; at most 16 kept)
void trackMeshStatistics(const std::vector<MeshId>& meshes);  // at most maxTrackedMeshes (16): their per-LOD counts in
                            // RenderStatistics::trackedMeshes, from the next recorded frame (each frame its list)
bool multiDrawIndirect() const;
// S27c (§10.4): the impostors of the meshes with MeshLods::impostor (main thread, outside of renderFrame)
void setImpostor(MeshId mesh, const ImpostorAtlasData& atlas);   // a decoded .impostor file or a bake, uploaded
bool bakeImpostor(MeshId mesh, ImpostorAtlasData& out, std::string& error);   // synchronous, on the device
void deferImpostorBake(MeshId mesh, bool defer);   // a file read in flight: no run-time bake until released
uint64_t impostorSourceHash(MeshId mesh) const;    // of the generating inputs (H14)
const ImpostorStatistics& impostorStatistics();    // layers, meshes ready / pending / reading, bakes, uploads
void setImpostorDebug(bool on);                    // the debug tint per impostor frame
```

```cpp
// [exists: S20] as in RenderSink: setTerrainPyramid, setTerrainTile, removeTerrainTile, setGrassMask,
// removeGrassMask, clearTerrain, patchTerrainTile, patchTerrainPyramid, terrainUploadsPending; plus
// setFoliageTexture(foliageSeed) (S36: replaces S20's setPrototypeEnvironment(settings, seed), whose sun and fog are
// the environment's), terrainAtlasStats, terrainPassStats (TerrainAtlas, TerrainPass, GrassPass in vulkan/scene/)
// [exists: S36a1] setEnvironment, setLightingParameters, lightingStatistics, setLightingDebug, setStudioEnvironment,
// requestProbe; setTime and kEnclosedLighting are removed (the phases and the enclosed light come with the environment)
// [exists: S36b] addLight(chunk, LightData) -> LightHandle, setLight, removeLight (the extract's entity lights), the
// bulk path addLights(chunk, vector<LightData>) -> LightListHandle / removeLights (S30's piece lights, one list per
// chunk), localLights (the CPU table), frameLights, lightClusters, shadowAtlas (statistics, previews, tests)
void setEnvironment(const EnvironmentState& env);   // sun/moon direction and intensity, sky, weather, fog, clouds
// No absolute time reaches a shader: EnvironmentState carries per-effect phases (wind, foliage, flicker) computed in
// double on the CPU modulo each effect's period.
LightHandle addLight(ChunkId chunk, const LightData& light); void setLight(LightHandle, const LightData&);
void removeLight(LightHandle);
```

- **Mesh pool** [exists: S18] (`MeshPool`): one vertex buffer (`MeshVertex`, 28 bytes: position, octahedral normal as
  snorm16x2, the color word, uv) and one index buffer, each sub-allocated per mesh with its own VMA virtual block in
  element units (`SubAllocatedBuffer`; VMA alignments are powers of two, a 28-byte vertex is not; `VmaVirtualBlock`
  forward declared, no VMA include in headers); a GPU table `MeshId -> record` (112 bytes: material, LOD count,
  `bucketBase`, the pipeline class, the sphere and padding, per LOD first index, index count, vertex offset, end
  distance) sized to the highest registered ID: a zeroed record (`lodCount` 0: mesh 0, unregistered IDs) is rejected
  by the count pass. The material buffer (std430 by `MaterialId`) and the palette (§10.8).
- **Storage** [exists: S18] (`InstanceBuffer`): one device buffer of `StaticInstance`s (32 bytes, `static_assert`ed:
  region-relative position (3 x float), rotation (x, y, z, w as two snorm16 pairs, decoded with `unpackSnorm2x16` +
  normalize), uniform scale (float), mesh (uint16), flags (uint16; S27a: bits 0-3 the importance level λ (14 the top
  level: up to the view distance, 15 always: static parts), bit 4 far-managed (`kFarManagedFlag`), the rest 0; flags 0:
  no far rule), `InstanceKey` (uint32: generator slot in the
  upper 8 bits, counter in the lower 24)), sub-allocated like the mesh pool; a set is a contiguous range of `capacity`
  instances with its region, a CPU copy (the source of its uploads), the used size (the highest written index + 1; the
  culling never visits the tail), its bounds (an AABB around its instances' bounding spheres, radius `(sphereRadius +
  boundsPadding) * scale`, from the decoded quaternions, computed on the CPU at `addInstanceSet` and `updateInstances`;
  tombstones keep the bounds) with the largest end distance of its meshes, and a stable offset-table slot. Dynamic
  instances: a CPU array (the source of truth) rewritten every frame into the frame slot's dynamics buffer (80 bytes
  each: prev and curr position and scale, prev and curr rotation as float quaternions, mesh, chunk slot, `boneOffset`;
  free or unset entries carry mesh 0); their chunks' slots come from a reference-counted `ChunkId -> slot` map.
- **Growth** [exists: S18]: an allocation that does not fit creates a new buffer of `max(2x, required)` elements and a
  new block, re-allocates every live range (new offsets), and records in the next frame's transfer one
  `vkCmdCopyBuffer` of the ranges already on the GPU (several growths before a frame copy from the buffer that holds
  the data); the CPU records, the mesh records and the commands' static fields are rewritten; the old buffer goes
  through `deferDelete`. Pending uploads are queued by set (merged ranges) or mesh, not by buffer offset, and recorded
  after the growth copy against the new offsets. Shared tables (mesh records, materials, palette) get a new buffer when
  too small; they, `bucketBase` and the commands' static fields are written only by in-order transfer commands (staging
  copies), never through a host mapping, since frames in flight read them. Per-frame host-visible buffers (offset table,
  work chunks, dynamics, statistics, staging) recreate that frame slot's buffer when too small; the scratch, compacted,
  count, command and bucket-LOD buffers are recreated at frame start when too small (`deferDelete`, no copy). One
  descriptor set per frame slot with every binding (13 storage buffers), rewritten for the frame being recorded. The
  storage buffers are bound whole, so each grows at most to `maxStorageBufferRange` (128 MiB on lavapipe and many
  mobile GPUs: about 4.19M static instances; 4 GiB on desktop GPUs); content that needs more is a fatal error
  (`SAIGA_EXIT_ERROR`, every build: at `addInstanceSet` / `updateInstances` for the static instances, at the next
  frame for the per-frame buffers). The draws use the bucket layout and vertex and index buffers of the frame's
  transfer (a snapshot): content changes in the render callback take effect in the next frame.
  Uploads are recorded in the transfer section after a barrier from the previous frames' reads (vertex, compute,
  indirect) and writes (compute) to the transfer writes, so a range freed and reused between two frames is safe.
- **Offset table** [exists: S18]: rewritten every frame (per frame slot): per slot two `vec4`s, `hi.xyz` = float(origin -
  cameraPosition) (double) with w = 1 valid, `lo.xyz` = the remainder (§9.1); slots of other spaces and free slots are
  written with w = 0, which the count pass rejects. A vertex is placed at `((position + hi) + lo) + rotate(q, vertex *
  scale)` (`placePoint` in `shader/vulkan/scene/instance_common.glsl`, `precise`); the count pass places the sphere
  centre with the same function; dynamics use their chunk's slot the same way. The view matrix contains only the
  camera rotation.
- **Interpolation on the GPU** [exists: S18] for dynamic instances with `alpha`: position and scale linear, the rotation
  on the shorter arc (curr negated when `dot < 0`; slerp, nlerp near `dot = 1`), one GLSL function for the count pass
  and the vertex shader; the camera is interpolated on the CPU in double.
- **Drawing** [exists: S18]: after the game's render callback in the scene pass; one pipeline per class (opaque,
  alpha-masked, two-sided, alpha-masked two-sided) with `formats()`; `instance.vert` reads `compacted[gl_InstanceIndex]`
  -> the instance -> the mesh record -> the material and passes the material and the color word (`flat uint`) to
  `flat.frag`: the flat-color model with a fixed sun and ambient (S36 adds lighting) and the material's emissive;
  `SmoothTextured` renders its base color (no textures); S17's output contract (clay mode: display
  values, clamped, own sRGB encoding; otherwise linear times `preExposure()`).
- The host renders only the space and regions around its own camera; chunks resident only for remote players get no
  GPU uploads.
- Statistics [exists: S18; S27c: five LODs, the fifth (`kImpostorLod`) the impostors, also per tracked mesh]: `struct
  RenderStatistics { uint64_t frame; std::array<uint32_t, 5> instancesPerLod; uint32_t
  terrainNodes, drawCommands, nonEmptyBuckets; std::vector<TrackedMesh> trackedMeshes; };` from the newest completed
  frame (`frame` is RenderScene's frame number): the scan writes `instancesPerLod`, `nonEmptyBuckets` and the per-LOD
  counts of the tracked meshes (`trackMeshStatistics`, at most 16; the frame's list of IDs is written by the host into
  the same buffer, so each frame's statistics carry its list; the scan reads each tracked mesh's `bucketBase` and LOD
  count from the frame's mesh records) into the frame slot's readback buffer (the CPU never decodes buckets with a
  layout that `addMesh` may have changed since); `drawCommands` are the indirect draw calls
  issued (comparable to `ForestRenderer::drawCalls()`); `terrainNodes` from S20. The GPU sections are
  `gpuSectionNames()` with `takeGpuFrameTimes` (no separate pass-name API; S19 adds the passes) (used by §17.5 and
  §17.7).
- Required device feature (asserted): `drawIndirectFirstInstance`; without `multiDrawIndirect` (or with
  `RenderSceneParameters::allowMultiDrawIndirect = false`) draws are issued one by one.
- **Prototype content** [exists: S19a; S20 replaced `setPrototypeTerrain` and the `HeightField` by the
  engine terrain and `setPrototypeEnvironment`, below] (`vulkan/scene/PrototypeWorld.h`, S19a's interface):

```cpp
struct PrototypeSettings { bool terrain, grass, sky, water, depthPrePass /* false */; float albedo /* clay */, wind,
                           terrainLodRange, morphStart, grassRadius, grassCellSize, grassDensity, alphaCutoff;
                           int debugMode; bool flatShading; PrototypeAlbedo colors /* S36, D21 */; };
                                // S36a1c: the sun, ambient and fog fields moved to the environment (§10.7)
void setPrototypeTerrain(std::shared_ptr<const HeightField> heights, const PrototypeSettings& settings,
                         uint32_t foliageSeed);         // outside of renderFrame; WorldParameters::seed (foliage texture)
void setPrototypeSettings(const PrototypeSettings& settings);   // at run time (game_set_settings)
// S19a's setTime(seconds) is removed in S36a1c: the wind phases (trees 1.1, 0.9, 4.0; grass 1.7, 1.3 rad/s, computed
// in double) are EnvironmentState::phases (§10.7); without an environment they are 0
uint32_t packPrototypeFoliageColor(int layer, float ao, float wind);   // the PrototypeFoliage color word
```

  `RenderScene` draws the prototype's terrain (CDLOD) with the water plane (a mode of the terrain draw), the grass and
  the sky in the §10.5 order (terrain, the game's render callback, instances, grass, sky) until S20 replaces them; their
  in-shader fog stays (§10.5). The trees are S18 instance sets the game creates (`PrototypeForest` in
  `vulkan/world/`: `prototypeTreeSets` from `placeTrees`, one set per 256 m chunk (region level 0), deterministic keys;
  one mesh per species with the prototype's LOD distances as end distances and `0.025 * wind` as bounds padding;
  `apply(WorldSettings)` follows the trees toggle, the LOD distances and the wind), not through
  `RenderSink::addInstanceSet`; the `PrototypeFoliage` pipeline class (`prototype_foliage.vert/.frag`: `tree.vert`'s
  wind and `foliage.frag`'s alpha to coverage on `MeshVertex`, the LOD tint from the compacted entry's LOD bits, the
  shading include `prototype_shading.glsl` shared with the grass) needs the foliage texture of
  `setFoliageTexture` (S36a1c; S20: `setPrototypeEnvironment`; S23c, F4: materials of the class can be added and set at
  any time, the frame asserts "PrototypeFoliage instances need the foliage texture of setFoliageTexture" when an
  instance set or a dynamic
  instance draws a mesh of the class and the texture does not exist; a game registers its foliage material with its
  world, whose sink replays it before the render hooks set the environment). Exception to the camera-relative
  rule (the prototype fixture): the foliage rebuilds its float world xz (`position + (hi + lo) + camera.xz`) for the per-tree wind phase
  (valid within the prototype's 8 km). The scene draws read the **lighting block** (set 1, `SceneLighting`, owned by
  `SceneLightingSet` since S36a1b): S36a1c: the environment's light (§10.7) or clay's studio environment (S18's fixed
  light, or `prototypeStudio()` with the foliage texture); one light model (`shadeSurface`), the camera-relative position
  in every fragment (S19a's `SCENE_FOG` variant is gone). `freezeTime` and `freezeCulling` are removed (S19a).
- **Engine side** [exists: S19b]: `RenderInstance {std::string mesh;}` (`engine/components/RenderInstance.h`; a cached
  `MeshId`, not visited) selects what an entity renders, by the name of a mesh registered in the `World` (like `DataRef`:
  `visit` needs no World context, saves keep names, `world.hash()` hashes the name, so it does not depend on the
  registration order). An empty name: tracked by the extract, not drawn (e.g. for
  `interpolatedPose` of a driver entity or a character drawn by cosmetic instances, the platformer hero). Registered `Replicate::HostReliable` (rarely changing; names stay out of the snapshots) and saved. Every write of
  the name goes through `World::renderMeshWritten` (`World::setRenderMesh`, the world API's `set_component` /
  `add_component` / `spawn`, the `add` path, the client's `Spawn` / `ComponentChange` / `Resync` apply): it resolves
  aliases (`World::registerMeshAlias(old, name)`), refuses an unknown name (the API: an error, nothing changes;
  `setRenderMesh`: an assert; the `add` path in every build: logged (`SAIGA_LOG_E`) and kept with the cached ID 0,
  tracked and not drawn until a mesh of that name is registered, which creates the instance) and appends the name
  record (a remove + add pair of `RenderInstance`) when an existing name changes. `get` / `tryGet` and mutable views of
  `RenderInstance` are refused at compile time. Loads resolve the names before the commit (`checkRenderMeshes`, §15)
  and keep an unknown one like the `add` path (cached 0, one log line per load), so a game's own save stays loadable
  and a later `registerMesh` draws the entity.
- **Name tables** [exists: S19b]: the `World` owns the mesh and material tables (`registerMesh(name,
  std::shared_ptr<const MeshLods>, MaterialId)`, `registerMaterial(name, MaterialData)`, `findMesh`, `findMaterial`,
  `meshName`, `renderTableHash()`; §7.10), registered in `WorldSetup::renderAssets` at world creation (games build each
  `MeshLods` once per process and share it by `shared_ptr`). **ID ranges**: content registered directly on
  `RenderScene` (S19a's tree meshes and material, the demos' level geometry; `VulkanRenderSink::scene()`) takes IDs of
  the game range `1 .. kGameReservedIds - 1` through `RenderScene::reserveIds`; the World assigns mesh and material IDs
  from `kGameReservedIds` (256) upward in registration order; S30's generated meshes take the top. The table hash
  (names, IDs, aliases) is what S26's handshake compares (`JoinReject` "render name tables differ"; the host + client
  scenario variant fails on a rejected client).
- `RenderSink` (`engine/sync/RenderSink.h`) is the engine's interface to rendering, implemented by `VulkanRenderSink`
  (`engine/sync/VulkanRenderSink.h`, over `RenderScene`; an identical (ID, name) registration again is a no-op, a
  different one asserts) and `RecordingRenderSink` (headless tests and every scenario world: state (the registered
  names, the live dynamic instances with their last poses, counters) and an opt-in call log, so long scenarios do not
  grow; it never changes the World). `World::setRenderSink(sink)` (any time between steps, null allowed) forwards every
  registration (materials first) and creates the render instances of the existing entities; a replacement or null
  removes the old sink's instances and the extract's structural log consumer:

```cpp
class RenderSink   // engine/sync/RenderSink.h [exists: S19b]; types from saiga/vulkan/scene/RenderSceneTypes.h
{
   public:
    virtual ~RenderSink() = default;
    // IDs are assigned by the World's name tables (§7.10); the World forwards every registration (also those made
    // before the sink was set) with its ID, the sink stores the GPU data under that ID
    virtual void registerMaterial(MaterialId id, const std::string& name, const MaterialData& data) = 0;
    virtual void registerMesh(MeshId id, const std::string& name, std::shared_ptr<const MeshLods> lods,
                              MaterialId material) = 0;
    virtual InstanceSetHandle addInstanceSet(const RegionId& region, const std::vector<StaticInstance>& instances,
                                             uint32_t capacity = 0) = 0;
    virtual void updateInstances(InstanceSetHandle set, uint32_t first, const std::vector<StaticInstance>& v) = 0;
    virtual void removeInstance(InstanceSetHandle set, uint32_t index) = 0;
    virtual void removeInstanceSet(InstanceSetHandle set) = 0;
    virtual InstanceHandle addDynamic(MeshId mesh) = 0;
    virtual void setDynamic(InstanceHandle h, const ChunkId& chunk, const DynamicPose& prev, const DynamicPose& curr,
                            uint32_t boneOffset = 0) = 0;
    virtual void removeDynamic(InstanceHandle h) = 0;
    virtual void setCamera(SpaceId space, const Vec3& position, const Quat& rotation, double fovy) = 0;
    virtual void setInterpolation(float alpha) = 0;
    virtual void setSpaceSettings(SpaceId space, const SpaceRenderSettings& settings) = 0;   // [exists: S21] (A12):
        // forwarded by the World once per SpaceId whenever a sink is set (as the mesh tables): openWorld = kind,
        // background from the template; VulkanRenderSink -> RenderScene::setSpaceSettings, RecordingRenderSink records
    // [deferred: S30] addGeneratedMesh(RegionId, const MeshLods&, MaterialId) -> MeshId, removeGeneratedMesh(MeshId)
    // [exists: S30] addLights(chunk, vector<LightData>) -> LightListHandle, removeLights(LightListHandle): the piece
    // lights of a chunk (VulkanRenderSink -> RenderScene::addLights; RecordingRenderSink keeps the live lists)
    // [exists: S20] (A8, A9, A21): sent only through TerrainSystem's send point. A pyramid of another space or layout
    // starts a new GPU terrain set (D5; the sink drops the old set's tiles and masks itself, no removal calls) and
    // carries the sea level; a set tile or mask is replaced in place; masks leave with the grass
    // radius. Tiles and patches are absolute int32 heights (no per-tile reference, E2): a patch is a sub-rectangle of
    // the tile's (pyramid's) sample grid, copied at the call, queued behind a pending full copy, ignored and counted
    // without a layer or for another space. S22 is the first caller of the patches
    virtual void setTerrainPyramid(SpaceId space, const TerrainPyramidData& pyramid) = 0;
    virtual void setTerrainTile(const RegionId& region, const TerrainTileData& tile) = 0;   // integer heights, level
    virtual void removeTerrainTile(const RegionId& region) = 0;
    virtual void setGrassMask(const ChunkId& chunk, const GrassMaskData& mask) = 0;
    virtual void removeGrassMask(const ChunkId& chunk) = 0;
    virtual void clearTerrain() = 0;                      // E1: the camera's space has no terrain
    virtual void patchTerrainTile(const RegionId& region, int x0, int z0, int w, int h, const int32_t* heights) = 0;
    virtual void patchTerrainPyramid(SpaceId space, int x0, int z0, int w, int h, const int32_t* heights) = 0;
    virtual size_t terrainUploadsPending() const { return 0; }   // E8: bytes sent but not yet recorded
    // [exists: S36a1a] setEnvironment; [exists: S36b] addLight(chunk, LightData), setLight, removeLight (the
    // extract's LightSource lights; RecordingRenderSink keeps the live lights)
    // [exists: S27a] setFarParameters(FarRenderParameters) (the World's FarContentSystem sends the far rules;
    // VulkanRenderSink -> RenderScene::setFarParameters, RecordingRenderSink records the last), staticInstanceLimit()
    // and reserveStaticInstances(count) (RenderScene::staticInstanceLimit / reserveInstances: the far system's
    // effective cap and its reservation)
};
```

- **Content render sets** [exists: S23b] (`engine/content/ContentRenderSystem`, owned by the World): one static instance
  set per chunk (`RegionId{space, 0, x, z}`) with the chunk's tier-1 instances in (slot, counter) order, then the static
  parts of the plan's sites in the chunk (key slot 255, engine reserved; counter = the part's index); no set for a chunk
  with neither; only spaces whose generator has slots or whose plan has static parts get sets. `StaticInstance`s from
  the integers (chunk-relative x / 256, y / 1024, z / 256, exact in float; the yaw quaternion of `ContentConvert`;
  scale / 1024; the mesh through the slot's mesh table and `World::findMesh`, an unknown name logged once per
  (generator, slot, mesh) and drawn at scale 0; key `slot << 24 | counter`); tombstoned keys at scale 0. Who drives
  them is `ContentRenderSettings::centres` (`World::setContentRenderSettings`): `None` (the default: a sink alone builds
  nothing), `View` (`EngineApp`'s rendered world: `TerrainSystem::updateView` / `completeView` run the content part
  also in a space without terrain; the chunks of the camera's space within `fullRadius`, generated on the streaming
  pool (`ContentRenderSettings::setsPerFrame` requests per update, default 4; a request still queued when its set goes is
  cancelled), in `completeView` before it returns: every missing set is requested without the budget and the caller
  runs the pool's jobs with its workers until they are installed, within its deadline (no request after it; the view is
  then incomplete; S23c's 3 km flight radius needed the workers)) or `Players` (`ScenarioWorld`: a pass in phase 8 after the render extract, the chunks within
  `fullRadius` of every `Player` of the world, synchronous; not in `stepNetworkOnly`); a set goes when its chunk is
  more than `fullRadius + 256 m` from every centre (S24 keeps this: the content render sets stay visual, G2). Record changes reach the sink at once
  (`World::onRecordChanged`, also inside `stepNetworkOnly`): another placement version removes the set and requests it
  again; tombstones are diffed (`removeInstance`; a key no longer tombstoned gets `updateInstances` with its original
  instance, re-snapped). A pool result carries the request counter and version it started with and is dropped when
  either changed; tombstones and re-snaps never drop a result (applied before the upload). `RecordingRenderSink` keeps
  each live set's region and full array (`instanceSet`, `instanceSetAt`, which asserts at most one live set per region).
  S27a: in a space with far content (`FarContentSystem::servesSpace`: View, `SpaceTemplate::farLevels > 0`, not a
  streaming client) the View mode builds no sets: the far system's level-0 nodes draw the same instances (flags `16 |
  λ`); `Players` mode and spaces without far content are unchanged (flags 0). The slots' mesh names and their logging
  are `ContentMeshes`, shared with the far system.
- **Far rules** [exists: S27a] (`RenderScene::setFarParameters(FarRenderParameters)`, from the next frame; the
  `FarFrame` uniform block, set 0 binding 15): a far-managed static instance of the main view and the shadow cascades
  is culled beyond `min(V(λ), viewDistance)` (`V(λ) = fullDistance * levelRatio^λ`; λ 14 and 15: the view distance) of
  its origin from the main camera and below `minPixels` of projected diameter, its scale faded over the last
  `fadeBand` of the limit and over `minPixels .. 2 minPixels`, and a compensated mesh's (`MeshLods::farCompensate`, λ <
  15) scale multiplied by `clamp((d / fullDistance)^γ, 1, compensationMax)` (`γ = compensationStrength *
  -log_levelRatio(compensationReferenceKeep) / 2`); the CPU set bounds of such instances grow by `compensationMax`.
  The shadow atlas's faces apply no far rule (a cached face does not depend on the camera). `fullDistance` 0: off.
  Statistics: `farInstances` (drawn far-managed instances of the main view), `farFaded` (in a fade band).
  `reserveInstances(count)`: the static instance buffer's capacity up front (`staticInstanceLimit()`:
  `maxStorageBufferRange / 32`).
- **Grass masks from the generator** [exists: S23b, E3]: a generator space's chunk mask is its `ChunkPlacement::grass`
  at the chunk's effective placement version (S20's single send point; a version change re-requests it); a legacy
  space (`HookGenerator`, the prototype fixture) keeps S20's rule over the level-0 tile with the `HookGenerator`'s exact
  thresholds (none: no grass). Edited chunks: generator spaces AND their generator mask with S20's rule over the merged
  heights (`Generator::grassEditRule`, integer `minNormalYQ16` / `minAboveSeaUnits`; disabled: the generator mask),
  legacy spaces S22's rule alone; a result is dropped if S22's terrain-only revision or (generator spaces) the chunk's
  placement version changed while its job ran (F1: a tombstone of the same version changes neither, so it never drops
  or re-queues a mask). The thresholds are content, no view settings any more (`TerrainViewSettings::grassMinNormalY` /
  `grassMinAboveSea` removed).

### 10.2 Culling [exists: S18 (one view), S36a2 (the shadow cascades' views), S36b (the shadow atlas's faces)]

Prerequisite [done: S17]: `GLSL.cpp` targets Vulkan 1.3 / SPIR-V 1.6 (`setEnvClient`, `setEnvTarget`), with a
test (`VulkanShader.SpirvVersion16`, `.EveryStageFileCompiles`, `.DiscardPipeline`); the device enables
`shaderDemoteToHelperInvocation` (glslang compiles `discard` to `OpDemoteToHelperInvocation` for SPIR-V 1.6).

As implemented in S18 (`SceneCulling`, `shader/vulkan/scene/`), the prototype's `tree_cull.comp` rule generalized:

1. CPU: each instance set of the camera's space: its bounds (camera-relative in double) against the 5 frustum planes and
   its meshes' largest end distance -> visible sets; their used ranges are split into **work chunks** of at most 256
   instances `{first, count, slot}`; the dynamics are chunked with `slot = 0xFFFFFFFF` (each carries its chunk's slot).
   A direct dispatch, one workgroup per chunk, 2D beyond `maxComputeWorkGroupCount[0]` (chunk = y * x-count + x; the
   shaders skip the rest of the last row; beyond the y limit a fatal error).
2. **Count pass** (`instance_count.comp`; invocation i of chunk c handles `chunk.first + i` if `i < chunk.count`; its
   scratch entry is `c * 256 + i`, written "not visible" when rejected and for `i >= chunk.count`, since the scratch
   buffer is reused across frames): rejects tombstones (`scale == 0`), unset or removed dynamics (mesh 0), zeroed mesh
   records, invalid offset entries (w = 0) and instances beyond the mesh's last end distance; distance = |camera -
   the placed sphere centre| (the end distances are not scaled by the instance scale); frustum test of the bounding
   sphere (mesh sphere rotated and scaled, radius `(sphereRadius + boundsPadding) * scale`) against 5 planes (reversed-Z
   with an infinite far plane: no far plane); LOD i = the first with distance <= `endDistance[i]`; dynamics use the
   interpolated pose with the frame's alpha (the vertex shader's function); `atomicAdd` into the count of the bucket
   (view, pipeline class, mesh, LOD) and the returned slot and the bucket are stored in the scratch entry.
3. **Scan** (`bucket_scan.comp`, one workgroup looping over the dense bucket array): bucket offsets, written into
   `instanceCount` and `firstInstance` of each bucket's `VkDrawIndexedIndirectCommand`; the drawn instances per LOD and
   the non-empty buckets into the frame's statistics.
4. **Write pass** (`instance_write.comp`): every invocation reads its scratch entry (no second visibility decision, no
   bucket overflow) and, if visible, writes `uvec2(instance index | 0x80000000 for dynamics, offset slot | LOD << 24)`
   at `firstInstance + slot` (the LOD for S19's foliage tint).
5. **Draw**: buckets are dense, one per (view, existing LOD of a registered mesh), ordered (view, pipeline class, mesh
   registration order, LOD), so each class's buckets are contiguous; one `vkCmdDrawIndexedIndirect` per pipeline class
   and view with `drawCount` = its buckets (split at `maxDrawIndirectCount`), or one per bucket (empty ones too)
   without `multiDrawIndirect`. The counts are a separate buffer, cleared with `vkCmdFillBuffer` each frame; the
   commands keep their static fields (`indexCount`, `firstIndex`, `vertexOffset`), rewritten on a layout change.
   Barriers (sync2): fill -> count -> scan -> write -> draw (`DRAW_INDIRECT` / `INDIRECT_COMMAND_READ`, vertex and
   storage reads; host read of the statistics).

GPU section `cull` (fill, count, scan, write) between `transfer` and `scene`, written every frame (empty without a
camera or instances). Buffers and shaders have a view dimension from the start (`view * bucketsPerView + bucketBase +
lod`); S18 implements one view, the shadow views (S36) add more. The buffers do not preclude Hi-Z occlusion culling
against the previous frame's depth (open option, §21).

**Shadow views** [exists: S36a2]: views 1..4 are the shadow cascades' light-space volumes (`ShadowView` of
`RenderSceneTypes.h`, built by `CascadedShadows`, §10.7): the cascade's xy rectangle in light space, the depth range all
cascades share (D23), a far cap at the receivers' far end and a near cap towards the light (instances: `maxCasterHeight /
sin(max(elevation, minShadowElevationDeg))` beyond the receivers' near end). Each instance set's bounds are tested
against every view on the CPU (also the de-duplication of a set whose footprint lies inside the previous cascade's
shrunk rectangle); its work chunks carry a **view mask** in `WorkChunk::pad` (16 bits: views 0..15; part b's atlas
faces take the bits after the cascades) and the prefix sum `scratchBase` of `256 * popcount(mask)` in a parallel buffer
(binding 14; binding 13 is the views' uniform buffer). The count pass places the instance once and loops over the
chunk's views: the view's six planes, for shadow views the **de-duplication** (a caster whose bounding sphere's xy
footprint lies inside the previous cascade's rectangle shrunk by the blend band is not drawn into this view: its whole
shadow falls into that rectangle, whose receivers sample it) and the **small-caster rule** (a radius below
`smallCasterTexels` texels), the LOD of the main camera's distance plus `shadowLodBias` for cascades 2-3 (D10, clamped
at the last LOD) and the main camera's end distances (a caster the main view draws at no LOD casts nothing); one scratch
entry per instance and view. The write pass loops over the views the same way; buckets, commands and the scan grow by
the view count, the compacted entries to at most the scratch entries. The statistics keep `instancesPerLod` and the
non-empty buckets the main view's and add `cascadeInstances` / `cascadeTriangles`. The shadow draws use the classes'
`ShadowPipelineTable` (§10.7). With shadows off a chunk has one view (`sample_vulkan_scene_benchmark`'s cull within 5%).

**Impostor LOD** [exists: S27c]: a mesh with `MeshLods::impostor` is drawn up to the impostor's end distance; beyond its
last geometric LOD's end the count pass selects the **impostor LOD** (4) once the mesh's atlas layer is set (before: the
last geometric LOD to the impostor's end), counted into the mesh's impostor bucket, one per mesh in the internal class
`ImpostorOctahedral` or `ImpostorBillboard` (after the material classes; the command draws the pool's card quad). The
scratch entry packs the LOD in three bits (`bucket | LOD << 29`); a shadow view's LOD bias never moves a geometric LOD
into the impostor; an atlas face selects it by the light's distance. The CPU set test uses the impostor's end
(`MeshPool::Mesh::cullEndDistance`). The count pass reads the record's fields in place (a copy of the 128-byte record
cost it 13 %). Statistics: `instancesPerLod[4]` and the tracked meshes' impostor counts.

**Atlas views** [exists: S36b]: the shadow atlas's faces rendered in a frame (`ShadowAtlas`, §10.7; at most
`facesPerFrame <= 11`: main + 4 cascades + 11 faces fill the 16-bit mask) are views after the cascades': a perspective
`ShadowView` (`perspective`, `facePlanes`: the face's six planes, camera-relative) without de-duplication or the
small-caster rule, with **caster flags**: a static-layer face draws the static sets (`castStatic`) and the resting
dynamic instances, a dynamic-layer face only the moving ones (`dynamicFilter`: the count pass reads the moving bit of
`DynamicInstance::pad`, set by `InstanceBuffer::writeDynamics` when an instance's pose pair differs; carried in the
view's `dedup.x`). The CPU masks: static sets only for views with `castStatic`, the dynamics' chunks for the views with
`castDynamic`.

### 10.3 Extract and interpolation [exists: S19b]

`ExtractSystem` (`engine/sync/ExtractSystem.{h,cpp}`, owned by the `World`, `World::extract()`; without a render sink it
tracks nothing and costs nothing):

- **Placement**: `World::runStep` calls it explicitly after S16's replication and interpolation at the end of phase 8
  (not a `SystemList` system), in its own profiler scope `step/phase:extract/extract` (§17.1). `stepNetworkOnly` does
  not run it (the next real step or catch-up consumes those structural records). In `--coop` only the client world has
  a sink.
- **Tracked entities**: every entity with `RenderInstance` (§10.1). Instances are created and freed from the
  structural log (its own consumer, added by `setRenderSink`): spawn, destroy, add / remove of `RenderInstance` and the
  name record (a remove + add pair of `RenderInstance`, appended by `World::renderMeshWritten` when a name changes); a
  creation always sends the current pose as a snap (a spawn in phase 7 or 8 is not in `changedTransforms()`). An empty
  name, or a pose that is not valid yet, is tracked without a sink instance. A load appends removes and adds and marks
  all transforms changed, so it recreates the instances with snaps. A redelivered record (a sink that threw) is
  tolerated (`track` of a tracked entity only syncs its instance). `RenderSink`'s failure contract (only for the dynamic-instance
  calls, the ones the extract retries; registration and instance sets give no such guarantee): a call that throws
  has no effect (`addDynamic` creates no instance, `removeDynamic` leaves the handle live, `setDynamic` keeps the
  previous pose; `VulkanRenderSink` throws only on allocation failure, before any change). Under it a throwing sink
  loses nothing: an instance
  creation stays pending until `addDynamic` and its creation snap succeeded, a refused `removeDynamic` keeps its
  handle, and both are retried by the next extract or catch-up (in any frame); a catch-up commits a pair only after
  the sink accepted it, and a catch-up that threw runs again at the next call (it stays marked dirty).
- **Source**: "has `RenderPose` → `RenderPose`, else `Transform`" on every peer (the host uses `RenderPose` for
  client-owned roots; §13.3/§13.4); a child without `RenderPose` under an ancestor with one composes that `RenderPose`
  with its local chain (`LocalTransform`s, as `interpolationSystem` composes a remote child), so it stays with the
  delayed parent. A remote root (replicated and owned by another peer: on a client every replicated root it does not
  own, on the host the client-owned roots) and its children are **pending** until the root's first `RenderPose`
  (tracked, no instance, `interpolatedPose` false: no pop back by the interpolation delay). Adding or removing
  `RenderPose` (or a `Parent` or owner change) switches the source with a snap. The position and rotation come from the
  source, the space and the uniform scale (`scale.x`) from `Transform`; a non-uniform scale is logged once per entity
  (`SAIGA_LOG_E`; the world API rejects it, tints are materials).
- **Per step**: the entities of phase 6's `changedTransforms()` (changed in this or the previous step) and the tracked
  entities whose source is not `Transform` (checked every step by value: S16b's driver poses and the interpolation
  write `RenderPose` in phases 4 and 8) get the pair prev = old curr, curr = new pose (a teleport: prev = curr), sent
  with `setDynamic` relative to the chunk of the current pose; an idle entity whose pair is already (curr, curr) is not
  sent (the stop after two idle steps). Teleports: `Transform::wasTeleported()`, a late one (phases 7-8 of the last
  step, after its extract) by `wasTeleportedLastStep()` unless the extract handled it in that step; `RenderPose`'s
  `kTeleported` (of the composing ancestor for a child). Changes in phases 7-8 arrive one step late (they are not in
  phase 6's list); their catch-up baseline is refreshed at the commit (from `changedDuringLastStep()`), so a catch-up
  never sends them as edits. The commit keeps a settle list (the entities whose committed pair is not (curr, curr), and
  those late movers) that the next step's extract processes, so every pair ends at (curr, curr) also when the entity
  is in no later `changedTransforms()`. An entity tracked while its `Transform` teleport is pending snaps once (its
  creation), not again in the next pair. The pairs are staged and **commit with the step** (after the transform flags were
  shifted): an aborted step does not shift them (its rerun computes the same pairs from the committed state); the
  structural records it consumed stay consumed. The GPU upload of all changes happens once per frame (the sink).
- **Catch-up** (`ExtractSystem::catchUp()`, called by `EngineApp` before `beforeRender`, and by tools or tests that
  render): runs when `markDirty()` was called since the last step (every world API edit, a load), or when no step
  completed since the last call and (the world is paused, or `timeScale() == 0`, or the structural log has unread
  records for its consumer); it consumes the log and compares each tracked entity's source pose bitwise with its
  baseline (the last extracted or caught-up pose; the change flags cannot be used: a setter's flag stays set until the
  next step ends, `RenderPose` flags stay set after each step) and handles a pending `wasTeleported()` once (a later
  teleport before the step snaps again: `Transform::teleportCount()`); a
  difference is sent as a snap. In a paused world (or at time scale 0) it also sends the last step's late movers the
  pair that step's successor would send (from the committed curr; a late teleport snaps). Cost: O(tracked entities) per frame while paused, nothing in frames between running
  steps (10^4 entities: §17.7).
- **`interpolatedPose(Entity, double alpha, WorldPose& out, bool* teleported) -> bool`** with `WorldPose {SpaceId space;
  Vec3 position; Quat rotation; double scale;}` in world space (cameras, cosmetic instances): S18's `interpolatePose`
  (`RenderSceneTypes.h`) in double on the current pair, the GPU's formula (equal within 1e-6 m / rad, tested); false for
  an untracked entity (no sink, dead, spawned since the last extract or catch-up, without `RenderInstance`, pending);
  `teleported`: the current pair is a snap (stateless, the same for every reader until the next pair, so it stays set
  while the entity is idle). `snapSequence(Entity) -> uint64_t` is the World-unique number of the entity's last snap
  pair (creation, teleport, source switch, a catch-up edit; 0: untracked): readers that keep the last value react once
  per snap (the demos' chase camera reset, the racing wheels' reseed). `toChunkPose
  (WorldPose) -> ChunkPose {ChunkId chunk; DynamicPose pose;}` for cosmetic `setDynamic`.
- The extract writes no components, holds no state a save needs (R-STATE-1) and never changes `world.hash()` (tested
  with a recording sink).
- S21 (A4): `RenderPose` version 2 gets `SpaceId space` (the last field; `Replicate::Never`, `Saved::No`), and every
  interpolation sample its space: sampling never interpolates between samples of different spaces (a space change is a
  break like a counter change: the newer sample is used from its step on, with `kTeleported`). The extract takes the
  space from `RenderPose` when the pose comes from it (also for a composed child: the `RenderPose` owner's space), else
  from `Transform`; a space change is a teleport pair (prev = curr) in the new space's chunk.
- S16 (`engine/net/InterpolationSystem.*`): `RenderPose {Vec3 position; Quat rotation; uint8_t flags}` (`kChanged`,
  `kChangedLastStep`, `kTeleported`, shifted every step) is written in phase 8 after the replication: on clients for
  remote entities (added by the spawn; children from their parent's `RenderPose` and `LocalTransform`), on the host for
  client-owned roots (added with their first owner state). The buffer keeps every received pose by host step and is
  sampled at the estimated host step - `interpolationDelaySteps` (linear / slerp, the last pose held when dry, a
  teleport counter change snaps and sets `kTeleported`).

### 10.4 Far content [exists: S27a (far sets, local), S27b (region levels over the network), S27c (impostors), S27d (retired versions), S27e (flight)]

- **Far nodes** [exists: S27a] (`FarContentSystem`, owned by the World, `World::farContent()`): a region quadtree per
  space with `SpaceTemplate::farLevels > 0`, drawn for the view camera's space while the content render centres are
  `View` (S27b: also on streaming clients, from the host's region summaries). A node `RegionId{space, L, x, z}` (L in 0..farLevels; level 0 is one
  chunk: in far spaces it replaces the content render set) holds the tier-1 instances of its chunks with `counter <
  keptCount(v, slot, L)` at each chunk's effective placement version v, plus the plan's static parts (λ 15). The
  subset property: a node holds exactly the instances whose **importance level** `λ = max {L <= farLevels: counter <
  keptCount(v, slot, L)}` is at least L, under the same `InstanceKey`, so tombstones apply at every level and near and
  far content match.
- **Visibility and selection** (no pops): an instance is drawn while its origin is within `V(λ) = D0 * r^λ` of the main
  camera (`D0` = `FarContentSettings::fullDistance`, 0: the template's `fullRadius`; `r` = `levelRatio` in (1, 2], the
  live thinning control; λ = farLevels: up to the view distance), with the far rules of §10.1. A node of level L is
  refined while its horizontal distance to the camera is below `V(L - 1) * (1 + h)` (`1 + 2h` once refined; `h` =
  `hysteresis`); nodes beyond the view distance are dropped. Horizontal distance bounds every instance's distance, so
  an instance that should be visible is always in an installed node. Swaps are atomic per area: the replacement nodes
  are installed and the replaced ones removed in the same update, only when all replacement nodes are built (never two
  installed nodes or a hole; `installBytesPerUpdate`, one swap per update always allowed). Installed nodes of level >= 3
  are sub-sets of 4 x 4 chunks (`RegionId{space, 2, bx, bz}`), so the CPU culling rejects most of a large node per
  view. The resident instances are capped (`maxResidentInstances`, clamped to 0.8 of the sink's static instance limit;
  above it nodes are not refined), the instance buffer reserved up front.
- **Content and render settings**: which instances exist at a level is generator content (`keptCount(version, slot,
  L)`: a thinning curve per slot, `gen/FarThinning`, keep fractions in Q16 with a minimum; the default very slow, keep
  0.85, minimum 1/32; a changed curve is a new generator version; the far hash `GeneratorList::Entry::farHash` covers
  it); where it shows and how large it is drawn are render settings (`FarContentSettings`, runtime, not saved: D0,
  `levelRatio`, the view distance, the fade band, the size compensation, the pixel cull, the budgets). A version with
  the **hierarchical counter order** (`gen/HierarchicalOrder`: `hierarchicalCell(seed, counter, bits, i, j)`, every
  prefix `q * 4^k` holds q cells of every depth-k block) thins evenly; released row-ordered versions keep every
  candidate at every level.
- **Far bases and overlays** (H7, H8): `FarBase` (integer, per chunk the instances of the node's counters) depends only
  on generation (generator, pin, plan hash, node, the version runs, the far hash: its key). It is built without chunk
  bases (`generateFarBand`: the candidate's surface y from the composed height at its base cell's corners, the same
  values a chunk base holds; `evaluateCandidate` is the one code path of full and far generation), from the parent's
  base plus the bands `[kept(L + 1), kept(L))` when the parent is built, else directly; one pool job per 4 x 4-chunk
  block (`FarBaseBuilder`, `ContentSource::requestFarBase`), the bases in the `ContentCache`'s far LRU. The overlays
  at install, from the node's `FarSummary` (derived from the chunk records and the terrain edits, not saved; S27b sends
  it): tombstones (scale 0), re-snaps of `ReSnapOnEdit` instances of edited chunks (level 0: the exact surface rule over
  the level-0 samples; level >= 1: `y + Δ_L`, the deltas at the node's level-L samples, step `min(baseSpacing * 2^L,
  32)` m, interpolated with §12.2's triangulation in integers), the static parts. Live changes: a record of another
  version rebuilds the nodes containing the chunk (the installed one stays until the new one is built), tombstones are
  diffed, terrain edits queue re-snaps.
- **Far disk cache** [exists: S27a] (`FarCache`, `WorldSetup::farCache`): one file per far base outside the save
  directory (`<generator>/<pinned>/<planHash>/<space>/<level>/<x>.<z>.sgfar`, zstd, checksummed; a bad file is
  regenerated), written as a unique temporary file and renamed; `last_used` stamps per plan directory bound the cache
  (other plans removed, the least recently used first). Off unless the game sets a directory.
- **Region summaries over the network** [exists: S27b] (§13.2): a streaming client holds only its subscribed chunks'
  state, so it builds its far nodes of levels >= 1 from the `FarSummary` the host sends per subscribed node
  (`RegionSnapshot`: the version runs, the tombstones the node holds, the level-L deltas), and its level-0 nodes from
  the chunks it holds for them (`ClientChunkSync::hold`, built once `Synced`); a node without its inputs waits
  (`FarContentSystem::inputsReady`; `completeView` does not wait for it, readiness counts it as missing). Host and
  client build equal nodes from equal summaries (bitwise). A client of a world without streaming holds every chunk and
  derives its summaries locally. The coarse terrain of far edits (`FarDeltaSource`): the client's tiles and pyramid get
  the summaries' level-L deltas (§12.2's triangulation at finer samples) for the chunks without local state. Placed
  pieces' merged far meshes per region [deferred: S30 is simplified]: far nodes draw no pieces; pieces pop in at
  `fullRadius` of the content centres.
- **Retired chunks** [exists: S27d] (§15.3): a far node's chunk at a retired placement version takes its instances
  from a far base, never from the generator once a base exists: on the host from the chunk's stored base (filtered to
  `[keptCount(v, s, L + 1), keptCount(v, s, L))`; before its conversion the still-callable code generates the band), on
  a streaming client from the far bases of the node's full `RegionSnapshot` (`FarSummary::farBases`, passed to the
  build as `FarRetiredBases`), for its level-0 nodes and in a world without streaming from the stored bases of its
  chunk snapshots. The far cache key does not change (the content equals the generated one).
- **Impostors** [exists: S27c] (H13-H15 of `docs/stages/S27_far_content.plan.md`; `vulkan/scene/ImpostorAtlas`,
  `ImpostorFile`, `ImpostorBaker`, `shader/vulkan/scene/impostor*`): every far-content mesh with `MeshLods::impostor`
  (`ImpostorOptions {kind None | Billboard | Octahedral, hemisphere, grid, topView, captureElevationDeg, frameSize,
  endDistance}`; both kinds decided, per mesh: octahedral hemisphere 8 x 8 (64 px frames in a 512 px layer) for trees,
  rocks and asymmetric parts; billboard 8 views about +y and a top view (3 x 3 tiles of 128 px) for rotationally
  symmetric meshes) gets a fifth LOD beyond its last geometric LOD up to `endDistance` (default unbounded; §10.2).
  - **Atlases**: three `Texture2DArray`s, one layer per mesh (`impostorLayerSize` 512): albedo + coverage (RGBA8 sRGB),
    object-space normal + depth along the frame direction (RGBA8), roughness + metalness (RG8), mips with
    coverage-preserving alpha (per frame tile the fraction at the 0.5 test kept); created at the first impostor, grown by
    doubling to `impostorCapacity` (64; more is fatal, naming it); set 2 of the impostor pipelines.
  - **Relighting**: no baked light. The card lies on the front tangent plane of the placed bounding sphere (half size `R'
    sqrt((d - R') / (d + R'))`); per fragment the camera ray in mesh space against the three frames of the view
    direction (octahedral: the grid cell's triangle; billboard: the azimuth neighbours and the top view by
    `smoothstep(45, 80 degrees)`), one parallax step by the baked depth per octahedral frame (a billboard view: a 16-step
    search of the frame's slab for the shell between the baked front surface and its mirror, refined by bisection),
    blended by weight times coverage (sharpened to a pixel for alpha to coverage); the point clamped into the sphere and
    behind the card (`depth_less` in reversed-Z), its depth written, lit with `shadeSurface` (the material's emissive as a
    constant, shadows received at the reconstructed point).
  - **Shadows** (H15): the shadow pipeline table's impostor entries (`shadow_impostor.vert/.frag`, set 2): the card faces
    the shadow light (a cascade: orthographic, the far rules of the main camera; an atlas face: the light's position,
    no far rule), the reconstructed depth plus `impostorShadowBias` (0.5 texel of the cascade) along the light.
  - **Files and bakes** (H14): `<impostorDirectory>/<name with '/' -> '_', '_' -> '-_', '-' -> '--'>.<kind>.impostor` (e.g. `flight/ruin_wall` -> `flight_ruin-_wall.octahedral.impostor`) (format in the plan; the
    engine app's directory `<dataDirectory>/impostors`) read by the `VulkanRenderSink` on its own streaming pool
    (`setImpostorLoading`; `setImpostor` on the main thread when the source hash and the layout match). The source hash
    covers the generating inputs (the baker version, the name, `MeshLods::assetVersion`, the options and layout, the
    material, the palette when used, the foliage seed, cutoff and colours of `PrototypeFoliage` meshes), never float
    geometry. A missing or stale file is baked on the device at the start of a `renderFrame` (`impostorBakesPerFrame`,
    logged once: "run --bake-impostors"); until then the mesh draws its last geometric LOD to the impostor's end;
    `--benchmark` refuses such files. The bake (`ImpostorBaker`) renders LOD 0 with the classes' `IMPOSTOR_BAKE` fragment
    variants (flat colours with the palette and the alpha mask; the prototype foliage's texture and colours) in
    orthographic frames around the sphere, reads back and dilates. `--bake-impostors [dir]` writes every mesh's file.

### 10.5 Frame structure and post-processing [exists: S17 (HDR frame), S19a (prototype passes, pre-pass, depth resolve)]

- **Frame** [exists: S17]: `RenderScene` renders the scene into an HDR target (R16G16B16A16 float, MSAA with
  `RenderSceneParameters::msaaSamples` clamped to the device's counts, reversed-Z D32), resolves
  it, composites the tone-mapped result into the swap chain image (or offscreen image), then ImGui draws
  on top (single-sampled, in the same pass as post). Frame synchronization (frames in flight, timeline semaphore,
  deferred deletion) reuses `VulkanBase`; the HDR targets are shared by the frames in flight (sync2 barriers at the
  frame start and after the scene pass). GPU sections `transfer`, `cull` (S18: the culling passes, §10.2), `depth`
  (S19a: the pre-pass, empty when it is off) with `depth.terrain`, `scene` (with the hardware resolve; S19a:
  `scene.terrain`, the game's draws, `scene.instances`, `scene.grass`, `scene.sky`), `resolve` (the custom resolve),
  `post`, `imgui` (with the store of the output image), written every frame (the dotted sub-sections are consecutive
  `ALL_COMMANDS` timestamps inside their pass, not `TOP_OF_PIPE` / `BOTTOM_OF_PIPE` pairs, which can overlap). Post
  sanitizes (NaN -> 0, clamp to [0, 65504]), applies `exposure / preExposure`, the tone map (ACES: the Narkowicz fit)
  and the output transfer (the piecewise sRGB curve for UNORM targets; linear for sRGB targets, which encode in
  hardware); in clay mode it copies the display values clamped (decoded first on an sRGB target).
- **Pre-exposure** [exists: S17, §10.1]: shaders write radiance multiplied by the previous frame's exposure, or by this
  frame's when the exposure changed by more than a factor of 16 (half floats end at 65504, small values lose precision;
  the sun disc is clamped); exposure is applied before tone mapping.
- **Pass order** (stage in brackets; the numbers are stable names used by the stage plans and have gaps):
  - (1) shadow maps (cascades, far terrain horizon map, local light atlas; cached, §10.7) [exists: S36a2: the `shadow`
    section with `shadow.cascades` (the updated cascades' depth passes) and `shadow.horizon` (the horizon map's chain
    and rows) after `cull`; S36b: `lights` (the clustered light culling, after `cull`) and `shadow.atlas` (the shadow
    atlas's faces)]
  - (2) depth pre-pass (opaque content) [exists: S19a: the terrain and water draw and the opaque instance classes, the
    same vertex shader with `invariant gl_Position`, then the scene pass with `EQUAL` and no depth write; off for the
    prototype (`PrototypeSettings::depthPrePass`: its terrain already draws first, so the pre-pass only removes terrain
    self-overdraw and measured slower); alpha-tested content (grass, foliage) keeps its depth-writing draw in the scene
    pass (a deviation)]
  - (3) depth resolve (single sample) [exists: S19a: the depth resolve attachment of the scene pass with `SAMPLE_ZERO`
    (lavapipe supports only it; reversed-Z "nearest" would be `MAX`), so grass, foliage and the callback's meshes are
    included; with 1 sample the depth image itself carries `SAMPLED` usage; left in `eShaderReadOnlyOptimal`]
  - (5) opaque passes (terrain with the water plane, instances, grass) [S19]
  - (6) sky [S19a: prototype sky, last in the scene pass (`EQUAL` at depth 0); S36a1c: the atmosphere in the physical
    path (pass 1 of S36a1c, the `environment` section after transfer, computes its LUTs and the environment map), S20's
    gradient with the studio light in clay mode]
  - (7) MSAA resolve, tone-map weighted (custom resolve, not `resolveMode`, so bright edges do not alias: every sample
    sanitized and weighted with `1 / (1 + luma(c * exposure / preExposure))`) [exists: S17]; in clay mode (Identity)
    the hardware average (`resolveMode` average in the scene pass): the weighted resolve of display values would
    darken anti-aliased edges far outside the golden tolerance
  - (9) water (§10.9): the plane is drawn in pass (5) as a mode of the terrain draw in the opaque MSAA pass [S19a: a
    pass after the resolve would change the shoreline beyond the golden gate]
  - (10) height fog: analytic height fog to the horizon [S19a: the prototype's in-shader fog (per sample, before the
    clamp and encoding; also in the instance shaders), not a composite: a composite would change foliage edges beyond
    the golden gate; S36a1c: the fog colour is the atmosphere's sky at the horizon, every scene fragment has its
    relative position (the `SCENE_FOG` variant is gone)]
  - (11) clouds (§10.11): the 2D layer [exists: S36a1c: a mesh in the MSAA scene pass after the sky, not a composite
    after the resolve]
  - (14) post: exposure and tone mapping [exists: S17 exposure and the ACES / identity tone map]
  - (15) UI (ImGui) on the swap chain [exists: S13; S17: in the post pass]
- **Anti-aliasing**: MSAA with alpha to coverage for foliage. No temporal anti-aliasing, temporal upscaling or motion
  vectors (§20). Each effect is switchable per game (R-MECH-1).
- **Clay mode** (`WorldSettings::shading = WorldShading::Clay` [exists], the prototype's gray look) is a debug shading
  mode, used for golden images; it bypasses materials and tone mapping (identity), keeps geometry and lighting.

### 10.6 Camera [planned: S35]

- Third-person camera rig (`engine/app/`): orbit around the local player, collision against terrain, instances and
  pieces, look input applied per frame (§8.3); games configure it.

### 10.7 Lighting, time and weather [exists: S36a1 (world time, weather, the environment extract, the exposure rule, PBR shading, clay's studio environment, the sky ambient and environment map, the Lighting tab and tools), S36a2 (sun and moon shadows: cascades, far terrain horizon map), S36b (local lights: clustered forward lights, the cached shadow atlas)]

- `WorldTime` (time of day, day count, rate; global) and `Weather` (cloudiness, rain, fog density, snow cover, waves,
  wind, cloud offset; per space) are components of the world-state entities (§7.8); how they change is game policy
  (R-MECH-1). The renderer's fog density is the weather's times (1 + 4 rain) (`kRainFogFactor`: rain lowers the
  visibility). [exists: S36a1a]
- **Shading model**: physically based (GGX specular with energy-conserving diffuse, metal/roughness from the
  materials, §10.8), light intensities in physical units (sun illuminance in lux, local lights in lumen). S36 uses a
  fixed or per-time-of-day exposure from a game parameter (goldens use the fixed exposure of §17.6). Both material
  models use it. [exists: S36a1: `shadeSurface` of
  `shader/vulkan/scene/lighting/lighting.glsl` in every scene pass (`pbr.glsl`: GGX, height-correlated Smith, Schlick,
  the multi-scatter compensation with the BRDF LUT; the direct light of the sun and the moon through the atmosphere's
  transmittance LUT per pixel, the shadow light's cloud shadow); one light model since the a1c flip (the S19a model,
  `LightingParameters::pbr`, the `SCENE_FOG` variant, `setTime` and `kEnclosedLighting` are gone)]
- **Clay mode** (`ToneMap::Identity`) lights with a fixed **studio environment** (`StudioEnvironment`: S18's light
  `sceneStudio()` without the prototype, `prototypeStudio()` (S19a's sun, hemisphere ambient, albedo 0.55, height fog)
  with the foliage texture, without fog in an enclosed space; `RenderScene::setStudioEnvironment` overrides it), so clay
  reproduces S19a exactly and ignores time, weather, sky and clouds; flat-colour instances keep their material colour.
  Games with an environment render **ACES by default** (`enableEnvironment` of `samples/games/common`; `--tonemap
  identity` gives the clay view). The prototype's surfaces have constant albedo colours in the physical path (`PrototypeSettings::colors`: ground, rock by slope, shore, water, grass, leaves, bark). [exists:
  S36a1]
- `WorldTime` fields: `double timeOfDay` (hours, [0, 24)), `int64 day`, `double rate` (game seconds per simulated
  second, a time multiplier in [-3600, 3600]; 0 freezes the time; replicated and saved, so agents and the UI change the
  speed like other state), `double validAt` (`World::time()` at which the value is valid); `Weather` fields: `double
  cloudiness, rain, fogDensity, snowCover, waveAmplitude, waveSteepness; Vec2 wind; Vec2 cloudOffset` (accumulated and
  wrapped to `kCloudTile` = 16384 m by the host, replicated, so clouds never jump), `double validAt`; how they blend is
  game policy (game systems). [exists: S36a1a]
- **Simulation and presentation settings**: `EnvironmentSetup` (in `WorldSetup`, constant: `enabled`, the celestial
  model `CelestialConfig` (latitude, axial tilt, day of the year at day 0, year length, sun and full-moon illuminance in
  lux, moon phase as a parameter, star intensity), `cloudWindScale`) is what the simulation reads; the presentation
  settings `EnvironmentSettings` (exposure, ambient, clouds, atmosphere, star intensity, the sun override) are owned
  mutably by the engine app (`EngineApp::environmentSettings`, initially `EngineAppSetup::environment`), changed by the
  Lighting tab, `set_lighting` and the game. Both can come from `data/<game>/environment.json` (`readEnvironmentFile`,
  R-DATA-1). The optional `worldTimeSystem` (`addEnvironmentSystems`, phase 4, host) advances the time by `rate * dt /
  3600` hours and the cloud offset by the wind and **normalises** both every step (wrap with the day count saturated
  at the int64 limits, clamp the ranges, a non-finite value or a time of 1e15 days or more -> the default: a raw
  `set_global` can write anything); it writes a component only when a value changes (rate 0 and no wind: nothing is
  replicated). The tools and the tab write through the validated `setWorldTime` / `setWeather`
  (`engine/lighting/EnvironmentWrites.h`), which continue from the extrapolated values (no jump in a world without the
  system). The environment file's values are range-checked (the `set_lighting` ranges, the exposure curve, the
  celestial values). [exists: S36a1a]
- **Environment extract** (`environmentState`, `engine/lighting/EnvironmentExtract.h`): once per rendered frame for the
  view camera's space the app computes `EnvironmentState` (render floats: sun and moon directions and illuminance, star
  rotation, weather, the frame's EV100 and its source, ambient settings, an enclosed space's ambient, the phases in
  double) and sends it with `RenderSink::setEnvironment` (`RenderScene::setEnvironment`). The render time is `tr =
  World::time() + (alpha - 1) * dt` (on a client `World::time()` is the `HostClock` estimate of the host time), the time
  of day `timeOfDay + rate * (tr - validAt) / 3600`: on the host it interpolates between the last two steps, on a client
  it extrapolates from the snapshot that wrote the value, so the sun moves smoothly at any snapshot rate and a rate
  change does not jump. An enclosed space (`SpaceKind::Enclosed`) has no sun, moon or sky: its template's `ambient`
  (lux-equivalent colour) and `ev100`. Every app with a device sends it (S36a1c; also without
  `EnvironmentSetup::enabled`: the defaults of `WorldTime` and `Weather`). The wind phases of the trees and the grass
  are its `phases` (S19a's frequencies; no `setTime`). [exists: S36a1a, S36a1c]
- **Exposure in EV100**: `ExposureSettings {mode TimeOfDay (a piecewise linear curve of EV100 over the sun elevation,
  clamped at the ends) | Fixed (ev100); compensation (subtracted, +1 EV = twice as bright)}`. A scene with an
  environment (`RenderScene::hasEnvironment`) uses the frame exposure `params.exposure / (1.2 * 2^ev100)` clamped to
  [2^-24, 2^10] (`exposureFromEv100`, `RenderScene::frameExposure`); `params.exposure` (`setExposure`, `--exposure`)
  stays a multiplier on top; a scene on which `setEnvironment` was never called keeps the unit-less exposure
  `params.exposure`. The post pass and the weighted resolve use `exposure / preExposure`, so the fp16 values stay near 1
  over the whole range. Enclosed spaces use their template's EV100. The default curve follows the atmosphere's sky
  luminance (S36a1c: EV100 15 at the zenith sun, 10.5 at the horizon, 2.5 at -6 degrees, -1.5 in the night). [exists:
  S36a1a]
- **Shadow light** [exists: S36a2]: the sun while its ground illuminance (the top illuminance through an air-mass model
  of the clear atmosphere) is above the moon's, with a hysteresis of a factor 2 (no alternation), else the moon; none
  when both are below the horizon (no cascade, factor 1). Clay's shadow light is the studio sun.
- **Sun and moon cascades** [exists: S36a2] (`CascadedShadows`, `LightingParameters` a2 fields: cascade count and
  resolution): splits `lambda * log + (1 - lambda) * linear` up to `shadowDistance`; light
  space with z towards the light and x = `normalize(cross(north, z))` (north = -z, (1, 0, 0) near the zenith); a cascade
  updated every frame is fitted to the bounding sphere of its frustum slice (rotation invariant), a staggered one
  (`cascadeInterval` > 1) around the camera with the slice's far corners plus the camera's move until its next update
  (refit early when the camera leaves that margin); the rectangle is the sphere's square enlarged by the blend band,
  snapped to the texel grid in light space, its centre kept in double and the camera-relative matrix rebuilt every
  frame; **one light-space depth range** for the cascades of a frame (D23): a cascade is an xy rectangle, the
  receivers select it by their xy (exact), casters nearer to the light are **pancaked** onto depth 0 in the shadow vertex
  shaders (no `depthClamp`); D32 not reversed (clear 1, `LESS_OR_EQUAL`), one `Texture2DArray` layer per cascade.
  Biases: the rasterizer's slope factor (`slopeBias`), on the receiver `depthBiasTexels` towards the light and
  `normalOffsetTexels` along the normal in texels of the cascade; a fixed 3 x 3 bilinear PCF (manual gather where D32
  lacks linear filtering); a blend band at each rectangle's border into the next cascade (beyond the last: lit). Casters:
  the multi-view culling (§10.2) with the classes' `ShadowPipelineTable` (opaque, alpha-masked, two-sided, the
  prototype foliage with the frame's wind phases; the impostor classes (S27c, `shadow_impostor.vert/.frag` with set 2,
  §10.4); a class without an entry casts nothing) and the **terrain** up to `cascadeCasterDistance` towards the light at every
  elevation with the main view's LOD and morph (`TerrainPass::selectForShadow`, D24). Golden mode (`forceFullUpdates`)
  updates every cascade every frame. Defaults (Q6, measured): 4 x 2048 at 1500 m (the game sets more, flight 2500 m).
- **Far terrain horizon map** [exists: S36a2] (`HorizonShadows`, D11, D25): a world-anchored RG32F map (1024^2 over
  32 km, the anchor snapped to its texel grid in integer metres, moved only when the camera leaves the inner half) of
  two shadow heights relative to its reference height: R from 64 m, G beyond `cascadeCasterDistance` (inside a cascade
  rectangle with terrain casters the receivers use G, else R; lit by `smoothstep(H - s, H, y)`, s = max(4 m, 2 texel
  tan(el))). Computed by a conservative march over a max-height mip chain of the pyramid (`horizon_maxmip.comp`, rebuilt
  when the pyramid changes): each step takes the maximum of the cells its segment touches minus its start's
  `t tan(el)`; 16 m steps to 1 km, 32 m to 4 km, then `t / 48` to 24 km; a crest is never missed, far shadows grow by at
  most a cell's height range beside the ray. Three maps (previous, front, back) with a transform each: a new map is
  computed in row bands into the back (rows per frame = max(`horizonRowsPerFrame`, the rows that finish before the
  light moves 0.1 degrees)) when the light moved by 0.1 degrees, the anchor moved, the pyramid changed or a recompute
  was requested; receivers blend previous and front by the progress; `forceFullUpdates` computes a due map in its frame.
- Receivers: `shadowFactor = cascades x horizon x clouds` (`shadows.glsl`, evaluated once per fragment; the grass
  evaluates it per vertex, the terrain has a variant without the cascade and horizon code while both are off).
- **Local lights** (point and spot; color, intensity, range, optional flicker): clustered forward light culling with a
  light budget. **Shadowed local lights**: the most important shadowed lights take tiles of a shadow
  atlas until it is full: a **tile budget** (64 tiles of 512 = 10 point or 64 spot lights); the
  rest are unshadowed. The atlas is **cached**: a face is re-rendered only when its light or a caster in its
  range changed, with static and dynamic casters in separate layers and a budget of re-rendered faces per frame
  (`facesPerFrame`). Lights come from entities (`LightSource` component, presentation, host-authoritative: its on/off state is
  replicated reliably from the host, an owner switches its light through the game's systems)
  and from placed pieces (per-chunk light lists in the 1p data, §12.5, so a base with hundreds of torches creates no
  entities; [exists: S30] `PieceRenderSystem` sends one list per chunk with a lit piece through `RenderSink::addLights`,
  converted by the extract's `lightDataOf`, the flicker seed from (chunk, key)). [exists: S36b, M5 of the S36 plan:
  - `LightSource` (`engine/components/`, always registered, `Replicate::HostReliable`, saved; kind, colour, lumen,
    range, cone angles, offset and rotation relative to the entity, on, castShadows, priority, flicker amplitude and
    frequency): the extract (`ExtractSystem`) adds and removes the sink light with the component (and `on`), sends a
    changed component (compared with the last sent one) and the entity's pose per step; `updateLights(alpha)` moves the
    lights of moving entities to the interpolated pose every frame. Flicker is a sum of sines of the environment's flicker
    phase (`EnvironmentState::phases[6]`, integer multiples: continuous through its wrap), computed on the CPU.
  - `LocalLights` (`vulkan/scene/`): the CPU table (chunk + chunk-relative position, single lights and per-chunk lists);
    per frame the lights of the camera's space within `clusterFar + range` and in the frustum, sorted by importance
    (`priority * lumen / max(distance, range)^2`, ties by handle), capped at `maxLights`, written camera-relative (80
    bytes: position and range, axis and kind, colour times candela times flicker, the atlas's tile entry, the cone, the
    cluster range) into the frame slot's light buffer. Falloff: inverse square with the window
    `saturate(1 - (d / range)^4)^2`; spots a smooth cone between the cosines; the sun's BRDF (`clusters.glsl`).
  - Clusters (`LightClusters`): `clusterX x clusterY x clusterZ` (16 x 9 x 24) over the screen, slice 0 from the near
    plane to `clusterNear` (2 m), then exponential to `clusterFar` (1000 m); the cluster AABBs in view space
    (`light_cluster_bounds.comp`, on a grid, size or projection change); `light_cluster.comp` (section `lights`): one
    invocation per cluster loops the importance-sorted lights (the workgroup's batch in shared memory; the light's
    conservative cluster range first, then sphere vs AABB, spots also a cone test) into fixed slots of
    `maxLightsPerCluster` `uint` indices (no atomics, deterministic), (count, total) per cluster: the excess is
    overflow, dropped and counted. Fragments find their cluster from `gl_FragCoord` and the view depth.
  - The shadow atlas (`ShadowAtlas`): a D16 2D array of two layers (`atlasResolution^2`): **static** (static sets,
    resting dynamic instances, the terrain at the **finest resident level** under the light's sphere without morph,
    cached) and **dynamic** (moving instances, re-rendered every frame for the lights with one in range; cleared once
    when the last one leaves); receivers take the minimum of both. Faces store the **linear depth**
    `distance / range` (a D16 step of `range / 65536` at every distance); fixed tiles of `atlasTile` (spot 1, point 6
    cube faces). Selection by tiles in importance order with a 20% hysteresis; tiles of lights that are no longer
    candidates stay cached until needed. A face's cache key: the light's position, axis, cone, range and the terrain
    selection's hash; content changes push **dirty bounds** (instance sets, dynamic instances taking or leaving a
    resting pose, terrain tiles and patches; `setMaterial` and pyramid changes invalidate every tile). The queue: the
    dynamic faces first, then the invalid static faces by importance and age, at most `facesPerFrame`; a light is
    unshadowed until each of its faces was rendered once. Receivers (`atlas_shadow.glsl`): the face by the major axis,
    one 2 x 2 linear comparison, a bias in D16 steps and a normal offset in texels.]
- **Indirect light: ambient only.** Sky ambient (from the sky color, §10.11, per-space ambient settings for dungeons
  and caves), modulated by the surface's own occlusion term (e.g. the foliage's per-vertex value); no screen-space
  occlusion. Accepted limitation: interiors of
  player-built houses do not darken by themselves (caves and dungeons are separate spaces with their own ambient,
  §12.4); games use per-space ambient, light placement and
  exposure to compensate. The lighting code keeps indirect light behind one interface (`AmbientProvider`), so probe-
  or occlusion-based methods can be added later without changing materials or passes. [exists: S36a1: `SkyAmbient`
  (the only `AmbientProvider`) gives the environment map's SH9 irradiance times `ambientScale`, at least `minAmbient`;
  the occlusion term is the mesh's (1 without one)]
- **Reflections**: a sky environment map (re-rendered as the time of day changes) for specular everywhere. No
  screen-space reflections, no local reflection probes. [exists: S36a1c: `EnvironmentMap`: a capture
  cube (the sky-view LUT without the sun disc, the ground below the horizon, the 2D clouds) with box mips, a front and
  a back prefiltered cube (`environmentResolution`, 5 GGX mips, 32 samples of a fixed set) and SH9 from the capture's
  32 x 32 box mip; a re-capture is due when the sun or moon moved more than `environmentUpdateDegrees`, the weather or
  the camera height changed, and is spread over 7 frames (capture, one mip per frame, the SH); the back is swapped in
  only when complete; `forceFullUpdates` and the first capture do it in one frame]
- **Night**: moonlight, minimum ambient and exposure limits are parameters; how dark the night is is game policy.
- Weather parameters feed the fog (rain scales its density), the sky and the clouds; `snowCover`, `waveAmplitude` and
  `waveSteepness` are state only (no consumer).
- Nothing far away bakes lighting (§10.4).
- Not provided: global illumination with bounce light, contact shadows, foliage translucency (can be added as options
  later).

### 10.8 Materials [exists: S18 (data model)]

The engine supports two shading models; a game uses either or both (per material, R-MECH-1):

| Model | Data | Normals |
|---|---|---|
| **Flat colors** | per-vertex color or palette index (one palette texture per game), roughness/metalness per palette entry | flat (face normals; vertices duplicated per face at mesh import) |
| **Smooth textured** | the material's base color, roughness and metalness (no textures) | smooth vertex normals |

- Common: alpha-tested masks for foliage, emissive color (fires, glowing objects), two-sided flag; wind weights in the
  prototype foliage.
- Materials are registered in code (`registerMaterial`, from `WorldSetup::renderAssets`). Meshes reference materials
  by name; one material buffer with indices per mesh keeps draws batched (no per-material descriptor sets).
- Impostor baking (§10.4) bakes albedo, normal and material parameters, so far content relights correctly (S27c: the
  flat-colour model, the `SmoothTextured` base colour and the prototype foliage).
- **Data model** [exists: S18]: `struct MaterialData { ShadingModel model; bool usePalette; vec4 baseColor; float
  roughness, metalness; vec3 emissive; bool alphaMask, twoSided; uint8_t pipelineClass; }` (`pipelineClass` 0 derives
  the class from `alphaMask` / `twoSided`: opaque, alpha-masked, two-sided, alpha-masked two-sided; S19a adds
  `PipelineClass::PrototypeFoliage`, whose color word packs the foliage texture layer, AO and wind weight); the material buffer is std430 by `MaterialId` (48 bytes: base color, emissive and
  roughness, model, flags, metalness), the mesh record holds its material (one per mesh). The **color word** of a
  vertex: sRGB8 RGB plus linear alpha (an import bakes `COLOR_0 * baseColorFactor`, so `baseColor` is 1), or with
  `usePalette` an index into the palette: `struct PaletteEntry { ucvec4 color; /* sRGB8 + alpha */ uint8_t roughness,
  metalness; }`, at most 4096, a storage buffer read by index (clamped). The alpha test of an `alphaMask` material:
  alpha * `baseColor.a` < 0.5. Palette and materials may change after the first frame (rewritten by transfer
  commands, reached through the per-frame descriptor sets).

### 10.9 Water plane [exists: S20]

- One global water plane per open-world space at `SpaceTemplate::seaLevel` (integer height units; none if empty;
  enclosed spaces have none). Everything below sea level is water, including pits dug inland (accepted, as in
  Valheim): there are no water extents, no lakes at other levels and no fill logic; digging below sea level simply
  exposes water. The terrain is a height field, so there is no water under solid ground. Rivers are channels carved
  below sea level by the world plan (§12.1): there is no sloped water.
- The plane is a mode of the terrain draw (`TerrainPass`, snapped to 4096 m) in the opaque MSAA pass (§10.5 pass 9),
  shaded with the prototype's water colour. It is presentation only: there are no waves, no water height query and no
  buoyancy.

### 10.11 Sky and clouds [exists: S36a1c (atmosphere, sun, moon, stars, the 2D cloud layer and its shadows)]

- Physically based atmosphere (sun and moon, time of day from `WorldTime`), stars at night; the sky color also drives
  ambient light and fog color. [exists: S36a1c: `Atmosphere`, Hillaire 2020: the transmittance (256 x 64) and
  multiple-scattering (32 x 32) LUTs when `AtmosphereSettings` change, the sky-view LUT (192 x 108, sun and moon, the
  ground below the horizon) every frame at the camera height in the `environment` section; the sky pass draws it with
  the limb-darkened sun disc (clamped below the fp16 limit after the pre-exposure), the moon disc lit by the sun
  direction and hashed stars in the celestial frame (at least 1.5 px, no twinkle); the fog colour is the sky-view LUT
  at the horizon in the view's azimuth; cloudiness greys the sky, rain multiplies the fog density]
- **Clouds**:
  - **2D cloud layer**: a textured layer at a fixed altitude driven by `Weather` (cloudiness, `cloudOffset`); its
    coverage texture is projected as the cloud shadow. [exists: S36a1c:
    `CloudLayer`: a tiling 1024^2 R8 fBm coverage of 16 km from `CloudSettings::seed` (the cloudiness mapped through
    the noise's histogram, so the mean coverage follows it), a camera-centred polar grid at `CloudSettings::altitude`
    with the earth's curvature and an alpha fade over the outer 30% of its radius, drawn in the MSAA scene pass after
    the sky (`scene.clouds`, depth tested, premultiplied); `cloudShadow()` in `shadows.glsl` projects the
    receiver along the shadow light to the layer (1 at and above it, the mean coverage beyond `shadowFade` of the
    projected distance); the clouds are in the environment map]
- Clouds are presentation: they never affect simulation state; `Weather` (replicated) makes all peers see the same
  coverage.

### 10.12 View distance

Terrain and forests are visible to the horizon (20+ km): terrain through the coarse levels and the pyramid (§12.2),
forests through the region quadtree with impostors at every level (§10.4), the water plane to the horizon. S27a: the
far content's view distance is `FarContentSettings::viewDistance` (default 30 km; nodes beyond it are dropped, every
far-managed instance fades out before it), a runtime setting with `levelRatio`, `fullDistance` and `minPixels`.

## 11. Physics (Jolt) [exists: S28a (core), S28b (vehicles), S29a (characters), S29b (proxies, pushing)]

Implemented in `engine/physics/` (S28a; Jolt only in `physics/*.cpp` and `physics/internal/`, §5.2). The plan with
the decisions P1-P20 and the measurements is `docs/stages/S28_physics_core.plan.md`.

- API (no Jolt types; `physics/PhysicsTypes.h`, `PhysicsConfig.h`, `PhysicsWorld.h`, `CollisionAssets.h`), accessed
  with `world.physics()`:

```cpp
enum class MotionType : uint8_t { Static, Kinematic, Dynamic, Count };
enum class ShapeType : uint8_t { Box, Sphere, Capsule, Cylinder, Mesh, Count };   // Mesh: a collision asset by name
enum class CollisionLayer : uint8_t { Auto, Character, Trigger, Count };          // Auto: NonMoving / Moving by type
struct Collider { ShapeType shape = ShapeType::Box; Vec3 halfExtents = Vec3::Zero(); std::string mesh;   // Saved,
                  Vec3 offset = Vec3::Zero(); CollisionLayer layer = CollisionLayer::Auto;               // Replicate::
                  double friction = 0.5, restitution = 0; };                         // HostReliable; immutable while
                                                                                     // the body exists
struct RigidBody { MotionType type = MotionType::Dynamic; double mass = 1;        // Saved, Replicate::Never (S29:
                                                                                     // proxies use its presence only)
                   Vec3 linearVelocity = Vec3::Zero(), angularVelocity = Vec3::Zero();
                   double linearDamping = 0.05, angularDamping = 0.05, gravityFactor = 1; bool continuous = false; };
class PhysicsWorld
{
   public:
    bool raycast(SpaceId space, const Vec3& from, const Vec3& to, RayHit& hit) const;   // sorted hits; no sensors
    std::vector<Entity> overlapSphere(SpaceId space, const Vec3& center, double radius) const;   // sorted by index
    bool collisionReady(SpaceId space, double x, double z) const;   // the chunk's colliders are built
    void addImpulse(Entity e, const Vec3& impulse);   // RigidBody::linearVelocity += impulse / mass
    void setVelocity(Entity e, const Vec3& v);
    Vec3 velocity(Entity e) const;
    const PhysicsStats& stats() const;
};
```

  `RayHit {entity, kind (Body, Terrain, Floor, Cell, SetupStatic), point, normal, distance, chunk}`. Queries are const,
  allowed in any phase and in declared systems with `reads(SystemResource::Physics)`; their hits are sorted (distance,
  kind, entity, sub-shape), so results do not depend on Jolt's broad-phase order. Before the first phase 5 after a
  spawn the new body does not exist yet. The design's `RigidBody::body` field is dropped (a field outside `visit` is
  lost by every copy path; the entity -> body table is internal).
- `PhysicsWorld` owns one `JPH::PhysicsSystem` per space, created with the space's first body or collider
  (`PhysicsConfig` capacities, gravity; one collision step), the object layers `NonMoving` (static and frozen bodies,
  every world collider), `Moving`, `Character` (S29a: the bodies of characters this peer does not simulate),
  `Trigger` (sensors), `CharacterInner` and `CharacterPassThrough` (S29a, below), the broad-phase layers `NonMoving` and
  `Moving`, Jolt's own `JobSystemThreadPool` sized by the world's worker count (§8.5) and a temp allocator. The Jolt
  process state (allocator, factory, types, the trace and assert handlers) is initialized once per process.
- **Bodies** belong to entities with `Collider` + `RigidBody`, on the host, created and freed from the structural log at
  the start of phase 5 (removals at once, (re)creation in log order; also after `Parent` / `NetOwner` changes), never
  at load time. Per body in entity order: the space follows `Transform::space()`; a pose that differs from the pose
  physics last wrote (read back from `Transform`) is a game move (dynamic and static: set; kinematic: `MoveKinematic`
  over the step, a teleport sets); changed velocities are pushed; type, mass (inertia from the shape), damping,
  gravity factor and `continuous` (Jolt's LinearCast) change in place. After Jolt's update the dynamic bodies active
  before or after it write `Transform` (setters) and `RigidBody` velocities in entity order. A child body must be
  `Kinematic` (else no body, one log line) and is set to its root's new pose composed with its `LocalTransform` chain;
  a client-owned root gets a kinematic body moved to the owner's pose (§13.3). Dynamic bodies use Jolt's enhanced
  internal edge removal (no ghost bumps on the seams of one compound or mesh). A mesh `Collider` naming an unknown
  asset or a triangle mesh on a dynamic body gives no body (one log line).
- **Frozen and held bodies**: a body whose entity is not `Simulated`, or whose bounds touch a chunk whose colliders
  are not built (streaming, the "host bodies there stay frozen" rule of §12.3), is switched to `EMotionType::Static`
  (created with `mAllowDynamicOrKinematic`; velocities stay in `RigidBody`) and back, in entity order. A frozen body
  still collides but is never moved by Jolt.
- **Contacts** (P9): Jolt's per-sub-shape callbacks are recorded (mutex-protected), sorted and applied after the update
  as one batch per entity pair or entity and world collider (a touching set per pair; sleep-caused removals keep the
  pair until a body of it is active again); an event when a pair's set was empty before the batch and is not after it,
  in the order of §9.3. Update errors (full buffers) and a full `maxBodies` are counted (`PhysicsStats::overflows`) and
  logged once per kind.
- **Determinism** (P10): `CROSS_PLATFORM_DETERMINISTIC` stays off; the engine calls Jolt in a fixed order, and Jolt's
  results do not depend on the thread count (tested: 1 and 3 threads, the physics scenarios' Repeat variant).
- **Terrain** (P11): one `HeightFieldShape` per chunk over its closed `(N + 1)^2` sample grid (borders shared), floats
  relative to the minimum of the chunk's base heights (exact in float), scale `(baseSpacing, 1, baseSpacing)`, the body
  at the chunk origin and that height in double; `mBlockSize` 4, `mBitsPerSample` **16** (8 bits drifted by 18 cm under
  repeated patches: Jolt re-quantizes a one-block ring per patch), the range padded by
  `SpaceTemplate::terrainEditMargin` (64 m). Built from the base plus a delta snapshot on the streaming pool, or on the
  main thread.
  - Diagonal: confirmed: Jolt splits a cell along (x, z)-(x+1, z+1), the diagonal of §12.2 (no rotation; tested on
    saddle cells).
  - Accuracy: within `(blockMax - blockMin) / 65535 + (max - min + 2 margin) / 65534 + 1e-4` m of `terrainHeight`
    (tested on 1000 points at 1 m and 2 m).
  - Edits (P13): every applied terrain change (`World::onTerrainChanged`: host edits, client messages, Resync, loads)
    patches the built colliders it touches synchronously, on every peer: `SetHeights` on the block-aligned rectangle
    grown by one block (exact values from `terrainSample`), `NotifyShapeChanged`, the bodies over it woken; a value
    beyond the shape's range or a rectangle of more than half of the chunk rebuilds the chunk's shape synchronously.
    An edit on a chunk corner patches the four chunks and rebuilds none. Jolt v5.6.0's `SetHeights` corrupted the range
    hierarchy of a height field whose block count is not a power of 2 (65 blocks per chunk): the engine uses Jolt
    v5.7.0 plus its later height-field fixes (§3).
  - Borders: Jolt pads the sample count to its block size with `cNoCollisionValue`, so border samples are patchable.
    A box sliding across a chunk border loses about 28 % more speed there than inside a chunk (the ghost contact with
    the next chunk's edge; measured in the scenario `slides_across_chunk_border`); a contact listener that drops such
    contacts is a follow-up.
  - Terrain-less spaces (flat and enclosed) have one static `PlaneShape` at y = 0 over the space (P12), so the floor
    equals `terrainHeight` everywhere; S29a: not with `SpaceTemplate::floorPlane` false (part of `collisionHash`).
- **Which chunks have colliders** (P12): streaming worlds request them as the residency part `PartColliders`
  (`ChunkResidency::addPart`, every peer; `PhysicsConfig::terrainColliders` false turns it off), requested once the
  chunk's base and placement are delivered (`ResidencyPartInfo::afterCore`; the job builds from the residency's
  `heldBase` / `heldPlacement`, never generating them a second time, at the required priority class by distance: the
  flight crossing stalled otherwise): the request snapshots the chunk's deltas, tombstones, placement version and static
  list on the main thread, the pool job builds the height field and the cells, the result is applied on the main thread
  wherever the streaming pool is drained (phase 7, the terrain view's and the far content's drains, between steps)
  together with what changed since the request (patched; a record change rebuilds the cells); a late result of a dropped or reset request is discarded (a token); drop removes the
  bodies; synchronous mode builds inline. Worlds without streaming keep **collision sets** around the centre bodies (host:
  roots with a non-static `RigidBody`; client: replicated roots with a `Collider` and the own players): chunks within
  `requiredMargin` (32 m) of a centre's bounds are built synchronously at the start of phase 5 in `ChunkId` order,
  within `prefetchRadius` (192 m) on the pool (inline in synchronous mode), dropped beyond `prefetchRadius + 64` m.
  Worlds without bodies build no colliders. A load, `replaceGeneration` and a client `Resync` reset every collider
  before they change the terrain state (`resetColliders`; `ResidencyPartInfo::reset` from `dropAll`).
- **Tier 1 and 1p colliders** (P14): per chunk `cellsPerChunkSide`^2 cells (8 x 8 of 32 m); each non-empty cell is one
  static body with a `StaticCompoundShape` of the tier-1 instances of the chunk's effective placement version (not
  tombstoned, not `Cosmetic`) and the prefab static parts whose mesh name has a collision asset of the same name (poses
  from the integers: x, z in 1/256 m, y in height units or the re-snapped surface, the TrigTable yaw, scale / 1024 as a
  `ScaledShape`). A tombstone rebuilds the cells that held the changed keys, a placement version change every cell, a
  terrain edit the cells of re-snapped instances in its box. Measured (S28a, 10^4 boxes per chunk, RelWithDebInfo):
  `StaticCompoundShape` rays 0.44 us, `MutableCompoundShape` 0.61 us, spheres equal, a cell rebuild about 0.09 ms in
  both: static is kept (`PhysicsConfig::mutableCells` false). Piece edits (S30) reuse the cells; the 10^4-pieces
  rebuild cost measurement is deferred (S30 is simplified; a shape filter is the deferred fallback, §20).
- **Pieces in the cells** [exists: S30]: the chunk's pieces whose type has a collider (`PieceTypeInfo::collider`, a
  collision asset) are members of its compound cells after tier 1 and the static parts (stamped, then placed, by
  counter), binned by `cellOf` of their chunk-relative position (the one binning rule of every member); a placement or
  removal rebuilds the cell of the piece's position (`PhysicsWorld::piecesChanged`), a bulk change every cell of the
  chunk, a state or light change none; the bodies within `kMaxPieceRadius` (16 m) of the chunk wake. A pending
  residency build is rebuilt after it applies. When any piece type has a collider, every space builds chunk colliders
  and gates `chunkReady` on them, and `kMaxPieceRadius <= PhysicsConfig::requiredMargin` is checked. A streaming world
  with `terrainColliders` false builds no chunk colliders: its pieces do not collide (keep terrain colliders on for
  piece colliders). `RayHit::piece` (`hasPiece`) names the piece a ray hits (the sub-shape's user data). `collisionHash`
  covers the piece types' colliders and assets (type ID order; only with piece types).
- **Collision assets and the hash** (P15, P14): `WorldSetup::collisionAssets` (§7.9). Host and clients must agree on
  their colliders: `collisionHash` (the terrain collider parameters, the setup statics with their assets and, per
  generator and slot of the slot table's prefix, the slot's mesh names with an asset and the assets' integer data)
  travels in `JoinRequest` and the generation info (protocol 4); a client of the same build with another hash gets
  `JoinReject::CollisionMismatch`, a newer client recomputes it over the host's slot prefix. The prefab static parts' assets are
  covered by `prefabCollisionHash` over the host's plans (generation info), which a client compares over the plans it
  adopts or has; `JoinRequest` also carries the static collision hash (no slots) for worlds without generation info.
- **`ownerImpulse`** (P18): host-owned roots in S28a (`physics().addImpulse`); S29a: a host-owned character gets `J /
  mass` (the vertical part into `CharacterBody::velocity`, the horizontal part into `externalVelocity`); S29b (C15): a
  client-owned character gets it through `OwnerCommand` `kImpulse` (version 3, reliable), applied by its owner in phase
  1 the same way (`addCharacterImpulse`; no teleport counter is taken); another client-owned root is refused (owners
  simulate no other bodies).
- **Characters** [exists: S29a; plan `docs/stages/S29_characters_proxies.plan.md`, C1-C18]: an entity with `Collider`
  (convex, not a trigger), `RigidBody{Kinematic}` and the engine component `CharacterBody` (`Saved`,
  `Replicate::OwnerAuthoritative`), moved by the peer that owns it with Jolt's `CharacterVirtual`:

```cpp
enum class GroundState : uint8_t { OnGround, OnSteepGround, NotSupported, InAir, Count };   // Jolt's EGroundState
struct CharacterBody
{
    double mass = 70, maxStrength = 100;          // kg; N (pushing dynamic bodies)
    double maxSlope = 0.872664626;                // radians (50 degrees): steeper ground is OnSteepGround
    double stepHeight = 0.4, stickDown = 0.5;     // m: stairs and stick to floor; 0: off
    double gravityFactor = 1, externalDamping = 4;   // times the physics gravity; 1/s decay of externalVelocity
    bool collideWithCharacters = true;
    Vec3 velocity, externalVelocity;              // state, written by the owner's mover (externalVelocity: knockback)
    Vec3 moveVelocity;                            // S29b: the commanded velocity of the last update (before contacts)
    GroundState ground; Vec3 groundNormal, groundVelocity; Entity groundEntity;
};
inline Collider characterCapsule(double radius, double height);   // upright capsule, bottom at the entity
```

  - **Creation** (C2, C4): the physics system's `createMarked` (log order) gives a root this peer owns a
    `CharacterVirtual` (shape and inner body shape: the collider's; the inner body in the layer `CharacterInner` with
    the entity's user data, so rays, overlaps and contacts name the entity; a supporting plane at the bottom of the
    shape's bounds plus the capsule's or sphere's radius, else the smallest horizontal half extent; Jolt's enhanced
    internal edge removal; a character ID by entity index); `hasBody` stays false, `hasCharacter` is true. The
    `RigidBody` type is checked on the host only (a client default-constructs the unreplicated `RigidBody` as
    `Dynamic`); refused (no character, one log line): a child, a triangle mesh, a trigger, invalid settings. The host
    gives a client-owned character its forced-kinematic body (S28) in the layer `Character`, or
    `CharacterPassThrough` with `collideWithCharacters` false (`objectLayerOf`, one function for every peer; a
    `Collider::layer` `Character` without `CharacterBody` counts as `Auto`). Removed with the entity, a component, its
    unload or a load; recreated in the other space's system on a space change and after a component add; a client's
    in-place `Collider` change (no structural record) recreates its own character. An inner body that does not fit
    (`maxBodies`) creates no character (`overflows`) and is retried once capacity is freed.
  - **The mover** `character_physics` (phase 5 after `physics`, both roles, exclusive), per owned, simulated character
    in entity order (a missing `CharacterIntent` is a zero intent; frozen, held and invalid characters keep a zero Jolt
    velocity, which other characters read as the contact's): a `Transform` position that differs from the last written one is a game
    move (`SetPosition`, contacts refreshed; the velocity stays unless the game clears it), the rotation is set from
    `Transform`, changed settings apply in place; after a terrain change under it feet below the new surface are
    lifted onto it; an idle character does not slide down walkable ground (Jolt's sample listener); a knockback below
    1 mm/s is over; the velocity rule of §9.3; the **hold** (C9: no update, no gravity, `moverHolds` and
    `PhysicsStats::characterHolds`) when a chunk its bounds touch now or after the step has no built colliders (in a
    streaming world also `chunkReady`); `ExtendedUpdate` (stairs up to `stepHeight`, stick to floor `stickDown`) against
    `NonMoving`, `Moving` and, with `collideWithCharacters`, `Character`; the write-back only of what changed (C8: the
    position beyond 1e-6 m, so a resting character marks no `Transform`): `velocity` (Jolt's commanded velocity with,
    per contact it collided with, the fall into a walkable floor, the rise into a surface facing down and the
    horizontal speed into walls, steep slopes and ceilings removed, also from `externalVelocity`; stored without the
    external part), `externalVelocity` decayed, `ground`, `groundNormal`, `groundVelocity`, `groundEntity` (the entity
    it stands on; none for a world collider). Then the kinematic children of the moved characters. `physics().velocity(e)`
    of a character is `velocity + externalVelocity`; `addImpulse` / `setVelocity` refuse characters.
  - **Character vs character** (C6): the characters this peer simulates meet through one
    `CharacterVsCharacterCollisionSimple` per space (those with `collideWithCharacters`, entity order; rebuilt on add,
    remove or a flag change) and push each other by the contact velocity; their inner bodies (`CharacterInner`) collide
    only with `Moving` and `Trigger`, so a mover never hits them twice. A remote character is the `Character` body
    (the host's forced body moved with `MoveKinematic`; S29b's proxies), which blocks and pushes a local character the
    same way; `CharacterPassThrough` bodies are passed by every character mover (dynamic
    `Moving` bodies still collide with them). S29b: after the update the host's body of a
    client-owned character and every client's proxy of a character carry the owner's commanded velocity
    (`CharacterBody::moveVelocity`) and lie one step ahead along its horizontal part (a resting character touching a
    moving plane at distance 0 is not pushed in Jolt: the floor is solved first and the solver stops at the velocity
    reversal; a penetrating one is); the host restores the body's pose before its next update. So a remote character
    pushes a local one as a local character does; across peers the push is slower (the pushed character runs ahead of
    the pusher's view by the interpolation delay: measured 1.3-2.3 m in 2.5 s at 2.5 m/s against 2.4-3.2 m in one
    world, `character_pushes_character`).
  - Characters are centres of the collision sets; a space with a character updates every step (inner bodies never
    sleep: sensors and contacts of characters); `statistics.active` counts inner bodies. Save/load and unloading as
    bodies (C11): the `CharacterVirtual` is created in the first phase 5 after a load or reload (a save right after a
    load equals the loaded bytes); Jolt's contacts and ground velocity start fresh. A character's pushes on dynamic
    bodies are Jolt's impulses (`maxStrength · dt` per contact solve, several per update) applied after the write-back.
    Measured (S29a, `CharacterStep`): about 5-8 us per walking character on a 2 m height field among 100 boxes.
  - Not in S29: crouching / shape changes, swimming, ladders, characters standing on other characters.
- **Clients** [exists: S29b, C13]: a client creates a kinematic **proxy** body (`PhysicsWorld::hasProxy`) for each
  replicated root with `Collider` + `RigidBody` (its presence: `RigidBody` stays `Replicate::Never`) that it does not
  own, not for a `Trigger` (sensors are the host's gameplay) and not for children, within
  `SpaceTemplate::clientPhysicsRadius` of one of its own players or characters in the same space; removed beyond the
  radius + 16 m, checked every phase 5 in entity order. The layer is `objectLayerOf`'s (`Character` /
  `CharacterPassThrough` for characters, else `Moving`). Its pose for step n is the interpolation buffer's at
  `hostClock.estimate(n) - interpolationDelaySteps` (the `RenderPose` timeline of the same step), read with the const
  `InterpolationBuffer::peek` (`sample` stays phase 8's); its velocities are the forward difference to `t + 1` (a
  character standing on a moving proxy gets its ground velocity; measured: within 0.05 m on a swinging platform in one
  world, 0.17 m with a client, `character_rides_platform`); a dry buffer: the displacement from the last placed pose; a
  root that never moved has no sample: its `Transform`; a snap: zero. A character's proxy uses `moveVelocity` (above).
  Clients never update Jolt: moved proxies and inner bodies count in the broad-phase churn (`OptimizeBroadPhase` at
  64; `ProxyStep`: 0.03 ms per client step with 100 moving proxies, 0.28 ms with 1000, release). Rays and overlaps on a
  client find proxies. The client's collision sets are centred on its players and its characters (not on proxies,
  which are kinematic and never touch world colliders, nor on every replicated body); a proxy is created when the
  body's bounds (not its origin) come within `clientPhysicsRadius` of them. The host applies a client character's
  `moveVelocity` only while its owner is connected. The host's body of a client-owned character stays at the owner's last pose (no
  extrapolation, §13.4: an extrapolated pose ran into the bodies that blocked the character on its owner and shoved
  them). Proxy lag: a client collides with remote bodies' interpolated past (100 ms).
- **Weight**: a host-owned character puts `mass · g · dt` on the dynamic body it stands on (Jolt); a client-owned one
  does not (the host sees a kinematic body), so a seesaw tilts under the host's characters only [S29b limitation].
- **Pushing** [exists: S29b, C14]: the client does not know a body's mass (`RigidBody` is not replicated), so after the
  mover it sends, per character and proxy of a host-owned non-character body, the deepest contact (ties: the smaller
  sub-shape) as `PushImpulse {NetId character, body; Vec3 localPoint, normal, characterVelocity}` (owner -> host,
  `Channel::State`, unreliable; the point in the body's frame, the unit normal towards the character, the velocity the
  mover commanded); a contact standing on top of the body is not sent. The host's handler (phase 1) rejects it
  (`PhysicsStats::pushesRejected`; non-finite values and a long normal also count in `net/rejected`) unless the sender
  owns the character (an alive root with `CharacterBody`), the body is an alive host-owned root in its space without
  `CharacterBody`, the normal is a unit vector (renormalized), the velocity is within 2x the host's copy of
  `moveVelocity` + 1 m/s, the point within the body's bounding radius + 0.1 m and, in the body's present frame, within
  the character's bounds + 2 m of the host's copy of its pose, the normal points towards the character's centre (no
  pulling) and an upward push (normal.y < -0.7) touches the character's top (no lifting from beside), and the copy's
  `CharacterBody` is valid (finite settings, velocities at most 500 m/s); a body that is
  not dynamic on the host is ignored (`pushesIgnored`). The newest push per (peer, character, body) and host step is
  applied before the next update in that order with Jolt's rule against the present body (`HandleContact` without the
  penetration term): `0.9 ×` the relative speed along the normal at the point, the impulse clamped to `min(maxStrength,
  1000 N) · dt` (the host's cap on the owner's bytes), the downward part removed (`pushesApplied`). One clamped impulse per host step is weaker than Jolt's own pushes
  of a host character (per contact solve): the platformer's hero has `maxStrength` 300 N for its 20 kg crates. Whether
  a game enables it is policy (`WorldConfig::clientPush`, default true; the host's value reaches clients in
  `JoinAccept` / `Resync`, so a client never uses its own); with it off the host drops every push and clients send
  none.
- **Save/load**: Jolt state is not saved. Loading recreates bodies from `Collider`, `RigidBody` (with the saved
  velocities) and `Transform` through the structural log, like a chunk reload (§7.6); characters are recreated from
  their components (S29a). Sleeping state and contact caches start fresh, so a loaded world continues equivalently, not
  bit-identically (§8.6); a save right after a load equals the loaded bytes. Jolt assigns body IDs itself.
- Every CI job that builds the engine builds Jolt (§5.3). `world_status.physics` and the Engine tab's physics line show
  `PhysicsStats`; `chunk_info` lists the `colliders` residency part.
- **Vehicles** [exists: S28b] (P19): Jolt's `VehicleConstraint` with a `WheeledVehicleController` behind the engine
  component `WheeledVehicle` (`Saved`, `Replicate::Never`; vehicles are host-owned, §13.3):

```cpp
struct VehicleWheel { Vec3 position; double radius, width, suspensionMinLength, suspensionMaxLength,
                      suspensionFrequency, suspensionDamping, maxSteerAngle, maxBrakeTorque, maxHandBrakeTorque;
                      bool driven;                                                       // pairs (2k, 2k + 1)
                      double angularVelocity, rotationAngle, steerAngle, suspensionLength; bool contact; };  // state
struct WheeledVehicle { std::vector<VehicleWheel> wheels; double maxEngineTorque, minRpm, maxRpm;
                        std::vector<double> gearRatios; double reverseGearRatio, differentialRatio,
                        antiRollStiffness, maxPitchRollAngle; Vec3 centerOfMassOffset;
                        double forward, right, brake, handBrake;                         // input (phase 4)
                        double engineRpm; int32_t gear; };                               // state
```

  Body frame: forward -z, up +y, right +x. The constraint is created with the body of an entity with `Collider`,
  `RigidBody` (`Dynamic`, a root of the host) and `WheeledVehicle` (other bodies and invalid settings: no vehicle, one
  log line); `centerOfMassOffset` moves the body's centre of mass relative to the collider shape's
  (`OffsetCenterOfMassShape`; an addition to P19's sketch: `Collider::offset` moves shape and centre of mass together).
  Automatic transmission, one differential per driven pair, an anti-roll bar per wheel pair; the wheels cast
  cylinders against `NonMoving` and `Moving` (not sensors or characters). Phase 5: the input goes to the controller in
  entity order (throttle and steering wake a sleeping vehicle; the brakes do not, so a parked car may sleep); after the
  update the engine rpm, gear and per wheel the angular velocity, rotation angle, steer angle (positive to the left),
  suspension length and contact are written back for the vehicles whose body was active. The state is restored when
  the constraint is created (load, chunk reload, recreation): a loaded car keeps its gear and wheel spin; the clutch
  and gear-switch timers are not state (a car loaded during a gear switch continues with the clutch engaged). A frozen
  or held body keeps its constraint, disabled and without its step listener. A settings change is a `remove` + `add`
  of the component (the body is recreated, its velocities from `RigidBody`). Jolt's anti-roll bars at 6000 N/m threw
  the racing car over on landing; the default stays Jolt's 1000 N/m.

## 12. Spaces, chunks, terrain and streaming

### 12.1 Generation pipeline and chunk content [exists: S23a (pipeline, plans, hashes, saves, stamping), S23b (tombstones, content rendering), S23c (the flight demo's generator)]

- Per space instance: **world plan** (global, low resolution: biomes, river channels carved below sea level (filled by
  the sea, §10.9), roads, sites of authored places; computed once from the seed) -> **chunk generation** (terrain
  heights, tier-1 placement, grass masks) -> **prefab stamps** (authored places from prefab files: terrain patches,
  placed pieces [S30], entities, loot, entrances to other spaces). Generators and prefabs are game content
  (`samples/games/<name>/content/` or `samples/games/common/content/`, prefabs in `data/<game>/prefabs/`); the
  pipeline, the toolkit and stamping are engine mechanisms (`engine/content/`; S23a). A space can also be fully
  authored (prefabs only, e.g. a dungeon: `AuthoredSpaceGenerator`).
- **The pipeline** (`GenerationPipeline`, one per World; S23a) owns the generator list, the pinned versions and every
  instance's plan, all computed eagerly at construction and immutable afterwards (plans are small; `terrainHeight`
  runs inside `parallelEach` and the streaming pool, so nothing computes a plan lazily). **Phase A** (pure, no World:
  `GenerationPipeline::build(setup, pins, cache)`) runs first in the World constructor: the generator list and its
  registration checks, the template views, the prefab files of every plan, the space list, every plan with its
  validation, `sitesByChunk` and the plan hashes; `checkContentHashes` and a load with the saved pins use it too.
  **Phase B** (`validateEntities`), last in the constructor after `renderAssets`: the prefab entities' classes,
  component values (the world API's `checkComponentValues`; `Parent`, `NetOwner` and `SpaceLink` refused) and
  `RenderInstance` meshes. Errors are fatal in the constructor (`SAIGA_EXIT_ERROR`) and load errors in a load.
- Stamping (S23a, before streaming): the host keeps the set of chunks whose prefab entities are stamped (host only,
  saved in `CREC`); `chunkStampSystem` (phase 7, `RunOn::Host`, the first system of the phase, registered only when
  some plan has sites or a generator in use is not legacy: a load may bring plans with sites) stamps, **on the host only** (clients receive the entities by replication, §13.2) and in
  `ChunkId` order, every unstamped chunk within `SpaceTemplate::fullRadius` of a Player. The stamp list comes from the
  plan alone (`stampList(ChunkId)`: the prefab entities of the chunk's sites, rotated by the quarter turns, `y =
  baseHeight + prefab y`, yaw composed), no chunk is generated; spawns go through commands
  (`World::spawnByClassDeferred`), the component values are merged after `configure()` / `onSpawn()` by the world
  API's path (`mergeComponentValues`, the flush-safe `World::addDefaultById`), `SpaceLink.target` and `arrival` come
  from the plan. The record and the stamped entry are written by a command recorded before the chunk's spawns, so all
  apply at the same flush. Stamped pieces [exists: S30]: a prefab's `"pieces"` (type name, exact position, yaw) are
  base content from the plan alone (`GenerationPipeline::stampedPieceList(ChunkId)`: the chunk's sites in
  `sitesByChunk` order, then the prefab's pieces; a piece's counter is its index), checked against the registered
  piece types in phase B; their hash is a sixth section `pieces` (`hashPieces`, `saiga.content.pieces.v1`) **outside**
  the chunk total (stored bases pin `hashTotal`'s formula, S27d), listed in the committed file only for chunks with
  stamped pieces; `prefabContentHash` appends the pieces only when a prefab has some (every existing plan hash and
  `GENR` pin stays valid). The engine test generator's v4 adds the site of `test_piece_wall` (a new entry; v1-v3
  unchanged; no regeneration of the committed hashes).
- Deterministic and identical on every machine (R-CONTENT-1). Each tier-1 instance has a stable
  `InstanceKey {uint32 generatorSlot, uint32 counter}`; tombstones name keys (S23b).
- **Generator contract** (needed for far sets, §10.4): (a) terrain height is point-evaluable from the world plan:
  `Generator::height(version, plan, x, z)` is the **natural** terrain; the pipeline composes the site patches
  (`GenerationPipeline::height`, `gen/SitePatch`: quarter turns, weights 0..256, `h = natural + floor((baseHeight +
  patch - natural) * w / 256)`), so `height()`, the tiles, `terrainHeight`, S27's far sets and S30's far meshes give
  the same result; (b) a tier-1 candidate is a pure function of (generator slot, chunk, counter): position and
  acceptance depend only on the world plan and point-evaluated terrain, never on other candidates (spacing from
  jittered grids; `contentHash64` is the only randomness); counters are ordered by importance (§10.4: a version with
  the hierarchical order `gen/HierarchicalOrder` and a thinning curve `keptCount(version, slot, L)`; S27a; released
  row-ordered versions keep every candidate at every far level); (c) **sites**
  (authored places) are part of the world plan with footprint, height patch and exclusion mask: the pipeline applies
  the exclusions to candidates and grass cells (each point inverse-rotated into the site's local frame and tested
  against the local half-open rectangle), and a site's pieces provide a far mesh generated per region from the plan's
  site list without chunk generation [deferred: S30 is simplified]. Stamped terrain and stamped pieces are base content,
  not modifications; only later edits are. Piece modifications are: placed pieces (full records), a tombstone set of
  stamped piece keys, and state overrides for stamped pieces by key; the region summary lists the tombstoned stamped
  keys for the site far meshes [deferred]. A CI test [exists: S27a] (`FarSet.DirectEqualsFilteredFullChunk`) generates far bands directly (no chunk base)
  and compares them with the filtered full chunk field by field, at every level, for a hierarchical and a row-ordered
  version, including the chunks of two sites. Integer generators' heights including the site patches lie in `+-kTerrainHeightLimit` (checked in every
  build); `HookGenerator` clamps its hook results (`clampTerrainHeight`, E7).
- **Quarter turns and yaws** (fixed; they enter the hashes): a site's rotation is `quarterTurns` (0..3) times 90 degrees
  about +y in the yaw direction (yaw θ maps local `(x, z)` to `(x cos θ + z sin θ, -x sin θ + z cos θ)`): a local
  point maps to `q = 1: (z, -x)`, `q = 2: (-x, -z)`, `q = 3: (-z, x)`, then the site origin is added; the inverse of
  `q` is `4 - q`. Point tests inverse-rotate the point; rotated **areas** (`sitesByChunk`, the inside-space and overlap
  tests) use the closed integer bounds of the rotated corners (conservative by the boundary line: a footprint ending on
  a chunk border is also listed in the next chunk; touching footprints overlap; a footprint ending on the space edge is
  inside). A stamped entity's or static part's yaw is `uint16(prefab yaw + quarterTurns * 16384)`.
- **Space instances** (S23a): the pipeline builds the list: (1) the overworld (template 0, the world seed); (2) the
  instances the generator lists in space 0's `plan.spaces` (seeds chosen by the generator; convention
  `hashCombine(hashCombine(seed, fnv1a64("listed")), i)`); (3) per site of space 0 in site order, per entry of its
  prefab's `spaces`: `{template, siteSeed, parent 0, siteKey, link}` with `siteSeed = hashCombine(hashCombine(seed,
  fnv1a64("site")), key)` for link 0 and `hashCombine(siteSeed(link 0), link)` for link > 0 (domain separated, D11);
  (4) one instance per template not referenced by 1-3, in template order (`hashCombine(seed, templateIndex)`; with
  `FlatGenerator` and no sites the list is exactly S21's). `SpaceId` = index; every other instance's plan is the same
  in/out `plan()` call with its seed and template view, with no listed spaces and no site prefabs with `spaces` (no
  nested instances). `SpaceLink::target` is filled at stamping from the plan (`"link"`: the instance of (site, link);
  `"parent"`: the creating space, the arrival relative to the creating site's origin, rotation and base height). The
  list is part of the pinned plan version; spaces are not created or deleted at run time (§20). Prefix rule: a template
  appended to the setup adds an unreferenced instance at the end, so a save with fewer spaces loads (its spaces are a
  prefix); an instance inserted in the middle is a load error. Enclosed sites (`AuthoredSpaceGenerator`) lie at the
  centre of the middle chunk (E4) and reserve the whole space.
- **Content hash** (S23a, `gen/SectionHash`, `ContentHash`): per chunk five sections, each its own FNV-1a 64 `Hasher`
  seeded with `fnv1a64("saiga.content.<section>.v1")`: `heights` (u32 samples per side, u32 spacing, every i32 sample;
  enclosed: u32 0, u32 0), `tier1` (u32 count; per instance in (slot, counter) order: u32 slot, counter, meshSlot, i32
  x, z, y, u32 yaw, scale, flags), `grass` (u32 size, every u8), `stamps` (u32 count; per record: u32 site key, u32
  entity index, string prefab, u32 prefab version, string class, i64 x, z, i32 y, u32 yaw) and `statics` (u32 count;
  per part: u32 site key, u32 part index, string mesh, i64 x, z, i32 y, u32 yaw); the total (`saiga.content.total.v1`)
  over u32 space, i32 chunk x, z, u32 pinned and placement version and the five hashes. A plan hash
  (`saiga.content.plan.v1`: seed, pinned version, the template view, the sites incl. their prefab content hashes, the
  listed instances, the biomes and rivers grids; `cloudCoverage` and slot mesh tables are not hashed) per space and a
  combined plan hash (`saiga.content.plans.v1`: u32 N, per SpaceId the template index, generator name and plan hash).
  A change of a layout is a new `.v2` seed name and a new file entry. **The committed file**
  `data/tests/engine/content_hashes.json` (`ContentHash.CommittedHashesReproduce`, the engine test generator
  `TestTerrainGenerator` of `tests/content_test_generator.h`): per setup entry (seed as a string, generator versions,
  plans by SpaceId, the combined plan hash, listed chunks with their sections, a digest over a chunk block of space 0
  and every site chunk of space 0, the toolkit hashes); `checkContentHashes(setup, file, update)` (phase A only, an
  engine function games call from a scenario, S23c) compares or, with `SAIGA_UPDATE_CONTENT_HASHES=1`, rewrites it and
  fails. It runs on the GCC, Clang (with `SAIGA_CONTENT_UBSAN=ON`: trapping UBSan on `engine/content/` and
  `test_engine_content`) and MSVC CI jobs. Committed hashes are never regenerated for a shipped version (a hash change
  for an existing version is a bug); a new version adds an entry. Games keep their own file and scenario (S23c: flight's
  `data/flight/content_hashes.json`, checked by the `localOnly` game scenario `flight_content_hashes`; updated with
  `SAIGA_UPDATE_CONTENT_HASHES=1 ./build/samples/games/game_flight --scenarios flight_content_hashes`, which writes only
  the source tree's file and fails; the games are not run by CI, so the game file is checked locally, its toolkit and
  pipeline by the engine file on all CI compilers). S27a: an entry may carry an optional **far block** (`"far":
  {"thinning": {generator: far hash}, "nodes": {"space:level:x:z": far base content hash}, "digest"}`; the file's
  format stays 1, `checkContentHashes` skips it), checked by `checkFarHashes` (`FarHash.CommittedFarBlockReproduces` in
  `test_engine_far_content`, also updated with `SAIGA_UPDATE_CONTENT_HASHES=1`); the engine file's v3 entry (the test
  generator's hierarchical version) has one over the level-1..3 nodes around site 0 and the shrine.
- **Integer only, enforced three ways** (R-CONTENT-1): the `ContentLint` test (a tokenizer and token rules over the
  generator files: `engine/content/gen/` (S27a: incl. `HierarchicalOrder`, `FarThinning.h`, `FarGeneration`), the interface headers `Generator.h`, `WorldPlan.h`, `ChunkContent.h`,
  `engine/world/SpaceKind.h`, the test generator and games' `content/` directories) refuses floating literals and
  types, `long`, `size_t`, libm names (qualified or not), unordered containers, distributions, `rand`, `Rng`,
  `std::hash`, `kHeightUnit`, `chunkSize`, `chunkOrigin`, the double math types, `SpaceTemplate` and includes outside an
  allow-list; the committed hashes on three compilers; trapping UBSan on the Clang job. The toolkit
  (`gen/FixedMath.h`: floor division and shifts, `mulShift`, `lerpQ16`, the quintic `smoothQ16` with Q32
  intermediates, `isqrt64`; `gen/TrigTable`: a quarter-wave sine table of 2^17 steps per turn in Q30 from an integer
  Taylor series; `gen/IntNoise`: `contentHash64` (splitmix64 chained, the only randomness), `gradientNoise`,
  `valueNoise`, `fbm`, `ridged`) and its rules (`FixedMath.h`: narrow types cast before multiplying, unsigned left
  shifts, explicit narrowing casts, sort on unique keys) are shared by every generator. Generators see only the
  integer template view `GenerationTemplate` (name, kind, template index, spacing, size, sea level).
- **Generator versions** (§15.3): a world pins the versions it was created with.

```cpp
class Generator   // engine/content/Generator.h [exists: S23a]; implemented by games
{
   public:
    virtual ~Generator() = default;
    virtual const char* name() const = 0;          // saves, messages and the hash file name generators by name
    virtual uint16_t version() const = 0;          // the newest version; every older one stays callable
    virtual std::vector<GeneratorSlot> slots() const = 0;   // append-only; {name, flags, meshes}: name and flags are
                                                   // content (GENR, the generation info), meshes presentation only
    virtual bool integerOnly() const { return true; }       // false only for the float prototype fixture
    virtual bool legacyTerrain() const { return false; }    // heights equal a pre-S23 hook: no slots, no sites, no
                                                            // generation state
    virtual bool hasTerrain() const { return true; }        // false: flat at 0, nothing drawn (World::spaceHasTerrain)
    // `version` is the pinned plan/terrain version for plan() and height(), the chunk's placement version for
    // candidate() and grassMask() (§15.3). plan() is in/out: seed and space (the integer template view) are set by the
    // pipeline before the call and must not change (checked); it fills sites, spaces and grids and may call height()
    // once the grids height() reads are filled
    virtual void plan(uint16_t version, WorldPlan& plan) const = 0;
    virtual int32_t height(uint16_t version, const WorldPlan& plan, int64_t x, int64_t z) const = 0;
                                    // the natural terrain; x, z: integer metres; result: height units (1/1024 m)
    virtual bool candidate(uint16_t version, const WorldPlan& plan, ChunkId chunk, uint32_t slot, uint32_t counter,
                           Candidate& out) const = 0;   // false: rejected
    virtual uint32_t candidatesPerChunk(uint32_t slot) const = 0;   // <= 2^24
    virtual uint32_t keptCount(uint16_t version, uint32_t slot, int level) const = 0;
                                    // [exists: S27a] far level L keeps counter < keptCount at placement version v
    virtual void grassMask(uint16_t version, const WorldPlan& plan, ChunkId chunk, GrassMask& out) const = 0;
    virtual GeneratorRetirement retirement() const { return {}; }
                                    // [exists: S27d] {storeBelow, callableFrom}: the retired placement versions (§15.3)
};
struct WorldPlan { uint64_t seed; GenerationTemplate space;              // set by the pipeline
                   std::vector<Site> sites; std::vector<SpaceInstance> spaces;
                   PlanGrid biomes, rivers;                             // integer grids at plan resolution
                   std::map<ChunkId, std::vector<uint32_t>> sitesByChunk; };   // filled by the pipeline
struct Site { uint32_t key; std::string prefab; uint16_t prefabVersion; int64_t x, z;   // integer metres
              uint8_t quarterTurns; int32_t baseHeight;   // prefab y = 0 (convention: the natural height there)
              int32_t footprint[4]; };                     // [x0, z0, x1, z1) local metres; the prefab's lies inside
struct SpaceInstance { uint16_t templateIndex; uint64_t seed; SpaceId parent; uint32_t siteKey; uint8_t link;
                       uint8_t origin; };                  // overworld, listed, site, unreferenced
struct Candidate { uint16_t meshSlot; int32_t x, z;   // 1/256 m, chunk relative; y = the terrain surface of
                                                      // §12.2 at (x, z) from the base-spacing height() samples
                                                      // (integer barycentric, 1/1024 m, rounded toward -inf)
                   uint16_t yaw;                         // index into the integer sin/cos table
                   uint16_t scale;                       // 1/1024
                   uint32_t flags; };                    // game bits: hashed, not interpreted
enum SlotFlags : uint32_t { ReSnapOnEdit = 1, TombstoneOnEdit = 2, Cosmetic = 4 };   // per slot: one edit flag;
                                                                                     // Cosmetic: no collider (§11)
// GeneratorId 0 is the engine's FlatGenerator (flat, no terrain, legacy); a template names its generator
// (SpaceTemplate::generator). Registration checks (every build): at most 200 slots (200-255 are engine keys),
// candidatesPerChunk <= 2^24, unique slot names, one edit flag per slot, per version 1..version() keptCount(v, slot, 0)
// == candidatesPerChunk and non-increasing over the levels 0..kMaxFarLevels - 1 (S27a), unique names and IDs, every template's generator registered, a legacyTerrain generator without slots
void GeneratorList::add(GeneratorId id, std::shared_ptr<const Generator> generator);
// The engine converts exactly to double (ContentConvert: positions by a power-of-two scale, rotations from the trig
// table's Q30 values scaled by 2^-30, not normalised: within 2^-28 of unit length; scale / 1024) and maps meshSlot to
// MeshId through the slot mesh table (S23b: the content render sets, §10.1); the content hash covers the integers.
// Prefabs: <dataDirectory>/prefabs/<name>.json (v1) or <name>.v<N>.json with terrain patches, exclusions, entities
// (components as visit JSON), SpaceLinks, spaces and static geometry; pieces [S30]. Loaded by the pipeline (one file
// per prefab version, §15.3; not the data files of §14).
```
- `HookGenerator` (`engine/terrain/`, not content, not linted) adapts an S20 height hook (`TerrainHeightHook`, called
  with `plan.seed`) to the interface: clamped heights, no slots or sites, `legacyTerrain`, with terrain, S20's grass
  rule for its masks (S23b: its exact thresholds, `grassRule()`, are the terrain's mask rule of a legacy space, §10.1). The games' prototype fixture is the `HookGenerator` "prototype" (float noise, `integerOnly()`
  false; `samples/games/common/PrototypeSpace.h`), used by `game_world` and racing (H18 of the S27 plan; flight until S23c).
- **The first game generator** (S23c; S27e: version 2, placement only, the hierarchical counter order and the thinning
  curves of §10.4, its entry and far block in flight's hash file, §18.4): flight's `OverworldGenerator` "flight_overworld" v1
  (`samples/games/flight/content/`, linted): land over the whole 32 km space at base spacing 1 (after the live demo:
  a continent mask of an 8 km fbm with coasts, islands, bays and inland seas, about 66 % land, the space edge falling
  to the ocean, at least 2.9 km of land around the demo's circuit in the centre of the space with mountains and lakes
  in view from 3.3 km on; mountain ranges up to about 1040 m along the zero band of an 8 km noise, rivers from the
  foothills down the continent to the sea or into a lake, lowland lakes),
  the `biomes` (256 m, the meadow / forest value) and `rivers` (64 m, the valley weight) plan grids filled first in
  `plan()`, heights in a fixed order (sea floor or land base with the ranges, clamp, shore band, valleys, range check),
  the slots spruce and broadleaf (`TombstoneOnEdit`, one 8 m grid shared by species) and rock (`ReSnapOnEdit`, 32 m),
  grass from the natural heights on a 4 m lattice, the fixed ruin (key 1, its ground checked in every build) and grid
  ruins on a 2 km grid over the space (prefab `data/flight/prefabs/ruin.json`). About 50-58 ms of heights per land
  chunk (single-threaded, -O2; the land disc had 32 ms).
- **Chunk content** (`ChunkContent.h`): `ChunkBase` (keyed by generator, pinned version, plan hash and chunk: the
  level-0 heights at the base spacing, S20's layout), `ChunkPlacement` (keyed by the chunk's placement version: the
  tier-1 instances sorted by (slot, counter), the grass mask with excluded cells cleared, every section hash and the
  total), `StampRecord` / `StaticPart` (the plan-only lists). Accessors: `chunkBase(ChunkId)`, `chunkPlacement(ChunkId,
  placementVersion)` (synchronous: a cache hit or inline generation, never a wait), `ContentSource::requestPlacement`
  (the pool form, D8), `stampList` / `staticList`, `height(space, x, z)` (a lock-free, allocation-free point query;
  S20's `TerrainHeightSource` of every space is it). `World::contentHash(ChunkId)` gives the total at the current
  placement version.
- **Content cache** (`ContentCache`, `WorldSetup::sharedContent`, one per setup): thread safe; plans and prefabs never
  evicted, chunk entries LRU by a byte budget (256 MB). Keys: the generator's registration identity (name, version,
  slot table; another identity under a known name on one cache stops the program), then plans by (name, pin, seed,
  template view, SpaceId), bases by (name, pin, plan hash, chunk), placements by (name, placement version, plan hash,
  chunk). In-flight rule (D8): a pool job registers its key when it starts; another pool job waits for a running
  generation of the same key; a synchronous requester never waits (it generates inline); the first insert wins. The
  terrain pyramid of a space (S20's 32 m point grid of the composed height, through `TerrainHeightSource::cachedGrid`
  of `GenerationPipeline::heightSource`) is cached too, never evicted, by (name, pin, plan hash, SpaceId, grid size):
  the worlds of one cache generate it once.
- **Chunk records** (`ChunkRecords`, World state, `CREC`; S23a, S23b): `ChunkRecord {uint16 placementVersion;
  std::vector<InstanceKey> tombstones}` (sorted, unique) on every peer, plus the host-only stamped set. A record means
  "this chunk's tier-1 content is fixed at this placement version". Which chunks have one (E10): the chunks the host
  stamps (host only, at the current version: the host must save which chunks are stamped), every chunk with a
  tombstone (every peer), and a record received or loaded with another placement version; a terrain edit creates
  none. Spaces whose generator has no slots never get a tombstone. The **effective record** of a chunk without one is
  `{current placement version, no tombstones}` (`World::effectiveRecord` / `effectivePlacementVersion`; equal on host
  and clients: a client adopts the host's pins, S26). **No sequence in the record**: a tombstone advances S22's
  per-chunk sequence (`TerrainEditStore::bumpSequence`; a tombstone-only chunk gets S22's entry without deltas, saved
  by `TERR`, sent in S26's `ChunkSnapshot`). At most `kMaxChunkTombstones` (2^20) keys per record (S26, D14). Every
  writer calls `World::onRecordChanged(chunk)` after a change (host tombstones and tombstone-on-edit, stamping, the
  client's snapshots, tombstone messages, unloads and `Resync` clear, a host load's commit per
  chunk with a record before or after): it reaches the content render sets and the grass masks (§10.1).
  `ChunkRecords::injectForTests` (test only). S25: in streaming worlds every chunk that became resident gets a record at the current version (§15.3; the one writer that calls no `onRecordChanged`: the effective record does not change).
- **Tombstones** (S23b, §12.5): `World::tombstone(ChunkId, InstanceKey)` on the host, validated at the call
  (`checkTombstone`), idempotent, a command during a step; `World::tierOnePosition(chunk, key)` (an optional exact
  position: `ReSnapOnEdit` instances at the current surface, `TombstoneOnEdit` ones at their generated y; empty for a
  key that is not an accepted, not excluded candidate).
- A chunk holds: terrain tile(s), tier-1 arrays per mesh, grass mask, placed pieces, static colliders,
  plus its **modifications** and the serialized entities of §9.6. **Modifications are state, not a log**: the current
  edited height tile (stored, saved and sent as the difference from the chunk's base, zero where unedited, zstd
  compressed), the tombstone set, the edited grass mask and the piece modifications. Brushes exist only on the
  host; applying one updates the state. Every chunk has a modification sequence number (uint32, saved),
  incremented by every applied modification. The modification state (plus the stored base of retired versions, §15.3)
  is what the save stores and what a client receives; entity groups stay on the host.
- **Terrain modification state** [exists: S22] (`engine/terrain/TerrainEditStore`, owned by the World): the deltas
  (edited height minus the generated base) in 16 x 16 blocks keyed by space sample (`TerrainEditBlock`; one copy per
  sample, chunk borders shared; an unallocated block reads 0; a block is allocated only for a non-zero delta that
  differs from the current one, on every path; no stored base: the base is the pure base function
  `TerrainSystem::sample`); per chunk with state a `TerrainChunkEdits` entry in `ChunkId` order (sequence,
  nonZeroSamples, a local terrain revision, the cached content hash). A chunk has state iff its sequence is > 0; the
  sequence increments for every chunk whose closed N x N range contains a changed sample (a changed border sample
  increments every chunk that contains it) and for S23b's tombstones (`bumpSequence`); it stays in `TerrainEditStore`
  for all spaces (E10). A chunk "has deltas" (a terrain record) iff nonZeroSamples > 0. The revision (F1) is the store's
  monotone delta-change counter at the last change of a delta of the chunk's closed range (not saved, hashed or sent;
  `bumpSequence` alone does not change it); the edited grass masks key their staleness on it. The dense per-chunk form
  (N x N, row = z) exists only in saves, messages, hashes and replica comparisons. Never evicted (S25, G2: the modification state stays in memory; the chunk store holds it durably, §15.1).

### 12.2 Height-map terrain [exists: S20 (height tiles), S22 (terraforming)]

S21 (A2): `terrainHeight` of an enclosed space (and of a hook-less open-world space) is 0, the floor plane; the
kinematic mover walks on it (S29a's physics mover walks on the colliders; S28a: the physics floor plane of such a space
equals it, unless `SpaceTemplate::floorPlane` is false) (S23a: a space's height comes from its generator; an enclosed space has none).

- **Integer heights**: int32 with the fixed unit `kHeightUnit` (1/1024 m, `constexpr double` in
  `saiga/core/math/ChunkId.h`, no offset), bounded by `kTerrainHeightLimit` = 2^23 units (+-8192 m, S20, A18: every hook
  result is clamped to it with `clampTerrainHeight`; S22 clamps edits; S23a's integer generators are checked to stay
  within it, a `HookGenerator` clamps). Tiles,
  pyramid, CPU queries, physics, saves, content hashes, network rectangles and the generators use the same integer
  values. A10 (S20, replaces "R32F tiles"): the GPU terrain set is int32 storage buffers (`TerrainAtlas`: an atlas with
  `streamedLevels * tilesPerLevel` layers, the page entry is the layer only, the pyramid, the page table, the grass
  masks) filled by buffer copies through the scene's terrain upload queue with a per-frame byte cap; the shader subtracts
  one frame-global reference height and scales by `kHeightUnit` (exact: every difference is below 2^24). The pyramid is
  fixed at 32 m for both spacings, the CDLOD root nodes are 4096 m, node origins are integers relative to a per-frame
  64 m anchor, and the node bounds are hierarchical (a parent's box contains what its resident descendants draw). A1
  (S20): the node grids have skirts (the prototype CDLOD had none), because refinement depends on residency; their
  depth is the node's height range, at least two spacings. The LOD distance (S20 implementation review) is relief
  independent: `sqrt(dxz^2 + hc^2)` with `dxz` the horizontal distance to the node (the CPU selection) or vertex (the
  morph in the shader) and `hc` the camera height above the surface under it, one value per frame
  (`TerrainAtlas::surfaceHeightEstimate`); with the horizontal range minimum this keeps the coarse side of every level
  border unmorphed at any relief. Skirt fragments shade with their edge vertex's normal. The terrain is a pure height
  field: no holes, caves or overhangs (those are separate spaces, §12.4, or meshes placed on the terrain).
- **Terrain surface**: every consumer (render mesh, Jolt collision, `terrainHeight`, candidate y, re-snapping) uses the
  same triangulation: two triangles per cell with the fixed diagonal from (x, z) to (x+1, z+1) in sample coordinates,
  CPU consumers interpolate with integer barycentric weights, rounded toward negative infinity (double queries
  interpolate the same triangles exactly); Jolt and the GPU agree within their quantization and float error (§11; S28a:
  Jolt's height fields split cells along the same diagonal, the collider within 0.1 mm of `terrainHeight` at 16 bits
  on steep terrain).
  Implemented in `saiga/core/math/TerrainSurface.h` (S20): `terrainSurfaceUnits`, `terrainSurfaceDouble`,
  `terrainGridTriangles`, the hook type and `TerrainHeightSource` (A22, E7: a callable over integer metres with the seed
  bound; `fromHook` clamps). A2: S20 moved every consumer from the prototype's (1,0)-(0,1) split to this diagonal (the
  goldens were regenerated).
- **Scope before S23a** (S20, S22): tiles of all levels are generated on demand from `SpaceTemplate::prototypeHeight`
  (A5, A6: the prototype hook `prototypeHeight` in `vulkan/world/PrototypeTerrain`, the S01 noise evaluated per point,
  continuing beyond the prototype's 8 km with its 819.2 m border falloff at the edges of the 32 km space; the template
  that uses it is built in `samples/games/common/PrototypeSpace.h`; tile, pyramid and grass-mask generation are pure
  functions in `vulkan/scene/TerrainTiles`, wrapped by the engine's `TerrainGeneration`; integer format; R-CONTENT-1
  applies from S23a) on the streaming pool, by camera distance, with an LRU budget per level; S22 introduces the
  modification state of §12.1 (the deltas and the per-chunk sequence; saved in `TERR`, §15.1). Simulation height
  queries (`terrainHeight`, mover, edits) evaluate the prototype height hook exactly if the base tile is not resident
  (the asynchronous path is visual only). From S23a every space's height source is its generator through the generation
  pipeline (`GenerationPipeline::heightSource`: the natural height with the site patches composed; the prototype hook
  is the `HookGenerator` "prototype"); S20's tile and pyramid functions take it as their `TerrainHeightSource`
  unchanged. S26 (§13.2): a client holds the modification state of the chunks it subscribed only (a world without
  streaming subscribes every space); an unsubscribed chunk's entry and record are dropped and the samples of its closed
  range that no other subscribed chunk contains are zeroed (D10; before S26 clients kept every edited sample). S24: the
  residency (§12.3) pins the level-0 base tiles of the resident chunks of every space in `TerrainStore`
  (`TerrainSystem::pinSimulationTile`, a tile sharing the `ChunkBase`'s heights); a tile is visual (stored by a visual
  completion or desired by the view; the visual budget `tilesPerLevel` counts these only, eviction clears the flag) and
  / or pinned; a pinned tile survives eviction and the view-space switch, the sink holds only visual tiles. The chunk
  store (S25) keeps no bases (S27d: the stored placement bases of retired versions, §15.3, are World state saved in
  `BASE` / `RBAS`; heights are never stored).
- The base spacing is a `SpaceTemplate` parameter (1 m with 257 x 257 tiles, or 2 m with 129 x 129 tiles; shared
  borders); `samples/games/world` uses 1 m (the engine default stays 2 m); coarser levels double the spacing (level L
  covers 2^L chunks) and are streamed by distance; a coarse whole-space pyramid (e.g. 32 m) is always resident on CPU
  and GPU. GPU: texture-array atlas with a page table.
- CDLOD refines a node only if its tiles are resident. The view distance does not depend on the load radius.
- **Visual streaming (S20)**: `TerrainSystem` (owned by the World, `World::terrain()`) streams the tiles of the view
  camera's space (A13: requested by `EngineApp` between steps through `updateView`, not from phase 7; S24 adds the
  players' residency) with the desired set per level within `residencyRange0 * 2^k` of the same LOD distance as the
  pass (horizontal distance to the tile, camera height above `height(camera.xz)`; so every node the pass refines into
  is desired) (truncated nearest-first to `tilesPerLevel`), the pyramid first, coarse levels first at equal distance
  ratio, LRU eviction, at most `uploadsPerFrame` tile sends per update, grass masks within `grassRadius` (3D distance
  to the chunk's box: the grass fades by its 3D distance) (`TerrainViewSettings`, R-MECH-1).
  `completeView` blocks until the desired set is resident and sent (the app's complete points: the first frame,
  captures, the benchmark frames). A24: only `updateView` / `completeView` request terrain, and only the app calls them
  for its view world; a render sink alone (every scenario world has a `RecordingRenderSink`) requests nothing and starts
  no pool. Every tile, pyramid and mask reaches the sink through the single send point (S22 merges its edits there). A19
  (D5, D6): `readiness(space, camera, radius)` is the fraction of the pyramid plus the desired tiles within the radius
  sent to the sink; the sink holds one GPU terrain set (the camera's space), rebuilt on a space or layout change
  (`clearTerrain` for a view space without terrain); other spaces keep only their CPU pyramid.
- **Terraforming** [exists: S22] (engine mechanism; whether, where and how strongly a game terraforms is policy, R-MECH-1,
  as are limits and protected areas): `void World::editTerrain(SpaceId space, const TerrainBrush& brush)` with
  `TerrainBrush {enum Op : uint8_t {Add, Subtract, Flatten, Smooth, Count} op; Vec3 center; double radius, strength;}`
  (`engine/terrain/TerrainBrush.h`, a nested visit struct). center x, z is the brush centre, y the Flatten target (finite
  for every op, used only by Flatten); radius in (0, `kMaxBrushRadius` = 128 m] (a brush touches at most 2 x 2
  chunks); strength in metres at the centre for Add / Subtract ([0, `kMaxBrushStep` = 64 m]) and the blend factor at
  the centre for Flatten / Smooth ([0, 1]). Host only; the space must exist and be an open world (with or without a
  height hook: a hook-less space has base 0 and is not drawn, D1); `validateBrush` checks every field on the doubles
  before anything is quantized (finite values, the op, the ranges, x and z within the space +- `kMaxBrushRadius`, a
  Flatten target within +-8192 m). Role, space and brush are checked at the call (also during a step): a violation
  stops the program in every build (`World::checkTerrainEdit` is the non-fatal check of the world API). During a step
  the edit is a command applied at the phase flush in recording order, between steps at once; not in `parallelEach`.
  - **Integer kernel** (`BrushKernel`, R-DET-1; committed result hash in the tests): quantization by exact operations
    (centre and radius in 1/256 m with `floor`, `r >= 1`; the Flatten target in height units; the Add / Subtract step
    in height units; the Flatten / Smooth factor in 1/65536); a sample is affected iff it lies strictly inside
    (`d2 < r2`); the quartic falloff `(1 - t^2)^2` as `t2 = floorDiv(d2 << 16, r2)`, `u = 65536 - t2`,
    `w = (u * u) >> 16`; Add / Subtract `h +- ((s * w) >> 16)`; Flatten `h + roundShift16((cy - h) * g)` with
    `g = (f * w) >> 16` (never overshoots; strength 1 sets the centre exactly); Smooth `h + floorDiv(2 (sum - 9 h) g +
    9 * 65536, 18 * 65536)` over the 3 x 3 pre-edit samples (indices clamped to the space; one rounding to the
    nearest, ties toward +infinity); all reads from the pre-edit copy (order independent), int64 throughout; then
    `h' = (v == h) ? h : clamp(v, +-kTerrainHeightLimit)` and a sample is changed iff `h' != h` (decided after the
    clamp: an Add at the limit changes nothing).
  - **Application** (`applyTerrainEdit`, engine-internal, serial on the main thread): quantize; gather the base (row
    copies of resident level-0 tiles, else `TerrainSystem::sample`, counted in `baseHookSamples`) and the pre-edit
    heights; kernel; reserve (the delta blocks of changed samples, the entries of new chunks, the host state list
    entry; S23b: the tombstone-on-edit keys are computed here and their records, key capacity and send-list entries
    reserved); commit without allocation (the deltas, `bumpSequence` of every chunk whose closed range contains a
    changed sample, one `TerrainModification` entry with one part per such chunk, then the tombstones); one
    `World::onTerrainChanged` with the changed box. An edit that changes nothing changes no state.
  - **Tombstone-on-edit** [exists: S23b] (state, host; `reserveEditTombstones` / `commitEditTombstones` in
    `content/Tombstones`): for every changed chunk of a space whose generator has `TombstoneOnEdit` slots, the chunk's
    `ChunkPlacement` at its effective placement version (synchronous, cache); its non-tombstoned instances of those
    slots inside the changed box grown by one sample; their y from the post-edit samples (the kernel's output where
    changed, `terrainSample` elsewhere) with chunk generation's integer surface rule (`tierOneSurface`); every key
    whose y differs from its generated y is tombstoned, in `ChunkId` then key order, after the edit's terrain part
    (sequences and send list), then `onRecordChanged` per chunk. A throwing generation leaves the world unchanged.
    `TerrainEditResult::tombstoned` lists them; `edit_terrain` reports them.
  - **Re-snap** [exists: S23b] (derived, every peer with content sets; not saved or sent): `onTerrainChanged` hands the
    box to the content render system's queue (only while it has sets; one merged box per chunk), drained by the next
    view update or `Players` pass: `ReSnapOnEdit` instances in the grown box get y from the surface rule over
    `terrainSample`, `updateInstances` for the changed index range; a set built later re-snaps at creation. S22's
    visual dirty queue is not used.
  - **Edits never change base tile data** (D3): the `TerrainStore` keeps the generated base; the deltas are merged into
    every tile and pyramid when it passes `TerrainSystem`'s send point and patched afterwards through `patchTerrainTile`
    / `patchTerrainPyramid` (the dirty queue: tile boxes of the view space, pyramid boxes per space; the patch step of
    `updateView` within `TerrainViewSettings::editSamplesPerFrame` samples, split by rows; `completeView` drains all);
    grass masks of chunks with deltas are recomputed from merged level-0 heights on the streaming pool (at most
    `editMasksPerFrame` submissions per update; a result is kept only while the chunk's terrain revision is unchanged
    and its mask is still desired; never the base mask of an edited chunk). The visual work is the frame profile's
    `frame/render/terrain_visual`.
  - **Events**: `TerrainEditedEvent` (§7.7) is the broadcast of every applied change; `onTerrainChanged` is the single
    engine path (events, the visual dirty queue, S23b's re-snap queue of the content sets), `World::pendingTerrainChanges()` lists the
    in-step changes whose events are not emitted yet. The "affected tier-1 instances and pieces" of an edit: S22 reports
    the changed box; S23b adds its tombstones (computed in the edit's reserve step, written in its commit) and re-snaps
    from `onTerrainChanged`. S30: terrain edits never move or remove pieces (placed or stamped); pieces float above or
    sink into edited ground; a game that wants otherwise queries `piecesInBox` over `TerrainEditedEvent`'s box (policy). S27a: far node re-snaps and tombstones (`FarContentSystem::terrainChanged`
    queues the boxes per installed node, drained `resnapsPerUpdate` instances per update; tombstone-on-edit reaches the
    nodes through `onRecordChanged`); region summaries are derived, not stored (`FarSummary`; S27b: a streaming host bumps
    the chunk's revision and resends the summaries of the subscribed nodes, a streaming client's coarse terrain merges
    their level-L deltas, §13.2). Collider patches [exists: S28a: synchronous, every peer, §11 (P13)];
    far meshes [S30] follow with their stage (S27c: an impostor is per mesh, an edit rebuilds none).
  - **Reads**: `int32_t World::terrainSample(space, i, k)` = `clampTerrainHeight(base + delta)` (never allocates; the
    clamp bounds received or loaded sums, which are not checked against the base); `World::terrainEdits()` (the
    `TerrainEditStore`, read-only).
- `world.terrainHeight(space, x, z)` (double; A16: x and z clamped to the space) is exact everywhere: the three samples
  of the containing triangle come from `terrainSample` (S22: base + delta; the base from the resident level-0 tile,
  otherwise exactly from the generation pipeline's height (S23a; before S23a the prototype height hook), so edits are visible from the
  requesting step on. The pyramid is used only for rendering: nothing in the simulation reads it (S27a's far content
  does not use it either; S22: it is merged and patched on the visual path; no synchronous CPU pyramid write).
- Terrain, grass, water, sky/fog and culling shaders work region/camera relative.

### 12.3 Streaming [exists: S24 (residency, Simulated, arrivals, islands), S25 entity unloading, S26 clients' snapshots, S28a colliders]

| Distance from a streaming centre (defaults; `SpaceTemplate`) | Content |
|---|---|
| simulation (`simulationRadius`, 384 m; player roots only) | entities are `Simulated` (tick, systems of phases 2-5) |
| required (`residencyRadius`, 0: `fullRadius`) | the chunks an arrival and a complete point wait for |
| requested (required + `prefetchMargin`, 256 m) | resident chunks: level-0 base heights, tier-1 placement, stamped entities, colliders (S28a: `PartColliders`) |
| kept (requested + `unloadMargin`, 128 m) | still resident (hysteresis), not `ready` |
| region levels | coarser tiles and far content by distance, to the horizon (visual); S27a's far nodes (`FarContentSystem`, §10.4), on streaming clients from the region summaries (S27b, §13.2) |
| always | coarse terrain pyramid, world plan |

**S24 as implemented** (decisions G1-G23 of `docs/stages/S24_streaming.plan.md`):

- **A world policy** (G1): `WorldConfig::streaming` (default `false`). Without it nothing of this section applies:
  every entity is `Simulated`, nothing is resident, movers never hold and transitions complete in the next step (S21).
  `game_flight` streams its 32 km world; the other tech demos and `game_world` do not.
- **The resident set** (G2, G3; `ChunkResidency`, `World::residency()`): per space the chunks whose square (in x/z)
  is within the requested distance of a **streaming centre** are requested; a chunk wanting no part (a flat or enclosed
  space, a slot-less generator without terrain) is resident in the update that requests it, the others get one
  residency job on the streaming pool (G17: the base, `ContentSource::baseInJob`, then the placement from the cached
  base) whose result is applied in phase 7. Resident means: the level-0 base heights **pinned** in the space's
  `TerrainStore` (any space, not only the view space; §12.2) and the `ChunkPlacement` at the chunk's effective placement
  version held (`World::tierOnePosition` and `tombstone`'s check read it before the cache). A chunk is unloaded (its
  job cancelled, the tile unpinned, the placement released) when it is beyond the kept distance of every centre; the
  hysteresis lies beyond the prefetch ring (G3, replacing "fullRadius + unloadMargin"). `ready(chunk)` = requested and
  resident; `World::chunkReady(space, x, z)` (positions clamped to the space's chunk range; `true` without streaming).
- **Streaming centres** (G4, G23): host: the root of every alive `Player` (a **player root**: a root whose subtree
  contains a `Player`) and of every `StreamingAnchor` (an engine tag, saved, `Replicate::Never`: a player-less vehicle,
  the flight demo's autopilot), at the root's position (held ones too), and the target of every pending arrival of a
  player root. Client: its own player roots and anchors and their replicated `PendingTransition` targets; a target stays
  a client centre until the move's `OwnerCommand` (its teleport counter) is applied. The view camera is never a centre.
- **Phase 7 and the step start** (G5): `streamingSystem` (phase 7, both roles, before `simulation` and `chunk_stamp`)
  computes the centres and the requested set, unloads, submits the missing parts by priority (required `-100000 + d`
  first, prefetch `50000 + d` after the visual tiles; at most `StreamingSettings::maxInFlight` (8) jobs, a queued
  prefetch job of a chunk that became required is cancelled and resubmitted), drains the pool (every completion, also
  the visual ones) and applies the results, then counts the stalls and, on the host, the islands. Completions only move
  their result into a delivery queue; nothing applies outside phase 7 except `World::completeResidency(timeout)` (the
  app's complete points, a load). When the centres changed between steps (any mutation), the **step-start refresh**
  runs the request part and the promotion before phase 1 (no drain), so a change between steps is resident for phase 1
  of the next step exactly as after a load. **Synchronous mode** (`World::setStreamingSynchronous`, set by
  `ScenarioWorld` on every world it creates, §8.6): every requested chunk is built inline in the requesting update; no
  pool.
- **Results apply when ready; edits never wait** (G6, G20): a result is base content only (the tile and the placement
  are never patched; terrain deltas are merged at every read and at the visual send point, tombstones are applied by
  every reader), so it is applied together with the modification state as it is at that moment without code; a result
  whose chunk's terrain sequence changed since the request counts `appliedAfterModification`. A changed effective
  placement version drops a pending result (another request at the new version) and the held placement of a resident
  chunk (back to `Requested`, the base stays pinned). Every job carries the residency's generation (bumped by
  `dropAll`) and a request serial: stale completions after an unload, a load or `replaceSources` deliver nothing.
  `editTerrain` and `tombstone` on a non-resident or pending chunk stay synchronous (S22, S23b) and create no
  residency.
- **Simulation-visible rules use the requested set** (G7): `alwaysSimulate` and the mover hold read "requested and
  resident", never residency alone, so in synchronous mode the unload hysteresis is invisible to the simulation (the
  repeat and save/load variants stay exact).
- **Frozen entities** (G8, `SimulationSet`): the engine tag `Simulated` (a flag in the slot state, not a component) is
  exact and incremental by the spatial grid's 32 m cells: per space the coverage of the cells by the simulation discs of
  the centre cells (player roots that are not held, anchor roots; a cell is covered when `(dx^2 + dz^2) * 32^2 <=
  simulationRadius^2` in cell index differences: the effective radius is the simulation radius +- one cell per axis).
  The rule of a root, in order: a world-state or space-state entity: simulated; a held player root: frozen; a player
  root or a root with a `StreamingAnchor` in its subtree: simulated; its cell covered: simulated; `alwaysSimulate` and
  its chunk ready: simulated; else frozen. Descendants take their root's flag (one pass over `hierarchyOrder`).
  `simulationSystem` (phase 7 right after `streaming`) re-evaluates the roots of the cells whose coverage flipped, the
  moved entities, the entities of chunks whose ready state flipped and the structural changes of `Player`,
  `StreamingAnchor`, `Parent`, `PendingTransition` and `Behaviour`; new entities are evaluated after every command
  flush and at the step start; `World::refreshSimulated(e)` re-evaluates one root at once (`moveToSpace`, the arrival,
  the world API's component edits of `Behaviour`; a plain write of `alwaysSimulate` needs it); the step start
  re-evaluates the changes made between steps. Arrival targets are residency centres, not simulation centres. Clients
  simulate everything except their held player roots (G10). Inside phases 2-5 `world.view<...>()` and `ownedBy` skip
  frozen entities; `viewAll` is the opt-out; `behaviourSystem` and `behaviourEventSystem` skip them (game systems that
  read events check `world.simulated(target)`, §9.4). Un-freezing calls no `onCatchUp`, `sinceTick` continues. Deviation
  from the earlier plan: phase 7 instead of phase 6 (the ready set of the same step) and exact cells instead of a
  round-robin with the tick interval (S10 made ticking exact).
- **The flag is not state** (G9): `save()` writes `kSimulated` set for every alive entity; a load rebuilds the residency
  (`dropAll`, then `completeResidency` of the required chunks before `tryLoad` returns, timing out with a log line) and
  evaluates every flag; a world without streaming sets the flag on every entity.
- **Mover hold and stalls** (G11): in a streaming world `characterMoveSystem` writes nothing for an entity whose current
  or destination chunk is not ready on its owner (`moverHolds`); the steps with a player root on a chunk that is not
  ready on this peer are `streamingStalls` (and `playerStallSteps`; the profiler counter `streaming/stalls`). A direct
  `moveToSpace` or `ownerTeleport` into non-resident chunks is allowed; the entity is held there until the chunks
  arrive (far teleports use `requestArrival`).
- **Clients** (G10): a client computes its own residency around its own centres and generates the base and placement
  itself (R-CONTENT-1). S26 (§13.2): it subscribes every chunk its residency has `Requested` or `Resident`
  (`ChunkResidency::forEachChunk`, from the request on, so the snapshot is under way before the base is generated) plus
  explicit holds (`ClientChunkSync::hold`), and unsubscribes (and drops the state of) the chunks it unloads; a chunk is
  `Resident` on a client only with the host's snapshot applied (`setModificationGate(World::chunkSynced)`), so the
  owner's mover holds, the stall counters count and the loading screen waits until then; a re-request (a gap) keeps a
  `Resident` chunk resident; `complete()` never waits for the gate; `spaceReadiness` takes the synced fraction of the
  subscribed chunks in its radius. A client of a world without streaming subscribes every space as a whole (D19).
  Clients never stamp.
- **Islands** (G14): per space the connected components of the player roots (pairs within `2 * simulationRadius`),
  summed over the spaces (`World::islandCount`, `Islands::count`). Above `WorldConfig::maxSimulationIslands` (default
  4) the host's streaming system emits `IslandLimitEvent {count}` once per rise (the last reported count is the global
  `IslandState` of streaming worlds, written at the phase-7 flush with the event; an aborted phase 8 loses that event:
  accepted) and counts `islandLimitSteps`; with `hardIslandLimit` `requestArrival` refuses an arrival that would raise
  the count above the limit.
- **Pieces** [exists: S30]: the piece store stays in memory (S25's unloading moves entities only); a chunk's piece
  colliders are built with its `PartColliders` (a change while the build is pending rebuilds it after it applies), its
  piece set follows the content centres (§12.5). A piece write of a non-resident chunk needs nothing generated.
- **Interfaces of the later stages**: S25 added the listener members `onResident` / `onKeptChanged` (the latter over the
  kept discs: every chunk within the kept distance of a centre, also chunks never requested), the part registration
  `addPart(ResidencyPartInfo)` (`PartStored`: a chunk whose stored groups are only on disk becomes `Resident` only with
  them read; [exists: S28a] `PartColliders`: a chunk is `Resident` only with its terrain height field and compound
  cells, §11; `ResidencyPartInfo::reset`, called by `dropAll` for every part) and `World::addStepStartHook` (after the refresh, before phase 1); S26 the
  modification gate and `forEachChunk` (the plan's "Interfaces for S25 and S26").
- **Entity unloading** [exists: S25] (§9.6): only in streaming worlds (G18) and beyond the kept distance of every centre;
  no synchronous load of modification state exists (it stays in memory, §15.1); the stored groups reload when their
  chunk is ready; a load's residency rebuild reloads every ready chunk's groups at the next step start (`fullReload`)
  and the next phase 7 examines every root (`fullUnload`), so a plain and a loaded world unload and reload the same
  groups at the same points.

**The design before S24** (kept as history):

- Requests are made in phase 7 from player positions (per space). Generation, loading and meshing run on the
  streaming pool. **Prefetch**: generation of a chunk starts when it enters `fullRadius + prefetchMargin`
  (`SpaceTemplate`, default 256 m), so its results are usually ready when it enters `fullRadius`.
- A chunk is unloaded when it leaves `fullRadius + unloadMargin` of all players (S24: the kept distance, above).
- S24 scope: modification states of non-resident chunks stay in memory and in the `save()` blob; entities are not
  unloaded before S25.
- **Results apply when ready**: colliders, height tiles, modifications and chunk entities are applied in the first step
  after the streaming pool delivers them, on the host and on clients; nothing waits for them. While the collision chunk
  below an entity is not resident, its mover holds it (no gravity, no movement) on the peer that owns it, and host
  bodies there stay frozen. `ScenarioWorld` loads synchronously (results apply in the requesting step), so scenarios
  stay reproducible (§8.6).
- **Edits of non-resident or pending chunks**: `editTerrain`, piece edits and tombstones on a chunk that
  is not resident build the base rectangle they need synchronously on the main thread (heights are point-evaluable,
  §12.1; from S25 the stored base or modification state is loaded synchronously) and update the chunk's modification
  state and sequence number. A streaming result carries only base content and is applied together with the chunk's
  modification state as it is at that moment (re-patched if the sequence number changed since the request), so a
  pending result never undoes an edit. The synchronous load counts against the step budget (S25 measures it).
- The number of steps in which a player stood on a missing chunk is a statistic
  (`streamingStalls`, reported by `host_step` and the S27 flight). **Arrivals** (join, respawn, teleport outside the
  resident set, space transition): `World::requestArrival(entity, space, position)` preloads the target island; the
  entity stays held (frozen, invisible) until the island is complete and is then moved in phase 1 of the next step.
  **Clients** queue live modifications of a chunk until the host's modification snapshot is applied (§13.2); on a
  client a chunk's collision counts as resident only after that snapshot is applied, until then the owner's mover
  holds the character.
- GPU uploads are visual only, budgeted per frame, and only for the local camera's space and surroundings.
- **Frozen entities**: the engine tag `Simulated` (a flag in the slot state, not a component; not saved, rebuilt on
  load) is maintained in phase 6 from the simulation radii, `alwaysSimulate` (simulated while resident) and `Player`,
  re-evaluated round-robin together with the tick interval (§9.2). World-state and space-state entities are always
  simulated; on clients every replicated entity is `Simulated`. Inside phases 2-5 `world.view<...>()` skips entities
  without the flag (`ownedBy` too); `world.viewAll<...>()` is the explicit opt-out (replication, extract, save,
  streaming); `behaviourSystem`, event delivery and physics activation use the same tag. Un-freezing calls no
  `onCatchUp`, `sinceTick` continues. Before S24 every entity is `Simulated`; the API (`viewAll`, the tag) exists from
  S08.
- The resident chunk set is not saved: loading rebuilds the chunks around the players present in the loaded state
  synchronously before the first step (none for a save directory from S33, §15.4; joining players arrive through
  `requestArrival`).
- Host load: each scattered player adds a simulation island; the budgets of §17.10 assume up to 4 islands, and games
  may limit how far players spread (policy). `maxSimulationIslands` is a soft limit: exceeding it emits
  `IslandLimitEvent {count}` and a statistic, the engine keeps simulating; with `WorldConfig::hardIslandLimit` set,
  `requestArrival` returns false.

### 12.4 Spaces and transitions [exists: S21, S23a (space instances from the plan, stamped entrances), S24 (arrivals), S25 (space unloading)]

- The open world is a height field. Caves, dungeons and interiors are **separate spaces** (enclosed scenes): authored
  from prefabs or generated, with their own chunk grid, static mesh geometry and colliders, ambient light and fog
  settings; `SpaceKind::Enclosed` has no sky and no height map.
- An **entrance** connects two spaces: an entity with `SpaceLink {SpaceId target; Vec3 arrival; Quat
  arrivalRotation}` (a prefab-stamped entity from S23a, its target and arrival from the plan).
  Interacting with it starts a **transition**:
  1. the host (`World::requestTransition(player, link)`, called by the game; the engine offers an optional
     `spaceLinkSystem` (phase 4, host) that calls it for an `InteractEvent` whose target has `SpaceLink`) starts an
     arrival (§12.3) in the target space;
  2. the player's peer shows a **loading screen** (ImGui by default, the game may replace it; progress = resident fraction of the required chunks,
     colliders and GPU data around the arrival point);
  3. when the host's arrival completes (§12.3), the host moves the player with `moveToSpace` without waiting for the
     client; the client keeps its loading screen and its mover holds the character until its own chunk snapshots are
     applied (§12.3); the entity is frozen and invisible during the transition. For a
     client-owned player `moveToSpace` sends a reliable `OwnerCommand{MoveToSpace}` and increments the entity's teleport
     counter (§13.3); the host switches grid, interest and physics system immediately and drops poses with an older
     counter; the owner applies the command in phase 1.
- Players can be in different spaces at the same time; the host simulates every space that contains a player (each
  space is a simulation island, §12.3). Before S24 every space is simulated (every entity is `Simulated`; A15). Spaces without players are unloaded like chunks (their state goes to the chunk
  store; entities are unloaded, not destroyed, §9.6).
- Each peer renders only the space of its own camera; switching the space swaps the resident render data, no
  rendering of two spaces at once. S21 (A12): one GPU terrain set for the camera's space (S20); a switch rebuilds it
  (the layouts may differ), a terrain-less camera space clears it (`clearTerrain`, E1), other spaces keep only their
  CPU-cached pyramid; an exit into an overworld with terrain re-streams its tiles around the camera (a short loading
  screen; S25 closed the question: the visual set stays S20's, re-streamed on return).
- **Before S23** (S21): there was one space instance per `spaceTemplates` entry (`SpaceId` = template index; seed: the
  world seed for space 0, hashCombine(world seed, index) for index >= 1, S20 D11). **From S23a** the instances come from
  the plan (§12.1): `spaceCount()`, `spaceTemplate(i)` and `spaceSeed(i)` are plan-backed, the space-state entities
  exist per instance and `SPCE` lists the instances (template name per `SpaceId`; names may repeat); with
  `FlatGenerator` and no sites the list is exactly S21's. Authored enclosed entities are stamped from prefabs (S23a);
  their static geometry is drawn as the content render sets' static parts (S23b), its colliders exist [S28a: the
compound cells of its static parts with collision assets and the floor plane, §11]. **Before S24**:
  there is no arrival mechanism; `requestTransition` completes in the next step (simulation tiles are generated
  synchronously on demand, §12.2); the loading screen waits for the visual data only on the local peer and does not
  affect the simulation. **S24** (G12, G13): arrivals reuse `PendingTransition`: `World::requestArrival(e, space,
  position, rotation?)` adds it with a null link and `requestTransition(e, link)` is an arrival with the link (it
  returns `bool` now: the hard island limit can refuse it). In a streaming world `spaceTransitionSystem` completes the
  arrival of a player root in phase 1 only when its island (the chunks intersecting the `simulationRadius` disc of the
  arrival position, `World::arrivalProgress`) is requested and resident on the host; meanwhile the root is **held**:
  frozen, hidden by the extract (its descendants' instances and lights too, as S19b's `Pending` source; a snap when it
  ends), its pose unchanged (the host drops the owner states of a held client-owned root). Other roots and worlds
  without streaming arrive in the next step. `PendingTransition` is `Replicate::Host`: the owning client sees its
  arrival, preloads the target and holds its player. `requestArrival` refuses (log line, `false`) an unknown space, a
  non-finite position or one outside the space, a pending arrival and the hard island limit; `checkArrival` is the
  world API's check. A completed arrival emits `SpaceTransitionEvent` (link null for a plain arrival, `from == to` in
  the same space).
- **S21 as implemented** (A2, A7, A8, A9, A17): `requestTransition(e, link)` takes any root and copies the link's
  target and arrival pose (a target out of range and a second request are logged refusals; during a step a command
  that re-checks at the flush); the request is the saved component `PendingTransition {Entity link; SpaceId target;
  Vec3 position; Quat rotation}` (`Replicate::Never`), completed by `spaceTransitionSystem` in phase 1 of the next step
  (`moveToSpace`: `Transform::space()` of the root and its descendants changes at once, the spatial grid follows in
  phase 6 as for every move, §9.5, so `queryRadius` in phases 1-5 of that step still finds the root in its old
  space and not in the target; `SpaceTransitionEvent {entity, link, from, to}` readable one step later; a request
  made during a step, also by a message handler in phase 1 before the system, is listed in
  `World::transitionsRequestedInStep` and waits for the next completed step); `SpaceLink` is
  `Replicate::Host` (clients show prompts). The optional `spaceLinkSystem` (phase 4, host, registered by the game)
  requests the transition for an `InteractEvent` with a `SpaceLink` target whose actor is an alive root in the link's
  space (other spaces: ignored with a log line). The interact chain from a queued action: step k the `ActionEvent`
  (the game's interact system emits the `InteractEvent`), k + 1 the request, k + 2 the move in phase 1, k + 3 the
  event. `terrainHeight` of an enclosed space stays 0 (its floor plane; S28a: the physics floor equals it, the authored
  geometry collides through its cells; S23a stamps its prefab
  entities; S23b draws its static geometry); an
  enclosed space's chunk range is `[0, sizeChunks)^2`, its site origin `enclosedOrigin` (§7.9).
- **The loading screen before S24** (A9): the app keeps the space of the last rendered frame's view camera; a change
  starts a load only if `World::spaceReadiness(space, camera, EngineAppSetup::loadingRadius)` (E8: terrain in S21,
  S23b the minimum with the fraction of the desired content sets within the radius that are built; an empty chunk
  counts as built) is below 1 after the frame's stream (an enclosed, flat or still resident target shows
  nothing). Progress is the running maximum; a load ends at readiness 1 with no pending terrain uploads, at a complete
  point (§8.3), or after `loadingMaxFrames` (a log line). `EngineAppSetup::{loadingRadius = 256, loadingMaxFrames =
  600, showLoadingScreen, loadingScreen}`: the engine's default (`drawLoadingScreen`, ImGui) is an opaque
  background over the viewport, the space's name and a progress bar; the game may replace it. Not with `--no-render`;
  with `--coop` the client world's camera decides. **S24** (G19): while the app's local player root has a pending
  arrival (the host's component or the replicated one on a client), the load of the target space runs from the request
  frame (`SpaceLoading::arrival`, `entity`; progress: the island progress scaled to [0, 0.5], no frame cap while held);
  after the move the same load continues with the view space's readiness scaled to [0.5, 1] and ends when it is 1, no
  terrain upload is pending and `chunkReady` holds at the player's position (on a client: its own residency);
  `loadingMaxFrames` counts from the move. The app's fatal complete points call `World::completeResidency(30)` before
  `completeView` (with `--coop` also the hidden host world's).
  **Space unloading** [exists: S25] (streaming worlds, host): a space is loaded while it has a streaming centre (a
  player root, a `StreamingAnchor`, a pending player arrival's target). `spaceUnloadSystem` (phase 7, after
  `chunkEntitySystem`) unloads a loaded space without centres once it has no root left (its roots unload by the same
  phase-7 pass, so the space unloads one step after its last root): its space-state entity is written as a group into
  the space record and removed (`spaceLoaded(s)` false, `spaceStateEntity(s)` `Entity{}`; `spaceState<T>` asserts;
  `set_weather`, `get_global` with the space refuse; the world-state entity is never unloaded; a world without
  space-state components only flips the flag). It loads again (`spaceLoadSystem`, the step-start hook, a `moveToSpace`
  into it) from the in-memory space group. Replication: no `Despawn` for the bound NetId, the client keeps its state
  entity with stale values until the reload's bound spawn. The state does not advance while unloaded (policy).

### 12.5 Placed pieces (tier 1p) [exists: S30a (simplified: pieces in one world), S30b (the network)]

S30 is simplified (no merging, no performance work; `docs/stages/S30_placed_pieces.plan.md`): a change rebuilds what
it affects wholesale and synchronously; far representations, budgets and partial updates are [deferred].

- **Piece types** (`pieces/PieceTypeList`, `WorldSetup::pieceTypes`, R-REG-1; IDs `PieceTypeId` from the game's enum):
  a name, a mesh name (resolved through the World's mesh table when a set is built; an unknown mesh is logged once per
  type and drawn at scale 0), a box (`halfExtents`, `boxOffset`; `|boxOffset| + |halfExtents| <= kMaxPieceRadius` =
  16 m), an optional collider (a collision asset by name), an optional light (`LightSource` in the piece frame; its
  `on` is the default of a piece's light switch) and an optional state struct (`name`, `version`, `visit` with
  fixed-size fields only: scalars, enums, double math types, nested fixed structs; at most `kMaxPieceStateBytes` = 256
  bytes). Validated in the World constructor after the collision assets (fatal in every build). The state structs are
  in the save's schema table as structs (§15.2: `MigrationList` entries like nested structs).
- **Data model** (`pieces/PieceStore`, World state, never evicted): per chunk with modifications in `ChunkId` order
  `ChunkPieces {nextCounter, placed (by counter: type, double position, normalized double rotation, owner
  characterId, lightOn, state bytes), removedStamped (sorted), overrides (stamped pieces' lightOn and state)}`. A
  piece's state is the binary visit form of its type's struct: equality, hashing, saves and the wire need no type
  knowledge; every path that receives state bytes decodes them with the type's reader. Stamped pieces come from the
  plan (§12.1) on every peer.
- **Keys** (R-STATE-2): `PieceKey {ChunkId chunk; InstanceKey key}`, slot 253 placed (counter: the chunk's next
  counter plus the placements reserved in the running step; `nextCounter` changes only at the apply, `max(next,
  counter + 1)`; counters are never reused) and 254 stamped (the index in the chunk's stamped list); slot 255 stays the
  static parts. A placed piece belongs to the chunk of its position at placement for its life (a game "move" is remove
  + place). **Key reuse**: the counter of a placement refused at the apply or lost with an aborted step is handed out
  again; a game must not keep such a key.
- **Writes** (host commands, R-SYS-2; checked at the call in every build, `SAIGA_EXIT_ERROR`, as `tombstone`):
  `placePiece(space, type, position, rotation, owner) -> PieceKey`, `removePiece`, `setPieceState<State>`,
  `setPieceLight`; between steps at once, during a step at the phase flush; existence is checked at the apply
  (idempotent: a missing piece changes nothing; a state or light write of a missing piece counts
  `PieceStats::missing`); an unchanged value changes nothing. The caps are refusals, not stops: at most
  `kMaxChunkPieces` = 4096 placed pieces per chunk and 2^24 counters (with the step's reservations), an exhausted chunk
  sequence (`placePiece` returns an invalid key, `PieceStats::refused`). Every applied write bumps S22's chunk
  sequence (a pieces-only chunk gets S22's entry without deltas). Modifications are refused in enclosed spaces (as
  tombstones; [deferred]). S30b: every applied write appends a `PieceModification` entry to the host state list
  (§13.2).
- **The state API is by value** (a deviation from a reference that marks the piece changed, which has no defined
  moment for the sequence, the send-list entry and the save mark): `State pieceState<State>(key) const` (the stored
  or the type's default), `setPieceState<State>(key, state)`; a piece of a type with another struct stops the program.
- **Reads** (const; not in declared systems): `piece(key)`, `forEachPiece(chunk, fn)` (stamped then placed, by
  counter), `piecesInBox(space, min, max)` (the oriented boxes overlapping an axis-aligned box) and
  `pieceNeighbours(key)` (the oriented boxes overlapping the piece's box grown by `kPieceContactEpsilon` = 1 cm; the
  15-axis separating axis test, closed: boxes touching at an edge are neighbours), keys sorted by (chunk, key).
  Contacts of a piece [deferred] (the box test answers neighbours). Structural stability is game policy (§2.3).
- **Notification** (`World::onPiecesChanged(chunk, PieceChange, position)`): the save's dirty mark (host); `Placed` /
  `Removed` rebuild the chunk's piece set and light list and the one compound cell of the position, `Light` the light
  list, `State` nothing visible, `Replaced` (a load, a client's snapshot, drop or Resync) the set, the list and every
  cell of the chunk.
- **Rendering** (`pieces/PieceRenderSystem`): per chunk with pieces near the content render centres (View: the
  camera's space within `fullRadius`; Players: every player's; removed beyond `fullRadius + 256 m`) one static
  instance set at `RegionId{space, 0, x, z}` (beside the chunk's content set; also in far-content spaces) and one light
  list (§10.7); rebuilt wholesale on a change; far nodes draw no pieces [deferred: "far representation per region
  rebuilt after edits", "updated ranges"].
- **Colliders**: members of the chunk's compound cells (§11).
- **Terrain edits never move or remove pieces** (§12.2).
- **Saves**: `PIEC` (blob) and `RPCE` (records, `CIDX` format 3), §15.1; `hash()` §17.4.
- Pieces stay in memory (S25 G2); their colliders follow the residency part `PartColliders`, their sets the content
  centres (§12.3).
- **On clients** (S30b, as tier 1): stamped pieces exist from the plan on every peer; a client's piece modifications
  (placed pieces, removed stamped pieces, overrides, `nextCounter`) arrive with the chunk's snapshot and the live
  `PieceModification` entries (§13.2). Rendering, colliders and queries always use the chunk's current effective set;
  there is no "known" gate: a client may briefly draw and collide with a stamped piece the host has removed, until the
  chunk's snapshot arrives.

```cpp
struct PieceKey { ChunkId chunk; InstanceKey key; bool valid() const; };                  // [exists: S30]
template <class State> void PieceTypeList::add(PieceTypeId id, const char* name, const char* mesh,
                                               const PieceTypeInfo& info);   // collider, light, box; state struct
PieceKey World::placePiece(SpaceId space, PieceTypeId type, const Vec3& position, const Quat& rotation,
                           uint64_t ownerCharacter);   // owner: Player::characterId (stored, not enforced)
void World::removePiece(PieceKey key);
template <class State> State World::pieceState(PieceKey key) const;
template <class State> void World::setPieceState(PieceKey key, const State& state);
void World::setPieceLight(PieceKey key, bool on);
std::vector<PieceKey> World::piecesInBox(SpaceId space, const Vec3& min, const Vec3& max) const;
std::vector<PieceKey> World::pieceNeighbours(PieceKey key) const;           // touching pieces
void World::tombstone(ChunkId chunk, InstanceKey key);                      // tier 1 [exists: S23b]
```
- `World::tombstone` [exists: S23b]: host only (a client call stops in every build, R-NET-2); validated at the call in
  every build, also during a step (`SAIGA_EXIT_ERROR`; `checkTombstone` reports without stopping): the space, the chunk
  range (D12), the slot, `counter < candidatesPerChunk(slot)`, an open-world space (S22's sequences; an enclosed space
  refuses) and an accepted, not excluded instance at the chunk's
  effective placement version (generated synchronously through the cache); between steps at once, during a step a
  command at the requesting phase's flush (not inside `parallelEach`); idempotent (a tombstoned key changes nothing: no
  sequence, message or notification); applying creates the record if needed (current version), inserts the key, bumps
  S22's sequence, appends the host send-list entry and calls `onRecordChanged`. `isTombstoned`, `chunkRecord`,
  `tierOnePosition` (§12.1).

## 13. Multiplayer (co-op)

### 13.1 Model [planned: S15 transport, S16 skeleton, S32 and S33 production]

- **Host-authoritative state replication.** The host runs the full simulation; clients receive replicated state and run
  presentation and the systems registered `RunOn::Client` / `RunOn::Both`.
- Clients are trusted (§2). Single player is a host without clients (same code path).
- **Skeleton (S15, S16)**: `Transport` interface and `LoopbackTransport`, `NetOwner`, `Replicate` modes, `RunOn`
  filtering, `ownedBy`, `NetId` mapping, reliable spawn/destroy (`Despawn`: S25 for unloaded entities, S32 with
  interest; S26 renumbered it with the other messages), `OwnerCommand` with
  the teleport counter,
  `RenderPose` and the interpolation buffer, full-state snapshots of all entities (§13.4), host + client scenario
  variant.
- **With the features that need them** (over `LoopbackTransport`): the world handshake with the network schema, the
  generation info and the adoption of the host's pins, chunk interest, indexes and snapshots (S26, §13.2), live terrain
  edits (S22) and tombstones (S23b: `TombstoneModification`), sent since S26 only to the clients that subscribed the
  chunk, pieces (S30).
- **S32** interest radius, snapshot rate, cosmetic events, loss and reordering; **S33** UDP transport, sessions.

```cpp
enum class Reliability { Unreliable, Reliable };
enum class Channel : uint8_t { Control, State, ChunkData };    // independent channels; reliable messages ordered per channel
struct TransportEvent { enum Type { Connected, Disconnected, Packet } type; uint8_t peer; Channel channel;
                        std::vector<uint8_t> packet; };
class Transport   // engine/net/
{
   public:
    virtual ~Transport() = default;
    // large reliable messages (ChunkData, Control) are fragmented by the transport; unreliable packets are <= 1200
    // bytes (§13.4); a chunk snapshot never blocks Control messages
    virtual void send(uint8_t peer, Channel channel, const std::vector<uint8_t>& packet, Reliability r) = 0;
    virtual bool poll(TransportEvent& event) = 0;   // non-blocking
};
// LoopbackTransport (S15):
static std::pair<std::unique_ptr<Transport>, std::unique_ptr<Transport>>
LoopbackTransport::createPair(double dropRate = 0, int delaySteps = 0, uint64_t seed = 1, int maxReorderSteps = 0);
// maxReorderSteps: parameter added in S32. Each reliable packet gets a seeded extra delay of 0..maxReorderSteps,
// raised if needed so that it is not delivered before the previous reliable packet of its channel; unreliable packets get an independent seeded extra delay of
// 0..maxReorderSteps, so a state update can arrive before an earlier reliable spawn. dropRate applies to unreliable
// packets only; reliable packets are never dropped.
// delay counted in poll() rounds of the receiver (one round per step); drops come from a seeded Rng (reproducible)
void LoopbackTransport::disconnect(uint8_t peer);   // [S33] both ends receive Disconnected (tests)
```

### 13.2 The world over the network [exists: S26; live terrain edits: S22; tombstones: S23b; region levels: S27b]

The world is generated from the seed on every machine (§12.1). The handshake sends the seed and the pinned generator
versions and compares the protocol version and a hash of the schema table (§15.2); a mismatch rejects the join with a
message. Per chunk or region level a client loads, the host sends the chunk's placement version (region level: the
summary's version list) and the modification state at that level (chunk modifications or region summary); while the
client has it loaded, new modifications are sent as reliable messages. Base snapshots are sent only for retired
generator versions (§15.3) [exists: S27d: `ChunkSnapshot` bit 3, the far bases of `RegionSnapshot` bit 2]. Generated content is not verified at run time; CI tests that generation reproduces the
committed content hashes on every compiler (§12.1). Clients generate terrain, tier 1 and stamped pieces locally but
never stamped entities: those exist only on the host and are replicated. A modification snapshot carries the chunk's
modification sequence number; every live modification carries the number it produces. A client queues live modifications
until the host's modification snapshot (not only its local base) is applied, drops those with a number <= the
snapshot's, and treats a gap as an error that re-requests the snapshot. Live terrain modifications carry the integer
result as a difference rectangle (new heights minus base), never the brush; clients do not evaluate brushes.

**S26 as implemented** (`net/JoinMessages`, `JoinCheck`, `NetSchema`, `GenerationInfo`, `ChunkMessages`,
`ClientChunkSync`, `HostChunkSubscriptions`; `docs/stages/S26_world_network.plan.md`):

- **Handshake.** On its transport's connection a client sends `JoinRequest` (ID 0, `Control`): the protocol version
  (`kProtocolVersion`, the frozen first field), the network schema hash and its section hashes (types, messages,
  classes, actions, templates, flags, S30b pieces: `NetSchema::fromWorld`, every registered component with its
  replicate mode and kind, the fields with their quantization, the events, classes, messages with version and channel, actions and held
  buttons, the templates' layout and `WorldConfig::streaming`), the render table hash, the seed, the environment and
  non-legacy flags and the generators with `version()` and slot names. The host reads the frozen version first (another
  version: `JoinReject{ProtocolVersion}` before the rest is decoded), then checks in the order protocol, environment,
  schema (the rejection names the differing sections), render tables, seed, generators (the same names, every host
  current version runnable, the host's slot tables a prefix); a failure sends `JoinReject` (ID 1: reason, text; frozen),
  counts `NetStats::joinsRejected` and logs; a malformed request is `JoinReject{Malformed}`. Admission (D13) puts the
  peer into `connectedPeers()` / `peersJoined()`: the peer lists, the replication and the join policies see admitted
  peers only; before admission the host accepts only `JoinRequest` from a peer and sends it nothing but the handshake;
  a client sends nothing but `JoinRequest` before it joined (both count `droppedNotJoined`). Phase 8 sends `JoinAccept`
  (ID 2, `State`: the epoch and the generation info when the world writes generation state) before the spawn set. The
  client validates the generation info (`adoptablePins`), builds the host's pins when they differ (E11: phase A and B,
  the same space table, the host's combined plan hash), commits them (`World::replaceGeneration`: plans, terrain
  sources, content sets, residency) and is `Joined`; a failure is local (`JoinState::Rejected`, `generationMismatch()`).
  A joining client defers every other message (at most 1024) and handles them right after `JoinAccept`, in sequence
  order.
- **Resync v2** (a host load): the epoch and the loaded generation info; the client adopts it like `JoinAccept`, drops
  its replicated entities and its chunk state and subscribes again in the new epoch.
- **Chunk interest** (D1, D19). A streaming client subscribes the chunks its own residency has `Requested` or
  `Resident` (`ChunkResidency::forEachChunk`) plus explicit holds, diffed in phase 8 into `ChunkInterest` messages
  (`Control`; removes, then adds nearest first, each add with a ticket) and staged (an aborted phase 8 sends again). A
  client of a world without streaming sends one `ChunkInterest{all}` per space; the host answers with a `ChunkIndex`
  (`ChunkData`) of the chunks whose snapshot carries something (a sequence > 0 or a record with tombstones or another
  placement version than the current one), then their snapshots; every other chunk is synced at sequence 0. The host
  checks the interest (range, duplicates, `NetworkConfig::maxChunksPerPeer`, the epoch: another one is dropped).
- **Snapshots** (D7, D12). The host serves its FIFO snapshot queue in phase 8 after the host state list, up to
  `NetworkConfig::chunkSnapshotBytesPerStep` encoded bytes per step (at least one): `ChunkSnapshot` (`ChunkData`) with
  the epoch, the ticket, the chunk's sequence, its record (placement version, tombstones as varint key differences) and
  its dense N x N deltas, zstd over the body when that is smaller; encoded from the current state, so it includes every
  edit up to its encoding. A resubscription of a queued chunk replaces its ticket.
- **Live modifications** (D8): `TerrainModification` and `TombstoneModification` stay on `State` and are sent per peer
  with only the parts / entries of the chunks the peer subscribed (`partsFiltered`, `entriesFiltered`).
- **The client's queue** (D9). Per subscribed chunk `Pending` (ticket, queue) or `Synced`. A snapshot applies only to a
  `Pending` chunk with its ticket (else stale), replaces the closed range, the sequence and the record, then the queued
  parts with a sequence `<=` the snapshot's are dropped and the rest applied each at `current + 1`. A gap or a queue
  above 1024 parts applies nothing, counts `modificationGaps` (the gap) and `chunkRerequests`, drops the queue and
  re-requests the chunk (a new ticket; its present state kept until the new snapshot). A chunk that leaves the interest
  is dropped (D10): its record and entry go and the samples of its closed range that no other subscribed chunk contains
  are zeroed.
- **Resident after the snapshot** (D18): on a streaming client `World::chunkSynced` is the residency's modification
  gate (a chunk with its parts ready stays `Requested` until its snapshot applied: the mover hold, the stall counters
  and the loading screen wait for it); `spaceReadiness` takes the synced fraction of the subscribed chunks in its radius.
- `World::tombstone` and tombstone-on-edit refuse a chunk's key beyond `kMaxChunkTombstones` (2^20, D14).

The live messages (S22, S23b) as they remain: `TerrainModification` (raw, host -> clients, `Channel::State`, reliable,
with the epoch; flags (zstd), epoch, space, parts; per part the chunk, its sequence after the change, the chunk-local
box and the new deltas of the box; values are absolute deltas encoded by `TerrainDeltaCodec`: row-major zigzag varint
differences, the predictor reset to 0 per rectangle, optionally zstd; the decoder bounds the size, the value count and
|delta| <= 2^24 and leaves no bytes over) and `TombstoneModification` (epoch, space, 1..4096 entries; per entry chunk
x, z, placement version, the chunk's sequence after the change, slot (u8), counter). The host send list (§8.1) keeps
application order, so per chunk the sequence order of terrain parts and tombstones is preserved. A client validates each
message as a whole into scratch before anything applies (flags, epoch: another one dropped, not counted; an open-world
space, chunks in range, boxes inside the tile, the codec's bounds, sequence > 0, one part per chunk, equal values for
samples shared by parts of one message; for tombstones the slot and counter in range and, for a `Synced` chunk, the
placement version equal to its effective one; no check against its present neighbours: the host is authoritative) and
applies nothing on a failure (`NetStats::rejected`); then each part / entry is routed by its chunk's state (above). The
host logs once per world when the first peer joins and a generator in use is not integer only.

**S27b as implemented** (region levels; `net/RegionMessages`, `HostRegionSubscriptions`, `ClientRegionSync`; H11, H12
of `docs/stages/S27_far_content.plan.md`):

- **Far hash in the handshake** (protocol version 2): `JoinRequest` carries per generator its far hash
  (`GeneratorList::Entry::farHash`: the thinning of versions 1..`version()` and every slot); the host rejects a client
  of the same version and slot count whose hash differs (`JoinReject{Generators}` "far thinning of generator X
  differs"). The generation info carries per generator `farThinningRangeHash` over the host's pinned..current versions
  and slots; the client checks it at the adoption (a newer client build compares the versions the host's world uses).
- **Collision hash in the handshake** [exists: S28a, protocol version 4; R-CONTENT-1]: `JoinRequest` carries the
  client's `collisionHash` (§11: the terrain collider parameters, the setup statics with their assets, the slots' mesh
  names with an asset and the assets' integer data, per generator and slot); the host rejects a client whose
  generators are the same build (version and slot count) and whose hash differs (`JoinReject{CollisionMismatch}`). The
  generation info carries the host's hash; a client recomputes it over the host's slot prefix at the adoption
  (`adoptablePins`) and refuses to join on a mismatch. Not saved: colliders are derived, a save loads with the assets of
  the running build. Clients build colliders too (the residency part of streaming clients, the collision sets around
  replicated `Collider` roots otherwise; §11), patched by the received terrain changes; they create no bodies except
  the `CharacterVirtual`s of their own characters (S29a) and kinematic proxies of the replicated bodies around them
  (S29b).
- **Region interest.** A streaming client subscribes (`RegionInterest`, `Control`: epoch, space, removes, adds with a
  ticket; 1..1024 entries, levels 1..9) the far nodes of levels >= 1 its `FarContentSystem` desires or has installed
  (a node stays subscribed, and its summary kept, as long as it is installed), and holds the chunks of its desired and
  installed level-0 nodes (`ClientChunkSync::hold`: their S26 chunk snapshots); diffed in phase 8 before the chunk
  interest, staged and committed with the step, at most `NetworkConfig::maxRegionsPerPeer` (4096, in the network
  schema) per peer. The host rejects interest in a world without streaming.
- **Region snapshots.** Per subscription the host queues a full `RegionSnapshot` (`ChunkData`: flags (zstd, deltas,
  partial), epoch, ticket, node, the body `encodeFarSummary`: per chunk that differs from "current version, no
  tombstones, no deltas" its index, revision, version, the tombstones with `counter < keptCount(v, slot, L)` and the
  dense M x M deltas at the node's samples, step `min(baseSpacing * 2^L, 32)` m) and serves its FIFO queue after the
  chunk snapshots under `regionSnapshotBytesPerStep` (256 KB, at least one per step). The host keeps a revision per
  chunk (a global counter bumped by every record or delta change of a chunk on a streaming host); a subscribed node
  whose chunks changed after its last send is queued again, `regionResendSteps` (30) after that send (changes in
  between coalesce), as a **partial** snapshot with only the chunks whose revision rose (a clean entry removes the
  chunk). The client applies a snapshot of the current ticket and epoch (a partial one only after the full one),
  validates it into scratch (the node inside the space and its far levels, M, the indices, the versions within the
  pins, the tombstones the node holds) and notifies its far system (`summaryChanged`: other version runs rebuild,
  tombstones are diffed, the chunks re-snap) and its coarse terrain. A host load clears the subscriptions and
  revisions; the client's `Resync` drops its summaries, holds and far nodes and subscribes again in the new epoch.
- **Coarse terrain of far edits** (H12): the client's `TerrainSystem` merges, for every sample of a chunk without local
  state (no chunk subscription), the deltas of the finest received summary of that chunk, interpolated with §12.2's
  integer triangulation (`farDeltaAt`) at samples finer than the summary's step; a sample of a chunk with local state
  keeps the local deltas. A summary change queues the chunks' boxes into the patch queue. A client's coarse terrain of a
  far edit is therefore the interpolated edit until the chunk is subscribed (exact at every pyramid sample and at tile
  samples on the summary's grid).
- `world_status.net.regions`: host `{subscribed, queued, sent, resent, bytes}`, client `{subscribed, received,
  applied, partials, bytes, held_chunks}`.

**S27d as implemented** (H16 of `docs/stages/S27_far_content.plan.md`; `kProtocolVersion` 3: an S27b peer gets
`JoinReject{ProtocolVersion}`):

- **Retired versions in the handshake.** `JoinRequest` and the generation info carry per generator `storeBelow` (u16,
  after the far hash); the host rejects a client whose `storeBelow` differs (`JoinReject{Generators}` "X retires the
  placement versions below ..."), the client's adoption refuses a host whose differs and pins whose current version is
  retired. A client never generates a retired version.
- **Base snapshots.** A `ChunkSnapshot` of a chunk whose record is at a retired version on the host carries the stored
  base (flag bit 3, after the deltas: length (varint) and the codec's uncompressed form; only with the record bit). A
  chunk whose base is not converted yet waits in the queue (it goes to the queue's end with its ticket) and is converted
  on demand (`StoredBaseConversion::requestNow`, ahead of the background queue); `HostChunkSubscriptions::Stats::
  basesSent` / `deferredForBase`. The client checks that a retired record comes with its base (and only then), decodes
  it (the codec's bounds and hashes, the version and the pin), stores it in `World::storedBases` before the record's
  listeners and keeps it when the chunk is dropped or its record moves on (a pure function of seed, pin, chunk and
  version; a replaced version stays readable for the pool jobs that started before, `StoredBases::set`). The chunk index lists such chunks already (another
  placement version than the current one).
- **Far bases.** A full `RegionSnapshot` of a node with retired chunks has flag bit 2 and appends to the summary per
  retired chunk (ascending index) its index, version and the instances with `counter < keptCount(v, slot, L)` (the far
  cache's per-chunk form); immutable, never in a partial snapshot (bit 2 with bit 3 is an error); the host defers the
  snapshot until the chunks' stored bases exist. The far bases stay below half of `kMaxRegionSnapshotBody`: a base that
  does not fit whole is omitted (in index order; `farBasesOmitted`), and its retired chunk draws no tier-1 instances at
  that level (the finer nodes carry them). The client accepts a missing base, rejects a base of a chunk that is not
  retired at the base's version or with a generator slot or counter outside the node's level, and keeps them with the
  summary (`FarSummary::farBases`, kept by partial resends; part of the far cache key, so a base built before they
  arrived is rebuilt).

**S30b as implemented** (pieces over the network; Q16, Q17 of `docs/stages/S30_placed_pieces.plan.md`; `net/
PieceMessages`; `kProtocolVersion` 6: an S29b peer gets `JoinReject{ProtocolVersion}`):

- **Live modifications.** Every applied piece write of the host (place, remove, state / light update) appends an entry
  to the host state list (a third kind `PieceModification`, appended like tombstones to the last unsent entry of the
  same kind and space below 1024 entries, else a new entry; application order across the kinds, so one chunk's
  sequence order holds). `PieceModification` (EngineMessage 23, `State`, reliable, raw): epoch, space, per entry the
  chunk, its sequence after the change, op (place, remove, update), slot (253 / 254), counter; a placement carries the
  type ID, the exact f64 bits of position and rotation, the owner, lightOn and the state bytes; an update the whole new
  lightOn and state. Sent per peer with the entries of the chunks it subscribed (`entriesFiltered`).
- **Snapshots.** `ChunkSnapshot` flag bit 4 carries the chunk's `ChunkPieces` in `PieceCodec`'s per-chunk form with
  type IDs (the network schema's pieces section fixes them); a snapshot replaces the chunk's piece modifications (none
  without bit 4). A chunk at the piece cap fits the 8 MB body limit. The `ChunkIndex` needs no change (every piece
  write bumps the sequence).
- **The client** validates a message as a whole into scratch (else rejected input, nothing applied): the epoch (another
  one is dropped, `piecesDroppedEpoch`), an open-world space, chunks in range, sequence > 0, a placement's known type,
  its position inside the entry's chunk and state bytes decoded by the type's reader (§12.5), a stamped counter below
  the chunk's stamped list (and a stamped update's state); a placed update's state is decoded against the piece's type
  when it applies. Routing per entry by the chunk's state as the tombstones: `Pending` queues (the queue's byte bound
  counts the state bytes), `Synced` applies at `current + 1` with the host's store operations (`PieceStore::
  insertPlaced` with the next-counter max rule, `remove`, `update`) and `onPiecesChanged`; a gap re-requests. A
  `Synced` chunk's placement of an existing counter, or a removal / update of a piece it does not have, is a desync:
  counted as a gap and re-requested (the host's idempotent writes never send such entries). A snapshot validates its
  pieces the same way (also the removed and overridden stamped counters). A drop (D10) and a Resync clear the
  chunks' piece modifications (the stamped pieces of the plan stay) with `onPiecesChanged(Replaced)`; a re-request
  keeps the present pieces until the new snapshot.
- **The pieces schema section** (the seventh, `NetSchemaSection::Pieces`): per type ID the name, mesh, box, collider
  name, the light (its binary visit form) and the state struct (name, version, its schema and the nested structs'); a
  `JoinReject` names it ("schema: pieces differ"). The collision data of the piece colliders is in `collisionHash`.
- `ScenarioWorld::compareChunks` compares the piece modifications of every compared chunk (incl. `nextCounter`); a
  streaming client's chunk with piece modifications must be subscribed. The piece scenarios run in every variant.

### 13.3 Ownership [planned: S16]

- Every replicated root entity has `NetOwner {uint8_t peer}` (host = 0); ownership is defined on roots, descendants
  inherit their root's owner, `NetOwner` on a child asserts. Entities without `NetOwner` belong to the host. Each
  player's character is owned by its peer.
- Components registered `Replicate::OwnerAuthoritative` (`Transform`, velocity, `PlayerInput`, ...) are written by the
  owner and sent to the host; the host does not write them and does not send them back to the owner. On the host, a
  client-owned character is kinematic: `Transform` and the kinematic body use the same pose, the latest received pose
  extrapolated to the current step by its velocity (clamped); the host's interpolation buffer feeds only `RenderPose`.
  Owners send poses every step (unreliable, stamped with the estimated host step, §13.4).
- Effects of the host on an owned entity (impulse, teleport, attach) are reliable `OwnerCommand` messages applied by the
  owner in phase 1. Every `OwnerCommand` that sets the pose (teleport, arrival, `MoveToSpace`) increments the entity's
  teleport counter (`uint8_t`, sent with every owner pose); the host applies the pose immediately and drops poses with
  an older counter. S21 (A13): `OwnerCommand` version 2 carries the space (sent always; the kind stays `kTeleport`, no
  separate move kind): `Replication::ownerMove` behind `moveToSpace`; the owner applies it with the World's space
  primitive; an unknown space is rejected input (the pose not applied, the counter taken, so the owner's later states
  are not dropped as stale). S29b (C15): version 3 adds `kImpulse` (`Vec3 impulse`, `World::ownerImpulse` on a
  client-owned character; the owner adds it to `CharacterBody` as the host does to its own characters; the pose fields
  are unused and the counter is not taken, so a `kImpulse` after a teleport keeps it; an unknown kind is rejected
  input); `kProtocolVersion` 5. The host never takes a space from an owner state: a root state at the current counter in
  another space than the host's is rejected input (`net/rejected`) before the owner record or the interpolation buffer
  is touched; the samples and the first `RenderPose` use the host's space. An aborted phase that dropped an
  `ownerMove`'s command also restores the host's `Transform` of the root (pose and space) with the counter, so host and
  owner agree; the move of a host-owned (or not yet spawned) root in an aborted phase is restored the same way, so the
  rerun of a phase-1 `spaceTransitionSystem` moves it once (its `PendingTransition` removal was dropped with the
  phase's commands).
- **No runtime ownership transfer**: ownership is set when an entity is created (player characters at join,
  `setOwner`) and never changes. Vehicles and carried objects stay host-owned; a driving client sends its
  input (`PlayerInput`, `PlayerAction`) and the game's vehicle control system on the host moves the vehicle, so steering
  has one round trip of latency (§20). A client holds its character while the collision chunk below it is not resident.

S16 implementation (`engine/net/NetOwner.h`, `Replication.*`): `World::setOwner(root, peer)` (host, before the spawn
was sent; asserts a child, a `Player` whose `Player.peer` differs and a later call); `add<Parent>` on an entity with
`NetOwner` and `NetOwner` on a child assert; the World keeps a cached owner per entity slot (rebuilt after a
`Parent`, `NetOwner` or destroy change and after a load), so `ownedBy` and `ownerOf` are one lookup; reparenting a
spawned entity under another owner asserts. Two counters outside components (not saved, not in snapshots): the
command counter per client-owned root (host table and the owner's map; `uint8_t`, wrapping, serial-number compare)
and the snap counter per replicated root (host table, sent in snapshots and spawns; a client snaps when it changes;
the owner ignores it). `ownerTeleport` on a spawned client-owned root applies the pose, increments the command counter,
sends `OwnerCommand` and forgets the stored owner state; owner states with an older counter are dropped. The host's
`ownerPoseSystem` (phase 5) writes the latest state of each client-owned root and its descendants' owner-authoritative
components, extrapolating the pose from the last two states to the current host step (at most 6 steps; not when the
stamps do not increase; S29b: never for a character, whose body on the host would run into what blocked it on its
owner); `stepNetworkOnly` writes them without extrapolation. The host's view of a client-owned character (S29a/b): its
forced-kinematic body in the layer `Character` at that pose, after the update carrying the owner's
`CharacterBody::moveVelocity` (§11).

S16b (the tech demos, §18.4): a driving client's input is the game's control component on its **driver entity** next
to `PlayerInput` (the racing `VehicleControls`, the flight `AircraftControls`; `OwnerAuthoritative`, written by the
driver's owner), and the vehicle names its driver (`VehicleSeat`, host); the host's vehicle system reads the controls
of the seat's driver (neutral without a live driver). Ownership stays as above: vehicles are host-owned, only the driver
belongs to the peer. Actions name the driver; the vehicle's game object maps them through `Driver.vehicle`.

### 13.4 Replication [planned: S16 full state; S32 interest, rate, cosmetic events]

S21 (A5): clients apply a root's `Transform::space` from spawns and snapshots (S16 dropped it): a space that differs
from the replica's moves its subtree (the World's space primitive) and forces a snap, also without a changed snap
counter; children (whose `Transform` the host omits) take their parent's space when they are attached (with the
parent known at the spawn, when it arrives, or by a hierarchy message); the initial `RenderPose` of a spawn carries
the space; an attach that changes the space sets a `RenderPose` in the subtree to the new space at the current pose
and drops its interpolation buffer (its samples are from the old space). The owner never takes its root's space from snapshots (its `Transform` is owner-authoritative): it gets it
from the spawn, a `Resync` and the `OwnerCommand` (§13.3).

- Components are registered `Replicate::Never | Host | HostReliable | OwnerAuthoritative`; events
  `Replicate::Never | Cosmetic`. `HostReliable` is for large, rarely changing components (inventories, container
  contents; S19b: `RenderInstance`, whose mesh name stays out of the snapshots): sent reliably on `Channel::State` with
  the spawn and whenever they change (in step order with the snapshots' host step), never in snapshots.
- **Snapshot size per entity**: the unreliable snapshot state of one entity (its `Host` and `OwnerAuthoritative`
  components) is at most 1100 bytes after serialization (quantized); serialization asserts and names the entity and the
  largest component otherwise. Each packet has a header of at most 16 bytes (host step, flags) including a 1-byte
  flag compressed/raw; the host sends a packet raw when compression does not shrink it, so a complete packet is at most
  1200 bytes in every case. A component that can exceed it is registered `HostReliable`.
- **Full-state snapshots**: at the snapshot rate (default 20 Hz; S16: every step) the host serializes each replicated
  entity once per snapshot with `visit` (quantized per field options; `Host` components and `OwnerAuthoritative`
  components, not `HostReliable`), shared by all clients; per client it concatenates the blobs of its interest set, leaving out the
  `OwnerAuthoritative` components of entities that client owns, splits the result at entity boundaries into packets of
  <= 1200 bytes (bound above), each carrying the host step, compressed with zstd on its own (or raw) and decodable alone,
  and sends them
  unreliable on `Channel::State`; a lost packet loses only its entities until the next snapshot.
  A lost snapshot is replaced by the next one; there are no per-client baselines or acknowledgements. When the network
  budget of §17.10 is exceeded, delta compression against acknowledged snapshots is the planned extension (§20).
- Interest: an entity enters a client's interest within `SpaceTemplate::interestRadius` of its player and leaves
  beyond `interestRadius + interestMargin` (`SpaceTemplate`, default 64 m) (spatial grid, closed over `Parent`;
  asserted `interestRadius >= clientPhysicsRadius`). Entities beyond it are not replicated; showing distant players
  (map markers) is a game message (policy).
- `Entity` fields are sent as `NetId` (0 = none) and resolved through `NetId -> Entity`; the client keeps unresolved
  `NetId`s and resolves them when the target arrives. Spawn (with `classId` and all replicated components) and destroy
  are reliable messages on `Channel::State`; a snapshot entry for an unknown `NetId` is ignored (the reliable spawn
  follows and the next snapshot carries the full state anyway). Leaving the interest set is a `Despawn` (no
  callbacks). [exists: S25] `DespawnMessage {NetId}` (`EngineMessage::Despawn`, State, reliable, one per entity like
  `Destroy`) for an entity the host unloaded (§9.6): the client removes it with its subtree without
  `onReplicatedDestroy`; never for a bound NetId (an unloaded space's state entity stays on the client); a reload is a
  new spawn with new NetIds.
- Clients render remote entities from an interpolation buffer (~100 ms) that writes `RenderPose` (`Replicate::Never`,
  `Saved::No`).
- **Time**: `stepIndex` is local to each peer. Every snapshot carries the host step. A client keeps an estimate
  `hostStep = f(local stepIndex)` from snapshots and the round-trip time measured in local steps (never wall clock) and
  slews it (never jumps, except on a resync). The interpolation buffer, proxies and `world.time()` on clients are
  expressed in estimated host time; owner poses are stamped with the estimated host step; the host clamps extrapolation
  of received poses to 6 steps.
- Cosmetic events are sent unreliably to clients whose interest set contains their position and delivered to
  `RunOn::Client` systems.

S16 implementation (`engine/net/Replication.*`, `NetVisitors.h`, `EngineMessages.*`, `HostClock.*`,
`InterpolationSystem.*`): a host entity is replicated unless it or an ancestor has `NetLocal`; it is spawned in the
first phase-8 replication after its creation (also without peers: its `NetId` is assigned, monotonic per host process
from 2^17; 1 is the world-state entity and 2 + space the space-state entities, bound to the client's own state
entities). The host replication (serial, after phase 8's flush): the structural log, then the spawns of new entities
(roots first, then by depth), destroys, `Hierarchy` changes, `ComponentChange` (additions and removals of replicated
components, the presence of peer-local saved `Never` components, `HostReliable` components whose bytes hash changed),
the full spawn set for peers in `peersJoined()`, the snap counters, and one snapshot per peer: each entity serialized
once (`[NetId][snap counter][components]`; the owner's variant without its owner-authoritative components), split at
entity boundaries into messages of at most `kMaxMessagePayload` with the header `[flags][epoch][host step][sequence]
[part][parts]`, each zstd-compressed alone or raw. An entity's snapshot state above 1100 bytes stops the program
naming the entity and its largest component. Without peers nothing is serialized. The bookkeeping is journaled per
phase and committed when the step (or `stepNetworkOnly`) completes; an abort undoes the aborted phase's part and
rewinds the log consumer. A host load starts a new epoch, sends `Resync` and spawns everything again with new NetIds.
Clients: a `Spawn` creates the entity, its components (`Entity` fields through NetIds; an unresolved one is decoded
again when its target arrives), the presence list, the parent (waiting for an unresolved parent), `RenderPose`, then
`configure` and `onReplicatedSpawn`; snapshots are applied from the newest complete one (snapshots of another epoch are
dropped); owners send `OwnerState` (`[estimated host step][sequence]` + records) every step and a `Ping` every 30
steps; the `HostClock` slews by at most 1/8 step per step and jumps beyond an error of 30 steps (`world.time()` on a
client is the estimated host time).

### 13.5 Game objects on clients [planned: S16]

A client never calls `onSpawn`, `onLoad`, `onCatchUp`, `onDestroy`, `update` or the event handlers. It calls
`configure()` and `onReplicatedSpawn()` when an entity arrives and `onReplicatedDestroy()` when it is destroyed (not on
`Despawn`). S16: a throwing `onReplicatedSpawn` removes the object but keeps the entity and its NetId (the message is
consumed and the client's step aborts, as for any handler, S15); `spawn<T>` on a client asserts; client restrictions
(asserts with `SAIGA_ASSERTS`, errors in the world API): no `destroy` of replicated entities, no `setOwner`, no
`save`/`load` (`canSave()` is false), no `makePersistent`, no `queueAction` for players it does not own. Entities a
client creates are local.

### 13.6 Transport [exists: S15 loopback, messages; planned: S33 network]

S15 implementation (`engine/net/`; `docs/stages/S15_transport_messages.plan.md`):

- `Transport` (`Transport.h`): `localPeer`, `send(peer, channel, packet, reliability)`, `poll`, `TransportStats`
  (cumulative bytes and packets per channel, fragments, drops by loss, budget and missing peer, rejected input). An
  unreliable packet is at most `kMaxPacket` (1200) bytes, a reliable one at most 64 MB (both stop the program); a send to
  a peer that is not connected is dropped and counted.
- `LoopbackTransport::createNetwork(n, LoopbackOptions{dropRate, delayRounds, seed, bytesPerRound})` (and §13.1's
  `createPair`): a star (clients link to peer 0 only), single-threaded. A receiver's round starts with its first poll
  after the previous round ended; a packet sent before round r starts is visible from round r + delay. Loss is drawn at
  send time per link from its own seeded stream. The budget is two token buckets per link, one for unreliable and one
  for reliable data: each gets half of the budget per round while both classes have data (all of it otherwise) and is
  capped at max(budget, 1200), so every packet of either class passes eventually and neither starves the other; an
  unreliable packet that does not fit its bucket is dropped; reliable data goes round-robin between the channels,
  fragment by fragment.
  Reliable packets over 1200 bytes are fragmented (`Fragmenter`: 12-byte header); the reassembler treats fragments as
  untrusted (index, count, duplicates, limits) and a bad one disconnects the link. Destroying an end delivers its
  earlier packets, then `Disconnected`.
- Messages: `MessageList` (engine IDs 0..63, game IDs from 64; typed visit structs or raw payloads; registration errors
  are fatal), `World::send` / `sendRaw` encode into an outbox with per-receiver sequence numbers in send order; the
  outbox is flushed after phase 8, and at once between steps outside a batching scope (world API calls, step listener
  dispatch, the load listeners flush once at their end). Messages are coalesced per (peer, channel, reliability) into
  packets `[base sequence][count]` + per message `[sequence delta][id u16][length][payload]` (varints, `Varint.h`;
  `kMaxMessagePayload` = 1174 bytes for an unreliable payload at any sequence). Phase 1 polls the transport, updates
  `connectedPeers` / `peersJoined` / `peersLeft` (replaced at the next receive after a completed step) and runs the
  handlers in (peer, sequence) order, flushing each handler's commands. Malformed packets, unknown IDs and payloads
  that do not decode are dropped and counted (`NetStats::rejected`, at most 8 log lines per peer and step). An aborted
  step: the throwing message and the ones before it are consumed (with their applied changes and their sends), the rest
  is handled first in the next step; the outbox drops the interrupted phase's entries (the kept ones lose their phase
  tag); handler events are lost with the step's events. Each end announces the peers of the topology at creation as
  `Connected` in its first round, before any packet or `Disconnected` of them. A load discards the
  outbox before its listeners; sends from `configure` / `onLoad` of a load are dropped. Profiler counters
  `net/sent_bytes`, `net/received_bytes`, `net/messages_in`, `net/messages_out`, `net/rejected`; `world_status.net`,
  `describe_world.messages`.
- S22, S26: `NetStats::modificationGaps` counts received terrain parts and tombstones whose sequence skipped one (S26:
  not applied, the chunk is re-requested, `chunkRerequests`; §13.2; the host + client variant fails on any).
- S26: `MessageList::Entry::version` (`M::version`, `addRaw(id, name, version, ...)`: in the network schema). The peer
  lists list admitted peers (D13: the host accepted the peer's `JoinRequest`; a client lists the host once joined), not
  transport connections; the host accepts only `JoinRequest` from a peer before admission, sends nothing but
  `JoinReject` / `JoinAccept` to it, and a client sends nothing but `JoinRequest` before it joined (`droppedNotJoined`);
  `joinsRejected` counts the host's rejections. Profiler counters `net/chunk_snapshot_bytes`, `net/chunk_snapshots`.
  The engine's messages since S26: `JoinRequest` 0, `JoinReject` 1, `JoinAccept` 2 (frozen), `Spawn`, `Destroy`,
  `Hierarchy`, `ComponentChange`, `Snapshot`, `OwnerState`, `OwnerCommand`, `PlayerAction`, `Ping`, `Pong` (3..12),
  `Resync` (13, version 2), `Despawn` (14), `TerrainModification` (15), `TombstoneModification` (16), `ChunkInterest`
  (17), `ChunkSnapshot` (18), `ChunkIndex` (19), S27b `RegionInterest` (20), `RegionSnapshot` (21), S29b
  `PushImpulse` (22: owner -> host, State, unreliable; §11 "Pushing"); `TerrainChunkState`, `GenerationState` and
  `ChunkRecordState` are removed (no backward compatibility of the wire format). S29b (protocol 5): `JoinAccept` /
  `Resync` flag bit 1 carries the host's `WorldConfig::clientPush`. S30b (protocol 6): `PieceModification` (23: host ->
  clients, State, reliable).

Internet sessions need NAT traversal: candidates in S33 are Steam Networking Sockets (relay, NAT traversal) and ENet
(LAN, tests), both behind the `Transport` interface (§13.1). `using MessageId = uint16_t;` with an `EngineMessage` enum
(game messages from 64); messages are sent with `world.send(peer, message)` on `Channel::Control` and handled by the
handler registered in `MessageList::add`. S16: the engine's messages (`Spawn`, `Destroy`, `Hierarchy`,
`ComponentChange`, `Snapshot`, `OwnerState`, `OwnerCommand`, `PlayerAction`, `Ping`, `Pong`, `Resync`; the raw ones
serialized once with the network visitors; S26's IDs above) are registered by `registerEngineMessages`
(`engine/net/EngineMessages.*`);
a handler that receives a message of the wrong direction rejects it as malformed input. `ScenarioWorld` creates the
host and the clients over `LoopbackTransport::createNetwork` and steps the clients from the host's step observer
(§17.3); `spawnPlayer` creates the player entity on the host and calls `setOwner(player, peer)`; the host sends a
snapshot every step.

### 13.7 Sessions [planned: S33]

Drop-in / drop-out: a joining client receives the seed, generator versions, world time and weather, and the state around
its player; a leaving player's character is exported (§15.4) and sent to the client, then its player entity is removed
(the game decides whether something stays behind, e.g. a grave). On `Disconnected` (no clean leave) the host removes the
player's entity group in the same step with the engine-internal unload command (no `onDestroy`; other clients receive a
destroy) after exporting the character from its own state into the next commit (not sent: the client is gone), and emits
`PlayerDisconnectedEvent {characterId, position}` so the game can leave a body or grave (policy). When the host opens a
world save directory (§15.1, from S33), it contains no player entities (the character files are authoritative); joining
players import their character again and arrive through `requestArrival`. `World::save()`/`load()` blobs keep player
entities (scenario round trips, §17.4). After a host crash the world and the characters roll back to the last commit
(accepted; the commit interval is game policy; on rejoin the loaded commit's copy of a character wins, §15.4). Host
migration is not supported; the host's world save is the world.

### 13.8 Determinism and multiplayer [planned: S16]

Reproducibility (§8.6) is a property of `ScenarioWorld` runs, used for tests, not for lockstep. Clients are not
deterministic replicas. S16: the host + client variants are reproducible (the loopback has no loss and is seeded, the
asynchronous client stepping comes from a seeded `Rng`); two runs give equal host hashes and equal client states
(tested).

## 14. Content and data [exists: S11 (data files), S23a (prefabs)]

- Tunable data: one JSON file per type, `data/<game>/<snake_case(T::name)>.json`, an object of named entries
  (`{"wolf": {...}, "bear": {...}}`); loaded in the `World` constructor from `WorldSetup::dataDirectory` (R-DATA-1;
  `engine/data/`: `DataTypeList`, `DataStore`, `readDataFile`/`readJsonFile` with the same rules for other files);
  `world.data<T>(name)` throws `DataError` on a missing name. `configure()` reads its parameters there; systems read
  them per step through a `DataRef<T>` field (§7.2). `world.reloadData()` re-reads the files and applies them only if
  all are valid and no entry was removed (entries are updated in place, so references and `DataRef`s see the new values;
  members set in `configure()` change when the objects are configured again: the `reload_data` tool reloads the world
  for that). Data are not saved. Worlds of one setup can share the parsed store (`WorldSetup::sharedData`).
- Prefabs (authored places, S23a; `engine/content/Prefab`, `PrefabStore`): `<dataDirectory>/prefabs/<name>.json`
  (version 1) or `<name>.v<N>.json` (version N), read once per (directory, name, version) through the content cache,
  never reloaded, not data files of the mechanism above (R-DATA-1 rules: unknown keys, malformed or out-of-range values
  and a missing file are errors naming file and key). Format 1: `footprint` (integer metres, half open), `terrain_patch`
  (origin and size in metres, samples 1 m apart, heights relative to the site's `baseHeight`, weights 0..256),
  `exclusion` rectangles, `entities` (`class`, `position`, integer `yaw_deg`, `components` in the `visit` JSON form,
  `space_link` `{to: "link" | "parent", link, arrival, arrival_yaw_deg}`), `static_geometry` (`mesh`, `position`,
  `yaw_deg`), `spaces` (the instances a site creates, space-0 sites only); `pieces` is an error until S30. Positions:
  x and z exact multiples of 1/256 m, y of 1/1024 m (an inexact value such as 0.1 is an error); everything lies inside
  the footprint; JSON numbers are parsed and written without the C locale (json11 through `ParseNumber` and a
  classic-locale stream). The component values are checked at plan time (phase B, the world API's
  `checkComponentValues`; `Parent`, `NetOwner` and `SpaceLink` refused) and applied after `configure()` / `onSpawn()`
  like the world API's `spawn` (`ComponentJson::mergeComponentValues`: a component the class added is merged, any other
  added with its default and merged). Each prefab has a content hash over its integer content (not the component
  values: a changed value in a released prefab is a review rule, §15.3). Authored by hand; no editor is planned.
- Meshes: procedural or model files (glTF via assimp) [exists: S18 static import];
  impostors baked offline with `--bake-impostors [dir]` (S27c, any engine game, headless: the `.impostor` files of every
  mesh with `MeshLods::impostor`, §10.4); LOD baking (geometric simplification) stays a later tool (not planned). `bool importMeshLods(const std::string& file, MeshLods& out,
  MaterialData* material, std::string& error, const MeshImportOptions& = {})` (`saiga/vulkan/scene/MeshImport.h`,
  `MeshImportOptions { const std::vector<ucvec4>* palette; }`): glTF 2.0 through assimp's glTF2 importer without
  post-processing; LODs are the nodes whose names end in `LOD0`, `LOD1`, ... (contiguous, at most 4; once a LOD node
  exists, mesh nodes outside them are an error) or the whole scene as one LOD; all primitives under a LOD node are
  merged with the node transforms baked (a negative determinant flips the winding); triangles only (strips and fans
  converted by assimp; points and lines are errors); flat colors: vertices duplicated per face with the face normal of
  the baked positions, zero-area faces dropped; the color word `COLOR_0 * baseColorFactor` (linear) as sRGB8 (rounded)
  with alpha 255 unless `alphaMode` is `MASK` (a `COLOR_0` whose alphas are all 0 is a `VEC3` color: assimp 5.2.5
  delivers alpha 0 for them), or the index of the exact RGB palette entry (a miss is an error naming the color);
  `TEXCOORD_0` into `uv`; one material (`usePalette` with a palette, `baseColor` 1, `alphaMask`, `twoSided`, emissive,
  roughness and metalness from the glTF material; merged primitives whose materials differ in these are an error naming
  both); the sphere over all LODs; the end distances are placeholders (LOD i: (i + 1) * 1000) that the game sets
  (R-MECH-1). Errors are messages (false + `error`), not asserts; without assimp it returns an error (the import tests
  are compiled out with `#ifdef SAIGA_USE_ASSIMP`). assimp reaches `saiga_vulkan` through `saiga_core`'s public link.

## 15. Persistence [exists: S11 (save blobs, schema, migration); later stages add their state as stated in their sections]

### 15.1 Save content and layout

- **World save = a directory** [exists: S25] (`engine/save/SaveDirectory.*`, `SaveDirectoryFormat.h`; all IO through
  `SaveFileSystem`: the disk one, or `MemorySaveFileSystem` with a crash model for tests and `ScenarioWorld`): `lock`
  (an advisory lock: a second world or process is refused), `header.sgh` (the schema tables every commit shares,
  append-only, numbered from 0; rewritten only when a table is appended: tmp, sync, rename, sync the directory),
  `world.<c>.sgw` (the world-state file of commit c: the world-state blob, i.e. `World::save` without `TERR`, `CREC`,
  `BASE`, `PIEC` and `EGRP`, and the chunk index `CIDX`, each zstd framed, with a trailing FNV-1a 64), `regions/<space>/<rx>.<rz>.<g>.sgr`
  (region file generation g of 16 x 16 chunks: appended records, never rewritten). A **record** is the complete state
  of one chunk at a commit (G1): `RTER` (sequence, the dense delta), `RREC` (placement version, stamped, tombstones),
  `RBAS` (S27d, format 1: the chunk's stored base as one zstd frame of the stored base codec, after `RREC`), `RPCE`
  (S30, format 1, after `RBAS`: the chunk's piece modifications: the schema table number of the state structs as
  `RGRP`, the piece type table and the per-chunk form of `PieceCodec`), `RGRP` (the
  entity groups with their schema numbers) or, for an unloaded space, `RSPC` (its space-state entity as one
  group); a 32-byte header, one zstd payload, an FNV-1a 64; sections with their own versions (an unknown tag or a higher
  version is an error naming the chunk). The index names at most one record per chunk and keeps a summary per chunk
  (sequence, flags, delta hash, placement version, tombstone count, S27d's stored-base flag (`CIDX` format 2, a u8
  after the tombstone count; format 1 reads as none), S30's pieces flag (`CIDX` format 3, a u8 after the stored-base
  flag; formats 1 and 2 read as none: a flag, not a count, so a chunk whose placed pieces were all removed keeps its
  `RPCE` with its next counter), group schemas and hashes): a chunk whose state fits the summary (a record without
  tombstones, stored base or pieces, no deltas, no groups: the records of every visited chunk, §15.3) needs no record.
- **Pieces in the blob** [exists: S30]: the optional section `PIEC` (format 1, after `BASE`, before `EGRP`; only with
  piece modifications): the piece type table used (per type its name and state struct name), then per space and chunk
  (`ChunkId` order) the per-chunk form of `PieceCodec` (next counter, placed pieces with type codes, exact double poses,
  owner, light and state bytes, removed stamped counters, overrides). A load maps types by name and decodes every
  state through the saved schema (`compareTypes`: Same with the type's reader, Compatible / Migrate through
  `SaveDecoder` and `MigrationList`); an unknown type, an unknown stamped counter, a placed piece outside its chunk or a
  chunk of an enclosed space or without a `TERR` sequence is a load error naming the chunk; a load replaces the piece
  store (`Replaced` per chunk). `diffSaves` names the first differing chunk (`pieces space s chunk (x, z)`). The
  `Removed` policy for piece types [deferred] (an unknown saved type is a load error). Players and every resident entity stay in the world-state file (until S33). Players' `--save <dir>` (§8.3).
- **The modification state stays in memory** (G2 of the S25 plan; replaces "unloaded chunks live on disk"): terrain
  deltas and chunk records of every chunk are in memory (exact, lock-free `terrainHeight` / `terrainSample` for any
  point, synchronous edits of non-resident chunks, the visual path's coarse levels); the store holds them durably and a
  commit writes only dirty chunks (marked at `onTerrainChanged`, `onRecordChanged`, unload and reload). Entity groups,
  the large and unbounded part, live on disk: a group's bytes leave memory once it is in the current record and its
  chunk is neither requested nor resident (at a commit's completion and when the residency unloads the chunk).
- **Commits** [exists: S25]: `World::commit()` between steps freezes the world-state blob, a snapshot of the index and
  every dirty chunk (copy-on-write references of its `TerrainEditStore` blocks: a writer clones a block a frozen commit
  still holds in its reserve step; its record, its groups by shared bytes) and hands it to the **IO lane**
  (`SaveIoQueue`: one task at a time on the streaming pool; reads of stored groups at their chunk's residency priority,
  commits at -50000; `synchronousIo` runs a task inside the call: tests, `ScenarioWorld`). The commit task: truncates
  every region file it touches to its committed end, writes the header if a table was appended, decides compaction (a
  region file at least 1 MiB with less than half live bytes gets generation g + 1 with its live records copied
  verbatim), appends one record per frozen chunk (a disk-only group read from the old record; an unreadable one is
  omitted, counted and logged: the backup commit still names it), syncs every touched file and every directory with a
  new entry, then writes `world.<c>.sgw` (tmp, sync, rename: **the commit point**, then sync the directory) and removes
  `world.<c - 2>.sgw` and the region files no kept commit names. Two commits are kept (the newest and its backup). A
  failed commit marks its chunks dirty again and reuses its number; a commit while one is in flight is deferred to the
  first step boundary after it completed; automatic commits every `commitIntervalSeconds` of world time (game policy,
  default 300 s). Every load and open bumps the store's generation (completions of the old one apply nothing) and first
  waits for the commits.
- **Open** (`World::openSaveDirectory`): the lock; a missing or empty directory, or one with only the garbage of a
  crashed first commit (no `world.*.sgw` of any kind), adopts the current world as commit 1; any unknown name or only
  invalid world-state files is an error (never overwritten). Otherwise the newest valid `world.<c>.sgw` (trailer, frames)
  with the records of its chunks with deltas or tombstones and every space record goes through the world loader
  (validate-then-commit, every S11-S23 check); only corruption (a checksum, a framing, a record that does not match its
  index entry) tries the backup (`usedBackup`), a semantic or version error is an open error at once. Then the cleanup:
  corrupt newer candidates renamed to `.corrupt`, `.tmp` and unreferenced files removed, kept region files truncated to
  the largest end a kept commit records. `closeSaveDirectory` reads every disk-only group back and unlocks.
- `world.save()` / `load()` (byte blobs) remain for scenario worlds, tests and the world API's snapshots. [exists: S11]
  Blob layout (`engine/save/SaveFormat.h`): magic, format version, sections `HEAD` (engine version, step rate, step,
  time), `SCHM` (schema table), `ENTS` (slot table and free list), `COMP` (per type the values in the pool's dense
  order, so views iterate in the same order after a load), `EVNT` (pending events), `ACTN` (queued actions), `STAT`
  (RNG, `Persistent` counter); uncompressed (S25 compresses files). `save()` is deterministic. Not saved: `Saved::No`
  components, game objects (recreated), the grid, hierarchy order, child counts, tick evaluation, change flags (rebuilt
  by the load); paused, time scale and accumulator (app state). S24 (G9): the `ENTS` slot byte keeps its layout but
  `Simulated` is written set for every alive entity (derived: a load of a streaming world rebuilds the residency and
  evaluates every flag before `tryLoad` returns; a world without streaming sets the flag on every entity); the resident
  set is not saved; `IslandState` (the last reported island count) is a global of streaming worlds. A load keeps the time of the save (`time()` stays
  `steps * dt` when the step rate and the saved time agree; otherwise the saved time + steps since the load * dt).
  Saves are untrusted input: the schema's type strings are bounded (256 characters, nesting 8, arrays of at most 2^16)
  and decoding work is bounded (elements without bytes share a budget).
- `tryLoad` checks everything before the world changes (a rejected save leaves the world unchanged: format, schema,
  slot table, free list, every value, `Parent` targets and cycles, unique `PersistentId`s, class IDs), then replaces all
  entities (removes and creates in the structural log; load listeners get the log range), rebuilds the derived state and
  recreates the game objects in three passes (create all, `configure` all, `onLoad` all; `onSpawn` is not called; during
  a load `configure` makes no structural changes and `onLoad` adds or removes only `Saved::No` components of its own
  entity, neither edits the terrain (S22): refused in every build, an assert and an exception that becomes a hook
  error); a load is refused (an error, the world unchanged) inside a step, a game hook or a view; a hook that throws
  removes its entity with its descendants without hooks and is reported in
  `LoadResult::hookErrors` (a throwing load listener in `listenerErrors`; the others still run). A state entity freed by
  a load (its components are no longer registered as state) must have no children, `PersistentId` or game object, and
  state entities never have game objects.
- **Optional sections** [exists: S21] (A11, D7): the blob's sections follow a fixed order, `HEAD, SCHM, SPCE?, GENR?,
  TERR?, CREC?, BASE?, EGRP?, ENTS, COMP, EVNT, ACTN, STAT` (S27d's `BASE`, format 1, only with stored bases: per
  space in `SpaceId` order its chunks in `ChunkId` order with the length and the zstd frame of their stored base) (? optional; the table `kSaveSections` with each optional entry's highest
  readable format version). An optional section may be absent; it starts with its own format version (u32), and a
  version this build does not read is a load error naming the section; an unknown tag, a section out of order or twice
  and a missing required section are errors naming the expected sections. `kSaveFormatVersion` stays 1 (older builds
  reject a blob with an optional section as an unexpected section). A stage adds a section by the recipe of the S21
  plan (Scope 5): its tag, its table entry, a `ParsedSave` member (a parsed value from `parseX(BinaryReader&, version,
  X&, error)` or a raw `ParsedSave::Range` decoded by the loader), the writer in `World::save` between `SCHM` and `ENTS`
  (only with content), the load check before the commit and a case in `diffSaves`. S21's `SPCE` (format 1, written
  with more than one space): the space count, then per `SpaceId` the template name and kind (names may repeat from
  S23a); the **prefix rule**: the save's rows must equal the setup's first rows (fewer spaces load: appended
  templates; more spaces, another name or kind at an index are load errors naming the space and both values; spacing
  and size are not compared). Templates are append-only; from S23a the rows are the world plan's instances (§12.1). The
  load also checks the staged spaces (every entity below the save's space count, at most one space-state entity per
  space, a child in its parent's space, `PendingTransition` / `SpaceLink` targets below the setup's space count) and
  maps the space-state entities by their `Transform::space` (§7.8).
- **`TERR`** [S22] (format 1, written only when a chunk has terrain state, sequence > 0): the count of spaces with such
  chunks; per space in `SpaceId` order the `SpaceId`, the base spacing, N and the chunk count; per chunk in `ChunkId`
  order x, z, the sequence (> 0), flags (bit 0: deltas present) and with deltas the encoded length and the dense N x N
  delta in `TerrainDeltaCodec` form, zstd compressed (an exception to "uncompressed"; equal bytes within one build).
  `parseTerrainSection` checks the structure and the codec's bounds; the loader checks the rest before the commit
  (an open-world space of the setup with the same spacing and N: a changed spacing would need a migration that is not
  offered; chunks inside the space, ascending and unique; deltas present only with a non-zero value; the border rule: a
  sample shared by two chunks has one value, and a non-zero border sample is present in every chunk of the space that
  contains it). The staged state replaces the store in the commit (no hook call, blocks only for non-zero deltas); every
  chunk with deltas before or after goes through `onTerrainChanged` without an event; the host state list and the
  change list are cleared. `diffSaves` reports one-sided chunks, sequence differences and per differing chunk the
  number of differing samples and the first one (kind `terrain`).
- **`GENR`** [S23a] (format 1, written when the world writes generation state: a non-legacy generator or chunk records):
  the seed (u64); the template count, per template the generator name; the generator count, per generator in name
  order the name, the pinned and the current version (u16 each), the slot count and per slot the name and flags; the
  space count N and the combined plan hash of the spaces 0..N-1 (§12.1). **`CREC`** [S23a format 1, S23b format 2] (only with chunk
  records): the count of spaces with records; per space in `SpaceId` order the `SpaceId` and the record count; per
  record in `ChunkId` order x, z, the placement version (u16) and the host's stamped flag (u8); format 2 (S23b) appends
  the tombstone count (u32) and per key in (slot, counter) order the slot (u8) and the counter (u32); format 1 reads as
  records without tombstones. Load errors naming the chunk: keys not sorted and unique, tombstones in a space whose
  generator has no slots, a slot beyond the slot table, a counter not below `candidatesPerChunk(slot)`. The load checks of §15.3 run before the commit (with phase A and B of the pipeline on the saved
  pins); the commit replaces the plans if the pins change them, then the records, before `TERR`'s commit. `diffSaves`
  reports `generation` differences (seed, template generators, per generator versions and slots, space count, combined
  hash) and `record` differences per chunk. `data/tests/engine/save_s23a.bin` (the content test setup with a stamped
  site and an edited chunk) is the format-1 input (`ChunkRecords.Format1LoadsWithoutTombstones`: read without
  tombstones, saved as format 2); `save_s23b.bin` guards format 2 with persisted tombstones
  (`ChunkRecords.CommittedSaveLoads`); `save_v1.bin` (flat, no `GENR`) keeps loading.
- **`EGRP`** [S25] (format 1, written only when the chunk store has stored groups or unloaded spaces; so worlds without
  unloading save as before): the extra schema tables the groups use besides `SCHM` (number 0), the chunks with groups
  in `ChunkId` order (per group its table number and the group form), the unloaded spaces (a flag and the space-state
  entity's group). `save()` reads disk-only groups through the file system (one read per chunk record, `syncReads`;
  blobs stay self-contained). The load checks chunks inside their spaces, sorted and unique, group forms structurally
  valid, `PersistentId`s unique across `COMP` and every group, no state entity of an unloaded space in `ENTS`; the
  groups' values are decoded at reload (lazy). A blob load into a world with a directory marks every chunk with state or
  groups dirty. `diffSaves` reports kind `stored_group` (group counts, per differing group its position, root class and
  entity count, the unloaded spaces); `dumpJson()` lists the stored groups per chunk (root class, entities).
- JSON dump (`world.dumpJson()`) for debugging: the JSON form of `VisitJson.h` (exact numbers; 64-bit values beyond 2^53
  as strings). `diffSaves(a, b)` compares two blobs by name (fields, entities and components on one side, world-level
  state; filters and paging) without building worlds; `World::diff` formats it.

### 15.2 Schema and migration (long-lived worlds across patches)

- The save header holds all **schema tables** ever used by this save, numbered; every chunk record and character file
  stores its schema table number and is migrated lazily when it is loaded. A schema table lists per component, event,
  class and message its name, version and field list (name, type), plus name tables for enum values, meshes, piece types
  and generator slots. Data is loaded by name and IDs are remapped through the name tables: fields that no longer exist
  are dropped, new fields get their defaults. A field type change without a version increment is a load error.
- Nested `visit` structs (e.g. `ItemStack` in an inventory vector) and piece state structs have `name` and `version`,
  appear in the schema table and take `MigrationList` entries like components (R-SAVE-1 applies to them). Every chunk
  record section (heights, tombstones, grass, pieces, region summaries, entity groups) has a
  section tag and format version; unknown sections are a load error.
- A removed component, class or piece type needs a registered `Removed {name, policy}` entry (drop the entity, drop the
  component, or replace with another type); otherwise loading fails with a message naming it.
- A component whose meaning changed increments `version` (R-SAVE-1) and registers a migration that rewrites the loaded
  field values from an older version before they are applied.
- Within one build, save -> load restores all saved state (an equivalent world: equal `save()` bytes and `hash()`; the
  engine's systems continue identically in the tests, which is not a guarantee, §8.6); across versions it is as exact
  as the migrations.
- Implementation (S11): a type whose saved schema equals the registered one is read straight from its binary form;
  changed types (fields added or removed, enum values added or reordered, an older version) are decoded by the saved
  field list into the JSON form, migrated (`FieldMap`, nested structs first), stripped of fields that no longer exist and
  merged into a default value; a field type change without a version increment, a version gap without a migration and
  a save from a newer version are load errors; a stored enum value whose name was removed is an error. Types without
  saved values need no `Removed` entry; pending events of unregistered event types are dropped (logged); a component
  now registered `Saved::No` is dropped. Cross-component migrations (split, merge) come when a game needs them. S25: every
  entity group stores its schema table number (the directory header's numbering; a blob's `EGRP` numbering) and is
  migrated lazily when it reloads (a group that cannot be decoded is kept, logged and retried); the record sections and
  the index have their own format versions. A committed golden save (`data/tests/engine/save_v1.bin`) and the committed engine schema
  (`data/tests/engine/schema.json`, S19b: with `RenderInstance`) make R-SAVE-1 violations of engine types fail in CI.
- **Mesh names** (S19b): `RenderInstance` is saved by mesh name; the loader step `checkRenderMeshes` (over the staged
  `RenderInstance` values, before the commit, validate-then-commit) resolves aliases (`World::registerMeshAlias(old,
  name)`: a game renames a mesh; `MigrationList` is keyed by the engine component's version, which a game cannot bump)
  and sets the cached `MeshId`s; an unknown name is kept (cached 0: tracked, drawn once the mesh is registered) and
  reported in one `render` log line per load with the names and the entity count, so a save stays loadable. The IDs of a
  save's names follow the loading world's registration order (the hash does not depend on it).

### 15.3 Generator versions [exists: S23a (pins, records of stamped chunks, GENR / CREC), S25 (every resident chunk of a streaming world), S27d (retiring a placement version)]

- A world **pins** the world-plan and terrain generator versions it was created with, so terrain stays continuous
  across chunk borders and under existing bases.
- The set of generated chunks stores per chunk the placement generator version it was generated with (uint16; prefab
  versions come from the pinned plan); newer versions apply only to chunks generated later.
- All generator versions a shipped game ever used stay callable (the `version` argument of the `Generator`
  functions, §12.1), for all layers. A chunk's
  base is regenerated from (seed, pinned plan/terrain version, its placement version); the chunk store holds
  modifications, entity groups and, for chunks of retired versions, their stored base.
- **Prefabs are versioned content**: a shipped prefab file is never edited; a change adds `prefabs/<name>.v<N>.json`.
  The first version of a prefab is `prefabs/<name>.json` (v1). The world plan stores per site the prefab name and
  version; they are part of the pinned plan version, so every chunk of a site, its height patch (`height()`) and its far
  mesh use the same prefab version. A chunk's placement version does not select prefab versions. A new prefab version
  reaches existing worlds only through a new plan version (never for an existing world). All shipped prefab versions
  stay in the game data.
- **Retiring a placement version** [exists: S27d] (H16 of `docs/stages/S27_far_content.plan.md`): only placement
  versions retire; `plan()` and `height()` of every pinned version stay callable forever (unvisited chunks need them for
  continuous terrain; a 32 km space's heights would be 4 GiB at 1 m). `Generator::retirement()` returns
  `GeneratorRetirement {storeBelow, callableFrom}` (registration: `1 <= callableFrom <= storeBelow <= version()`, or
  `storeBelow` 0 and `callableFrom` 1; a world's current placement version is never retired: a load, the World
  constructor and the client's adoption check it). Placement versions below `storeBelow` are retired: a chunk whose
  record is at such a version gets a **stored base** (its generated `ChunkPlacement`: tier-1 instances, grass mask,
  section hashes; `StoredBaseCodec`, zstd per chunk) once. The two-build process: a build that still has the code
  (`callableFrom <= v < storeBelow`) converts after every load or open in the background (`StoredBaseConversion`, the
  host's records below `storeBelow` without a base in `ChunkId` order, `jobsPerUpdate` (4) pool jobs in flight between
  steps, the completion stores the base if the record is unchanged and marks the chunk dirty, so the next commit writes
  its `RBAS`; resumable: a save in the middle keeps the converted ones, the next load queues the rest; a subscribed
  chunk is converted on demand; `world_status.stored_bases {count, bytes, converted, remaining}` and a log line per
  10 %); a later build raises `callableFrom` (the code is gone) and refuses a world that still needs generation below
  it, before the commit ("chunk X needs placement version v of generator G, which this build no longer generates: open
  the world once with a build that stores it"). Stored bases are World state in memory (`World::storedBases`, thread
  safe: the pipeline's spaces share it; `generatePlacement` decodes a chunk's base into the `ContentCache` before it
  would generate, and asserts that `candidate` / `grassMask` are never called below `callableFrom`), saved in `BASE` /
  `RBAS` and sent to clients (§13.2), **not** hashed by `world.hash()` (a pure function of seed, pin, chunk and record
  version, whose record is hashed; the background conversion would make the hash depend on pool timing). The load
  checks a stored base: only for a record at a retired version, its version and pin equal to the record's and the
  space's, the codec's bounds, the tier-1, grass and total hashes equal to the decoded content's, the stamp and static
  hashes equal to the plan's. Measured (S27d): about 31 KB per chunk for the test generator v1 at 2 m (1 300
  instances, a 128^2 grass mask) and 33 KB for flight v1 at 1 m (290 instances, a 256^2 mask, the larger part).
- **S25: every resident chunk gets a record** (streaming worlds on the host, spaces whose generator has slots or whose
  plan has sites): when a chunk becomes resident (`onResident`) and has none, the step-start hook or
  `chunkEntitySystem` writes `{current placement version, no tombstones}` (no `onRecordChanged`: the effective record
  does not change). A newer placement version then reaches only chunks that were never resident; worlds without
  streaming keep the accepted drift in visited but unmodified chunks.
- **S23a**: one version counter per generator: the plan and the terrain at the pinned version, candidates and grass at
  the chunk's placement version (>= pinned; `candidate(p, plan)` accepts a plan of any version <= p). A new world pins
  every registered generator's `version()`; the current placement version is `version()` on the host and on clients.
  Before S25 only chunks with state have a record (the stamped chunks; S23b the tombstoned ones; a load keeps the
  saved records and so an older placement version; S23b's content render sets and grass masks of such a chunk use it); a chunk without a record is generated with the current version
  (placement drift after an upgrade in visited but unmodified chunks is accepted until S25). `GENR` stores the seed,
  the generator per template, per generator (name order) the pinned and current version and the slot table, and the
  space count with the combined plan hash; `CREC` the records with the host's stamped flag. Both, like
  the generation info of the handshake (S26) and the generation part of `world.hash()`, exist only when the world
  writes generation state (a
  non-legacy generator or records). The load checks (before the commit, each a load error with the world unchanged):
  the saved seed equals the setup seed (D11: the seed is setup); the saved generator per template equals the
  registered one (templates beyond the saved count are new); no version above `version()`; slot tables are an
  append-only prefix; the plans of the saved pins (phase A and B) give the saved combined plan hash over the first N
  spaces ("a released version changed" otherwise) and the world's current space table (no run-time rebuild); records
  inside their space, between the pin and `version()`, only in spaces with slots or sites. A save without `GENR` (from
  before S23, or of a flat or hook world) loads only if every template's generator is `legacyTerrain`. A host load with
  other pins (the same space table) replaces the plans and drops everything derived from the old ones (the terrain
  store, pyramids, edited masks; the sink's terrain is cleared); S22's deltas lie on the loaded pins' base (lazy
  base). Connected clients receive the loaded generation info in `Resync` v2 and adopt the loaded pins (S26, D6: the
  same phase A and B build, the host's combined plan hash; a failure is local, `JoinState::Rejected`); a joining client
  adopts the host's pins from `JoinAccept` the same way (E11). Base snapshots of retired versions: `ChunkSnapshot` bit
  3 (S27d, §13.2).

### 15.4 Characters [planned: S33]

A player's character (the entity group of the player entity: its components, children and inventory) is a **character
file** on the player's machine, with the same header and migrations as world saves, so characters move between worlds
and versions; the game decides what is kept. On join the client sends it (`Channel::ChunkData`) and the host imports it;
the host exports the connected characters at every commit step from the same frozen snapshot as the world (§15.1),
and a disconnected character from the host's own state into the next commit (§13.7). Every commit stores the latest
export of every character that has played in the world (carried forward from the previous commit, part of the save
directory). The host sends a connected client its export only after the world-state file of that commit has been
renamed into place (the client keeps the newest), and on leave. The host keeps the
latest export of every character in memory until a commit stores it: the export of a clean leave (the same file the
client receives) and the export of a disconnect. **Rejoin**: if the host has a copy for the joining `characterId`
(in memory, else in the loaded commit), the host copy is authoritative: it is imported and sent back to the client.
Without a crash this is the leave-time export, so nothing is lost; after a host crash (§13.7) it is the loaded commit's
copy, so the character rolls back together with the world (no item exists twice). Otherwise (a new character, or the
first visit of this world) the client's file is imported normally. `World::exportCharacter(Entity player)` [S33] exports and sends one character at any time, so
a game can export more often (e.g. on inventory changes, policy). On import into the world that exported the character,
its `Persistent` IDs are kept if still free; otherwise (and in other worlds) they are reassigned from the target world's
counter and remapped inside the group; `PersistentId` fields pointing outside the group become null. On leave the player
entity is removed after the export is acknowledged. The save directory contains no player characters from S33 (§13.7);
`World::save()`/`load()` blobs keep them.

## 16. Tooling: MCP and running the game

### 16.1 Running the game

| Step | How | Status |
|---|---|---|
| Configure | as in `AGENTS.md`, plus `-DSAIGA_BUILD_SAMPLES=ON` for the sample executables | [exists] |
| Build | `cmake --build build --target game_world` | [exists] |
| Start with MCP | `<build>/samples/games/game_world` (MCP on port 8765, `--mcp-port N` or `SAIGA_MCP_PORT`; command-line options, no `config.ini`, §8.3) | [exists: S13] |
| Start without a display | `--headless` (offscreen frames), `--headless --no-render` (no Vulkan device) | [exists: S13] |
| Connect | `.mcp.json` server `saiga-world` (`http://127.0.0.1:8765/mcp`); scripts can POST JSON-RPC | [exists] |
| Ready | `tools/list` answers | [exists] |
| Stop | MCP tool `quit`, ESC in the window, or SIGTERM by the full executable path (the main thread is renamed `Saiga::main`, `pkill -x` by name does not match) | [exists: S13] |
| Benchmark | `--benchmark <name>` (§17.7) | [exists] (S03; S13: `game_world` on `EngineApp`) |
| Co-op in one process | `--coop [delay]` (§8.3): a hidden host and the rendered client world over loopback; the tools see the client | [exists: S16b] |
| Save directory | `--save <dir>` (§8.3, §15.1; any engine game; not with `--scenarios` or `--benchmark`; with `--coop` the host world): opened after the game's start (an existing directory replaces the world through the load path, a new one adopts it), automatic commits every `EngineAppSetup::saveCommitIntervalSeconds` (300 s of world time), the commit at quit (the `quit` tool, the window's close) and its wait; the Engine tab (F3) shows the commit, the one in flight and the last error; `save_status` / `commit_save` | [exists: S25] |

### 16.2 MCP tools

| Tool | Contract | Status |
|---|---|---|
| `screenshot(gui?, complete?, format?, max_width?)` | the next rendered frame as jpg (default) or png (by default the frame as it is, what the user sees; `complete: true` first streams the view's terrain completely and waits for its uploads: a complete point that blocks the window; the residency of the streaming centres is completed only by the fatal captures, `--screenshot` and the first frame), downscaled to `max_width` (default 1280, 64..8192, never upscaled), with the camera, step and frame; GUI hidden unless `gui`; an error without a device or when no frame is rendered before the deadline (answered once; the GUI flag restored) | [exists: S14] |
| `set_camera(space?, position?, look_at?, yaw_deg?, pitch_deg?, release?)`, `move_camera(forward?, right?, up?, yaw_deg?, pitch_deg?)` | place / move the app camera (within ±1e6 m; `look_at` wins over yaw/pitch; move along the ground plane, pitch clamped to ±89); both take the camera hold (§8.3) until `set_camera(release: true)`; S19b: they write the double view camera (`setViewCameraByTool`), the field of view stays the game's; S21: `space` (default: the current one) validated against the view world's spaces (the client world with `--coop`); the camera JSON has `space` | [exists: S14] |
| `game_get_state`, `game_set_camera(position?, height_above_ground?, walk_mode?)`, `game_set_settings`, `game_terrain_query` | the world prototype's game tools (`game_world`): extent, statistics, settings and the camera's ground height; position [x, y, z] or [x, z], height above the terrain, walk mode (no hold: the app camera is that game's render camera); render settings (S19b: `fovy` sets the view camera's field of view); terrain heights. S19b: `WorldMcp` (`saiga_vulkan`, no engine header) reaches the app's view camera through `WorldMcpContext::getCamera` / `setCamera` (a tool write without a hold), which `game_world` sets | [exists: S14, renamed from `get_state`, `set_camera`, `set_settings`, `terrain_query`] |
| `describe_world`, `world_status` | the registrations (components with fields, types, replication, global/space state; S19d: `structs`, the fields of the nested structs a component field names by its type; classes; events; operations); step, time, paused, time scale, counts, hash. S21 (A14): `describe_world.spaces` (per space id, name, kind, `size_chunks`, `has_terrain`, `sea_level` with terrain, `site_origin` of an enclosed space), `world_status.spaces` (per space the entities without the state entities and the players in it) | [exists: S10] |
| `list_entities` | `{class?, components?: [names], near?: {space?, position, radius}, include?: [names], limit? (100, <= 1000), after?}` -> entity, class, position, component names in index order, the values of the `include` components; near selects by the grid of the last step (`grid_step`) and reports that `grid_position` and the `distance` from it next to the live `position`; `next` when more exist. S21: `space?` (the entities of one space, without `near`) | [exists: S10] |
| `inspect(entity, components?)` | class, flags, parent, children, every component as JSON | [exists: S10] |
| `set_component`, `add_component`, `remove_component`, `set_transform` | applied at once (between steps); merges the given fields (missing keys keep values; unknown keys and wrong types change nothing; the error lists the fields); Transform through its setters (a teleport by default; refused for children: their `LocalTransform` decides); Parent with the cycle check (no world-state parent or child); Behaviour: the tick flags (the interval is derived again; writing `tickInterval` or `classId` is an error); not `Behaviour` (spawn) or `Persistent` (makePersistent); writes must be finite (nan and inf are errors; quaternions are normalized); `set_component` and `set_global` return the new `values` and the `previous` writable ones (an undo payload `set_component` accepts) | [exists: S10] |
| `move_to_space(entity, space, position, rotation?)` | S21 (A14): `World::moveToSpace` of a root (rotation default: the current one); errors for a child, a state entity, an unknown space and a client's replicated entity (a client-owned root on the host is allowed: the `OwnerCommand` path); returns the entity and `previous {space, position, rotation}` (sent back it restores the entity). The `space` key of `set_transform` and of `set_component`'s `Transform` values is refused with a text naming `move_to_space` | [exists: S21] |
| `edit_terrain(space?, op, center, radius, strength)` | S22: `World::editTerrain` between steps on the host (op `add`, `subtract`, `flatten`, `smooth`; center [x, y, z] or [x, z], y the flatten target); refused inside a step, on clients (with `--coop` the tools see the client world), for an unknown or enclosed space and for an invalid brush (the error names the field and the bound); returns `changed_samples`, per changed chunk `{chunk: [x, z], sequence, box: [x0, z0, w, h]}` (chunk-local samples) and the changed `box: [x0, z0, x1, z1]` in metres; logged under `api`; not registered read-only | [exists: S22] |
| `terrain_height(space?, x, z)`, `terrain_edits(space?, limit?, after?)` | S22: the exact surface height (§12.2, incl. edits) with the three integer samples of the triangle and `edited`; the chunks with terrain state in `ChunkId` order (sequence, `has_deltas`, `non_zero_samples`, the delta min / max in metres), paged (`next`) | [exists: S22] |
| `chunk_info(space?, chunk?: [x, z], position?: [x, z])`, `list_sites(space?, near?: {position, radius}, limit? (100, <= 1000), after?)` | S23b, reads: the chunk, `placement_version` (effective), `recorded`, `stamped` (host), `sequence`, `tombstones` (slot name, counter; at most 200, `truncated`), `tombstone_count`, instances per slot, the site keys, `content_hash` (generated on demand), errors for a chunk outside the space; per site key, prefab, version, position, quarter turns, base height (m), footprint, linked space IDs and its chunks with their stamped state, paged (`next`) | [exists: S23b] |
| `streaming_status(space?, chunks?: bool, limit? (100, <= 1000), after?)`, `request_arrival(entity, space?, position: [x, y, z], rotation?)` | S24 (G18), reads: `enabled`, `synchronous`, the residency statistics, per space the requested / resident / pending chunks and the centres (entity, position, `arrival`), the islands and the limit, the simulated count, the pool (queued, running, residency jobs); with `chunks` the chunks in `ChunkId` order (state, parts, wanted, requested, distance, job), paged (`next`). `request_arrival` changes: `World::requestArrival` between steps on the host (errors on a client, inside a step and for a refused request with its reason: pending, island limit, range); returns `accepted`, the target, the island progress and `held`. `chunk_info` adds `residency: {state, parts, requested}`, `world_status` `streaming: {enabled, resident, pending, stalls, islands, simulated}`, `inspect` `held`; `set_component` / `add_component` / `remove_component` re-evaluate the entity's `Simulated` tag (an `alwaysSimulate` edit applies without a move) | [exists: S24] |
| `place_piece(space?, type, position, rotation? \| yaw_deg?, owner?)`, `remove_piece(space?, chunk, slot, counter)`, `set_piece_state(space?, chunk, slot, counter, state?, light?)`, `list_pieces(space?, min, max)` | S30, changes (the first three, host only between steps; an error on a client, for an unknown type, an enclosed space, a position outside the space, and a refused placement; S30b: a networked host writes, the clients receive the changes): place (returns chunk, slot 253, counter, sequence), remove (idempotent: `changed`), the state as visit JSON merged into the current value and the light switch; reads (`list_pieces`): at most 200 pieces in the box `{chunk, slot, counter, type, position, rotation, owner (a string), stamped, light, state}`, `count`, `truncated`. `chunk_info` adds `pieces {placed, stamped, removed_stamped, overrides, next_counter}`, `world_status` `pieces {chunks, placed, sets, light_lists, stats}` | [exists: S30] |
| `tombstone(space?, chunk: [x, z], slot, counter)` | S23b, changes: tombstones one tier-1 instance (host only; on a client an error), slot by name; errors for an unknown slot, a counter out of range, a rejected or excluded candidate and a chunk outside the space; idempotent (`changed: false`); returns the sequence (an exhausted sequence, `UINT32_MAX`, is an error). `edit_terrain` reports `tombstoned: [{chunk, slot, counter}]`; `describe_world` adds `generators: [{name, version, pinned, current, slots: [{name, flags}], integer_only}]`, `world_status` `generation: {seed (string), mismatch, checked}` | [exists: S23b] |
| `spawn(class?, position, rotation?, scale?, space?, components?)`, `destroy(entity)` | initial components as JSON, checked before anything is created and applied after `onSpawn` (merged into components the object added itself); returns the entity; destroy returns the destroyed descendants (onDestroy runs); world-state entities cannot be destroyed | [exists: S10] |
| `get_global`, `set_global` | world-state (or with `space` space-state) components | [exists: S10] |
| `emit_event(event, values)`, `queue_action(player, action, aim?)` | the gameplay path: readable in the next step (e.g. `DamageEvent` reaches `onDamage`) | [exists: S10] |
| `pause`, `resume`, `step(n)`, `time_scale(s)` | `step` only while paused, runs n steps (stops at the request's answer deadline, the tool timeout minus a tenth (`McpServer::answerMarginFraction`, 0.1; tests with short timeouts raise it): `ran`, `stopped_early`; `apply` shares one budget and stops between operations) | [exists: S10] |
| `changes_since(cursor?, include_moved?, limit?)` | created, destroyed (its components folded in), component added/removed with sequence numbers and steps (a journal of 100000; `truncated`, `more`; `limit` per call, default 200); with `include_moved` the entities moved since the cursor (once each, with the handle they moved with; a move window's members are fixed when it opens (a snapshot shared by the cursors paging it; the newest 16 windows are kept, an older continued window reports `moves_truncated`) and paged by entity index with `moved_more`, so every entity that moved in it is delivered; moves made meanwhile come in the next window; tracked from the first such call); the cursor is opaque (`0`: everything kept, `"now"`: from now on); one of another session (a random epoch per API) is an error | [exists: S10] |
| `get_profile(steps?, scopes?)`, `reset_profile`, `measure_performance(steps? \| frames?)` | step profile (§17.1), filtered by scope path prefixes; measure (at most the 600 samples of the history) runs n steps while paused or waits for n steps while running (refused at time scale 0); `frames: n` (the app with a device, `WorldToolsOptions::measureFrames`) measures the next n frame loops, also while paused: their frame profile, the steps they ran (`steps.ran`, `truncated` beyond 600) and the GPU samples of the frames they rendered (`gpu.frames`); a load, a profile reset or `run_scenario` meanwhile is an error | [exists: S10; S13 adds frame and GPU scopes; S14 `frames`] |
| `logs(since?, category?)` | log lines with a sequence number > `since` (at most 500, `first`, `truncated`; category `api`: the edits made through the tools, logged after they ran with `ok` or `failed:`; an empty result names the known `categories`) | [exists: S10] |
| `apply(operations)` | a batch `[{op, ...arguments}]` or `[{op, args: {arguments}}]` (for `edit_terrain`, whose brush argument is `op` too) in order; stops at the first failing operation (the earlier ones stay applied); available read-only when every operation reads | [exists: S10] |
| `save_snapshot(name, overwrite?)`, `load_snapshot(name, paused?)`, `list_snapshots`, `delete_snapshot(name)`, `diff_snapshot(name, against?, entity?, components?, limit?, after?)`, `export_snapshot(name, file, overwrite?)`, `import_snapshot(name, file, overwrite?)` | in-memory saves of the world (16, 256 MB) to roll back experiments and compare them (`diffSaves`: summary per kind and component, paged differences with class and position of one-sided entities); files only in the directory set by the app (`WorldToolsOptions::snapshotDirectory`, plain names); a load is one `world_loaded` entry in `changes_since` (cursors from before stay valid and answer `reloaded: true`); `WorldApi::rebind(World&)` moves the API and the tools to another world | [exists: S11] |
| `get_data(type, name?)`, `reload_data(reconfigure?)` | the data files (§14): an entry or the entry names; re-read after edits (nothing changes on an error), optionally reconfiguring every game object (a save and load) | [exists: S11] |
| `save_status`, `commit_save` | S25, `save_status` reads (the `SaveStatus` fields: open, path, committed, in flight, the last commit's step and world time, the last error, dirty / stored chunks, stored groups, unloaded spaces, region files and bytes, live bytes, the terrain modification state's memory; and the chunk store's statistics: unloads, reloads, dropped references, failed groups, hook errors, space unloads, records read and written, commits, failed commits, compactions, the freeze times); `commit_save` changes: `World::commit` (returns `{commit}`, or `{deferred: true, in_flight}` while a commit is in flight; errors without a directory and on a client). `world_status` adds `save: {committed, in_flight}` with a directory | [exists: S25] |
| `list_scenarios(filter?)`, `run_scenario(name, variants?, keep?, load?)` | the game's scenarios; runs one headless in the call (its own worlds with the live world's data store, read-only; the variants Plain (default), Repeat, SaveLoad, and from S16b HostClient, HostClientDelay, HostClientAsync; per variant passed, failures, steps, seconds, the report of a failure; at the answer deadline the running variant stops: `aborted: stopped: tool time budget`, and no further run of a variant starts; the deadline is checked after each step, so a scenario that does not step blocks the call until it returns, and an end state that comes after the deadline is neither stored nor loaded); `keep` stores the Plain end state as the snapshot `scenario_<name>`; `load` also loads it, paused, after saving the live world as `before_scenario` (kept while the live world comes from these loads); refused inside a step or hook | [exists: S14] |
| `quit`, `app_status`, `set_input(axes?, held?, pressed?, steps?)` | the app: ends the loop after the frame; reads headless, rendering, size, frames, fps, steps, the local player and the input bindings (S19c: and the debug UI's tab `ui_tab`); drives the local player through the input map like a player (a virtual device for n world steps; a paused world keeps it until steps run); S21: `app_status.space_loading` (`null` or `{space, name, progress, frames}`, §12.4); S36: `app_status.lighting` (`{time_of_day, ev100, tone_map, debug_view}`, null without a device); S19d: `app_status.profile` (`{frozen, armed}`) | [exists: S13] |
| `get_lighting(sections?)` | S36: reads the lighting of the view camera's space: `time` (hours, day, rate; null without `WorldTime`), `weather`, `sun` / `moon` (direction, azimuth / elevation, illuminance at the top and on the ground, phase), `shadow_light`, `tone_map` (with `identity` a note that clay ignores time and weather), `exposure` (mode, source, ev100, curve_ev100, compensation, multiplier, effective: now, as the next frame uses them; frame_ev100, frame_effective: the last rendered frame's; pre_exposure; without an environment only the unit-less multiplier), `ambient`, `environment` (S36a1c: the environment map's validity, last capture frame, captures, progress, the LUT recomputations, the cloud layer's state and mean coverage), `clouds`, `settings` and `parameters` (the `set_lighting` keys), `debug`, `gpu`, `memory` (S36a1b), `cascades` (S36a2: per cascade split, box, texel, interval, last update, instances, triangles, terrain nodes; the shadow light, frozen, memory) and `horizon` (S36a2: the front map's anchor, extent, texel, reference, direction, the progress and blend, the recomputes), `lights` (S36b: submitted, candidates, visible, over budget, shadowed, without tiles), `clusters` (S36b: the grid, max, mean, overflowed clusters, dropped lights) and `atlas` (S36b: tiles used / total, static and dynamic renders, clears, hits, queue, lights with and without tiles); `sections` filters the top-level keys; answered at once; an error without a device | [exists: S36a1a, S36a2, S36b] |
| `set_time_of_day(hours?, day?, rate?)`, `set_weather(space?, cloudiness?, rain?, fog_density?, snow_cover?, wind?, cloud_offset?, wave_amplitude?, wave_steepness?)` | S36: the validated writes of `WorldTime` / a space's `Weather` (`setWorldTime` / `setWeather`; the error names the argument and its range; unknown arguments are errors); return `values` and `previous`; an error without `WorldTime` / `Weather`; with `--coop` they write the hidden host, a pure client is refused | [exists: S36a1a] |
| `set_lighting(...)` | S36: the settings, not world state: `tone_map`, `exposure_mode`, `ev100`, `exposure_compensation`, `ambient_scale`, `min_ambient`, `sun_override`, `cloud_altitude`, `cloud_radius`, `cloud_shadow_fade`, `cloud_seed`, `star_intensity`, `ground_albedo`, `rayleigh_scale`, `mie_scale`, `ozone_scale`, `fog_falloff` (S36a1c review) and every `LightingParameters` field by its snake_case name (S36a2: the cascades' and the horizon map's; `cascade_interval[0]` must be 1; S36b: `local_lights`, `clustered_lights`, `max_lights`, `cluster_x`, `cluster_y`, `cluster_z`, `cluster_near` < `cluster_far`, `max_lights_per_cluster`, `atlas_resolution`, `atlas_tile` (divides `atlas_resolution`), `faces_per_frame` (<= 11), `atlas_depth_bias`, `atlas_normal_offset`); validated as a whole and applied all or nothing from the next frame (the error names every invalid key; more than 1 GiB of lighting memory is refused); returns `values`, `previous` (an undo payload) and `memory_bytes` | [exists: S36a1a, S36a2, S36b] |
| `set_lighting_debug(view?, overlays?, freeze_cascades?, highlight_light?, mapping?)`, `screenshot(..., lighting_view?, overlays?)` | S36: the scene debug view (`LightingDebugView`: data views write raw values, a debug frame latches the identity tone map without a pipeline change and keeps the pre-exposure history; S36b `local_lights_only`, `cluster_lights`, `atlas_shadow`), the overlays (`DebugLines`; S36b `light_volumes`, `cluster_grid`, `atlas_owners`), the highlighted light (S36b) and the tab's preview mapping; the screenshot's one-frame override | [exists: S36a1b, S36b] |
| `capture_lighting(image, mip?, range?, log?, color_map?, full?, max_width?, format?, stats_only?)` | S36: a data image (the preview conversion of `LightingDebug`, the same as the Lighting tab's) plus a JSON block with the mapping and the source values' min, max, mean and 16-bin histogram; `stats_only` the block alone (the only path to GPU image statistics); images `luminance`, `brdf_lut` (S36a1b), `transmittance_lut`, `multi_scattering_lut`, `sky_view_lut`, `environment` (`mip`: a value of the request, the Lighting tab's mip unchanged; reported in the block), `irradiance`, `cloud_coverage`, `cloud_shadow` (S36a1c), `cascade` (S36a2: `cascade` one layer, else all side by side, each with its own range; the boxes and texel sizes in the block), `horizon` (S36a2: `channel` r or g; the anchor, extent and direction in the block), `clusters` (S36b: the lights per cluster, a `slice` or the maximum), `atlas` (S36b: a `layer`, the tiles' owners in the block), `atlas_tile` (S36b: `light`, `face`, `layer`); `full: true` completes the environment map (and the horizon map) first; deferred with the screenshot's deadline | [exists: S36a1b, S36a1c, S36a2, S36b] |
| `probe_lighting(pixel? \| position?)` | S36: a sequence of 11 frames (normal, the albedo, normal and material views, the direct, ambient and specular radiance raw, the cloud shadow, S36a2 the cascades (factor, index) and the horizon map (factor, R and G above the receiver), S36b the atlas shadow (the darkest factor of the shadowed local lights that reach the pixel)) with 1 x 1 readbacks of the resolved pixel; the camera and the environment are held; answers the material, the radiance parts, the shadow factors, the luminance and its EV100, `frames` and `consistent`; S36b the pixel's cluster and its lights with each light's reflected radiance (the CPU reference) | [exists: S36a1b; the cloud frame S36a1c; the shadow frames S36a2; the local lights S36b] |
| `list_lights(near?, shadowed?, visible?, limit?, after?)` | S36b: the scene's local lights by handle (entity lights with their entity, scene lights of lists): kind, position, direction, colour, lumen, range, cone angles, priority, shadowed, visible this frame, distance, importance, clusters touched, atlas tiles and the frame of their last render, ready; filters `near: {position, radius}`, `shadowed`, `visible`; paged (`limit` <= 1000, `after`, `next`); entity lights are edited with `set_component` | [exists: S36b] |
| `set_ui_tab(tab?, sections?, entity?)` | the debug UI (§17.1): selects a tab by name (`game`, `performance`, `engine`, `console`, `lighting`, `entities`, a game tab) as its key does, or only reads; returns the tab, the tabs with their keys and whether the UI is visible; an error when the UI is off. S36b: `sections {key: open}`. S19d: `entity` (`{index, generation}` or `"i:g"`) selects the Entities tab and the entity in the inspector (to show it to the user before `screenshot(gui: true)`; a dead entity is an error; the answer adds `entity`) | [exists: S19c; entity: S19d] |
| `freeze_profile(freeze?, on_spike?, spike_ms?, spike_factor?, include_tool_frames?)` | the Performance tab's freeze (§17.1): `freeze: true` freezes the tab's numbers now, `false` makes them live (and disarms); `on_spike` arms or disarms the freeze on a spike; `spike_ms` a fixed threshold (0 = automatic: max(factor x median, median + 2 ms) of the last 3 s, [0, 10000]), `spike_factor` (1.2..10), `include_tool_frames` (default false: a frame whose poll ran a tool longer than the threshold is no spike). Without arguments it reads. Returns `frozen`, `reason` (`manual` / `spike`), `armed`, `waiting`, the settings, `threshold_ms` and, after a spike, `spike` (the interval, work, the frame scopes of its loop, the steps it ran with their scopes, its GPU sections, the MCP calls started in its poll, the log lines written during it). Changes only the UI's view: the profiles, `get_profile` and `measure_performance` stay live; without a device nothing triggers. `app_status.profile`: `{frozen, armed}` | [exists: S19d] |

S16: on a client the world API is read-only for replicated entities except the owner-authoritative components of the
entities the client owns (and its peer-local `Never` components): edits, adds, removes and destroys of them are
errors, as are spawning a class, `save_snapshot`, `load_snapshot` and `queue_action` for a player it does not own; on
the host, edits of a spawned client-owned entity's owner-authoritative components are errors naming the owner;
`NetOwner` is read-only (set by `setOwner`).

S16b, the app with `--coop` (§8.3): the world tools are bound to the client world (read-only for replicated entities, as
above); the operations on both worlds go through `WorldApi::setCoop` (`CoopHooks {host, stepAll}`, set by the app):
`pause`, `resume`, `time_scale` act on both worlds, `step` and `measure_performance(steps)` while paused step through
`stepAll`, `reload_data` reloads the shared store and reconfigures through a host save and load (the client resyncs);
the snapshot tools (`save_snapshot`, `load_snapshot`, `list_snapshots`, `delete_snapshot`, `diff_snapshot`,
`export_snapshot`, `import_snapshot`) are refused; `world_status`, `get_profile` and `measure_performance` add a `host`
block (the host's status or step profile: the client runs no vehicle, lap or behaviour systems); `set_input` drives the
client's player and counts client steps. `run_scenario` runs in its own worlds with the host's data store and the
host's "not inside a step or a hook" check, accepts the variants `HostClient`, `HostClientDelay`, `HostClientAsync`
(also without `--coop`; refused for local-only scenarios) and refuses `keep` and `load` in co-op.

S10 implementation: the operations are `WorldApi` calls (`engine/api/WorldApi.h`: JSON arguments and results by
names, errors instead of asserts, only between steps, edits logged under `api`; S12's scenarios (`ScenarioWorld::api`) and an editor
can use the same API); `registerWorldTools(server, world, {allowEdits})` (`engine/tools/WorldTools.h`) registers one tool
per operation plus `measure_performance` and returns the shared API (the caller keeps it while the tools are used;
`allowEdits = false` registers only the reading tools for observing agents). Components and events are read and
written through `visit` (`engine/ecs/VisitJson.h`: 64-bit integers beyond 2^53 as strings, non-finite doubles as
`"nan"`/`"inf"`, enums by name, quaternions `[w, x, y, z]`). Unknown argument names are errors (the schemas set
`additionalProperties: false`); integers must be integers in range (no strings). Results are compact JSON with exact
numbers (integers in full, other numbers in the shortest form that reads back to the same double; profile times
rounded to 1 ns, with a `top` list of the slowest systems). The API detaches when its world is destroyed. An exception from a game hook during an operation becomes an error result
(an `apply` batch reports the operations before it). `McpServer::addPollListener` lets a deferred tool check its
deadline in every poll (`measure_performance` answers although the world stops stepping, and fails on a profile reset). Entities in JSON are `{"index": i, "generation": g}` (the
tools also accept `"i:g"`); errors are tool results with `isError: true` and a message. Tool tests use the `Poller`
(`tests/mcp_test_helper.h`, S10). Tools that need rendered frames (`screenshot`, the frame part of
`measure_performance`) register a frame callback and respond later; they do not render inside the handler.

## 17. Verification

### 17.1 Logging and profiling [exists: S06; SAIGA_LOG_E: S07; profiler: S10]

`SAIGA_LOG(category, format, ...)` (printf style, S06) and `SAIGA_LOG_E(category, entity, format, ...)` (S07) into a
ring buffer (MCP `logs`) and stdout; `SAIGA_ASSERT` messages name the entity and component. The ring
(`engine/core/LogRing.h`, process-wide `engineLog()`, default 4096 lines) numbers its lines 1, 2, ... and returns the
lines after a sequence number (`since(seq)`, for `logs(since)` and scenario failure output); `setLogEcho(false)` turns
the stdout echo off (tests, benchmarks).

Profiler (`engine/core/Profiler.h`, S10; `world.profiler()`): scopes in a tree by path (`step`, `step/phase:<name>`,
`step/phase:<name>/system:<name>`, `step/phase:<name>/commands`) and counters (`entities`, `game_objects`,
`objects_updated`, `commands_applied`, `structural_records`, `grid_items`), one sample per step, each with a ring of the
last 600 samples; `report(n)` gives count, avg, min, p50, p95, max (ms) and the share of the parent per scope (the MCP
tools `get_profile` and `measure_performance`). Wall-clock time (steady clock) only for these numbers, never for the
simulation (R-DET-1); `WorldSetup::profiling = false` makes no clock calls; an aborted step's sample is discarded. From
S13 the app keeps two more profilers that `get_profile` and `measure_performance` report under `frame` (one sample per
frame loop: `frame`, `frame/poll`, `frame/advance`, `frame/render`; counters `fps`, `steps_per_frame`,
`dropped_steps`) and `gpu` (one sample per completed GPU frame: `gpu`, its sections `gpu/transfer`, `gpu/scene`,
`gpu/resolve`, `gpu/post`, `gpu/imgui` (S17; S13: `transfer`, `main`, `imgui`), the game's passes under
`gpu/scene/game/<pass>` (drawn in the scene pass; S13/S14: `gpu/game/<pass>`; removed in S19b)); S19b adds the step
scope `step/phase:extract/extract` (the extract after the interpolation, §10.3). The frame profile separates work from
waiting: `frame/render/wait` is the time the render blocked for the frame slot, the swap chain image and the present
(`VulkanRenderer::lastWaitMs`, its parts `lastSlotWaitMs`, `lastAcquireWaitMs`, `lastPresentWaitMs`), `work` is `frame`
without it (the CPU's busy time).

The debug UI (`DebugUi`, `engine/app/`, S19c) replaces the loose ImGui windows: a one-line bar at the top with the tabs
F1 Game, F2 Performance, F3 Engine, F4 Console, F5 Lighting, F6 Entities (S36: F5; S19d: F6; engine tabs F1-F6, game
tabs on F7-F10, `DebugUi::addTab`) and a performance summary on the
right (fps, CPU and GPU busy, the step time, warnings for stutter, dropped steps, a long MCP call, PAUSED). The tabs are
tabs, not toggles: a key selects its tab. F1 shows the game alone (the game's own GUI, `GameRenderHooks::gui`, is drawn
in every tab); F2-F4 share one panel docked at the right edge (not movable, the width can be dragged), never floating
windows, in one look (`DebugUiStyle`: a color per quantity, section headers, property tables). Each tab shows what
matters at a glance and keeps the details in sections that start collapsed (every run starts from these defaults: since
S36 the state is not kept between runs; S19c kept it in `debug_ui.json`). Games add sections (`DebugUi::addSection`; the world prototype's settings and statistics) and
change the world from GUI buttons through `EngineApp::queueBetweenSteps` (run after the next `poll`, never while a frame
is recorded). `EngineAppSetup::debugUi = false` turns it off. The Pause key pauses and resumes the world.

The **Lighting tab** (F5, `LightingTab`, S36; `SAIGA_DEBUG_TAB=5` opens it at start, `set_ui_tab lighting`): Time and
weather (the time-of-day slider, day, rate buttons x0, x1, x60, x600, the weather sliders of the view camera's space;
written between steps through `setWorldTime` / `setWeather`, so they replicate and appear as `api` lines; with `--coop`
on the hidden host, read-only on a pure client; without `WorldTime` a line naming `EnvironmentSetup::enabled`), Sun and
moon (elevation, azimuth, illuminance at the top and on the ground, colour swatches, the shadow light, the moon phase,
"override sun") and Exposure (mode, the fixed EV100, the frame's EV100 and the curve's, the compensation, the effective exposure and the
pre-exposure) [exists: S36a1a]; the toolbar (tone map, debug view, overlays, force full updates, copy JSON), Ambient (the
SH, the albedo colours, the environment cube with its capture progress), Sky and clouds (the transmittance and sky-view
LUTs, the cloud coverage and cloud shadow previews, the cloud and atmosphere settings), GPU and memory, the debug views
and previews (`ImGuiVulkanRenderer::addTexture`, ImGui images per draw command) [exists: S36a1a-S36a1c]; Cascades (the
parameters, a row per cascade with its split, texel, interval, last update, instances, triangles and terrain nodes, the
cascades' depth side by side with a click to enlarge one, a warning above 2 ms) and Far terrain shadows (the horizon
map's R / G preview, progress, blend, direction, anchor, rows per frame, "recompute now"), the toolbar's "freeze
cascades", the `ShadowCascades` / `HorizonShadow` views and the `cascade_colors`, `cascade_bounds`,
`camera_frustum_splits`, `horizon_anchor` overlays [exists: S36a2]; Local lights (the counts, max lights, the
cluster grid and its occupancy, the cluster heat map view, the `cluster_grid` overlay and the Clusters preview of a
slice or the maximum, the atlas's parameters and cache statistics with its preview of a layer and the tiles' owners (a
click selects a tile's light), the selected light's tile, a warning for shadowed lights with a range above 100 m, the
sortable light table: a row selects and highlights a light in the `light_volumes` overlay, "move camera to light", an
entity light's `LightSource` fields written through `set_component`) [exists: S36b]. `set_ui_tab(sections)` opens and
closes sections (S36b).

The Performance tab shows the frame statistics (`FrameStatistics` in `engine/app/`) over a selectable window (3, 10 or
30 s, refreshed every 0.5 s; the first second after the start and frames that were not presented are left out): first
what limits the frame rate as a short tag (VSYNC-BOUND, GPU-BOUND, CPU-BOUND, WAIT-BOUND, STUTTER: refreshes missed while
the CPU and the GPU are mostly idle; the sentence in the tooltip), fps, 1% low (the mean of the slowest 1%, from 100
frames on), the longest frame and the missed refreshes (vsync) or long frames (> 1.5 x the median and the median + 1 ms)
per second, CPU and GPU busy against the refresh (vsync) or the frame, and a graph of the window's frames (per pixel
column the longest interval; below it the busy times on their own scale; scales and legend in the gutter). Collapsed:
the frame timings (shown frame, frame interval, CPU busy, CPU wait, GPU busy: mean, median, p99, max), the world step
(the systems sorted by their mean time, the counters), the GPU sections (unless a game section breaks the GPU down) and
the game's sections. With vsync the refresh period is measured (the median of the frames that made a refresh; the
window system may report another monitor's rate) and the shown frames are the intervals on the refresh grid (a late
frame and the catch-up frame after it, absorbed by the swap chain queue, miss no refresh); uneven pacing (alternating
intervals) is named as such. S20: a frame's terrain stream time (`completeView` at a complete point or in the
benchmark mode, §12.2) is neither CPU work nor part of the frame interval in these statistics (the time base still
advances) and pauses the simulation clock (§8.1); the Engine tab's Terrain section shows it with the streaming state
(levels, masks, requests, CPU and GPU memory). The Engine tab: pause, step, time scale, the tone map and exposure, the camera and input;
the world prototype's settings ("World"). The Console tab shows the engine log (time, category, filters, search) and a
command line whose commands are the MCP tools, run through `McpServer::callLocal` (`tool`, `tool {json}`,
`tool key=value ...`; `help`, `tools`, `clear`; Tab completes tool names; S19d: argument names (leaving out the given
ones), the schema's enum values, `true`/`false` and the world's names from the app's value completer (components,
classes, events, data types and entries, the selected entity, the players, scenarios, snapshots; also an array element),
nothing inside a JSON object; a dimmed hint line above the command line shows the tool's signature and the argument
under the cursor; `help tool` lists the enum values). Every MCP tool call, an agent's or the
console's, is logged by `McpCallLog` (the server's call observer, delivered in `poll`) as a line of the category `mcp`
(`tool -> ok|error <ms> ms: <answer>  args <arguments>`; a call running longer than 0.5 s gets a line; the polling tools
`logs`, `app_status`, `world_status`, `get_profile` at most once per 2 s with the count of the calls in between); `mcp`
lines are not echoed to stdout (`SAIGA_MCP_ECHO=1`) and `logs` returns them only for `category: "mcp"`. The log lines
carry their time since the start. The world prototype's statistics (`WorldStatistics`) are a section of the
Performance tab (its GPU passes and CPU parts as means of 2 s). The benchmark (`WorldBenchmark::summaryText`) prints a readable summary
(fps, 1% low, max frame, long frames, pacing, the CPU wait's parts, a table, what limits the frame rate, the GPU passes
and the change against the GPU's baseline); the JSON adds `frame_interval_ms` and `frame_work_ms` (mean, median, p95,
p99, max), `fps` (mean, low_1pct), `long_frames`, `pacing_p99_ms`, `alternating` and `wait_ms`.

S19d, the debug UI tools (`docs/stages/S19d_debug_ui_tools.plan.md`):

- **The Entities tab** (F6, `EntityInspector`, `engine/app/`; `set_ui_tab entities`, `SAIGA_DEBUG_TAB=6`): the
  inspector reads and writes only through the tools' `WorldApi` (the client world with `--coop`, whose write rules it
  shows as the API's errors, R-NET-2). The filter row (class, components, space, "near camera" with a radius: `near` of
  the view camera, by the last step's spatial grid; "go to" `i` or `i:g`: a bare index is `list_entities {after: i-1,
  limit: 1}`), the list on the left (40 % of the panel; entity, class, the distance or the position, the component
  count; 12 rows scrolled; 50 a page with a stack of the earlier `after` values; refreshed every 0.5 s while shown, after
  a filter change and a load, not periodically above 10^5 entities) and the tree of the selection on the right
  (`inspect` every 0.1 s: the header with class, flags, space, position and `held`, the hierarchy as links, one node per
  component, Transform open, the fields in a property table). The leaf widgets follow the field types of
  `describe_world` (`structs`: the nested structs' fields): check box, integer input checked by its width, drags for
  doubles and vectors, yaw / pitch / roll for quaternions, text, enum combos, entity links with an `i:g` input,
  read-only `PersistentId` and matrices, tree nodes for vectors, arrays and nested structs. An edit goes out when the
  widget is released or committed (one `api` line and one undo entry per edit): between steps the field is read again
  and only the edited leaf replaced (`set_component` merges top-level keys; a moving entity's other parts are not
  written back stale). Read-only with the API's reason in a tooltip: `Persistent`, `NetOwner`, `Behaviour` except its
  tick flags, a child's `Transform` ("edit LocalTransform"), `Transform.space`, everything without edits; a rendered
  entity's scale is one uniform drag. Errors show in red under the component; undo (50 entries) sends the edited key's
  previous value back, entries of dead entities are dropped, the stack is cleared by a load. The toolbar: look at
  (`set_camera` 3 m behind and 2 m above with `hold: false`, as a console call; also a double click on a list row; the
  free camera stays under the user's control; a game that drives the camera itself takes the hold instead), copy JSON, copy id, highlight (an axis cross at the
  interpolated pose in `RenderScene::debugLines()`, sized by the distance, only in the view space), undo, destroy (with a
  confirmation). A destroyed or unloaded selection stays greyed with "destroyed in step N" or "unloaded in step N"
  (one `changes_since` query from the last good answer); a load clears the selection. The list (columns: entity, name,
  position or distance, component count; the name is the class, else the `RenderInstance` mesh, else the specific
  components) stands above the tree; the tab's default panel width is 34 em.
- **The camera tools** (the Engine tab's "Camera and input"; `CameraCommand.h`): "copy camera" puts the view as a
  console line `set_camera space=0 position=[x,y,z] yaw_deg=a pitch_deg=b` (mm, 0.01 deg) on the clipboard, "copy JSON"
  its arguments, "paste camera" runs a pasted line or JSON (`parseCameraCommand`) through `callLocal` (logged, takes the
  hold), "release" while held; position and yaw / pitch are inputs that send `set_camera`; the field of view stays a
  game setting. `set_camera` has no roll: a rolled view restores its position and forward direction.
- **Profile freeze** (the Performance tab's toolbar: "freeze" / "live", "freeze on spike", the threshold; the tool
  `freeze_profile`): a frozen view is a snapshot (`FrameStatistics` copied once, the shown statistics, the step report,
  the GPU sections, the `get_profile` answer); the profiles and the statistics keep recording, so `get_profile` and
  `measure_performance` stay live. The bar shows `FROZEN` (a click makes it live); the window combo is disabled while
  frozen; game sections keep drawing live values (`EngineApp::profileFrozen()`). Freeze on spike (`ProfileFreeze`):
  armed, a counted frame longer than the threshold (fixed, or max(factor x median, median + 2 ms) of the last 3 s,
  cached for 0.25 s, from 30 frames in the window; a frame whose poll ran a longer tool is no spike unless
  `include_tool_frames`) is recorded with its report, built in the next frame while the rings hold its samples (frame
  scopes of its loop, the steps it ran per system, the MCP calls started in its poll, the log lines written during it;
  its GPU sections when its `gpuLog` entry arrives). The view freezes 0.5 s later, with the GPU part or after 30 frames;
  one `app` line names the interval and the top-level scopes; a spike freezes once and disarms. The graph marks the
  spike's frame, the section "Spike frame" shows the report.

### 17.2 Scenario tests [exists: S12; terrain, streaming, render sink and clients with their stages]

S21: the engine scenarios `uses_a_space_link` (the §22 acceptance: the interact chain to the cellar and back, the move
exactly 2 steps after the interact step) and `objects_change_space` run on their own `spacesScenarioSetup()`
(registered by `registerSpacesScenarios`; each test case carries its setup and its registration) in all six variants;
the end comparison of the host + client variants covers `Transform::space`. `ScenarioWorld::networkConfig()` gives the
variant's delay for latency bounds.

```cpp
// tests/test_engine_scenarios.cpp (Wanderer: a test-only game object of this file)
void registerEngineScenarios(ScenarioList& s)
{
    s.add("wanderer_flees_when_damaged", [](ScenarioWorld& w)
    {
        auto wanderer = w.spawn<Wanderer>({0, 0, 0});
        auto player   = w.spawnPlayer({5, 0, 0});
        w.stepSeconds(1.0);
        w.damage(wanderer, 10.0, player);                 // emits DamageEvent: the real path
        w.check(w.stepUntil([&] { return w.distance(wanderer, player) > 20.0; }, 600), "flees from the attacker");
    });
}
```

- `ScenarioWorld(const WorldSetup&, const ScenarioOptions& = {})` [exists: S12]: headless, reproducible (§8.6: the
  setup's seed and worker thread count, profiling off, synchronous chunk loading from S24), flat terrain (seeded
  terrain from S20), its own `RecordingRenderSink` per world (S19b: the host, each client, the save/load replacement
  (set before its load), repeat runs; the consumer is removed on teardown, so the extract runs in every scenario; the
  host + client variant fails when the render name tables differ; `ScenarioWorld::renderSink(peer)`); every object
  ticks every step (`World::setTickEveryStep`) unless
  `w.enableDistanceTicking()`; helpers `step(n)`, `stepSeconds`, `stepUntil(pred, maxSteps)`, `spawn<T>`,
  `spawnPlayer(position, std::optional<uint8_t> peer)` (entity with `Transform`, `Player{peer, characterId 1, 2, ...}`,
  `PlayerInput`, `CharacterIntent`; `Player.peer` is `peer.value_or(0)` in the single-world variants and
  `peer.value_or(1)` in the host + client variants, which also call `setOwner(player, peer)`; peer 0 is the host's own
  player) and `spawnPlayer<T>(position, peer, initial...)` (a game object player without `CharacterIntent`),
  `move(player, direction)` (sets `PlayerInput.move`, length <= 1, on the owner), `input(player, action, aim)` (queues
  a `PlayerAction` on the owner: a message from a client), `edit(entity, fn(World&, Entity))` (fn on the owner's world
  with the owner's handle: how a scenario writes owner-authoritative state); `spawnPlayer` does not step: `move`,
  `input` and `edit` for a client entity that has not arrived are queued and applied on arrival (S16); `client(i)` gives
  a client's world and `onClient(i, entity)` translates a host handle through its `NetId`; `networked()`,
  `defaultPeer()` (S16b: the peer `spawnPlayer` uses without one, 1 in the host + client variants, else 0; scenarios
  that spawn players their own way, e.g. the tech demos' `spawnDriven`, pass it on),
  `damage(target, amount, source)` (a `DamageEvent`), `check(cond, msg)` (collects failures with the step; works under
  gtest and MCP), `dumpJson(entity)`, `trace<T>(entity)`, `distance`, `count<T>()`, `api()` and `call(op, args)` (the
  world API, so a scenario can act exactly like an agent; it follows the save/load swap through `WorldApi::rebind`),
  S22: `editTerrain(brush, space = 0)` (the host's `World::editTerrain` between steps, logged for the failure report),
  `terrainHeight(x, z, client = {}, space = 0)` and `terrainSample(i, k, client, space)` (the host's, or a client's in
  the host + client variants).
  `world()` returns the current `World`: the save/load variant replaces it, so scenario code calls `world()` each time
  and never keeps the reference across a step helper (entity handles stay valid; replaced worlds live until the
  scenario ends). Steps are observed by step listeners (a counter first, so listeners see `steps()` with the current
  step, and the observer of hashes, traces and limits last, after the scenario's own listeners), so `world().step()`,
  `advance()` and the API's `step` count too; `ScenarioOptions::maxSteps` (default 36000) ends a scenario that runs longer, by any of these paths (through
  the step helpers and `call`, which throw the abort; a direct `api().call("step", ...)` returns it as an error, and a
  loop that ignores errors does not end: use `call`). `ScenarioOptions::deadline` (S14, `run_scenario`'s tool budget)
  aborts a run at a wall-clock time without touching the world, so it never changes a run that finishes;
  `ScenarioResult::finalSave` / `finalStep` / `finalHash` keep the Plain run's end state (empty after an abort or an
  exception); `WorldSetup::sharedDataReadOnly` makes a world that shares another's data store refuse `reloadData`.
  The save/load variant swaps the world at the first step helper
  or `call` at or after half of the plain run's steps (after the call); a scenario in which no step runs on the
  replacement (steps after the middle only through `world()` or `api()`, or one `call` that runs all of them) fails the
  variant, as `saveLoad` called during a step or from a step listener does. A scenario adds its own step listeners with `ScenarioWorld::addStepListener` (they move to the replacement world; a listener
  added to `world()` directly fails the save/load variant), and never steps inside a step listener (a failure: the
  world's listener dispatch is not re-entrant: `World::step`/`advance` and the world API's edits are refused inside a
  step listener in every build).
- `ScenarioWorld` overrides the radii of every `SpaceTemplate` with small defaults (`fullRadius = simulationRadius =
  interestRadius = clientPhysicsRadius = 128`, `prefetchMargin = 0`; `clientPhysicsRadius` [exists: S29b]), which a
  scenario can raise; it requests no visual
  tiles or far content, but builds content render sets around the players on every peer (S23b:
  `ContentCentres::Players` on every world's recording sink; only spaces with slots or static parts). [exists: S23a] `fullRadius` is lowered to at most 128 m (a scenario that needs content farther
  away moves its Player there); the worlds of a setup share one content cache (`WorldSetup::sharedContent`: the runner
  creates one per `runScenarios` call, `ScenarioWorld` one per scenario if the setup has none; "per setup", not per
  process: equal setups may share one explicitly); scenario terrain comes from the setup's generators (flat by default);
  `ScenarioWorld::setup()` gives a scenario the setup its worlds are built from (e.g. for `checkContentHashes`); a client
  whose join is rejected (S26: by the host, or its adoption of the host's generation failed) fails the host + client
  variants.
  [exists: S20] `ScenarioWorld` uses the setup's `spaceTemplates` (flat without a hook): `terrainHeight` and the mover
  follow the terrain as in the game; its `RecordingRenderSink` requests no tiles (only the app's view camera streams,
  §12.2), so a scenario world starts no streaming pool. [exists: S24] `scenarioSetup` also lowers `simulationRadius` to
  at most 128 m (and the lowered `fullRadius`), clamps a non-zero `residencyRadius` to `fullRadius` and sets
  `prefetchMargin = 0`; every world of a scenario (host, clients, the save/load replacement, repeat runs) loads
  synchronously (`setStreamingSynchronous(true)`). With `streamingTestSetup()` (`tests/streaming_test_setup.h`) a
  scenario world's required and requested distance is 128 m, its kept distance 192 m. The streaming scenarios
  (`registerStreamingScenarios`: `streaming_follows_player`, `far_entities_freeze`, `arrival_far_teleport`,
  `edit_far_chunk_then_visit`, `space_link_with_streaming`) run in every variant in
  `tests/test_engine_streaming_scenarios.cpp`.
- A failing scenario prints the failed checks with their steps, the log lines since it started (at most 200),
  `dumpJson` of the involved entities (spawned through the helpers, at most 10) and the traces.
- Runner (`engine/tools/ScenarioRunner.h`, S12): `runScenario(setup, entry, variant, options)` and
  `runScenarios(setup, list, filter, options)` (every variant) return `ScenarioResult {passed, failures, report, steps,
  seconds}`; exceptions from the scenario or a game hook are failures, a `SAIGA_ASSERT` stops the process.
- Files: `engine/tools/ScenarioWorld.h`, `engine/tools/ScenarioList.h`, `engine/tools/ScenarioRunner.h`,
  `engine/sync/RecordingRenderSink.h` (S19).
- The saiga tests test the engine only: engine scenarios use small test-only game objects and systems defined in
  `tests/` (e.g. `Wanderer` of S12) and run in `tests/test_engine_scenarios.cpp` as a value-parameterized gtest over the
  scenario list x variants. Games are samples (`samples/games/<name>/`, §18.1); their scenarios
  (`EngineAppSetup::scenarios`) run with the same runner and variants through `game_<name> --scenarios` (from S13,
  the tech demos' from S13b;
  headless, exit code 0 if at least one scenario ran and all pass, else 1 (a filter that matches nothing prints `no
  scenarios matched`), the failure count is printed) or `run_scenario` (MCP), not in ctest; a stage that changes a game
  runs them locally and reports the result in the pull request.

### 17.3 Multiplayer variant [planned: S16]

Every scenario not registered local-only also runs as host + clients (`ScenarioWorld` supports N clients; the default
variant uses one) over `LoopbackTransport` (S16: no loss, `delaySteps` 0 and 2, and an asynchronous-stepping variant:
the client starts with an offset and runs a seeded 0, 1 or 2 steps per host step; from S32 additionally with loss):
checks run on the host. After the scenario host and clients run network-only steps (`stepNetworkOnly`, phases 1 and 8;
owners send their final owner-authoritative state in phase 8) until each client has applied a snapshot sent after the
scenario ended and the host has received the owners' final state (bounded by 600 steps; without loss at most `2 *
(delaySteps + maxReorderSteps) + 3` steps, asserted; during these final steps the asynchronous variant steps host and
client 1:1), then compares the host-authoritative components on the client with the host, and the `OwnerAuthoritative`
components on the host with the last state received from the owner (`stepNetworkOnly` writes received poses without
extrapolation), for the scenario's entities, within the quantization tolerances.

S16 implementation (`engine/tools/ScenarioWorld.*`, `ScenarioRunner.*`): the variants `HostClient` (delay 0),
`HostClientDelay` (delay 2) and `HostClientAsync` run when `ScenarioOptions::networkVariants` is set (the engine
scenarios; `EngineMain` fills it from `EngineAppSetup::networkVariants`, on for the tech demos from S16b) and the
scenario is not local-only; `ScenarioOptions::clients` (default 1). The clients are stepped from the host's step
observer before the hash and the traces, so `world().step(n)`, `advance` and the API's `step` drive them; `steps()`
and `maxSteps` count host steps; asynchronous: each client starts 3 steps late and runs a seeded 0, 1 or 2 steps per
host step, the choice restricted so that `clientSteps - (hostSteps - 3)` stays in [-2, 2]. The end runs
`stepNetworkOnly` on all worlds 1:1 until the host received each owner's next owner state and every client applied a
snapshot sent after that (more than `2 * delaySteps + 3` steps is a failure; bounded by 600), then compares: for every
replicated entity and component (not the derived `Transform` of a child; `Parent` through NetIds) the authority's value
(the owner for owner-authoritative components of client-owned entities, else the host) equals every other peer's copy
within 2 `Quantize` steps, exact otherwise, `Entity` fields through NetIds; a difference names peer, NetId, component
and field. The write detector: the receivers (a client's snapshot apply, the host's `ownerPoseSystem`) keep a hash of
what they last wrote per (entity, component) and every other legitimate writer (spawn, `ComponentChange`,
`Hierarchy`, `OwnerCommand`, `ownerTeleport`) refreshes it; a mismatch before the next write fails the scenario
(R-NET-2), naming the peer, the entity and the component. The save/load variant stays host-only.

S26 (replacing S22's and S23b's union rule): `ScenarioWorld`'s constructor joins the clients first (network-only steps
of host and clients, no host step: its step count and hash are unchanged, until every client is `Joined` and, in a
world without streaming, its spaces are indexed and the initial snapshots applied; a client that is not joined within
`4 * delaySteps + 8` pumps or is rejected fails the variant with its `joinRejection()`). The end condition also waits
until no client has a `Pending` chunk or a queued part (every space indexed without streaming), the host has no
queued snapshot and every `Synced` chunk's sequence equals the host's (within the same bound). The comparison: per
client over its `Synced` chunks (a world without streaming: every chunk with state on either side) the sequence, the
dense delta of the closed range and the effective record equal the host's (exact; a difference names the peer, the
chunk, the sequence and the first differing sample or the record); a chunk that is not subscribed has no entry and no
record on the client; any `modificationGaps`, `chunkRerequests` or queue overflow on a client fails.
`ScenarioWorld::holdChunk` / `releaseChunk` drive a client's interest without a player (streaming worlds).

### 17.4 Repeat and save/load tests [exists: S08 (hash), S12 (variants)]

- `world.hash()` (FNV-1a 64 over the `visit` bytes) covers all saved components (`Saved::Yes`) of the alive entities in
  index order (with index and generation, `Transform` first, then the components in ID order), the free list (it decides
  future entity indices), the RNG state, the pending events, the step index and (from S22) the terrain modification
  state: when a chunk has a sequence > 0, per such chunk in `ChunkId` order the `ChunkId`, the sequence, the
  deltas-present flag and with deltas the chunk's content hash (FNV-1a 64 of the dense delta, cached; nothing is
  appended without such chunks, but registering `TerrainEditedEvent` changed every hash value against pre-S22 builds);
  from S23a, only when the world writes generation state (a non-legacy generator or chunk records; flat and hook worlds
  hash as before), after S22's block: the seed, per generator in name order its name, pinned and current version, and
  per chunk record in (`SpaceId`, `ChunkId`) order the chunk, its placement version and the stamped flag, and (S23b) the
  tombstone count and per key slot and counter (worlds without records hash as before); S25: only when the chunk store
  has stored groups or unloaded spaces, per chunk with groups in `ChunkId` order the chunk, the group count and each
  group's byte hash (kept when the bytes leave memory: a directory world hashes like a blob world), per unloaded space
  the space and its group's hash; S30: only when the piece store is not empty, the chunk count and per chunk in
  (`SpaceId`, `ChunkId`) order the chunk, the next counter, per placed piece its counter, type, the position and
  rotation bits, owner, light switch and state bytes, the removed stamped counters and the overrides (worlds without
  pieces hash as before). It is a debugging aid and the check of the repeat variant. S25: the save/load
  variant also round-trips the state through a save directory on a `MemorySaveFileSystem` (the old world adopts it,
  a fresh world opens it and must save the blob; `ScenarioOptions::directoryRoundTrip`, off for the games' runners).
- Variants of every scenario [exists: S12]: (0) **plain**: once; (a) **repeat**: the scenario runs twice and the
  per-step hashes, the step count and the final hash must be equal (catches wall-clock time, unordered containers and
  uninitialized memory); on a mismatch the runner runs both again up to the first differing step and prints
  `diffSaves` of the two saves; with `ScenarioOptions::varyThreads` the second run uses another worker thread count
  (1 <-> 3; the engine's own scenarios use it: the engine's `parallelEach` systems must not depend on the thread count,
  games need not, §20); (b) **save/load**: after a plain run that counts the steps, `ScenarioWorld` saves at the first
  step-helper boundary at or after half of them (at the end for scenarios with fewer than 2 steps or that step only
  outside the helpers), loads the save into
  a fresh `World` of the same setup and continues with it; the loaded world's `save()` must equal the saved bytes
  (`diffSaves` explains a mismatch), hook errors of the load fail, and the scenario's checks must still pass (catches
  state outside components, R-STATE-1); with `ScenarioOptions::strictContinuation` the final hash must also equal the
  plain run's (the engine's own scenarios use it; it catches member state that no check looks at). Paused, time scale,
  the advance accumulator, the worker thread count, the shared data store, the tick setting, the listeners of
  `ScenarioWorld::addStepListener` and the world API carry over to the new world. The save/load variant runs single-world only; a host
  reload with connected clients is a session restart (§13.7). A loaded world is not required to continue
  bit-identically (§8.6).

### 17.5 Rendering tests [exists: S18; extended in S19, S20]

Headless Vulkan tests (lavapipe in CI) assert numeric render statistics (instances drawn per LOD, terrain nodes;
`RenderScene::statistics()`; S18: `VulkanSceneContent.*` in `tests/test_vulkan_scene.cpp`, a CPU reference of the
culling rule).
Counts compared across implementations (GPU vs CPU reference, S19 vs prototype) are equal except for instances within
1e-3 relative of a frustum plane or LOD threshold, as determined by the CPU reference. S19a: the prototype's trees
against a CPU reference of the rule over `placeTrees` (`VulkanWorldScene.ForestFollowsSettings`, the goldens' counts).
S20: the terrain against the integer rule (`tests/test_vulkan_terrain.cpp` on `RenderScene` with test tiles: one vertex
per sample at level 0, rendered depth vs the surface, no background pixel at level borders, the camera move at 30 km
through GPU vertex probes, the atlas's uploads, patches and limits; `tests/test_engine_terrain_render.cpp` through the
engine's `TerrainSystem` and `VulkanRenderSink`: the origin offset at 28 672 m, the memory of the 32 km layout, the
goldens). S27a: the far rules (`tests/test_vulkan_far_content.cpp`: per λ and distance the drawn and faded far
instances against the CPU rule, the size compensation by the projected height and an enlarged box at the frustum edge,
the pixel cull, flags 0 bit-identical, the top level to the view distance, cascade casters with the main camera's
distance; `AtlasTest.FarInstancesIgnoreTheCamera` in `tests/test_vulkan_local_lights.cpp`: no far rule in the shadow
atlas's faces); the far sets and selection against CPU evaluations without a device (`tests/test_engine_far_content.cpp`
with `RecordingRenderSink`: far bands equal the filtered full chunks, a tombstoned area at every level, mixed placement
versions, the visible instances installed (H5), no gaps or overlaps along a path; the non-gating
`tests/test_engine_far_benchmark.cpp`, `SAIGA_FAR_BENCHMARK=full` locally). S27c: the impostors
(`tests/test_vulkan_impostors.cpp`: the frame math against its CPU reference, the bake's frames and dilation, the file
and its source hash, the impostor LOD and its statistics, the comparison of a test tree as the mesh, its billboard and
its octahedral impostor from five directions (coverage IoU >= 0.85 octahedral, >= 0.7 billboard, the interior's mean
colour within 0.04), relighting, the reconstructed depth at a ground plane, the capacity, the casters in a far cascade
and an atlas face; `tests/test_engine_far_render.cpp`: the sink's files, the golden `far_forest`).

### 17.6 Golden images [exists]

- `bool compareGolden(const TemplatedImage<ucvec4>& image, const std::string& name, const std::string& deviceName)` in
  `tests/golden_image.h` (header only; `deviceName` from `VkPhysicalDeviceProperties::deviceName` decides the gating);
  PNGs in `data/tests/golden/`.
  - Setup: clay mode (`WorldSettings::shading`; S36: the studio environment, which reproduces S19a's light, so the clay
    goldens do not move with the atmosphere, clouds or exposure), the wind phases 0 (S36: `EnvironmentState::phases`
    empty or no environment; S19a: `setTime(0)`), fixed seed, camera, 512 x 512, captured after 5 frames; small scenes
    (<= 1 km, <= 10^4 instances).
  - Golden mode uses a fixed exposure and forces a full (non-incremental) update of every incremental effect (the
    environment map, the shadow cascades, the horizon map, the shadow atlas) in the captured frame [exists: S36a1c: a
    fixed EV100 (`ExposureMode::Fixed`) and `LightingParameters::forceFullUpdates` (the environment map); S36a2 and
    S36b: the shadow maps].
  - The lighting goldens (S36a1c, `tests/test_engine_lighting_render.cpp`, `LightingGolden.*`): a `World` with the
    environment enabled on a `VulkanRenderSink`, the `mountainRidgeHook` terrain (4 km at 2 m), 200 `PrototypeFoliage`
    trees and three boxes, 512 x 512 with 4 samples, ACES: `lighting_noon` (12:00, EV100 15), `lighting_sunset`
    (17:45, the sun at about 3 degrees, EV100 11.5), `lighting_night` (23:00, the full moon, EV100 -1) and
    `lighting_clouds` (12:00, cloudiness 0.7, from 2500 m above the layer, EV100 15.5); S36a2: with the sun and moon
    shadows (golden mode with the cascades at 1024 and the horizon map at 256 texels: `goldenSceneParameters` of
    `tests/render_scene_test_context.h`, also used by the five clay goldens, which S36a2 regenerated with the studio
    sun's shadows; the tree counts unchanged); S36b: `lighting_local_lights` (22:00, 12 point and 3 spot lights of
    `LightSource` entities around the boxes, 4 shadowed, EV100 0) and `lighting_enclosed_lights` (a dark cellar, an
    enclosed space with its template's ambient and EV100, 6 point lights of an `addLights` list, 2 shadowed, four
    pillars), the shadow atlas at 1024 in tiles of 128.
- S02 goldens (`VulkanWorldGolden.WorldOverview` / `.WorldForest`; until S19: `tests/test_vulkan_world.cpp`,
  `WorldParameters` with `terrain.size = 513` (1 km), 5000 trees, seed 1; since S20 the setup below): `world_overview` (camera 300 m above the ground 100 m from the
  west edge at the center z, looking 45 degrees down along +x, so terrain and trees fill the image) and `world_forest`
  (camera 2 m above max(ground, water) at the edge of a clearing 28 m west and 80 m north of the center, looking along
  +x and slightly down: a close tree with alpha-to-coverage foliage, grass, trunks, the forest at mid distance and the
  sky); the tests also `EXPECT_EQ` the drawn tree instances per LOD and the terrain node count against committed numbers
  (used by S19). The counts gate only on lavapipe like the images (the placement uses std random distributions and float
  comparisons: other standard libraries, compilers or drivers may differ by a few trees).
- Since S17 the S02 goldens are rendered through `RenderScene` (clay mode: identity tone map, hardware average resolve;
  `imgui = false`, 4 samples, one capture per golden, on the fifth frame); they pass unchanged (max 1/255 on lavapipe:
  rounding after instead of before the average). Since S19a by `RenderScene`'s prototype passes (`setPrototypeTerrain`, the trees as instance
  sets of the `PrototypeFoliage` class, `nearPlane` 0.1, fovy 60, `setTime(0)`): they pass unchanged with equal drawn
  counts per LOD and terrain nodes (lavapipe: `world_overview` mean 0.13/255, 0.007% of the pixels > 16/255;
  `world_forest` mean 0.11/255, 0.034%); the counts are also checked against the CPU reference of §17.5.
- Since S20 the S02 goldens are rendered from the engine's terrain (`tests/test_engine_terrain_render.cpp`, regenerated
  in a dedicated commit, A2: the (0,0)-(1,1) diagonal, the integer tiles, skirts): a `World` with the prototype hook at
  base spacing 2 (CI cost) in a 128-chunk space (sea level 6 m), `completeView` and the upload wait before the capture,
  5000 trees placed in the 1 km square `[1024, 2048]^2` (seed 1) through `PrototypeScene`; `world_overview` 300 m above
  the ground 100 m inside the square's west edge at its centre z, looking 45 degrees down along +x; `world_forest` 2 m
  above max(ground, water) at the clearing (1524, 1564) near the square's centre (the point nearest the centre on a
  4 m grid whose nearest tree is >= 15 m away), looking along +x and slightly down. The counts are committed as before
  (and checked against the CPU reference).
- `hdr_tonemap` (S17, `VulkanScene.AcesGolden` in `tests/test_vulkan_scene.cpp`, 256 x 128): ACES, 4 samples, an
  exponential HDR gradient (16 / 4096 .. 16, 12 stops) in the top half and a bright (16) triangle with slanted MSAA
  edges on a dark clear color in the bottom half; it pins the tone map, the sRGB output curve and the weighted resolve.
  Written like the S02 goldens with `--gtest_filter='VulkanScene.AcesGolden'` on `test_vulkan_scene`.
- `scene_flat_box` (S18, `VulkanSceneContent.ImportedMeshGolden` in `tests/test_vulkan_scene.cpp`, 256 x 128): the
  imported `data/tests/scene/flat_box.gltf` (two instances, LOD 0: two merged primitives with baked base color factors)
  through `RenderScene`'s instance path (clay mode, 4 samples): face-duplicated flat normals under the fixed sun.
  Written with `--gtest_filter='VulkanSceneContent.ImportedMeshGolden'` on `test_vulkan_scene`.
- `generated_site` (S23b, E12, `TerrainRenderTest.GeneratedSite` in `tests/test_engine_terrain_render.cpp`, 512 x 512,
  4 samples, the prototype environment): generated content through the real render path. Two worlds of the content
  test setup (`tests/content_test_setup.h`, the overworld's `fullRadius` lowered to 300 m, `ContentCentres::View`, the
  same camera at site 0's base height + 70 m, 90 m south of its origin, looking at it): world A renders through a
  `VulkanRenderSink`, world B records the exact set arrays. The test_tree of chunk (4, 5) nearest to the site origin is
  tombstoned on both. Checks on every device: the drawn instances per tracked test mesh (`trackMeshStatistics`, summed
  over the LODs, the statistics of the rendered frame itself via `takeStatistics`) drop by exactly 1 for the tree's
  mesh and are unchanged for the others (a count delta: absolute counts depend on culling and the neighbour chunks);
  B's set of (4, 5) equals the conversion of the chunk's placement and static parts with the tombstoned index at scale
  0. The image after the tombstone (terrain with the site's patch, the tier-1 test meshes, the pillars, the generator's
  grass) is compared on lavapipe. Written with `--gtest_filter='TerrainRenderTest.GeneratedSite'` on
  `test_engine_terrain_render`.
- `impostor_kinds` (S27c, `ImpostorGolden.Kinds` in `tests/test_vulkan_impostors.cpp`, 384 x 128, 4 samples, golden
  mode, ACES at EV100 14, noon): the test tree as the mesh | its billboard | its octahedral impostor side by side just
  beyond the switch distance (40 m) on a ground plate, with their shadows. `far_forest` (S27c, `FarGolden.Forest` in
  `tests/test_engine_far_render.cpp`, 512 x 512, golden mode with the cascades to 800 m, ACES at EV100 14): the far test
  world (`tests/far_test_setup.h`, v3) from 400 m above its corner, the far nodes (D0 150 m, view distance 2.5 km) as
  octahedral impostors (trees, rocks) and billboards (pillars) with their shadows; the impostors are baked at run time
  (no committed test assets). Written with `--gtest_filter='ImpostorGolden.*'` and `--gtest_filter='FarGolden.*'`.
- Pass: mean absolute difference < 1/255 and at most 0.5% of the pixels differ by more than 16/255. It gates only when
  the device name contains `llvmpipe` (else it prints the metrics). Gray (clay) goldens are stored as 8-bit grayscale
  PNGs.
- On a gating failure (also a missing, unreadable or differently sized golden) `golden_failed/<name>_actual.png` and
  `_diff.png` (only when the golden can be compared) are written to the working directory
  (`build/tests/` under ctest, git-ignored; a passing comparison removes stale ones); CI uploads them (`actions/upload-artifact`, `if: failure()`, artifact
  `golden-failed-<job>`; the actual images are saved like goldens) and prints the metrics of every run from ctest's log (step
  "Golden image metrics"). The committed goldens are rendered by a local lavapipe (Mesa with LLVM 21.1.8); CI's
  lavapipe (Mesa 25.2.8, LLVM 20.1.2) differs slightly and passes within the tolerance (reference margin, run
  43754502053: `world_overview` mean 0.005/255, 0.011% of the pixels > 16/255; `world_forest` mean 0.14/255, 0.19%); a
  Mesa update on the CI runner may need the regeneration from the CI artifact below.
  Goldens are only written on lavapipe, in a dedicated commit: `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json
  SAIGA_UPDATE_GOLDEN=1 ./build/tests/test_engine_terrain_render --gtest_filter='VulkanWorldGolden.*'` (since S20; it writes the PNGs
  instead of comparing and does not check the counts), then the printed `trees per lod` counts are copied into the `ExpectCounts` calls. If CI fails after a Mesa update, the goldens and the committed counts are taken from the failed
  run: the `_actual.png` images of the artifact (it exists only for a run whose comparison failed) and the
  `trees per lod` lines of the step "Golden image metrics", and the Mesa/LLVM versions named here and in AGENTS.md are
  updated (the goldens then come from CI's lavapipe); the exact commands are in AGENTS.md.

### 17.7 Benchmarks [exists: flyover, forest (S03); later benchmarks planned as marked]

- `--benchmark <name>` [exists]: parsed by the engine's command line (`EngineApp`: 1920 x 1080, no vsync, validation,
  GUI, MCP or screenshot; needs a window unless the game sets `EngineAppSetup::headlessBenchmarks` (S27e: then also
  `--headless`, offscreen and unpaced, never `--no-render`)), run by `game_world` with the paths and statistics in
  `src/saiga/vulkan/world/WorldBenchmark.h` (`WorldBenchmark::pose`, `summarize` (median, nearest-rank p95); S19a: its
  own samples, `WorldBenchmark::Sample {frame, intervalMs, workMs, sectionMs}`, fed by `game_world` with
  `RenderScene`'s frame numbers; no engine `Profiler` in `saiga_vulkan`).
  Benchmarks `flyover` (one revolution in 600 frames on a circle of radius 3 km around the world center (the centre of the prototype's
  8 km area, since S36 at the centre of the 32 km space, `kPrototypeAreaCentre`), at the ground
  height below the camera + 300 m, looking at the center) and `forest` (2 m above max(terrain, water level) from center
  minus 300 m to center plus 300 m along x in 600 frames, looking along +x); A4 (S20): `game_world`'s 32 km space at
  1 m (`samples/games/common/PrototypeSpace.h`) with the 200k trees in the 8 km prototype area (until S36 `[0, 8192]^2`;
  since S36 at the space's centre, `kPrototypeAreaOrigin` 12288), the paths over a ground callback
  (`WorldBenchmark(name, ground, gpu)`: max(terrain, sea level)) around the area's centre (`kPrototypeAreaCentre`);
  terrain residency is completed in every frame (`EngineApp::setCompleteViewEachFrame`, E9; a frame that has to stream
  first waits for the GPU, so the GPU cannot run ahead during the stream; that wait stays in the interval as frame
  wait, so a path that streams in most frames, the flyover at 1 m, has a frame interval that is not comparable with a
  run without streaming: compare its GPU sections), its time is excluded from the frame
  interval, CPU busy and the stall count and reported as `terrain_stream_ms` / `wait_ms.terrain_stream` with a
  `terrain` block `{uploads, upload_mb, resident_tiles, cpu_mb, gpu_mb, base_spacing}`; `--base-spacing 2` runs the
  same space at 2 m for comparisons; 1920 x 1080, MSAA 4; 60 warm-up frames excluded; S36a1c: 10:00 frozen (S19a: time 0, `setTime`); `--benchmark` turns validation, vsync,
  ImGui and defragmentation off; the `gpu_ms` keys stay S03's (`WorldBenchmark::gpuKeys`), from S19a computed from
  `RenderScene`'s sections: `trees` = `scene.instances`, `upload + cull` = `transfer` + `cull`, `terrain + water` =
  `depth.terrain` + `scene.terrain`, `grass` = `scene.grass`, `sky` = `scene.sky` (S36a1c: + `scene.clouds` +
  `environment`; `wireframe` dropped); `quality` is `"default"`. S36a1c: `game_world` renders ACES with its
  environment (10:00 frozen, cloudiness 0.3; the JSON's `lighting` block `{time, cloudiness, ev100, tone_map,
  features}`), so the committed baselines of `flyover` and `forest` are ACES numbers from S36a1c on (the clay numbers
  of `--tonemap identity` are reported once in the plan's Results). S36a2: the `gpu_ms` key `shadows` = `shadow` (its
  sub-sections `shadow.cascades`, `shadow.horizon` in `gpu_frame_ms`), the features add `sun_shadows`,
  `horizon_shadows`, `cascade_count`, `cascade_resolution`, `shadow_distance`; the baselines from S36a2 on include the
  shadows (the shadows-off comparison is in the plan's Results). S36b: the features add `local_lights`,
  `clustered_lights`; the day benchmarks spawn no lamps (`--lamps` default 0 for them: their world is the baseline's);
  `--benchmark night` (the flyover path at 22:00 with 400 `game_world` lamps on a ring of 2500 m the path looks across;
  the JSON's `local_lights` block: the lamps, the visible and shadowed lights per frame, the atlas's static and dynamic
  renders per frame and its cache hit rate) is reported in the plan's Results, not committed to `benchmarks.json`.
  Writes `benchmark_<name>.json` `{gpu, quality, build: {type, asserts, archnative}, frames, gpu_frames, width, height,
  cpu_ms: {median, p95}, cpu_work_ms: {median, p95}, gpu_ms: {<pass>: {median, p95}}, stalled_frames}` (plus the
  engine's values below) to the working
  directory and exits; the exit code is non-zero if the benchmark did not finish, a measured frame's CPU sample is
  missing (S19a), the result could not be written, or the rendered size changed or a frame stalled during the measured frames (`stalled_frames`: interval above 4 x the
  median and above 50 ms, e.g. a minimized window or a swap chain recreation; an old result file is deleted at the
  start, a bare `--benchmark` and unknown arguments are errors).
  - `cpu_ms` is the frame interval (one `transfer()` to the next; S19a: one `renderFrame` to the next, measured at the
    game's transfer hook; S19b: at `beforeRender`, right before `renderFrame`): it includes waiting for the GPU and presenting, so it is at least the GPU frame time.
    `cpu_work_ms` is the CPU work of the frame: until S18 the world renderer's `transfer()` and `render()`, from S19a
    `RenderScene::lastRecordingMs()` of each submitted measured frame (the app's `frame/render/recording`; not
    comparable with the S03 value; the baseline note of the next accepted baseline says so).
  - `gpu_frames`: frames with GPU times; `gpu_ms` is null without GPU times (no timestamp support).
  - `width`/`height`: the rendered size, the swap chain extent of the measured frames (`VulkanRenderer::surfaceSize()`;
    a warning is printed if it is not 1920 x 1080; a resize during the warm-up does not count).
  - `build`: the CMake configuration of `saiga_vulkan` (`SAIGA_BUILD_CONFIG` = `$<CONFIG>`, right with multi-config
    generators too; without a build type `release (NDEBUG)` or `debug (no NDEBUG)`), `SAIGA_ASSERTS`, and whether
    `-march=native` was really used (`SAIGA_ARCHNATIVE_ACTIVE`, set by `Saiga_compiler_flags.cmake` where it adds the
    flag); baselines come from the release build of AGENTS.md (asserts and `-march=native` off).
  - `SAIGA_SCREENSHOT` is ignored in benchmark mode (its automatic screenshot would close the window at frame 60).
  - No GUI and no MCP during a benchmark, and the default world (`SAIGA_WORLD_TREES` is ignored). From S13 the result
    also has `step` (the steps of the measured frames) and `recording` (the command recording and submit of the
    measured frames, `frame/render/recording`, without the waits for a frame slot and the image; from S19a equal to
    `cpu_work_ms`: the profile has a 0 for an app loop without a frame), from S17
    `gpu_frame_ms: {gpu, transfer, cull (S18), depth, depth.terrain, scene, scene.terrain, scene.instances, scene.grass,
    scene.sky (S19a), resolve, post, imgui}` (the app's `gpu` profile of the measured frames, matched
    by RenderScene frame number: the whole GPU frame and RenderScene's sections; S13's sections were `transfer`, `main`,
    `imgui`, and its whole frame ended inside the pass, before the MSAA resolve), from S19b `extract` (each
    `{median, p95}`).
- Per-frame values [exists: S19a]: `WorldBenchmark::addSample(Sample)` with `struct Sample { uint64_t frame; double
  intervalMs, workMs; std::map<std::string, double> sectionMs; }` (each part optional): the CPU values of frame N are
  known when frame N + 1 is recorded, its GPU times when it has completed (a few frames later, from the app's
  `gpuFrameSample`); samples are matched by `RenderScene` frame number (until S18: `WorldRenderer::FrameTimes` and
  `frameCallbacks`, removed with the world renderer's query pool).
- The `game_world` benchmarks run on its 32 km space (since S36 at its centre; the prototype fixture).
- **Crossing** [exists: S27e] (`game_flight --benchmark crossing`, also `--headless`; `samples/games/flight/
  FlightCrossing`): a benchmark `Player` (no input, no plane) moves each step from (1024, 16384) to (31744, 16384) at
  200 m/s (60 warm-up frames, then 9216 measured frames of one 60 Hz step each, `EngineApp::setFixedFrameTime`), 300 m
  above the highest ground (terrain or sea) within +-150 m along the path; the view camera on it looks along +x, 10
  degrees down; noon, frozen; streaming and far content as in the game (no per-frame `completeView`: the first frame is
  the complete point; the player's residency is completed before the first step). The far disk cache is a fresh
  temporary directory (the **cold** run, removed after it) unless `--far-cache <dir>` is given (`far.cache`: `warm` for
  a directory with content). Writes `benchmark_crossing.json`: `gpu`, `build`, `headless`, `width`, `height`, `frames`,
  the frame interval `cpu_ms {mean, median, p95, p99, max}`, `p99`, `max_ms`, `frames_over_33ms`, `cpu_work_ms`,
  `gpu_frame_ms` (the whole GPU frame and RenderScene's sections), `streaming_stalls` (steps with the player on a chunk
  that is not ready, over the whole run) with a `streaming` block, `far {cache, nodes_per_level, resident_instances,
  drawn_impostors, far_instances, band_ms, node_builds, memory_hits, disk_hits, cache_hits, cache_misses, max_pending,
  installs, swaps, resident_bytes}`, `impostors`. The frame times are reported, not gated (tech demo): the exit
  code is non-zero on streaming stalls, a missing measured frame, a changed size or an unwritten
  result (and a missing or stale impostor file, refused before the first frame). The cold run's result is the
  development GPU's baseline in `data/tests/benchmarks.json` (`crossing`); measured values in the S27 plan's Results.
- Culling benchmark [exists: S18] `samples/vulkan/sample_vulkan_scene_benchmark` (built by the bench recipe of AGENTS.md
  with `--target sample_vulkan_scene_benchmark`; headless, no window): the prototype forest's 200k trees
  (`ForestRenderer::placeTrees` on the default height field, one instance set per chunk) as flat meshes with the
  prototype trees' triangle counts, LOD distances (70, 300, 30000 m) and bounds, drawn by `RenderScene` over the
  flyover path at 1920 x 1080 (4x MSAA, clay mode). Writes `benchmark_scene_cull.json` `{gpu, build, instances, sets,
  triangles_per_lod, frames, width, height, msaa, multi_draw_indirect, cull_ms, scene_ms, scene_empty_ms, draw_ms,
  transfer_ms, recording_ms, instances_per_lod, draw_calls}` (`{median, p95}` of the 600 measured frames after 60
  warm-up frames; `scene_empty_ms`: the scene section of 120 frames without a camera, `draw_ms` = `scene_ms` minus its
  median); an input of S19's forest comparison, not in `data/tests/benchmarks.json`.
- `host_step` [exists: S29a, extended in S32] (`tests/test_engine_host_step_benchmark.cpp`, C18; no game builds this
  world): headless, a streaming world on the prototype hook at 1 m (8 km), 8 host-owned players as characters in 4
  islands 2 km apart (circles of 150 m at 6.5 m/s; island 3 two side by side at 30 m/s for 1.8 km), island 0 with 50
  terrain-edited chunks, 30 container entities (dynamic boxes with 32 item IDs, `HostReliable`) and 20 wandering NPC
  characters (the base of placed pieces in those chunks is deferred: S30 is simplified; the stage that is done later
  re-measures); 4 world threads, the asynchronous streaming pool, profiling. `SAIGA_HOST_STEP_BENCHMARK=full`: 3600
  steps paced at 60 Hz after the players' residency (the first 300 excluded), writes `benchmark_host_step.json` (the
  working directory: `build`, `cpu_threads`, `threads`, `steps`, `step_ms {median, p95, max}`, the `parts`
  (`physics/sync`, `physics/update`, `physics/characters`, `physics/writeback`, `streaming`, `simulation`,
  `step_start`, `tick`, `behaviour`), `islands`, `characters`, `bodies`, `streaming_stalls`, `mover_holds`,
  `resident_chunks`) and asserts 0 streaming stalls; CI: 2 islands, 4 players, 5 edited chunks, 5 containers, 4 NPCs,
  scaled radii, 60 steps unpaced. S29 runs it without clients (an upper bound of the host's character cost), S32 adds 7
  loopback clients and reports the upload per client; the step time is reported against §17.10.
- Physics benchmark [exists: S28a, S29a `CharacterStep`, S29b `ProxyStep`] (`SAIGA_PHYSICS_BENCHMARK=full`): S29a adds
  the character mover with 10, 100 and 1000 characters walking and idle on a 2 m height field among 100 boxes (the
  mover's ms per step and per character, the physics update); S29b a client among 100 and 1000 moving host bodies (the
  client's physics step with the proxies' placement and the broad-phase rebuilds) and the encoded size of a walking
  character's `CharacterBody` (186 bytes).
- Terraforming benchmark [exists: S22, extended in S28] `game_world --benchmark terraform` (window, 1920 x 1080; the
  edit schedule in the game's `TerraformBenchmark`, `WorldBenchmark` only knows the name and the static pose: eye
  (e, g + 300, e - 28) looking at (e, g, e), e = `kPrototypeAreaCentre` - 128 (S36; 3968 before), g the ground
  there): it opts out of the per-frame `completeView`
  (the camera is fixed: the measured frames run `updateView` with the patch step under its budget, like a game frame;
  the first warm-up frame is a complete point), advances exactly one step per frame (`EngineApp::setFixedFrameTime`)
  and raises the floor of the game's `residencyRange0` rule to 600 m. 8 brushes, two on each of the 4 chunk corners
  (o + 256 (c % 2), o + 256 (c / 2)), o = `kPrototypeAreaCentre` - 256 (S36; 3840 before): Add r 4 / Flatten r 12,
  Subtract r 8 / Smooth r 16, Add r 16 / Flatten r 8, Subtract r 12 / Smooth r 4 (0.25 m or 0.5), orbiting the corner on a circle of half their radius, 1 m of arc per
  edit; one edit per measured frame after the frame's step (600 edits, 60 edits/s), timed per `World::editTerrain`
  call; the host state list's new entry is encoded with the phase-8 encoder (timed separately, nothing sent).
  Asserted: every Add / Subtract edit changes exactly 4 chunks, `chunks_edited >= 1200`, the brush areas' level-0 tiles
  resident, no pending request, tile send or hook read in the measured frames. JSON: the common keys plus `edits`,
  `noop_edits {add, subtract, flatten, smooth}`, `chunks_edited`, `chunks_per_edit {flatten, smooth}`,
  `samples_changed`, `terrain_edit_ms`, `base_hook_samples`, `terrain_encode_ms`, `edit_bytes_per_second`,
  `terrain_visual_ms` (the frame's `terrain/visual` part), `patched_samples`, `upload_bytes`, `mask_recomputes`,
  `edit_store_bytes`, `step`, `terraform_errors`. `tests/test_engine_terrain_benchmark.cpp` (non-gating, headless: every
  gather and every read of an edited sample uses the hook) runs the same schedule with a cheap integer hook and the
  prototype hook, the encode / decode, `hash()`, save / load and a late join of 50 full-chunk edited chunks, a grass
  mask from merged heights and the patch step on a recording sink. S28b: the windowed benchmark places four kinematic
  marker bodies 40 m above the corners (collision-set centres: the 3 x 3 chunks around the corners have colliders
  before the measured frames, asserted at the first measured frame) and adds `collider_patches`, `collider_rebuilds`
  (asserted 0) and `collider_patch_samples`; the collider patches are inside `terrain_edit_ms`. Its headless
  counterpart `TerrainEditBenchmark.ColliderPatches` (prototype hook, no resident tiles) is the acceptance of S28 (user
  decision 1): `terrain_edit_ms` p95 0.81 ms with the patches (0.43 ms without colliders; about 4 patches and 1190
  samples per edit), no rebuild. A patch reads the changed samples exactly and keeps the ring around them from the
  shape (Jolt re-quantizes that ring anyway); reading every patched sample through the hook gave p95 1.09 ms.
- Physics benchmark [exists: S28a]: `tests/test_engine_physics_benchmark.cpp` (non-gating, headless; quick in CI,
  `SAIGA_PHYSICS_BENCHMARK=full` the local form): the terrain collider build per chunk at 1 m and 2 m, the edit time
  with and without collider patches per brush radius, static vs mutable compound cells of 10^4 boxes per chunk (ray and
  sphere query cost, the cell rebuild of a tombstone: P14's measurement) and the step of 10^3 dynamic boxes on a
  height field.
- Streaming benchmark [exists: S24, G21]: `tests/test_engine_streaming_benchmark.cpp` (non-gating, headless, no game):
  a streaming world on the prototype hook at 1 m with the asynchronous pool, entities over a 2.15 km square (10 %
  `Drifter`s) and one player at 30 m/s; prints the step time (median, p95, max) and its `streaming` / `simulation` /
  step-start / `tick` / `behaviour` parts, the simulated count, resident chunks and bytes, the stalls; and the residency
  rebuild (cold and warm caches, the load). CI: scaled radii, 10^3 entities, 60 steps unpaced.
  `SAIGA_STREAMING_BENCHMARK=full` (local, the bench build with `-DSAIGA_BUILD_TESTS=ON`): the default radii, 10^5
  entities, 3600 steps paced at 60 Hz (2 pool workers): the acceptance of S24 (0 streaming stalls, the step time within
  §17.10); `full-off` runs the same without streaming (the "before" numbers).
- ECS benchmark: `tests/test_engine_ecs_benchmark.cpp` (non-gating) prints the total ms of create, views over one
  component, `Transform` plus one and three components, random reads, remove + re-add and destroy at 10^5 entities
  [exists: S07]; S19b: `ExtractTenThousandEntities` (10^4 moving entities with `RenderInstance` into a recording sink:
  the step's `extract` scope; the same entities idle; a paused frame's catch-up without changes).
- `data/tests/benchmarks.json` [exists] maps GPU name -> benchmark -> result; a regression of more than 5% must be
  explained. Local only. The S03 baseline is for the development GPU (an NVIDIA RTX 5080 Laptop GPU at 1920 x 1080):
  it is not the budget reference of §17.10 (an RTX 3060 / RX 6600 class card at 1440p); a baseline on that class is
  added when such a card is available. A benchmark run turns ImGui and memory defragmentation off, so the result
  does not depend on `config.ini`. Run-to-run noise (S03, release build, two runs each): the `cpu_ms` median 0.5-0.7%,
  its p95 1.5-1.9% (frame pacing makes the p95 the noisier value), the GPU pass medians about 1% (passes below 0.1 ms
  up to 5%, timer resolution); compare medians, and repeat a run before reporting a regression of the frame interval.

### 17.8 Not verified automatically

| What | Required action |
|---|---|
| Look of the colored rendering, lighting, weather | MCP `screenshot` on a GPU; describe the result in the report |
| GPU performance and budgets (§17.10) | benchmarks on the reference GPU |
| Real network conditions beyond the loopback simulation | manual co-op session |
| Input devices, window behavior | manual |

### 17.10 Budgets (defaults; games may tighten them)

| Target | Resolution | Frame time | GPU memory |
|---|---|---|---|
| Desktop reference (RTX 3060 / RX 6600 class) | 1440p | <= 16.6 ms (60 fps) | <= 6 GB |

GPU time per pass on the desktop reference (defaults; the benchmarks report the GPU sections in `gpu_frame_ms`
and compare only the frame interval median and the `gpu_ms` pass groups of §17.7 with the committed baseline; the
comparison with these budgets is by hand): shadows (cascades, far
terrain, local atlas) <= 2.5 ms; depth pre-pass <= 1.5 ms; opaque (incl. the water plane) <= 4.5 ms; sky <= 0.2 ms;
post <= 1.5 ms; rest (UI, culling, uploads) <= 1 ms (sum 11.2 ms, headroom for jitter). Pass budgets apply to the
median; the frame time p95 must stay within the frame time of the table.

Content generation (S23a, release, single-threaded, desktop reference; reported, not a gate): at most 50 ms per 1 m
chunk (heights, tier 1 and grass of `chunkPlacement`).

Far content (S27e, reported, not gated): the flight crossing (§17.7) on the development GPU (RTX 5080
Laptop, 1920 x 1080, MSAA 4, release) draws about 0.4 M impostors per frame (median; up to 0.96 M) of 1.9 M resident far
instances; the GPU frame median is about 4.6 ms, of which the culling (`cull`, the count pass over the far sub-sets of
the main view and the cascades) is about 0.1 ms and the instance draws (`scene.instances`, the impostors included)
2.7 ms (the levers: `levelRatio`, `minPixels`, the view distance; the measured runs in the S27 plan's Results; the
first measurement's 6.6 ms culling was the far counts' atomics on host-visible memory, fixed in the S27 review).

Terraforming (S22, release, desktop reference): `terrain_edit_ms` p95 <= 1 ms per edit (S28b: including the
synchronous collider patches) and `terrain_visual_ms` p95 <=
1 ms per frame (the step budget excludes edits between steps); the edit bandwidth (`edit_bytes_per_second`) is reported
against the upload budget below.

Host step (S29a, `host_step` without clients, release without asserts, Intel Core Ultra 9 275HX, 4 world threads; the
§17.10 reference CPU is not available: reported, the target open): step median 2.05 ms, p95 2.40 ms, max 3.51 ms
(within 4 ms), 0 streaming stalls; the 28 characters' mover 0.88 ms median (about 31 us per character on 1 m terrain).

Network (defaults): steady-state host upload <= 256 kbit/s per client (8 players, 4 islands); join data <= 20 MB for 50
edited chunks (a placed-piece base: deferred, S30 is simplified). Upload is measured by `host_step` (S32), join data by the
S33 two-process session (local). These are reported, not gates: exceeding the upload budget is the trigger to add delta
compression (§13.4, §20).

Save directory (S25, desktop reference, reported by `test_engine_save_benchmark` with `SAIGA_SAVE_BENCHMARK=full`):
the freeze of a commit (the world-state serialization plus the copy-on-write references) <= 10 ms with 10^5 resident
entities and 50 dirty edited chunks (a commit every 300 s may cost one such frame; exceeding it is the trigger for an
incremental world-state file); unload and reload <= 1 ms per chunk of 100 entities on the main thread; the first step
after a large open and `save()` of a directory world with many stored groups, the open of 1000 edited chunks and the
write throughput are reported.

Budgets are measured in the release configuration (`SAIGA_ASSERTS` off).

Host CPU: one simulation step with 8 players in up to 4 simulation islands <= 4 ms on the desktop reference CPU. Main
thread per frame (steps + extract + recording): <= 10 ms. Benchmarks report `cpu_ms` split into step, extract and
recording. Benchmarks report against these budgets; they run on the desktop reference when the hardware is available
(otherwise the target is reported as open).

### 17.11 Test speed [exists]

The unit test binaries stay fast (about a second each, at most a few; the budgets per binary and the rules for new
tests are in AGENTS.md, "Test speed"). Mechanisms: the test executables reuse headless Vulkan devices between tests
(`Vulkan::setHeadlessDeviceReuse`, off in applications: the instance and the logical device stay in a pool, the objects
on the device are created per renderer, leaks are reported when the pool is released after the last test); on such a
reused device the pipeline objects are reused too (`VulkanBase::reusePipelines`: a destroyed pipeline goes to a pool on
the device keyed by the content of its create info, the shaders by their SPIR-V, with a layout of its own that is
identically defined to the user's; a RenderScene costs ~15 ms instead of ~70 ms on lavapipe); a process compiles a
shader once (SPIR-V cached by file contents incl. includes; glslang initialized once) and seeds a new device's pipeline
cache with the previous one's; death test children write no core dump; MCP deadline tests use short timeouts with a
large answer margin (`McpServer::answerMarginFraction`, default 0.1 in applications); time constants that tests would
otherwise wait out are settings (`EngineAppSetup::statisticsWarmupSeconds`, `ShaderModule::autoReloadInterval`);
expensive deterministic test inputs (terrain tiles of a hook) are generated once per process, and the content of a
generator is shared through one ContentCache (S23a's cache also holds a space's terrain pyramid per plan, §12.1, so the
worlds of one cache, e.g. a host and its clients or the scenario variants, generate it once). Tests do not wait for
wall-clock time where they can poll a condition, and render small targets, few frames and small scenes on lavapipe
unless the size is what they test: a test that reads the terrain selection, the vertex probes or the streaming state
switches the terrain draws off (`PrototypeSettings::terrain`; the selection and the uploads run anyway). Goldens keep
their setup. S28a: physics test worlds use 2 m chunks and few bodies; worlds without a non-static body build no
colliders; a residency test that counts parts runs without `PartColliders` (`PhysicsConfig::terrainColliders`).
S28b: the vehicle tests drive one car on the floor plane of a flat space. S29a: the character tests run on the flat
setup with a few test statics (stairs, block, ramps) and one 2 m hook space; the host_step benchmark's CI form is 60
unpaced steps with scaled radii (`test_engine_character` 0.1 s, `test_engine_character_scenarios` 0.45 s,
`test_engine_host_step_benchmark` 0.15 s). S29b: `test_engine_character_net` (a host and a client on the character
setup, 0.06 s); the character scenarios with S29b's six scenarios 0.65 s.

## 18. Files, names and cookbook

### 18.1 Files and names

| What | Path | Name | Namespace / macro |
|---|---|---|---|
| engine code | `src/saiga/engine/<area>/` | `CamelCase.h/.cpp` | `Saiga::Engine`, `SAIGA_ENGINE_API` on non-template classes and functions |
| engine component | `src/saiga/engine/components/<Name>.h` | struct `<Name>`, ID in `EngineIds.h` | |
| engine system | `src/saiga/engine/<area>/<Name>System.cpp`, declared in `<area>/Systems.h` | `<name>System` | `SAIGA_ENGINE_API` |
| engine tests | `tests/test_engine_<area>.cpp` | `saiga_test(test_engine_<area>.cpp "saiga_engine")` in `if (MODULE_ENGINE)` | |
| game | `samples/games/<name>/` (executable `game_<name>`, `saiga_game(<name>)`, `main.cpp`; headers included as `"games/<name>/<File>.h"`; content in `content/`) | IDs in `<Name>Ids.h` | `Saiga::Game`, no export macros |
| code shared by games | `samples/games/common/` (compiled into each game) | | `Saiga::Game` |
| game scenarios | in the game, `EngineAppSetup::scenarios`; run with `game_<name> --scenarios` (not in ctest, §17.2) | | |
| shaders | `shader/vulkan/<area>/` | `snake_case.vert/.frag/.comp`, `*.glsl` includes | |
| game data, prefabs | `data/<game>/`, `data/<game>/prefabs/` | `snake_case.json` | |
| content generation (S23a, S23b) | `src/saiga/engine/content/` (the pipeline, cache, prefabs, hashes, records, stamping; S23b: tombstones, the record messages, the content render sets); generator code (integer only, linted): `src/saiga/engine/content/gen/` (toolkit, chunk generation, section hashes, `FlatGenerator`, `AuthoredSpaceGenerator`), the interface headers `Generator.h`, `WorldPlan.h`, `ChunkContent.h`, `engine/world/SpaceKind.h`, a game's `samples/games/<name>/content/` or `samples/games/common/content/`, the engine test generator `tests/content_test_generator.h` | `CamelCase.h/.cpp` | `Saiga::Engine`, `SAIGA_ENGINE_API` |
| content test data | `data/tests/engine/prefabs/` (test prefabs), `data/tests/engine/content_hashes.json` (committed hashes), `data/tests/engine/save_s23a.bin` | | |
| golden images | `data/tests/golden/<test>.png` | | |
| render scene (S18) | `src/saiga/vulkan/scene/` (`RenderScene`, `RenderSceneTypes`, `MeshPool`, `InstanceBuffer`, `SubAllocatedBuffer`, `UploadBatch`, `SceneCulling`, `MeshImport`; S19a: `PrototypeWorld.h` (the settings); S20: `TerrainTiles`, `TerrainAtlas`, `TerrainPass`, `GrassPass`), `shader/vulkan/scene/` (`instance_common.glsl`, `instance_count.comp`, `bucket_scan.comp`, `instance_write.comp`, `instance.vert`, `flat.frag`; S19a: `prototype_foliage.vert/.frag`; S36: `lighting/` (the lighting block, shading, atmosphere, environment map, clouds); S20: `terrain*`, `grass.*`, `sky.*`) | `CamelCase.h/.cpp` | `Saiga::Vulkan`, `SAIGA_VULKAN_API` |
| world prototype, game side (S19a; replaced from S20) | `src/saiga/vulkan/world/` (S20: `PrototypeTerrain`, `WorldNoise`, `FoliageGenerator`, `ForestRenderer` (placement), `PrototypeForest`, `PrototypeScene`, `WorldSettings`, `WorldBenchmark`, `WorldMcp`, `WorldCommon.h`), `shader/vulkan/world/` (`prototype_shading.glsl`) | `CamelCase.h/.cpp` | `Saiga::Vulkan`, `SAIGA_VULKAN_API` |
| render test data | `data/tests/scene/` (glTF files of the import tests and their generator `make_gltf.py`) | | |

### 18.2 Registration lists

| Kind | Engine | Game |
|---|---|---|
| components | `registerEngineComponents(Registry&)` | `WorldSetup::components` |
| events | `registerEngineEvents(EventRegistry&)`, `engine/world/Events.h` | `WorldSetup::events`, `<game>/Events.h` |
| systems | `registerEngineSystems(SystemList&)` | `WorldSetup::systems` |
| game object classes | – | `WorldSetup::classes` |
| scenarios | in `tests/test_engine_scenarios.cpp` with test-only game objects (§17.2) | `EngineAppSetup::scenarios` (`--scenarios`, `run_scenario`) |
| data file types | – | `WorldSetup::dataTypes` |
| network messages | `registerEngineMessages(MessageList&)` (S16: the replication messages, `engine/net/EngineMessages.cpp`) | `WorldSetup::messages` |
| generators, prefabs | `FlatGenerator` as `GeneratorId` 0 (S23a) | `WorldSetup::generators` (`GeneratorList`; prefabs in `<dataDirectory>/prefabs/`) |
| piece types | – | `WorldSetup::pieceTypes` |
| meshes, materials | – | `WorldSetup::renderAssets` (into the `World` by name; forwarded to the sink) |
| collision meshes and shapes | – | `WorldSetup::collisionAssets` (`CollisionAssetList`, by name) |
| migrations, removed types | – | `WorldSetup::migrations` |
| MCP tools | `registerWorldTools(McpServer&, World&)` (S10), `registerAppTools(McpServer&, EngineApp&)` (S13) | `EngineAppSetup::gameTools` (`game_*`) |

### 18.3 Cookbook

- **Component**: struct with `name`, `id` (add to the module's ID enum), `version` and `visit` in its own header
  (initialize every math field); add to the component list with its replication mode; a `visit` round-trip test for
  custom field types; a migration when existing saves are affected (R-SAVE-1).
- **System**: function in its own file with the header comment (reads/writes); add it to the phase list with `RunOn`
  and a comment why at this position; scenario test.
- **Game object class**: subclass without constructor parameters with `static constexpr ClassId id` and `name`, state in
  `<Name>State`, `configure` / `onSpawn` / `onLoad` / `onReplicatedSpawn`; `classes.add<T>()`; scenario test (R-TEST-1,
  R-NET-1).
- **Event**: struct with `name`, `id` and `visit` in `Events.h`; register (with replication mode); emitted in step k,
  read in step k+1; deliver to game objects through a game system (§9.2).
- **Data file type**: struct with `name` and `visit`, register, file `data/<game>/<name>.json`, load test incl. the
  unknown key error.
- **MCP tool**: function in `engine/tools/` or the game's tool list (`game_*`); description with reads/changes; test
  through `handleMessage` with the `Poller`.
- **Render feature**: in `saiga_vulkan`, data through `RenderScene` or pass parameters; headless test; golden image if
  visible; benchmark and budget check if in a hot path.
- **Scenario**: a function `void(ScenarioWorld& w)` added to a `ScenarioList` (engine: `tests/test_engine_scenarios.cpp`;
  game: `EngineAppSetup::scenarios`): spawn through the helpers, `step`/`stepSeconds`/`stepUntil`, `w.check(...)`; call
  `w.world()` each time (the save/load variant replaces the world), add step listeners with `w.addStepListener` and
  never step inside one; it runs in the plain, repeat and save/load variants.
- **Debugging a failing scenario**: read the printed checks and logs; add `trace<T>` for the suspicious component; run
  it live with `run_scenario` (`load: true` puts the end state into the live world; `load_snapshot before_scenario`
  goes back), `pause`, `step`, `inspect`; first check that the result has `loaded`: a scenario that aborted, threw or
  ran past the tool's deadline has no end state, `load: true` then answers with `snapshot_error` and leaves the live
  world as it was (read the variant's report and the logs instead); for repeat or save/load failures read the
  `diffSaves` lines of the report.

### 18.4 Tech demo games [exists]

Three small games show different aspects of the engine. They were added in S04, before the engine modules they need,
so they are simple and built only on what exists (saiga_core double math, the forward renderer, the world prototype).
Later stages port them and use them as tech demos: the stage table (§22) names the demo work of each stage, and each of
these stages keeps the demos working and shows its feature in them (screenshots in the pull request).

| Game | Shows | Directory, executable |
|---|---|---|
| Flight simulator | the large world and efficient rendering: a small airplane over a 32 km generated overworld (S23c: the integer `OverworldGenerator`: land over the 32 km space with mountain ranges, inland seas, rivers and lakes, ruin sites, forests, rocks and ruins to the horizon: tier-1 far content with impostors since S27e, CDLOD terrain); flight model with lift, drag, stall and crashes; the demo mode's autopilot flies a circuit past the fixed ruin | `samples/games/flight/`, `game_flight` |
| Platformer | character animation: one level of platforms, a humanoid of boxes with procedural skeletal animation (idle, walk and run cycles blended by speed, jump and fall poses, landing squash; blend weights sum to 1), the hero on the engine's `CharacterVirtual` (S29a: a capsule against the level's boxes and ramps as setup statics, the outdoor space without a floor plane; the game's `characterControllerSystem` keeps coyote time, jump buffer, variable jump height through `gravityFactor` and the accelerations; a staircase and a 30-degree ramp beside the start; co-op heroes block and push each other, S29b across peers through proxies; S29b: three 20 kg crates on the start island (`spawnCrates`), which the co-op client's demo pilot pushes first through `PushImpulse` (the crate route; `--coop --demo --crates` starts without the pre-simulation); the hero's `maxStrength` 300 N); the demo runner plays the level; S21: an enclosed cellar (space 1) behind a door (`SpaceLink`, the interact action F, the engine's `spaceLinkSystem`), `--demo --cellar` runs the demo through it | `samples/games/platformer/`, `game_platformer` |
| Racing | physics and world: a car on Jolt's vehicle constraint (S28b: `Collider` + `RigidBody` + `WheeledVehicle` from `VehicleParameters` v2; before: a transitional spring-damper model) on a closed track placed on gentle, tree-poor land of the world prototype (the track a collision mesh, the terrain a height field); checkpoints and lap times; the demo mode's AI driver races | `samples/games/racing/`, `game_racing` |

`game_world` (the world prototype on `EngineApp`, §19) has a terraform mode since S22 (game policy, D14): T toggles it,
the left / right mouse button raises / lowers (1..4: add, subtract, flatten, smooth) the terrain under the mouse
cursor (the screen centre without a mouse position) at 10 edits/s while held, radius and strength in its World
window; the edits go to `app.startWorld()` (the host world, also with `--coop`, where the rendered world is a client and
receives them through replication). The MCP tool `edit_terrain` makes it scriptable (with `--coop` the tools see the
client world and answer with the client error). S30a: `game_world --fort` places a small fort of placed pieces
(`samples/games/world/Fort.*`: the types `world/wall` (a `WallState`, a box collider), `world/pillar` (a box collider)
and `world/torch` (a warm flickering point light), registered in every world) on the flattest spot in front of the
start camera, its gate towards it, and moves the camera to it; the MCP tools `place_piece` / `remove_piece` /
`set_piece_state` change it at run time; the game scenario `fort_is_built` (every variant; S30b: the clients draw the
fort and its torch lights); with `--coop` (S30b) the fort is placed in the hidden host world and reaches the rendered
client (`SAIGA_SCREENSHOT=/tmp/fort_coop.png ./build/samples/games/game_world --headless --coop --fort --time-of-day
22`). The flight, platformer and racing demos are unchanged by S22. S23a: the prototype hook of `game_world`, flight and racing is the `HookGenerator` "prototype"
(`samples/games/common/PrototypeSpace.h`: `registerPrototypeGenerator`, `kPrototypeGenerator`; `game_world`'s second
template `islands` registers its own `HookGenerator`); heights, scenarios and screenshots are unchanged. S23c: flight
is the first game on an integer generator (`flight_overworld`, §12.1): its space template `flightSpaceTemplate()`
(128 chunks at 1 m; S23c: `fullRadius` 3000 m of content sets, about 510 sets and 39 000 drawn instances at the demo's
screenshot; S27e: `fullRadius` 1200 m and far content to the horizon, below), the ground `flightGround(world, x, z)` from
`World::terrainHeight` (the context keeps the circuit only: after the second live demo in the centre of the space,
(16384, 16384), with S20's radius 2458 m; S20 had it at (4096, 4096)), `FlightRender` keeps `PrototypeScene` for the
sky, water and the foliage texture (`kFlightFoliageSeed`, also the seed of the tree meshes `flight/spruce` /
`flight/broadleaf` of `renderAssets`) without a forest; the content sets, grass masks and stamping are the engine's. The
ruin's chest (`FlightChest`) is stamped around `Player` entities only (flying yourself; `--demo` has no player and shows
the patch, the static parts, tier 1 and grass). Its scenarios `flight_ruin_is_stamped`, `flight_slot_meshes_resolve` and
`flight_content_hashes` (the game's hash file and its update recipe, §12.1). `game_world` and racing stay on the
prototype fixture (H18 of the S27 plan).

S27e (H17, H19 of `docs/stages/S27_far_content.plan.md`): flight shows forests, rocks and ruins to the horizon. Its
generator is `flight_overworld` v2 (placement only; plan and heights are v1's): the hierarchical counter order (trees
32 x 32 cells, rocks 8 x 8, seeded per chunk and kind without the slot, so both tree slots share a counter's cell) and
the thinning curves (trees `kDefaultFarThinning`, keep 0.85 per level and at least 1/32; rocks keep 0.7 and at least
1/16); v1 keeps its row order and `n` at every level; `data/flight/content_hashes.json` holds both entries, v2's with a
far block (the level-1..4 nodes over the fixed ruin and the circuit centre), checked by `flight_content_hashes`. The
template: `fullRadius` 1200 m (stamping and the far content's D0), `farLevels` 5; `flightFarContentSettings()` (D0
1200 m, level ratio 2, view distance 30 km) set by `FlightRender`. The far-content meshes end their geometry early and
draw impostors beyond (`data/flight/impostors/`, baked with `--bake-impostors`): the trees (LODs to 70, 300 and 450 m,
`farCompensate`), the rock (300 m) and the ruin wall (600 m) octahedral, the ruin pillar (600 m) a billboard;
`--impostors billboard` draws the trees as billboards, `--impostors off` draws the last geometric LOD to 30 km (the
comparison). The far disk cache is `<user cache>/saiga/flight/far` (`$XDG_CACHE_HOME` or `~/.cache`, `%LOCALAPPDATA%`
on Windows; `--far-cache <dir>`; memory only for `--scenarios` and screenshot runs, a fresh temporary directory for a
benchmark). `--benchmark crossing` (§17.7) flies across the world; the local scenario `flight_far_reaches_horizon`
checks the far nodes from the circuit (levels 0..4, the farthest set beyond 15 km, about 2.05 M resident instances).

- **Running**: `./build/samples/games/game_<flight|platformer|racing> [--demo]` (the engine app's command line, §8.3:
  `--headless`, `--no-render`, `--screenshot`, `--scenarios`, ...; no `config.ini`). `--demo` spawns the demo's
  pilot (autopilot, demo runner, AI driver) instead of a player and simulates a few seconds before the first frame,
  so `SAIGA_SCREENSHOT=<file.png>` (frame 60) shows the action. The controls are in `data/<game>/input.json` and
  listed in each game's window. CI compiles the executables in the Clang job (samples ON) but does not run them.
- **Structure** (from S13b): each game is one executable on `EngineApp` (`engineMain`). The simulation is a `World`
  (`<Game>World.h/.cpp`): the state in components (R-STATE-1; the pose in `Transform`), the physics models as systems
  in phase Gameplay (`flightModelSystem`, `characterControllerSystem`, `vehicleSystem` and `lapTimerSystem`), the
  decisions as game objects (`Aircraft`/`Autopilot`, `PlatformerHero`/`DemoRunner`, `Car`/`RaceDriver`; respawns,
  the pilots), the tunables as data files (`data/<game>/*_parameters.json`, `DataRef` in the state component, so
  `reload_data` tunes them live), the constant level, track or height field as the world context
  (`WorldSetup::setContext`, built once per process and shared by the game world, the scenario worlds and the
  renderer). `EngineAppSetup::applyInput` writes the game's control components from the input map (flight: pitch,
  roll, yaw, the throttle lever; racing: throttle, steer; the platformer uses `PlayerInput` with the jump and walk
  bits). S19b: the vehicles are entities with `RenderInstance` drawn by the engine's extract (their meshes, built by
  `MeshBuilder` and converted to `MeshLods` by `RenderAssets.h`, are registered in `WorldSetup::renderAssets`, once per
  process); the drivers and the platformer's heroes have an empty `RenderInstance` (tracked for `interpolatedPose`, not
  drawn). The render side (`<Game>Render.h/.cpp`, the render hooks `init`, `shutdown`, `beforeRender`, `gui`) sets the
  chase camera from `ExtractSystem::interpolatedPose` with `EngineApp::setViewCamera`, creates the level geometry (the
  platformer's level and flag, the race track with its cones and banner) as one instance set registered directly on
  the scene (`LevelGeometry`: an ID of the game range, region level 0, region-relative vertices, one LOD beyond the
  extent) and draws the racing wheels and the platformer's limbs as cosmetic dynamic instances (`CosmeticDynamics`,
  reconciled per frame, prev = curr from the interpolated pose; one wheel mesh per radius); the colors are the vertex
  colors (sRGB8 words) with one two-sided flat material per game. The demo objects tick every step
  (`TickPolicy` without distance intervals). The game scenarios (`--scenarios`) assert the behavior recorded before
  the port (autopilot positions, the demo runner's goal time, the AI's lap time). The physics models
  (`FlightModel`, `CharacterController` until S29a, `Vehicle` until S28b) stay plain classes that the systems run on a copy of the
  components. `samples/games/common` holds the shared helpers (procedural meshes, `RenderAssets`, `CosmeticDynamics`,
  chase camera, `GameEngine.h`, `GameMath.h`) and is compiled into each game. The games are samples and have no tests in `tests/`
  (the saiga tests test the engine, R-TEST-1).
- **Spaces** (S21): the platformer has two spaces, the outdoor level (the flat default template) and the enclosed
  `cellar` (`SpaceTemplate::enclosed("cellar", 4)`, the level around its site origin (640, 0, 640),
  `PlatformerContext::levels` by `SpaceId`), two doors (`SpaceLink` + `RenderInstance "platformer/door"`) and the
  interact action (key F; `platformerInteractSystem` emits the `InteractEvent` with the nearest door, the engine's
  `spaceLinkSystem` requests the transition); the restart is `moveToSpace` to space 0. The demo routes are setup data
  (`PlatformerContext::routes`), the route of a hero is `RunState::route` (version 2); `--cellar` runs the demo runner
  (and the co-op pilot) through the cellar with a pinned pre-simulation (the capture in the middle of the stay of at
  least 240 steps, logged by `demo_runner_visits_the_cellar` and `pilot_visits_the_cellar`):
  `SAIGA_SCREENSHOT=/tmp/cellar.png ./build/samples/games/game_platformer --demo --cellar` (also with `--coop`).
  `game_world` has a second open-world space `islands` (the prototype hook 40 m lower) and a "Space" combo; flight and
  racing pass the vehicle's space to the view camera.
- **Co-op** (S16b): `--coop [delay]` (§8.3) runs each demo as host + client in one process: the host keeps its demo
  AI vehicle (autopilot, AI driver, demo runner) with and without `--demo`, the join policy gives the client its plane,
  car or character next to it (`slot` = peer: a grid offset of the start and respawn positions), and with `--demo` the
  client's own is driven by the demo's pilot on the client (`DemoPilot`, below). `EngineAppSetup::networkVariants` is on:
  `--scenarios` runs every scenario in the host + client variants too (§17.3).
- **Driver entities** (S16b, `samples/games/common/Driving.h`, §13.3): vehicles stay host-owned; a player is a driver
  entity (`Player`, `PlayerInput`, the game's control component, `Driver {Entity vehicle}`) owned by its peer, the
  vehicle has `VehicleSeat {Entity driver; int slot}`. `spawnDriven<T>(world, peer, slot)` creates the driver, then the
  vehicle with the initial `VehicleSeat`, then `Driver.vehicle` and `setOwner(driver, peer)`; `CarBase` /
  `AircraftBase::onSpawn` make a vehicle without a `VehicleSeat` its own driver (AI vehicles, a vehicle spawned as the
  player). The single-player game, `--coop` and the scenarios use the same layout. `driverPoseSystem` (RunOn::Both, over
  `ownedBy(localPeer)`) copies the vehicle's pose into the driver (the host from `Transform`, a client from
  `RenderPose`). `removeDriver(host, peer)` (the leave policy) destroys the peer's entities (`destroyOwnedBy`) and clears
  the seats. The common components take the IDs 64-66 in every demo (the demos' enums start at `kFirstDemoComponent`).
  The platformer has no vehicle: the hero is owned by its peer; a restart of a client's hero is the host part
  (`RunState`, `ownerTeleport`) and the owner part (`RestartRun`, reliable on `Control`, sent before the teleport's
  `OwnerCommand`: the motion reset, the jump bit's hold from the local `PlayerInput`, the pilot's waypoint).
- **Replication of the demos** (S16b):

  | Demo | Component | Mode | Writer |
  |---|---|---|---|
  | flight | `AircraftControls` (sticks, `throttleChange`; on the driver) | `OwnerAuthoritative` | the driver's owner (`applyInput`, the owner-side demo pilot) |
  | flight | `AircraftState` (with the throttle lever `throttle`) | `Host` | `flightModelSystem` (the lever from the driver's `throttleChange`); the `Autopilot` sets the lever directly |
  | racing | `VehicleControls` (on the driver) | `OwnerAuthoritative` | the driver's owner |
  | racing | `VehicleState`, `LapState` | `Host` | `vehicleVisualSystem` (S28b: copied from the body and the wheels), `lapTimerSystem` |
  | racing | `Collider` / `RigidBody` / `WheeledVehicle` (engine) | `HostReliable` / `Never` / `Never` | the physics system (S28b) |
  | racing | `DriverState` (AI progress) | `Never` | the AI on the host |
  | platformer | `CharacterMotion` (S29a: version 2 without `grounded`), `CharacterBody`, `Transform` of the hero | `OwnerAuthoritative` | `characterControllerSystem` (`RunOn::Both` over `ownedBy(localPeer)`) and the engine's `character_physics` |
  | platformer | `RunState` | `Host` | the hero's game object |
  | all | `Driver`, `VehicleSeat` | `Host` | the host |
  | all | `DemoPilot` (`suspended`, the pilot's progress or waypoint) | `Never`, saved | the owner-side pilot systems (`RunOn::Client`) and `applyInput` (suspended while device input is active) |

  The host decides the platformer's kill height and goal from the received owner pose (extrapolated up to 6 steps).
  The demo's restart after the goal of a client's hero is the owner's pilot's decision (it queues the restart action
  once, unless the player took over: `suspended` exists only on the owner).
  Rendering on a client: the extract draws remote entities from `RenderPose` and owned ones from `Transform` (S19b;
  before: the demos' `PoseHistory`); the render state besides the pose (racing wheels, the platformer's motion,
  `RenderCaches` in `GameEngine.h`) comes from snapshots and is read `interpolationDelaySteps` steps late from a
  per-entity ring (flushed on a snap), so it matches the drawn body approximately. The renderers draw every vehicle or character and follow the local player's.
  A key reaches the rendered vehicle about 1 + 2 · delay + `interpolationDelaySteps` steps later. The GUI buttons queue
  the action on the local player (they act when steps run); without a local player on the host (`--demo`) they call
  the game object as before.
- **Transitional parts** (not the engine design; replaced when the stages arrive):

  | Today | Replaced by | Stage |
  |---|---|---|
  | game classes without `World` (own state, own fixed-step loop in `MainLoop::update`), `GameSampleHost` | game objects in a `World`, `EngineApp` main loop, game scenarios [done: S13b] | S13b |
  | `MeshRenderer` (flat colored meshes, one draw per object, `shader/vulkan/games/`; all three games) | `RenderInstance` entities, level geometry as instance sets, cosmetic dynamics [done: S19b] | S19b |
  | `ChaseCamera` (all three games) | the camera rig (third-person and chase cameras) | S35 |
  | platformer `CharacterController` | `CharacterVirtual` [done: S29a] | S29 |
  | racing `Vehicle` | Jolt's vehicle constraint (`WheeledVehicle`) [done: S28b] | S28 |
  | `GameInput` key helpers | the input action map [done: S13b] | S13b |
  | the render-side pose cache (`PoseHistory`) [done: S19b], the world context for the height field | the extract with `RenderPose` and `interpolatedPose` (S19b), `world.terrainHeight` (S20) | S19b, S20 |
  | level geometry registered directly on the scene (`LevelGeometry`) | level content from the world plan and tier-1 pieces (S23a, S30) | S23a; S30's port deferred (open) |

  The platformer's procedural box animation and the cosmetic dynamic instances of the racing wheels and the
  platformer's limbs (`CosmeticDynamics`) are permanent (the engine has no skinned meshes; the wheels stay cosmetic
  instances).

## 19. Migration of the prototype

| Today | Becomes | Stage |
|---|---|---|
| `VulkanForwardRenderer` (MSAA, reversed-Z), `MainLoop`, `StandaloneWindow` | not used by engine apps (own loop in `EngineApp`, own frame in `RenderScene`); kept for the other samples or retired later | S13, S17 |
| gray look | `WorldSettings::shading = WorldShading::Clay` (enum with one value) [exists] | S01 (done) |
| wall-clock `time`, OpenMP reduction in `placeTrees` | `WorldSettings::freezeTime`; serial sum (tests in `tests/test_vulkan_world.cpp`) [exists]; S19a: `RenderScene::setTime` (the caller's time, wind phases computed in double), `freezeTime` removed [exists] | S01 (done), S19a (done) |
| `sample_vulkan_world.cpp` | `--benchmark` [exists] (S03, done); the world game `samples/games/world/` (`game_world`) on `EngineApp`, `--headless` [exists] (S13, done) | S03 (done), S13 (done) |
| `WorldMcp` | screenshot and camera tools in `engine/app/AppTools`, the rest as `game_*` tools of `game_world` | S14 (done) |
| the app's float camera (`Glfw_Camera<PerspectiveCamera>`), the games' camera writes in the transfer hook | S19b: one double view camera (`EngineApp::setViewCamera`, the camera tools and `game_set_camera` on it; the free camera integrates in double, `camera()` derived), set in `beforeRender` [exists]; the camera rig in S35 | S19b (done), S35 |
| `WorldBenchmark` | `--benchmark` of `EngineApp` [exists] (S13); S19a: its own samples fed by `game_world`, the S03 keys from `RenderScene`'s sections [exists] | S13 (done), S19a (done) |
| `WorldCommon.h`, `common.glsl` (world uniforms) | S19a: the uniforms of `PrototypeWorld`'s passes; S20: `TerrainFrame` (`terrain_common.glsl`, owned by `TerrainPass`) replaces them, `WorldCommon.h` keeps the frustum helpers and `viewRotation` [exists]; S36 replaces the environment | S19a (done), S20 (done) |
| `ForestRenderer`, `tree_cull.comp`, `tree.vert`, `foliage.frag` (alpha-tested leaves, also used by the grass) | S18: the generic path in `RenderScene` (instance sets, culling with `tree_cull.comp`'s rule generalized, flat instance shaders) [exists]; S19a: the trees as instance sets (`PrototypeForest`), `tree.vert` / `foliage.frag` ported onto the instance layout as the transitional `PrototypeFoliage` class (`prototype_foliage.vert/.frag`; `foliage.frag` stays for the grass, the shading in `prototype_shading.glsl`), `ForestRenderer` reduced to `placeTrees`, `tree.vert` and `tree_cull.comp` removed [exists] | S18 (done), S19a (done) |
| `WorldRenderer`, `WorldStatistics.cpp` | A15 (S20): `PrototypeScene` (settings, GUI, forest) plus the engine debug UI's terrain section; `setPrototypeTerrain` became `setPrototypeEnvironment` [exists] | S19a (done), S20 (done) |
| `TerrainRenderer`, `HeightField`, `terrain.vert`, `terrain.frag`, `heightmap.glsl` | integer multi-level tiles + pyramid (`TerrainSystem`, `TerrainAtlas`, `TerrainPass`, `scene/terrain*`), double camera through a 64 m frame anchor (A2: the (0,0)-(1,1) diagonal) [exists]; edits | S20 (done), extended in S22 |
| `GrassRenderer`, `grass.vert` | chunk-relative cells (`GrassPass`, `scene/grass.*`), masks from the transitional prototype rule [exists]; generated masks [exists: S23b; legacy spaces keep the prototype rule with the generator's thresholds] | S20 (done) |
| `sky.vert`, `sky.frag`, `shading.glsl` (clay lighting, height fog), water plane (a mode of `terrain.vert` / `terrain.frag`) | `scene/sky.*`, `scene/terrain_shading.glsl` on `TerrainFrame`, the water plane at the `SpaceTemplate`'s sea level snapped to 4096 m [exists: S20]; sky and lighting replaced in S36 | S20 (done) |
| `FoliageGenerator`, `HeightField::generate`, `placeTrees` | S20: the hook `prototypeHeight` (the noise per point), `placeTrees` over a `PrototypeArea` [exists]; S23a: the hook is the `HookGenerator` "prototype" of the games (`samples/games/common/PrototypeSpace.h`); generation pipeline with integer math (R-CONTENT-1): the flight demo in S23c [exists]; `game_world` and racing stay on the prototype hook (H18 of the S27 plan) | S23c (flight) |
| `tests/test_vulkan_world.cpp` | render tests on `RenderScene` (S19a: the forward-renderer fixture dropped) [exists] + engine tests (S19b: `tests/test_engine_extract.cpp`, the app's view camera in `tests/test_engine_app.cpp`) [exists] | S19a (done), S19b (done) |

The sample keeps running and all tests stay green after every stage.

## 20. Decisions and alternatives

- **Mechanism, not policy** (R-MECH-1): several games of the genre share the engine; game-level choices stay in games.
- **Hybrid instead of full ECS** (Bevy, Unity DOTS): unique behavior stays local in classes; data and bulk work in
  systems; R-STATE-1 keeps the option to move a type to pure systems.
- **Data-oriented back-ends from the start**: classic OO engines all added them later (instanced meshes, Mass Entity,
  servers, DOTS).
- **Own ECS with enum IDs** instead of EnTT / flecs: small, readable, DLL safe, no type lookups, with reflection and a
  deterministic iteration order.
- **Double precision state, float only for rendering**, made safe on the GPU by camera-relative rendering.
- **Tiny-eigen**: saiga's default; small, fast to compile, extendable in this repository.
- **Host-authoritative replication with trusted owner-authoritative clients** instead of lockstep or dedicated servers:
  works with players far apart in a streamed world and stays simple because cheating is not a concern.
- **Cross-machine deterministic generation**: clients generate the world locally and receive only modifications;
  worlds regenerate unmodified chunks after patches. This is the one place where bit-exact results across machines are
  required.
- **Height field only, caves and dungeons as separate spaces**: keeps terrain, streaming, collision and the massive
  view distance simple; enclosed scenes behind a loading screen give caves and dungeons without volumetric terrain.
- **Separate tier for placed pieces**: player bases with 10^4-10^6 pieces do not fit the entity tier.
- **Schema-based saves with migrations**: worlds survive game updates.
- **No scripting language, no modding**: C++ with compiler errors and tests gives coding agents better feedback; JSON
  and prefabs cover data.

**Simplifications** (each can be added later if it turns out to matter):

- **Reproducible only in `ScenarioWorld`** (§8.6): no thread-count independence and no bit-identical continuation after
  load required of games (the engine's own scenarios check both, §17.4), no Jolt snapshot or engine-allocated body IDs, streaming results apply when ready. Add later if lockstep or
  replays of live sessions are needed.
- **32-bit GPU height tiles** (§12.2; S20: int32 storage buffers, A10, instead of the planned R32F): no 16-bit tiles
  with per-tile scales and border rounding rules. Add later if terrain GPU memory becomes the limit.
- **Portable character files only** (§15.4): no characters stored in the world save. Add later as a policy option.
- **`alwaysSimulate` only while the chunk is resident** (§9.6): no streaming around important entities. Add later if a
  game needs traveling NPCs that interact with the world far from players.
- **Host-owned vehicles** (§13.3): no runtime ownership transfer; driving clients have one round trip of steering
  latency. Add later (ownership change with epochs) if that latency is a problem.
- **Games are samples** (§5.3, §17.2): one executable per game in `samples/games/`, no game libraries; the saiga
  tests test the engine with test-only game objects, games check themselves with their scenarios (`--scenarios`).
- **No input record/replay** (`InputLog`): scenarios are the reproducible path. Add later together with live
  determinism if bugs from live sessions need replays.
- **Plan-defined spaces only** (§12.1): no space instances created or deleted at run time. Add later (IDs from a
  saved monotonic counter, never reused) if a game needs them.
- **`Simulated` by 32 m cells, exact** (§12.3; S24, G8; S10 made ticking exact the same way): no round-robin; the
  cell quantization makes the effective simulation radius the configured one +- one cell per axis.
- **Streaming is opt-in per world** (§12.3; S24, G1): `WorldConfig::streaming`; small levels keep every entity
  simulated and nothing resident. Add a default-on later if most games stream.
- **Synchronous edits** (§12.2, §11): terrain results, collider patches and compound cell rebuilds run in the
  requesting step. Add later (asynchronous preparation, a shape filter for removed sub-shapes; deferred by the simplified
  S30) if the S22/S30
  measurements exceed the step budget.
- **Access declarations are opt-in** (S26c, §8.2): an undeclared system runs alone in its own level, so R-NET-2 stays
  a convention for the exclusive systems; only declared systems are validated and scheduled in parallel.
- **Full-state snapshots** (§13.4): no per-client delta baselines and no far-visible replication tier. Add later when
  the network budget of §17.10 is exceeded.
- **No runtime content-hash check** (§13.2): CI tests generation on every compiler. Add later (per-chunk hash with
  download fallback) if mismatches appear in the field.
- **MSAA only** (§10.5): no motion vectors, temporal anti-aliasing or temporal upscaling. Add later if foliage
  aliasing requires it.
- **Global sea plane** (§10.9): no water extents, lakes at other levels or fill on dig. Add later if a game needs dry
  pits below sea level or lakes.

## 21. Open questions

- Hi-Z occlusion culling from the previous frame's depth (forests, base interiors): when to add it.
- Jolt: the rebuild cost of a static compound cell at base scale (10^4 pieces per chunk; S30). Answered in S28a: the
  height quantization (16 bits; 8 bits drift under patches) and the cell kind and size (static compound cells of 32 m;
  §11).
- Network library (Steam Networking Sockets and/or ENet, §13.6) and snapshot rate.
- Audio service (stage S47): designed in its stage plan. The loading screen and debug UI use ImGui.

## 22. Implementation stages

The work is split into stages; each stage gets its own plan file (`docs/stages/Sxx_<name>.plan.md`) with the details
(files, signatures, tests), derived from the sections of this document. `docs/stages/S05_math_additions.plan.md` is the
template. Written before the implementation: Goal, Depends on, Rules that apply, Scope, Out of scope, Design notes,
Tests, Done when, Verification (commands; the AGENTS.md recipes where they apply) and Files. Filled in when the stage is
done: Status, Design changes (with the reason and the updated sections of this document) and Results. A stage starts
when all stages it depends on are done; stages without a dependency between them can be worked on in parallel. Status
markers `[planned: Sxx]` in this document name the stage that implements an item ("Sxx, extended in Syy" when two stages
contribute). Stage numbers identify stages; they do not define an order beyond the dependencies. An item that needs two
stages without a dependency between them is implemented and tested by the stage that is done later; the earlier one
leaves the documented stub (e.g. S36 rendered piece lights through the bulk light lists, which S30 fills [done]; S36
adds impostor shadows if S27 is done (done by S27c); S23b re-snaps/tombstones tier-1 instances on terrain edits (S22 is
done); S35's camera collides with pieces through the physics raycast, so S30 needs no camera change). "CI" = headless checks in
GitHub Actions; "local" = GPU checks with MCP.

| Stage | Name | What is implemented | Depends on | Done when |
|---|---|---|---|---|
| S01 | Prototype baseline (done) | Commit the prototype; clay shading enum, `freezeTime`, serial `placeTrees` sum (§19) | – | prototype committed, sample runs, existing tests green (CI) |
| S02 | Golden image tests (done) | `compareGolden`, lavapipe goldens `world_overview` and `world_forest` of the prototype, CI upload of failed images (§17.6) | S01 | goldens pass in CI |
| S03 | Benchmark runner (done) | `--benchmark` with `flyover` / `forest`, unsmoothed frame times, baseline file (§17.7) | S01 | baseline in `data/tests/benchmarks.json` for the development GPU (local) |
| S04 | Engine module setup and tech demos (done) | `saiga_engine` in CMake, export macro, module defines, test registration, Clang and Windows/MSVC (shared libraries) CI build jobs (§5.3); three tech demo games as samples in `samples/games/`: flight simulator, platformer, racing, with `samples/games/common` (§18.4) | – | `Module enabled: Engine` printed; engine library and a smoke test build and run on all CI compilers (CI); the games compile in the Clang job (CI); each demo runs with `--demo` without validation errors (local) |
| S05 | Math additions (done) | Missing tiny-eigen functions and double helpers (§7.10, R-MATH-2) | – | tiny-eigen tests for every addition (CI); `test_core_math_functions` builds and passes with Eigen (local) |
| S06 | Core utilities (done) | `JobPool`, `Rng`, `Hash`, logging ring buffer with `SAIGA_LOG` (§8.5, §8.6, §17.1) | S04 | unit tests: parallel-for coverage with the caller participating, RNG and hash reference values, log ring (CI) |
| S07 | ECS core (done) | `Entity`, registry, pools, component IDs, `visit`, views, `SAIGA_LOG_E`, `ChunkId`/`RegionId`/`SpaceId`/`InstanceKey`/`PersistentId` value types (§7.1-§7.5) | S04, S05, S06 | unit tests: stale handles, deterministic order, `visit` round trip; non-gating 10^5-entity benchmark (CI) |
| S08 | World and step loop (done) | `World(WorldSetup)`, phases, `SystemList`, commands, structural log, events, `Transform` hierarchy, `advance`/`step`, `hash` (§7.6-§7.10, §8.1-§8.3, §8.6) | S07 | unit tests: deferred destroy, commands during iteration, structural log consumers, event latency, `advance` cap, hierarchy; hash equal for 2 runs (CI); step time with 10^5 idle entities (benchmark) |
| S09 | Spatial grid (done) | Grid per space, `queryRadius` (§9.5) | S08 | query tests incl. deterministic order (CI) |
| S10 | Game objects (done) | `GameObject`, `Behaviour`, behavior and event systems, ticking policy, engine gameplay basics incl. local `PlayerAction` queue, kinematic mover, world-state entities, `Persistent`, the world API (`WorldApi`), the MCP world tools and the profiler (§7.8, §8.4, §9.2-§9.4, §9.6, §16.2, §17.1) | S09 | lifecycle tests (spawn with initial components, commands during a step, destroy), ticking tests, `global`/`spaceState`, `PlayerAction` delivery order, `characterMoveSystem`, `makePersistent`/`resolve`, JSON visitors, every API operation and every tool through `handleMessage` (CI) |
| S11 | Save, data and migration (done) | Save/load blobs with schema tables and migrations, save of `Behaviour` (factory, `configure`, `onLoad`), `Persistent` counter and world-state entities, `dumpJson`, `diff`, data files (§14, §15.1, §15.2) | S10 | save/load round trip incl. a migration, a removed type and an entity with a `GameObject` (`configure` + `onLoad` called, cache rebuilt); data file load incl. the unknown-key death test (CI) |
| S12 | Scenario framework (done) | `ScenarioWorld`, scenario list and runner, repeat and save/load variants, `tests/test_engine_scenarios.cpp` with the test-only game object `Wanderer` (§17.2, §17.4) | S10, S11 | `wanderer_flees_when_damaged` passes incl. the repeat and save/load variants (CI) |
| S13 | Engine app (done) | `EngineApp` main loop, `createVulkanDevice`, `RenderScene` frame shell (swap chain / offscreen, MSAA + depth pass, ImGui, screenshots), window and headless mode, MCP polling, input map (keyboard, mouse), transitional render hooks, `--benchmark` on the command line (the runner stays in `vulkan/world/WorldBenchmark`), sample on `EngineApp` (§8.3, §17.7) | S12, S02, S03 | headless `EngineApp` test: `runFrames` advances, also with rendering disabled; input map test (CI); sample runs and `--benchmark flyover` works (local); `--scenarios` runner |
| S13b | Tech demos on the engine (done) | Flight, platformer and racing ported to `EngineApp` and to game objects, components and systems in a `World`, `WorldSetup::context`, input maps and data files per demo, game scenarios (§18.4) | S13 | each tech demo has scenarios that pass with `--scenarios` and runs on `EngineApp` (local); the games compile in the Clang CI job |
| S14 | Engine MCP tools (done) | App tools (`screenshot`, camera, the frame part of `measure_performance`, `run_scenario`; `quit` exists from S13), prototype tools renamed to `game_*`; the world tools exist from S10 (§16.2) | S13 | every tool has a `handleMessage` test; a headless `screenshot` through `handleMessage` (CI) |
| S15 | Transport and messages (done) | `Transport`, `LoopbackTransport`, channels, message registration and `world.send` (§13.1, §13.6) | S08 | loopback tests: channels, ordering, delay and loss, fragmentation (CI) |
| S16 | Replication skeleton (done) | Ownership (fixed at creation, teleport counter), replication modes, `ownedBy`, `NetId`, full-state snapshots every step, `RenderPose`, host time estimate on clients, host + client scenario variant (§13.3-§13.5, §13.8, §17.3) | S12, S15, S13b | all engine scenarios pass in the host + client variant without loss, delay 0 and 2, and with asynchronous stepping (CI) |
| S16b | Tech demo co-op (done) | The tech demos on the replication (the demo part of S16's row): driver entities, the demos' replication modes, co-op variants (a second plane, character, car of a client), `--coop` with `hostWorld`, `startWorld`, `stepAll`, the join policy hooks and MCP on both worlds, `EngineAppSetup::networkVariants` on for the games (§8.3, §16.2, §18.4) | S16 | the tech demo co-op variants run host + client over loopback (local); the demo scenarios pass the host + client variants or are local-only with a reason (local) |
| S17 | HDR frame (done) | Shader target Vulkan 1.3 / SPIR-V 1.6, HDR target, pre-exposure, custom resolve, tone map in the `RenderScene` frame (§10.1, §10.5) | S13 | headless frame test and a tone-map golden (CI) |
| S18 | Instances and culling (done) | Mesh and material registry, instance buffer, offset table, dynamic instances with GPU interpolation, `setCamera`/`setInterpolation`, GPU culling with compaction and indirect draws, material data model, static mesh import (glTF via assimp into `MeshLods`, flat-color face duplication, palette indices; `saiga/vulkan/scene/MeshImport.h`) (§10.1, §10.2, §10.8, §14) | S17 | culling counts per LOD equal a CPU reference (§17.5 tolerance); dynamic instance interpolation test; an imported glTF mesh renders with face-duplicated flat normals (CI) |
| S19a | Prototype passes (done) | The prototype's terrain, water, grass and sky inside `RenderScene` (`setPrototypeTerrain`, `PrototypeSettings`), the trees as instance sets with the `PrototypeFoliage` pipeline class, the lighting block, `setTime`, `setMeshLodDistances`, `reserveIds`, the opaque depth pre-pass (off for the prototype) and the `SAMPLE_ZERO` depth resolve, the sub-sections (§10.1, §10.5, §17.7); tech demos: `game_world`, flight and racing render their world through it | S18 | S02 goldens within tolerance with equal drawn counts per LOD (§17.5 tolerance) (CI); culling + instance passes <= the S03 `trees` + `upload + cull` time and the whole frame <= the baseline committed after S18 + 5 %, or an explained budget (local) |
| S19b | Extract and render sink (done) | `RenderSink`, `VulkanRenderSink`, `RecordingRenderSink`, the extract with interpolation (`RenderPose`, composed children, pending remote roots), the catch-up between steps, `interpolatedPose`, `RenderInstance`, the `World`'s name tables and `renderAssets`, the app's view camera and `beforeRender` (§7.10, §8.3, §10.1, §10.3); tech demos: all three (flight, platformer, racing) render their entities through `RenderScene` (`MeshRenderer` and `PoseHistory` removed; level geometry as instance sets, cosmetic dynamics) | S19a, S16, S16b, S14, S13b | client extract from `RenderPose` flags (CI); tech demo screenshots reviewed (local) |
| S19c | Debug UI | `DebugUi` (bar with tabs and a performance summary, one docked panel, keys, state), `DebugUiStyle`, the Performance and Engine tabs, the console (`DebugConsole`, MCP tools as commands, `McpServer::callLocal`), the MCP call log (`McpCallLog`, the call observer), `set_ui_tab`, `queueBetweenSteps`; the games and the world prototype's GUI in the tabs (§17.1) | S13, S14 | console, keys, state and call log tests (CI); every tab renders headless and a tab button click selects it (CI, lavapipe); screenshots of each tab reviewed (local) |
| S19d | Debug UI tools (done) | Entity inspector and editor in its own tab, Entities (F6; `EntityInspector`: `list_entities` with filters and paging, `inspect` as a tree, leaf edits as `set_component` of the whole top-level field with undo; `describe_world.structs`), camera tools (`cameraCommand`: "copy camera" / "paste camera", the camera inputs), profile freeze and freeze on spike (`ProfileFreeze`, the spike report, `freeze_profile`), console argument completion from the input schema (`DebugConsole::completeLine`, the hint line), `set_ui_tab(entity)` (§16.2, §17.1; `docs/stages/S19d_debug_ui_tools.plan.md`) | S19c | inspector, completion, camera command and freeze tests (CI); the inspector and camera clicks (CI, lavapipe); screenshots of the Entities tab, the frozen Performance tab and the camera section reviewed (local) |
| S20 | Height tiles | `SpaceTemplate` and `WorldConfig::spaceTemplates` (one entry, space 0), `prototypeHeight` hook, `seaLevel`, `kHeightUnit`, terrain surface rule, integer multi-level tiles, int32 GPU tiles in storage buffers (A10 of the S20 plan; planned: R32F), pyramid, CDLOD terrain with a double camera position and region-relative tile data (the prototype shaders are camera relative already), grass and water plane, visual tile streaming (§7.9, §12.2); tech demo: flight over the height tiles | S19 | terrain CPU+GPU memory <= 768 MB for 32 km at 1 m base spacing (`samples/games/world`); origin offset 0 vs 30 km within golden tolerance (tested at 28 672 m, a multiple of the 4096 m root node); a 1 mm camera move moves no vertex > 0.5 px (the GPU displacement differs from the double-precision one by at most 0.5 px); `terrainHeight` equals the integer rule at seeded random points incl. cell diagonals, and the finest CDLOD level has one vertex per sample with its rendered height matching within float tolerance; adjacent tiles of different levels show no background pixel along their border (CI); the S02 goldens are regenerated in a dedicated commit after review; flight demo screenshots reviewed (local) |
| S21 | Spaces and transitions (done) | Further space instances, `moveToSpace`, entrances, loading-screen transitions (ImGui) (§12.4) | S16, S20, S19b, S16b (A16) | use-a-`SpaceLink` scenario (player ends in space 1 at the arrival pose) incl. save/load and host + client (CI) |
| S22 | Terraforming (done) | Terrain brushes, synchronous integer result (collider patch from S28), asynchronous visual data, live edit replication to every client (integer results), clients keep all edited tiles (§12.2) | S20, S16 | terraform scenario incl. save/load; host + client end with equal heights, delay 0 and 2 (CI); terraforming benchmark (integer result, encoding, visual patching) within budget (local) |
| S23a | Generation pipeline (done) | Fixed-point toolkit and integer lint, `Generator` interface (integer template view), world plans with sites and space instances (eager), chunk generation, prefabs, stamping from the plan (entities, SpaceLinks), content cache, pinned versions, GENR/CREC, GenerationState, content hashes on all CI compilers with UBSan on Clang (§12.1, §15.3) | S20, S21, S22 | committed content hashes reproduced on all CI compilers; stamp scenario (prefab entity and terrain patch present) in every variant (CI) |
| S23b | Tombstones and content rendering (done) | Tombstones in chunk records with replication (TombstoneModification, ChunkRecordState; the sequence stays S22's), content render sets (tier 1, static parts), generated grass masks, re-snap and tombstone-on-edit from applied changed boxes, MCP tools, the generated_site golden (§12.1, §12.2, §12.5, §13.1, §16.2) | S23a | a tombstoned instance is hidden on the client in the host + client variants; generated_site golden with its count check (CI) |
| S23c | Overworld generator (tech demo) (done) | The flight demo's integer OverworldGenerator with ruin sites, the game's committed hashes and scenario (§12.1, §18.4) | S23b | flight_content_hashes and the flight demo screenshot over a ruin (local) |
| S24 | Streaming (done) | Simulation radii, prefetch, results applied when ready (synchronous in `ScenarioWorld`), arrivals, `Simulated` tag, edits of non-resident or pending chunks (§12.3) | S23b, S22 | scenarios with streaming incl. the repeat and save/load variants; unit test with the asynchronous pool and a held result: an edit on a pending chunk survives when the result is applied, an edit on a non-resident chunk is in its modification state (CI); a headless run with the asynchronous pool and a player at 30 m/s has 0 streaming stalls (local); step time with 10^5 resident and 10^4 simulated entities and one player at 30 m/s within §17.10 (benchmark, local) |
| S25 | World save directory | Chunk store with commits, entity unload/reload with group remapping, `onCatchUp`, space unloading, records of every resident chunk; players saved in the world-state file until S33; retiring generator versions moved to S27 (§9.6, §12.4, §15.1-§15.3) [exists] | S24, S11 | unload/reload scenario; the save directory survives a kill at any point of a commit, also with an unload between two commits (CI) |
| S26 | World over the network | Handshake with schema hash (and the environment flag of `EnvironmentSetup::enabled`), the adoption of the host's pins, chunk interest, indexes and snapshots, modification sequence numbers with the client's queue and re-requests, live modifications per subscribed chunk over loopback (§13.2) [exists] | S24, S16 | host + client variant with streaming; a join with a different schema hash is rejected; a client that reloads a chunk while an edit is in flight ends with the host's heights (CI) |
| S26b | ECS performance | Destroy by the set bits / registered pools, views without slot reads (dense position of the walked pool, sparse lookups, hot state), paged component storage, no stored component mask, block change tracking of Transforms (no per-entity work in an idle step), `SAIGA_ECS_BENCHMARK=full`; the view order, structural log, saves and hash are unchanged; two exceptions: `remove<T>`'s destructor (and its move assignment) sees `has<T>() == false`, and a writable `Transform&` is written in the step it was obtained in (§7.3, §7.4) [exists] | S26 | every Registry operation at most 1.1x EnTT at 10^5 and 10^6 entities, ordered and shuffled (local); idle `World::step` with 10^5 entities >= 5x faster; view order against a reference model, change lists against full scans (CI) |
| S26c | Parallel system scheduler [exists] | Per-system access sets declared with the views' types (`SystemAccess`), a deterministic level schedule whose result equals the serial order (systems without conflicting access run concurrently on the frame `JobPool`; routed commands and events replayed in registration order), a validation mode for undeclared access (`docs/stages/S26c_parallel_scheduler.plan.md`). The other S26b follow-ups get their own stages and plans when their consumer needs them: groups (perfect SoA for a declared component set), direct storage (by entity index with membership bitsets), batch create/destroy | S26b | step hashes equal between the serial order and the parallel schedule in the Repeat variant of every engine scenario and in `test_engine_scheduler` (CI) and of every game's `--scenarios` (local); independent systems at 4 threads <= 0.4x the serial step (local) |
| S27a | Far sets (local) (`docs/stages/S27_far_content.plan.md`) | Hierarchical counter order and thinning curves in the content toolkit, `keptCount(version, slot, level)` and the far hash, far bands without chunk bases, far nodes (region quadtree, level 0 in far spaces, sub-sets of level >= 3 nodes) with their derived summaries, the far disk cache, `FarContentSystem` (selection by V(λ), atomic swaps, pool jobs, live tombstones, rebuilds and re-snaps), the GPU far rules (λ in the instance flags, the level ratio, fade, pixel cull, size compensation), readiness, the `far_content` tool and the Engine tab section; far nodes draw the meshes' last geometric LOD; the test generator v3 and its hash entry with the far block (§10.4, §12.1) | S26, S23c | far set equals the filtered full chunk incl. a site; a tombstoned area stays cleared at all levels; a region with mixed placement versions (CI) [exists] |
| S27b | Region levels over the network | `RegionInterest` / `RegionSnapshot`, the host's region subscriptions, the client's region store, far content and coarse terrain tiles of far edits on streaming clients, the far hash in the handshake (§10.4, §13.2) [exists] | S27a | host and client agree on every far node (CI) |
| S27c | Impostors | Billboard and octahedral relightable impostors as a fifth LOD (two pipeline classes), the bake on the device and `--bake-impostors`, impostor shadow casters in the far cascades and the shadow atlas (the shadow pipeline table's impostor entries, S36a2) (§10.4, §10.7, §14) [exists] | S27a | the impostor tests and the goldens `impostor_kinds`, `far_forest` (CI) |
| S27d | Retiring a generator version | `Generator::retirement()`, stored placement bases of retired versions (moved from S25; §15.3), the background conversion, `BASE` / `RBAS` / `CIDX` 2, base snapshots and region far bases (§13.2, §15.1) [exists] | S27b | the retirement tests and the goldens of both formats (CI) |
| S27e | Flight to the horizon | `flight_overworld` v2 with hierarchical slots, far content and impostors in the flight demo, `fullRadius` 1200 m, `--benchmark crossing` (also headless) (§18.4) | S27c, S27d | flight across 32 km at 200 m/s: 0 streaming stalls; p99, max frame time and the far GPU time reported (local); flight demo flight to the horizon reviewed (local) [exists] |
| S27f | Rendering efficiency (done: Tier 1; `docs/stages/S27f_render_efficiency.plan.md`) | The same image for less GPU and CPU time (§10.4, §10.7); Tier 2 (an almost invisible difference) was dropped | S27e | the goldens within tolerance; the flight crossing at noon and at 16:00 before and after each item (local) |
| S28 | Physics core (done: S28a core, S28b vehicles and the racing demo) | Jolt required by the engine (CMake default, all engine CI jobs), `PhysicsWorld`, terrain and compound colliders, edit patches, bodies (recreated from components on load), `collisionAssets`, contacts (§7.9, §11); tech demo: the racing car on Jolt (vehicle constraint) | S24 | physics scenarios incl. the repeat and save/load variants; an edit on a chunk corner without a rebuild; Jolt's diagonal equals the terrain surface rule (CI); terraforming benchmark re-run with collider patches within §17.10 (local); `AGENTS.md` updated (`SAIGA_WITH_JOLT` default); the racing demo drives on Jolt (local) |
| S29 | Characters and proxies (done: S29a characters, S29b proxies and pushing) | `CharacterVirtual` movers, client proxy bodies, `PushImpulse` (§11, §13.3); tech demo: the platformer character on `CharacterVirtual`, its crates pushed by the co-op client | S28, S16, S16b | character scenarios incl. host + client (CI); `host_step` (`SAIGA_HOST_STEP_BENCHMARK=full`) without clients within §17.10 and with 0 streaming stalls (local); the platformer demo runs on `CharacterVirtual` (local) |
| S30 | Placed pieces (simplified: no merging, no performance work; done: S30a pieces in one world, S30b the network) | Piece types, per-chunk piece arrays, stamped pieces of prefabs, rendering (near only), colliders, light descriptions (through `RenderScene::addLights`, one list per chunk, S36b), queries, live modifications (§12.5); the tech demo `game_world --fort`; its `game_world` baselines stay on the prototype fixture | S27, S28 | build-a-wall scenario incl. save/load and host + client (CI) |
| S30 deferred | Placed pieces at scale | Merged far meshes per region and far summary input (the site far meshes of stamped pieces, the tombstoned stamped keys in region summaries); budgeted, incremental or asynchronous rebuilds and partial set updates, a shape filter, the 10^4-pieces-per-chunk measurements, the "synchronous cell rebuild in a full base cell within the step budget" gate, the `host_step` re-run with a placed-piece base | S30 | (when a game needs it) |
| S32 | Network production | Interest radius, snapshot rate (20 Hz), cosmetic events, loss and reordering handling, snapshot packets (§13.4) | S29, S26 | all scenarios pass in the host + client variant with seeded loss and reordering (CI); `--benchmark host_step` with 7 clients within the step budget, upload per client reported against §17.10 (local) |
| S33 | Sessions and transport | UDP / Steam Networking transport, drop-in/out, character files (§13.6, §13.7, §15.4) | S32, S25, S30 | character file round trip incl. a rejoin of the same world (`Persistent` IDs kept) and a rejoin with the file of an older commit (receives the loaded commit's character); deposit, disconnect, commit, crash, rejoin: no duplicate item; leave and rejoin before the next commit: no item lost; a loopback disconnect removes the group and emits `PlayerDisconnectedEvent` (CI); two-process co-op session over UDP, join data reported against §17.10 (local) |
| S35 | Camera rig | Third-person camera with collision, gamepad input (§8.3, §10.6); tech demos: all three on the camera rig (third-person for the platformer, chase cameras for the car and the airplane; `ChaseCamera` removed) | S29 | camera collision tests (CI); reviewed in a session (local); tech demo cameras reviewed (local) |
| S36a1a | Lighting: world state and tools (`docs/stages/S36_lighting.plan.md`) | `WorldTime` / `Weather` (always registered; world and space state with `EnvironmentSetup::enabled`), the celestial model, `EnvironmentState` and the environment extract, the exposure rule, the Lighting tab's first sections and the first lighting tools (§10.7) | S19 (S19a, S19b, S19c for the tab), S20, S21, S23b, S23c | scenario `world_time_advances` in every variant (CI) [done] |
| S36a1b | Lighting: lighting block, PBR, debug core | `SceneLighting` v2 and `SceneLightingSet`, PBR behind a pipeline variant, clay's studio environment, the debug views, previews, `DebugLines`, `capture_lighting`, `probe_lighting` (§10.7) | S36a1a | the five clay goldens unchanged with both pipeline variants (CI) [done] |
| S36a1c | Lighting: sky, environment map, 2D clouds, games, flip | Hillaire atmosphere with sun, moon and stars, the sky environment map and ambient, the 2D cloud layer and its shadows, the games with the environment and ACES by default (§10.7, §10.11); tech demo: the flight demo by day, at sunset and at night | S36a1b | the four lighting goldens (CI); flight demo screenshots reviewed (local) [done] |
| S36a2 | Lighting: sun and moon shadows | Multi-view culling, cascaded shadow maps, the far terrain horizon map, their tab sections and tools (§10.2, §10.7); tech demo: the flight demo's shadows at noon, sunset and night | S36a1c | the clay and lighting goldens with shadows (CI); the shadow passes within the 2.5 ms budget (local) [done] |
| S36b | Lighting: local lights | `LightSource` and its extract, clustered forward light culling, the cached shadow atlas, their tab section, previews, overlays and tools incl. `list_lights` (§10.2, §10.7); tech demo: `game_world` at night with lamps (`--lamps`, `--benchmark night`), the flight demo's navigation and landing lights | S36a2 | `lighting_local_lights` and `lighting_enclosed_lights` goldens (CI); the night benchmark and screenshots reviewed (local) [done] |
| S47 | Audio | Audio service: positional sources, music, mixing by game policy; designed in its plan (§21) | S13 | headless mixer tests (CI); listened to in a session (local) |
