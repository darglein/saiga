# S28: Physics core

Status: S28a and S28b implemented (see "Results (S28a)" and "Results (S28b)" at the end). Plan written 2026-12-08 on branch `stage-s28`,
based on `master` at 1324e2739 with S26c, S19d and S27f merged; review rounds 1 and 2 (Fable) applied; round 1: 16-bit height fields (measured drift at 8 bits), the object library's export
define, contacts as entity-pair begin events, the collider delivery rule and the reset paths, the collision hash in the
handshake, client colliders in worlds without streaming, the body-sync details.

Sections follow the stage plan template of S05; "Current state", "Interfaces used", "Decisions", "API", "Algorithms",
"Implementation steps", "Files", "Risks", "User decisions", "Design-doc amendments" and "AGENTS.md changes" are added
as in S24-S27 and S36. Decision IDs use the letter **P** (unused by earlier plans).

**Split (P1).** One plan, two parts, each its own PR, opened as stacked PRs (AGENTS.md "Pull Requests"); every commit
builds without warnings on GCC, Clang and MSVC, and every PR passes CI (a component registration and the regenerated
schema land in the same commit, so `SaveFormat.EngineSchemaIsCommitted` never fails in between):

- **S28a: Physics core (about 60 files).** Jolt required by the engine (CMake, all three CI jobs), `PhysicsWorld`
  (one `JPH::PhysicsSystem` per space, phase 5, bodies from the structural log, queries, contacts), the collision
  assets, terrain height-field colliders per chunk with edit patches, the floor plane of terrain-less spaces, compound
  colliders of tier-1 instances and prefab static parts, colliders following residency, the physics scenarios.
- **S28b: Vehicles and the racing demo (about 25 files).** The engine's wheeled vehicle on Jolt's
  `VehicleConstraint`, the racing car on it (the transitional `Vehicle` model removed), the terraforming benchmark
  re-run with collider patches.

## Goal

The engine simulates rigid bodies with Jolt Physics (`docs/engine_design.md` §11, row S28 of §22):

- Every engine build links Jolt (no physics-free engine); games use physics only through `World::physics()` and the
  components `Collider` / `RigidBody` (no Jolt type in any public saiga header).
- The world collides: terrain as one height field per chunk that uses the terrain surface rule's diagonal and is
  patched synchronously by terrain edits (an edit on a chunk corner patches the four chunks without a rebuild),
  terrain-less spaces have their floor plane, tier-1 instances and prefab static parts collide through per-chunk
  compound cells, and the colliders follow the residency of streaming worlds.
- Bodies are state in components: created from the structural log, written back in phase 5, recreated from the
  components after a load or a chunk reload; contacts become sorted `ContactEvent`s.
- Physics scenarios pass in the plain, repeat (also across thread counts) and save/load variants and the host +
  client variants.
- Tech demo: the racing car drives on Jolt's vehicle constraint over the track mesh and the terrain height field.

## Depends on

S24 (streaming, `ChunkResidency::addPart`), S22 (terraforming, `onTerrainChanged`), S23a/S23b (generation pipeline,
static parts, tombstones, re-snaps), S26c (the parallel schedule: declared systems and `SystemResource`), S16/S16b
(replication, the driver-entity pattern of the racing demo).

## Rules that apply

- §5.2 rule 2 (no saiga header includes Jolt; amended by P4), R-MECH-1 (radii, layers and vehicle tuning are
  parameters), R-STATE-1 (body state in components; Jolt state is derived), R-STATE-3 (`Transform` through its setters),
  R-SYS-1 / R-PAR-1 (the physics system is exclusive; queries from declared systems declare `SystemResource::Physics`),
  R-DET-1 / §8.6 (scenarios reproducible; contacts and write-backs in a fixed order), R-CONTENT-1 (collider shapes of
  generated content from integer data with exact conversions), R-NET-1/2 (host-authoritative bodies, host + client
  variants), R-TEST-1/2 (unit tests per feature, scenarios per mechanism, benchmarks before and after), R-DOC-2.
- AGENTS.md "Test speed": every new binary about 1 s (the scenario binary 1.5 s, a budget line in AGENTS.md); existing binaries stay within their budgets (the colliders part
  of streaming worlds is measured, P12).
- C++17, GCC/Clang/MSVC without warnings (`SAIGA_WARNINGS_AS_ERRORS`), `SAIGA_ENGINE_API` on exported symbols.

## Current state (grep of `src/saiga/`, 1324e2739)

- No `src/saiga/engine/physics/` directory; nothing links Jolt. `cmake/Dependencies_jolt.cmake` fetches Jolt v5.6.0
  (git clone of commit e77f1755, `GIT_SHALLOW FALSE`) when `SAIGA_WITH_JOLT` (default OFF) and only
  `samples/vulkan/sample_vulkan_jolt.cpp` links it; `cmake/Dependencies_engine.cmake` notes the S28 requirement in a
  comment. The CI jobs never configure Jolt.
- `ContactEvent {Entity a, b; Vec3 point, normal}` exists (`world/Events.h`, `EngineEvent::Contact`, registered), and
  `behaviourEventSystem` delivers it to `GameObject::onContact` of both entities (`gameplay/BehaviourEventSystem.cpp`).
- `ResidencyPart` has `PartBase = 1, PartPlacement = 2, PartStored = 4` with the comment "S28 PartColliders = 8";
  `ResidencyPartInfo {bit, wanted, build, request, drop}` and `addPart` (S25) exist; added parts are requested
  independently of the base (`ChunkResidency::requestParts`), built inline in synchronous mode (`buildInline`).
- `World::onTerrainChanged(space, SampleRect, load)` is the single path of every applied terrain change (host edits at
  the phase flush or between steps, client messages, `Resync` clears, loads). `World::onRecordChanged(chunk)` reaches
  every tombstone change.
- Phase 5 holds only `owner_pose` (`world/TransformSystem.cpp:169`); `SystemResource` has 6 of 8 bits used.
- `EngineComponent` ends at `IslandState` (20 IDs); no `Collider` / `RigidBody`.
- Racing: `samples/games/racing/Vehicle.*` is a double-precision spring-damper model on a `GroundHeight` callback
  (`RacingContext::carGround`: the prototype surface plus `Track::surfaceOffset`, the lifted asphalt), run by
  `vehicleSystem` (phase 4, declared) on a copy of `VehicleState` + `Transform`; `lapTimerSystem` reads
  `VehicleState::previousPosition` in phase 4. The track is drawn by `RacingRender` from a mesh built inline
  (`RacingRender.cpp:70-95`); it has no collision representation besides `surfaceOffset`.
- Verified in the Jolt v5.6.0 sources (`HeightFieldShape.cpp:908-925`, `ProjectOntoSurface`; the triangle split of
  the collision code is the same): a height-field cell (x, y)
  is split into (x, y)-(x, y+1)-(x+1, y+1) and (x, y)-(x+1, y+1)-(x+1, y), i.e. along (x, y)-(x+1, y+1), with the
  local position `(x, h, y)`: x along +X and y along +Z. That is the diagonal of §12.2 ((i, k)-(i+1, k+1), k along z).
  `SetHeights` needs block-aligned rectangles and always decompresses and re-quantizes the one-block ring on the
  negative sides of the rectangle, recomputing its range from the decompressed values (`HeightFieldShape.cpp:1004-1011`,
  `:1093-1130`; review round 1 measured the drift, P11); values outside
  `[GetMinHeightValue(), GetMaxHeightValue()]` are clamped (fixed at creation by `mMinHeightValue` / `mMaxHeightValue`);
  the sample count is rounded up to the block size with `cNoCollisionValue` padding by Jolt itself.
- Jolt's CMake puts its ISA flags on the target as **PUBLIC** compile options (`Jolt.cmake:1004`: `-mavx2 -mbmi
  -mpopcnt -mlzcnt -mf16c` (+ `-mfma`), MSVC `/arch:AVX2`): a plain `target_link_libraries(saiga_engine PRIVATE Jolt)`
  would compile every engine source with AVX2/FMA (P3).
- Measured locally (24-thread desktop, GCC 15, RelWithDebInfo, PCH on, P2's options without its debug-symbol and
  assert settings): Jolt builds in 17 s wall / 55 s CPU at `-j 4` (153 translation units, `libJolt.a` 96 MB with debug
  info). A static saiga build that links Jolt
  privately fails at generate time (`install(EXPORT ...) includes target "saiga_engine" which requires target "Jolt"
  that is not in any export set`); adding Jolt to the export set fixes it (tested in a scratch project, P2).

## Interfaces used (existing names)

`World::registry()`, `structuralLog()` (`addConsumer`, `consume`, `Record::unloaded`), `viewAll`, `simulated(e)`,
`rootOf`, `heldRoot`, `chunkReady`, `spaceHasTerrain`, `spaceCount`, `spaceTemplate`, `terrainSample`,
`terrainHeight`, `generation()` (`chunkBase`, `chunkPlacement`, `staticList`, `contentSource`),
`effectivePlacementVersion`, `effectiveRecord`, `tierOnePosition`, `terrainEdits()` (`sequence`), `residency()`
(`addPart`, `addListener`, `ready`), `terrain().streamingPool()`, `onTerrainChanged`, `onRecordChanged` listeners,
`setWorkerThreads`, `isHost`, `ownerOf`, `stepDt`; `Transform` setters / `teleport` / `wasTeleported`;
`LocalTransform`; `SystemList::add`, `SystemAccess`, `exclusiveOnly`; `contentRotation` (`content/ContentConvert.h`:
the yaw quaternion from the TrigTable half angle, no libm); `terrainSurfaceDouble` (`core/math/TerrainSurface.h`);
`kHeightUnit`, `chunkOrigin` (`core/math/ChunkId.h`); `ScenarioWorld`, `ScenarioList`, `ScenarioOptions`; `Profiler`
scopes and counters; `WorldApi::worldStatus`.

## Decisions

- **P1 Two parts.** S28a is testable without vehicles and holds the engine mechanism; S28b holds the vehicle API, the
  only game port and the local benchmark. One PR would exceed 80 files and mix a CMake change of every CI job with a
  tech-demo port.

- **P2 CMake: Jolt is part of every engine build.**
  - `SAIGA_WITH_JOLT` defaults to the value of `SAIGA_MODULE_ENGINE` (ON by default); `Dependencies_jolt.cmake` is
    included when `SAIGA_WITH_JOLT AND ((SAIGA_MODULE_ENGINE AND MODULE_VULKAN) OR SAIGA_BUILD_SAMPLES)` (an explicitly
    set option cannot be told from a cached default), so AGENTS.md's core-only Eigen recipe (Vulkan off, no samples)
    does not download or build Jolt; `Dependencies_engine.cmake` sets
    `MODULE_ENGINE` only with `JOLT_FOUND`, and **fails the configure** (`message(FATAL_ERROR "The engine module
    needs Jolt: configure with -DSAIGA_WITH_JOLT=ON, or -DSAIGA_MODULE_ENGINE=OFF")`, user decision 4) when
    `SAIGA_MODULE_ENGINE` is ON, the engine's other dependencies are there (`MODULE_VULKAN`) and Jolt is off or was
    not found. A build directory configured before S28 has `SAIGA_WITH_JOLT=OFF` cached and gets this error once
    instead of silently losing the engine; the core-only Eigen recipe (Vulkan off) is unaffected. The option text becomes "Download and build the Jolt physics
    library (FetchContent): required by the engine module, used by the physics samples".
  - Jolt options in `Dependencies_jolt.cmake` (`CACHE` defaults, overridable, except `USE_ASSERTS`, a normal variable
    so it follows `SAIGA_ASSERTS` on every configure; Jolt requires CMake 3.20, CMP0077 is NEW): `DOUBLE_PRECISION ON` (§9.1),
    `CROSS_PLATFORM_DETERMINISTIC OFF` (P10), `USE_ASSERTS ${SAIGA_ASSERTS}` (Jolt's asserts follow saiga's; the
    handler prints and aborts like `SAIGA_ASSERT`), `DEBUG_RENDERER_IN_DEBUG_AND_RELEASE OFF`,
    `PROFILER_IN_DEBUG_AND_RELEASE OFF`, `ENABLE_OBJECT_STREAM OFF` (no debug drawing, Jolt profiler or serialization is
    used; less to compile; with both options OFF Jolt defines neither `JPH_DEBUG_RENDERER` nor `JPH_PROFILE_ENABLED`
    in any configuration, `Jolt.cmake:914-930`), `GENERATE_DEBUG_SYMBOLS OFF` (the build type's flags decide; Jolt's own `/Zi` would write
    a shared PDB that ccache cannot cache on MSVC), the existing static / PIC / warnings / MSVC runtime / LTO / GPU
    settings unchanged. The ISA options keep Jolt's defaults (SSE4.2, AVX, AVX2, FMA, F16C, LZCNT, TZCNT): Jolt and the
    physics sources require an x86-64-v3 CPU (the Steam Deck and the CI runners qualify), and this minimum is
    **enforced** (user decision 3): `Dependencies_jolt.cmake` refuses ISA options below AVX2 on x86-64
    (`FATAL_ERROR` if `USE_AVX2` is OFF), and `physics/CpuCheck.cpp` (in the main engine sources, compiled
    without AVX, so the check itself cannot fault) checks the CPU (`__builtin_cpu_supports` on GCC / Clang, `__cpuid` / `_xgetbv` on MSVC: AVX2, FMA, BMI1, LZCNT,
    F16C and OS support of the YMM state) and aborts with "saiga_engine needs an x86-64-v3 CPU (AVX2)" otherwise. It
    must run before Jolt's static initializers (12 objects of `libJolt.a` have `.init_array` entries with VEX code,
    e.g. `Vec3.cpp`), so it is a load-time initializer of higher priority: `__attribute__((constructor(101)))` on
    GCC / Clang, `#pragma init_seg(lib)` on MSVC; the World constructor calls it again (a no-op after the first run).
    **Windows with Ninja:** `Jolt.cmake:970` applies `/arch:AVX2` and the `JPH_USE_*` definitions only when
    `CMAKE_VS_PLATFORM_NAME` is `x64`, which only Visual Studio generators set; the CI job uses Ninja, so Jolt would
    build as SSE2. `Dependencies_jolt.cmake` therefore adds `target_compile_options(Jolt PUBLIC /arch:AVX2)` and the
    `JPH_USE_*` definitions of the x86-64-v3 set itself for MSVC on x64 with an empty `CMAKE_VS_PLATFORM_NAME`, and
    `JoltRuntime.cpp` has `#if defined(_M_X64) || defined(__x86_64__)` → `#ifndef JPH_USE_AVX2 #error`, so a build
    that misses the flags fails. **COMDAT copies:** the physics objects emit AVX2-encoded copies of inline and
    template functions of std, tiny-eigen and saiga headers, and the linker may pick them for the whole library;
    that is allowed under the enforced minimum (the CPU check runs first), and the results are equal because the
    physics sources compile with `-ffp-contract=off` (no FMA contraction; plain SSE and AVX arithmetic round
    identically). Non-x86 targets (ARM64: Jolt's NEON path) are not
    affected; a test checks that the check passes on the CI CPU.
  - The download becomes the release tarball (`URL https://github.com/jrouwe/JoltPhysics/archive/<commit>.tar.gz`,
    the same commit e77f1755) with `URL_HASH SHA256=<computed in step 1>` and `DOWNLOAD_EXTRACT_TIMESTAMP TRUE` (CMP0135; the keyword exists from CMake 3.24, saiga allows 3.22.1: passed only
    `if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)`)
    instead of a full git clone with history
    (`GIT_SHALLOW FALSE` today; every CI job downloads it at configure); `FETCHCONTENT_SOURCE_DIR_JOLTPHYSICS` keeps
    working for offline builds (AGENTS.md).
  - `set_target_properties(Jolt PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)` (Jolt's symbols
    stay inside `libsaiga_engine.so`, as glslang's inside `saiga_core`; `JPH_EXPORT` is empty for a static Jolt) and
    `DISABLE_PRECOMPILE_HEADERS ON` when `CMAKE_CXX_COMPILER_LAUNCHER` is set (ccache does not cache translation units
    that use a precompiled header; measured cost of a cold build without PCH in step 1). Jolt adds `/MP` to its MSVC
    flags (`Build/CMakeLists.txt:158`, unverified against ccache): step 1 checks the Windows job's ccache hit rate on
    its second run and strips `/MP` from the target if it defeats the cache.
  - Shared saiga (all three CI jobs, incl. Windows MSVC with `SAIGA_BUILD_SHARED=ON`): the static, position-independent
    `Jolt` is linked privately into `saiga_engine` (P3); `saiga_engine.dll` exports nothing of Jolt. Static saiga
    (`SAIGA_BUILD_SHARED=OFF`): `install(TARGETS Jolt EXPORT ${LIB_EXPORT} ARCHIVE DESTINATION ${INSTALL_LIB})` (the
    archive only; no Jolt headers are installed because no installed header includes them), which the scratch test
    showed is what the export set needs. Decided instead of requiring shared libraries: the static configuration
    configures today and should keep doing so.
  - CI: no workflow change is required (every job that builds the engine now builds Jolt because of the default). The
    jobs' configure output gains `Package Jolt ... Yes`; the existing `grep -q "define SAIGA_USE_ENGINE"` checks that
    Jolt was found. Build-time impact: about 1 min CPU per cold Linux job and 2-3 min on Windows (estimated from the
    local measurement; recorded in Results), near zero with a warm ccache (PCH off). The Clang job now also builds
    `sample_vulkan_jolt` with `-Werror` (P3 makes Jolt's include directory a system directory).

- **P3 Jolt is confined to the physics sources.** `src/saiga/engine/physics/*.cpp` are compiled as an object library
  `saiga_engine_physics` (`add_library(... OBJECT)`, PIC, `SAIGA_DLL_EXPORTS` and `saiga_engine_EXPORTS` (CMake
  defines the latter only for the shared target's own sources; without it `export.h:56-60` makes `SAIGA_ENGINE_API`
  dllimport in the physics sources and the MSVC DLL build fails at `/WX`), the engine's private flags and include
  directories, `target_link_libraries(saiga_engine_physics PRIVATE Jolt ${ENGINE_TARGETS})`), whose objects are part
  of `saiga_engine` (`target_sources(saiga_engine PRIVATE $<TARGET_OBJECTS:saiga_engine_physics>)`), and `saiga_engine`
  links `$<LINK_ONLY:Jolt>` privately. So only the physics translation units get Jolt's definitions
  (`JPH_DOUBLE_PRECISION`, ...), its include directory (as `SYSTEM`: `INTERFACE_SYSTEM_INCLUDE_DIRECTORIES` set on
  `Jolt`, so `-Werror` / `/WX` do not apply to Jolt's headers) and its ISA flags; every other engine source keeps the CI
  codegen (no AVX2, no FMA contraction, which matters for the exact double conversions of R-CONTENT-1). The physics
  sources also get `-ffp-contract=off` (GCC / Clang; MSVC's default `/fp:precise` does not contract): inline and
  template functions of saiga headers that they emit as weak symbols must not be FMA-contracted copies the linker could
  pick for the whole engine; content code does not call into `physics/` and keeps its own lint. `ENGINE_SRC`
  excludes `physics/*.cpp` from the main glob. Every physics `.cpp` starts with `#ifndef JPH_DOUBLE_PRECISION #error`.

- **P4 Where Jolt types may appear.** Public headers (`physics/PhysicsWorld.h`, `PhysicsTypes.h`, `CollisionAssets.h`,
  the components) contain no Jolt type (pimpl). Jolt types appear in `physics/*.cpp` and in the private headers
  `physics/internal/*.h`, which only those `.cpp` files include; the root `install(DIRECTORY ...)` excludes
  `engine/physics/internal`. A lint test (`PhysicsLint.JoltOnlyInPhysics`, `tests/test_engine_physics.cpp`) scans
  `src/`, `samples/games/` and `tests/` and fails on `#include <Jolt/` or `physics/internal/` outside
  `src/saiga/engine/physics/`. §5.2 rule 2 is amended ("only in `.cpp` files" → "only in `engine/physics/*.cpp` and
  `engine/physics/internal/`"): several translation units (world, terrain, compound cells, vehicles) need the same
  Jolt glue.

- **P5 Job system: Jolt's own `JobSystemThreadPool`, not a `JobPool` adapter.** `PhysicsWorld` creates
  `JPH::JobSystemThreadPool(cMaxPhysicsJobs, cMaxPhysicsBarriers, workerThreads - 1)` lazily (the caller participates
  in Jolt's barrier, so the total equals `WorldSetup::workerThreads`), `JobSystemSingleThreaded` for 1 thread, and
  follows `World::setWorkerThreads` (`SetNumThreads`). Reasons: (1) the physics system is exclusive (S26c): while Jolt
  runs, the frame `JobPool`'s workers are idle (blocked on its condition variable), so two thread sets never compete;
  (2) a `JobSystemWithBarrier` adapter needs a non-blocking submit with dependency-driven re-queues on `JobPool`, whose
  design is one `parallelFor` job at a time with serialized callers (§8.5); adding a task queue to the core pool for
  one consumer is more risk than Jolt's tested pool; (3) Jolt's pool sleeps on a semaphore when idle. Cost: a second
  set of idle threads per World that has physics (none for the many test worlds without bodies: created on first use).
  §8.5 and R-PAR-1 are amended (Jolt jobs on Jolt's pool, sized by the world's worker count); the S26c plan's remark
  that S28 adds a submit/wait API to `JobPool` is void (a DAG executor would add it with its own consumer).
  `PhysicsConfig::jobThreads` (0: follow the world's worker count) sizes Jolt's pool independently when set (P10's
  fallback).

- **P6 One `JPH::PhysicsSystem` per space, created on first use.** A space gets its system when it gets its first body,
  terrain collider, floor plane or static collider. `PhysicsConfig` (in `WorldConfig::physics`) sets the capacities
  (`maxBodies` 65536, `maxBodyPairs` 65536, `maxContactConstraints` 16384), gravity, `collisionSteps` (1) and the
  temp allocator (16 MiB, one per World, lazily). Object layers: `NonMoving` (static and frozen bodies, terrain, floor,
  cells), `Moving` (dynamic and kinematic), `Character` (reserved for S29), `Trigger` (sensors: contacts only); broad
  phase layers `NonMoving`, `Moving`. The Jolt process state (default allocator, `Factory`, `RegisterTypes`, the
  trace and assert handlers) is initialized once per process (`std::call_once`, never torn down: one copy of Jolt in
  `saiga_engine`, §5.2).

- **P7 Bodies are entities with `Collider` + `RigidBody`, on the host.** Created and destroyed from the structural log
  (the physics consumer reads it at the start of phase 5: adds in log order, removals incl. `unloaded`), never at load
  time: a loaded world's `save()` equals the loaded bytes (the save/load variant's check) and the bodies appear in
  the first phase 5 after the load with the saved velocities. The entity -> body table is internal (a vector by
  entity index with the generation); the design's `RigidBody::body` field is dropped (a field outside `visit` is lost
  by every copy path: saves, replication, entity groups; a design-doc amendment). `Collider` is immutable while the
  body exists (a change is `remove<Collider>` + `add<Collider>`). Children: a child with `Collider` + `RigidBody` must
  be `Kinematic` (another type: no body, one log line per entity). After the write-back of the roots (algorithm step 6)
  a child body is set directly (`SetPositionAndRotation`, no `MoveKinematic`) to its root's new pose composed with its
  `LocalTransform` chain, i.e. the pose `transformSystem` will write in phase 6; children are exempt from P8's move
  detection (their `Transform` is written by phase 6 every step). Their contacts are those of a body that teleports,
  which is enough for S28 (no consumer pushes against a child). Client-owned roots get a kinematic body on the host whatever their type,
  moved to the pose `ownerPoseSystem` wrote (§13.3). Clients create no bodies in S28 (proxies are S29); `Collider` is
  `Replicate::HostReliable` (clients centre their collision sets on it, P12) and `RigidBody` is `Replicate::Never`
  until S29 (no client consumer; sending both velocities of every active body each step would cost bandwidth for
  nothing; S29 decides its proxies' mode, §11 derives proxy velocities from the interpolation buffer).

- **P8 Motion state follows components.** At the start of phase 5, per body in entity-index order: the body's space
  follows `Transform::space()` (a moved entity leaves one system and enters the other with its velocities); a pose that
  differs from the pose physics last wrote is a game move (the "last written pose" is the value read back from
  `Transform` after the setters, i.e. Jolt's float rotation widened to double and re-normalized by the setter, so an
  untouched body compares equal and can sleep): dynamic bodies are set there (`SetPositionAndRotation`,
  activated), kinematic bodies move there with `MoveKinematic` over the step (a `teleport()` sets the pose directly);
  `RigidBody` velocities that differ from the last written ones are pushed. Other `RigidBody` fields are compared with
  the values the body was created or last updated with and applied in place: `type` (`SetMotionType`, the body is
  created with `mAllowDynamicOrKinematic`), `mass` (new `MassProperties`: Jolt computes the shape's inertia scaled to the
  mass, `EOverrideMassProperties::CalculateInertia` with `mMassPropertiesOverride.mMass`), damping and `gravityFactor`
  (`MotionProperties` setters), `continuous` (`SetMotionQuality`); `Collider` stays immutable (shape changes are
  remove + add). `PhysicsWorld::addImpulse(e, J)` is
  `linearVelocity += J / mass` on the component and `setVelocity` writes it (Jolt's centre-of-mass impulse is exactly
  that velocity change), so a declared system calls them with `writes<RigidBody>()` and needs no physics resource.
  **Frozen and held bodies**: a body whose entity is not `Simulated`, or (streaming worlds) whose bounds touch a chunk
  without a built collider, is switched to `EMotionType::Static` (created with `mAllowDynamicOrKinematic`) and back,
  in entity order; its velocities stay in `RigidBody` (§11, and the "host bodies there stay frozen" rule of §12.3). A
  frozen vehicle keeps its `VehicleConstraint`, disabled (`SetEnabled(false)`) while frozen (S28b).
  After the step, the dynamic bodies that were **active before the update** (a body that falls asleep during the
  update still writes its last pose) write `Transform` (setters) and `RigidBody` velocities in entity-index order
  (never in `GetActiveBodies()` order, which is not deterministic). Kinematic bodies moved by pose (`MoveKinematic`,
  incl. client-owned roots) write no pose back (their `Transform` is the game's or the owner's); their move detection
  compares `Transform` with the last kinematic target, so a platform held at one pose is not moved and can sleep.

- **P9 Contacts: begin events per entity pair.** Jolt reports `OnContactAdded` / `OnContactRemoved` per body pair
  *and sub-shape pair* (`ContactListener.h:75`): every height-field triangle and every compound child is its own
  sub-shape (a review run of 200 boxes gave 7453 `OnContactAdded` calls), and a body going to sleep gets
  `OnContactRemoved` (`:104-105`). So the listener does not emit Jolt's callbacks; it records them (mutex-protected
  vectors of added `(SubShapeIDPair, the two bodies' user data, the first manifold point and normal)` and removed
  `SubShapeIDPair`s; `OnContactRemoved` may not touch bodies, so a removal's key is looked up in a map
  `SubShapeIDPair → key` filled when the pair was added). After the update the physics system keeps a **touching set
  per pair key** (entity a, other = entity b or a collider key: kind `Terrain` / `Floor` / `Cell` / `SetupStatic` +
  `ChunkId` + cell index; sorted map of key → set of sub-shape pairs) and applies the step's records as one batch:
  - all adds are inserted (idempotent), then all removes are applied. A removal counts as **sleep-caused** only if,
    after the update, both bodies still exist and *no* body of the pair is active (a static partner is never active,
    so a box leaving the terrain is a real removal; review round 2 saw removals with `boxActive 1 groundActive 0` on
    every bounce); such pairs are marked "retained asleep" instead of erased. After the first update in which a body
    of a retained pair is active again, retained pairs that were not re-added in that update are erased (the partner
    left while it slept).
  - An event is emitted when a key's set was empty before the batch and is non-empty after it (a sliding box's
    "added 1, removed 2" in one step stays one contact), so a resting stack emits nothing when it wakes and a bounce
    (leave, land again) emits a second event.
  - Removing a body erases its keys directly.
  - `PhysicsConfig::collisionSteps` must be 1 in S28 (validated): with one collision step a sub-shape pair cannot be
    both added and removed in one `Update`, so the batch order is exact.
  - `Update`'s error result (body pair, manifold or contact constraint buffer full) and a full `maxBodies` are counted
    (`PhysicsStats::overflows`) and logged once per kind; the scenarios assert 0 (which contacts Jolt drops then would
    depend on the thread count). The events of a step are sorted by the total key (entity
  index a, entity index b or the collider key) with `a.index < b.index` (world colliders sort after entities as b) and
  emitted as `ContactEvent {a, b, point (the first manifold point of the smallest `SubShapeIDPair` added for the key in this batch, world coordinates),
  normal (from a to b)}`; readable in the next step (phase 2 delivers it to both game objects; `deliver` skips
  `Entity{}`). Sensors (`CollisionLayer::Trigger`) produce the same event. "Still touching" is a query (S29 adds ground
  contacts for characters). **Re-emission (documented in §9.3):** the touching sets are derived state; they start empty after
  a load, a chunk reload of the entity, an unfreeze (Static → Dynamic) and a rebuild of the collider it touches, so a
  resting contact fires once more there. `contact_reaches_game_object` counts the first contact, not the total, and the
  save/load variant compares only state, not contact counts.

- **P10 Determinism.** `CROSS_PLATFORM_DETERMINISTIC` stays OFF: only scenarios must be reproducible, with one binary
  (§8.6, §20); host and clients never need equal physics (clients receive poses). Jolt is deterministic for the same
  binary and the same API call order; the engine calls it in a fixed order (log order, entity order, `ChunkId` order
  for colliders, `SpaceId` order for updates, sorted contacts, sorted query results). `compareSchedules` is on by default and runs the second repeat run at `max(3, threads)` threads
  (`tools/ScenarioRunner.cpp:219-226`), so every repeat variant with bodies compares Jolt at 1 and 3 threads whether or
  not `varyThreads` is set. Review round 1 measured it: 200 boxes on a height field for 600 steps with
  `JobSystemSingleThreaded` and pools of 3 and 8 threads give an identical state hash, so thread-count independence is
  the tested expectation (`ThreadCountIndependent`). Fallback if a scenario differs (Risk 2):
  `PhysicsConfig::jobThreads`, which `ScenarioWorld` pins to 1, decouples Jolt's pool from `workerThreads` (turning
  `varyThreads` off would change nothing).
  The save/load variant runs without `strictContinuation`: body IDs, sleeping and contact caches start fresh after a
  load (§11), so the checks use tolerances; the bytes check (load then save) is exact (P7).

- **P11 Terrain colliders: one `HeightFieldShape` per chunk, exact samples, patched in place.**
  - Samples: the chunk's closed `(N + 1)^2` grid (N = 256 / baseSpacing; borders shared with the neighbours) from the
    `ChunkBase` heights plus the deltas (`terrainSample`), as floats relative to the chunk's reference height `ref`
    (the minimum height of the base): `(h - ref) * kHeightUnit` is exact in float (|h - ref| < 2^24 units, a
    power-of-two scale). The body sits at `(chunkOrigin.x, ref * kHeightUnit, chunkOrigin.z)` in double (`RVec3`),
    the shape's scale is `(baseSpacing, 1, baseSpacing)`, offset 0: positions are exact in double, the shape stays
    local.
  - The diagonal matches §12.2 without a rotation (verified above); the CI test of P17 checks it on saddle cells.
  - `mBlockSize = PhysicsConfig::terrainBlockSize` (4), `mBitsPerSample = terrainBitsPerSample` (**16**, decided by
    review round 1's measurement, below): 257 samples are
    padded to 260 by Jolt with `cNoCollisionValue` (no triangles beyond the chunk), so the border samples 256 lie in a
    patchable block. `mMinHeightValue = min - margin`, `mMaxHeightValue = max + margin` (relative to `ref`) with
    `margin = SpaceTemplate::terrainEditMargin` (64 m). Quantization bound (the accuracy test uses it): per block
    `(blockMax - blockMin) / (2^bits - 1)` plus the shape's 16-bit step `(max - min + 2 margin) / 65534`, plus 1e-4 m
    float error; about 0.1 mm at 16 bits on steep 1 m terrain. Memory: about 200 KB per 1 m chunk at 16 bits (132 KB
    at 8), build about 1.7 ms per 1 m chunk either way (review measurement, Jolt asserts off; CI's asserts add to it).
  - Edits (P13) patch with `SetHeights` on the block-aligned rectangle that contains the changed samples grown by one
    block on every side (exact values from `terrainSample` for the whole rectangle). Jolt re-quantizes the one-block
    ring on the negative sides from its decompressed values on every call, so that ring drifts with the quantization
    step per patch; review round 1 measured 600 patches of one 5 x 5 area on steep 1 m terrain: 8 bits grown by one
    block 1.6 cm → 18 cm, grown by two blocks 1.6 cm → 2.8 m, **16 bits 0.1 mm → 0.1 mm**. Hence 16 bits; the
    600-edit test `RepeatedEditsDoNotDrift` checks the bound after the edits. Then `NotifyShapeChanged` and `ActivateBodiesInAABox` over the patched box. A changed value
    outside the shape's range (the edit margin exhausted) or a rectangle covering more than half of the chunk rebuilds
    the chunk's shape synchronously (`SetShape` with a new shape); counted as `terrainRebuilds`.
  - Bit depth: 16 bits (a deviation from the design's 8, which drifts under patches; §11 amended).

- **P12 Which chunks have colliders (streaming and not).**
  - **Streaming worlds**: `PartColliders = 8` through `ChunkResidency::addPart` on every peer: wanted for a chunk of a
    space with terrain, or with tier-1 slots that have collision assets, or with static parts with collision assets
    (`PhysicsConfig::terrainColliders` false turns it off for worlds that never use physics). The request snapshots the
    chunk's modification state on the main thread (`TerrainEditStore::freeze(chunk, FrozenTerrain&)`, the existing
    shared snapshot of the closed sample range incl. border samples, `terrain/TerrainEditStore.h:126-133`; its terrain
    sequence; its tombstone set; the effective placement version; a copy of `staticList(chunk)`, whose cache is
    mutable and main-thread only, `content/GenerationPipeline.h:207,216`) and submits a pool job (the chunk's priority) that gets the
    `ChunkBase` and `ChunkPlacement` through its `ContentSource` (cached; D8's in-flight rule) and builds the shapes
    from base + snapshot (height field and compound cells; Jolt shapes are reference counted and may be created off the
    main thread; the y of `ReSnapOnEdit` instances is computed in the job from the frozen deltas with the same
    surface rule as `World::tierOnePosition`, which is main-thread only). While the job is pending, the chunk's
    pending entry accumulates the union of the `terrainChanged` boxes that touch it and a "record changed" flag (the
    edit store keeps no history). `done()` on the main thread (phase 7) first checks the request token: each request
    gets a per-chunk token, erased by `drop` and by the reset paths, so a late result of an unloaded or reset chunk is
    discarded instead of adding the old job's bodies (the residency drops late deliveries only in its own bookkeeping,
    after the part's completion ran, `ChunkResidency.cpp:571-575`). Then it adds the bodies and applies what changed
    since the request (§12.3: "applied together with the chunk's modification state as it is at that moment"): the
    accumulated box is patched (P11's rebuild rule applies), a set record flag rebuilds the chunk's cells (G6's
    "results apply when ready; edits never wait"). So a chunk edited earlier or loaded from a save gets its deltas in
    the job. **Clients:** parts are requested with the chunk (`requestParts`, `ChunkResidency.cpp:126-155`) and the
    modification gate acts only on promotion (`:624`), so on a client the job normally starts before the chunk
    snapshot arrives; the snapshot's deltas then reach the collider as a main-thread patch (or a synchronous rebuild
    when they cover more than half of the chunk), counted in `PhysicsStats::patches` / `rebuilds` and accepted for
    S28 (the gate still holds the chunk's promotion until the snapshot, so a client never treats it as ready
    earlier). Synchronous mode builds inline. `drop` removes the bodies. **Reset paths:**
    `ChunkResidency::dropAll()` does not call the parts' `drop` (`streaming/ChunkResidency.cpp:822-841`); it runs at a
    load (`save/WorldLoad.cpp:1186`), at `replaceGeneration` (`world/World.cpp:284`) and at a client `Resync`
    (`net/Replication.cpp:2483`), but only in streaming worlds (the load's early return for `!config.streaming`,
    `WorldLoad.cpp:1174-1183`; `if (w.streaming())` at the Resync). `PhysicsWorld::resetColliders()` removes every
    chunk collider and cell, invalidates all request tokens, clears the collision sets and the contact sets of P9. It
    is called **unconditionally (streaming or not) and before the path changes the terrain state** on all three paths
    (before `clearReplicatedChunkState` at the Resync, `Replication.cpp:2476`, and before the load's terrain changes),
    so nothing is patched only to be discarded and the load's `complete(120)` after `dropAll`
    (`WorldLoad.cpp:1186-1189`) builds the new colliders afterwards. Additionally `ResidencyPartInfo` gains a
    `reset` callback that `dropAll()` calls for every part (the collider part's is a no-op after `resetColliders`,
    and it keeps future parts correct). Tests cover the load, `Resync` and `replaceGeneration` paths, streaming and
    non-streaming. So arrivals, complete points,
    the client's mover hold and loading screens wait for colliders as §12.3 and §12.4 state. Clients build them too
    (queries, S29's characters), gated like every part by the client's modification gate.
  - **Worlds without streaming** (nothing is resident there): a **collision set** per space owned by `PhysicsWorld`,
    centred, on the host, on the roots with a non-static `RigidBody` (S29's characters are such bodies) and, on a
    client, on the replicated roots with a `Collider` plus the client's own players (`RigidBody` is not replicated in
    S28, P7): chunks within
    `PhysicsConfig::requiredMargin` (32 m) of a centre body's bounds are required and built synchronously at the start
    of phase 5 (in `ChunkId` order) if missing; chunks within `prefetchRadius` (192 m) are prefetched as pool jobs
    (inline with the World's synchronous mode, `setStreamingSynchronous`, which `ScenarioWorld` sets on every world, so
    scenarios stay reproducible); chunks beyond `prefetchRadius + 64` m of every centre are dropped. Static bodies
    and players without bodies are not centres on the host, so worlds without physics (most tests, `game_world`) build
    no colliders and evaluate no chunk bases. **Roles:** the physics system of phase 5 runs on both roles: on a client
    it consumes the log for centres, maintains the collision sets and builds and drops colliders, and skips bodies, the
    update and contacts; collider patches (P13) and the residency part's deliveries (phase 7) are role-independent. So
    client raycasts hit the terrain in streaming and non-streaming worlds (racing `--coop`), and `ClientMessagePatches`
    runs on both setups. Without a replicated `RigidBody`, a client centres on every replicated root with a `Collider`,
    static ones too, so in a non-streaming world a client may build colliders where the host builds none (accepted:
    non-streaming worlds are small; S29's proxies replicate the motion type and narrow it).
  - **Terrain-less spaces** (flat and enclosed, `terrainHeight` = 0): one static `PlaneShape` at y = 0 with the
    space's half extent, so the collision floor equals `terrainHeight` everywhere (§12.2, §12.4). Enclosed spaces
    collide additionally with the static parts of their authored prefabs (P14).

- **P13 Edit patches are synchronous and every peer patches.** `World::onTerrainChanged` calls
  `PhysicsWorld::terrainChanged(space, box)` (load changes too): every built chunk collider whose closed range
  intersects the box is patched in the requesting step (at the phase flush, or at once between steps), on the host
  and on clients, before the step continues: an edit on a chunk corner patches the four chunks (the shared border
  samples in each) and rebuilds none. `TerrainEditedEvent` and the re-snap queue are unchanged. Tier-1 `ReSnapOnEdit`
  instances in the box grown by one sample change their y: the compound cells containing them are rebuilt in the same
  call (P14). A rebuild of a pending collider (job in flight) is not needed: its result is patched when applied (P12).
  The patch cost counts in the edit's time (`terrain_edit_ms` of the terraforming benchmark).

- **P14 Compound colliders of tier 1 and prefab static parts.** Per chunk a grid of `cellsPerChunkSide`^2 cells
  (8 x 8 of 32 m); each non-empty cell is one static body with a `StaticCompoundShape` of its sub-shapes. Sources:
  - tier-1 instances of the chunk's placement at its effective version, without tombstones, of slots that are not
    `Cosmetic` (§17.9), whose mesh name (`GeneratorSlot::meshes[meshSlot]`) has a collision asset of the same name;
    pose from the instance's integers (x, z in 1/256 m, y in height units or `tierOnePosition` for re-snapped ones,
    yaw by `contentRotation` (the TrigTable half angle), uniform scale `scale / 1024` as a `ScaledShape`);
  - static parts of the plan (`staticList(chunk)`) whose mesh name has a collision asset (enclosed spaces' authored
    geometry, the ruins of flight).
  A tombstone (`onRecordChanged`) rebuilds the cells that held the removed keys (diff against the tombstones the cell
  was built with); a re-snap rebuilds the affected cells (P13). A chunk's cells also store the placement version they
  were built with: `onRecordChanged` also fires for version changes (`world/World.cpp:1162-1163`, a client record
  message, a load, S27d's retirement) while the residency leaves the added parts done
  (`ChunkResidency::checkVersions`, `:461-482`), so `recordChanged` and the delivery check rebuild all cells of the
  chunk when the effective version differs. The choice `StaticCompoundShape` vs
  `MutableCompoundShape` is measured in S28a through `PhysicsConfig::mutableCells` (default false; the benchmark
  binary cannot use Jolt directly, P4) (`test_engine_physics_benchmark`, 10^4 boxes per chunk: ray and sphere
  query cost, cell rebuild cost) and the faster for queries is kept, as §11 asks; the default and the expectation is
  static (it has a bounding tree; rebuilds of a 32 m cell are small). The mapping "mesh name = collision asset name"
  needs no change of slots or prefabs; a game that wants another shape registers the asset under the mesh's name.
  **Collision hash (R-CONTENT-1):** slot mesh names are presentation data, not hashed (`content/Generator.h:33-40`),
  and the asset list is not in GENR or the content hashes, yet host and clients must agree on their colliders. The
  hash follows the `farHash` pattern of S27b, so the "newer client joins an older host" rule of
  `net/JoinCheck.cpp:84-101` keeps working: `collisionHash(slotPrefix, versions)` is FNV-1a over the `addStatic`
  placements with their assets and, for the given slot table prefix and generator versions, the sorted slot and
  static-part mesh names that resolve to an asset with that asset's integer data, plus `terrainBitsPerSample` and
  `terrainBlockSize` (they change the collision surface; `cellsPerChunkSide` and `mutableCells` do not). The host
  sends its value in the generation info of `JoinAccept` / `Resync` (`net/GenerationInfo`); the client recomputes it
  over the host's slot prefix and versions (the pins it adopts, `adoptablePins`, `:124-140`) and refuses to join on a
  mismatch with `JoinReject::CollisionMismatch` (checked after the generation pins in D5's order). Protocol version 4.
  It is not saved: colliders are derived, and a save loads with the assets of the running build. Files:
  `net/JoinMessages.h/.cpp`, `net/JoinCheck.cpp`, `net/GenerationInfo.*`, `net/Replication.cpp`; implemented in
  step 5 with its test `CollisionHashMismatchRejected` in `test_engine_physics_content`;
  `tests/test_engine_retired_versions.cpp:715` (`EXPECT_EQ(kProtocolVersion, 3u)`) becomes 4.

- **P15 Collision assets come from the setup, with the World.** `WorldSetup::collisionAssets` becomes
  `void (*collisionAssets)(CollisionAssetList& list, const World& world)` (deviation from §7.9's
  `(CollisionAssetList&)`: a game builds its assets from its context or data files, as `renderAssets` does; the racing
  track mesh comes from `RacingContext`). Called once at the end of the World constructor after `renderAssets`.
  `CollisionAssetList::add(const char* name, const CollisionMeshData&)` registers a named asset (parts: box, sphere,
  capsule, cylinder, convex hull, triangle mesh; integer vertices and extents in `kHeightUnit` = 1/1024 m, R-CONTENT-1:
  exact conversion to float by a power-of-two scale); `addStatic(SpaceId, const char* name, const Vec3& position,
  const Quat& rotation)` places setup geometry (a level, a track) as a static body in every World of the setup, on
  every peer, never saved (like the context). Validation at construction (fatal in every build, naming the asset):
  unique non-empty names, finite extents > 0, valid indices, at most 2^20 triangles, a static placement only of a
  known asset; a `Collider::mesh` naming an unknown asset or a triangle mesh on a dynamic body gives no body and one
  log line per entity (data errors are not fatal at run time).

- **P16 Queries and the physics resource.** `raycast` and `overlapSphere` read Jolt only through
  `NarrowPhaseQuery` with all-hit collectors whose results are sorted ((fraction, kind, entity index, sub-shape) for
  rays; entity index for overlaps, entities only), so results do not depend on Jolt's broad-phase order. Queries are
  const and allowed in any phase and in declared systems with `SystemAccess::reads(SystemResource::Physics)`
  (validated like the other resources); nothing mutates Jolt during a level (bodies, patches and builds happen in the
  exclusive physics system, at flushes and in phase 7). Before the first phase 5 after a spawn the new body is not
  there yet (documented).

- **P17 Tests verify the surface rule and the corner edit in CI.** `PhysicsTerrain.DiagonalMatchesSurfaceRule`
  (saddle cells whose two possible diagonals give heights 1 m apart: raycasts at points on both sides of the diagonal
  equal `terrainSurfaceDouble` within the bound) and `PhysicsTerrain.CornerEditPatchesWithoutRebuild` run in every CI
  job (stage table).

- **P18 `ownerImpulse` for host-owned roots in S28, client-owned in S29.** `World::ownerImpulse(e, J)`: host only; for
  a host-owned root `physics().addImpulse(e, J)`; for a client-owned root it is refused (assert, a log line in release)
  until S29, where owners simulate their own bodies (the character movers) and the `OwnerCommand` kind exists to
  apply it. In S28 no owner simulates a body, so the client branch would deliver to nothing.

- **P19 Wheeled vehicles in the engine (S28b).** Jolt's `VehicleConstraint` with a `WheeledVehicleController` behind
  the engine component `WheeledVehicle` (settings, input, written-back state; `Saved`, `Replicate::Never`): settings
  per wheel (position, radius, width, suspension min / max length, frequency, damping, max steer angle, brake and
  hand-brake torque, driven) and per vehicle (engine torque, rpm range, gear ratios, reverse ratio, differential ratio,
  anti-roll stiffness, max pitch / roll angle); input `forward, right, brake, handBrake` (written by the game in
  phase 4); state (engine rpm, gear, per wheel angular velocity, rotation angle, steer angle, suspension length,
  contact) written back after the step and restored when the constraint is created (load, chunk reload), so a loaded
  car keeps its gear and wheel spin. The constraint is created with the body (an entity with `Collider`, `RigidBody`
  `Dynamic` and `WheeledVehicle`), its collision tester casts cylinders against `NonMoving` and `Moving`. Changed
  settings: `remove` + `add` of the component. Vehicles are host-owned (§13.3), so only the host steps them.

- **P20 The racing demo on Jolt (S28b).** The car is `Collider` (the chassis box, centre of mass lowered by
  `rollCenterDepth`) + `RigidBody` (`Dynamic`, `mass`) + `WheeledVehicle` (from `VehicleParameters`, version 2 with
  Jolt's parameters, `data/racing/vehicle_parameters.json`); `vehicleSystem` (phase 4) maps `VehicleControls` to the
  vehicle input; a new `vehicleVisualSystem` (phase 5, after the engine's physics system, host) copies the wheel state
  into `VehicleState` (`spin`, the applied `wheelCenter` / `wheelRadius`, `contact`, `steerAngle`, and the body's `velocity` /
  `angularVelocity` for the driver model and clients; still `Replicate::Host` for the clients'
  wheels) and updates `upsideDown`; `lapTimerSystem` moves to phase 5 after it (the pose changes in phase 5 now). The
  track is a collision asset "racing/track" built from the track surface mesh (one builder `Track::surfaceMesh`
  shared with `RacingRender`, vertices quantized to 1/1024 m relative to the track's start) placed with
  `addStatic`; off the asphalt the car drives on the terrain height field (racing's world has no streaming: P12's
  collision set around the cars). The transitional `Vehicle` model is removed (§18.4's table: done). The scenario
  numbers (`accelerates_on_track`, the AI's 61.57 s lap) are re-recorded; the AI's `DriverModel` is retuned only if it
  no longer completes a lap.

## API (public headers; sketches become [exists] in the design doc)

```cpp
// engine/physics/PhysicsTypes.h
enum class MotionType : uint8_t { Static, Kinematic, Dynamic, Count };            // Count: EnumNames (Visit.h)
enum class ShapeType : uint8_t { Box, Sphere, Capsule, Cylinder, Mesh, Count };   // Mesh: a collision asset by name
enum class CollisionLayer : uint8_t { Auto, Character, Trigger, Count };          // Auto: NonMoving / Moving by type
enum class HitKind : uint8_t { None, Body, Terrain, Floor, Cell, SetupStatic };
struct RayHit { Entity entity; HitKind kind = HitKind::None; Vec3 point = Vec3::Zero(), normal = Vec3::Zero();
                double distance = 0; ChunkId chunk; };                       // entity only for HitKind::Body
struct PhysicsConfig                                                         // WorldConfig::physics
{
    Vec3 gravity = Vec3(0, -9.81, 0);
    uint32_t maxBodies = 65536, maxBodyPairs = 65536, maxContactConstraints = 16384;
    int collisionSteps = 1;  size_t tempAllocatorBytes = size_t(16) << 20;   // TempAllocatorImplWithMallocFallback
    int jobThreads = 0;                                  // 0: the world's worker count (P5, P10)
    int terrainBitsPerSample = 16, terrainBlockSize = 4;  int cellsPerChunkSide = 8;
    bool mutableCells = false;                           // P14's measurement
    double requiredMargin = 32, prefetchRadius = 192;    // worlds without streaming (P12)
    bool terrainColliders = true;                        // streaming worlds: PartColliders (P12)
};
struct PhysicsStats { uint32_t spaces, bodies, active, frozen, held, terrainColliders, cells; uint64_t patches,
                      rebuilds, cellRebuilds, contacts; double stepMs; };

// engine/components/Collider.h (EngineComponent::Collider, Saved, Replicate::HostReliable)
struct Collider { ShapeType shape = ShapeType::Box; Vec3 halfExtents = Vec3::Zero();   // sphere: x; capsule and
                  std::string mesh; Vec3 offset = Vec3::Zero();                        // cylinder: x radius, y half
                  CollisionLayer layer = CollisionLayer::Auto; double friction = 0.5,
                  restitution = 0; };                                                  // height
// engine/components/RigidBody.h (EngineComponent::RigidBody, Saved, Replicate::Never until S29, P7)
struct RigidBody { MotionType type = MotionType::Dynamic; double mass = 1;
                   Vec3 linearVelocity = Vec3::Zero(), angularVelocity = Vec3::Zero();
                   double linearDamping = 0.05, angularDamping = 0.05, gravityFactor = 1;
                   bool continuous = false; };                                  // Jolt's LinearCast motion quality

// engine/physics/PhysicsWorld.h (World::physics(); pimpl, no Jolt type)
class SAIGA_ENGINE_API PhysicsWorld
{
   public:
    bool raycast(SpaceId space, const Vec3& from, const Vec3& to, RayHit& hit) const;           // P16
    std::vector<Entity> overlapSphere(SpaceId space, const Vec3& center, double radius) const;  // sorted by index
    void addImpulse(Entity e, const Vec3& impulse);   // RigidBody::linearVelocity += impulse / mass (dynamic)
    void setVelocity(Entity e, const Vec3& v);
    Vec3 velocity(Entity e) const;
    bool collisionReady(SpaceId space, double x, double z) const;   // the chunk's collider is built (true: no terrain)
    const PhysicsStats& stats() const;
    // engine-internal: terrainChanged(space, box), recordChanged(chunk), step (the physics system), the residency part,
    // setWorkerThreads, resetColliders (load, replaceGeneration, Resync: P12), collisionHash (P14)
};

// engine/physics/CollisionAssets.h
struct CollisionPart { enum class Kind : uint8_t { Box, Sphere, Capsule, Cylinder, ConvexHull, TriangleMesh } kind;
                       std::array<int32_t, 3> centre{}; uint16_t yaw = 0;     // 1/1024 m; 65536 = one turn
                       std::array<int32_t, 3> extents{};                      // box half extents; sphere [0] radius;
                                                                              // capsule / cylinder [0] r, [1] half h
                       std::vector<std::array<int32_t, 3>> vertices; std::vector<uint32_t> indices; };
struct CollisionMeshData { std::vector<CollisionPart> parts; };   // a TriangleMesh part: static / kinematic only
class SAIGA_ENGINE_API CollisionAssetList
{
   public:
    void add(const char* name, const CollisionMeshData& data);
    void addStatic(SpaceId space, const char* name, const Vec3& position, const Quat& rotation);
};

// world/World.h
PhysicsWorld& physics(); const PhysicsWorld& physics() const;   // §11
void ownerImpulse(Entity e, const Vec3& impulse);                  // host; host-owned roots (P18)
// world/SystemAccess.h: SystemResource::Physics (read: queries)

// S28b, engine/components/WheeledVehicle.h (EngineComponent::WheeledVehicle, Saved, Replicate::Never)
struct VehicleWheel { Vec3 position = Vec3::Zero(); double radius = 0.36, width = 0.28, suspensionMinLength = 0.1,
                      suspensionMaxLength = 0.4, suspensionFrequency = 1.5, suspensionDamping = 0.5,
                      maxSteerAngle = 0, maxBrakeTorque = 1500, maxHandBrakeTorque = 0; bool driven = false;
                      double angularVelocity = 0, rotationAngle = 0, steerAngle = 0, suspensionLength = 0;
                      bool contact = false; };                                 // the last six: written back
struct WheeledVehicle { std::vector<VehicleWheel> wheels;                      // driven wheels pair as (2k, 2k + 1)
                        double maxEngineTorque = 500, minRpm = 1000, maxRpm = 6000;
                        std::vector<double> gearRatios = {2.66, 1.78, 1.3, 1.0, 0.74};
                        double reverseGearRatio = -2.9, differentialRatio = 3.42, antiRollStiffness = 1000,
                               maxPitchRollAngle = 3.1416;
                        double forward = 0, right = 0, brake = 0, handBrake = 0;   // input (phase 4)
                        double engineRpm = 0; int32_t gear = 1; };                 // written back
```

`ContactEvent` keeps its fields (version 1); its comment gains P9's semantics. `JoinRequest` gains `collisionHash`,
`JoinReject` the reason `CollisionMismatch`, `kProtocolVersion` 4 (P14). The registered engine IDs append
`Collider`, `RigidBody` (S28a) and `WheeledVehicle` (S28b) after `IslandState`; `data/tests/engine/schema.json` is
regenerated (AGENTS.md recipe) in the same commit as the registration (P1).

## Algorithms

### The physics system (phase 5, `RunOn::Both`, exclusive; registered after `owner_pose`)

Runs on both roles; on a client only steps 2 (centres) and 3 (P12).

1. `ensure`: create the space systems, the job system and the temp allocator on first need.
2. Consume the structural log: removals (also `unloaded`) remove bodies at once; adds of `Collider` / `RigidBody` /
   `WheeledVehicle` / `Parent` / `NetOwner` mark the entity for (re)creation, created in log order after the pass
   (`AddBodiesPrepare` / `AddBodiesFinalize` per space for batches).
3. Worlds without streaming: update the collision sets (centres, required builds in `ChunkId` order, prefetch
   submissions, drained completions applied).
4. Per body in entity-index order: space, frozen / held state, game moves, kinematic targets, velocity pushes (P8);
   vehicles: input into the controller.
5. Per space with non-sleeping bodies in `SpaceId` order: `PhysicsSystem::Update(stepDt, collisionSteps, temp, jobs)`.
6. Write-back in entity-index order of the roots (`Transform`, `RigidBody`, the last written pose and velocities as
   read back; vehicles' state), then the kinematic children set to their root's new pose (P7), then the contact sets
   updated and the new pair events emitted in key order (P9). Profiler scopes `physics/sync`, `physics/update`,
   `physics/writeback`; counters `physics/bodies`, `physics/active`, `physics/contacts`.

### Terrain collider of a chunk (`physics/TerrainCollider.cpp`)

`buildHeightField(base, deltas?)`: `(N + 1)^2` floats relative to `ref`, `HeightFieldShapeSettings` (P11) →
`Create()`; on the pool from the base plus the request's delta snapshot (P12), on the main thread (synchronous mode,
collision sets, rebuilds) with `terrainSample`. `patch(rect)`:
local rectangle → aligned to `terrainBlockSize`, grown by one block, clipped to the padded count → values from
`terrainSample` (padding: `cNoCollisionValue`) → range check → `SetHeights` + `NotifyShapeChanged` +
`ActivateBodiesInAABox` (or the rebuild).

### Compound cells (`physics/ColliderCells.cpp`)

From the placement (minus tombstones, P14) and the static list, sub-shapes binned by the 32 m cell of their position;
one `StaticCompoundShapeSettings` per non-empty cell; a cell keeps the keys it was built from (for the tombstone diff)
and its body ID. Collision asset shapes are created once per asset (`RefConst<Shape>`, shared by all spaces).

### Queries

`raycast`: `NarrowPhaseQuery::CastRay` with `AllHitCollisionCollector`, sorted (P16), the first hit returned with its
kind from the body's user data (entity bodies: entity index + generation; chunk colliders: a tag and the `ChunkId`
index). `overlapSphere`: `CollideShape` with a `SphereShape`, entity bodies only, unique, sorted by index.

## Scope

### S28a: Physics core

1. CMake (P2, P3), the Jolt process state, the lint (P4), `sample_vulkan_jolt` adapted to `JPH_DOUBLE_PRECISION`
   (`RMat44` is a `DMat44` without `operator()`: read `GetRotation()` and `GetTranslation()`).
2. Types, `Collider`, `RigidBody`, `PhysicsConfig`, collision assets (P15), `SystemResource::Physics`.
3. `PhysicsWorld` (P5-P10, P16): spaces, bodies from the log, the phase-5 system, frozen and held bodies, children,
   client-owned kinematic bodies, contacts, queries, `ownerImpulse` (P18), `world_status.physics`, the Engine tab's
   Physics line, `setWorkerThreads`.
4. Terrain colliders (P11-P13): build, patches, rebuild, floor planes, the collision sets of worlds without streaming,
   `PartColliders`, client patches; `chunk_info`'s parts list names "colliders".
5. Compound cells (P14), setup statics, enclosed spaces; the static vs mutable measurement.
6. Scenarios and the speed check of the affected binaries.

### S28b: Vehicles and the racing demo

7. `WheeledVehicle` (P19) with its unit tests and an engine vehicle scenario.
8. The racing demo on Jolt (P20); its scenarios re-recorded; `--demo` screenshot reviewed (local).
9. The terraforming benchmark with collider patches: `TerraformBenchmark` places four kinematic marker bodies at the
   chunk corners (collision-set centres, so the 3 x 3 chunks around the corners have colliders before the measured
   frames), the JSON gains `collider_patches`, `collider_rebuilds` (asserted 0), `collider_patch_samples`; the patch
   time is inside `terrain_edit_ms` (budget p95 <= 1 ms, §17.10). `tests/test_engine_terrain_benchmark.cpp` gains the
   headless form (`TerrainEditBenchmark.ColliderPatches`, non-gating, prints the patch time per edit).

## Out of scope

- S29: `CharacterVirtual` movers, client proxy bodies, `PushImpulse`, owners simulating their bodies, the client
  branch of `ownerImpulse`, the mover's hold on `collisionReady`. S30: placed pieces (their cells reuse P14's), the
  synchronous cell rebuild measurement at 10^4 pieces. S31: promotion. S39: buoyancy. S40: `RideFrame`. S35: camera
  collision.
- Constraints other than the vehicle (joints, ragdolls), soft bodies, debug drawing of colliders, physics materials
  per terrain cell, Jolt snapshots / rollback, cross-platform determinism.
- `terrainHeight` of enclosed spaces stays 0 (a height query, not a ray cast against the authored geometry); the
  kinematic mover is unchanged until S29.

## Tests

New binaries (all in `if (MODULE_ENGINE)`, `saiga_test(... "saiga_engine")`), expected runtime alone on lavapipe's
machine (no GPU is used):

- `tests/test_engine_physics.cpp` (~0.6 s): `Jolt.ProcessStateAndDoublePrecision` (through an exported
  `PhysicsBuildInfo physicsBuildInfo()` of `PhysicsWorld.h`: double precision, AVX2, Jolt version, the CPU check's
  result; tests cannot include Jolt), `PhysicsLint.JoltOnlyInPhysics` (its patterns are built by string
  concatenation so the test file does not match itself);
  `PhysicsBodies.CreatedFromTheLog` (spawn, destroy, remove + add, unload / reload through `unloadNow`),
  `MotionTypes`, `ChildMustBeKinematic`, `GameMoveTeleportsAndKinematicMoves`, `VelocitiesWrittenBack`,
  `FallsOntoTheFloorPlane` (rests at half extent within 1 mm), `FrozenWhenNotSimulated` (streaming world: the body is
  static outside the simulation radius and resumes with its velocity), `MovesBetweenSpaces`,
  `ClientOwnedRootIsKinematic`, `ContactEventsSortedAndDelivered` (two runs equal; `onContact` of both),
  `TriggerReportsContacts`, `RaycastAndOverlapSorted`, `DeclaredSystemQueriesAndImpulses` (access validation:
  missing `reads(SystemResource::Physics)` fails with the S26c message), `CollisionAssetValidation` (death tests),
  `UnknownAssetGivesNoBody`, `SaveLoadRecreatesBodies` (save right after load equals; velocities kept),
  `ThreadCountIndependent` (120 steps of a 50-box pile with 1 and 3 threads: equal `world.hash()`), `OwnerImpulseHost`,
  `RigidBodyFieldChangesApplied` (type, mass, damping, `continuous` in place), `ContactPairsNotSubShapes` (a box
  sliding over a height field and a cell emits one event per pair; sleep and wake emit nothing; a bounce, leave and
  land again, emits a second event),
  `CollisionHashMismatchRejected` (a client with another asset list gets `CollisionMismatch`).
- `tests/test_engine_physics_terrain.cpp` (~1 s; 2 m hook worlds of `terrain_test_hooks.h`, one 1 m chunk):
  `DiagonalMatchesSurfaceRule` (P17), `AccuracyWithinQuantization` (1000 seeded points incl. cell diagonals and chunk
  borders, the bound of P11), `CornerEditPatchesWithoutRebuild` (P17: 4 patches, 0 rebuilds, heights within the bound
  in all four chunks, a resting box on the corner wakes and settles into the crater), `BorderSamplesPatched`,
  `EditBeyondMarginRebuilds`, `RepeatedEditsDoNotDrift` (600 corner edits of the benchmark's schedule on a 2 m world),
  `ClientMessagePatches` (a host + client pair over loopback, on a streaming and on a non-streaming setup),
  `LoadRebuildsColliders`, `ResyncAndReplaceGenerationResetColliders`, `DeliveredWithPriorDeltas` (a chunk edited,
  unloaded and re-requested gets its deltas from the job: no synchronous rebuild), `StreamingPartColliders`
  (synchronous mode: resident only with colliders; unload drops the bodies; an edit between request and delivery is
  applied: `appliedAfterModification`), `CollisionSetWithoutStreaming` (required built synchronously, prefetch, drop
  beyond the radius; no colliders without a non-static body), `FloorPlaneOfTerrainlessSpaces`.
- `tests/test_engine_physics_content.cpp` (~1 s; the content test setup with one shared `ContentCache`, collision
  assets for `test/tree_a`, `test/rock` and `test/pillar`, the static mesh of every test prefab):
  `TierOneCellsFromPlacement` (sub-shape count = non-cosmetic instances with assets), `TombstoneRebuildsItsCell`, `PlacementVersionChangeRebuildsCells` (the
  setup of `test_engine_retired_versions`: a client record message and a load switch the version),
  `ReSnapRebuildsCells`, `StaticPartsCollide` (a ray hits a shrine pillar), `EnclosedSpaceCollides` (the dungeon rooms'
  pillars and the floor), `SetupStaticsInEveryWorld`.
- `tests/test_engine_physics_scenarios.cpp` (~1.5 s; `runScenarios` with every variant: plain, repeat with
  `varyThreads` and `compareSchedules`, save/load without `strictContinuation`, `HostClient`, `HostClientDelay`,
  `HostClientAsync`): `box_falls_and_rests` (on a hook terrain), `stack_settles`, `impulse_from_action` (a declared
  game system applies `addImpulse` on an `ActionEvent`), `contact_reaches_game_object`, `box_falls_into_crater` (a
  corner edit under a resting box), `body_waits_for_colliders` (streaming: a body held on a chunk whose collider is
  pending), `slides_across_chunk_border` (seam check, Risk 4: the speed loss across the border measured and bounded by an
  explicit tolerance recorded in the scenario, 5 % unless the measurement says otherwise), S28b: `vehicle_drives` (an
  engine test vehicle accelerates, steers and stops). Each at most 240 steps.
- `tests/test_engine_physics_benchmark.cpp` (non-gating, ~0.3 s; `SAIGA_PHYSICS_BENCHMARK=full`: the local form):
  chunk collider build at 1 m and 2 m, patch cost per brush radius, static vs mutable compound queries and rebuilds
  at 10^4 boxes per chunk (P14's measurement), the step of 10^3 dynamic boxes on a height field.
- S28b `tests/test_engine_vehicle.cpp` (~0.5 s): `CreatedWithTheBody`, `InputDrivesAndBrakes`, `StateWrittenBack`,
  `LoadRestoresGearAndWheelSpin`, `SettingsChangeRecreates`.

Changed tests: `test_engine_save` (`SaveFormat.EngineSchemaIsCommitted` after the schema regeneration),
`test_engine_world` (phase-5 registration list), `test_engine_world_api` / `test_engine_app` (`world_status.physics`,
the `chunk_info` parts), `test_engine_scenarios` if its engine scenario list counts systems. The streaming binaries
(`test_engine_streaming*`, `test_engine_unload`, `test_engine_world_net`, `test_engine_far_*`, `test_engine_spaces`)
are measured before and after `PartColliders`; a binary that leaves its AGENTS.md budget sets
`PhysicsConfig::terrainColliders = false` in its setups that do not test physics (with the reason in a comment).

CI: every test above runs in all three jobs (the Windows job runs them too: they need no Vulkan driver); the gtest
XML skip check applies. The racing scenarios and the terraforming benchmark are local (games are not tested in CI).

## Benchmarks (R-TEST-2)

- Before / after S28a: `test_engine_ecs_benchmark` (the idle step with the physics consumer and an empty phase-5
  system), `SAIGA_STREAMING_BENCHMARK=full ./build-bench/tests/test_engine_streaming_benchmark` (the step with
  `PartColliders`; 0 stalls), `game_flight --headless --benchmark crossing` (colliders of the resident chunks on the
  pool: stalls stay 0).
- S28b: the headless `TerrainEditBenchmark.ColliderPatches` (user decision 1: the acceptance; `terrain_edit_ms` p95
  <= 1 ms incl. the patches, `collider_rebuilds` 0, numbers in Results). The windowed `game_world --benchmark
  terraform` gains the same keys but is not run in S28.
- `SAIGA_PHYSICS_BENCHMARK=full ./build-bench/tests/test_engine_physics_benchmark` (P14's choice recorded).

## Done when

- The engine builds and links Jolt in all three CI jobs with `SAIGA_WARNINGS_AS_ERRORS`, no default option changed by
  hand; the static configuration configures.
- All new tests pass in CI, incl. P17's two; every binary within its budget.
- The physics scenarios pass in every variant (repeat with varying threads, save/load, host + client).
- Racing drives on Jolt: its scenarios pass with re-recorded numbers, `--demo` screenshot reviewed (local).
- Terraforming benchmark re-run with collider patches within §17.10 (the headless numbers, user decision 1).
- `docs/engine_design.md` and `AGENTS.md` updated (below).

## Verification

```shell
# CI recipe (AGENTS.md "Build (Linux)"); an existing build directory needs -DSAIGA_WITH_JOLT=ON once
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DSAIGA_BUILD_SAMPLES=OFF -DSAIGA_ARCHNATIVE=OFF \
  -DSAIGA_WRITE_PROJECT_DIR_TO_HEADER=ON -DSAIGA_WARNINGS_AS_ERRORS=ON -DSAIGA_WITH_JOLT=ON
cmake --build build --parallel -- -k 0
(cd build && ctest --output-on-failure --parallel 4)
./build/tests/test_engine_physics_terrain --gtest_print_time=1        # and the other physics binaries
# Clang with samples (sample_vulkan_jolt, the games) and SAIGA_CONTENT_UBSAN=ON as the Clang job
# static configuration: cmake -S . -B build-static -DSAIGA_BUILD_SHARED=OFF ... (configure must succeed)
# schema (same commit as the registration): SAIGA_UPDATE_GOLDEN=1 ./build/tests/test_engine_save \
#   --gtest_filter='SaveFormat.EngineSchemaIsCommitted'
# games (local): ./build/samples/games/game_racing --scenarios; SAIGA_SCREENSHOT=/tmp/racing.png
#   ./build/samples/games/game_racing --demo --headless; game_flight --scenarios (colliders in a streaming game)
# benchmarks: the AGENTS.md bench recipe; SAIGA_PHYSICS_BENCHMARK=full ./build-bench/tests/test_engine_physics_benchmark
```

The Windows MSVC job is the check of the DLL build (P2, P3); if it fails only there, reproduce the export and
visibility settings with a shared MSVC build before changing the design.

## Implementation steps

S28a (each step builds and passes the tests that exist at that point):

1. **CMake and the Jolt runtime.** `cmake/Dependencies_jolt.cmake` (P2 options, URL + hash, visibility, system
   include directories, PCH under a launcher, static export), root `CMakeLists.txt` (the option default),
   `cmake/Dependencies_engine.cmake` (`JOLT_FOUND`), `src/saiga/engine/CMakeLists.txt` (the object library of P3, the
   main glob without `physics/`), root `install(DIRECTORY)` exclusion; `src/saiga/engine/physics/JoltRuntime.cpp`
   (process state, `#error` check), `physics/internal/JoltIncludes.h`; `samples/vulkan/sample_vulkan_jolt.cpp`
   (double precision); `tests/test_engine_physics.cpp` with the runtime and lint tests; `tests/CMakeLists.txt`.
   Measure the cold build of Jolt with and without PCH (Results).
2. **Types and components.** `physics/PhysicsTypes.h`, `physics/PhysicsConfig.h`, `components/Collider.h`,
   `components/RigidBody.h`, `EngineIds.h`, `EngineComponents.cpp` (registration, replication modes),
   `physics/CollisionAssets.h/.cpp` (list, validation), `world/World.h` (`WorldConfig::physics`,
   `WorldSetup::collisionAssets`), `world/SystemAccess.h` (`Physics`); schema regeneration (same commit).
3. **`PhysicsWorld` and the phase-5 system.** `physics/PhysicsWorld.h/.cpp`, `physics/internal/SpaceSystem.h` +
   `physics/SpaceSystem.cpp` (layers, filters, listener), `physics/BodySync.cpp` (log, frozen, moves, write-back),
   `physics/PhysicsQueries.cpp`, `physics/PhysicsSystem.cpp` (the system function, registered in
   `world/TransformSystem.cpp`'s engine list after `owner_pose`), `world/World.h/.cpp` (`physics()`, `ownerImpulse`,
   `setWorkerThreads`, the floor planes), `world/Events.h` (comment), `api/WorldApi.cpp` (`world_status.physics`),
   `app/EngineAppDebugUi.cpp` (Physics line); tests of step 3.
4. **Terrain colliders and the collision sets.** `world/SpaceTemplate.h` (`terrainEditMargin` = 64 m, a field
   with validation > 0: it does not exist yet, only in the design), `physics/TerrainCollider.cpp`, `physics/CollisionSet.cpp`,
   `physics/ColliderPart.cpp` (the residency part), `streaming/ChunkResidency.h` (`PartColliders = 8`),
   `world/World.cpp` (`onTerrainChanged` → `physics().terrainChanged`, load hook), `api/WorldApi.cpp` (part name);
   `tests/test_engine_physics_terrain.cpp`; measure the streaming binaries.
5. **Compound cells.** `physics/ColliderCells.cpp`, `physics/CollisionAssets.cpp` (shape creation),
   `world/World.cpp` (`onRecordChanged` → `physics().recordChanged`); `tests/test_engine_physics_content.cpp`,
   `tests/test_engine_physics_benchmark.cpp`; decide static vs mutable (Results).
6. **Scenarios.** `tests/test_engine_physics_scenarios.cpp` (+ `tests/physics_test_setup.h`: the setups and the test
   game objects); `docs/engine_design.md` and `AGENTS.md` for S28a; the S28a benchmarks.

S28b:

7. **Wheeled vehicles.** `components/WheeledVehicle.h`, `physics/VehicleBodies.cpp`, registration, schema (own
   commit); `tests/test_engine_vehicle.cpp`; the `vehicle_drives` scenario.
8. **Racing.** `samples/games/racing/Vehicle.*` → `VehicleParameters.h` (version 2), `RacingWorld.*` (components on
   the car, the systems of P20, `collisionAssets`), `Track.*` (`surfaceMesh`), `RacingRender.cpp` (the shared mesh,
   wheels from `VehicleState`), `DriverModel.*` (unchanged reads of `VehicleState::velocity` / `angularVelocity`, which `vehicleVisualSystem`
   copies from the body: `RigidBody` is not replicated and `racingDemoPilotSystem` runs on clients,
   `RacingWorld.cpp:75-86, 141-157`), `data/racing/vehicle_parameters.json`;
   scenarios re-recorded; the local screenshot.
9. **Terraforming benchmark.** `samples/games/world/TerraformBenchmark.*`, `src/saiga/vulkan/world/WorldBenchmark.*`
   (the new keys), `tests/test_engine_terrain_benchmark.cpp`; the local run, `data/tests/benchmarks.json` if accepted.
10. **Docs** for S28b; Results.

## Files

New (S28a): `src/saiga/engine/physics/{PhysicsTypes.h, PhysicsConfig.h, PhysicsWorld.h, PhysicsWorld.cpp,
CollisionAssets.h, CollisionAssets.cpp, JoltRuntime.cpp, SpaceSystem.cpp, BodySync.cpp, PhysicsQueries.cpp,
PhysicsSystem.cpp, TerrainCollider.cpp, CollisionSet.cpp, ColliderPart.cpp, ColliderCells.cpp, Systems.h}`,
`physics/internal/{JoltIncludes.h, SpaceSystem.h, Convert.h, TerrainCollider.h, ColliderCells.h}`,
`src/saiga/engine/components/{Collider.h, RigidBody.h}`, `tests/{test_engine_physics.cpp,
test_engine_physics_terrain.cpp, test_engine_physics_content.cpp, test_engine_physics_scenarios.cpp,
test_engine_physics_benchmark.cpp, physics_test_setup.h}`. (S28b): `src/saiga/engine/components/WheeledVehicle.h`,
`src/saiga/engine/physics/VehicleBodies.cpp`, `physics/internal/VehicleBodies.h`, `tests/test_engine_vehicle.cpp`,
`samples/games/racing/VehicleParameters.h`.

Changed: `CMakeLists.txt`, `cmake/Dependencies_jolt.cmake`, `cmake/Dependencies_engine.cmake`,
`src/saiga/engine/CMakeLists.txt`, `samples/vulkan/sample_vulkan_jolt.cpp`, `tests/CMakeLists.txt`,
`src/saiga/engine/components/{EngineIds.h, EngineComponents.cpp}`, `world/{World.h, World.cpp, SystemAccess.h,
Events.h, TransformSystem.cpp}`, `streaming/ChunkResidency.h`, `api/WorldApi.cpp`, `app/EngineAppDebugUi.cpp`,
`data/tests/engine/schema.json`, affected tests (above), `docs/engine_design.md`, `AGENTS.md`; S28b:
`samples/games/racing/{RacingWorld.h, RacingWorld.cpp, Track.h, Track.cpp, RacingRender.cpp, DriverModel.h,
DriverModel.cpp, RacingIds.h}` (removed: `Vehicle.h`, `Vehicle.cpp`), `data/racing/vehicle_parameters.json`,
`samples/games/world/TerraformBenchmark.*`, `src/saiga/vulkan/world/WorldBenchmark.*`,
`tests/test_engine_terrain_benchmark.cpp`, `data/tests/benchmarks.json`.

## Risks

1. **Jolt's flags in a DLL build on MSVC** (P2, P3): the object library, `/arch:AVX2` confined to it, the dynamic
   runtime, ccache with `/Z7`. Mitigation: step 1 lands alone and goes through all three CI jobs before the rest.
2. **Thread-count dependence** (P10): measured independent in review round 1. If a repeat variant differs, first
   check the engine's own order (log, write-back, contacts); if Jolt itself differs, `ScenarioWorld` pins
   `PhysicsConfig::jobThreads` to 1 and §11's "may depend on the thread count (accepted)" stays.
3. **Quantization** (P11): decided 16 bits after the measured drift at 8 bits; if a Jolt update changes the ring
   recompression, `RepeatedEditsDoNotDrift` catches it (mitigation then: rebuild a chunk on the pool after N patches).
4. **Seams between chunk height fields**: Jolt's active-edge detection works inside one shape, so a sliding box can
   bump at a chunk border. `mEnhancedInternalEdgeRemoval` works within one body pair only and
   does not help at a border between two chunk bodies. The border samples are shared exactly (no step), so the bump is
   the ghost-edge contact only; `slides_across_chunk_border` measures it with an explicit tolerance. If it is
   noticeable, the follow-up (not in S28) is a contact listener that drops contacts whose normal deviates from the
   height field's face normal at chunk borders (Jolt's documented technique for adjacent shapes). Wheels use cylinder casts and are not affected.
5. **Test speed of streaming binaries** with `PartColliders` (P12): the inline build per 2 m chunk (129^2 samples,
   measured 0.5 ms without Jolt asserts, more with CI's) times the resident chunks; measured in step 4, opted out where needed.
6. **Racing AI and lap time**: Jolt's tire model differs from the old one; the AI may need retuning (S28b effort
   unknown). The scenario tolerance may need widening between GCC and Clang (Jolt is not cross-compiler
   deterministic), recorded with a comment.
7. **Download in CI**: the tarball's hash (GitHub archives are stable since 2023); a network failure fails the
   configure (as a submodule fetch would). Fallback: back to the git clone.

## User decisions (2026-12-08)

1. **Terraforming benchmark**: the headless `TerrainEditBenchmark.ColliderPatches` numbers are the stage row's
   acceptance; the windowed `game_world --benchmark terraform` is not run.
2. **Racing numbers**: the old lap time and scenario numbers do not matter; the scenarios are re-recorded.
3. **AVX2 is the enforced minimum** (P2): Jolt and the physics sources keep Jolt's x86-64-v3 ISA flags, and the
   engine refuses to run on a CPU without AVX2 / FMA / BMI / LZCNT / F16C (P2's runtime check) instead of dying with an
   illegal instruction.
4. **`SAIGA_MODULE_ENGINE=ON` with `SAIGA_WITH_JOLT=OFF` fails the configure** (`message(FATAL_ERROR ...)`, P2).

## Design-doc amendments (R-DOC-2, with the implementation)

- **§3**: the Jolt row ("optional ... not in CI, no saiga library links it") → "required by the engine
  (`SAIGA_WITH_JOLT` defaults to the engine option), FetchContent tarball v5.6.0, static PIC with hidden symbols inside
  `saiga_engine`, all CI jobs"; new rows "Physics core (S28a)" and "Wheeled vehicles (S28b)" with their files.
- **§5.2 rule 2**: P4's wording; **§5.3**: S28's decisions (P2, P3) replace "decided in S28"; `MODULE_ENGINE` only with
  `JOLT_FOUND` [exists].
- **§7.9**: `WorldConfig::physics` (`PhysicsConfig`); `collisionAssets(CollisionAssetList&, const World&)` with
  `addStatic` (P15); `terrainEditMargin` [exists]; the paragraph "Collision geometry does not come from the sink"
  gains the mesh-name rule of P14. **§7.10**: `physics()` [exists], `ownerImpulse` [exists: S28 host-owned; S29
  client-owned] (P18); `terrainHeight`'s "0 in an enclosed space (its floor) until S28" → "0 (its floor plane; the
  physics floor equals it, S28)".
- **§8.1**: phase 5 as implemented (the order of P8 / the algorithm); **§8.2**: the `physics` registration; declared
  systems and `SystemResource::Physics`. **§8.5**: Jolt on its own `JobSystemThreadPool` sized by the world's worker
  count (P5) instead of "S28 adds a non-blocking submit/barrier API to `JobPool` ... or uses Jolt's
  `JobSystemThreadPool`"; **R-PAR-1** "Jolt" → "Jolt's pool (P5)". **§8.6**: physics in the repeat variant (P10).
- **§9.3**: `ContactEvent`'s semantics (begin per entity pair or collider key, sorted, `Entity{}` for world
  colliders, the re-emission after load / reload / unfreeze / rebuild; P9).
- **§13 / R-CONTENT-1**: the collision hash in the handshake, protocol 4 (P14); clients build colliders (P12 roles).
- **§11** as implemented: the components (no `RigidBody::body`, P7; `Collider::offset`, `layer` as `CollisionLayer`,
  friction / restitution; `RigidBody` damping, gravity factor, `continuous`), the layers (P6), the job system (P5),
  determinism (P10), "Jolt's results may depend on the thread count (accepted)" → the tested result; terrain: "S28
  confirms that Jolt splits cells along it" → confirmed, no rotation (P11), 16 bits (not 8: the measured patch drift), block size and bound, "API to be
  confirmed in S28" → P11's patch and rebuild rules; the collision sets of worlds without streaming and the floor
  planes (P12); tier 1: the cell decision with the measured numbers (P14); contacts (P9); vehicles (P19);
  `ownerImpulse` (P18); [planned: S28] → [exists: S28a/S28b], S29 parts stay planned.
- **§12.2**: "Collider patches [S28]" → P13; the terrain surface bullet: the physics bound. **§12.3**: the table's
  "(S28: colliders)" and the heading's "planned: S28 colliders" → exists (P12); the interfaces paragraph:
  `PartColliders` [exists]. **§12.4**: "its colliders come in S28" → exists (P14); enclosed `terrainHeight` stays 0.
- **§17.7**: the terraforming benchmark's collider keys and marker bodies; the physics benchmark binary. **§17.10**:
  `terrain_edit_ms` includes the collider patches. **§17.11**/AGENTS: the new binaries' budgets.
- **§18.4**: the racing car on Jolt; the transitional table's "racing `Vehicle` → Jolt's vehicle constraint" done.
- **§20 / §21**: §21's "Jolt: height quantization, static compound cell size and rebuild cost" → answered for
  quantization and cells (P11, P14), the 10^4-pieces rebuild cost stays with S30.
- **§22**: row S28 status (done, the parts).

## AGENTS.md changes

- Project overview: the engine links Jolt (static, private, FetchContent).
- Repository layout, `engine/`: `physics/` (S28: `PhysicsWorld`, bodies from `Collider` / `RigidBody`, the phase-5
  system, terrain height fields per chunk with edit patches, compound cells, collision assets, `PartColliders`, the
  collision sets of worlds without streaming; S28b `WheeledVehicle`; Jolt only in `physics/*.cpp` and
  `physics/internal/`); the test files.
- Build options table: `SAIGA_WITH_JOLT` "default: the value of `SAIGA_MODULE_ENGINE`; required by the engine; Jolt
  v5.6.0 with `DOUBLE_PRECISION`, ..." (replacing "OFF ... no saiga library links it").
- Build (Linux): the configure downloads Jolt (network; offline: `-DFETCHCONTENT_SOURCE_DIR_JOLTPHYSICS=<dir>`); a
  build directory configured before S28 needs `-DSAIGA_WITH_JOLT=ON` once (Gotchas too); the test count (101 + the new
  binaries) and "Core + Opengl + Vulkan + Engine".
- Test speed: the budgets of the new binaries; changed budgets of streaming binaries if any.
- Benchmarks: `SAIGA_PHYSICS_BENCHMARK=full ./build-bench/tests/test_engine_physics_benchmark`; the terraforming
  benchmark's collider keys.
- Game engine: racing on Jolt (S28b).

## Results (S28a)

S28a (plan steps 1-6) is implemented on `stage-s28`; S28b (steps 7-10: vehicles, racing, the terraforming benchmark)
is not part of it. Measurements on the 24-thread desktop (GCC 15, RelWithDebInfo with asserts unless noted).

**Build time (step 1).** Jolt's cold build at `-j 4`: 19.6 s wall / 65 s CPU with its precompiled header, 33.6 s /
116 s without (a compiler launcher set: `DISABLE_PRECOMPILE_HEADERS`); `libJolt.a` 107 MB. The Windows job's ccache hit
rate with Jolt's `/MP` was not checked (no Windows machine; CI's second run shows it).

**Tests** (gtest totals, alone, min of 3 runs; no GPU used): `test_engine_physics` 0.10 s (22 tests),
`test_engine_physics_terrain` 0.28 s (14), `test_engine_physics_content` 0.27 s (8), `test_engine_physics_scenarios`
0.39 s (7 scenarios x 6 variants), `test_engine_physics_benchmark` 0.19 s (quick form). Full `ctest --parallel 4`: 118
of 118 pass. Local game scenarios (Clang build): `game_flight --scenarios` 39 passed, `game_racing` 18,
`game_platformer` 48. The Clang 19 build with samples, `SAIGA_WARNINGS_AS_ERRORS` and `SAIGA_CONTENT_UBSAN` builds the
engine, the physics sources, `sample_vulkan_jolt` and the games without warnings; the physics binaries pass there.

**Streaming binaries before / after `PartColliders`** (P12, Risk 5; s): `test_engine_streaming` 1.34 / 1.67,
`test_engine_streaming_scenarios` 0.47 / 0.74, `test_engine_world_net` 0.99 / 1.08, `test_engine_scenarios` 1.19 /
1.37, `test_engine_unload` 0.03 / 0.03, `test_engine_far_content` 1.62 / 1.62, `test_engine_far_net` 0.79 / 0.79,
`test_engine_spaces` 0.07 / 0.07: all within their budgets, no opt-out needed (one residency counting test,
`Residency.StaleResultDropped`, runs without the part because it counts the dropped deliveries of the parts).

**Benchmarks** (RelWithDebInfo with asserts, the same build options before and after; the plan's release recipe was
not built): `test_engine_ecs_benchmark` full: `World::step` idle at 10^5 entities 0.31 / 0.25 ms, at 10^6 6.53 / 5.87
ms (noise), an empty world with 100 systems 2.95 / 3.10 us per step (the physics system's log consumer).
`SAIGA_STREAMING_BENCHMARK=full`: step median 3.09 / 3.11 ms (second runs of both; a first run of the new build
measured 4.0 ms with every subsystem slower: machine noise), 0 stalls; the load's residency rebuild 4.2 / 51 ms (it now
builds the colliders of the required chunks inline). `SAIGA_PHYSICS_BENCHMARK=full`: terrain collider build 0.61 ms per
2 m chunk, 2.52 ms per 1 m chunk; collider patch per edit at 1 m 0.017 / 0.033 / 0.083 / 0.245 ms for brush radii 4 /
8 / 16 / 32 m (no rebuilds); 1000 boxes on a 2 m height field 0.50 ms per step with 4 threads.

**Flight crossing** (`game_flight --headless --benchmark crossing`, the Clang build with asserts and
`SAIGA_CONTENT_UBSAN`, RTX 5080 laptop GPU; not the release recipe, no baseline comparison): with the colliders part as
first implemented (requested with the chunk, its job generating the base through the cache, prefetch priority) 1213,
then (required priority) 3 and 156 streaming stalls; without the part (`terrainColliders` false) 0. With the part
requested after the core parts and built from the delivered base (deviation 14): 0 and 0 stalls, frame interval median
4.10 / 4.12 ms (4.18 ms without the part), p99 5.8 ms, 0 frames over 33 ms.

**P14's measurement (static vs mutable cells).** 10^4 boxes per chunk (64 cells): `StaticCompoundShape` ray 0.41 us,
sphere 1.44 us, cell rebuild 0.11 ms, chunk build 4.6 ms; `MutableCompoundShape` ray 0.50 us, sphere 1.48 us, rebuild
0.10 ms, build 4.5 ms. Static is faster for rays and equal otherwise: kept as the default (`mutableCells` false).

**Deviations from the plan** (smallest sensible decisions; the design doc follows the implementation):

1. **Jolt v5.7.0 plus the height-field fixes (commit 46d7ecd3ae) instead of v5.6.0.** v5.6.0's
   `HeightFieldShape::SetHeights` corrupted the range block hierarchy of a height field whose block count is not a
   power of 2 (a chunk's 257 samples at block size 4 give 65 blocks): after a patch that lowered samples below the old
   range, convex collision (and rays starting below the old surface) missed the patched area and a box fell through a
   crater (reproduced with Jolt alone; upstream #2119, #2200; the commit also has #2234, a flat height field colliding
   beyond its edges). No API change affected saiga. `DOWNLOAD_EXTRACT_TIMESTAMP` is `FALSE` (the plan said `TRUE`): with
   the archive's timestamps a version bump left the physics objects stale (Jolt's "Mismatching define" at startup).
2. **CMake linking of the object library.** `target_sources($<TARGET_OBJECTS:...>)` plus `$<LINK_ONLY:Jolt>` in
   `LINK_LIBRARIES` still gave every engine source Jolt's `-mavx2 -mfma` and definitions (the CMake policy level of the
   project); `saiga_engine` links the object library instead (its private Jolt becomes `$<LINK_ONLY:Jolt>`). The static
   configuration installs the object library (objects) and Jolt's archive into the export set; it configures.
3. **CPU check** reads `cpuid` / `xgetbv` directly (GCC / Clang `<cpuid.h>`, MSVC `__cpuidex` / `_xgetbv`) instead of
   `__builtin_cpu_supports` (LZCNT and F16C are not available there on every compiler version).
4. **Resting height.** Jolt's penetration slop (2 cm) is kept: a resting box sinks up to 2 cm into its support, so the
   tests use 2 cm + 1 mm instead of the plan's 1 mm (`FallsOntoTheFloorPlane`, the scenarios).
5. **Write-back** of dynamic bodies active before *or after* the update (a body woken by a collision writes its pose in
   the same step); a type change re-sets the body to its `Transform` and clears a kinematic body's velocity.
6. **Enhanced internal edge removal** on dynamic bodies (`mEnhancedInternalEdgeRemoval`): a box sliding over the tiles
   of one compound hopped at their seams (2 events instead of 1 in `ContactPairsNotSubShapes`).
7. **Chunk border slide (Risk 4).** Measured: over 12 m across a chunk border a box loses 4.14 m/s against 3.24 m/s
   inside a chunk (+28 %): the scenario's tolerance is +35 % (the plan's 5 % does not hold); the contact-listener
   mitigation is a follow-up.
8. **`body_waits_for_colliders`**: scenario worlds are synchronous, so a collider is never pending there; the scenario
   checks that a moved body is never below the terrain and never simulated without colliders. The held state is tested
   in `PhysicsTerrain.DeliveredWithPriorDeltas` (an asynchronous streaming world with a latched height hook).
9. **Collision hash**: the terrain collider parameters, the setup statics with their assets and the slot meshes with
   assets. A same-build client is checked by the host (`JoinRequest`), a newer one at the adoption (generation info).
   The prefab static parts' assets depend on the plans, so they have their own `prefabCollisionHash` over the host's
   plans in the generation info, compared by the client over the plans it adopts (CodeRabbit round 2); worlds without
   generation info (legacy) compare a static collision hash in `JoinRequest` (CodeRabbit round 1).
10. **`ContactPairsNotSubShapes`** slides over a compound setup static (four tiles) and the floor plane, not over a
    height field and a cell; Jolt 5.7 did not report sleep-caused removals in the test (the retained-pair rule is in
    place but not exercised by it). `PlacementVersionChangeRebuildsCells` changes the version by a test record and by a
    load (not by a client record message). `ClientOwnedRootIsKinematic` uses `setOwner` on a host without transport.
11. **Additions**: `PhysicsStats::resets` and `overflows`; `validatePhysicsConfig`; `PhysicsWorld::hasBody` /
    `bodyMotionType` / `bodyActive` / `spaceCreated` / `colliderBuilt` / `colliderPending` / `cellMembers` for tests;
    `World::checkResourceAccess` (the queries' resource check), `World::physicsForUpdate`; the private header
    `physics/internal/PhysicsWorldImpl.h` (the pimpl shared by the physics sources); the collision sets drain the
    streaming pool at the start of phase 5 (prefetch completions).
12. **Goldens are not rewritten** (local review round 3: an earlier commit rewrote the S27d goldens for the new schema,
    which AGENTS.md allows only for a new BASE / RBAS / CIDX format; the rewrite was reverted). A save is written with
    the current schema table, so `Retirement.CommittedSaveLoads` no longer expects the golden's bytes back: the re-save
    must load into a world equal to the loaded one (`World::diff`) and save to the same bytes again.
    `SaveDirectory.CommittedDirectoryOpens` compares the freshly opened world with the reference beyond the schema of
    its still stored groups (their descriptions are equal; the bytes differ by the schema indices), and strictly with
    `World::diff` after its stored group is reloaded.
15. **Local review round 3 fixes:** a space whose `Update` does not run (clients, no active bodies) rebuilds its broad
    phase after 64 body adds / removes (`OptimizeBroadPhase`, `PhysicsStats::broadPhaseRebuilds`; collider churn
    exhausted Jolt's quad tree and aborted); a body created or recreated on a chunk without colliders is held from its
    first step; a streaming world with `terrainColliders` off holds no body; the setup statics are hashed on the
    1/1024 m grid; Jolt's `/MP` is removed on MSVC (ccache); Jolt and the engine need CMake 3.20; every physics
    scenario checks 0 capacity overflows. The colliders part's completion runs wherever the streaming pool is drained
    (phase 7, the far content, the terrain view, between steps), not only in phase 7: main thread only, as P12
    requires.
13. **Residency tests**: `Residency.StaleResultDropped` runs without `PartColliders`; `ResidentVersionChange` and
    `WorldTools.StreamingTools` expect the colliders part.
14. **The colliders part waits for the core parts** (`ResidencyPartInfo::afterCore`, `ChunkResidency::heldBase`): the plan
    requested added parts with the chunk and let the job get the base through its `ContentSource`; in the flight
    crossing that generated bases a second time (evicted from the cache, or before the residency's own job) and stalled
    the player (above). The part is requested once the base and placement are delivered and builds from them, and the
    collider jobs run at the required priority class by distance (a prefetch request is not re-prioritized when its
    chunk becomes required). A chunk becomes `Resident` one asynchronous job after its core parts
    (`Residency.AsyncAppliesInPhase7`, which tests the core parts' timing, runs without the part); synchronous mode is
    unchanged. The pending-edit patch of P12 is tested on the collision sets' pool path
    (`PhysicsTerrain.PendingEditPatchedOnDelivery`); in streaming worlds an edit while the core parts are pending is in
    the job's snapshot.

## Results (S28b)

S28b (plan steps 7-10) is implemented on `stage-s28b`, stacked on `stage-s28`. Measurements on the 24-thread desktop
(GCC 15 RelWithDebInfo with asserts for the tests and the benchmark; the games from the Clang 19 build with samples,
`SAIGA_WARNINGS_AS_ERRORS` and `SAIGA_CONTENT_UBSAN`).

**Tests** (alone, wall clock incl. process start): `test_engine_vehicle` 0.03 s (6 tests: `CreatedWithTheBody`,
`InputDrivesAndBrakes`, `StateWrittenBack`, `LoadRestoresGearAndWheelSpin`, `SettingsChangeRecreates`,
`DisabledWhileFrozen`), `test_engine_physics_scenarios` 0.45 s (8 scenarios x 6 variants, with `vehicle_drives`),
`test_engine_terrain_benchmark` 1.23 s (`ColliderPatches` 0.57 s). Full `ctest --parallel 4` (CI recipe, GCC): 119 of
119 pass. Game scenarios (Clang build): `game_racing --scenarios` 24 passed (4 scenarios x 6 variants, with the new
`stands_on_track`), `game_flight` 39, `game_platformer` 48.

**Racing.** The AI's first lap: 61.08 s (S28a: 61.57 s on the transitional model; the save/load variant 60.98 s,
within the scenario's 0.5 s); the AI (`DriverModel`) needed no retuning. `accelerates_on_track` keeps its checks
(> 12 m/s within 15..40 m of the start, four wheels down). Headless screenshots of `--demo` and `--demo --coop`
reviewed: the cars sit on the asphalt with four wheels on the ground at 77-87 km/h.

**Terraforming benchmark** (`TerrainEditBenchmark.ColliderPatches`, user decision 1; prototype hook, 1 m, no resident
tiles, 600 edits, three runs): `terrain_edit_ms` with the patches median 0.41 ms, **p95 0.80-0.81 ms** (budget 1 ms);
without colliders median 0.215 ms, p95 0.43 ms; `collider_patches` 2398 (4.0 per edit), `collider_rebuilds` **0**,
`collider_patch_samples` 711 728 (1186 per edit); the patch time per edit (median difference) 0.20 ms. The windowed
`game_world --benchmark terraform` gained the marker bodies and the keys and was not run (user decision 1).

**Deviations from the plan:**

1. **`WheeledVehicle::centerOfMassOffset`** (not in P19's sketch): P20 lowers the car's centre of mass, which
   `Collider::offset` cannot do (it moves the shape and its centre of mass together); the vehicle's body shape is
   wrapped in an `OffsetCenterOfMassShape`. **`gear` defaults to 0** (neutral, Jolt's start; the sketch said 1, which
   made a resting car creep forward at idle).
2. **The clutch and gear-switch timers are not written back** (P19 lists engine rpm, gear and the wheels): a car loaded
   during a gear switch continues with the clutch engaged; `LoadRestoresGearAndWheelSpin` saves after the switch and
   bounds the driven wheels' spin within 25 % after one step (wheelspin under full throttle), the free wheels within
   2 %.
3. **Wake rule**: throttle and steering wake a sleeping vehicle, the brakes do not (a parked car with the hand brake
   may sleep). The racing `vehicleSystem` pulls the hand brake without throttle below 1 m/s (on the sloped track a car
   in neutral rolled away).
4. **Anti-roll bars**: 6000 N/m (first tuning) threw the car over on landing from its spawn drop; the racing parameters
   and the engine default use Jolt's 1000 N/m.
5. **Spawn height**: the car is placed with every wheel at most at full droop above the surface under it (2 cm
   clearance) and drops onto its wheels; spawning at a nominal resting height put a wheel at its hard point on the
   sloped track.
6. **The collider patch reads only the changed samples exactly** and keeps the one-block ring around them from the
   shape (`GetHeights`; Jolt re-quantizes that ring anyway): with every patched sample read through `terrainSample` the
   headless benchmark's p95 was 1.09 ms (the hook reads of a world without resident tiles). The accuracy and drift
   tests (`PhysicsTerrain.*`) pass unchanged. `PhysicsStats::patchSamples` added.
7. **`VehicleState` v2** drops `surfaceHint` (the old ground queries) and carries the wheels as applied to the physics
   (`wheelCenter`, `wheelRadius`: the drawn wheels follow them, not the model, until a reload is applied by a respawn); `previousPosition` is still written in phase 4 by `vehicleSystem` (before the phase-5
   physics), the lap timer reads it in phase 5. A `reload_data` of the vehicle parameters applies when a car is placed
   on the track (spawn, respawn: `Collider` and `WheeledVehicle` are removed and added, `RigidBody` rewritten).
8. **New racing scenario `stands_on_track`** (four wheels down, at rest, at its height above the asphalt, a ray below
   the car hits the setup static), as the check that the track's collision mesh matches the drawn one.
9. **Schema**: the `WheeledVehicle` registration commit regenerates `schema.json`; the S27d goldens are not rewritten
   (S28a deviation 12, local review round 3).
10. **Local review round 3**: settings Jolt asserts on are data errors (no driven wheel, `maxSteerAngle` above pi / 2:
    no vehicle and a log line; `maxRpm <= 4000`: the automatic gearbox shifts at 75 % / 35 % of the rpm range instead
    of Jolt's fixed 4000 / 2000, `Vehicle.JoltAssertsAreDataErrors`); `M_PI` replaced in the vehicle test (MSVC).

**Not verified**: the windowed terraforming benchmark (not run by decision), MSVC (no Windows machine; CI checks it),
whether game_world's `TerraformBenchmark` assertion "no hook reads in the measured frames" still holds with the
collision sets' prefetch builds on the pool (the prefetch chunks around the markers are built in the warm-up frames,
but this was not run).

