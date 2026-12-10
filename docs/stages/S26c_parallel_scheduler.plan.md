# S26c: Parallel system scheduler

Status: implemented (2026-12-05).

## Goal

The systems of a phase that declare what they access run concurrently on the frame `JobPool` when their accesses do
not conflict. The result of a step equals the serial order in every case: the same components, structural log,
events, saves and `World::hash`. A system that declares nothing keeps today's behaviour. It runs alone, with
everything allowed. A debug validation mode catches an access the system did not declare, also in single-threaded
runs, so CI catches a missing declaration before it can cause a race.

The S26b follow-ups listed with S26c in the stage table (groups, direct storage, batch create/destroy) are **not** in
this plan. Each changes storage or structural-change paths with its own save, replication and order rules, and S26b
named a separate consumer for each (game NPC systems, S28 physics, stamping and `GroupLoader`). None of them is needed by the
scheduler, and the scheduler needs none of them. They keep their own stage rows (see "Out of scope" and the §22 change).

**Consumer, stated honestly.** No game or app sets `workerThreads` today (default 1, `World.h:116`; only tests set
it), no engine or game system uses `parallelEach`, and the real game systems chain-conflict (racing `vehicle` →
`lapTimer` → `driverPose`, flight likewise, `player_control` → `character_move`). The only concurrent pair today would
be `player_control` + `world_time`. S26b required a named consumer for each follow-up; the user decided to build the
complete scheduler now (2026-12-05), so that later game and engine systems are declared and scheduled from their first line. The
gain is shown by the benchmark; the games get a thread setting (`EngineAppSetup::worldWorkerThreads`, command line
`--world-threads N`; 0, the default, keeps `WorldSetup::workerThreads`, whose own default is 1) so a game can run its
world on the parallel schedule.

## Depends on

S26b (done).

## Rules that apply

- R-DET-1 and §8.6: a scenario gives the same result on every run. Here, additionally: the same result with the
  parallel schedule and any number of worker threads as with the serial order.
- R-SYS-1 / R-SYS-2: systems stay free functions. Structural changes during a step are commands, applied at the
  phase flush in recording order. The recording order must equal the serial order.
- R-PAR-1: parallelism through `parallelEach` inside a system and engine jobs on the frame `JobPool`. This stage
  extends it: concurrent systems with declared access (R-DOC-2 updates the rule).
- R-STATE-2 / R-STATE-3: the `Transform` change marks must stay correct when several systems mark blocks at once.
- R-REG-1 / R-REG-2: access is declared at registration, in C++ with types, with no string lookups.
- R-TEST-2: `engine/ecs/` and `engine/world/` change. `test_engine_ecs_benchmark` runs before and after; an idle and
  a moving `World::step` must not regress by more than 5 %.
- AGENTS.md test speed: the new `test_engine_scheduler` binary takes about 1 s. Scenario binaries keep their budgets:
  the new check reuses the Repeat variant's second run and adds no run.
- C++17 on GCC, Clang and MSVC without warnings. Exported symbols use `SAIGA_ENGINE_API`. No `thread_local` variable
  is exported across the DLL boundary; the context is reached through an exported function.

## Scope

### 1. Access declaration: `SystemAccess`

New `src/saiga/engine/world/SystemAccess.h` (header only):

```cpp
// World services a system can declare besides components. Read access may overlap; write access conflicts with
// any other access to the same resource.
enum class SystemResource : uint8_t
{
    Random,       // world.random(): write (the one PCG32 stream; users keep their serial order)
    Terrain,      // terrainHeight / terrainSample / terrainEdits reads (read; edits are exclusive-only, item 4)
    SpatialGrid,  // queryRadius (read; written only by spatial_grid, phase 6, exclusive)
    Outbox,       // world.send (write: appends to the step's outbox in serial order)
    Residency,    // chunkReady / spaceHasTerrain (read); residency().statsForUpdate() (write)
    Globals,      // global / readGlobal / spaceState / readSpaceState of a world- or space-state component: the
                  // component itself is declared as usual; the resource marks the state-entity lookup
    Count
};

class SystemAccess
{
   public:
    // The types of a view as written in world.view<...>() / ownedBy<...>(): `const C` reads C, `C` writes C
    template <class... C>
    SystemAccess& view();
    template <class... C>
    SystemAccess& reads();   // world.read / tryRead of components outside the system's views
    template <class... C>
    SystemAccess& writes();  // world.get / tryGet of components outside the system's views
    SystemAccess& reads(SystemResource r);
    SystemAccess& writes(SystemResource r);

    bool conflictsWith(const SystemAccess& o) const;  // a write of one overlaps a read or write of the other
    bool allowsRead(ComponentId c) const;             // in reads or writes
    bool allowsWrite(ComponentId c) const;
    bool allowsRead(SystemResource r) const;
    bool allowsWrite(SystemResource r) const;

    ComponentMask readMask, writeMask;  // S07's 256-bit mask by ComponentId (gains intersects(), ComponentMask.h)
    uint8_t resourceReads = 0, resourceWrites = 0;
};
```

- Components are identified by `T::id`, through the same `std::remove_cv_t` and constness rule `View` uses. The
  declaration is derived from the views by copying their template argument lists. That is the stage table's "access
  sets from the declared views": C++17 cannot inspect a function body, so the system names its views once at
  registration, and the validation mode (item 5) checks that the names are complete.
- `Transform` is a component like any other here (write = `get<Transform>` or a writable `Transform` in a view).
- Not declared, because a level never changes them:
  - pool membership (`has`, `alive`, `valid`), the hot flags and the owner table: they change only at a flush or
    between levels;
  - `events.read<E>()`: the previous step's queue is read-only during a step;
  - `world.context<T>()`: const by contract (`World.h:166`);
  - `localPeer`, `isHost`, and the members `phase`, `stepIndex`, `stepDt`.
- `Terrain` read covers `terrainHeight`, `terrainSample` and the thread-safe reads of `terrainEdits()`. Not
  `TerrainEditStore::contentHash`, which writes a cache and is main-thread only (`TerrainEditStore.h:98-100`): it is
  exclusive-only.

### 2. Registration

`SystemList` (`world/SystemList.h/.cpp`):

```cpp
struct System
{
    Phase phase;
    std::string name;
    SystemFn fn;
    RunOn runOn;
    std::optional<SystemAccess> access;  // nullopt: exclusive (runs alone, everything allowed)
};
void add(Phase phase, const char* name, SystemFn fn, RunOn runOn = RunOn::Host);      // exclusive, as today
void add(Phase phase, const char* name, SystemFn fn, RunOn runOn, SystemAccess access);  // declared
```

Usage, next to the system's file comment, which already lists what it reads and writes (R-FILE-1):

```cpp
s.add(Phase::Gameplay, "character_move", characterMoveSystem, RunOn::Both,
      SystemAccess().view<Transform, const CharacterIntent>()
          .reads(SystemResource::Terrain).reads(SystemResource::Residency).writes(SystemResource::Residency));
```

Declared in this stage, each verified by the validation mode in its scenarios:

- engine: `player_control` (`view<const Player, const PlayerInput, CharacterIntent>`); `character_move` (as above:
  it reads `chunkReady` / `spaceHasTerrain` and writes `residency().statsForUpdate().moverHolds`,
  `CharacterMoveSystem.cpp:35,43,53`); `world_time` (`WorldTime`, `Weather`, `Globals`: it uses `readGlobal` /
  `global<WorldTime>`, `WorldTimeSystem.cpp:41,50`);
- flight: `flightDemoPilot`, `flightModel`, `driverPose`;
- racing: `racingDemoPilot`, `vehicle`, `lapTimer`, `driverPose`;
- platformer: `characterController`. `platformerInteract` and `space_link` stay exclusive (spawn, transitions).
- `game_world`'s `lampPolicy` stays exclusive: it calls `setRenderMesh` (`Lamps.cpp:231`). `setRenderMesh` is a
  command during a step already (`World.cpp:2640-2645`), but `lampPolicy` stays exclusive in this stage (a later change may route `setRenderMesh` and declare it).

Every other engine system stays exclusive: `space_transition`, `behaviour_events`, `behaviour`, `owner_pose`,
`transform`, `spatial_grid`, `tick`, and the phase-7 systems. They touch World services (subtrees, the grid, the
residency, the replication) that are not resources. Any system that runs `GameObject` code is exclusive (§8.2).

### 3. The schedule

New `src/saiga/engine/world/SystemSchedule.h/.cpp` (engine-internal):

```cpp
struct ScheduleLevel
{
    std::vector<uint32_t> systems;  // indices into SystemList::systems(phase), ascending (registration order)
};
struct PhaseSchedule
{
    std::vector<ScheduleLevel> levels;
};
// The levels of one phase for one role (systems filtered by RunOn as in runStep)
PhaseSchedule buildPhaseSchedule(const std::vector<SystemList::System>& systems, RunOn skip);
```

- Level assignment is **monotone in registration order**: levels are runs of consecutive systems.
  - An exclusive system is a level of its own.
  - A declared system joins the current level if it conflicts with no system in it and the current level is not an
    exclusive one; otherwise it opens a new level.
  - A system is never hoisted above an earlier system. Hoisting (the first draft's `1 + max(level(j))` rule) breaks the
    serial order of the routed calls: with A, B conflicting and C free, C would join A's level and replay A, C, B.
    That order is observable: pending events are hashed in emit order (`EventQueues.h:101-112`), destroy order sets
    the hashed FIFO free list (`Registry.h:61`), and `remove<T>` then `add<T>` on one entity is legal serially but
    refused reversed (`World.h:1401-1402`, `1440-1444`). The real registration would hoist (`player_control`,
    `character_move`, then `world_time`).
- Why the result equals the serial order:
  - For every conflicting pair `j < i`, `level(j) < level(i)`, so `j` finishes before `i` starts.
  - Two systems in one level do not conflict on components or resources: disjoint writes, no write overlapping a read.
  - Routed calls are replayed after the level in registration order, and the levels are consecutive runs, so the
    replayed sequence of the whole phase is exactly the serial one.
  - So executing levels in order is a valid reordering of the serial order. Validation (item 5) checks component and
    resource access; other shared state (mutable context members, statics) is covered by the exclusive-only default
    rule (item 4) and the local TSAN run, not by validation.
- Built once per world for both roles, at the end of the World constructor (`SystemList` is fixed by then: `WorldSetup`
  owns it). `World::schedule(Phase)` exposes it for tests and the Engine tab.
- `World::setParallelSchedule(bool)` (default `true`) and `bool parallelSchedule() const`:
  - With the frame pool at 0 workers (`setWorkerThreads(1)`, the `ScenarioWorld` default), or with the flag off,
    `runStep` runs today's loop: registration order, one system at a time. Validation still applies, and routed
    calls are recorded and replayed at the same points (after each level of the schedule), so the serial and the
    parallel run differ only in concurrency.
  - With workers and the flag on, a level with two or more systems runs as one `pool.parallelFor(0, n, 1, ...)`, one
    chunk per system, also when only one of them has work this step (no per-step decision). A single-system level is
    called directly.
  - `WorldSetup::parallelSchedule` (default `true`) sets the flag at construction, so `ScenarioWorld` and the save/load
    swap (`ScenarioWorld.cpp:756`, which copies the thread count) carry it.
- Inside a level that runs concurrently (workers, the flag on, two or more systems), a system's own `parallelEach` is
  a nested `parallelFor` on the same pool, so it runs serially on that system's thread (a level run serially leaves it
  the whole pool) (`JobPool.h:29`). Its result is identical, since chunks are fixed (R-PAR-1). A system whose
  main work is a large `parallelEach` should stay exclusive, so it keeps the whole pool. The plan records this in
  §8.2, and the benchmark (item 7) shows the trade-off.
- Before each level: `rebuildOwnerCache()` if dirty, as today before each system. Nothing inside a level dirties it:
  `setOwner` is exclusive-only, and `NetOwner` changes are commands.

### 4. Shared state inside a level: routed, resource, or exclusive-only

A level task runs with a thread-local `SystemTask`. New `world/SystemTask.h/.cpp`, engine-internal:

```cpp
struct SystemTask
{
    World* world;
    uint32_t systemIndex;          // into the phase's SystemList entries
    const SystemAccess* access;    // never null inside a task (exclusive systems run without a task)
    std::vector<std::unique_ptr<Command>> deferred;  // routed calls (makeCommand, Commands.h), replayed in order;
                                                     // std::function would need copyable closures, and add<T> moves
                                                     // possibly move-only components (Commands.h:22)
    int parallelDepth = 0;         // parallelEach depth of this task (item 6)
    double milliseconds = 0;       // the system's time, added to the profiler after the level
    std::exception_ptr error;
};
SAIGA_ENGINE_API SystemTask*& currentSystemTask();  // function-local thread_local (no exported TLS variable)
```

The task is set for declared systems in serial runs too, so routing and validation behave the same with 1 thread.

Every World API that a system can call is classified. The starting list is the existing `checkNotParallel` call sites:
they already mark the APIs that are unsafe outside the caller's own entity. **Default rule: anything not listed as
Free, Component, Routed or Resource is exclusive-only.** It is enforced at the gateways: the escape hatches
(`registry()`, `profiler()`, `terrain()`, `residency()` except through the `Residency` resource's reads,
`structuralLog()`, `spatialGrid()`, the `...ForUpdate()` accessors) assert when a task is active. Public data members
(`hierarchyOrder`, `tickPlayerCells`) cannot be guarded; they become private with accessors in this stage,
or are documented as exclusive-only where an accessor would cost.

| Class | APIs | Inside a declared system |
|---|---|---|
| Free | `alive`, `has`, `valid`, `ownerOf` / `ownedBy` (cache built before the level), `events.read`, `context`, `localPeer`, `isHost`, the members `stepDt`, `phase`, `stepIndex`; the pure read `resolve` (`tierOnePosition` needs `Terrain`: a re-snapped instance samples the terrain) | allowed |
| Component | `view`, `viewAll`, `ownedBy<...>`, `read`/`tryRead` (read), `get`/`tryGet` (write); `global`/`spaceState` (write of the component, plus `Globals`), `readGlobal`/`readSpaceState` (read, plus `Globals`) | checked against `readMask` / `writeMask` (item 5) |
| Routed | `add`, `remove`, `destroy`, `events.emit`, `recordOrRun` | appended to `task->deferred` as a `Command` that makes the original call; replayed serially after the level |
| Resource | `random` (`Random`, write), `terrainHeight` / `terrainSample` / thread-safe `terrainEdits()` reads (`Terrain`, read), `queryRadius` / `forEachWithin` (`SpatialGrid`, read), `send` (`Outbox`, write), `chunkReady` / `spaceHasTerrain` (`Residency`, read), residency stats (`Residency`, write) | checked against the declared resource |
| Exclusive-only | `create`, `spawn`, `makePersistent`, `editTerrain`, `tombstone`, `moveToSpace`, `requestTransition`, `requestArrival`, `setOwner`, `ownerTeleport`, `reparentNow`, `setRenderMesh`, `queueAction`, `subtree`, `unloadNow`, `reloadChunkNow`, `loadSpaceNow`, `unloadSpaceNow`, `refreshSimulated` (writes the hot flags views read, `World.h:626`), `sendRaw`, `flushOutbox`, `onTerrainChanged`, `contentHash`, `hash`, and every escape hatch above | a fatal error in every build: `SAIGA_EXIT_ERROR` (as `World::send`, `World.h:339`), not `SAIGA_ASSERT`, which compiles out with `SAIGA_ASSERTS=OFF`; message "<op> in the declared system <name>: register it exclusive" |

`childCount` is private (`World.h:1201`) and there is no `World::parentOf`; children and parents are read through the
`Parent` component (Component class).

- **Routed calls replay the original call.** After the level joins, the tasks' `deferred` lists are replayed on the
  main thread: tasks in registration order, calls in recording order.
  - Each closure calls the ordinary public function (`World::add<T>`, `destroy`, `events.emit`) with
    `currentSystemTask()` cleared, so that function's record-time checks run exactly as in the serial order. The
    checks read only structural state (alive, flags, NetIds, pool membership, the link cache), and none of it changes
    within a level.
  - The commands then land in `World::commands` in serial order, and the events in their queues in serial order.
  - An assert during a replay names the system, with the replayed index set in `SystemTask`.
  - `create` and `spawn` cannot be deferred, because they return the reserved entity, and `Registry::reserve` grows
    the slot pages (`PagedArray::push_back` reallocates the page vector that concurrent views read). So they are
    exclusive-only.
- **Resources:** a write conflicts with every other declaration of the resource, so its users keep their serial
  order, for example the `Random` stream's draws. `Terrain` reads are safe concurrently: `TerrainSystem::hookSamples`
  is atomic, and stores change only in phase 7 and at flushes. `SpatialGrid` is written only by `spatial_grid`.
- **Change tracking:** `markTransformWritten` is already a relaxed atomic store (`Registry.h:330`). Two systems of one
  level never both write `Transform` (it is a declared write). Several systems may mark the same block at once,
  which is the case S26b designed for.
- **Logging:** `LogRing` is mutex-protected. Line order across concurrent systems may interleave. Logs are diagnostics,
  not state (not saved, not hashed); recorded in §8.6.
- **Profiler:** main thread only (`Profiler.h:27`). A task measures its time with `steady_clock` into `milliseconds`;
  after the join, `prof.add(systemScopes[p][i], ms)` runs in registration order. New counter `schedule.levels`
  (levels run in parallel per step).
- **Exceptions:**
  - Each task catches into `error`. After the join, the error of the lowest system index is rethrown and
    `abortStep()` runs as today; the other tasks' `deferred` lists are dropped with the step's commands.
  - Difference from the serial order, documented in §7.6: the level's later systems ran concurrently, so their
    effects may remain in an aborted step: component writes, `Random` draws of a sole `Random` user, residency stats
    and log lines. Levels are consecutive (item 3), so no system registered after the level's last one has run.
  - An aborted step is an error path. The serial order already keeps the writes of earlier systems in the phase, and
    the step index does not advance.

### 5. Validation mode

With `SAIGA_ASSERTS`, every component and resource access inside a `SystemTask` is checked once per call. A view is
one call per system; `get` / `read` are one call per entity in loops (e.g. `updateChildren`,
`TransformSystem.cpp:83-85`), so their check must be cheap: one load of a thread-local pointer through an exported
function and a null test when no task is active (exclusive systems), then a mask bit test.

- `World::view<C...>()`, `ownedBy<C...>()` and `Registry::view` call `checkViewAccess<C...>()`. Each `const C` needs
  `allowsRead(C::id)`, each `C` needs `allowsWrite(C::id)`.
- `get` / `tryGet` need a write, `read` / `tryRead` need a read. The check lives in `Registry`, with separate read and
  write entry points: `Registry::read<T>` and `tryRead` stop forwarding to `get<T>` / `tryGet` (today they do for
  non-Transform types), so a read never demands a write. Placing it in `Registry` also covers the global and
  space-state accessors (`World.h:428-446` call `reg.get` / `reg.read`); the escape hatch `registry()` is
  exclusive-only anyway.
- Cost: the RelWithDebInfo (asserts on) `test_engine_ecs_benchmark` is measured before and after; the overhead on
  `get` / `read` loops in exclusive systems must stay within 5 %. Release builds compile the checks out.
- The resource APIs check their resource. The exclusive-only APIs assert in every build, not only with asserts: they
  are unsafe, not only undeclared.
- The check hook for `ecs/` (which must not include `world/`): new `ecs/AccessCheck.h` with an exported
  `SAIGA_ENGINE_API const AccessCheck*& currentAccessCheck()` and `struct AccessCheck { const ComponentMask* reads;
  const ComponentMask* writes; const char* system; }`. `SystemTask` sets it.
- Failure message: `"<system>: view writes Health, not declared (SystemAccess::view<Health>)"`.
- Release builds skip the component checks, at zero cost. Routing and the exclusive-only asserts stay, since they are
  needed for correctness.

### 6. `parallelEach` inside a task

`Registry::parallelDepth` is global today. A level task's `parallelEach` would make another concurrent system's
`random()` or `emit` assert spuriously.

- The task counter is used only when the task itself runs inside a pool chunk (a level of two or more systems), where
  its `parallelEach` is a nested `parallelFor` and runs serially on the task's thread (`JobPool.cpp:168-173`). Then
  `ParallelGuard` increments the task's counter, and `inParallelEach()` reads it on that thread, exactly.
- Everywhere else (a declared system alone in its level or in the serial loop, and exclusive systems) the global
  atomic counter is used, as today. Such a `parallelEach` fans out to the workers (`JobPool.cpp:176-200`), which have
  no task; with a task-only counter their `add` / `emit` / `random` would no longer assert (`World.cpp:1757-1760`,
  `EventQueues.cpp:81-84`) and would race on `World::commands`.
- Validation inside such worker chunks: the task's `AccessCheck` pointer is installed in each worker for the chunk
  (set and cleared by `ParallelGuard`'s chunk wrapper), so the bodies are checked too.
- Death test: a declared single-level system at 4 threads calls `add` inside `parallelEach`.

### 7. Benchmark

`tests/test_engine_ecs_benchmark.cpp` with `SAIGA_ECS_BENCHMARK=full` adds a scheduler case:

- 10^4 entities with eight components `Work0..Work7` (each 8 doubles; 640 KB per system, cache resident), so the case
  is CPU bound and measures the scheduler, not DRAM bandwidth (10^5 entities at 0.3 ms per system would need about
  20 GB/s).
- Eight declared phase-4 systems, system `k` writing `Work<k>` with a fixed arithmetic kernel (a few dozen flops per
  entity) of about 0.3 ms serial.
- The same in a "chained" variant, where each system reads the previous one's component: eight levels, so this
  measures the scheduler's overhead.
- Eight tiny systems over 10 entities each: the per-level dispatch overhead.
- Reported: median step time with the serial order and with the parallel schedule at 1, 2, 4 and 8 threads, and the
  `World::hash` of every configuration (asserted equal in the default run too).
- Targets (local, Release, recorded in Results):
  - independent systems at 4 threads: <= 0.4x the serial step;
  - chained: within +10 % of serial;
  - tiny: the dispatch cost per level (a level's `notify_all` plus the wait for every worker, `JobPool.cpp:186-199`)
    reported in µs, ceiling 20 µs per level at 4 threads;
  - the idle and moving `World::step` cases of S26b: unchanged within 5 %.
- The default (ctest) form runs the independent case at 10^3 entities with 1 and 3 threads, checks equal hashes, and
  stays within the binary's 2 s ceiling.

### 8. The games' world threads

- `EngineAppSetup::worldWorkerThreads` and the engine command line's `--world-threads N` set
  `WorldSetup::workerThreads` of the game world (and of the host world with `--coop`, and of the scenario worlds of
  `--scenarios`). The setting's default is 0, a sentinel that keeps the nested `WorldSetup::workerThreads` (default
  1): without the flag a game that sets its world to 2 threads keeps 2. The value is shown in the Engine tab's system
  list together with the levels per phase.
- With 1 thread (the nested default) the step is today's serial loop, so no game changes unless started with the
  flag or setting its own count.
- Test: `EngineAppNoRender.WorldThreadsFlag` (the flag reaches the world; an invalid value is a command-line error).

## Out of scope

- **Groups, direct storage, batch create/destroy** (the S26b follow-ups): separate stages with their own plans and
  consumers. The §22 row of S26c names only the scheduler and lists them as later stages.
- A dependency graph with per-system start times (a later system starting before an earlier one finishes). Levels
  are simpler and deterministic to describe; a DAG executor needs a submit/wait API on `JobPool`, which S28 adds for
  Jolt. It can replace levels later without changing declarations.
- Running engine systems concurrently. `transform`, `spatial_grid`, `tick` and the phase-7 systems stay exclusive.
  Moving their inner loops to `parallelEach` (the remaining S26b follow-up text) is separate work with its own
  measurements.
- Concurrency across phases, or between a step and rendering.
- Finer-than-type conflicts (per entity, per field).
- An adaptive fallback that runs a level serially when its measured time is small. It would only be added if the
  tiny-systems overhead misses its target, and it would be recorded then. It keeps results equal, but makes the
  schedule depend on timing.

## Design notes

- **Opt-in by declaration.** An undeclared system is exclusive. No existing system changes behaviour unless it is
  declared, and a wrong declaration is caught by validation in its own scenarios. The safe default costs nothing: the
  serial loop is today's loop.
- **Deferring by replaying the call, not by duplicating the command logic.** The routed APIs have record-time checks
  (owner refusals, client-replicated subtrees, state-entity refusals) that read caches such as the link cache.
  Replaying the public call serially after the level runs those checks unchanged, in serial order, on unchanged
  structural state. A per-task copy of `World::commands` would have to reproduce them.
- **Why `create`/`spawn` are exclusive-only.** They return a reserved entity whose index depends on the reservation
  order. Their reservation also grows the slot pages that concurrent views read. Pre-reserving per system would make
  entity indices differ from the serial order and break saves and hashes. Gameplay spawners are usually event-driven
  and small, so this costs little.
- **One validation path for 1 and N threads.** The task context is installed for declared systems in serial runs too,
  so CI (1 worker in `ScenarioWorld`) catches an undeclared access deterministically. A race needs the parallel run;
  a missing declaration does not.
- **Equality is tested end to end.** The Repeat variant's second run uses the parallel schedule (item "Tests"), so
  every scenario of the engine (CI) and of the games (local, `--scenarios`) compares per-step hashes between the serial
  order and the parallel one, with no extra run.

## Tests

New `tests/test_engine_scheduler.cpp` (registered in `tests/CMakeLists.txt` inside `if (MODULE_ENGINE)`), worlds with
a few hundred entities:

- `Schedule.Levels`: conflict rules.
  - Read/read on one component shares a level; read/write and write/write do not.
  - A resource write conflicts with a read of it.
  - An exclusive system is a level of its own and a barrier.
  - Monotone levels: A, B conflicting and C free registered in that order give the levels {A}, {B, C}, never {A, C},
    {B}. A world where B (after A) `remove`s `T` from an entity and C `add`s `T` back gives equal results in both
    schedules (hoisted, the replay order C, B would refuse the add).
  - `RunOn` filtering gives different schedules for host and client.
- `Schedule.ResultEqualsSerial`: a world with six declared systems.
  - Disjoint writers, a reader of one of them, a `Random` user pair, an emitter pair, systems that `add`, `remove`
    and `destroy`.
  - 20 steps serially with 1 thread and with the parallel schedule at 4 threads.
  - Asserted per step: equal `World::hash`, equal structural log records, equal readable events in emit order.
- `Schedule.CommandsInRegistrationOrder`: two concurrent systems `add` the same component type to different entities
  and `destroy` the same entity. The flush order equals the serial order: the second `destroy` is dropped exactly as
  in the serial order.
- `Schedule.ExceptionLowestIndex`: two concurrent systems throw. The first system's exception propagates, the step
  aborts, and no deferred call is applied.
- `Schedule.ParallelEachInsideLevel`: a declared system uses `parallelEach` while a concurrent one calls `random()` and
  `emit` (no spurious assert). The result equals serial.
- Death tests (`#ifdef SAIGA_ASSERTS`, cheap fork):
  - an undeclared view write;
  - an undeclared `read`, and an undeclared `readGlobal`;
  - a `read` of a declared-read component passes (it no longer demands a write);
  - an undeclared `random()`;
  - `spawn` and `registry()` in a declared system (`SAIGA_EXIT_ERROR` in every build: tested without the ifdef);
  - all checked with 1 worker thread, to show validation does not need concurrency.
  - `add` inside `parallelEach` of a declared single-level system at 4 threads (item 6).
- `Schedule.ExclusiveUnchanged`: a world with only undeclared systems runs the serial loop. Its system profiler
  scopes and results are equal to the serial order (the `schedule.levels` counter differs and is not compared).

Scenario variants (`tools/ScenarioRunner.cpp`, `ScenarioWorld`):

- New `ScenarioOptions::compareSchedules` (default on). Run 1 of the Repeat variant forces
  `WorldSetup::parallelSchedule = false`; run 2 turns it on with at least 3 worker threads (`max(3,
  setup.workerThreads)`). If the setup already has more than one thread, run 1 keeps that thread count with the serial
  schedule, so the comparison is always serial vs parallel.
- `varyThreads` still varies the thread count between the runs: with `compareSchedules` run 1 uses 1 thread and run 2
  `max(3, setup.workerThreads)` (run 2 is never serial; Deviation 10).
  `ScenarioRunner.ThreadDependenceOnlyWithVaryThreads` (`test_engine_scenarios.cpp:1598-1613`) uses an exclusive
  `workerFlagSystem` whose result depends on the thread count; with `compareSchedules` its Repeat would now fail. That
  test sets `compareSchedules = false` and says why (a deliberate change of the test, the only one).
- The save/load swap copies `parallelSchedule` with the thread count.
- A mismatch report names both configurations.
- Every engine scenario binary (CI) and every game's `--scenarios` (local) therefore checks equality with no extra run.

Existing tests that must stay unchanged, except the one named above: all engine tests, the scenario binaries within
their budgets, and `test_engine_ecs_benchmark` (default form within 2 s).

## Done when

- The engine scenarios (CI) and `test_engine_scheduler` (CI) pass. The Repeat variant's per-step hashes are equal
  between the serial order and the parallel schedule at 3 worker threads.
- The four games' `--scenarios` pass locally with the declared game systems.
- Validation catches an undeclared access with 1 thread (death tests, CI); the exclusive-only gateways stop with
  `SAIGA_EXIT_ERROR`; the asserts-on ECS benchmark within 5 % (result: the `get` / `read` loops faster, the moving
  `World::step` +6 %, over this line; see Results).
- The benchmark's independent case at 4 threads takes <= 0.4x the serial step (local, Release). The chained and tiny
  cases are within +10 % of serial or their overhead is reported. S26b's idle and moving steps are unchanged within
  5 %.

## Verification

```shell
set -e  # every command below must pass
# build/ configured as in AGENTS.md but with -DSAIGA_BUILD_SAMPLES=ON (the games' scenarios need the samples)
cmake --build build --parallel
(cd build && ctest --output-on-failure --parallel 4)
./build/tests/test_engine_scheduler --gtest_print_time=1
fail=0; for g in world flight platformer racing; do ./build/samples/games/game_$g --scenarios || { echo "FAIL $g"; fail=1; }; done; test "$fail" = 0 || exit 1
# benchmark (build-bench as in AGENTS.md, with -DSAIGA_BUILD_TESTS=ON), before and after:
cmake --build build-bench --target test_engine_ecs_benchmark --parallel
SAIGA_ECS_BENCHMARK=full ./build-bench/tests/test_engine_ecs_benchmark
```

The scheduler case is not pinned with `taskset` (it measures threads). The S26b cases are run pinned as before.
Also run TSAN locally in a separate build directory (`SAIGA_DEBUG_TSAN=ON` does not build with GCC 15, Deviation 13):
`-DCMAKE_C_FLAGS=-fsanitize=thread -DCMAKE_CXX_FLAGS=-fsanitize=thread -DCMAKE_EXE_LINKER_FLAGS=-fsanitize=thread
-DCMAKE_SHARED_LINKER_FLAGS=-fsanitize=thread`, over `test_engine_scheduler` and the parallel Repeat runs of
`test_engine_scenarios`: no reported race.

## Files

- New:
  - `src/saiga/engine/world/SystemAccess.h`
  - `src/saiga/engine/world/SystemSchedule.h/.cpp`
  - `src/saiga/engine/world/SystemTask.h/.cpp`
  - `src/saiga/engine/ecs/AccessCheck.h/.cpp`
  - `src/saiga/engine/ecs/ComponentMask.h` (changed: `intersects`)
  - `tests/test_engine_scheduler.cpp`
- Changed:
  - `src/saiga/engine/world/SystemList.h/.cpp` (the access overload)
  - `src/saiga/engine/world/World.h/.cpp`: `runStep` levels, `setParallelSchedule`, `schedule`, routing in `add` /
    `remove` / `destroy` / `recordOrRun`, the resource and exclusive-only checks, validation in `view` / `ownedBy` /
    `get` / `read`
  - `src/saiga/engine/world/EventQueues.h/.cpp` (routed `emit`)
  - `src/saiga/engine/ecs/View.h`, `Registry.h/.cpp` (`ParallelGuard`, `inParallelEach`, the view check)
  - `src/saiga/engine/world/TransformSystem.cpp` (`registerEngineSystems`: declared `player_control`,
    `character_move`)
  - `src/saiga/engine/lighting/WorldTimeSystem.cpp`
  - `src/saiga/engine/tools/ScenarioRunner.cpp`, `ScenarioWorld.h/.cpp` (the parallel Repeat run, `compareSchedules`)
  - `src/saiga/engine/world/WorldSetup` (`parallelSchedule`), `src/saiga/engine/app/EngineApp` (`EngineAppSetup::worldWorkerThreads`,
    `--world-threads`)
  - `tests/test_engine_scenarios.cpp` (`compareSchedules = false` in the thread-dependence test)
  - `samples/games/{world,flight,racing,platformer}/` (declarations)
  - `tests/test_engine_ecs_benchmark.cpp`, `tests/CMakeLists.txt`
  - `src/saiga/engine/app/` Engine tab: the levels per phase in the system list (read-only)
  - `docs/engine_design.md`: R-PAR-1, R-SYS-1, §7.6 (aborts inside a level), §8.2 (declarations, levels), §8.5
    (threading table), §8.6 (log interleaving), §22
  - `AGENTS.md` (the engine layout line for `world/`; the test count)

## Deviations

Smallest sound changes where the code's reality differed from the plan; the design is otherwise as planned.

1. **`AccessCheck` carries the resources and the task's `parallelDepth` pointer** (the plan's struct had `reads`,
   `writes`, `system`). The resource checks and the exclusive-only gateways read the thread's `AccessCheck`, which is
   also installed on the workers of a system's `parallelEach` chunks, so they apply there too; `SystemTask` is only
   the routing state (it is not installed on workers: their `add` / `emit` / `random` hit the global `parallelEach`
   assert as before, item 6).
2. **A process-wide counter `installedAccessChecks`** (not in the plan): the threads with an installed access. The
   checks load it first and skip the thread-local lookup (an exported function returning a function-local
   `thread_local`) while no declared system runs anywhere. Without it the asserts-build `World::step` moving 10^5
   entities was 15-20 % slower (one TLS call per `read<Transform>` in the exclusive `spatial_grid`); with it the check
   is one relaxed load (Results).
3. **The const `registry()` is allowed** inside declared systems; only the non-const one is exclusive-only. Engine
   helpers that a declared system calls use it for registration queries (`hasWorldTime` / `hasWeather` in
   `world_time`), and component reads through it are checked by the registry anyway. `terrain()` and `spatialGrid()`
   are exclusive-only in both forms; `residency()` is the `Residency` resource (non-const: write, const: read).
4. **Public data members** (`hierarchyOrder`, `tickPlayerCells`, `hierarchyDirty`, `pendingChildTeleports`, ...) are
   documented as exclusive-only (`World.h`), not made private: the plan's alternative, since accessors on the engine's
   hot paths would cost and the members are engine state of exclusive systems.
5. **An assert during a replay** prints the replayed call's own message; the system's name is not in it.
   `saiga_assert_fail` has no hook, and wrapping each replayed call would cost. `SystemTask::replayIndex` holds the
   replayed call (a debugger shows the task), and the printed stack shows `World::runLevel`.
6. **Exceptions in the serial order** propagate at once, as before (the plan's lowest-index rule is for concurrent
   levels, where every system of the level runs). So with 1 thread nothing registered after the throwing system runs.
7. **`global<T>()` and `spaceState<T>()` need `Globals` read** (the plan's "plus Globals" left read or write open):
   the resource is the state-entity lookup, which is a read; the component write is checked as usual.
8. **`ScheduleLevel::exclusive`** marks the level of an exclusive system (the plan's struct had only `systems`).
9. **Tests**: the world tests of `test_engine_scheduler` register their systems in phase 8, which has no engine
   systems (phase 4 has the declared `player_control` and `character_move`, which would join the levels). The monotone
   remove/add world and the passing read of a declared read are tests of their own
   (`Schedule.MonotoneLevelsKeepRemoveBeforeAdd`, `Schedule.ReadOfADeclaredReadPasses`).
10. **`varyThreads` with `compareSchedules`**: run 1 uses 1 thread and run 2 the parallel schedule at max(3, the
    setup's threads), so the thread counts differ and run 2 still runs levels concurrently (CodeRabbit round 1: the
    first form gave run 2 1 thread, which made both runs serial).
11. **The benchmark kernel** is about 400 flops per entity (the plan said "a few dozen") to reach the plan's 0.3 ms per
    system over 10^4 entities on this machine (2.5 ms for the eight systems serially).
12. **The Engine tab** had no system list (the per-system times are in the Performance tab): a new collapsed
    "Systems" section shows the world threads, the schedule mode and the levels per phase.
13. **TSAN**: `SAIGA_DEBUG_TSAN=ON` does not build with GCC 15 (a pre-existing CMake bug: the sanitizer flags reach
    the compiler as one argument, "unrecognized argument to -fsanitize="); the TSAN run used `-fsanitize=thread` in
    `CMAKE_CXX_FLAGS` / `CMAKE_C_FLAGS` and the linker flags of a separate build directory instead.

## Results

Measured 2026-12-05 on the development machine (24 threads, NVIDIA GPU for the Vulkan tests; GCC 15.2), `master`
(the plan commit) against this stage, in separate build directories of the same configuration.

**Scheduler benchmark** (`SAIGA_ECS_BENCHMARK=full`, Release without asserts, not pinned; median step time, two
runs agree within 3 %):

| case (8 systems) | serial | 1 thread | 2 threads | 4 threads | 8 threads |
|---|---|---|---|---|---|
| independent, 10^4 entities | 2.49 ms | 1.00x | 0.50-0.51x | **0.27-0.28x** (target <= 0.4x) | 0.13-0.14x |
| chained (8 levels), 10^4 entities | 2.53-2.55 ms | 1.00-1.01x | 1.00x | 0.99x (target <= 1.1x) | 0.99x |
| tiny, 10 entities (1 level) | 0.0029 ms | 1.00x | +1.1-3.9 us | +3.9-4.5 us per level (ceiling 20 us) | +7.4 us |

Every configuration gives the same `World::hash` (asserted). The tiny case's absolute overhead is the dispatch of one
level (`notify_all` and the wait for every worker); it is reported, as the plan allows: a level of tiny systems is
slower in parallel than serially, a level of real work is not.

**S26b cases** (`taskset -c 2`, Release without asserts, `master` -> S26c): idle `World::step` 0.003 -> 0.003 ms
(10^5), 0.013 -> 0.013 ms (10^6); moving 1.484 -> 1.505 ms (+1.4 %, 10^5), 31.93 -> 31.72 ms (10^6); an empty world
with 100 systems 2.71 -> 2.83 us per step; spatial grid step 1.741 -> 1.744 ms; game objects 0.063 -> 0.062 ms; the
Registry medians unchanged within the run-to-run spread (random read 0.473 -> 0.416 ms ordered, 0.455 -> 0.385 ms
shuffled at 10^5: `read` no longer goes through `get`).

**Validation overhead** (asserts on, RelWithDebInfo, `taskset`, six alternating runs of each build): the random
`get` / `read` loop (`HundredThousandEntities`' random read) 1.54-1.63 -> 1.32-1.51 ms (faster: `read` has its own
path); `World::step` moving 10^5 entities 2.03-2.08 -> 2.15-2.25 ms (+6 %: the check of `read<Transform>` per moved
entity in the exclusive `spatial_grid`, one relaxed load after deviation 2; before it +15-20 %); the spatial grid step
2.28-2.48 -> 2.38-2.54 ms (+4 %); idle steps unchanged. **Deviation:** the moving step of the asserts build misses the
plan's 5 % line (R-TEST-2 above, acceptance) by about 1 %. It is the access check that validation needs in every
exclusive `read<Transform>`, already cut from +15-20 % by deviation 2; the shipped configuration (Release, no asserts,
the benchmark build of AGENTS.md) is +1.4 %. It is recorded here and in the PR for the merge decision, not narrowed
away.

**Tests**: `test_engine_scheduler` 11 tests in 27-30 ms. `test_engine_scenarios` 1.18-1.19 s -> 1.20 s (the Repeat
variant's second run now on the parallel schedule at 3 threads; no extra run); `test_engine_ecs_benchmark` (default)
0.85 s; `test_engine_app` 10.4-12.5 s on `master` and 10.4-10.5 s with S26c on this machine's GPU (unchanged; the
budget line is lavapipe's). The full `ctest --parallel 4`: 111 of 111 passed (36.7 s, GPU); the Vulkan and engine
tests on lavapipe (`VK_DRIVER_FILES=.../lvp_icd.json`): 65 of 65 passed. The four games' `--scenarios` pass (world 3,
flight 39, platformer 48, racing 18 runs), their Repeat runs comparing the serial order with the parallel schedule at
3 threads with the declared game systems validated.

**TSAN** (deviation 13: `-fsanitize=thread`, RelWithDebInfo with asserts, GCC 15): `test_engine_scheduler` (the 8
non-death tests: the parallel levels at 4 threads, `parallelEach` inside a level, exceptions) and
`test_engine_scenarios` (152 tests without the death test, every Repeat variant's second run on the parallel schedule
at 3 threads): no ThreadSanitizer report, all passed. The death tests were left out (a forked child under TSAN).

