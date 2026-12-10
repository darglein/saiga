# S26b: ECS performance

Status: implemented (plan review round 1, local review round 1 applied).

## Goal

The ECS hot paths (`src/saiga/engine/ecs/` and the World's per-step scans) are at least as fast as EnTT, the
reference sparse-set ECS, for the named operations of the S07 benchmark, measured on the same machine with the same
workload, and an idle `World::step` costs a fraction of today's. The iteration order of views, the structural log,
saves, the network format, `World::hash`, the committed goldens and content hashes and every existing test stay as
they are. Two differences are visible (Design changes): during `remove<T>` T's destructor and move assignment see
`has<T>() == false`, and a writable `Transform&` must be written in the step it was obtained in.

The ideas that go beyond EnTT by changing storage or adding APIs (direct storage, groups, batch operations, a parallel
system scheduler) are follow-up stages with their own plans and a named consumer (see "Follow-up stages").

## Depends on

S26 (the current `master`).

## Rules that apply

- R-STATE-2 (references valid until the next structural change), §7.5 (deterministic view order: unchanged here).
- R-PAR-1 (`parallelEach`: disjoint writes, fixed chunks; views nested in a `parallelEach` body read other entities).
- R-TEST-2 (performance changes measured before and after; a regression of more than 5 % is explained).
- AGENTS.md "Test speed": every test binary about 1 s (`test_engine_ecs_benchmark` is a ctest binary: 0.87 s today,
  ceiling 2 s); the long benchmark form is opt-in by environment variable.
- C++17 on GCC, Clang and MSVC without warnings (`SAIGA_WARNINGS_AS_ERRORS`); no C++20 library functions
  (`std::countr_zero`); exported symbols with `SAIGA_ENGINE_API`.

## Baseline

Measured on 2026-11-28 before any change (`master` 84b2209f7; Release, `SAIGA_ASSERTS=OFF`, GCC 15, idle machine,
`taskset -c 2`). The EnTT comparison is a local harness outside the repository (EnTT 3.13.2, single header; the same
workload in one binary, Saiga and EnTT alternating per repetition; EnTT entities carry an equivalent Transform and an
empty `Simulated` tag, since Saiga gives every entity both). Entities with Transform + 3 components created in index
order; "shuffled": a random half of the `Lifetime` and of the `Vitality` components removed and re-added in another
random order before the views, so the dense orders differ from each other and from the slot order. Medians of 21
repetitions (10^5) and 7 (10^6), in ms:

| Operation | 10^5 ordered | 10^5 shuffled | 10^6 ordered | 10^6 shuffled |
|---|---|---|---|---|
| create + 3 adds | 8.80 (1.39x) | 8.63 (1.30x) | 100.1 (1.35x) | 100.8 (1.36x) |
| `view<A>` | 0.256 (3.43x) | 0.251 (5.59x) | 4.00 (3.07x) | 11.80 (9.77x) |
| `view<A>` flagged (EnTT: `view<A, Simulated>`) | 0.213 (1.73x) | 0.240 (1.41x) | 3.44 (1.76x) | 12.16 (3.15x) |
| `view<Transform, A>` | 0.552 (1.09x) | 0.669 (1.05x) | 8.43 (1.02x) | 8.97 (0.93x) |
| `view<A, B, C>` | 0.259 (0.79x) | 0.927 (1.02x) | 4.56 (1.01x) | 32.3 (0.97x) |
| random `get` | 0.514 (0.83x) | 0.447 (0.76x) | 19.96 (0.74x) | 19.73 (0.73x) |
| remove + re-add on half | 0.424 (0.78x) | 0.565 (0.92x) | 8.58 (1.52x) | 11.30 (1.17x) |
| destroy | 9.42 (3.02x) | 9.78 (2.77x) | 94.9 (2.83x) | 99.5 (1.72x) |

(Saiga's time, in brackets Saiga / EnTT.) World level (Saiga only): idle `World::step` 0.437 ms (10^5) and 12.75 ms
(10^6), a step moving every entity 1.63 / 36.4 ms, `World::create` + 3 adds 13.3 / 151.5 ms, `World::destroy` 33.7 /
341 ms.

Causes found in the code and the profile of the idle step (the World's profiler, 10^6 entities):

- `view<A>`: per candidate the 40-byte `Slot` (alive, 32-byte mask, flags) and a sparse-page lookup for the pool that
  is walked in dense order (`View::accept`, `Accessor::get`).
- destroy: `Registry::destroy` tests 255 IDs; `World::destroyOne` has two more 256-ID loops.
- create: the mask clear in `reserveSlot`, two page checks per add.
- idle step: 7.0 ms in phase 6 (`buildChangedList`: a view over every Transform), ~5.7 ms at the step end
  (`shiftTransformFlags`: every slot and Transform); each touches every 96-byte Transform.

## Scope

1. **Benchmark harness** (first, before any change).
   - `tests/test_engine_ecs_benchmark.cpp`: the default run stays as it is (fast, ctest). `SAIGA_ECS_BENCHMARK=full`
     (like `SAIGA_STREAMING_BENCHMARK`) adds: warm repeated runs with the median (the first run reported apart), 10^5
     and 10^6 entities, a **shuffled** workload (random removes and re-adds before the views, so dense order and slot
     order differ and sparse lookups are not sequential), `World`-level operations (`World::create/add/destroy` with
     the structural log and, in a step, the commands; `world.view` with the Simulated filter; `ownedBy`), and the idle
     and moving `World::step`.
   - The EnTT comparison is **not** part of the repository (decided with the user): a local harness with the same
     Registry-level workloads on EnTT 3.13.2 and on Saiga in one binary; its numbers are reported in Results and in the
     PR.
   - Profile the idle `World::step` (perf) and record which scans cost what before item 5 is designed in detail.
2. **Bit iteration helpers.** `src/saiga/core/util/BitOps.h` (core, header only): `countTrailingZeros64`,
   `popCount64` (`__builtin_ctzll` / `__builtin_popcountll`, `_BitScanForward64` / `__popcnt64` on MSVC) and
   `prefetchRead` (`__builtin_prefetch` / `_mm_prefetch`); `ComponentMask::forEachSet(fn)` (ascending IDs) and
   `count()`. Tested in `tests/test_core_bitops.cpp` (new) incl. bit 0, 63 and the empty word.
3. **Destroy.**
   - `Registry::destroy` walks the set bits of the mask (`forEachSet`, ascending IDs: the order component destructors
     observe stays the same, `has()` of an earlier ID is false in a later destructor).
   - `World::destroyOne` counts the records with `ComponentMask::count()` and appends the removed records with
     `forEachSet` (the structural-log order, Transform first then ascending IDs, is unchanged).
   - Fix the comment at `Registry.cpp:222` (the order matters for the destructors; the log records are appended by
     `World::destroyOne` from its own snapshot).
4. **Views and the slot state.**
   - The driving pool's component is accessed by its dense position `k` (no sparse lookup for it).
   - A hot byte per slot in a separate `PagedArray<uint8_t>` next to `slots` (stable pages: `reserve()` may grow the
     slot arrays during a serial view): the alive bit and the flag bits (`kSimulated`, `kWorldState`, `kSpaceState`).
     It holds only these; the Transform change flags (item 5) are not in this byte (a view nested in `parallelEach`
     reads other entities' hot bytes while their owners write change flags). `Slot` keeps `generation`, `state` and the
     mask; the hot byte is derived state written at the same six sites as `state` and `flags` (`reserveSlot`,
     `activate`, `release`, `destroy`, `restoreSlots`, `clearForLoad`), checked by a debug-only consistency function the
     tests call.
   - A pooled view skips the alive test (pool membership implies an alive entity: every add checks alive, deferred adds
     on reserved entities are commands applied after `activate`, and `destroy` empties the pools first). A
     single-component view also skips the mask test. A multi-component view tests membership with the other pools'
     sparse lookups it needs for the access anyway instead of the 32-byte mask (measured against the mask test on the
     shuffled workload; the faster one is kept and recorded).
   - The flag filter reads the hot byte; `ownedBy` is unchanged.
5. **Per-step Transform change scans.** Design after the profile of step 1; the target is that an idle step does no
   per-entity work. The design to evaluate first, because it keeps the Transform API and detached copies:
   - The change state stays inside `Transform` (so `Transform t; t.setPosition(...); t.changedInThisStep()` and every
     detached copy in saves, replication and loading keep working without back-references).
   - The registry keeps a **dirty list** of slot indices whose Transform changed in this step. Setters cannot reach the
     registry, so the list is built where Transforms are written through the registry: `Registry::get<Transform>` /
     `World::get<Transform>` and the views' writable Transform access mark the slot as *possibly written* in a per-slot
     byte of a stable paged array (one byte per slot, written only for the entity being accessed: race-free under
     R-PAR-1); a per-64-slot summary is built serially at the end of the step. `shiftTransformFlags`,
     `collectChangedThisStep` and `buildChangedList` then visit only the possibly-written blocks, and within them only
     the marked slots (a written-but-unchanged Transform costs one check, as today).
   - Writes that bypass this path are listed and marked explicitly: `World::setLoadedTransform`
     (`ChunkEntitySystem.cpp:29-37`), `transforms[index] = Transform()` in `reserveSlot`, `restoreSlots`,
     `clearForLoad`, `markAllTransformsChanged` (`Registry.cpp:294`), the loader and replication paths that assign a
     whole Transform. A debug check (asserts builds, end of step) compares the marked set with a full scan, so a
     missed write path fails tests instead of skipping an entity.
   - If the profile shows another dominant cost, the item follows the profile instead and the change is recorded under
     Design changes. Kept only if the idle step with 10^5 entities is at least 5x faster.
6. **Create, add and remove.** Profile first, then remove redundant work: the mask clear in `reserveSlot`, `ensurePage`
   when the page exists (one branch), the entity-array growth policy in `ComponentPool::emplace`, the same for remove +
   re-add. No semantic change.
7. **Prefetch in multi-component views** (optional): `prefetchRead` of the components of candidate `k + d` in pooled
   multi-component views. Kept only if it wins by at least 5 % on the shuffled workload with GCC and Clang and does not
   lose with MSVC (a local MSVC measurement or, without one, MSVC excluded by `#ifdef`).

## Follow-up stages (separate plans, not in S26b)

Each needs a named consumer and its own save, replication and order rules; they come from the research for this plan:

- **S26c parallel system scheduler** — the largest gain over EnTT in a real frame (EnTT has no executor; Bevy and
  Unity DOTS have one). Per-system access sets derived from the declared views, a deterministic schedule whose result
  equals the serial order (concurrent only with disjoint write sets and no read-write overlap; commands recorded per
  system and applied in registration order), and the engine's own loops moved to `parallelEach` where R-PAR-1 allows.
- **Groups** (EnTT's owning groups for Saiga's pools: perfect SoA iteration for a declared component set). Open
  questions found in review: Transform has no pool (by-index access stays), the Simulated filter and `ownedBy` still
  need a per-entity test, saves write and load pools in dense order (the group prefix must be restored
  deterministically on load, incl. old saves and `GroupLoader`), HostReliable replication walks dense order, and an
  `add<B>` moves `A` components of other entities. Consumer: a game system over many entities (e.g. a game's NPCs).
- **Direct storage** (a component stored by entity index like Transform, with a membership bitset; views over
  Transform + direct components iterate the AND of the bitsets 64 slots per word). Open questions: `PoolBase`'s
  non-virtual dense interface used by saves, replication and views, element reset instead of destruction in
  `PagedArray` pages, the save section order. Consumer: S28 physics (`RigidBody`) if it is on most simulated entities.
- **Batch create/destroy** — per-entity structural-log records (one `prepare(n)`), plain components only, consumers
  unchanged. Consumer: stamping (`chunkStampSystem`) and `GroupLoader`.

## Out of scope

- Archetype or chunk storage (flecs, Unity DOTS): a redesign of pools, view order, saves and the structural log, with
  slower add/remove.
- Automatic SoA splitting of components by their `visit` fields (changes the `T&` access API).
- Changes to the `visit` field rules, the save format, the network format or `World::hash`.
- GameObject dispatch (10^4 objects: 0.07 ms per step).

## Design notes

- **Why parity is reachable.** Saiga and EnTT use the same storage model (sparse set, dense arrays, paged sparse
  arrays). The gaps come from Saiga's extra checks on the hot path, not from the model; this stage keeps every check but
  moves it to cheaper data (a hot byte, one lookup, set-bit walks) or drops checks that are implied (alive for pool
  members).
- **Where Saiga can beat EnTT.** Saiga knows its component IDs (<= 255, registered per world), stores every Transform
  by index, steps at a fixed rate and registers systems per phase. Item 5 (no per-entity work in an idle step) uses
  this here; the scheduler, groups and direct storage are the follow-ups.
- **Determinism.** No order changes: views still drive by the smallest pool's dense order or the slot order; the
  destroy order and the log order are unchanged.
- **Debug builds.** With `SAIGA_ASSERTS` the checks of `pool<T>()`, `checkAlive` and `checkNotIterating` stay; the
  targets are for Release without asserts. The default ctest run also prints the RelWithDebInfo numbers, so the
  development build does not get slower unnoticed.
- **Measurement.** Single cold runs moved by up to 3x on the loaded laptop during the baseline; the full benchmark
  reports medians of warm runs and the numbers in Results are taken with `taskset -c <core>` on an idle machine.

## Tests

- `tests/test_core_bitops.cpp` (new): the helpers on bit 0, 63, the empty word, all ones; `ComponentMask::forEachSet`
  and `count`.
- `tests/test_engine_ecs.cpp`:
  - `Ecs.DestroyRunsDestructorsInIdOrder` (components with IDs 1, 63, 64, 200 whose destructors record their ID and
    `has()` of the others; guards item 3 in the registry) and `World.DestroyLogsRecordsInIdOrder` (the structural log
    of a World destroy: Transform first, then ascending IDs).
  - `View.OrderMatchesReference`: a seeded random history (creates, adds, removes, destroys, reserves during a view)
    applied to the registry and to a straightforward reference model in the test; the order of `view<A>`,
    `view<A, B>`, `view<Transform, A>`, flagged views and `ownedBy` equals the reference after every operation; the
    hot-byte consistency check passes.
  - `TransformChanges.MatchReference` (item 5): random setter calls incl. bitwise-equal writes and teleports through
    `get`, views and `parallelEach`; slot reuse after a destroy in the same step; `World::setLoadedTransform`; a load;
    `markAllTransformsChanged`: the changed lists and `changedLastStep` equal a full scan.
  - `Ecs.TransformSettersChangeOnlyOnARealChange` (existing, a detached Transform) passes unchanged.
- The existing tests (`test_engine_ecs`, `_world`, `_save`, `_replication`, `_extract`, `_streaming`, `_unload`,
  scenarios, golden saves, committed content hashes) pass unchanged: the main check that nothing visible changed.
- Test time: `test_engine_ecs` and `test_engine_ecs_benchmark` stay within their budgets (the reference-model test uses
  a few thousand operations).

## Done when

- Absolute baseline numbers (Saiga and EnTT, idle machine) are committed under Baseline before the first optimization.
- With the local EnTT comparison at 10^5 and 10^6 entities, ordered and shuffled: `view<A>`, `view<A, B, C>`, random
  `get`, create + 3 adds, remove + re-add and destroy are each at most 1.1x EnTT's median; `view<Transform, A>` at most
  1.0x; the flagged view at most 1.1x EnTT's view with a `Simulated` tag.
- No operation of the full benchmark (Registry and World level) is slower than its committed baseline by more than the
  noise (2 %), in Release and in RelWithDebInfo with asserts.
- Idle `World::step` with 10^5 entities at least 5x faster than the baseline (item 5).
- All tests pass in the CI configuration; every test binary within its AGENTS.md budget.
- `docs/engine_design.md` §7.3-§7.5 and §8 (the hot byte, the change tracking), the S26b row and the follow-up rows in
  §22, AGENTS.md (`SAIGA_ECS_BENCHMARK=full`) are updated.

## Verification

- CI configuration: the AGENTS.md "Build (Linux)" recipe, then `cd build && ctest --output-on-failure --parallel 4`.
- Benchmarks (local, headless): the AGENTS.md benchmark build (`build-bench`) with `-DSAIGA_BUILD_TESTS=ON`, then
  `SAIGA_ECS_BENCHMARK=full taskset -c 2 ./build-bench/tests/test_engine_ecs_benchmark` and the local EnTT
  comparison, before and after each item.
- Headless world benchmarks for R-TEST-2: `SAIGA_STREAMING_BENCHMARK=full ./build-bench/tests/test_engine_streaming_benchmark`
  before and after. `game_world --benchmark` needs a window and is run only on request.

## Design changes

Found during the implementation (each measured with the local EnTT comparison before it was kept):

- **No stored component mask** (not in the plan). After the view and create fixes, add was still 1.35x and remove +
  re-add up to 1.6x EnTT. Without the mask write (an experiment) they dropped to 1.02x and 0.65x: the 32-byte mask in
  the 40-byte `Slot` was a cold cache line per add and remove. The mask is now derived: `has<T>`, `hasId` and `hasAll`
  ask the pools, `entityMask(e)` builds the mask from the registered pools (`pooledIds`), `destroy` walks the registered
  pools in ascending ID order. `Slot` shrank to 8 bytes. Semantics kept: in `destroy` a component leaves its pool
  before its destructor runs (the destructor sees `has() == false` for itself and every earlier component, as with the
  mask bits), and `clearForLoad` detaches every pool (`detachAll`) before it destroys any component
  (`destroyDetached`), as the mask clear did, and so does `~Registry` (CodeRabbit: the member destructors destroyed the
  pools one by one while `entityMask` reads every pool); structural changes from a destructor assert during both passes. One
  visible difference: during `remove<T>` / `removeById` T's own destructor (and, CodeRabbit, the move assignment of the pool's last element into the gap) now sees
  `has<T>() == false` (the mask bit
  was reset after the removal before; now consistent with `destroy`). The call sites that tested one bit of
  `entityMask` use `hasId` / `hasAll`.
- **Paged component storage** (not in the plan): `ComponentPool<T>` keeps its components in pages of 1024 elements
  (aligned raw storage, each T constructed in place in its own slot; views index a page's bytes, no T* arithmetic
  across separately constructed objects; a page stays allocated after a load replacement, as the vector kept its capacity). `std::vector` growth moved every component and touched twice the memory; add was 1.6x EnTT
  because of it. Views walk the driving pool page by page (contiguous inside a page), so single-component views stay
  faster than EnTT. References now survive pool growth (they still end at a removal, R-STATE-2).
- **Hot state**: 16 bits (alive bit 0x100 + the 8 flag bits: saves keep any flag byte, so bit 7 cannot be reserved) in a
  contiguous `std::vector` instead of a `PagedArray` (one load per candidate instead of two dependent ones: the flagged
  view at 10^6 went from 1.22x to 0.7x EnTT). Safe because views index it anew for every candidate (a `reserve()`
  during a serial view may reallocate it) and no structural change happens inside `parallelEach`.
- **Change tracking by blocks** instead of a per-slot byte with a summary: one relaxed-atomic mark per 64 slots, set by
  `get` / `tryGet<Transform>`, writable Transform views (once per block per traversal) and `markAllTransformsChanged`;
  a block stays marked while a Transform in it has a flag of the previous step (the shift clears the mark otherwise).
  `read<Transform>` does not mark. The bypass paths of the plan all go through `get<Transform>` (`setLoadedTransform`)
  or reset flags to zero (`reserveSlot`, `restoreSlots`), so no explicit marking was needed besides
  `markAllTransformsChanged`. `checkDerivedState` (full scans of the hot states and the marks) runs at the end of every
  step in asserts builds; it replaces the two full scans the release step did before, so asserts builds are not slower.
- **Create**: the asserts-only checks (`checkAlive`, `checkNotIterating`) are inline (a release build made an empty call
  into the DLL per operation); `PagedArray` pages of class types are constructed without a zeroing pass, and
  `push_back` reports a fresh element, so a new slot's Transform is not reset twice.
- **Multi-component views** use the sparse lookups (the mask is gone, so the choice of item 4 is settled).
- **Prefetch (item 7)** was not needed (every operation is below EnTT without it) and is not implemented.
- **Tests** are in a new binary `tests/test_engine_ecs_storage.cpp` (EcsStorage.*); `World.DestroyLogsRecordsInIdOrder`
  is `EcsStorage.WorldDestroyLogsRecordsInIdOrder` there.

## Results

Measured 2026-11-28 like the baseline (Release without asserts, GCC 15, `taskset -c 2`, the local EnTT harness;
Saiga's time in ms, in brackets Saiga / EnTT; baseline ratio for comparison):

| Operation | 10^5 ordered | 10^5 shuffled | 10^6 ordered | 10^6 shuffled | baseline ratios |
|---|---|---|---|---|---|
| create + 3 adds | 4.55 (0.74x) | 4.76 (0.76x) | 72.5 (0.89x) | 44.0 (0.80x) | 1.30-1.39x |
| `view<A>` | 0.059 (0.63x) | 0.044 (0.83x) | 1.24 (0.67x) | 1.14 (0.66x) | 3.07-9.77x |
| `view<A>` flagged | 0.063 (0.46x) | 0.056 (0.27x) | 1.95 (0.73x) | 2.06 (0.50x) | 1.41-3.15x |
| `view<Transform, A>` | 0.492 (0.61x) | 0.639 (0.69x) | 8.77 (0.80x) | 8.90 (0.83x) | 0.93-1.09x |
| `view<A, B, C>` | 0.245 (0.63x) | 0.632 (0.60x) | 4.19 (0.82x) | 24.7 (0.70x) | 0.79-1.02x |
| random `get` | 0.503 (0.68x) | 0.426 (0.63x) | 20.9 (0.69x) | 19.5 (0.69x) | 0.73-0.83x |
| remove + re-add on half | 0.333 (0.53x) | 0.439 (0.63x) | 4.39 (0.63x) | 6.78 (0.63x) | 0.78-1.52x |
| destroy | 2.10 (0.55x) | 2.34 (0.58x) | 22.0 (0.55x) | 31.5 (0.50x) | 1.72-3.02x |

(The load average was ~6 during this run; the ratios are from alternating repetitions. Absolute numbers of the
in-repo full benchmark: `SAIGA_ECS_BENCHMARK=full`.)

World level: idle `World::step` 0.437 -> 0.002 ms (10^5), 12.75 -> 0.012 ms (10^6); a step moving every entity
1.63 -> 1.52 ms (10^5), 36.4 -> 32.8 ms (10^6); `World::create` + 3 adds 13.3 -> 11.3 ms / 151.5 -> 128 ms;
`World::destroy` 33.7 -> 13.2 ms / 341 -> 132 ms.

In-repo benchmarks, `master` -> S26b (Release, pinned, the same session):
- `test_engine_ecs_benchmark` (default): create 13.5 -> 8.3 ms, `view<1>` 0.35 -> 0.10, destroy 11.8 -> 2.1, idle step
  0.55 -> 0.003 ms, moving step 2.08 -> 1.41, spatial grid step 2.30 -> 1.63, game objects 0.087 -> 0.056 ms, load of
  10^5 entities 117 -> 75 ms. The cold single-run `view<3>` reads 0.32 -> 0.37-0.41 ms (its warm median is faster:
  0.259 -> 0.204 ms in the harness, 0.208 ms in the full mode).
- `SAIGA_STREAMING_BENCHMARK=full`: step median 3.08 -> 1.66 ms (p95 4.09 -> 2.89), identical counters.
- `SAIGA_SAVE_BENCHMARK=full`: unchanged within the run-to-run spread (save() 22-23 ms, reload step 81-104 ms).

Done-when: every named operation is at or below 0.89x EnTT (target 1.1x; `view<Transform, A>` target 1.0x), the idle
step with 10^5 entities is ~200x faster (target 5x). All CI tests pass; the four games' scenarios pass in Release and
in the asserts build (the per-step `checkDerivedState`).

## Files

`src/saiga/core/util/BitOps.h` (new), `src/saiga/engine/ecs/{Registry.h,Registry.cpp,View.h,ComponentPool.h,
ComponentMask.h,PagedArray.h}`, `src/saiga/engine/components/Transform.h`, `src/saiga/engine/world/{World.h,World.cpp,
TransformSystem.cpp}`, `src/saiga/engine/save/{ChunkEntitySystem.cpp,WorldLoad.cpp}`,
`src/saiga/engine/streaming/SimulationSet.cpp`, the replication paths that assign a whole Transform
(`src/saiga/engine/net/Replication.cpp`), `tests/test_core_bitops.cpp` (new), `tests/test_engine_ecs.cpp`,
`tests/test_engine_ecs_benchmark.cpp`, `tests/CMakeLists.txt`, `docs/engine_design.md`, `AGENTS.md`, this file.
