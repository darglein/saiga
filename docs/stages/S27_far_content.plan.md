# S27: Far content

Status: implemented (plan written 2026-11-28 on branch `stage-s27`, based on `master` at 84b2209f7 with S24, S25 and S26
merged; two review rounds applied (cited as "review round N, finding X"); open questions answered by the user (defaults
accepted; frame-time and GPU budgets are reported, not gates: the games are tech demos); S27a implemented on branch
`stage-s27a`, S27b on branch `stage-s27b`, S27c on branch `stage-s27c`, S27d on branch `stage-s27d`, S27e on branch
`stage-s27e` (Deviations and Results below)).

Sections follow the stage plan template of S05; "Interfaces used", "Decisions", "Budget estimate", "Implementation
steps", "Risks", "Open questions" and "Design-doc amendments" are added for this stage, as in S24-S26 and S36. Decision
IDs use the letter **H** (unused by earlier plans: S20 A, S25 B, S26 D, S23a/S23b E, S19c/S23c/S36 F, S24/S25 G, S36 M).

**Split (H1).** One plan, five parts, each its own PR, merged in order and opened as stacked PRs (AGENTS.md "Pull
Requests"); every commit builds without warnings on GCC, Clang and MSVC and passes CI; each part stays below 100 changed
files (CodeRabbit's limit; the Files lists below are counted per file):

- **S27a: Far sets (local) (76 files).** Hierarchical counter ordering and the thinning curve in the content toolkit,
  `keptCount` with the placement version, far bands generated without chunk bases, far nodes (region quadtree, level 0
  included in far spaces, level >= 3 as 4 x 4-chunk sub-sets) with
  their summary of the local chunk state, the far disk cache, `FarContentSystem` (selection, pool jobs, install, live
  tombstones and re-snaps), per-instance importance levels with the level ratio, distance fade and per-mesh size
  compensation in the culling and the instance shaders, readiness, the `far_content` tool and the Engine tab section. Far nodes draw their meshes' last
  geometric LOD (no impostors yet). The test generator v3 and its committed hash entry.
- **S27b: Region levels over the network (35 files).** `RegionInterest` / `RegionSnapshot`, the host's region
  subscriptions, the client's region store, far content and coarse terrain tiles of far edits on streaming clients,
  the far hash in the handshake.
- **S27c: Impostors (50 files).** Billboard and octahedral impostors as a fifth LOD (two new pipeline classes),
  relightable atlases (albedo + coverage, normal + depth, roughness + metalness), the bake on the device and the offline
  tool `--bake-impostors`, the impostor shadow casters (cascades and shadow atlas), statistics, the comparison test and
  two goldens.
- **S27d: Retiring a generator version (51 files).** `Generator::retirement()`, stored placement bases (World state),
  the one-time background conversion after load and open, the blob section `BASE`, the record section `RBAS` and the index format 2,
  the `ChunkSnapshot` base flag bit, the far bases of retired chunks in region snapshots, goldens of both formats.
- **S27e: Flight to the horizon (tech demo) (21 files + 7 baked assets).** `flight_overworld` v2 (hierarchical slots,
  thinning curves), far content and impostors in the flight demo, `fullRadius` 1200 m, the `crossing` benchmark (32 km
  at 200 m/s, headless and windowed), the acceptance run.

The "until S27" deviations of the prototype fixture (`game_world` and racing on the float `HookGenerator` "prototype",
`#pragma omp` in `placeTrees`, the S02 goldens and the `game_world` benchmark baselines on it) move to a new stage
**S48 Prototype fixture retirement** (H18).

## Goal

Generated worlds are visible to the horizon (`docs/engine_design.md` §10.4, §10.12, §12.1, §13.2, §15.3, §22 row S27):

- **Far content**: a region quadtree per space whose level-L node holds the tier-1 instances of its 2^L x 2^L chunks
  with `counter < keptCount(version, slot, L)`: an exact subset of the chunk content under the same `InstanceKey`, so
  tombstones apply at every level and near and far content match. Far sets are generated without generating chunk
  bases (point queries of the composed height), on the streaming pool, cached on disk. Thinning is slow by default and
  chosen per generator slot by the game; where far content shows and how large it is drawn are render settings.
- **Edits reach far content**: tombstones hide instances at every level, terrain edits re-snap far `ReSnapOnEdit`
  instances; clients far away receive per-node modification summaries (region levels) and see the same far content as
  the host, and the coarse terrain shows far edits.
- **Impostors**: every far-content mesh has a relightable impostor as its last LOD, billboard or octahedral per mesh,
  baked offline (`--bake-impostors`) or on the device when the asset is missing; impostors cast shadows in the far
  cascades.
- **Retiring a generator version**: a game can stop generating old placement versions; worlds that contain chunks of
  such a version store their generated bases once (in the background after a load or open), and clients receive those
  bases.
- **Tech demo**: the flight demo shows forests, rocks and ruins to the horizon over its 32 km world; a flight across
  the world at 200 m/s with 0 streaming stalls (local); p99, max frame time and the far GPU time are reported, not
  gated (the user, 2026-11-28: tech demos, no ms budget for the content).

## Depends on

- **S26** (`S26_world_network.plan.md`): `ChunkSnapshot` and its flags (D15: "the stage that first retires a version
  adds a flag bit"), `ClientChunkSync` (`hold` / `release`, `state`), `HostChunkSubscriptions`, `GenerationInfo`,
  `JoinRequest::Generator`, `kProtocolVersion`, `NetSchema` (templates section), `WorldConfig::network`
  (`NetworkConfig`), epochs and `Resync` v2, the host + client streaming scenarios.
- **S25** (`S25_world_save_directory.plan.md`): the record sections (`RTER`, `RREC`, `RGRP`, `RSPC`), `RecordContent`,
  `IndexSummary` / `CIDX` (format 1), `ChunkStore`, `SaveDirectory`, `SaveFileSystem` / `MemorySaveFileSystem`,
  `zstdCompress` / `zstdDecompress`, G2 (modification state in memory), G17 (retiring deferred to S27), the golden
  `data/tests/engine/save_dir_s25/`.
- **S24**: `ChunkResidency` (placements held for resident chunks), `StreamingPool`, `StreamingSettings`, the stall
  counters (`streamingStalls`), `StreamingAnchor`.
- **S23c**: `OverworldGenerator` "flight_overworld" v1, `data/flight/content_hashes.json`, the scenario
  `flight_content_hashes`.
- **S23a / S23b**: the generation pipeline, `ContentCache`, `ContentSource`, `ChunkInputs`, `generateChunkPlacement`,
  `composedHeight` / `excluded` (`gen/SitePatch`), the content lint, `checkContentHashes`, `ChunkRecords`, tombstones,
  `ContentRenderSystem` (`View` / `Players`, the record diff, the re-snap queue), `World::onRecordChanged`.
- **S36a2 / S36b**: `ShadowPipelineTable` (the impostor class's slot: "a class without an entry casts nothing: S27's
  impostor class ... register theirs with setEntry"), the multi-view culling (cascade and atlas views), `shadeSurface`
  (`lighting.glsl`), `SceneLightingSet`, golden mode (`goldenSceneParameters`).
- **S18 / S19a / S20 / S22**: `MeshPool` (records, buckets per class), `InstanceBuffer` (sets of any `RegionId` level),
  `SceneCulling` (count / scan / write passes), `StaticInstance` (the reserved `flags`), `TerrainSystem`
  (`setContentView`, `updateView` / `completeView`, readiness), `TerrainVisualPatch` (`mergeTile`, `mergedHeights`),
  `TerrainEditStore`.

Not done and therefore left to the later stage (§22 "the stage that is done later implements it"): **S30** (placed
pieces: merged far meshes per region and the piece input of the summaries; S27's summary format has no piece section
and S30 adds one), **S34** (skinned impostors), **S43** (textured material parameters in the bake; S27 bakes the
flat-colour model, the `SmoothTextured` base colour and the prototype foliage), **S37** (quality tiers map to
`FarContentSettings`; S27 reports the far GPU time against §17.10, the gate comes with S37).

## Rules that apply

- **R-CONTENT-1**: the hierarchical order, the thinning curve, far band generation, the version runs, the level-L delta
  interpolation of re-snapped far instances and the stored-base codec are integer only; the new toolkit files are in
  `engine/content/gen/` and linted (`ContentLint`); the far digest of the committed hash file is reproduced on GCC,
  Clang (with `SAIGA_CONTENT_UBSAN=ON`) and MSVC.
- **R-PAR-1**: far bands, node assembly, disk-cache IO and impostor file reads run on the streaming pool; installs,
  diffs and sink calls on the main thread; bakes in a frame's transfer (GPU).
- **R-MECH-1**: which slots thin how fast (`FarThinning` per slot, in the game's generator), whether a space has far
  content (`SpaceTemplate::farLevels`), the full-detail distance, the view distance, size compensation and budgets
  (`FarContentSettings`), the impostor kind and size per mesh (`ImpostorOptions`) and whether a game retires versions
  are game decisions.
- **R-DET-1 / R-NET-1**: far content is visual (never read by the simulation, not in `world.hash()`); host and clients
  derive it from the same inputs (H11); stored bases are saved state (saves, snapshots) but **not** in `world.hash()`:
  a stored base is a pure function of (seed, pin, chunk, record version), the record is hashed already, and the
  background conversion (H16) would make the hash depend on pool timing (review round 2, M5).
- **R-SAVE-1 / §15.2**: new optional blob section `BASE` (format 1), record section `RBAS` (format 1), `CIDX` format 2
  reading format 1; `save_dir_s25/`, `save_s23a.bin`, `save_s23b.bin`, `save_v1.bin` keep loading.
- **R-REG-1 / R-REG-2**: the new messages in `registerEngineMessages` with `EngineMessage` IDs; the tool in
  `registerWorldTools`.
- **R-FILE-1**: one class per file (`FarContentSystem`, `FarCache`, `FarBaseBuilder`, `HostRegionSubscriptions`,
  `ClientRegionSync`, `StoredBases`, `ImpostorAtlas`, `ImpostorBaker`); value types in `ChunkContent.h`,
  `FarSummary.h`, `RenderSceneTypes.h`.
- **R-TEST-1 / R-TEST-2**: unit tests per mechanism, the four required CI tests (Tests), a headless Vulkan test per
  render feature and goldens where images change; `RenderScene` and culling change (S27a, S27c): the benchmarks before
  and after (Benchmarks).
- **R-MCP-1**: `far_content` (generic name, description, `handleMessage` test); `chunk_info` gains `stored_base`
  (S27d), `world_status.net` gains the region counters (S27b).
- **R-DOC-1 / R-DOC-2**: every existing name below was grepped at 84b2209f7; design changes in "Design-doc amendments".
- AGENTS.md "Test speed": each new binary about 1 s; small spaces (16-32 chunks at 2 m), a shared `ContentCache`,
  `RecordingRenderSink` where no image is needed, small render targets.

## Current state (grep of `src/saiga/`, 84b2209f7)

- `Generator::keptCount(uint32_t slot, int level)` is declared [S27] and checked at registration
  (`GeneratorList.cpp`: `keptCount(slot, 0) == candidatesPerChunk`, non-increasing) but never called. Implemented by
  `FlatGenerator`, `AuthoredSpaceGenerator`, `HookGenerator` (0), `TestTerrainGenerator` (`n >> level`, 0 from 15),
  flight's `OverworldGenerator` (`n >> level`, 0 from 16) and five test generators in `test_engine_content.cpp`.
- Candidate counters are **row-major grids** in every generator (`i = counter & 31, j = counter >> 5` in flight;
  `& 127 / >> 7` and `& 31 / >> 5` in the test generator): a prefix `counter < k` is the first rows of a chunk, not a
  spatially thinned subset. The committed hashes of these released versions (test_terrain v1, v2; flight_overworld v1)
  hash these counters.
- `StaticInstance::flags` (uint16) is reserved and written 0 everywhere; the count pass ignores it.
- `MeshLods` has 1..4 LODs; the bucket entry packs the LOD in 2 bits (`bucket | (l << 30)` in `instance_count.comp`);
  `RenderStatistics::instancesPerLod` has 4 entries; `pipelineClassCount = 5`.
- `ContentRenderSystem` (View) wants every chunk within `fullRadius` and removes beyond `fullRadius + 256 m`; flight
  sets `fullRadius = 3000` (about 510 sets, 39 000 drawn instances at the demo's screenshot).
- No stored base exists; `ChunkSnapshot` rejects unknown flag bits (bits 0-2 used).
- `World::spaceReadiness` comments "S27 far content"; `TerrainSystem::setContentView` is the one hook through which
  the view updates reach the content render system.

## Interfaces used (existing names)

- Content: `Generator::{candidate, candidatesPerChunk, keptCount, slots, grassMask, version, name}`, `GeneratorSlot
  {name, flags, meshes}`, `Candidate`, `SlotFlags {ReSnapOnEdit, TombstoneOnEdit}`, `TierOneInstance`, `ChunkBase`,
  `ChunkPlacement`, `ContentHashes`, `ChunkInputs`, `generateChunkPlacement`, `composedHeight`, `excluded`,
  `SiteContent`, `hashTierOne`, `GeneratorList::add` and its checks, `GenerationPipeline::{space, spacePtr,
  contentSource, chunkPlacement, height, staticList, plans}`, `SpaceGeneration {generator, generatorName, pinned,
  current, plan, siteContent, planHash, openWorld}`, `ContentCache`, `ContentSource::{placementInJob, baseInJob}`,
  `generatePlacement`, `ContentRenderSystem::{viewUpdate, recordChanged, terrainChanged, readiness, setOf,
  buildInstances}`, `ContentRenderSettings`, `ChunkRecords`, `ChunkRecord`, `kMaxChunkTombstones`,
  `contentRotation`, `contentScale`, `checkContentHashes`, `ContentLint`.
- World: `World::{effectivePlacementVersion, effectiveRecord, onRecordChanged, onTerrainChanged, terrainEdits,
  terrainSample, spaceReadiness, contentRecords, generation, generators, contentRender, setRenderSink, residency}`,
  `WorldSetup::{sharedContent, dataDirectory, renderAssets}`, `SpaceTemplate::{fullRadius, sizeChunks, baseSpacing}`,
  `validateSpaceTemplates`, `NetworkConfig`.
- Terrain: `TerrainSystem::{setContentView, updateView, completeView, readiness}`, `TerrainEditStore::{hasDeltas,
  chunks}`, `TerrainVisualPatch::{mergeTile, mergePyramid, mergedHeights}`, `terrainSurfaceUnits`.
- Network: `ClientChunkSync::{hold, release, state}`, `HostChunkSubscriptions`, `ChunkSnapshotMessage`,
  `kSnapshotZstd/Deltas/Record`, `GenerationInfo`, `generationInfoOf`, `JoinRequest`, `JoinReject`, `kProtocolVersion`,
  `NetSchema::fromWorld`, `Replication::{extract, commit, abort}`, `EngineMessage`, `WireReader`, `Varint.h`,
  `TerrainDeltaCodec`.
- Save: `kSaveSections`, `SaveSectionEntry`, `ParsedSave`, `RecordContent`, `IndexSummary`, `kChunkIndexFormat`,
  `kRecordFormat`, `kTagRec*`, `ChunkStore`, `SaveDirectory`, `SaveFileSystem`, `MemorySaveFileSystem`, `diffSaves`.
- Render: `RenderSink::{registerMesh, addInstanceSet, updateInstances, removeInstance, removeInstanceSet}`,
  `VulkanRenderSink`, `RecordingRenderSink::{instanceSet, instanceSetAt, instanceSets}`, `RenderScene::{addMesh,
  addInstanceSet, statistics, takeStatistics, trackMeshStatistics, setFoliageTexture}`, `MeshLods`, `MeshLod`,
  `MaterialData`, `PipelineClass`, `StaticInstance`, `RenderStatistics`, `MeshPool::{Bucket, rebuildLayout,
  pipelineClassIndex}`, `SceneCulling` (`WorkChunk`, `CullView`), `ShadowPipelineTable::{Entry, defaultEntry,
  setEntry}`, `SceneLightingSet`, `shadeSurface`, `RegionId`, `regionOrigin`, `InstanceKey`.
- App and games: `EngineApp`, `EngineAppSetup::benchmarks`, `engineMain` (`--benchmark`, `--headless`),
  `WorldBenchmark` (`summarize`), `DebugUi` (Engine tab sections), `registerWorldTools`, `flightSpaceTemplate`,
  `flightRenderAssets`, `FlightRender`.

## Decisions

- **H1 Five parts.** a (far sets, local), b (region levels over the network), c (impostors), d (retiring), e (flight).
  Reasons: a is the core every other part needs and is testable without a network or impostors (far nodes draw the
  last geometric LOD); b is a self-contained protocol addition (S26's pattern); c is render-only and needs a's far
  nodes for its far-cascade test; d is orthogonal (save, snapshots) but its region far bases need b; e needs all and
  holds the binary assets and the acceptance. A three-part split (a+b, c, d+e) would exceed 100 files in the first and
  the last part.
- **H2 Hierarchical counter order is content of a generator version.** The engine toolkit gets
  `hierarchicalCell(seed, counter, bits, i, j)` (`gen/HierarchicalOrder`): the cell of a 2^b x 2^b grid whose index
  digits (coarse to fine) are the counter's base-4 digits from the least significant up, each XOR-scrambled per block
  (`contentHash64(seed, k, scrambled prefix) & 3`). It is a bijection, and every prefix of length `q * 4^k` holds
  exactly q cells of every depth-k block (stratified at every level; per-chunk scrambling avoids a regular pattern of
  dropped cells). Reordering the counters of a released version would change its `tier1` hashes and the keys that
  tombstones name, so it is never done: **a new generator version** adopts the order (the test generator v3 in S27a,
  `flight_overworld` v2 in S27e). Released versions keep their order; their `keptCount` becomes `n` at every level
  (the subset property holds for any order, but a row prefix would thin by half-chunk stripes, and every resident chunk
  of a visited flight world has a v1 record: such chunks show their full content in far nodes; `keptCount` of released
  versions was never used, so nothing pins S23c's `n >> L`; review round 2, m14). The committed entries of test_terrain v1/v2 and flight_overworld v1 do not change (checked by the existing
  hash tests).
- **H3 `keptCount` takes the placement version.** `virtual uint32_t keptCount(uint16_t version, uint32_t slot, int
  level) const = 0;` A far node evaluates each chunk at its effective placement version (§10.4), and the versions of
  one generator may order counters differently (H2). Registration checks per version `1..version()`, slot and level
  `0..kMaxFarLevels - 1` (10: levels 0..9, the 512-chunk maximum of a space): `keptCount(v, s, 0) ==
  candidatesPerChunk(s)`, non-increasing in the level. Every implementer is updated in S27a (released row-ordered versions: `n` at every
  level, H2).
- **H4 What a level holds is generator content; where and how large it shows is a render setting.**
  - Content (`FarThinning`, `gen/FarThinning.h`, linted): per slot a curve of per-level keep fractions in Q16 and a
    minimum fraction, `kept(0) = n`, `kept(L) = max(min(n, ceil(n * minimumQ16 / 65536)), (kept(L - 1) *
    keepQ16[L - 1]) >> 16)`, constant beyond level 9; the products are computed in `uint64_t` (n <= 2^24 by the
    registration bound, so `n * 65536` fits; review round 1, finding 21). The default `kDefaultFarThinning` is **very
    slow** (the user's decision): keep **0.85** per level (55706), minimum 1/32 (2048), so with the default render ratio
    `r = 2` (below) the density per area at a distance falls only as `d^-0.234`. The content curve is the **slowest
    thinning the game will ever show** (it fixes which instances exist at each level; it cannot be loosened later for
    visited chunks, whose records pin their placement version, S25); faster thinning is a render setting (`levelRatio`,
    below). A game chooses a curve per slot in its generator (`keptCount(v, s, L) = farKeptCount(curveFor(s),
    candidatesPerChunk(s), L)`), e.g. slower for trees, faster for small rocks.
  - Why content: the curve decides which instances exist in a far node. Host and clients must build identical nodes
    (the region summaries filter tombstones by it, H11; far bases of retired chunks too, H16), the disk cache keys on
    it, and the far digest of the committed hash file pins it for released versions (a changed curve is a new
    generator version, a placement-only version that affects new chunks only). It does not change chunk content, so the
    chunk hashes do not cover it; a per-generator `farHash` (FNV-1a 64 seeded `saiga.far.thinning.v1` over the name
    and every `keptCount(v, s, L)`) goes into the far cache key, the generation info and `JoinRequest` (S27b; a
    mismatch is `JoinReject{Generators}` "far thinning of generator X differs").
  - Render settings (`FarContentSettings`, per world, runtime, not saved; S37 maps quality tiers to them): the
    full-detail distance `D0`, the **level ratio** `r` in (1, 2] (`levelRatio`, default 2), the view distance, the fade
    band, size compensation, the projected-size cull and the budgets. An instance of importance λ is visible up to
    `V(λ) = D0 * r^λ` (H5), so the density at distance d is `kept(λmin(d)) / n` with `λmin(d) = ceil(log_r(d / D0))`:
    a smaller `r` thins faster (r = 1.48 with the 0.85 curve gives the density of a 0.75 curve at r = 2, `d^-0.415`, up
    to `V(farLevels - 1)` (5.8 km at r = 1.48 and `farLevels` 5); beyond it the density stays at the top level's
    `keep^farLevels` (0.44), the floor of run-time thinning; review round 2, m5), a smaller `D0` thins nearer, neither
    changes content. This is the game's (and S37's) live thinning control (review
    round 1, finding 8). The installed nodes always hold a superset of the visible instances for any `r <= 2` (H5's
    selection uses `V(L - 1)` with the same `r`), so the no-pop invariant holds for every setting and peers may differ.
- **H5 Per-instance importance level and distance visibility (no pops).** The importance level of a tier-1 instance is
  `λ = max {L in 0..farLevels : counter < keptCount(v, slot, L)}`. It is visible while its distance to the camera is
  below `V(λ) = D0 * r^λ` (`r` = `levelRatio`, H4; `λ = farLevels`: up to the view distance, encoded as the reserved
  value 14 in the flags so the GPU needs no `farLevels`, review round 1, finding 4), with a scale fade over the last
  `fadeBand` (15 %) of that distance. The limit of **every** far-managed instance, λ = 14 and 15 included, is
  `min(V(λ), viewDistance)`, with the fade band on that minimum, so lowering the view distance (or a node dropped
  beyond it) never pops (review round 2, M3). The distance is always measured from the **instance origin** (the placed
  position, not the compensated sphere centre), in the count pass and every vertex shader alike. A level-L node (L >= 1) holds exactly the instances with `λ >= L` of its chunks (the subset
  property); it may replace its four children where no `λ = L - 1` instance can be visible, i.e. where the node's
  horizontal distance to the camera is at least `V(L - 1)`. Selection: from the roots, refine a node of level L while
  its horizontal distance is below `V(L - 1) * (1 + h)` while not refined and below `V(L - 1) * (1 + 2h)` while
  refined (`h` = `hysteresis`, 0.15), down to level 0 (far nodes of one chunk in far spaces, H7). Horizontal distance is a lower bound of every
  instance's 3D distance, so an instance that should be visible is always in an installed node: a swap of a parent and
  its children never pops (the instances of both coincide, the extra ones are beyond their `V`). Swaps are atomic: the
  replacement is installed and the replaced nodes removed in the same update, only when all replacement nodes are built
  (as CDLOD). With `r = 2` the node size grows with the distance at a constant ratio (`256 * 2^L / V(L - 1) = 512 /
  D0`), which is the level selection by projected size (§10.4); with `r < 2` far nodes are larger relative to their
  distance (more instances culled per node by the count pass, still correct). Installed nodes of level L >= 3 are
  split into **sub-sets of 4 x 4 chunks** (`addInstanceSet(RegionId{space, 2, bx, bz}, ...)`, one set per level-2
  block of the node, each with its own bounds), so CPU culling rejects most of a large node per view and the count pass
  sees only the sub-sets in the frustum (review round 1, finding 18). A sub-set's `RegionId` equals a level-2 node's;
  they never coexist (an area has one installed node), so `RecordingRenderSink::instanceSetAt` stays unambiguous.
- **H6 GPU side of H5.** `StaticInstance::flags` (bits 0-3: λ, 14 = up to the view distance (the top level), 15 =
  always (static parts); bit 4: far-managed; other bits 0) written by `FarContentSystem`. Size compensation is a
  per-mesh render option (`MeshLods::farCompensate`, a bit in the mesh record; set by the game for trees,
  never for prefab static parts, whose walls would leave their composition; review round 1, finding 11) and applies only
  to far-managed instances with λ < 15. The count pass rejects a far-managed instance beyond `V(λ)` and, for every
  far-managed instance, below `minPixels` of projected diameter (default 0.75 px of the main camera); every instance
  vertex shader (instance, prototype foliage, the cascade shadow ones, the impostors of S27c) multiplies the scale by
  the fade of both rules and, for compensated meshes, by the **size compensation** `s(d) = clamp((d / D0)^γ, 1,
  maxScale)` for `d > D0` (γ = `strength * -log_r(referenceKeep) / 2`: 0.117 for the default 0.85 curve at r = 2;
  strength 1, maxScale 2: the kept instances grow so the canopy cover stays about constant). The count pass scales the
  bounding radius by `s(d)`; the CPU set bounds of far sets are padded by `maxScale` (`InstanceBuffer::Set::maxScale`
  times `compensationMax`), so the CPU frustum and cascade tests never drop an enlarged instance before the count pass.
  All per-frame values (`D0`, `r`, band, γ, maxScale, the pixel scale `height / (2 tan(fovy / 2))`) are one std140
  block `FarFrame` (set 0, binding 15). Distances are the main camera's in the main view and the **cascades** (a
  caster shrinks with its visible instance). **Shadow-atlas faces apply no far rule** (no `V(λ)` cull, fade,
  compensation or pixel cull; LOD and the impostor switch by the light's distance as today): a cached atlas face must
  not depend on the camera (`instance_count.comp`, S36b round 1, finding 5; review round 1, finding 1); local lights
  are near the camera, so the extra far casters cost little. Flags 0 keep S26's behaviour bit for bit (every existing
  golden unchanged).
- **H7 Node content = cacheable base + overlays.** `FarBase` (integer: per chunk of the node in row-major order the
  `TierOneInstance`s with `counter < kept(v_chunk, slot, L)`, in (slot, counter) order) depends only on generation
  (generator, pin, plan hash, node, the version run list, the far hash). Overlays are applied when installing:
  tombstones (scale 0, the record's keys), re-snaps of `ReSnapOnEdit` instances of chunks with deltas (`y + Δ_L(x, z)`:
  the terrain deltas at the node's level-L sample grid, spacing `min(baseSpacing * 2^L, 32)` m (H12), interpolated with
  §12.2's triangulation in integers, `terrainSurfaceUnits`), static parts of the plan (`staticList`, λ = 15) and the
  conversion to `StaticInstance`s (node-relative: exact in float up to the 8 km of a level-5 node). Overlays are
  applied on the fly from the `FarBase` and the summary when converting; no per-instance copy of the original state is
  kept (the `FarBase` in the `ContentCache` is the original; review round 1, finding 18: CPU memory). All overlay inputs
  of a node are its **summary** (H10).
  **Level 0 in far spaces is a far node too** (review round 1, finding 5): a chunk's level-0 node is `generateFarBand`
  over `[0, n)` plus its static parts (the same instances as the full chunk, `FarSet.DirectEqualsFilteredFullChunk` at
  level 0), about 2.4 ms instead of a 50-58 ms chunk base, with S23b's exact re-snap over the level-0 samples
  (`terrainSample`: base from `composedHeight`, delta from the edit store). Level-0 nodes are wanted to about `V(0) *
  (1 + 2h)` plus a node diagonal (about 2 km at D0 1200), far beyond the residency; building them from bases would stall
  the 1 → 0 swaps. `ContentRenderSystem` keeps serving spaces without far content and `Players` mode, unchanged.
- **H8 Far bands without chunk bases.** `gen/FarGeneration`: `evaluateCandidate` is factored out of
  `generateChunkPlacement` (one code path for the candidate, the bounds check, the exclusion and the surface y) and
  takes either the chunk's base heights (full generation) or none (far: the four corner samples of the candidate's base
  cell through `composedHeight`, the same values the base holds). `generateFarBand(in, chunk, version, slot, begin,
  end)` evaluates only `[begin, end)`. A node is assembled by `FarBaseBuilder` from its parent's base restricted to the
  node (when the parent is in memory or on disk) plus the bands `[kept(L + 1), kept(L))` of its chunks, else directly
  `[0, kept(L))`; both paths are tested equal. A node's build is split into one pool job per 4 x 4-chunk block (the
  same blocks as its sub-sets, H5; a direct level-5 build is about 1.1 s of work), joined by a light assembly step;
  the parent base's version runs restricted to the node must equal the node's (otherwise the direct path is used;
  review round 2, m12, m13). Over a flight each candidate is evaluated once per approach, never once
  per level. Cost (flight v2, estimate, single thread): a rejected counter 0.3 µs, an accepted tree 7 µs (biome, three
  slope heights, four corner heights) → about 2.4 ms per chunk of full content, against 50-58 ms for a chunk base.
- **H9 Far disk cache outside the save directory.** `WorldSetup::farCache` (`FarCacheSetup {directory, fileSystem,
  maxBytes = 1 GiB}`; empty directory: memory only) holds `FarBase` files keyed by generation only (H7), so worlds of
  one seed share them and the save directory (which refuses unknown names, S25) stays state only. IO through
  `SaveFileSystem` (tests: `MemorySaveFileSystem`) on the streaming pool, written as `.tmp` + rename; a file with a
  wrong magic, format, key or checksum is regenerated (counted, logged once per world). Temporary names are unique per
  process (`.<pid>.<counter>.tmp`: a host and a client process of one user share the directory). Each plan directory
  holds a stamp file `last_used` (a u64 counter of world creations, read and rewritten at world creation;
  `SaveFileSystem` has no modification times, review round 1, finding 14); at world creation, plan directories other
  than the world's are removed lowest stamp first while the cache exceeds `maxBytes`; the world's own directory is
  bounded by its content (flight: about 12 M instances over all levels, about 200 MB at 16 bytes each). The cache is
  **off** (memory only) unless the game sets a directory; `--scenarios` and `--screenshot` runs disable it unless
  `--far-cache <dir>` is given, and `--benchmark` uses a fresh temporary directory unless `--far-cache <dir>` is given
  (H19; review round 1, finding 19). `SaveFileSystem` gains `removeTree(dir)` and `list(dir)` of subdirectories
  (`SaveFileSystem.{h,cpp}`, `MemorySaveFileSystem`), and the far cache serialises its IO through one pool lane
  (S25's `SaveIoQueue` pattern), because `SaveFileSystem` is not specified as thread safe (review round 2, m3).
- **H10 Region summaries are derived, not saved.** The design row says "modification summaries in `save()` blobs and
  chunk messages (in chunk store records once S25 is done)". That was written when unloaded chunks' modification
  state was to live on disk; S25 (G2) keeps every chunk's records and deltas in memory and saves them (`CREC`, `TERR`,
  records `RREC` / `RTER`), and S27d adds the stored bases (`BASE`, `RBAS`). A summary (`FarSummary`: the version runs,
  the far tombstones, the level-L deltas, the far bases of retired chunks) is a pure function of that saved state and
  is computed on demand (O(edited and recorded chunks of the node)); saving it again would be a second copy that can
  disagree with the first. The save formats therefore get no summary section; the summary is a message
  (`RegionSnapshot`, S27b) and an in-memory value. **This deviates from the user's decision 1 ("summaries in saves and
  over the network") and needs the user's explicit confirmation before implementation** (open question 1). The
  `RegionSnapshot` body is the canonical `FarSummary` encoding (`encodeFarSummary` / `decodeFarSummary`), so a later
  stage that evicts unloaded chunks' modification state from memory (S25 G2: "evicting them needs S27's region
  summaries") can store it unchanged; S27 does **not** implement that eviction (it stays open, named in §15.1).
- **H11 Region levels over the network (S27b).** A streaming client subscribes the far nodes its `FarContentSystem`
  selects (levels >= 1) with `RegionInterest` (tickets, epoch, as `ChunkInterest`), and the level-0 chunks it draws
  but has not subscribed through its residency with `ClientChunkSync::hold` (an S26 chunk snapshot). The host answers
  each node with a full `RegionSnapshot` (the node's summary at its level), budgeted per step. The summary is **per
  chunk** with a per-chunk revision (the host's global revision counter at the chunk's last record or delta change); a
  subscribed node whose chunks changed is re-sent at most every `regionResendSteps` steps as a **partial**
  `RegionSnapshot` (flag bit 3) carrying only the chunks whose revision is above the one last sent to that peer (a chunk
  entry replaces the client's entry of that chunk; an entry with no tombstones, no deltas and the current version
  removes it). Far bases of retired chunks (S27d) are immutable and sent once per ticket, never in a resend (review
  round 1, finding 7). Far content tolerates the latency, so there is no live-part queue or sequence protocol as for
  chunks; a partial snapshot for a ticket the client does not hold is dropped. A client builds a subscribed node from
  its summary only, the host from its state: equal when the summary is current (tested bitwise). A client of a world
  without streaming holds every chunk's state (S26 D19) and derives summaries locally (no region messages). In S27a
  (before S27b) far content is **off on streaming clients** (`FarContentSystem` disables itself there: it would derive
  nodes from incomplete local state; review round 1, finding 20).
- **H12 Coarse terrain of far edits on clients.** A streaming client merges the level-L deltas of its region summaries
  into the coarse tiles and the pyramid at the send point (`TerrainVisualPatch`), for samples of chunks it has not
  subscribed; the host and non-streaming clients merge from `TerrainEditStore` as before. A subscribed chunk's own
  deltas win. The summary's delta step is capped at **32 m** (`min(baseSpacing * 2^L, 32)`: the pyramid's spacing,
  so every pyramid sample coincides with a summary sample), and a displayed tile finer than the summary's step gets
  the summary's deltas **interpolated** at its samples with §12.2's integer triangulation (the same `Δ_L` as the far
  re-snap), not only the coinciding samples (S22's `mergeTile` rule would leave a comb; review round 1, finding 6). A
  client's coarse terrain of a far edit is therefore the interpolated edit, not the exact one, until the chunk is
  subscribed (documented in §13.2).
- **H13 Both impostor kinds, a fifth LOD (S27c).** `MeshLods::impostor` (`ImpostorOptions {kind None | Billboard |
  Octahedral, hemisphere, grid, topView, captureElevationDeg, frameSize, endDistance}`). Defaults:
  **octahedral hemisphere 8 x 8** (64 frames, frames at the grid vertices, 64 px in a 512 px layer) for trees, rocks and
  asymmetric static parts; **billboard 8 views about +y plus a top view** (3 x 3 tiles of 128 px: power-of-two frames keep the mips frame
  aligned, 384 px of the layer used) for rotationally symmetric meshes (pillars, cylinders). The impostor LOD is drawn beyond the last geometric
  LOD's end distance up to `endDistance` (default: unbounded), in its own bucket of the pipeline class
  `ImpostorOctahedral` or `ImpostorBillboard` (internal classes: a material cannot select them). Relightable: three
  `Texture2DArray`s with one layer per mesh (`RenderSceneParameters::impostorLayerSize` 512, `impostorCapacity` 64
  layers): albedo + coverage (RGBA8 sRGB), object-space normal + depth (RGBA8 unorm: normal xyz * 0.5 + 0.5, depth
  `dot(p - c, d) / R * 0.5 + 0.5`), roughness + metalness (RG8); mips with coverage-preserving alpha. Shading is
  `shadeSurface` with the reconstructed position, normal, albedo, roughness and metalness (no baked light: any time of
  day, shadows received at the reconstructed position); the material's emissive applies as a constant. Depth is
  written (`gl_FragDepth` of the reconstructed point). The card lies on the sphere's **front tangent plane** (centre +
  R towards the camera; at that plane the sphere's silhouette cone has the half size `R * sqrt((dist - R) / (dist + R))`,
  slightly below R; the card uses that size (`dist > R` is guaranteed: impostors start beyond the last geometric LOD,
  far beyond R; review round 2, m1)), so every reconstructed point lies behind the card and `layout(depth_less)` holds in reversed-Z
  (early depth tests stay valid; review round 1, finding 2). Both kinds share one shader with a frame-set switch; a
  per-fragment ray / frame-plane intersection (exact) instead of interpolated per-vertex UVs. Impostor classes are not
  in the depth pre-pass (it is off for the prototype and the far content; the classes have no pre-pass pipeline).
- **H14 Baking (S27c).** `ImpostorBaker` renders LOD 0 of a mesh with MRT bake variants of the class's own fragment
  shader (`IMPOSTOR_BAKE`: flat colours with the palette, the alpha mask, the prototype foliage texture; no lighting) in
  orthographic frames around the bounding sphere, dilates the colour into empty texels and writes the file format
  below. Offline: `--bake-impostors [dir]` (any engine game, headless: the world's `renderAssets`, every mesh with
  `ImpostorOptions`, written to `<dataDirectory>/impostors/` by default, exit code non-zero on an error). At run time
  the engine side (`VulkanRenderSink`, after `registerMesh`) reads and decodes `<impostorDirectory>/<name>.<kind>.impostor`
  in a streaming-pool job (file names: the mesh name with every `/` replaced by `_`, e.g. `flight/spruce` →
  `flight_spruce.octahedral.impostor`; review round 2, m7) (`saiga_vulkan` has no access to the engine's pool, R-PAR-1; review round 1, finding 15) and
  hands the decoded atlas to `RenderScene::setImpostor(MeshId, const ImpostorAtlasData&)` on the main thread, which
  uploads it. A missing file or one whose source hash differs (the hash is over the generating inputs, not float geometry:
  baker version, the mesh name, `MeshLods::assetVersion` (a number the game bumps when it changes a mesh builder),
  the options, the material, the palette, the foliage seed; float geometry of procedural builders may differ per
  compiler or libm and would make committed files stale; review round 2, m8) is baked on the device in a frame's transfer (at most `impostorBakesPerFrame` = 2; logged once:
  "run --bake-impostors"); until then the mesh draws its last geometric LOD to the impostor's end. A `--benchmark` run
  refuses missing or stale impostor files (exit code non-zero: no run-time bake inside the measured frames). Tests bake
  in process (no committed test assets). The impostor arrays are created on the first impostor and grown by doubling
  layers up to `impostorCapacity` (no 224 MB allocation up front; review round 1, finding 19).
- **H15 Impostor shadow casters (S27c).** `ShadowPipelineTable` gets entries for both impostor classes
  (`shadow_impostor.vert/.frag`; the card faces the shadow light: the cascade's light direction from the lighting
  block, an atlas face's light position from the push constant; coverage alpha test; depth from the frame's depth,
  pancaked as the other casters; the `ATLAS_DEPTH` variant writes the linear depth). In the cascades the existing
  multi-view culling selects the impostor LOD for casters as for the main view (the main camera's distance plus
  `shadowLodBias`, which does not move a geometric LOD into the impostor), so the far cascades get impostor casters; in
  shadow-atlas faces the LOD and the impostor switch use the light's distance and no far rule applies (H6: the cached
  faces stay camera independent); beyond `shadowDistance` far content casts no shadow (the horizon map covers the
  terrain, as before).
- **H16 Retiring covers placement versions only (S27d).** `virtual GeneratorRetirement retirement() const` with
  `{uint16_t storeBelow = 0; uint16_t callableFrom = 1;}`: placement versions below `storeBelow` are retired, chunks
  with a record at such a version get a **stored base** (their `ChunkPlacement`: tier-1 instances, grass mask, section
  hashes) once, generated while the code still exists (`callableFrom <= v`). The conversion is **not** done
  synchronously in the load (a visited flight world has thousands of recorded chunks at about 55 ms each; review round
  1, finding 10): after a load or open, `StoredBaseConversion` queues every record below `storeBelow` without a stored
  base as pool jobs (`conversionJobsPerUpdate`, default 4; the chunk's placement is generated by the still-callable
  code, so nothing waits for it), converted chunks are dirty and written by the next commit, and the conversion resumes
  after a restart from whatever is still unconverted; `world_status.stored_bases {converted, remaining}` and a log line
  per 10 % report it. A world is only refused by a later build (below) if chunks are still unconverted. Memory: the grass
  mask is stored zstd compressed with the instances (generated masks are smooth: estimated 2-6 KB per chunk, the
  instances 2-8 KB; S27d measures the size per chunk on the test generator and on flight v1 and records it in Results;
  a fully visited 32 km flight world of 16 384 chunks would be about 70-230 MB, which is why only retired versions are
  stored); a later build may raise
  `callableFrom` (the code is gone) and then refuses a world that still needs generation below it ("chunk X needs
  placement version v, which this build no longer generates: open the world once with a build that stores it").
  `plan()` and `height()` of every pinned version stay callable forever: unvisited chunks need them for continuous
  terrain, and storing a 32 km space's heights is 4 GiB at 1 m. Stored bases are World state kept in memory
  (zstd per chunk, decoded into the `ContentCache` on use), saved in `BASE` / `RBAS`, not hashed by
  `world.hash()` (verified against their section hashes on load instead; R-DET-1), sent to clients with `ChunkSnapshot` bit 3 and as far bases in
  `RegionSnapshot`s (bit 2); a client never generates a retired version. These flag bits are new wire content, so S27d
  bumps `kProtocolVersion` to **3** (an S27b peer gets a `JoinReject{Protocol}`, not a decode error). A client that
  subscribes a retired chunk not yet converted on the host gets it converted **on demand** (a pool job ahead of the
  background queue) and the snapshot is deferred until then (the S26 queue keeps the ticket). Registration and the
  load check `current >= storeBelow` (pins can set a world's current placement version lower, `GenerationPipeline.cpp`:
  record-less chunks would all be retired), and `storeBelow` is part of the generation info, compared in the join check
  (review round 2, M5, m13).
- **H17 Flight to the horizon (S27e).** `flight_overworld` v2 = v1 with hierarchical slots (trees: 32 x 32 cells,
  rocks: 8 x 8; scrambled per chunk) and curves (trees keep 0.85, minimum 1/32, the default; rocks keep 0.7, minimum
  1/16); plan and heights unchanged. Spruce and broadleaf share one cell per counter in v1 ("one species or none",
  `OverworldGenerator.cpp`): the `hierarchicalCell` seed is the chunk's seed **without the slot**, so both tree slots map
  a counter to the same cell and never place two species in one cell (review round 1, finding 22). `fullRadius` 3000 →
  1200 m (stamping and `D0`; the level-0 far nodes reach about 2 km, H7; residency stays 1000 m required),
  `farLevels` 5 (V(5) = 38.4 km at r = 2, beyond the 32 km world; review round 1, finding 24), view distance 30 km.
  The tree meshes set `farCompensate`; the ruin's static parts do not. Impostors baked and committed
  (`data/flight/impostors/`). `--benchmark crossing` (H19). v1 keeps `n` at every level (H2).
- **H18 The prototype fixture moves to S48.** S27 settles: flight's `fullRadius` "until S27" (H17), the far-content
  term of `spaceReadiness`, the impostor slots of `addMesh` and `ShadowPipelineTable`, the region levels of §13.2, the
  region summary and far-node rebuilds of §12.2's edit path, retiring (§15.3), §17.7 "from S27 the benchmarks run on
  the 32 km world" (the `game_world` benchmarks run on its 32 km space centred at 16384 m since S36; S27e adds the
  flight crossing over the whole 32 km world). Moved to **S48 Prototype fixture retirement** (depends on S27e):
  `game_world` and racing on an integer generator, the float `HookGenerator` "prototype" and `#pragma omp` in
  `placeTrees` removed from the games, `world_overview` / `world_forest` regenerated on the integer content, new
  `flyover` / `forest` / `terraform` / `night` baselines, `sample_vulkan_scene_benchmark` on generated content. Reasons:
  it changes every golden and baseline of the prototype lineage (S02, S03, S19a, S20, S22, S36) and racing's recorded
  scenario results, needs a port of the float noise to integers (different terrain), is independent of far content
  (it only benefits from it), and would push two parts past 100 files; flight already demonstrates the integer
  generator with far content over 32 km.
- **H19 The crossing benchmark (S27e).** `game_flight --benchmark crossing`: a benchmark `Player` entity (no input)
  moved each step from (1024, 16384) to (31744, 16384) at 200 m/s (153.6 s, 9216 frames at 60 Hz plus 60 warm-up),
  300 m above max(ground, sea), the view camera on it looking along +x 10 degrees down; streaming and far content as in
  the game (no per-frame `completeView`: only the first frame is a complete point). The far disk cache is a fresh
  temporary directory per run (the **cold** run, the acceptance); `--far-cache <dir>` with a filled directory gives the
  warm run, reported separately (`far.cache: cold|warm` in the JSON); JSON: the common keys plus `p99`,
  `max_ms`, `frames_over_33ms`, `streaming_stalls`, `far {nodes_per_level, resident_instances, drawn_impostors,
  band_ms, node_builds, cache_hits, cache_misses, max_pending, install_bytes}`; exit code non-zero on streaming stalls or an unfinished run (the frame times are reported only), not if the old acceptance
  fails. Allowed with `--headless` (`EngineAppSetup::headlessBenchmarks`; offscreen, `headless: true` in the JSON) so an
  agent can measure without a window; the windowed run is the user's acceptance.
- **H20 Statistics.** `RenderStatistics::instancesPerLod` and `TrackedMesh::perLod` get a fifth entry (the impostor
  LOD; S27c); S27a adds `farInstances` (drawn far-managed instances) and `farFaded` (in the fade band). The world
  goldens' `ExpectCounts` keep four values (the fifth is 0 for the prototype trees, asserted).

## Data formats

All little-endian; varints and zigzag as `Varint.h` / `WireFormat.h`; FNV-1a 64 as `core/Hash.h`.

### StaticInstance flags (S27a)

`flags` bits 0-3: λ (0..13; 14: the top level, visible up to the view distance; 15: always, used for static parts),
bit 4: far-managed, bits 5-15: 0 (reserved). The GLSL reads `meshFlags >> 16`. `kMaxFarLevels` 10 keeps λ <= 9 below
the reserved values. Size compensation is a mesh-record bit (`MeshLods::farCompensate`), not an instance flag.

### `FarFrame` (S27a; set 0, binding 15, std140)

```glsl
layout(std140, set = 0, binding = 15) uniform FarFrame
{
    vec4 farA;  // x: D0 (0: far rules off), y: fadeBand, z: gamma, w: maxScale
    vec4 farB;  // x: minPixels, y: pixelsPerRadian of the main camera (height / (2 tan(fovy / 2))), z: viewDistance,
                // w: log2(levelRatio) (V(λ) = D0 * exp2(λ * w); λ 14 → viewDistance, 15 → no limit)
};
```

### Far cache file (S27a)

Path: `<directory>/<generator>/<pinned>/<planHash as 16 hex digits>/<space>/<level>/<x>.<z>.sgfar`.

```
magic "SGFC" (u32), format (u32) = 1, key (u64), chunk count (u32), instance count (u32),
payload length (u32), uncompressed length (u32)
payload: one zstd frame of, per chunk of the node (row-major, clipped to the space):
  count (varint); per instance: slot (u8), counter (varint, the difference to the previous counter of the same slot,
  the first absolute), meshSlot (varint), x (u16), z (u16) (1/256 m, chunk relative), y (zigzag varint, the difference
  to the previous instance's y of the chunk), yaw (u16), scale (u16), flags (varint)
trailer: FNV-1a 64 over everything before it
key = FNV-1a 64 seeded "saiga.far.base.v1" over: generator name, pinned (u16), plan hash (u64), space (u16),
      level (u8), x, z (i32), the version runs (run count u32, per run version u16 and length u32), far hash (u64)
```

### Version runs (S27a)

Per node over its chunks inside the space in row-major order (z, then x): runs `(version u16, length u32)` of the
effective placement version (`World::effectivePlacementVersion`: a record's version, else the current version).

### `RegionInterest` / `RegionSnapshot` (S27b)

```
RegionInterest  client -> host, Control, reliable (raw): epoch (u32); space (u16); remove count (u16), add count (u16);
                removes: level (u8), x, z (i32); adds: level (u8), x, z (i32), ticket (u32)
RegionSnapshot  host -> client, ChunkData, reliable (raw): flags (u8: bit 0 zstd body, bit 1 deltas present, bit 2 far
                bases present (S27d), bit 3 partial (only changed chunks)); epoch (u32); ticket (u32); space (u16);
                level (u8); x, z (i32); body (zstd with bit 0) = encodeFarSummary:
                  chunk entries: count (varint); per chunk entry (chunk index in the node ascending, varint difference
                    to the previous, the first absolute):
                    revision (varint), version (u16, the effective placement version),
                    tombstone key count (varint), keys ascending as varint differences of slot << 24 | counter
                      (only counter < keptCount(v, slot, L)),
                    [bit 1] delta length (varint; 0: none), the dense M x M deltas at the level-L samples
                      (TerrainDeltaCodec); M = 256 / step + 1, step = min(baseSpacing * 2^L, 32)
                  a full snapshot lists every chunk that differs from "current version, no tombstones, no deltas"
                  (absent chunks are at the current version); a partial one only chunks whose revision rose
                  [bit 2, S27d; full snapshots only] far bases: chunk count (varint); per chunk: chunk index (varint
                    difference), version (u16), the instances with counter < keptCount(v, slot, L) in the far cache
                    payload's per-chunk form
```

The version runs of the far key (H7) are derived from the chunk entries on both sides.

Bounds (decoders, every build): 1..1024 interest entries, levels 1..9, a node inside the space; at most
`kMaxChunkTombstones` keys per chunk; M <= 257; the codec's bounds; a decompressed body of at most 8 MB; unknown flag
bits and bytes left over are errors. `NetworkConfig` gains `regionSnapshotBytesPerStep` (256 KB, at least one per
step), `regionResendSteps` (30), `maxRegionsPerPeer` (4096). `EngineMessage` appends `RegionInterest` and
`RegionSnapshot` after `ChunkIndex` (IDs 20, 21; `NetIds.h`); `kProtocolVersion` 2 (S27b), 3 (S27d).

### Generation info and `JoinRequest` (S27b)

Per generator after the slots: `farHash` (u64). Both decoders read it only with protocol version 2 (the frozen first
field decides; a version-1 peer is rejected by the protocol check before).

### `.impostor` file (S27c)

```
magic "SGIM" (u32), format (u32) = 1, source hash (u64), kind (u8: 1 billboard, 2 octahedral), hemisphere (u8),
top view (u8), reserved (u8), grid (u16: N of N x N, or the view count), frame size (u16), layer size (u16),
reserved (u16), sphere centre (3 x f32), radius (f32), capture elevation (f32, degrees),
three images of layerSize^2 texels at mip 0 (albedo + coverage RGBA8 sRGB, normal + depth RGBA8, roughness +
metalness RG8), each: raw length (u32), compressed length (u32), one zstd frame
trailer: FNV-1a 64 over everything before it
```

Frame layout in the layer: octahedral frame (i, j) at tile (i, j) of an N x N grid; billboard view k at tile
(k mod G, k / G) of the G x G grid, G = ceil(sqrt(views + top)), the top view last.

### Stored base codec, `BASE` and `RBAS` (S27d)

```
stored base (one chunk): version (u16), pinned (u16), the section hashes (heights, tier1, grass, stamps, statics, total:
6 x u64), instance count (varint), the instances in the far cache payload's per-chunk form, grass size (u16), the
grass densities (size^2 bytes); compressed per chunk with zstd in memory and in RBAS
BASE?  (blob, after CREC; format 1; only with stored bases) the count of spaces (u32); per space in SpaceId order:
       SpaceId (u16), chunk count (u32); per chunk in ChunkId order: x, z (i32), length (u32), the zstd frame
RBAS   (record section, format 1, after RREC; a chunk with a stored base): the zstd frame
CIDX   format 2: IndexSummary gains storedBase (u8 after the tombstone count); format 1 reads as storedBase = 0;
       needsRecord() is also true with a stored base
ChunkSnapshot flag bit 3 (8): base present; the body appends: length (varint), the stored base (uncompressed form)
```

Load checks (before the commit, a load error naming the chunk): a stored base only for a record at a version below
`storeBelow`, its version equal to the record's, the codec's bounds, the hashes equal to the decoded content's.

## Algorithms

### Selection and install (`FarContentSystem::viewUpdate`, S27a)

```
roots: the level-Lr nodes of the space, Lr = min(farLevels, ceil(log2(sizeChunks)))
visit(node L):
  dh = horizontal distance from the camera to the node's square (clipped to the space)
  if dh > viewDistance: return
  refined = node is refined now
  if L > 0 and dh < V(L - 1) * (1 + (refined ? 2h : h)): visit the (up to) four children; return
  desired.add(node)      // L = 0: a level-0 far node (one chunk, H7)
for desired nodes, nearest first, coarse first at equal ratio: request missing builds (nodesPerUpdate pool jobs; a
  cache read or FarBaseBuilder), apply finished builds (overlays, conversion) up to installBytesPerUpdate
swap: for every area whose desired nodes are all built: install them and remove the installed nodes they cover in the
  same update (an area never has two installed nodes, never a hole); the replaced sets are removed before the new
  ones are added in that update (a sub-set's `RegionId` may equal a removed level-2 node's; `RecordingRenderSink::
  instanceSetAt` asserts one live set per region); one swap is always allowed even above `installBytesPerUpdate`
  (review round 2, m13)
complete (completeView): request everything desired without budgets, run the pool with the caller until built or the
  deadline, then swap
```

`V(L) = D0 * r^L`, `D0 = FarContentSettings::fullDistance` (0: the template's `fullRadius`). Resident instances are
capped by `maxResidentInstances` (6 M), **clamped to the device**: the instance buffer is bound whole and limited to
`maxStorageBufferRange` (128 MiB on lavapipe and many mobile GPUs: about 4.19 M instances; `RenderSceneTypes.h`,
`InstanceBuffer.h`; review round 2, M4), so the effective cap is `min(maxResidentInstances, 0.8 * limit / 32 B - the
other sets)`, reported as `far_content.effectiveCap`; above it the coarsest desired nodes are not refined (logged
once). The instance buffer's capacity is reserved from the effective cap plus 20 % headroom for fragmentation
(never above the limit) when far content is enabled
(`RenderScene::reserveInstances`), so installs never grow and copy the `SubAllocatedBuffer` during a flight (review
round 1, finding 19). Far pool jobs have a lower priority than the residency's bases and the terrain tiles (the
streaming pool's priority, S24); a node that misses its swap leaves the coarser parent installed, which shows the
parent's subset (no pop: H5's margin), and is counted (`far.lateSwaps`).

### Far base of a node (`FarBaseBuilder`, a pool job, S27a)

```
inputs: SpaceGeneration (immutable), node, version runs, far hash, the parent base (optional), stored bases (S27d)
for each chunk c of the node (row-major), v = its version, for each slot s:
  lo = parent ? kept(v, s, L + 1) : 0; hi = kept(v, s, L)
  instances(c) = parent ? restrict(parent, c) : []    // counters < lo, unchanged
  instances(c) += retired(v) ? stored(c) filtered to [lo, hi) : generateFarBand(in, c, v, s, lo, hi)
  merge by (slot, counter)
key, write the cache file (directory set), return
```

### Candidate y without a base (`evaluateCandidate`, S27a)

`i = x / cell, j = z / cell, fx, fz` as in `generateChunkPlacement`; the four samples `composedHeight(x0 + i *
spacing, z0 + j * spacing)` etc.; `terrainSurfaceUnits(h00, h10, h01, h11, fx, fz, fracBits)`. The full path passes the
base array; both call the same function.

### Hierarchical cell (`hierarchicalCell`, S27a)

```
digits a_k = (counter >> 2k) & 3, k = 0..b-1 (a_0 least significant)
prefix = 0
for k = 0..b-1:                                // k = 0 is the coarsest split
  d = a_k XOR (contentHash64(seed, k, prefix, 0, 0) & 3)
  i |= (d & 1) << (b - 1 - k); j |= (d >> 1) << (b - 1 - k)
  prefix = prefix * 4 + d
```

### Re-snap of far instances (S27a)

`Δ_L(x, z)`: the deltas at the node's level-L samples (step `min(spacing * 2^L, 32)` m, from `TerrainEditStore` on
the host and non-streaming clients, from the summary on streaming clients) interpolated with `terrainSurfaceUnits` over
the triangle of the step grid; `y' = clamp(y + Δ_L, ±kTerrainHeightLimit)` for `ReSnapOnEdit` instances of chunks with
deltas. Terrain changes (`World::onTerrainChanged`) queue the boxes per installed node; the queue is drained in the view
update (`resnapsPerUpdate` instances, completeView all).

### Impostor capture and shading (S27c)

Directions: octahedral frame (i, j) at `g = (i, j) / (N - 1) * 2 - 1`; hemisphere: encode `p = d / (|d.x| + |d.y| +
|d.z|)`, `g = (p.x + p.z, p.z - p.x)`; decode `x = (g.x - g.y) / 2, z = (g.x + g.y) / 2, y = 1 - |x| - |z|`; full sphere: the standard octahedral decode with +y up and the fold for y < 0;
normalized. Billboard view k: azimuth `2πk / K` at `captureElevationDeg`, the top view `+y`. Frame basis: `ref = |d.y| <
0.999 ? +y : -z`, `X = normalize(cross(ref, d))`, `Y = cross(d, X)`; an orthographic camera along `-d` covering the
sphere (`c ± R X ± R Y`, depth `±R`).

Frame choice per instance (vertex shader; `v` is the object-to-camera direction in object space, the instance's
rotation inverted):
octahedral: `g = (encode(v) * 0.5 + 0.5) * (N - 1)`, cell `floor(g)`, `f = g - floor(g)`; `f.x + f.y < 1`: frames
(0,0), (1,0), (0,1) with weights `(1 - f.x - f.y, f.x, f.y)`, else (1,1), (1,0), (0,1) with `(f.x + f.y - 1, 1 - f.y, 1
- f.x)` (clamped to the grid; the hemisphere clamps `v.y >= 0`). Billboard: azimuth neighbours k0, k1 with `w1 =
frac`, the top view `wt = smoothstep(45°, 80°, elevation)` if present: `((1 - wt)(1 - w1), (1 - wt) w1, wt)`.

The card: a camera-facing quad on the front tangent plane of the placed sphere (centre + `R'` towards the camera, `R' =
R * scale * fade * compensation`) with half size `R' * sqrt((dist - R') / (dist + R'))` (H13).
Fragment: the camera ray `o + t w` (object space); per frame a: `t_a = dot(c - o, d_a) / dot(w, d_a)`, `h_a = o + t_a
w`, `uv_a = (dot(h_a - c, X_a), dot(h_a - c, Y_a)) / (2R) + 0.5`; depth `δ_a` at `uv_a`, one parallax step `t'_a = t_a +
δ_a R / dot(w, d_a)` (`d_a` points from the centre to the capture camera, `w` from the camera into the scene, so `dot(w, d_a)
< 0` and a positive height moves the point towards the viewer; review round 1, finding 3), `uv'_a` from `t'_a`; sample albedo,
coverage, normal, material at `uv'_a` with explicit gradients (`textureGrad` with the screen derivatives of `uv_a`: `uv'_a` depends on a
texture read) (clamped to the frame's texel-inset tile); blend with `w_a * α_a` (normalized),
the parallax denominator is clamped to `|dot(w, d_a)| >= 0.25` (grazing views of a billboard side frame); after the
blend, `t` is clamped to the ray's interval inside the sphere and never in front of the card (`depth_less`); a frame
whose `uv'_a` leaves its tile contributes nothing (no clamping into a neighbour), and a fragment with zero total
weight is discarded (review round 2, m1); shadow receivers use the reconstructed position with the normal-offset bias of
`shadows.glsl` as other surfaces, and impostor casters add `impostorShadowBias` (default 0.5 texel of the cascade) to
avoid self-shadowing from the depth quantization;
coverage `Σ w_a α_a` with the alpha test 0.5 (alpha to coverage with MSAA, as the foliage); `t = Σ w_a α_a t'_a / Σ w_a
α_a`; position `o + t w` → `gl_FragDepth`, `shadeSurface` with the normal rotated to world space. Shadow casters use the
same frame choice with the light direction (cascades) or the light position (atlas faces).

## RenderScene and RenderSink additions

```cpp
// RenderSceneTypes.h
constexpr uint16_t kFarManagedFlag = 16;   // StaticInstance::flags bit 4; bits 0-3 the level λ (15: always)
struct FarRenderParameters                  // S27a; fullDistance 0: the far rules are off
{ float fullDistance = 0, levelRatio = 2, fadeBand = 0.15f, compensationStrength = 1,
  compensationReferenceKeep = 0.85f, compensationMax = 2, minPixels = 0.75f, viewDistance = 30000; };
// MeshLods gains (S27a): bool farCompensate = false;   // a mesh-record bit (H6)
// MeshLods gains (S27c): uint32_t assetVersion = 0;     // in the impostor source hash (H14)
// RenderScene (S27a): void reserveInstances(uint32_t count);   // the instance buffer's capacity up front
enum class ImpostorKind : uint8_t { None, Billboard, Octahedral };       // S27c
struct ImpostorOptions { ImpostorKind kind = ImpostorKind::None; bool hemisphere = true; int grid = 8;
                         bool topView = true; float captureElevationDeg = 0; int frameSize = 0;
                         float endDistance = std::numeric_limits<float>::infinity(); };   // S27c
// MeshLods gains: ImpostorOptions impostor;
// PipelineClass gains ImpostorOctahedral = 6, ImpostorBillboard = 7 (internal); pipelineClassCount 7
// RenderStatistics::instancesPerLod and TrackedMesh::perLod: 5 entries (S27c); farInstances, farFaded (S27a)

// RenderScene
void setFarParameters(const FarRenderParameters& p);                    // S27a, from the next frame
struct ImpostorAtlasData { /* the decoded .impostor file */ };
void setImpostor(MeshId mesh, const ImpostorAtlasData& atlas);           // S27c: decoded on the pool by the sink (H14)
bool bakeImpostor(MeshId mesh, ImpostorAtlasData& out, std::string& error);   // S27c: synchronous, outside renderFrame
const ImpostorStatistics& impostorStatistics() const;                    // S27c: layers, bakes, loads, stale files
// RenderSceneParameters gains: std::string impostorDirectory; int impostorLayerSize = 512, impostorCapacity = 64,
//                              impostorBakesPerFrame = 2

// RenderSink (engine/sync/RenderSink.h), S27a
virtual void setFarParameters(const FarRenderParameters& p) = 0;         // VulkanRenderSink forwards, Recording records
```

Far nodes use the existing `addInstanceSet(RegionId{space, L, x, z}, ...)`, `updateInstances`, `removeInstance`,
`removeInstanceSet`; `RecordingRenderSink::instanceSetAt` works for every level (H5's sub-sets of level >= 3 nodes
under their level-2 block's `RegionId`). The mesh record grows from 112 to 128
bytes (`ImpostorRecord {bucket, layer, kindGrid, endDistance}`, 16 bytes; the `farCompensate` bit goes into
`kindGrid`'s high byte from S27c; in S27a, before the record grows, it is `MeshRecord::padding.y`; review round 2, m9);
the count pass's entry packs the LOD in three bits
(`bucket | (l << 29)`).

## Engine additions

```cpp
// engine/world/SpaceTemplate.h (S27a): far content of the space (0: none; 1..9, at most ceil(log2(sizeChunks)));
// in the network schema's templates section
int farLevels = 0;

// engine/content/FarContentSystem.h (S27a), owned by the World (World::farContent()), View mode only
struct FarContentSettings
{
    bool enabled = true;                      // spaces with farLevels > 0 and ContentCentres::View (off on streaming
                                              // clients until S27b)
    double fullDistance = 0;                  // D0 (0: SpaceTemplate::fullRadius)
    double levelRatio = 2;                    // r in (1, 2]: V(λ) = D0 * r^λ, the live thinning control (H4)
    double viewDistance = 30000, hysteresis = 0.15;
    int nodesPerUpdate = 8, resnapsPerUpdate = 4096;
    size_t installBytesPerUpdate = size_t(4) << 20, maxResidentInstances = 6000000;
    bool completeWithView = true;
    FarRenderParameters render;               // sent with RenderSink::setFarParameters (fullDistance filled in)
};
void World::setFarContentSettings(const FarContentSettings&);   // between steps
// WorldSetup gains: FarCacheSetup farCache;   // {std::string directory; std::shared_ptr<SaveFileSystem> fileSystem;
//                                             //  uint64_t memoryBytes = 256 MiB (the in-memory far bases);
//                                             //  uint64_t maxBytes = 1 GiB}

// engine/content/Generator.h
virtual uint32_t keptCount(uint16_t version, uint32_t slot, int level) const = 0;    // S27a (H3)
virtual GeneratorRetirement retirement() const { return GeneratorRetirement(); }    // S27d (H16)

// engine/content/gen/FarThinning.h (S27a, linted)
constexpr int32_t kMaxFarLevels = 10;
struct FarThinning { uint32_t keepQ16[kMaxFarLevels - 1]; uint32_t minimumQ16; };
constexpr FarThinning farThinningUniform(uint32_t keepQ16, uint32_t minimumQ16);
constexpr FarThinning kDefaultFarThinning = farThinningUniform(55706, 2048);   // keep 0.85, minimum 1/32
uint32_t farKeptCount(const FarThinning& t, uint32_t candidatesPerChunk, int32_t level);
// engine/content/gen/HierarchicalOrder.h (S27a, linted)
void hierarchicalCell(uint64_t seed, uint32_t counter, int32_t bits, int32_t& i, int32_t& j);
// engine/content/gen/FarGeneration.h (S27a, linted)
bool evaluateCandidate(const ChunkInputs& in, const ChunkId& chunk, uint16_t version, uint32_t slot, uint32_t counter,
                       const ChunkBase* base, TierOneInstance& out);
void generateFarBand(const ChunkInputs& in, const ChunkId& chunk, uint16_t version, uint32_t slot, uint32_t begin,
                     uint32_t end, std::vector<TierOneInstance>& out);
```

`ContentRenderSystem` (S27a): in a space with far content it builds no View sets (the far system's level-0 nodes
replace them, H7); the `fullRadius` disc and its removal rule stay for spaces without far content and for `Players`,
unchanged (flags 0). `World::spaceReadiness` takes the far readiness (the installed fraction of the desired nodes
intersecting the radius) into its minimum. `TerrainSystem::setContentView`'s callback calls the far system after the
content system.

## Budget estimate (flight, S27e defaults)

Assumptions: about 250 accepted tier-1 instances per land chunk (S23c: about 39 000 drawn of about 510 sets within 3
km), `D0` = 1200 m, `r` = 2, levels 0..5, the camera near the centre of the 32 km world (the rings clipped to it), a 60
degree vertical field of view at 16:9 (about a quarter of each ring in the frustum). Revised after review round 1
(findings 5 and 18): nodes are installed whole and refined up to `V(L - 1) * (1 + 2h)` plus a node diagonal, so the
**resident** count is about 1.5-2x the ring count of the ideal selection; the drawn count is bounded by `V(λ)` per
instance and is not inflated. Level 0 reaches about 2 km (H7).

| Level | Ring (ideal) | Chunks (ideal) | Resident, keep 0.75 | keep 0.85 (default) | Drawn, keep 0.85 |
|---|---|---|---|---|---|
| 0 | 0-1.2 km | 69 | 35 k | 35 k | 17 k |
| 1 | 1.2-2.4 km | 207 | 70 k | 80 k | 44 k |
| 2 | 2.4-4.8 km | 829 | 200 k | 260 k | 150 k |
| 3 | 4.8-9.6 km | 3 313 | 560 k | 820 k | 330 k (of 509 k in the ring) |
| 4-5 | 9.6-22 km (clipped) | 11 980 | 1.4 M | 2.3 M | 350 k (min-pixel cull) |
| total | | 16 398 | 2.3 M | 3.5 M | about 0.9 M |

- **Default 0.85 is the user's "very slow"**: 3.5 M resident (cap 6 M; on lavapipe and other 128 MiB-range devices the
  effective cap is about 3.3 M, so the default is just above it there and the outermost nodes stay coarser), about 0.9 M drawn per frame after the `V(λ)`
  and `minPixels` culls (beyond about 10 km a 10 m tree is below 2 px; the `minPixels` 0.75 cull removes the
  smallest). `levelRatio` 1.48 reproduces the 0.75 numbers at run time (2.3 M / 0.55 M drawn).
- **GPU memory**: 32 bytes per resident instance (default 112 MB; the reservation is the effective cap + 20 %, at most
  the device's storage-buffer range); impostor atlases 3.5 MB per mesh with mips (flight: 5 meshes, 18 MB). Within §17.10's 6 GB.
- **CPU memory**: the `FarBase`s (`TierOneInstance`s, about 28 bytes per instance, `ChunkContent.h`: 98 MB at 3.5 M)
  and the `InstanceBuffer`'s CPU copy of the `StaticInstance`s (32 bytes, 112 MB); no per-instance overlay copies (H7).
  The far bases live in their own LRU (`FarCacheSetup::memoryBytes`, default 256 MB) next to the `ContentCache`'s
  chunk entries; **installed nodes pin their `FarBase`** outside the LRU (un-tombstoning and re-snaps need the original;
  review round 2, m3), so only bases of uninstalled nodes are evicted.
- **GPU time** (desktop reference, estimate to be measured in S27e): culling with 4 x 4-chunk sub-sets (H5; the CPU
  rejects sub-sets outside each view, so the count pass sees about 1.2 M instances for the main view and fewer per
  cascade) about 0.5-0.8 ms; about 0.9 M impostor cards (3.6 M vertices, mostly 1-20 px) with three frames each 1.5-3
  ms. This is over §17.10's opaque share for far content at the default; it is the main risk. The levers (all
  runtime): `levelRatio` (1.48 halves the drawn far instances), `D0`, `minPixels`, the view distance, size compensation
  off. S27e reports the measured split; the gate is S37's (quality tiers map to `levelRatio` and `minPixels`).
- **CPU, cold start** (no disk cache): `Σ chunks_L * 2.4 ms * keep^L` with the resident counts ≈ 2.4 ms * (140 + 290 +
  1 100 + 2 900 + 7 000) ≈ 27 s of pool work; the streaming pool has 2 workers plus the caller by default
  (`core/StreamingPool.h`), flight raises it to 2-6 (`FlightRender`): about 5-9 s behind the loading screen
  (`completeView`; review round 1, finding 16). Warm: about 55 MB of node files, 0.3-0.5 s.
- **CPU at 200 m/s**: a chunk enters the ring of level L at about `2 V(L) v / 65 536 m²` chunks per second and costs
  its band `2.4 ms * keep^L * (1 - keep)`, plus the level-0 nodes (about 13 chunks/s at 2 km * 2.4 ms = 31 ms/s): about
  90-110 ms of pool time per second in all, at a lower priority than the residency's bases (about 10 chunks/s * 55 ms,
  S24) and the terrain tiles. Main thread: the selection (about 1 500 node visits, 0.07 ms), installs (a level-4 node
  of 40 k instances as 16 sub-sets: conversion about 1.2 ms, 4 MB upload; at most `installBytesPerUpdate` per frame),
  diffs.
- **Network** (S27b): a region snapshot without edits is about 20 bytes; with 16 edited chunks in a level-2 node (step 4
  m at 1 m spacing: 65^2 samples) about 16 * 4-8 KB once, then only the changed chunks per resend (H11).

## Scope

### S27a: Far sets (local)

1. **Toolkit** (`gen/HierarchicalOrder.{h,cpp}`, `gen/FarThinning.h`): as specified; linted.
2. **Generator interface** (`Generator.h`, `GeneratorList.{h,cpp}`): `keptCount(version, slot, level)`; the
   registration checks of H3; `GeneratorList` computes `farHash` per generator. Every implementer updated
   (`FlatGenerator`, `AuthoredSpaceGenerator`, `HookGenerator`, the test generators, flight's `OverworldGenerator`
   with unchanged values).
3. **Test generator v3** (`tests/content_test_generator.h`): v3 = v2 with hierarchical slots (`test_tree` 128 x 128 as v2, `bits` 7:
   `candidatesPerChunk(slot)` has no version argument, so every version keeps the slot's count (review round 2, M1);
   `test_rock` 32 x 32) and the default curve (rocks: keep 0.7); v1/v2 keep `n` at every level (H2). The test setup's overworld
   gets `farLevels` 4 in far tests only (`far_test_setup.h`); the committed hash file gets a v3 entry with a `far`
   block (`thinning`: the far hash; `nodes`: the far base hash of the level-1..3 nodes containing chunk (4, 5) (site 0)
   and (5, 5) (the shrine across four chunks); `digest`) in a dedicated commit. The far block is computed on the
   committed content setup (`content_test_setup.h`, 128 chunks; not the 32-chunk `far_test_setup.h`); it is an optional
   key of an entry, so the file's format number does not change. `checkContentHashes` skips it;
   `checkFarHashes` (`ContentHashFile.cpp`) compares it, called by `FarHash.CommittedFarBlockReproduces` in
   `test_engine_far_content`, which also writes it with `SAIGA_UPDATE_CONTENT_HASHES=1` (review round 2, m4).
4. **Far generation** (`gen/FarGeneration.{h,cpp}`, `gen/ChunkGeneration.{h,cpp}`): `evaluateCandidate`,
   `generateFarBand`; `generateChunkPlacement` calls `evaluateCandidate` (hashes unchanged: the committed file proves it).
5. **Far base and summary** (`ChunkContent.h`: `FarBase`; `FarSummary.{h,cpp}`: `FarSummary`, `deriveFarSummary(const
   World&, RegionId)`, version runs; `FarBaseBuilder.{h,cpp}`; `ContentCache`: far base entries (their own LRU of
   `FarCacheSetup::memoryBytes`, keyed by the far key, pinned while installed); `GenerationPipeline` / `ContentSource`: `requestFarBase(pool, node, runs, parent,
   priority, done)`).
6. **Far cache** (`FarCache.{h,cpp}`): the file format, the pool IO, the size bound; `WorldSetup::farCache`.
7. **`FarContentSystem`** (`FarContentSystem.{h,cpp}`): settings, selection and swaps (level-0 far nodes, sub-sets of
   level >= 3 nodes, H5, H7), pool requests at the far priority and cancels (a
   result carries the request counter and the version runs it started with; dropped when either changed), overlays,
   install, `recordChanged` (another version: rebuild, the old node stays installed until the new one is built;
   tombstones: diffed as S23b's sets), `terrainChanged` (the re-snap queue), `dropAll` (a load or pin change),
   readiness, statistics (`Stats`: nodes per level, resident instances, builds, cache hits / misses / writes, band
   ms, max pending, dropped results); `World::farContent()`, `setFarContentSettings`; the `setContentView` callback.
8. **Content render system** (`ContentRenderSystem.{h,cpp}`, `ContentMeshes.{h,cpp}`): no View sets in spaces with far
   content (H7); `meshOf` and the unknown-mesh logging (private today) move to `ContentMeshes`, shared with the far
   system (review round 2, M6).
9. **`SpaceTemplate::farLevels`** (validation: 0..9 and at most `ceil(log2(sizeChunks))`; open world only), the
   network schema's templates section (`NetSchema.cpp`).
10. **Render** (`RenderSceneTypes.h`, `RenderScene.{h,cpp}`, `SceneCulling.{h,cpp}`, `InstanceBuffer.{h,cpp}`,
    `MeshPool.{h,cpp}`, the shaders): `FarFrame`, `levelRatio`, the count pass rules (main view and cascades only; no
    far rule in atlas faces, H6), `MeshLods::farCompensate` in the mesh record, the far sets' bounds padded by
    `compensationMax`, `reserveInstances`, the vertex shaders' fade and compensation (`instance.vert`, `prototype_foliage.vert`,
    `lighting/shadow_depth.vert`, `lighting/shadow_foliage.vert` incl. their `ATLAS_DEPTH` variants), `farInstances` /
    `farFaded` statistics, `setFarParameters`; `RenderSink::setFarParameters` with both sinks.
11. **Tool and UI**: `far_content` (world tool: reads the settings, the statistics per space and level, the pending
    jobs; optional arguments set `FarContentSettings` fields by name, range-checked; with `--coop` it sees the rendered
    client world as the other world tools) and the Engine tab section "Far content" (statistics, the settings, a toggle
    that draws the installed nodes' bounds with `DebugLines`, coloured by level).

### S27b: Region levels over the network

1. **Messages** (`net/RegionMessages.{h,cpp}`, `NetIds.h`): as specified; `kProtocolVersion` 2; `farHash` in
   `GenerationInfo` and `JoinRequest`, the check in `JoinCheck.cpp`.
2. **Host** (`net/HostRegionSubscriptions.{h,cpp}`, owned by `Replication`): per peer the subscribed nodes (ticket,
   sent revision, dirty), the FIFO queue served in phase 8 after the chunk snapshots within
   `regionSnapshotBytesPerStep`, staged and committed with the step (S26 D16); a changed chunk (`onRecordChanged`,
   `onTerrainChanged`) gets a new per-chunk revision and marks the subscribed nodes containing it dirty; dirty nodes
   are re-queued as partial snapshots (the chunks above the peer's sent revision, H11) when `regionResendSteps` passed
   since their last send; `onHostLoad` clears (epoch).
3. **Client** (`net/ClientRegionSync.{h,cpp}`): the interest diff in phase 8 from `FarContentSystem`'s desired nodes
   (staged, S26 D16), tickets, the received summaries (newest revision per node, the current ticket only), the holds
   of level-0 chunks not subscribed by the residency, `reset` on `Resync`; `FarContentSystem` reads a node's inputs
   from it on streaming clients. Rules (review round 2, M7): a node without its summary (or a level-0 node whose held
   chunk is not `Synced`) is not built and waits; `completeView` excludes such nodes from its completeness (it does
   not wait out the deadline for network data) and readiness reports them as missing, as S26 does for unsubscribed
   chunks (`World.cpp`); a level-0 node of a held chunk is built only after the chunk is `Synced` (no diff later); a
   node's summary is kept while the node is installed, even when it is no longer desired or subscribed, and dropped
   with the node's removal (no flicker of far edits at swaps); the coarse-terrain merge takes, per sample, the
   summary of the installed node covering it (unique: an area has one installed node) and else the finest received
   one. `maxRegionsPerPeer` goes into the network schema (as `maxChunksPerPeer`, `NetSchema.cpp`) so both sides cap
   alike.
4. **Coarse terrain on clients** (`TerrainVisualPatch.{h,cpp}`, `TerrainSystem.cpp`): `mergeTile` / `mergePyramid` take
   an optional source of level-L deltas (the client's summaries, interpolated at finer tiles' samples, step at most 32
   m, H12) for samples of unsubscribed chunks; a received summary
   with changed deltas queues the boxes into the dirty queue (patched as S22's edits).
5. **World** (`World.{h,cpp}`): `NetworkConfig` fields; `world_status.net` gains `regions {subscribed, queued, sent,
   resent, bytes}`.

### S27c: Impostors

1. **Types and mesh pool** (`RenderSceneTypes.{h,cpp}`, `MeshPool.{h,cpp}`): `ImpostorOptions`, the two classes, the
   impostor bucket per mesh, the 128-byte record, the fifth statistics entry in its users (`vulkan/world/PrototypeForest.cpp`,
   `tests/forest_reference.h`, `samples/vulkan/sample_vulkan_scene_benchmark.cpp`; review round 1, finding 17), `addMesh` validation (an impostor starts at the last geometric LOD's end distance, which
   must be finite and below `endDistance`).
2. **Atlas and files** (`ImpostorAtlas.{h,cpp}`, `ImpostorFile.{h,cpp}`): the three arrays (capacity fatal beyond
   `impostorCapacity`, naming the parameter), layer allocation, mips (coverage-preserving), the set-2 descriptor set,
   the file codec and the source hash.
3. **Baker** (`ImpostorBaker.{h,cpp}`, `impostor_bake.vert`, `IMPOSTOR_BAKE` in `flat.frag` and
   `prototype_foliage.frag`): frames, dilation, readback.
4. **Culling and drawing** (`SceneCulling.{h,cpp}`, `instance_common.glsl`, `instance_count.comp`,
   `instance_write.comp`, `bucket_scan.comp`, `impostor_common.glsl`, `impostor.vert`, `impostor.frag`): the impostor
   LOD, the 3-bit LOD, five statistics entries, the two pipelines (alpha to coverage, depth written).
5. **Shadows** (`ShadowPipelineTable.{h,cpp}`, `lighting/shadow_impostor.vert/.frag`): both entries incl. the atlas
   variant; `Entry` gains `bool impostorSet` (set 2).
6. **App** (`EngineApp.{h,cpp}`, `EngineAppSetup.h`, `EngineMain.cpp`, `VulkanRenderSink.{h,cpp}`,
   `EngineAppDebugUi.cpp`): the impostor file reads on the pool and `setImpostor` (H14), `--bake-impostors [dir]`, `impostorDirectory = <dataDirectory>/impostors`, the Engine tab's
   impostor statistics and a debug tint per frame index (the app tool `set_far_render` with `impostor_debug` and the
   `FarRenderParameters` fields, since the world tool `far_content` has no access to `RenderScene`; review round 2, m10).

### S27d: Retiring a generator version

1. **Interface** (`Generator.h`, `GeneratorList.{h,cpp}`): `GeneratorRetirement`; checks: `callableFrom <=
   storeBelow <= version()` or `storeBelow == 0`; the pipeline asserts that `candidate` / `grassMask` are never
   called below `callableFrom`.
2. **Stored bases** (`StoredBases.{h,cpp}`, `StoredBaseCodec.{h,cpp}`; `World::storedBases()`): thread safe
   (shared, immutable entries), reached by `generatePlacement` and `FarBaseBuilder` through `SpaceGeneration`'s
   shared handle; `ContentCache` entries filled from them.
3. **Conversion** (`StoredBaseConversion.{h,cpp}`, `WorldLoad.cpp`, `WorldSaveDirectory.cpp`): after `tryLoad` and
   open, the records below `storeBelow` without a stored base are converted in the background (H16: pool jobs, budget
   per update, resumable, progress in `world_status`); the load itself checks only that a record needing generation
   below `callableFrom` has a base (else a load error naming the chunk); converted chunks are dirty (the next commit
   writes `RBAS`).
4. **Formats** (`SaveFormat.h`, `WorldSave.cpp`, `SaveDiff.cpp`, `SaveDirectoryFormat.h`, `ChunkRecordCodec.{h,cpp}`,
   `ChunkStore.{h,cpp}`): `BASE`, `RBAS`, `CIDX` 2, `diffSaves` kind `stored_base`.
5. **Network** (`kProtocolVersion` 3; `ChunkMessages.{h,cpp}`, `HostChunkSubscriptions.cpp`, `ClientChunkSync.cpp`, `RegionMessages`,
   `HostRegionSubscriptions.cpp`, `FarSummary.cpp`): the base bit (sent when the chunk's record version is retired on
   the host; the client stores it, drops it with the chunk); far bases in region snapshots; the chunk index lists such
   chunks already (another placement version than the current one).
6. **Tools**: `chunk_info.stored_base {version, bytes}`.

### S27e: Flight to the horizon

1. **Generator v2** (`content/OverworldGenerator.{h,cpp}`): H17; the v2 entry of `data/flight/content_hashes.json`
   with its far block (dedicated commit; the scenario `flight_content_hashes` checks both entries).
2. **World and render** (`FlightWorld.{h,cpp}`, `FlightRender.{h,cpp}`, `main.cpp`, `common/RenderAssets.{h,cpp}`):
   `fullRadius` 1200, `farLevels` 5, `FarContentSettings` (D0 1200, view 30 km), the far cache under the user cache
   directory (`~/.cache/saiga/flight/far`, or `%LOCALAPPDATA%`; `--far-cache <dir>`), the tree meshes' last geometric
   LOD ends at 450 m (impostors beyond), `ImpostorOptions` per mesh (spruce, broadleaf, rock, ruin wall: octahedral
   hemisphere 8 x 8; ruin pillar: billboard 8 + top), `--impostors octahedral|billboard|off` (the comparison: the
   trees' billboard assets are committed too).
3. **Benchmark** (`FlightCrossing.{h,cpp}`, `vulkan/world/WorldBenchmark.{h,cpp}`: p99 and max in `summarize`,
   `engine/app/EngineAppSetup.h`, `EngineMain.cpp`: `headlessBenchmarks`): H19; a baseline in
   `data/tests/benchmarks.json` for the development GPU.
4. **Assets**: `data/flight/impostors/` (7 files, baked with `--bake-impostors`, dedicated commit).

## Out of scope

- Merged far meshes of placed pieces and the piece section of the summary (S30); skinned impostors (S34); textured
  material parameters (S43); quality tiers and the GPU budget gate (S37); Hi-Z occlusion culling (open option, §21).
- Retiring plan / terrain versions (H16); compacting stored bases into the far cache.
- Far content in `Players` mode (scenario worlds never render; the far tests drive `viewUpdate` directly).
- The prototype fixture (S48, H18).

## Design notes

- Far content is visual only: no simulation reads a far node, so streaming, the residency and the `Simulated` tag are
  unchanged; the far system never blocks a step.
- The subset property makes tombstones cheap at every level: a key tombstoned in a chunk is at scale 0 in every node
  that contains it (keys are sorted per chunk in a node; a binary search per tombstone).
- A far node is built from the effective versions at its request; a record change while the job runs drops the result
  (S23b's rule) and requests again; the installed node stays until the new one is built (no hole).
- `D0` equals `fullRadius` by default. Level-0 far nodes reach about `V(0) * 1.3` plus a chunk diagonal and are built
  from `generateFarBand` (no chunk base, H7), so they do not depend on the residency's radius.
- The swap from a level-0 node (exact re-snap over the level-0 samples) to its level-1 parent (`Δ_1` over 2-sample
  steps) moves re-snapped instances on edited terrain by the interpolation difference (centimetres to decimetres,
  beyond `V(0)`, inside the fade band of λ = 0 instances); accepted and documented (review round 1, finding 24).
- Impostors of `PrototypeFoliage` meshes bake the foliage texture of `setFoliageTexture`'s seed (part of the source
  hash); a game that changes the seed re-bakes (a stale file is baked at run time and logged).
- The impostor card of an instance uses the instance's uniform scale and rotation; far instances keep their yaw, so
  octahedral frames rotate with them (the hemisphere grid is in object space).

## Tests

Runtime targets alone on lavapipe in a RelWithDebInfo build; every binary about 1 s.

**S27a** (`tests/test_engine_far_content.cpp`, about 1.5 s with the reason in the file (about 25 tests incl. camera
paths that refine and coarsen a 32-chunk space; v3's 16 384 tree candidates per chunk; the camera-path tests use
`levelRatio` and `D0` so that the paths stay within 2 km and share one `ContentCache`; review round 1, finding 23, and
round 2, M1); `tests/far_test_setup.h`: the content test setup's
overworld at 2 m with 32 chunks, `farLevels` 4, one shared `ContentCache`, `RecordingRenderSink`):

- `FarToolkit.HierarchicalCellIsABijection` (bits 0..7, several seeds), `.PrefixesAreStratified` (every prefix `q *
  4^k` holds q cells per depth-k block), `.ThinningCurve` (kept(0), monotone, the minimum, Q16 rounding, beyond level 9),
  `.FarHashChangesWithTheCurve`.
- **`FarSet.DirectEqualsFilteredFullChunk`** (required): for levels 0..4 and every chunk of the 3 x 3 block around chunk
  (5, 5) and chunk (4, 5) (site 0's exclusion and terrain patch; the shrine across four chunks): `generateFarBand`
  equals `generateChunkPlacement`'s instances filtered by `counter < keptCount(v, slot, L)` field by field (incl. y),
  for v3 and v2 (row order); `.ParentPathEqualsDirect`; `.NodeEqualsUnionOfChunks`.
- **`FarSet.TombstonedAreaStaysClearedAtAllLevels`** (required): every instance in a 60 m square across a chunk border
  is tombstoned; the nodes of levels 0..4 containing it (installed through a camera path that refines and coarsens
  twice) show them at scale 0 or not at all, also after a save / load and after a `TombstoneOnEdit` terrain edit.
- **`FarSet.MixedPlacementVersions`** (required): records at v2 (injected) and v3 and chunks without records in one
  level-2 node: every chunk's instances equal its own version's filtered content, the version runs and the far key
  reflect it, a record change rebuilds only that node line (the cache key changes).
- `FarSet.ResnapUsesLevelDeltas` (a `ReSnapOnEdit` far instance after an edit: `y + Δ_L`; rebuilt equal).
- `FarCache.RoundTrip`, `.CorruptOrForeignFileIsRegenerated`, `.SizeBoundRemovesOtherPlans` (`MemorySaveFileSystem`).
- `FarSelection.ViewDistanceBelowV1Fades` (`viewDistance < V(1)`: nodes leave beyond the view distance only after
  their instances faded out; static parts too; review round 2, M3).
- `FarSelection.NoGapsNoOverlap` (after every update of a 40-frame path the installed sets cover each chunk of the
  view disc exactly once), `.VisibleInstancesAreInstalled` (the H5 invariant against a CPU evaluation of `V(λ)`),
  `.Hysteresis`, `.BudgetsHold`, `.CompleteWithinDeadline`, `.ReadinessCountsDesiredNodes`.
- `FarContent.LevelZeroFlags` (spaces with far content: `16 | λ`; without: 0, the `generated_site` instances
  unchanged), `.RecordChangeKeepsOldNodeUntilBuilt`, `.ToolHandleMessage` (`far_content` through `handleMessage`).
- `FarHash.CommittedFarBlockReproduces` (here, not in `test_engine_content`, which is at its 6 s ceiling): the v3
  entry's far block (thinning hash, node hashes, digest); `test_engine_content.cpp` gets only the keptCount death tests
  per version and `ContentHash.CommittedHashesReproduce` with the v3 entry's chunk hashes (v3 adds one entry of
  the same cost as v2's; measured against the ceiling in the part).
- `FarContent.LevelZeroNodesEqualFullChunks` (a far space's level-0 nodes equal the content render system's sets of
  the same chunks without far content, incl. static parts and the exact re-snap after an edit),
  `.SubSetsOfLargeNodes` (a level-3 node installs 4 sets of 4 x 4 chunks with their own bounds),
  `.CompensationOnlyForFlaggedMeshes` (static parts and unflagged meshes are never scaled), `.OffOnStreamingClients`,
  `.LevelRatioKeepsVisibleInstancesInstalled` (`VisibleInstancesAreInstalled` for r = 2, 1.6, 1.25).

**S27a** (`tests/test_vulkan_far_content.cpp`, about 0.8 s, `RenderSceneTest` at 96 x 64):

- `FarRender.FadeAndCullMatchCpuReference` (per λ and distance band the drawn counts equal the CPU rule, §17.5's
  tolerance), `.CompensationScalesInstanceAndBounds` (a box at 4 D0 is drawn `min(4^γ, maxScale)` times larger: its
  projected height by depth readback; a box at the frustum edge stays drawn with the enlarged radius), `.MinPixelsCull`, `.FlagsZeroUnchanged` (the image without far flags is
  bit-identical with and without `setFarParameters`), `.ShadowCastersFadeWithTheMainCamera` (cascades),
  `.AtlasFaceIgnoresTheCamera` (a cached shadow-atlas face with far instances is not re-rendered and its depth is
  unchanged while the main camera moves through D0 and beyond; review round 1, finding 1), `.TopLevelToViewDistance`
  (λ 14 is drawn up to the view distance).

**S27a** (`tests/test_engine_far_benchmark.cpp`, non-gating, CI about 0.5 s; `SAIGA_FAR_BENCHMARK=full` locally: the
test generator at 1 m over 128 chunks, a 30 km path at 200 m/s with the asynchronous pool): band evaluations per second
per level, node build and cache read ms, selection ms, the far lag (desired nodes not built, max and frames).

**S27b** (`tests/test_engine_far_net.cpp`, about 1.0 s; host + 1 client over loopback, `world_net_test_setup.h`):

- `RegionMessages.RoundTripAndBounds`.
- **`FarNet.HostAndClientAgree`** (required): a streaming world; the client's view camera 2.5 km from its player; host
  edits (terrain in a far node, tombstones in level-1..3 nodes, a record at another version); after the sync every
  installed node's instance array and keys on the client equal the host's for the same camera (bitwise), also the
  level-0 sets of the held chunks; again after further edits (resend) and after a host load (`Resync`).
- `FarNet.AgreeWithoutStreaming` (the `all` subscription, local derivation), `.ResendIsCoalescedAndBudgeted`,
  `.PartialResendCarriesOnlyChangedChunks` (one edited chunk of 50: the resend's size and the client's summary equal
  the host's),
  `.StaleTicketOrEpochDropped`, `.JoinRejectsAnotherFarHash` (in `test_engine_world_net.cpp`),
  `.ClientCoarseTerrainShowsFarEdits` (the merged level-2 tile of the client equals the host's).

**S27c** (`tests/test_vulkan_impostors.cpp`, about 1.5 s: bakes of three meshes and 12 small frames; the reason is in
the file):

- `ImpostorMath.OctahedralEncodeDecode` (CPU copies of the GLSL functions, both mappings), `.FrameWeights` (sum 1, the
  three nearest frames, the hemisphere clamp, the billboard's top view).
- `ImpostorBake.FramesMatchDirections` (a test mesh with a marked +x side: per frame the coverage centroid and the
  normal of the marked side), `.DilationLeavesNoDarkFringe`, `ImpostorFile.RoundTripAndStaleness`.
- `ImpostorRender.LodSelectsImpostorBeyondLastLod` (statistics entry 4, tracked meshes), **`.KindsMatchMesh`** (the
  comparison: a test tree drawn as the mesh, as a billboard and as an octahedral impostor at the switch distance from
  five directions (side, 30, 60 degrees, top, oblique): coverage IoU >= 0.85 octahedral, >= 0.7 billboard; mean albedo
  within 0.04), `.Relightable` (noon vs sunset: the lit side follows the sun like the mesh's), `.DepthIntersectsGround`,
  `.CapacityIsFatal` (death test).
- `ImpostorShadows.CasterInFarCascade` (the cascade-3 coverage of an impostor caster within 10 % of the mesh's),
  `.AtlasFaceCaster`; `test_vulkan_shadows.cpp`'s `PipelineTableSlotForNewClass` adapted to seven classes.
- Goldens (dedicated commit, lavapipe): `impostor_kinds` (`ImpostorGolden.Kinds`, 384 x 128, ACES at a fixed EV100,
  noon: mesh | billboard | octahedral) in `test_vulkan_impostors`; `far_forest` (`FarGolden.Forest` in the new
  `tests/test_engine_far_render.cpp`, about 1.2 s with the reason: the far test world with impostors and shadows from 400
  m above the ground over 8 km, 512 x 512, golden mode).

**S27d** (`tests/test_engine_retired_versions.cpp`, about 1.0 s; the test generator with a retirement variant):

- `Retirement.RegistrationChecks` (death tests), `.ConversionRunsInTheBackground` (the load returns before any base is
  stored; the conversion finishes within the budgeted updates, resumes after a save / load in the middle, progress in
  `world_status`), `.ProtocolVersion3`, `.LoadStoresBasesOnce` (a world with records at v1 saved by a build
  where v1 is current, loaded by `{storeBelow 2, callableFrom 1}`: stored bases equal the generated placements, the
  next save after the conversion has `BASE`, `world.hash()` unchanged by the conversion),
  `.OnDemandConversionForSubscribedChunk`, `.CurrentBelowStoreBelowIsRefused`, `.LoadWithoutCodeUsesStoredBases` (`callableFrom 2`: a counting generator is never
  called below 2), `.MissingBaseIsALoadError`, `.ReadersUseStoredBase` (residency, content set, tombstone check,
  `tierOnePosition`, far node).
- `Retirement.DirectoryRoundTripAndCompaction` (`RBAS`, `CIDX` 2), `.Index1Reads` (`save_dir_s25/` opens),
  `.BaseSnapshotsToClients` (streaming and `all`; the client never generates v1), `.RegionSnapshotCarriesFarBases`.
- `Retirement.CommittedSaveLoads` (`data/tests/engine/save_s27d.bin`) and `.CommittedDirectoryOpens`
  (`data/tests/engine/save_dir_s27d/`), written with `SAIGA_UPDATE_GOLDEN=1` in a dedicated commit.

**S27e** (local; the games are not run by CI): the scenario `flight_content_hashes` (both entries, the far block),
the localOnly scenario `flight_far_reaches_horizon` (a `RecordingRenderSink` and a camera at the circuit: nodes up to
level 4 within 30 km, the resident instances within the budget table's ±30 %), the demo screenshots (headless
`--screenshot`: noon, sunset, `--impostors billboard`), the crossing benchmark (headless, and the user's windowed
acceptance run).

## Benchmarks (R-TEST-2)

- S27a and S27c change the count pass, the instance shaders and the mesh records: `sample_vulkan_scene_benchmark`
  (headless, an agent runs it) before and after each part, within 5 % (far flags 0, no impostors);
  `game_world --benchmark flyover|forest` need a window and are run by the user (memory "no windows"), reported in
  Results.
- `test_engine_far_benchmark` (S27a) with `SAIGA_FAR_BENCHMARK=full`, reported.
- S27e: `game_flight --headless --benchmark crossing` (agent) and the windowed run (user; reported, not gated: p99 <= 1.5x
  median, max <= 33 ms, 0 streaming stalls); the far GPU sections against §17.10 reported; a baseline committed.

## Done when

- S27a: the three required far-set tests and the rest of S27a's tests pass in CI on all compilers (the v3 far block
  reproduced, Clang with UBSan); existing goldens and hashes unchanged; benchmarks reported.
- S27b: `FarNet.HostAndClientAgree` and the rest pass in CI; S26's tests unchanged except the protocol version.
- S27c: the impostor tests and the two goldens pass on lavapipe; the bake tool works headless; benchmarks reported.
- S27d: the retirement tests pass; `save_dir_s25/` and the S23 blobs keep loading; the two new goldens committed.
- S27e: flight's hash file reproduces both entries; the crossing acceptance passes locally; screenshots reviewed.
- `docs/engine_design.md` and AGENTS.md amended (below) with each part.

## Verification

```shell
# CI recipe (AGENTS.md "Build (Linux)"), then
cd build && ctest --output-on-failure --parallel 4
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json ctest -R 'test_(vulkan|engine)_(far|impostor)' --output-on-failure
# Clang job equivalent: -DCMAKE_CXX_COMPILER=clang++ -DSAIGA_CONTENT_UBSAN=ON, then test_engine_content and
# test_engine_far_content
# hashes (dedicated commits): SAIGA_UPDATE_CONTENT_HASHES=1 ./build/tests/test_engine_content --gtest_filter='ContentHash.*'
#   and the far block: SAIGA_UPDATE_CONTENT_HASHES=1 ./build/tests/test_engine_far_content --gtest_filter='FarHash.*'
# goldens (dedicated commits, lavapipe): SAIGA_UPDATE_GOLDEN=1 ./build/tests/test_vulkan_impostors
#   --gtest_filter='ImpostorGolden.*'; ./build/tests/test_engine_far_render --gtest_filter='FarGolden.*';
#   ./build/tests/test_engine_retired_versions --gtest_filter='Retirement.Committed*'
# benchmarks: the AGENTS.md bench recipe; sample_vulkan_scene_benchmark; SAIGA_FAR_BENCHMARK=full
#   ./build-bench/tests/test_engine_far_benchmark; S27e: (cd build-bench/samples/games && ./game_flight --headless
#   --benchmark crossing)
# S27e assets: ./build/samples/games/game_flight --bake-impostors (writes data/flight/impostors/)
```

## Implementation steps

Each step builds with the CI recipe and passes `ctest`.

**S27a**

1. Toolkit (`HierarchicalOrder`, `FarThinning`) with `FarToolkit.*`; the lint covers them.
2. `keptCount(version, ...)` everywhere, the registration checks, `farHash`; the death tests.
3. `evaluateCandidate` / `generateFarBand`; `generateChunkPlacement` refactored (the committed hashes unchanged);
   `FarSet.DirectEqualsFilteredFullChunk` on v2.
4. Test generator v3; the v3 entry of the hash file without the far block (dedicated commit).
5. `FarBase`, `FarSummary`, `FarBaseBuilder`, `ContentCache` entries, `ContentSource::requestFarBase`; the far block of
   the hash file (dedicated commit).
6. `FarCache` with its tests.
7. `RenderSceneTypes`/`RenderScene`/`SceneCulling`/shaders: flags, `FarFrame`, fade, compensation, min pixels;
   `RenderSink::setFarParameters`; `test_vulkan_far_content`.
8. `FarContentSystem` with selection, swaps, level-0 far nodes, overlays, live changes; `ContentRenderSystem`'s View
   sets off in far spaces, `meshOf` and the unknown-mesh logging moved to a shared helper (`ContentMeshes`);
   `SpaceTemplate::farLevels`; readiness; the far tests.
9. `far_content`, the Engine tab section; the benchmark test; design-doc and AGENTS.md amendments of S27a.

**S27b**

1. Messages and codecs; `farHash` in the generation info and `JoinRequest`; protocol 2.
2. `HostRegionSubscriptions`, `ClientRegionSync`, the far system's summary source on streaming clients, the holds.
3. Coarse terrain patches on clients; `world_status.net.regions`; the tests; amendments.

**S27c**

1. Types, the mesh record, the classes and buckets (no impostor registered yet: images unchanged), five statistics
   entries.
2. `ImpostorAtlas`, `ImpostorFile`, `ImpostorBaker` and the bake shaders; `RenderScene::bakeImpostor`.
3. The impostor pipelines and the count pass's impostor LOD; `ImpostorRender.*`.
4. Shadow entries; `ImpostorShadows.*`.
5. `--bake-impostors`, the run-time bake, the UI; the goldens (dedicated commit); amendments.

**S27d**

1. `GeneratorRetirement` and its checks; `StoredBases` and the codec; the pipeline's lookup.
2. `BASE`, `RBAS`, `CIDX` 2; `StoredBaseConversion` (background, on demand for subscribed chunks) after load and open.
3. `ChunkSnapshot` bit 3, region far bases; `chunk_info.stored_base`; the tests; the goldens (dedicated commit);
   amendments.

**S27e**

1. Flight v2 and its hash entry (dedicated commit); `farLevels`, `fullRadius`, the settings.
2. Impostor options, the baked assets (dedicated commit), `--impostors`.
3. The crossing benchmark, `headlessBenchmarks`, p99 / max; the measurements; the baseline; screenshots; Results.

## Files

**S27a (76)**: `src/saiga/engine/content/gen/HierarchicalOrder.h`, `HierarchicalOrder.cpp`, `FarThinning.h`,
`FarGeneration.h`, `FarGeneration.cpp`, `ChunkGeneration.h`, `ChunkGeneration.cpp`, `FlatGenerator.h`,
`AuthoredSpaceGenerator.h`; `src/saiga/engine/content/Generator.h`, `ChunkContent.h`, `GeneratorList.h`,
`GeneratorList.cpp`, `FarContentSystem.h`, `FarContentSystem.cpp`, `FarSummary.h`, `FarSummary.cpp`, `FarCache.h`,
`FarCache.cpp`, `FarBaseBuilder.h`, `FarBaseBuilder.cpp`, `ContentCache.h`, `ContentCache.cpp`,
`GenerationPipeline.h`, `GenerationPipeline.cpp`, `ContentRenderSystem.h`, `ContentRenderSystem.cpp`,
`ContentHashFile.cpp`, `ContentMeshes.h`, `ContentMeshes.cpp`; `src/saiga/engine/save/SaveFileSystem.h`,
`SaveFileSystem.cpp`, `MemorySaveFileSystem.h`, `MemorySaveFileSystem.cpp`; `src/saiga/engine/api/WorldApi.cpp`;
`src/saiga/engine/terrain/HookGenerator.h`, `TerrainSystem.h`, `TerrainSystem.cpp`;
`src/saiga/engine/world/SpaceTemplate.h`, `World.h`, `World.cpp`; `src/saiga/engine/net/NetSchema.cpp`;
`src/saiga/engine/sync/RenderSink.h`, `VulkanRenderSink.h`, `VulkanRenderSink.cpp`, `RecordingRenderSink.h`,
`RecordingRenderSink.cpp`; `src/saiga/engine/tools/WorldTools.cpp`; `src/saiga/engine/app/EngineAppDebugUi.cpp`;
`src/saiga/vulkan/scene/RenderSceneTypes.h`, `RenderScene.h`, `RenderScene.cpp`, `SceneCulling.h`,
`SceneCulling.cpp`, `InstanceBuffer.h`, `InstanceBuffer.cpp`, `MeshPool.h`, `MeshPool.cpp`; `shader/vulkan/scene/instance_common.glsl`, `instance_count.comp`, `instance.vert`,
`prototype_foliage.vert`, `lighting/shadow_depth.vert`, `lighting/shadow_foliage.vert`;
`samples/games/flight/content/OverworldGenerator.h`; `tests/content_test_generator.h`, `tests/far_test_setup.h`,
`tests/test_engine_content.cpp`, `tests/test_engine_far_content.cpp`, `tests/test_vulkan_far_content.cpp`,
`tests/test_engine_far_benchmark.cpp`, `tests/CMakeLists.txt`; `data/tests/engine/content_hashes.json`;
`docs/engine_design.md`, `AGENTS.md`, `docs/stages/S27_far_content.plan.md`.

**S27b (35)**: `src/saiga/engine/net/NetIds.h`, `RegionMessages.h`, `RegionMessages.cpp`,
`HostRegionSubscriptions.h`, `HostRegionSubscriptions.cpp`, `ClientRegionSync.h`, `ClientRegionSync.cpp`,
`Replication.h`, `Replication.cpp`, `GenerationInfo.h`, `GenerationInfo.cpp`, `JoinMessages.h`, `JoinMessages.cpp`,
`JoinCheck.cpp`; `src/saiga/engine/world/World.h`, `World.cpp`; `src/saiga/engine/content/FarContentSystem.h`,
`FarContentSystem.cpp`, `FarSummary.h`, `FarSummary.cpp`; `src/saiga/engine/terrain/TerrainVisualPatch.h`,
`TerrainVisualPatch.cpp`, `TerrainSystem.cpp`; `src/saiga/engine/net/NetSchema.h`, `NetSchema.cpp`,
`EngineMessages.cpp`; `src/saiga/engine/api/WorldApi.cpp`; `src/saiga/engine/tools/WorldTools.cpp`;
`tests/test_engine_far_net.cpp`, `tests/test_engine_world_net.cpp`, `tests/world_net_test_setup.h`,
`tests/CMakeLists.txt`; `docs/engine_design.md`, `AGENTS.md`, the plan.

**S27c (50)**: `src/saiga/vulkan/scene/RenderSceneTypes.h`, `RenderSceneTypes.cpp`, `RenderScene.h`,
`RenderScene.cpp`, `MeshPool.h`, `MeshPool.cpp`, `SceneCulling.h`, `SceneCulling.cpp`, `ShadowPipelineTable.h`,
`ShadowPipelineTable.cpp`, `ImpostorAtlas.h`, `ImpostorAtlas.cpp`, `ImpostorBaker.h`, `ImpostorBaker.cpp`,
`ImpostorFile.h`, `ImpostorFile.cpp`; `shader/vulkan/scene/instance_common.glsl`, `instance_count.comp`,
`instance_write.comp`, `bucket_scan.comp`, `impostor_common.glsl`, `impostor.vert`, `impostor.frag`,
`impostor_bake.vert`, `flat.frag`, `prototype_foliage.frag`, `lighting/shadow_impostor.vert`,
`lighting/shadow_impostor.frag`; `src/saiga/engine/sync/VulkanRenderSink.h`, `VulkanRenderSink.cpp`;
`src/saiga/vulkan/world/PrototypeForest.cpp`; `samples/vulkan/sample_vulkan_scene_benchmark.cpp`; `tests/forest_reference.h`; `src/saiga/engine/app/EngineApp.h`,
`EngineApp.cpp`, `EngineAppSetup.h`, `EngineMain.cpp`, `EngineAppDebugUi.cpp`; `tests/test_vulkan_impostors.cpp`,
`tests/test_engine_far_render.cpp`, `tests/render_scene_test_context.h`, `tests/test_vulkan_scene.cpp`,
`tests/test_engine_terrain_render.cpp`, `tests/test_vulkan_shadows.cpp`, `tests/CMakeLists.txt`;
`data/tests/golden/impostor_kinds.png`, `far_forest.png`; `docs/engine_design.md`, `AGENTS.md`, the plan.

**S27d (51)**: `src/saiga/engine/content/Generator.h`, `GeneratorList.h`, `GeneratorList.cpp`, `StoredBases.h`,
`StoredBases.cpp`, `StoredBaseCodec.h`, `StoredBaseCodec.cpp`, `StoredBaseConversion.h`, `StoredBaseConversion.cpp`, `GenerationPipeline.h`, `GenerationPipeline.cpp`,
`ContentCache.cpp`, `FarSummary.cpp`, `FarBaseBuilder.cpp`; `src/saiga/engine/save/SaveFormat.h`, `WorldSave.cpp`,
`WorldLoad.cpp`, `SaveDiff.cpp`, `SaveDirectoryFormat.h`, `ChunkRecordCodec.h`, `ChunkRecordCodec.cpp`,
`ChunkStore.h`, `ChunkStore.cpp`, `WorldSaveDirectory.cpp`; `src/saiga/engine/net/ChunkMessages.h`,
`ChunkMessages.cpp`, `HostChunkSubscriptions.cpp`, `ClientChunkSync.cpp`, `RegionMessages.h`, `RegionMessages.cpp`,
`HostRegionSubscriptions.cpp`, `ClientRegionSync.cpp`, `GenerationInfo.cpp`, `JoinCheck.cpp`, `JoinMessages.h`;
`src/saiga/engine/content/FarContentSystem.cpp`; `src/saiga/engine/api/WorldApi.cpp`; `src/saiga/engine/world/World.h`, `World.cpp`;
`src/saiga/engine/tools/WorldTools.cpp`; `tests/test_engine_retired_versions.cpp`, `tests/content_test_generator.h`, `tests/CMakeLists.txt`;
`data/tests/engine/save_s27d.bin`, `save_dir_s27d/header.sgh`, `save_dir_s27d/world.1.sgw`,
`save_dir_s27d/regions/0/0.0.0.sgr`; `docs/engine_design.md`, `AGENTS.md`, the plan.

**S27e (21 + 7 assets)**: `samples/games/flight/content/OverworldGenerator.h`, `OverworldGenerator.cpp`,
`FlightWorld.h`, `FlightWorld.cpp`, `FlightRender.h`, `FlightRender.cpp`, `FlightCrossing.h`, `FlightCrossing.cpp`,
`main.cpp`; `samples/games/common/RenderAssets.h`, `RenderAssets.cpp`; `src/saiga/engine/app/EngineAppSetup.h`,
`EngineMain.cpp`, `EngineApp.cpp`; `src/saiga/vulkan/world/WorldBenchmark.h`, `WorldBenchmark.cpp`;
`data/flight/content_hashes.json`; `data/tests/benchmarks.json`; `docs/engine_design.md`, `AGENTS.md`, the plan;
`data/flight/impostors/flight_spruce.octahedral.impostor`, `flight_broadleaf.octahedral.impostor`,
`flight_spruce.billboard.impostor`, `flight_broadleaf.billboard.impostor`, `flight_rock.octahedral.impostor`,
`flight_ruin__wall.octahedral.impostor`, `flight_ruin__pillar.billboard.impostor`.

## Risks

- **GPU time of far impostors** (budget table: about 0.9 M drawn cards at the very slow default): sub-pixel cards are
  inefficient on every GPU and very slow on lavapipe. Mitigation: `levelRatio`, `minPixels`, size compensation instead
  of density, `D0` and the view distance as live settings (S37's tiers); the CI tests keep far scenes small (the golden
  under 1.5 s).
- **Frame spikes in the crossing** (no frame above 33 ms): the instance buffer is reserved up front, installs are
  budgeted per frame, impostor arrays grow only while loading (all flight meshes are registered at start), the bench
  refuses run-time bakes (H14, review round 1, finding 19).
- **Pops at swaps** if the horizontal-distance rule is broken by a later change: `FarSelection.VisibleInstancesAreInstalled`
  guards the invariant.
- **Floating-point re-snap differences between peers**: none, the re-snap is integer (H7) and tested bitwise (S27b).
- **Bake differences between drivers**: the committed assets come from the development GPU or lavapipe; tests never
  compare against committed assets (they bake in process), the goldens bake on lavapipe.
- **Disk cache staleness after a generator change of an unreleased version** (during development): the key contains
  the far hash and the plan hash, not the candidate code; a developer changing `candidate()` of a version under
  development must delete the cache (`--far-cache` with a fresh directory; the far test runs memory only). Documented
  in AGENTS.md.
- **PR size**: a and c are counted at 76 and 50; if a grows past 95, the far disk cache (6 files) moves to b.

## Open questions (with the chosen defaults)

1. **Region summaries are derived, not saved** (H10). This deviates from the user's decision 1 (the S27 row: summaries
   "in `save()` blobs and chunk store records"): S25 already keeps and saves all modification state, so saving
   summaries would be a second copy that can disagree. The summary encoding is canonical, so a later stage that evicts
   unloaded chunks' modification state can store it unchanged; S27 does not implement that eviction. **Needs the
   user's confirmation before implementation.** Default: derived (review round 1 agrees).
2. **Thinning default**: content keep **0.85** per level (the user's "very slow"), with the runtime `levelRatio` (H4)
   as the game's control for faster thinning (1.48 gives the density of a 0.75 curve). Default 0.85 / r = 2: about 3.5
   M resident and 0.9 M drawn instances in flight's view; the far GPU time is the main risk (Budget estimate).
3. **The prototype fixture as S48** (H18) instead of a sixth S27 part. Default: S48 (review round 1 agrees).
4. **Committed baked impostor assets** (`data/flight/impostors/`, 7 files of about 1-2 MB after zstd) rather than
   baking at the first start into a cache directory. Default: committed (offline tool, as the row asks).
5. **Retiring placement versions only** (H16): plan and terrain versions never retire. Default: placement only.

## Design-doc amendments (R-DOC-2, with the implementation)

- **§3** (with each part): rows "Far content (S27a, S27b)", "Impostors (S27c)", "Retired generator versions (S27d)";
  the known deviations: "until S27" → "until S48" for `#pragma omp` and the float prototype hook (H18).
- **§4 Terms**: "far node" (a region of level L >= 1 with its far set), "importance level λ".
- **§7.9** (`SpaceTemplate`): `farLevels`; `WorldSetup::farCache`; **§7.10**: `World::farContent()`,
  `setFarContentSettings`; `spaceReadiness`'s comment: "S27: and the far nodes".
- **§10.1**: `addMesh`'s "impostor, skin: S27, S34" → "the impostor LOD: `MeshLods::impostor` (S27c); skin: S34"; the
  flags of `StaticInstance` (H6); `setFarParameters`, `bakeImpostor`, `impostorStatistics`; `RenderSink::
  setFarParameters`; far spaces draw level-0 far nodes instead of the content render sets (H7); statistics (five LODs,
  `farInstances`).
- **§10.2**: the count pass's far rules, the impostor LOD and its classes, the three LOD bits.
- **§10.4** rewritten as implemented: the quadtree with per-instance λ and V(λ) (H5) replacing "an instance set thinned
  to a fixed budget ... selected by distance" (with slow thinning the instance count per node grows as `(4 keep)^L`; the
  budget is the resident and installed bytes, not a per-node count); hierarchical order (H2), `keptCount(version, ...)`
  (H3), the content / render split of thinning (H4), far bases and overlays (H7, H8), the disk cache (H9), summaries
  derived (H10); "Every mesh has an impostor as its last LOD" → "every far-content mesh (`ImpostorOptions`)"; the
  impostor section (H13-H15): both kinds, defaults, atlases, relighting, shadows; "Octahedral vs billboard is decided
  in S27" → decided: both, per mesh.
- **§10.7**: `ShadowPipelineTable`'s impostor entries (S27c) instead of "S27's impostor ... register theirs".
- **§10.12**: the far view distance setting.
- **§12.1**: the generator contract's (b) gains the hierarchical order and `keptCount(version, ...)`; the CI test
  [S27] → [exists: S27a]; `Generator` interface listing updated (`keptCount`, `retirement`); the content hash file's
  `far` block; the toolkit's new files in the lint list.
- **§12.2**: "the region modification summary [S27] ... impostor rebuilds [S27]" → "S27: far node re-snaps and
  tombstones (`FarContentSystem::terrainChanged`); summaries are derived"; "the chunk store keeps no bases: stored
  bases come with retiring a version (S27)" → "(S27d: stored placement bases of retired versions)"; "nothing in the
  simulation reads [the pyramid] before S27" → "nothing in the simulation reads it" (far content does not use it).
- **§12.3**: the "region levels" row: the far nodes and their selection.
- **§13.2**: "region levels: S27" → exists; the S27b paragraph (`RegionInterest`, `RegionSnapshot`, revisions, resends,
  holds of level-0 chunks, the coarse terrain patches, the far hash in the handshake); "base snapshots are sent only
  for retired generator versions" → exists (bit 3, S27d).
- **§14**: "impostor and LOD baking as an offline tool (S27)" → `--bake-impostors` and the file format; LOD baking
  (geometric simplification) stays a later tool (not planned).
- **§15.1**: `BASE` in the section list and `kSaveSections`; `RBAS`, `CIDX` format 2; "the modification state (plus
  the stored base of retired versions)"; the eviction of unloaded chunks' modification state from memory (S25 G2)
  stays open: it would store the canonical `FarSummary` encoding (H10).
- **§15.3**: retiring as implemented (H16): placement only, `GeneratorRetirement`, the two-build process, the load
  errors; the header's "planned: S27" → exists.
- **§17.5-§17.7**: the far and impostor tests, the goldens `impostor_kinds` / `far_forest`, the crossing benchmark;
  "From S27 the benchmarks run on the 32 km world" → "the `game_world` benchmarks run on its 32 km space (since S36 at
  its centre); S27e adds `game_flight --benchmark crossing` over the whole world; S48 moves `game_world` to generated
  content"; the flyover's "(4096, 4096) until S27" sentence → the S36 centre.
- **§17.10**: far content's share of the opaque budget reported (gate S37).
- **§18.4**: flight: "`fullRadius` 3000 m until S27" → S27e's values, far content to the horizon, impostors,
  `--impostors`, `--benchmark crossing`; "`game_world` and racing stay on the prototype fixture until S27" → "until S48".
- **§19**: the `placeTrees` row: "S27 (`game_world`, racing)" → "S48".
- **§21**: remove "Impostor type (octahedral vs billboard) and far-content generation cost per region" (decided; the
  measured cost in the plan's Results).
- **§22**: the S27 row split into S27a-S27e rows (as S36's), each "[exists]" when merged; "S36 adds impostor shadows if
  S27 is done" → done by S27c; "S27 bakes skinned impostors if S34 is done, otherwise S34 does" → S34; "S27 bakes the
  smooth-textured material parameters if S43 is done, otherwise S43" → S43; S30's row: its far meshes and summary input
  extend S27's `FarSummary` with a piece section; a new row **S48 Prototype fixture retirement** (depends on S27e;
  done when: `game_world` and racing on an integer generator with far content, the float hook and `#pragma omp` gone
  from the games, the S02 goldens regenerated on generated content, new baselines, racing's scenarios re-recorded);
  S48 is added to S44's dependencies (first gameplay in `samples/games/world`); S30's and S37's rows note that their
  `game_world` baselines stay on the prototype fixture until S48.

## AGENTS.md changes

- Repository layout: `engine/content/` (`FarContentSystem`, `FarSummary`, `FarCache`, `FarBaseBuilder`, `StoredBases`,
  `StoredBaseCodec`; `gen/HierarchicalOrder`, `gen/FarThinning`, `gen/FarGeneration`), `engine/net/` (`RegionMessages`,
  `HostRegionSubscriptions`, `ClientRegionSync`), `vulkan/scene/` (`ImpostorAtlas`, `ImpostorBaker`, `ImpostorFile`,
  the impostor shaders), `data/flight/impostors/`, the new tests, `save_s27d.bin` / `save_dir_s27d/`.
- Tests: the budgets of the new binaries; the far cache note (memory only in tests; delete a development cache after a
  change of an unreleased version's `candidate()`).
- Goldens: the `impostor_kinds` and `far_forest` recipes; the S27d save goldens' recipe.
- Benchmarks: `game_flight --benchmark crossing` (also `--headless`), `SAIGA_FAR_BENCHMARK=full`.
- Game engine: `--bake-impostors`, flight's `--impostors`, `--far-cache`; the "until S27" mentions → S48.

## Deviations during the implementation

- S27a: the far cache (`FarCache`) serialises its `SaveFileSystem` calls with one mutex instead of a pool lane of the
  `SaveIoQueue` pattern (the same guarantee: one IO at a time; the reads and writes run inside the far pool jobs, the
  world-creation stamp and bound in the World constructor). Temporary names use a process-wide counter (two worlds of
  one process, `--coop`, may share a directory). `FarCache::decode` takes the chunks' versions from the caller (the key
  covers them; the file format is the plan's). The disk root is created with `std::filesystem::create_directories`.
- S27a: `SaveFileSystem` gains only the non-virtual `removeTree(dir)` (list and remove); `list(dir)` existed, so
  `MemorySaveFileSystem` is unchanged (2 files fewer).
- S27a: `RenderSink` also gains `staticInstanceLimit()` and `reserveStaticInstances(count)` (virtual, with defaults;
  `VulkanRenderSink` forwards to `RenderScene::staticInstanceLimit()` / `reserveInstances`, `RecordingRenderSink` has a
  settable limit): the effective cap needs the device limit, which the engine sees only through the sink.
  `RenderScene` gains `staticInstanceLimit()`, `staticInstanceCapacity()` and `farParameters()`; `SubAllocatedBuffer`
  gains `reserve(capacity)` (2 files more).
- S27a: installed nodes "pin" their `FarBase` by the far system's `shared_ptr` (an evicted cache entry stays alive
  there); the `ContentCache` has no pin API (`findFar`, `insertFar`, `setFarBudget`).
- S27a: `ContentSource::requestFarBase(pool, node, runs, farHash, parent, disk, priority, done, hook)` returns a
  `FarBuildRequest` (its `cancel(pool)` cancels the queued jobs; the block jobs are submitted later) instead of a job ID;
  with a disk cache the first job reads the file, its completion submits the block jobs on a miss (one frame later).
  The last block job assembles the base, inserts it into the cache and writes the file; the first completion after the
  assembly delivers it once.
- S27a: `FarSummary` is an in-memory value without revisions and without an encoding (S27b adds the canonical
  `encodeFarSummary` with `RegionSnapshot`); `deriveFarSummary` and `farVersionRuns` are free functions with
  `FarNodeChunks`, `farNodeOf`, `farDeltaStep`, `farDeltaAt` (`FarSummary.h`).
- S27a: the far pool priority is 2 000 000 (`FarContentSystem::kFarPriority`): behind the residency (required -100 000 +
  d, prefetch 50 000 + d), the terrain tiles (1 .. about 8 000) and the grass masks (100 000 + d).
- S27a: the resident cap stops refining nodes, but nodes already requested or built still install (the full benchmark
  reached 9.8 M resident instances with the cap 6 M: the test generator v3 is about 5 times as dense as flight); the
  log line says so once.
- S27a: `TerrainSystem` is unchanged: the World's `setContentView` callback calls the content render system and then
  the far system (both run; 2 files fewer). `ChunkGeneration.h` gains `chunkSpacing(in)` and `GenerationPipeline.h`
  `chunkInputsOf(space)` (moved out of an anonymous namespace: `FarBaseBuilder` and the tests use them).
- S27a: flight's `OverworldGenerator` v1 returns `candidatesPerChunk` at every level (H2: a released row-ordered
  version) instead of Scope 2's "unchanged values" (`n >> level`).
- S27a: the test generator v3 seeds `hierarchicalCell` per chunk and slot (the test generator's two slots have their own
  grids; flight's two tree slots share cells, S27e uses the seed without the slot as H17 says); rocks keep 0.7 with the
  default minimum 1/32. The v3 hash entry pins plan v3 and placement v3. `ContentHash.CommittedHashesReproduce` and
  `ContentHashFile.UpdateAndMismatch` run on `contentTestSetup(3)` and share one cache (a generator identity per
  cache): `test_engine_content` got faster (5.6 s alone, 6.97 s before).
- S27a: the far block's nodes: the level-1..3 nodes containing chunks (4, 5) and (5, 5) are the same three nodes
  ((1, 2, 2), (2, 1, 1), (3, 0, 0)); the level-1 node (1, 3, 3) of the shrine's chunk (6, 6) is added (4 nodes). The
  digest: FNV-1a 64 seeded `saiga.far.digest.v1` over the thinning hashes and per node (space, level, x, z, hash); the
  node hash `FarBaseBuilder::contentHash` (seeded `saiga.far.content.v1`). `checkFarHashes` builds a node's blocks on a
  `JobPool(3)`.
- S27a: the far tests' camera paths use D0 16..300 m and view distances 60..400 m (not 2 km; the binary's 1.5 s budget);
  the level-4 node of the tombstone test (256 chunks) is built once. `FarContent.CompensationOnlyForFlaggedMeshes` is
  part of `FarRender.CompensationScalesInstanceAndBounds` in `test_vulkan_far_content` (the rule is the GPU's: static
  parts (λ 15), an uncompensated mesh and flags 0 are drawn unscaled); `FarRender.AtlasFaceIgnoresTheCamera` is
  `AtlasTest.FarInstancesIgnoreTheCamera` in `test_vulkan_local_lights.cpp` (its atlas fixture: the faces rendered from
  60 m away, beyond V(0), still hold the pillars' shadows when the camera comes near; not re-rendered). The
  compensation test measures the projected height in the colour image of thin boards (not by a depth readback).
- S27a: the vertex shaders compute the far scale from the instance origin's distance (as specified); the count pass also
  grows the bounding sphere's centre offset with the compensation (the sphere about the scaled mesh). The shadow
  pipelines' atlas variants (`ATLAS_DEPTH`) skip the far scale at compile time. The count pass counts `farInstances` /
  `farFaded` with atomics in the two unused words of the statistics block (`bucket_scan.comp` names them).
- S27a: `far_content` is not an edit operation (its settings are runtime render settings, also in read-only mode); its
  arguments are the settings' fields in snake case (`level_ratio`, `full_distance`, ...); a change drops every node
  (the next update selects again). `WorldApi.h` declares it (1 file more); `test_engine_world_api.cpp`'s
  every-tool test calls it.
- S27a: the Engine tab's node overlay draws each installed node's square 2 m above the terrain at its corners (not a 3D
  box), one colour per level; `EngineApp.h` / `EngineApp.cpp` hold the toggle and call the overlay (2 files more).
- S27a: `NetSchema.h` gains the template's `farLevels` (1 file more).
- S27a: file count: 83 files changed against `stage-s27` (the plan's 76, plus `bucket_scan.comp`, `WorldApi.h`,
  `EngineApp.h`, `EngineApp.cpp`, `ContentHashFile.h` (`checkFarHashes`), `NetSchema.h`, `SubAllocatedBuffer.h`,
  `SubAllocatedBuffer.cpp`, `tests/content_test_setup.h` (`contentTestSetup(3)`), `tests/test_engine_world_api.cpp`,
  `tests/test_vulkan_local_lights.cpp`; minus `MemorySaveFileSystem.{h,cpp}` and `TerrainSystem.{h,cpp}`).

- S27b: the far hash in the handshake: `JoinRequest` carries `GeneratorList::Entry::farHash` (versions 1..`version()`,
  every slot), and the host compares it only for a client of the same `version()` and slot count (a newer client build
  hashes more versions or slots and may still join, S26). The generation info carries `farThinningRangeHash` (new in
  `GeneratorList.{h,cpp}`, 2 files more; seeded `saiga.far.thinning.range.v1`) over the host's pinned..current
  versions and slots, checked by the client in `adoptablePins` ("far thinning of generator X differs": a local
  `Rejected`, as other adoption failures). Both are always encoded (protocol 2), no version-dependent decoding.
- S27b: the client subscribes the far nodes of levels >= 1 its far system **desires or has installed** and holds the
  chunks of its desired and installed level-0 nodes: an installed node's summary stays subscribed and current (the
  plan kept it unsubscribed and frozen until the node's removal); it is dropped when the node is neither desired nor
  installed.
- S27b: the coarse terrain takes per chunk without local state the **finest received** summary's deltas (not "the
  installed node's, else the finest"): a swap then needs no terrain patch, only a summary change or drop queues the
  chunk's box. `FarDeltaSource` (the client's interface) lives in `TerrainVisualPatch.h` with `applyFar` / `hasFar`;
  `TerrainSystem.h` gains `setFarDeltas` (1 file more), set by the World on streaming clients.
- S27b: `RegionSnapshotMessage` holds the decompressed body; `decodeFarSummary(body, deltas, M)` is a second step with
  the node's M from the space (the message decoder has no world). A partial resend without a chunk whose revision rose
  is not sent. The client applies entries in arrival order (one ordered channel; the revisions are kept, not compared).
  The host keeps revisions only on a streaming host and outside loads; a host load clears them with the subscriptions.
- S27b: the client's `Resync` drops every far node (`FarContentSystem::dropAll`, level 0 included) with its summaries
  and holds; they are subscribed and built again in the new epoch.
- S27b: `FarContentSystem` gains `inputsReady`, `summaryChanged` and the private `remoteNode` / `runsOf` / `summaryFor` /
  `tombstonesOf`; `FarSummary` gains `deriveFarChunkState`, `emptyFarSummary`, `farVersionRunsOf`, `FarSummary::set`
  and `FarChunkState::revision` / `sameContent` / `clean`. `world_status.net.regions`: the host `{subscribed, queued,
  sent, resent, bytes}`, the client `{subscribed, received, applied, partials, bytes, held_chunks}`. `WorldTools.cpp`
  is unchanged (the status is `WorldApi`'s).
- S27b tests: S27a's `FarContent.OffOnStreamingClients` became `FarContent.StreamingClientWaitsForInputs`
  (`test_engine_far_content.cpp`); `Handshake.JoinRejectsAnotherFarHash` uses a new test generator variant `FarCurveV3`
  (v3's rocks keep 0.6; `content_test_generator.h`, `content_test_setup.h`) and also checks that a newer client whose
  curve differs only in a version the host does not use joins; `test_engine_net.cpp`'s `WorldApiReportsTheNetwork`
  checks `net.regions` (4 files more; `world_net_test_setup.h` unchanged). `test_engine_far_net` uses the far test
  setup (v3, 32 chunks, farLevels 4) with streaming and small residency radii, D0 16 m and a 500 m view distance (its
  camera sees nodes of levels 0..3; a level-3 node of 64 chunks) and injects records on the host
  (`ChunkRecords::set` / `erase` + `onRecordChanged`: `World::tombstone` generates the chunk's full placement); the
  terrain edits are real. `ClientCoarseTerrainShowsFarEdits` compares every tile covering the edited chunk whose level
  is at least the finest summary's (level 1 at its camera) and the pyramid samples over the chunk, rather than one
  level-2 tile.
- S27b: file count: 40 files changed against `stage-s27a` (the plan's 35, plus `GeneratorList.{h,cpp}`,
  `TerrainSystem.h`, `content_test_generator.h`, `content_test_setup.h`, `test_engine_far_content.cpp`,
  `test_engine_net.cpp`; minus `WorldTools.cpp` and `world_net_test_setup.h`).

- S27c: billboard views (not their top view) are reconstructed by a **16-step search** of the frame's slab (height +R ..
  -R along the frame direction) for the first sample inside the shell between the baked front surface and its mirror
  behind the frame plane (a billboard's mesh is rotationally symmetric about +y: the shell is its cross-section), refined
  by 4 bisection steps, instead of the single parallax step; octahedral frames and the billboard's top view keep the
  single step. With the single step `ImpostorRender.KindsMatchMesh`'s billboard IoU was 0.53-0.65 at 30 and 60 degrees
  (a billboard's views are seen up to 45 degrees off their direction; the step misses surfaces far in front of the frame
  plane); with the search 0.75-0.98 (a mirror-free search ghosted above the crowns: the heightfield is solid behind the
  front surface). A second parallax step for the octahedral frames was tried and dropped (the golden changed in 0.4 % of
  the pixels, the far cascade's caster lost accuracy).
- S27c: the coverage `Σ w_a α_a` is sharpened to about one pixel around the 0.5 test for alpha to coverage
  (`clamp((W - 0.5) / fwidth(W) + 0.5)`, as `foliageCoverage`): where the frames disagree, the raw blend made the interior
  translucent (the background showed through).
- S27c: the `VulkanRenderSink` reads the impostor files on **its own `StreamingPool`** (one worker; completions in
  `VulkanRenderSink::update()`, which the app calls every rendered frame before `renderFrame`; `finishImpostorLoads()` for
  tests) instead of the World's pool: the World's pool is destroyed and recreated by a host load with other pins
  (`TerrainSystem::replaceSources`), which would dangle the sink's pointer and discard the reads' completions (their
  meshes would stay deferred). `setImpostorLoading(directory, strict)`; `ImpostorLoadStats {requested, loaded, missing,
  stale, invalid, pending}`, `impostorErrors()` (strict). A file is stale when its source hash or its layout differs.
- S27c: the run-time bakes run at the start of `RenderScene::renderFrame`, before the frame's recording (blocking on the
  main queue: a one-time command buffer, submit and wait), not inside a frame's transfer; `setImpostor` uploads blocking
  the same way (the queue order keeps the frames in flight before the uploads). Both are main thread, outside of a
  frame's recording (asserted).
- S27c: the mesh record's impostor word as planned (`ImpostorRecord {bucket, layer, kindGrid, endDistance}`;
  `farCompensate` in bit 31 of `kindGrid`); the record's `padding.z` holds the billboard's capture elevation (radians),
  `padding.w` a frame's side in layer uv; `kindGrid` also carries the hemisphere (16), top view (17), the
  `PrototypeFoliage` class (18: clay mode shows `prototypeAlbedo`) and the tiles per side (19-23). The count pass and the
  vertex shaders read the record's fields **in place** (`meshCullEnd`, `meshSelectLod`, `meshCompensates` by index,
  `instance_common.glsl`): copying the 128-byte record cost the count pass 13 % in `sample_vulkan_scene_benchmark`.
- S27c: `impostorShadowBias` is a `RenderSceneParameters` field (0.5 texel; not a `LightingParameters` field, whose key
  table drives `set_lighting` and the environment files); the cascade casters move the reconstructed point away from the
  light by it times the cascade's texel size (the push constant's `pad0`, `ShadowPipelineTable::bind`'s `impostorBias`).
  `ShadowPipelineTable::Entry::impostorSet`; `bind` / `bindAtlas` take the impostor set. Both kinds share one shader
  pair per pass (the frame set by the record's kind, no `IMPOSTOR_BILLBOARD` define).
- S27c: the debug tint is `RenderScene::setImpostorDebug` (a third vec4 `farC` of the `FarFrame` block), not a
  `FarRenderParameters` field; `set_far_render` (in `AppTools.cpp`, 1 file more) sets it and the `FarRenderParameters`
  fields (the far system sends its own again when its settings change).
- S27c: `RenderScene` also gains `impostorMeshes`, `impostorOptions`, `impostorLayoutOf`, `impostorReady`,
  `impostorAtlas` (tests), `meshName` (the bake tool's file names); `ImpostorStatistics {layers, layerCapacity, meshes,
  ready, pending, deferred, bakes, uploads, failedBakes}`; `MeshPool::Mesh::cullEndDistance` (the CPU set test,
  `InstanceBuffer.{h,cpp}`: 2 files more). The CPU references of the frame math are in `ImpostorFile.{h,cpp}`
  (`ImpostorLayout`, `impostorOctEncode` / `Decode`, `impostorFrameWeights`), not in `RenderSceneTypes.cpp` (unchanged).
- S27c: the source hash also covers the layer size (through the layout) and, for `PrototypeFoliage` meshes, the alpha
  cutoff and the leaves' and bark's colours of the prototype settings (the bake reads them) besides the foliage seed.
  The bake's frames are mirrored against a camera's (right, down, forward) (X, Y, -d): the bake pipelines use clockwise
  front faces (two-sided faces turn their normal towards the capture camera).
- S27c: `--bake-impostors [dir]` (`AppOptions::bakeImpostors` / `bakeDirectory`, `EngineApp::bakeImpostors`): headless,
  refused with `--no-render`, `--scenarios`, `--benchmark`, `--coop` or `--save`, no MCP server; files written as
  `.tmp` and renamed.
  The atlas's mip chain ends at 8 texels per layer side (7 levels at 512: a 64-texel frame becomes one texel); its
  arrays start at min(4, capacity) layers.
- S27c tests: the suites are the plan's (`ImpostorMath`, `ImpostorBake`, `ImpostorFile`, `ImpostorRender`,
  `ImpostorShadows`, `ImpostorGolden`) plus `ImpostorBake.FoliageClassBakes` (the `PrototypeFoliage` bake variant: a
  perforated leaf card, the colours); `KindsMatchMesh` compares the mean colour of the pixels inside both masks (the
  edge pixels mix the background with alpha to coverage); `AtlasFaceCaster` counts the pixels the caster darkens against
  a frame without it and removes the impostor class's shadow entry (the shadow goes). `FarGolden.Forest` uses D0 150 m,
  a view distance of 2.5 km, the cascades to 800 m and one frame after the first (test speed: 1.25 s on lavapipe; with
  3 km, the 1500 m cascades and five frames 2.2 s); `ImpostorFiles.SinkReadsImpostorFiles` (the sink's files: one loaded,
  one stale, one missing, strict errors, the run-time bakes) is in `test_engine_far_render`; `EngineAppRender.
  SetFarRenderTool` and `EngineAppRender.BakeImpostorsWritesFiles` (the bake tool's files, read by the next app without
  a bake) in `test_engine_app.cpp` (1 file more). `PrototypeForest.cpp`, `tests/forest_reference.h` and
  `tests/render_scene_test_context.h` are unchanged (the five-entry arrays are indexed; 3 files fewer);
  `test_engine_terrain_render`'s `ExpectCounts` asserts the fifth entry 0.
- S27c: file count: 50 files changed against `stage-s27b` (the plan's 50, plus `InstanceBuffer.{h,cpp}`, `AppTools.cpp`,
  `tests/test_engine_app.cpp`; minus `RenderSceneTypes.cpp`, `PrototypeForest.cpp`, `tests/forest_reference.h`,
  `tests/render_scene_test_context.h`).

- S27d: the test generator's retirement variant is a wrapper in the test file (`RetiringGenerator` around
  `TestTerrainGenerator` with a fixed `GeneratorRetirement` per build and a process-wide counter of the `candidate()` /
  `grassMask()` calls below v2) instead of a variant in `content_test_generator.h` (a counter is no content code; the
  header is linted); `content_test_generator.h` is unchanged. The builds: v1 `{0, 1}` (the save's), the converting
  `{storeBelow 2, callableFrom 1}`, the one without the v1 code `{2, 2}`, and v2 `{0, 1}`.
- S27d: `SpaceGeneration` gains `retirement` and `storedBases` (`shared_ptr<const StoredBases>`); the
  `GenerationPipeline` attaches the World's `StoredBases` to every space of its plans (a copy of each `SpaceGeneration`
  with the pointer, also in `replacePlans`), so `generatePlacement`, `ContentSource` jobs and `FarBaseBuilder` reach them
  without the World. `generatePlacement` decodes a stored base of the requested version into the `ContentCache` before
  it would generate (counted as a placement generation of the cache's statistics; `ContentCache.cpp` is unchanged) and
  stops the program in every build with the load error's text for a version below `callableFrom` without a base; the
  assert "never called below `callableFrom`" is a `SAIGA_ASSERT` in `evaluateCandidate` and before `grassMask` in
  `generateChunkPlacement` through the new `ChunkInputs::callableFrom` (`gen/`, linted; 3 files more).
- S27d: the check `current >= storeBelow` is `GenerationPipeline::checkRetirement(plans)` called by the World
  constructor, the load (`stageStoredBases`) and the client's adoption (`Replication::adoptGeneration`), not inside
  `build` (`checkContentHashes` pins lower current versions on purpose). `storeBelow` is in the generation info (the
  client's adoption compares it) and in `JoinRequest::Generator` (the host's join check: `JoinReject{Generators}` "X
  retires the placement versions below ..."), both after the far hash.
- S27d: the conversion (`StoredBaseConversion`, `World::storedBaseConversion()`) starts after every committed load in
  `WorldLoader::run` (the directory open goes through it: `WorldSaveDirectory.cpp` and `ChunkStore.cpp` are unchanged);
  `update()` runs between steps next to `SaveDirectory::afterStep` (`World::step` / `advance`, also paused) and drains
  the streaming pool while its jobs are in flight; the budget is `setJobsPerUpdate(n)` (jobs in flight, default 4; 0
  pauses the background queue, `requestNow` still converts; not a `StreamingSettings` field); `complete(timeout)` for
  tests. Priorities: 1 000 000 in the background (behind the residency, the terrain tiles and the masks, ahead of the far
  nodes), -200 000 on demand. Its progress: `converted`, `remaining`, `inFlight`, `requested`.
- S27d: `BASE` is a raw range of the parser (`ParsedSave::storedBases`, `parseStoredBaseSection` in
  `SaveReader.{h,cpp}`, 2 files more; also used by `diffSaves`); the loader decodes every frame and also compares the
  stamp and static hashes with the plan's (the heights hash is not checked: it would generate the chunk's base). `RBAS`
  holds the zstd frame as its whole section body and needs the record's `RREC` entry; `RecordContent::storedBase`,
  `IndexSummary::storedBase`, `DirectoryLoad::storedBases` (`ChunkStore.h`). `kRecordFormat` stays 1: an older build
  refuses a record with `RBAS` as an unknown section naming the chunk (and the index by its format 2). `diffSaves`'
  `stored_base` difference shows `{bytes, hash}` of the frames.
- S27d: a chunk or region snapshot whose stored base is not converted yet goes to the queue's end at the commit (both
  hosts' subscriptions; `HostChunkSubscriptions::snapshotOf` returns false; statistics `basesSent`,
  `deferredForBase`; the region side `farBases`, `deferredForBase`). The client recompresses a received base (zstd level
  3) for its `StoredBases`. The far bases of a region snapshot live in `FarSummary::farBases` (kept by partial resends)
  and reach the build as `FarRetiredBases` (`FarBaseBuilder.h`) through a new last parameter of
  `ContentSource::requestFarBase` / `FarBaseBuilder::build` / `buildBlock` (`FarContentSystem::retiredBasesOf`);
  `FarSummary.h` gains `FarChunkBase`, `encodeFarBases` and the optional far-bases output of `decodeFarSummary`.
- S27d: the far cache's per-chunk instance form moved into `StoredBaseCodec` (`encodeChunkInstances`,
  `decodeChunkInstances`), used by `FarCache.cpp` (1 file more), the stored base codec and the far bases.
- S27d tests (`test_engine_retired_versions`, 16 tests): `.StoredBaseCodecRoundTripAndBounds` is added;
  `.RegionSnapshotCarriesFarBases` runs at the message and builder level (the host's far bases of a level-1 node with
  four retired chunks through `encodeRegionSnapshot` / `decodeFarSummary`, far bases in a partial snapshot refused, the
  client's build from the received far bases without the v1 code equal to the host's) instead of a full host + client
  far-content run; `.ReadersUseStoredBase` covers `tierOnePosition`, `checkTombstone` and `tombstone`, the pool form of
  the residency (`placementInJob`), a far node and `chunk_info`; the content render sets read the same
  `generatePlacement` and are not run separately. `.OnDemandConversionForSubscribedChunk` pauses the background queue
  (`setJobsPerUpdate(0)`); `.DirectoryRoundTripAndCompaction` opens the v1 world's directory with the converting build
  (the conversion's dirty chunks written by the next commit), rewrites one chunk's record (tombstones) until its region
  file is compacted and opens the result with the build without the code; `.Index1Reads` decodes `save_dir_s25/`'s
  format-1 index (its open stays `SaveDirectory.CommittedDirectoryOpens`'). The S25 test `SaveSections.OrderErrors`
  names `BASE` in its expected sections (`test_engine_save.cpp`, 1 file more).
- S27d: file count: 63 files changed against `stage-s27c` (the plan's 51, plus `FarCache.cpp`, `FarBaseBuilder.h`,
  `FarContentSystem.h`, `FarSummary.h`, `gen/ChunkGeneration.{h,cpp}`, `gen/FarGeneration.cpp`, `ClientChunkSync.h`,
  `HostChunkSubscriptions.h`, `HostRegionSubscriptions.h`, `GenerationInfo.h`, `JoinMessages.cpp`, `Replication.cpp`,
  `SaveDirectory.cpp`, `SaveReader.{h,cpp}`, `test_engine_save.cpp`; minus `ContentCache.cpp`, `ChunkStore.cpp`,
  `WorldSaveDirectory.cpp`, `content_test_generator.h`).

- S27e: a bug of S27c fixed (`MeshPool.cpp`, 1 file more): `MeshPool::addMesh` computed the impostor layout inside the
  `SAIGA_ASSERT`'s condition, so a build without asserts (the benchmark build) never set it; every impostor file was
  stale there and the crossing refused to start. The tests run with asserts and cannot see it.
- S27e: `WorldBenchmark.{h,cpp}` are unchanged (2 files fewer): `summarize` already has p99 and max (S36), and the
  crossing samples its own frames (`FlightCrossing`: 9216 measured frames instead of `WorldBenchmark`'s fixed 600; it
  uses `summarize`, `buildInfo` and `writeResult`). `FlightRender.h` is unchanged (1 file fewer).
- S27e: a headless benchmark runs **unpaced** (`EngineApp::run` paced every headless loop to the step rate: the frame
  interval was 16.7 ms whatever the work). `parseCommandLine` refuses `--benchmark` with `--no-render` (also with
  `headlessBenchmarks`); `AppCommandLine` tests both (`tests/test_engine_app.cpp`, 1 file more).
- S27e: the crossing's camera height is 300 m above the highest ground within +-150 m along the path (sampled every
  10 m at the start; the exact ground below the camera jumped over ridges at 3.3 m per frame), and the start completes
  the player's residency before the first step (the first cold run counted one stall in the first step, before any
  chunk was resident). The far JSON has `installs`, `swaps` and `resident_bytes` instead of `install_bytes` (the far
  system counts installs, not bytes), `memory_hits` / `disk_hits` of the far system and `cache_hits` / `cache_misses`
  of the disk cache, and `drawn_impostors` / `far_instances` as `{mean, median, p95, p99, max}` over the measured frames.
  `far.cache` is `warm` when `--far-cache` names a directory with content.
- S27e: `flight_far_reaches_horizon` checks the resident instances against **+-30 % of the measured 2.05 M** at the
  circuit (nodes per level 136 / 110 / 100 / 110 / 28 / 0) instead of the budget table's 3.5 M (the table assumed 250
  instances per land chunk in every ring; flight's world has sea at its edges, lakes and meadows), plus nodes of every
  level 0..4, none of level 5 and the farthest installed set 15-31 km away. It drives the far system's complete update
  directly (`farContentForUpdate().viewUpdate(0, camera, true)`, View centres on the scenario world; scenario worlds do
  not render): 6.7 s for the cold Plain variant, the Repeat and SaveLoad variants reuse the process's content cache.
- S27e: mesh end distances not named by the plan: the rock's geometry ends at 300 m (was one LOD to 1200 m), the ruin's
  pillar and wall at 600 m (was 3000 m), the trees' last LOD at 450 m as planned (LOD 0 to 70 m, LOD 1 to 300 m: the
  prototype's). `--impostors off` draws the last geometric LOD to 30 km (no impostors; the far content stays visible:
  the comparison). `flightFarContentSettings()` equals the `FarContentSettings` defaults with D0 = `fullRadius`; it is
  set explicitly by `FlightRender` (game policy). `registerDemoMesh` takes the impostor options (`RenderAssets.{h,cpp}`).
- S27e: `--impostors` and `--far-cache` are taken out of the command line by flight's `main.cpp` (valued game options,
  as `game_world`'s `--lamps`); the far cache directory is chosen in `onDataDirectory` from the options `checkOptions`
  saw (`--far-cache`; a benchmark: a fresh temporary directory, removed after the run; `--scenarios` or a screenshot:
  memory only; otherwise `flightDefaultFarCache()`).
- S27e: the impostor assets were baked on the development GPU (RTX 5080 Laptop), not lavapipe (no test compares with
  them; they load on every device as the source hash and the layout match).
- S27e: file count: 27 files changed against `stage-s27d` (the plan's 21 + 7, plus `MeshPool.cpp` and
  `tests/test_engine_app.cpp`; minus `FlightRender.h` and `WorldBenchmark.{h,cpp}`).

## Results

(The measured generation and GPU costs, the benchmark numbers before and after each part, the crossing acceptance,
the screenshots; per part.)

**S27a** (RelWithDebInfo build, GCC 15, RTX 5080 Laptop GPU and lavapipe; 2026-11-28):

- Tests: `ctest --parallel 8` 99 / 99 passed (GPU and lavapipe); the existing goldens and the committed content hashes
  unchanged (the hash file gains the v3 entry and its far block only); Clang 19 with `SAIGA_CONTENT_UBSAN=ON`:
  `test_engine_content` and `test_engine_far_content` pass (the v3 entry and the far block reproduce). Runtimes alone on
  lavapipe: `test_engine_far_content` 1.46 s (28 tests), `test_vulkan_far_content` 0.30 s (6 tests),
  `test_engine_far_benchmark` 0.16 s (quick form), `test_engine_content` 5.6 s (6.97 s before: the shared v3 cache),
  `test_vulkan_local_lights` 1.6 s (+1 test, 29 ms).
- Generation (the test generator v3, 2 m, single thread, `test_engine_far_benchmark`): about 2.9 M band evaluations per
  second (1 m, release: 3.0-4.8 M); a chunk's full band 4-6 ms (1 300 instances of 17 408 candidates, about 5x flight's
  density); a level-2 node (16 chunks, 13 918 instances) 41-49 ms direct; its far cache file 161 KB (11.6 bytes per
  instance), encode 1.5 ms, decode 0.5 ms; a level-4 node (256 chunks, 152 k instances) 0.49 s single thread.
- `SAIGA_FAR_BENCHMARK=full` (release build without asserts; the test generator at 1 m over 128 chunks, farLevels 5,
  D0 1200 m, view 30 km, a 30.7 km path at 200 m/s, 9 216 updates, the asynchronous pool with 2 workers, no disk
  cache): update 0.053 ms mean, 1.0 ms max on the main thread; 346 node builds with 31.4 s of pool time; the far lag:
  9 015 of 9 216 frames had desired nodes not yet installed (at most 24; the coarser parents stayed: no hole); 9.8 M
  resident instances (the cap 6 M reached: the generator's density, see Deviations). The cold build rate is the main
  cost; S27e measures flight (about 5x sparser) with the disk cache and the crossing.
- `sample_vulkan_scene_benchmark` (release, RTX 5080 Laptop GPU, far flags 0), median of two runs each, before /
  after: `cull_ms` 0.0678 / 0.0678 -> 0.0699 / 0.0690 (+2-3 %), `draw_ms` 1.290 / 1.290 -> 1.328 / 1.287 (+3 % / -0.2 %),
  `scene_ms` 1.334 / 1.335 -> 1.378 / 1.332: within 5 %. `game_world --benchmark flyover|forest` need a window: not
  run (the user's runs).

**S27b** (RelWithDebInfo build, GCC 15 and Clang 19, RTX 5080 Laptop GPU; 2026-11-28):

- Tests: `ctest --parallel 8` 100 / 100 passed (the local build incl. the new `test_engine_far_net`); Clang 19
  (`build-clang`): `test_engine_world_net` (35 tests), `test_engine_far_net` (7) and `test_engine_far_content` (28)
  pass. Runtimes alone: `test_engine_far_net` 0.64 s (7 tests: `HostAndClientAgree` 0.18 s, `AgreeWithoutStreaming`
  0.11 s, `ClientCoarseTerrainShowsFarEdits` 0.34 s, mostly the two worlds' terrain views; the protocol tests below
  10 ms), `test_engine_world_net` 0.85 s (35 tests, +1), `test_engine_far_content` 1.44 s.
- Wire sizes (`PartialResendCarriesOnlyChangedChunks`): a level-3 node's full snapshot with 50 tombstoned chunks is
  more than ten times a partial resend of one chunk, which stays below 64 bytes; a summary of an unedited node is a 20-byte
  header and a 1-byte body.
- S26's tests are unchanged except the protocol version (`JoinMessages.RoundTripsAndBounds`,
  `Handshake.ProtocolVersionMismatchIsRejected`, `Handshake.MalformedRequestAndEarlyMessages`: `kProtocolVersion`
  instead of the literal 1).

**S27c** (RelWithDebInfo build, GCC 15 and Clang 19, RTX 5080 Laptop GPU and lavapipe; 2026-11-28):

- Tests: `ctest --parallel 8` 102 / 102 passed on the GPU, `ctest -R 'test_(vulkan|engine)'` 60 / 60 on lavapipe (the
  existing goldens unchanged: `test_engine_terrain_render`, `test_engine_lighting_render`, `test_vulkan_scene`,
  `test_vulkan_world`, `test_vulkan_shadows` pass on lavapipe; the world goldens' fifth LOD entry is 0); Clang 19
  (`build-clang`) builds without warnings, `test_vulkan_impostors` and `test_engine_far_render` pass. Runtimes alone on
  lavapipe: `test_vulkan_impostors` 1.6-1.7 s (14 tests; the bakes of the test meshes are shared by the process),
  `test_engine_far_render` 1.45 s (`FarGolden.Forest` 1.25 s), `test_engine_app` 7.8-8.0 s (+2 tests, 0.3 s),
  `test_vulkan_shadows` 4.7 s (4.8 s before S27c, measured on the release build: unchanged).
- The comparison (`ImpostorRender.KindsMatchMesh`, lavapipe): coverage IoU with the mesh octahedral 0.94 / 0.97 / 0.96 /
  0.96 / 0.96 and billboard 0.97 / 0.90 / 0.75 / 0.98 / 0.93 (side, 30, 60 degrees, top, oblique); the impostor caster
  in cascade 3 shadows 430 pixels against the mesh's 403 (+7 %), the shadow-atlas caster 1263 against 1266.
- The goldens: `impostor_kinds` shows the tree as the mesh, its billboard and its octahedral impostor alike (the
  octahedral one with a slight double rim at the lower crown's overhang, where the three frames' parallax steps
  disagree); `far_forest` shows about 23 000 impostors of the far nodes (22 nodes of levels 0..4) to the 2.5 km view
  distance with their cascade shadows, cloud shadows and the fade at the view distance.
- `sample_vulkan_scene_benchmark` (release, RTX 5080 Laptop GPU, no impostors), median of two runs each, before /
  after: `cull_ms` 0.0705 / 0.0691 -> 0.0682 / 0.0660 (-3 to -5 %; with a copy of the 128-byte record 0.0793 / 0.0782,
  +13 %, see Deviations), `draw_ms` 1.332 / 1.289 -> 1.342 / 1.288, `scene_ms` 1.382 / 1.334 -> 1.391 / 1.333: within
  5 %. `game_world --benchmark flyover|forest` need a window: not run (the user's runs).

**S27d** (RelWithDebInfo build, GCC 15 and Clang 19, RTX 5080 Laptop GPU and lavapipe; 2026-11-28):

- Tests: `ctest --parallel 8` 103 / 103 passed on the GPU, `ctest -R 'test_(vulkan|engine)'` 61 / 61 on lavapipe; Clang
  19 (`build-clang`, `SAIGA_WARNINGS_AS_ERRORS`) builds without warnings and `test_engine_retired_versions`,
  `test_engine_world_net`, `test_engine_far_net`, `test_engine_save`, `test_engine_save_directory`, `test_engine_net`,
  `test_engine_content` and `test_engine_far_content` pass. `save_dir_s25/`, `save_s23a.bin`, `save_s23b.bin` and
  `save_v1.bin` load and open unchanged (their tests pass); the engine schema golden is unchanged. Runtime alone:
  `test_engine_retired_versions` 0.35 s (16 tests; `LoadStoresBasesOnce` 0.13-0.2 s with the v1 world's generations,
  the rest share the per-build caches).
- Stored base size per chunk (zstd level 3): the test generator v1 at 2 m 31 KB (35 KB raw: 1 326 instances, a 128^2
  grass mask); flight v1 at 1 m 33.5 KB on average over 64 chunks of the world's centre (69.7 KB raw: 289 instances,
  a 256^2 grass mask; measured with a temporary local scenario, not committed). The grass mask dominates and compresses
  poorly (value noise), unlike the plan's estimate of 2-6 KB; a fully visited 32 km flight world of 16 384 chunks would
  store about 550 MB if all of them were retired (the plan estimated 70-230 MB), which confirms that only retired
  versions are stored.

**S27e** (GCC 15, RTX 5080 Laptop GPU; 2026-11-28):

- Hashes: `flight_content_hashes` passes with both entries (v1 unchanged, v2 new) and v2's far block (thinning hash,
  the nodes (1, 36, 35), (2, 18, 17), (3, 9, 8), (1, 32, 32), (2, 16, 16), (3, 8, 8), (4, 4, 4), the digest): 9.6 s
  for the 736 chunk generations of both entries, 0.42 s for the far nodes. `ContentLint.*` passes on the v2 generator.
- Scenarios (RelWithDebInfo build): `game_flight --scenarios` 39 / 39 (incl. the host + client variants and the new
  `flight_far_reaches_horizon`), `game_platformer` 48 / 48, `game_racing` 18 / 18, `game_world` 3 / 3.
- Tests: `ctest --parallel 8` passes (the engine tests are unaffected; `AppCommandLine` gains the headless benchmark
  checks).
- Far content at the circuit (the scenario and the app's first frame, memory cache): 478 nodes (136 / 110 / 100 / 110
  / 28 of levels 0..4), 2.05 M resident instances, 19.9 s of band evaluations (the scenario's complete update 6.7 s on
  the default pool, 2 workers and the caller; the headless `--demo` screenshot run, whose first frame completes the
  terrain and the far nodes on `FlightRender`'s 2-6 workers, took 7.5 s from start to exit with an empty memory cache).
  The budget table's 3.5 M was an overestimate (see Deviations).
- The crossing (`./game_flight --headless --benchmark crossing` in `build-bench`: Release, asserts and `-march=native`
  off; 1920 x 1080 offscreen, MSAA 4, noon, ACES; 9216 measured frames; exit code 0 in both runs):

  | | cold (fresh cache, the baseline) | warm (`--far-cache`, filled by a run before) |
  |---|---|---|
  | frame interval median / p95 / p99 / max (ms) | 10.81 / 21.43 / 29.33 / 146.1 | 10.67 / 29.74 / 36.76 / 58.7 |
  | frames over 33 ms | 62 | 231 |
  | GPU frame median / p99 (ms) | 10.73 / 26.07 | 10.51 / 36.45 |
  | `cull` median / p95 (ms) | 6.63 / 16.81 | 6.50 / 25.45 |
  | `scene.instances` (incl. impostors) median (ms) | 2.26 | 2.28 |
  | `shadow` median (ms) | 1.01 | 1.01 |
  | CPU work median / p99 (ms) | 0.36 / 1.09 | 0.31 / 0.86 |
  | streaming stalls | 0 | 0 |
  | far node builds / band ms / max pending | 2944 / 32 212 / 322 | 2948 / 0 (disk hits 2948) / 322 |
  | disk cache | 2944 files written, 67.6 MB | 2948 hits, 67.6 MB read |
  | resident instances (end) / nodes per level | 1.88 M / 128, 72, 62, 66, 40 | the same |
  | drawn impostors median / max | 0.41 M / 0.96 M | the same |
  | run time (start to result) | 109.7 s | 120.0 s |

  A second cold run into a given directory (the warm run's fill): median 10.93, p99 27.28, max 41.3 ms, 24 frames over
  33 ms. The frame interval follows the GPU frame (the CPU work is below 1.1 ms at p99, the far system's builds run on
  the pool); the spread of the long frames between the runs is the GPU's (laptop clocks; the warm run has no far builds
  at all and more long frames). The plan's acceptance of the windowed run (p99 <= 1.5x median, max <= 33 ms) does not
  hold here (reported, not gated): the **GPU culling** of the far content dominates, `cull` 6.6 ms median and 17-25 ms
  at p95 (the budget estimate was 0.5-0.8 ms), with the instance draws (2.3 ms) and the shadows (1.0 ms) far behind; the
  levers are the runtime settings (`levelRatio`, `minPixels`, the view distance; S37's tiers) and, as a follow-up, the
  count pass's same-address atomics (one `atomicAdd` per visible instance on its bucket and on `farInstances`; a
  subgroup aggregation would cut them about 32-fold). The cold run's JSON is the baseline `crossing` of the RTX 5080
  Laptop GPU in `data/tests/benchmarks.json`. The windowed run is the user's.
- **Review follow-up (the 6.6 ms culling was a bug)**: bisecting the count pass showed the cost was neither the bucket
  atomics nor the reads but the far counts: `farInstances` / `farFaded` lived in the frame's **host-visible**
  statistics buffer, so each of the ~10^6 atomics per frame crossed the bus. They are now two device-local words after
  the buckets in the counts buffer (the scan pass copies them into the statistics), and the count pass aggregates its
  atomics per subgroup (one per distinct bucket of a subgroup; subgroup ballot, vote and arithmetic are checked at
  RenderScene's construction). The cold crossing after it (the new baseline `crossing`): `cull` median 0.093 ms (p99
  0.19), GPU frame median 4.63 ms (p99 6.76), frame interval median 4.63 ms (p99 6.96), `scene.instances` 2.73 ms,
  `shadow` 1.18 ms; the far counts are unchanged (0.41 M drawn far instances at the median).
- Screenshots (headless, 1600 x 900, `--demo` after 12 s of flight, 314 m above the ground at the circuit; in the
  session's scratchpad, not committed): noon (`--time-of-day 12`), sunset (19), `--impostors billboard` and
  `--impostors off`, plus MCP views near the ground and 340 m up with the impostor debug tint. Forests, rocks and the
  ruins are visible to the horizon (the far mountains carry their forests to 15-20 km); no holes, no black or unlit
  impostors, the sunset relights the impostors with the sky; the octahedral impostors read as the LOD-0 trees. The
  heads-up's GPU time of the screenshot frame: octahedral 10.5 ms, billboard 17.1 ms (the billboards' 16-step slab
  search), off 13.2 ms. Visible: a colour step at 450 m between the prototype trees' LOD 2 (a low-poly crown without
  leaf cards, brownish) and the impostors baked from LOD 0 (the broadleaf crowns greener); the meshes are the
  prototype's (S19a; S43 / S48 replace them), the step is accepted.

## Review (one reviewer over S27a-S27e)

Fixed, each in the part that introduced it:
- S27a: the resident instance cap was advisory (only an installed count above it stopped refining; built nodes still
  installed, so a world larger than the device's instance buffer exited in `SubAllocatedBuffer::grow`). Every swap now
  stays below `effectiveCap` (a refused refinement keeps the coarser node, a refused new area stays empty, completeView
  counts refused nodes as done); `FarSelection.ResidentCapHolds`.
- S27b: a re-snap area stayed dirty only until the first try (a node without its summary lost it).
- S27c: impostors re-bake when their source hash changes after the upload (`setMaterial`, `setPalette`,
  `setFoliageTexture`, `setPrototypeSettings`; `ImpostorStatistics::rebakes`); an invalid impostor is dropped without
  asserts; `setLodDistances` keeps the last LOD below the impostor's end; `decodeImpostorFile` requires a header that
  `impostorLayout` gives; `impostorFileName` is injective (`_` doubled: the ruin files were renamed in S27e); the
  billboard frame choice straight along +-y; the frame inset follows the sampled mip (`far_forest` re-rendered).
- S27d: the host leaves far bases out beyond half the `RegionSnapshot` body limit (retired versions are not thinned: a
  coarse node of retired chunks passed 8 MB), and a retired chunk without a far base (left out, or introduced by a
  partial snapshot) is drawn empty at that level instead of a band of a version the build cannot generate; stored bases
  from saves and `ChunkSnapshot`s are checked against the slots and counters; `decodeChunkInstances` refuses counter
  wrap and disorder (stored bases, far summaries, the far cache); a client keeps received stored bases on drop, record
  change and resync (a queued placement job could find its base erased), readers ignore a base of another pin; an RBAS
  record with a stored base its index entry does not list fails the open; the far-base validation is a merge.
- S27e: the crossing gates on the measured frames' stalls. The demo showed a 6.6 ms `cull`: the count pass's far
  counts were atomics on the host-visible statistics buffer (one bus round trip each); they are device-local words
  after the buckets now, and the count pass aggregates its atomics per subgroup: `cull` 0.09 ms, GPU frame 4.6 ms.

Not changed: the far disk cache's key has no code identity (a generator change without a new version is a bug the
content hashes catch, as for the content cache); the host's region revision map grows with the chunks ever changed
(bounded by the edited chunks, like the edit store). The moving sun's shadow shimmer in the flight demo (the cascades
refit in 0.05 degree steps, about 12 per second at the demo's 10-minute day) is S36's and left to a follow-up.
