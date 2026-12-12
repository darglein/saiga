# S30: Placed pieces (simplified)

Status: S30a and S30b implemented (Results (S30a), Results (S30b)). Written 2026-12-12 on branch `stage-s30`, based on `master` at 36c5a2fd5 (S29b merged;
Jolt v5.7.0 plus the height-field fixes, double precision).

**Simplified stage (user decision, binding).** S30 implements tier 1p of §12.5 **without merging and without
performance work**:

- **No merging**: no merged far meshes per region, no `RenderScene::addGeneratedMesh` / `removeGeneratedMesh`, no far
  summary input for pieces. Pieces are drawn only as near content; far nodes show none (deferred, Q10).
- **No performance optimization**: a change rebuilds what it affects wholesale and synchronously (a placement or
  removal: the chunk's piece render set, its light list and the one compound cell of the piece; a light switch: the
  light list; a state change: nothing visible, Q7); no budgets, no incremental or asynchronous rebuilds, no shape
  filter, no 10^4-pieces-per-chunk work, no "synchronous cell rebuild within the step budget" gate, no `host_step`
  re-run. Numbers may be reported if cheap; none is a gate.
- Everything else of the §22 S30 row stays: piece types, per-chunk piece arrays with owner, state and an optional
  light, stamped pieces of prefabs, rendering, colliders, light lists, queries, live modifications (host-applied,
  replicated, in chunk snapshots, saved incl. the save directory), the build-a-wall scenario with save/load and host +
  client (CI) and a tech demo.

Sections follow the S29 plan (`docs/stages/S29_characters_proxies.plan.md`). Decision IDs use the letter **Q** (no
earlier plan uses it).

**Split (Q1).** One plan, two parts, each its own PR, opened as stacked PRs (AGENTS.md "Pull Requests"). Every commit
builds without warnings on GCC, Clang and MSVC and every PR passes CI:

- **S30a: Pieces in one world (about 40 files).** Piece types, the piece store and the World API (place, remove,
  state, light), queries, stamped pieces of prefabs and their content hash section, the blob save and the save
  directory, rendering and light lists through the render sink, colliders in the compound cells, the world API and MCP
  tools, the engine scenarios (single-world variants), the render golden, the `game_world` demo.
- **S30b: Pieces over the network (about 15 files).** `PieceModification`, the pieces of `ChunkSnapshot` (protocol 6),
  the client's queue, drop and Resync, the network schema's pieces section, the piece comparison of the host + client
  variants, the network variants of the piece scenarios, the `--coop` demo check.

S30a is complete for single player and saves. Until S30b a client never learns of piece modifications, and a piece
write bumps the chunk sequence that clients count (a client's next terrain edit or tombstone of that chunk would be a
gap). **S30a therefore refuses every piece write on a World with networking** (`SAIGA_EXIT_ERROR` "piece writes over
the network come with S30b"; stamped pieces from the plan exist on every peer, since they are generated content), and
registers the piece scenarios without network variants (`localOnly`); S30b lifts the refusal and turns the variants on
(R-NET-1 holds at the end of S30). Open question 5. "A World with networking" = `transport() != nullptr` (fixed at
construction, `World.cpp:222`): a host without clients yet, every `ScenarioWorld` host + client variant and the hidden
`--coop` host. In the S30a window also: the MCP tools and `checkPlacePiece` / `checkPieceKey` answer with an error on
such a World (never `SAIGA_EXIT_ERROR`, R-MCP-1); a load of a save with `PIEC` / `RPCE` into such a World is refused
(a load error "pieces over the network come with S30b"); the game scenario `fort_is_built` is `localOnly`;
`game_world --coop --fort` is a command-line error. All of these are lifted in S30b.

## Goal

Tier 1p (§6, §12.5): player-built and prefab-authored pieces (walls, floors, torches) that are not entities.

- A game registers piece types (`WorldSetup::pieceTypes`): a name, a mesh, a box, an optional collider, an optional
  light and a small `visit`-able state struct.
- The host places, removes and changes pieces (`World::placePiece`, `removePiece`, `setPieceState`, `setPieceLight`);
  each is a chunk modification that bumps the chunk's modification sequence (S22's), is saved (blob and save
  directory), replicated live and contained in the chunk snapshot of a joining or subscribing client.
- Prefabs carry stamped pieces (`"pieces"`): base content from the plan on every peer, hashed (R-CONTENT-1); their
  removals and state changes are modifications.
- Pieces are drawn (one instance set and one light list per chunk near the content centres), collide (members of the
  chunk's compound cells) and are found by queries (`piecesInBox`, `pieceNeighbours`, `RayHit::piece`).
- The build-a-wall scenario passes in every variant; `game_world --fort` shows a small fort with torches.

## Depends on

S27 (far content: only to stay out of its way; content render centres), S28a (compound cells, residency part
colliders, `collisionHash`), S22 (the per-chunk sequence, the host state list), S23a/S23b (prefabs, the plan, chunk
records, tombstones as the template of a host modification), S25 (save directory), S26 (chunk snapshots and the
client's queue), S36b (`RenderScene::addLights`).

## Rules that apply

- R-MECH-1: structural stability, who may build or remove what, damage and decay, what a torch's light does at day are
  game policy; the engine gives the data, the writes and the queries. Ownership (`ownerCharacter`) is stored, not
  enforced.
- R-STATE-1 / R-STATE-2: pieces are World state (the piece store), not members; a piece is named by `PieceKey` (stable
  across saves), never by pointer.
- R-MATH-1: positions and rotations are double in the store; float only in the render data relative to the chunk.
- R-CONTENT-1: stamped pieces are integer (1/256 m, height units, 65536-step yaw) and hashed; placed pieces are
  simulation state (double) and need no content hash (they travel as exact bits, so host and clients build the same
  colliders).
- R-DET-1: piece keys, query results and rebuild order are deterministic (`ChunkId` then key order); no unordered
  containers.
- R-NET-1 / R-NET-2: every write is host-only (a client call stops in every build); every piece scenario runs host +
  client (from S30b).
- R-REG-1 / R-REG-2: piece types in an explicit list with IDs from the game's enum; names only at the data, save,
  network and MCP boundaries.
- R-SAVE-1: piece state structs carry `name` and `version` and take `MigrationList` entries like nested structs.
- R-SYS-2: writes during a step are commands applied at the requesting phase's flush (as `World::tombstone`).
- R-MCP-1: the new tools have generic names, describe reads and writes, and have `handleMessage` tests.
- R-TEST-1: engine scenarios with test-only systems, unit tests, a headless Vulkan golden (pieces change the image).
- R-TEST-2: net and physics change; the existing benchmarks are run and reported (no new gate, Q2).
- R-DOC-2: the design doc is amended (S30 marked simplified, the dropped parts deferred).

## Current state (grep of `src/`, `tests/`, `samples/` at 36c5a2fd5)

- No piece code exists: `PieceTypeList`, `PieceKey`, `placePiece`, `WorldSetup::pieceTypes` are absent (the doc's
  §7.9 marks `pieceTypes` [planned: S30]).
- Stubs that name S30: `content/Prefab.h:25` and `Prefab.cpp:147` (`"pieces"` is an error "placed pieces in prefabs
  come with S30"; tested in `tests/test_engine_content.cpp:753` and `:1685`), `vulkan/scene/RenderSceneTypes.h:160`
  (S30's generated meshes take IDs from the top) and `:491` (`LightListHandle`), `vulkan/scene/RenderScene.h:474-476`
  (`addLights(chunk, vector<LightData>)` / `removeLights`, exists, S36b), `vulkan/scene/LocalLights.h:24`,
  `components/LightSource.h:28`, `app/LightingTab.cpp:2149`, `app/LightingTools.cpp:1664`,
  `tests/test_vulkan_local_lights.cpp:302` and `tests/test_engine_lighting_render.cpp:384` (the bulk path is tested on
  the scene).
- `RenderSink` (`sync/RenderSink.h`) has `addLight` / `setLight` / `removeLight` (entity lights) but **no bulk path**;
  `VulkanRenderSink` and `RecordingRenderSink` neither.
- Chunk records (`content/ChunkRecords.h`): placement version + tombstones; `World::tombstone`
  (`world/World.cpp:1113`): `checkTombstone` at the call (fatal), `recordOrRun` with `applyTombstone`
  (`content/Tombstones.cpp:165`: reserve then commit, `TerrainEditStore::bumpSequence`, `Replication::appendTombstone`,
  `onRecordChanged`); enclosed spaces refused (`Tombstones.cpp:146`: their `TerrainEditStore` holds nothing, a
  snapshot with `sequence > 0` in an enclosed space is rejected, `ClientChunkSync.cpp:355`).
- Engine-reserved instance key slots: generator slots are at most 200, 200-255 are engine keys
  (`GeneratorList.cpp:72`); slot 255 = prefab static parts in the content render sets (§10.1). Render key: `slot << 24
  | counter` (`StaticInstance::key`).
- `World::onRecordChanged` (`World.cpp:1171`) fans out to the chunk store's dirty mark, content render sets, far
  content, region revisions, the terrain's grass masks and `PhysicsWorld::recordChanged`.
- Content render sets (`content/ContentRenderSystem.h`): one set per chunk at `RegionId{space, 0, x, z}`; centres
  `None` / `View` / `Players`, `fullRadius` and `fullRadius + 256 m` removal; in a far-content space the View mode
  builds none. `RecordingRenderSink::instanceSetAt` asserts at most one live set per region.
- Compound cells (`physics/ColliderCells.cpp`, `physics/internal/ColliderCells.h`): `prepareCells` copies
  `CellInputs` on the main thread (slots, tombstones, statics), `buildCells` bins members by cell (8 x 8 per chunk),
  `rebuildCells(chunk, c, only)`, `recordChanged` diffs tombstones; `spaceHasCells` is true only for spaces whose
  slots or prefab statics have a collision asset (`refreshSpaceFlags`); a pending residency build carries a
  `recordChanged` flag. `RayHit` (`physics/PhysicsTypes.h:64`) names entity, kind, point, normal, distance, chunk.
- Content hash (`content/gen/SectionHash.cpp`): five sections and `hashTotal` (`saiga.content.total.v1`).
  **`StoredBaseCodec.cpp:103-147` stores the section hashes and the total of a stored base and checks
  `hashTotal(...) == total` on decode**: the committed goldens `save_s27d.bin` and `save_dir_s27d/` and every user
  save with stored bases pin the total's formula. `prefabContentHash` (`Prefab.cpp:~410-442`) enters the plan hash,
  which `GENR` pins.
- Network: `kProtocolVersion` 5 (`net/JoinMessages.h:52`); `ChunkSnapshot` flags bits 0-3 (`net/ChunkMessages.h`);
  host state list kinds `TerrainModification`, `TombstoneModification` (`net/Replication.h:180`); `ClientChunkSync`
  queues `Queued {tombstone, sequence, part, entry}`; `ScenarioWorld::compareChunks` (`tools/ScenarioWorld.cpp:563`)
  compares sequences, records and deltas. `WireFormat.h` has no f64 helper.
- Saves: `kSaveSections` (`save/SaveFormat.h:93`: HEAD, SCHM, SPCE?, GENR?, TERR?, CREC?, BASE?, EGRP?, ENTS, ...),
  records RTER / RREC / RBAS / RGRP / RSPC, `kChunkIndexFormat` 2 (`save/SaveDirectoryFormat.h`), `IndexSummary::
  needsRecord` (`save/ChunkRecordCodec.h`). `SchemaTable::fromWorld` lists components, events and their nested structs.
- `SystemResource` has 7 of 8 bits in use (`world/SystemAccess.h:22`).
- The LightSource -> `LightData` conversion is inline in `ExtractSystem.cpp:~885`.
- Games: `game_world` (`samples/games/world/main.cpp`: terraform mode, walk mode, `--lamps`, game scenarios, MCP) on
  the prototype `HookGenerator` (open world); the platformer's outdoor space is the flat default template (open world),
  its cellar enclosed.
- Test generator (`tests/content_test_generator.h`): `TestTerrainGenerator(maxVersion)` with sites `test_ruin`,
  `test_shrine`; committed entries v1-v3 in `data/tests/engine/content_hashes.json`.

## Interfaces used (existing names)

`World::recordOrRun`, `checkNotParallel`, `exclusiveOnly`, `isHost`, `spaceTemplate`, `generation()`,
`terrainEditsForUpdate()`, `TerrainEditStore::{sequence, entry, makeEntry, insertEntry, bumpSequence}`,
`Replication::{reserveHostState, hostStateList, clearReplicatedChunkState}`, `HostChunkSubscriptions` (snapshot
encoding, the index criterion "sequence > 0"), `ClientChunkSync::{onSnapshot, drop, drainQueue, enqueue, reset,
spaceIndexed}`, `GenerationPipeline::{staticList, validateEntities, sitesByChunk}`, `parsePrefab`,
`prefabContentHash`, `hashStatics`, `checkContentHashes`, `ContentConvert::{contentPosition, contentRotation}`,
`ContentRenderSystem::{playersPass, viewUpdate, chunksAround, fullRadius}`, `RenderScene::{addLights, removeLights,
addInstanceSet, removeInstanceSet}`, `World::{findMesh, registerMesh}`, `CollisionAssetList::{find, index}`,
`collisionHash`, `PhysicsWorld::Impl::{prepareCells, buildCells, rebuildCells, addCells, removeCells,
recordChanged, spaceHasCells}`, `ChunkStore::markDirty`, `SchemaTable::fromWorld`, `compareTypes`, the generic decode
and migration path of nested structs (`save/GenericDecode`), `VisitBinary.h`, `VisitJson.h`, `WorldApi`,
`registerWorldTools`, `ScenarioWorld::{compareChunks, call}`, `runScenarios`, `RecordingRenderSink`,
`ContentTest::contentTestSetup`.

## Decisions

- **Q1 Two parts** (above). One PR would hold the data model, saves, rendering, physics, the wire and a demo (about 55
  files). S30a is testable alone (every single-world variant); S30b changes only the wire and the client.

- **Q2 The simplification.** Correctness and determinism rules apply in full; cost does not. A change rebuilds
  wholesale what it affects, and nothing else (no needless side effects such as waking bodies or replacing collider
  bodies for a state change): `World::onPiecesChanged(chunk, PieceChange kind, position)` (one signature everywhere)
  with `Placed` / `Removed` (the chunk's piece render set and light list, the one compound cell of the piece's
  position), `Light` (the light list), `State` (only the save dirty mark and, S30b, the wire; state is game data and
  is not drawn) and `Replaced` (the bulk paths: a client snapshot, a drop, a Resync, a load: the set, the light list
  and every cell of the chunk; `position` unused). Synchronous at the flush (or at
  once between steps), no limit per step. `PieceStats` counts changes and rebuilds; no timing is measured. Rejected for
  S30: per-region merged far meshes, budgeted queues, partial set updates (`updateInstances` ranges), a shape filter.
  Deferred (Out of scope).

- **Q3 The piece store is new World state next to the chunk records.** `pieces/PieceStore` (owned by the World,
  `World::pieces()` / `piecesForUpdate()`): per chunk with piece modifications in `ChunkId` order

  ```cpp
  struct PlacedPiece   { uint32_t counter; PieceTypeId type; Vec3 position; Quat rotation; uint64_t owner;
                         bool lightOn = true; std::vector<uint8_t> state; };        // state: binary visit form
  struct PieceOverride { uint32_t counter; bool lightOn = true; std::vector<uint8_t> state; };   // stamped pieces
  struct ChunkPieces   { uint32_t nextCounter = 0;                                   // placed keys, never reused
                         std::vector<PlacedPiece> placed;                            // by counter
                         std::vector<uint32_t> removedStamped;                       // sorted, unique
                         std::vector<PieceOverride> overrides; };                    // by counter, not removed
  ```

  A chunk has an entry iff any field differs from the default; never evicted (S25 G2: modification state stays in
  memory). Rejected: extending `ChunkRecord` (its tombstones are tier-1 keys checked against the generator's slots, the
  far summary and `keptCount(v, slot, L)` would see piece keys; its placement version means nothing for plan-only
  stamped pieces), pieces as entities (the tier exists because pieces do not fit the entity tier, §20).
  - **Chunk of a placed piece** = the chunk containing its position at placement (`floor(x / 256)`,
    `floor(z / 256)`), fixed for the piece's life (a piece is never moved; game "move" = remove + place).
  - **Sequence**: every applied piece modification bumps S22's per-chunk sequence (`bumpSequence`, as a tombstone; a
    pieces-only chunk gets S22's entry without deltas, saved by `TERR`, sent in `ChunkSnapshot`), so the client's
    per-chunk ordering of terrain parts, tombstones and piece entries is one sequence (§13.2).
  - Caps: at most `kMaxChunkPieces` = 4096 placed pieces per chunk (keeps a full chunk's snapshot within the existing
    8 MB body limit, `ChunkMessages.h:43`: 4096 x (256 + 96) bytes is about 1.4 MB); counters below 2^24 (key packing,
    so 2^24 lifetime placements per chunk since counters are never reused); an exhausted sequence refuses (as S22).
    Both caps count the step's reservations (`placed.size() + reserved`, `nextCounter + reserved`). These are
    reachable game states, not programming errors: **a placement beyond a cap is refused, not fatal** —
    `placePiece` returns an invalid `PieceKey` (`valid()` false), logs once per chunk and counts
    `PieceStats::refused`; `checkPlacePiece` tells a game beforehand. Programming errors (a client
    call, a bad type, a non-finite pose, a key of a wrong slot) stay fatal at the call (as `checkTombstone`).

- **Q4 Keys.** `PieceKey {ChunkId chunk; InstanceKey key}` (§12.5). Engine slots: **253 placed**, **254 stamped**
  (255 stays the static parts). Placed: the call hands out `counter = nextCounter + reserved(chunk)`, where
  `reserved` is a step-scoped reservation count per chunk (so `placePiece` returns the key at once also during a step,
  and two placements of one phase get distinct keys). **`nextCounter` changes only in the apply**: `nextCounter =
  max(nextCounter, counter + 1)`. The reservations are cleared at the end of every `World::flushCommands`
  (`World.cpp:1774`; it runs per phase, per received message and in `stepNetworkOnly`, so every reserved key has been
  applied or refused by then) and in `abortStep` (`World.cpp:1736`); between steps a placement applies at once and
  reserves nothing. A placement refused at the apply (an exhausted sequence) or lost with an aborted step therefore
  leaves no trace in saved or hashed state (no host/client or save/directory divergence). **Key reuse**: the counter of
  such a placement is handed out again by the next placement in that chunk; a game must not keep a key from a refused
  placement or an aborted phase (documented at `placePiece`). Clients apply the same max rule on every place
  entry and take `nextCounter` from the snapshot; `compareChunks` compares it (S30b). Stamped: `counter` = the index
  in the chunk's stamped piece list (plan order: sites in `sitesByChunk` order, then the prefab's piece order, exactly
  as `staticList`), stable for the pinned plan. The render key is `slot << 24 | counter` as for tier 1.

- **Q5 Piece types.** `pieces/PieceTypeList` (registration list, R-REG-1), `WorldSetup::pieceTypes`:

  ```cpp
  struct PieceTypeInfo
  {
      Vec3 halfExtents = Vec3::Zero();      // the piece's box (queries); each > 0
      Vec3 boxOffset   = Vec3::Zero();      // the box centre in the piece frame
      std::string collider;                 // a collision asset name; empty: no collider
      std::optional<LightSource> light;     // in the piece frame (offset, rotation); `on` is the default of lightOn
  };
  template <class State> void PieceTypeList::add(PieceTypeId id, const char* name, const char* mesh,
                                                 const PieceTypeInfo& info);
  void PieceTypeList::add(PieceTypeId id, const char* name, const char* mesh, const PieceTypeInfo& info);  // no state
  ```

  `PieceTypeId` = `uint16_t` from the game's enum. Checked in the World constructor (`SAIGA_EXIT_ERROR`, every build,
  after `collisionAssets`, before phase B): unique IDs and names (1..256 bytes), a non-empty mesh name, finite box with
  `|boxOffset| + |halfExtents| <= kMaxPieceRadius` (16 m: a piece reaches at most 16 m beyond its chunk; when any
  type has a collider, the constructor also checks `kMaxPieceRadius <= PhysicsConfig::requiredMargin` (default 32 m,
  configurable down to 0, `PhysicsConfig.h:43`), so a body near a border has the neighbour's cells), the collider asset
  exists, the light passes `LightSource::invalidReason()`, the state rules (Q6). The mesh is resolved by name through
  the World's mesh table when a set is built; an unknown mesh is logged once per type and drawn at scale 0 (as tier
  1). Several types may share one state struct. Rejected: a collider by "asset of the same name as the mesh" (the
  generated-content convention): explicit is clearer for authored pieces and costs nothing.

- **Q6 State: bytes in the store, values in the API.** A piece's state is the binary visit form (`VisitBinary.h`) of
  its type's state struct, so equality, hashing, saving and the wire need no type knowledge. The state struct has
  `name`, `version`, `visit` (like a nested struct) and only fixed-size fields (scalars, enums, math types, nested
  fixed structs; no strings or vectors: checked at registration from its schema field types), at most
  `kMaxPieceStateBytes` = 256 bytes. The API is by value (**deviation from §12.5's `State& pieceState`**):

  ```cpp
  template <class State> State World::pieceState(PieceKey key) const;        // the stored or default state
  template <class State> void World::setPieceState(PieceKey key, const State& state);   // host; a modification
  ```

  A reference that "marks the piece changed" has no defined moment for the sequence bump, the send-list entry and the
  save dirty mark, and would be written outside the command model during a step. A type mismatch (the piece's type
  registered another state struct; checked by a per-struct tag) stops the program in every build.

  **State bytes from outside are decoded, not only measured.** The binary visit form rejects bool bytes other than 0/1
  and enum values without a name (`VisitBinary.h`). Every path that receives state bytes (the wire entry, the snapshot,
  `PIEC`, `RPCE`) decodes them with the type's reader (`StateInfo::decode`) into a scratch value and stores the bytes
  only if that succeeds and consumes all of them; otherwise the message is rejected / the load fails naming the chunk.

- **Q7 Writes are host commands, validated at the call.**

  ```cpp
  PieceKey World::placePiece(SpaceId space, PieceTypeId type, const Vec3& position, const Quat& rotation,
                             uint64_t ownerCharacter);                      // §12.5 signature kept
  void World::removePiece(PieceKey key);
  template <class State> void World::setPieceState(PieceKey key, const State& state);
  void World::setPieceLight(PieceKey key, bool on);
  bool World::checkPlacePiece(...) const; bool checkPieceKey(PieceKey, std::string* error) const;   // world API
  ```

  At the call, every build (`SAIGA_EXIT_ERROR`, as `World::tombstone`): host role, `exclusiveOnly`, not in
  `parallelEach`, the space exists and is an open world (Q18), the type is registered, the position finite and inside
  the space's chunk range, the rotation finite with norm in [0.5, 2] (normalized at the call; the stored value is the
  normalized one), S30a: no networking (Q1); for a key: the slot 253 or 254, the chunk in range, a stamped counter
  below the chunk's stamped list size. The caps (Q3) refuse without stopping. Between steps the write applies at once;
  during a step it is a command
  (`recordOrRun`) applied at the requesting phase's flush. **Existence is checked at the apply** (the piece may be
  placed or removed by an earlier command of the same phase): `removePiece` of a missing or removed piece changes
  nothing (idempotent, as a tombstone: no sequence, message or notification); `setPieceState` / `setPieceLight` of a
  missing piece changes nothing and counts `PieceStats::missing` (logged once per world). A write that does not
  change the stored value changes nothing either. Apply: every check (existence, the exhausted sequence) before any
  mutation, then store, `nextCounter` max rule (Q4), `bumpSequence`, the host state list entry,
  `World::onPiecesChanged(chunk, kind, position)` (Q2). A piece write touches one chunk, so no reserve / commit split
  is needed (unlike a multi-chunk terrain edit).

- **Q8 Poses.** Placed pieces: double `Vec3` and `Quat` as given (normalized). Stamped pieces: integer from the plan,
  converted exactly by `contentPosition` / `contentRotation` (yaw only). **Terrain edits never move or remove pieces**
  (placed or stamped); a game that wants that queries `piecesInBox` over `TerrainEditedEvent`'s box (policy). Pieces
  therefore float above (or sink into) terraformed ground. The design's "S30 adds pieces" to the affected list of an
  edit is replaced by this rule (Open question 7).

- **Q9 Stamped pieces and the content hash: additive, no regeneration** (**deviation from §12.1's "regenerates the
  committed content hashes once"**).
  - Prefab format 1 gains `"pieces": [{"type": name, "position": [x, y, z], "yaw_deg": int}]` (positions exact in
    1/256 m and 1/1024 m, inside the footprint, as `static_geometry`). `PrefabPiece {type, x, z, y, yaw}`.
    `prefabContentHash` appends `u32 count` and the pieces **only when the prefab has pieces**: the plan hashes of
    every existing prefab, the `GENR` pins of committed saves and both committed hash files stay valid.
  - Phase A: `GenerationPipeline::stampedPieceList(ChunkId)` (plan only, cached like `staticList`): `StampedPiece
    {siteIndex, siteKey, piece, type name, int64 x, z (1/256 m, space), int32 y (baseHeight + prefab y), uint16 yaw}`
    in `ChunkContent.h` (linted: integer only). Phase B (`validateEntities`): every piece type name is registered
    (fatal in the constructor, a load error in a load).
  - Hash: a sixth section `pieces` (`saiga.content.pieces.v1`: u32 count; per piece u32 site key, u32 piece index,
    string type, i64 x, z, i32 y, u32 yaw) that is **not part of `hashTotal`**: `StoredBaseCodec` stores and checks
    the total of a stored base (S27d), so changing `saiga.content.total.v1` would break `save_s27d.bin`,
    `save_dir_s27d/` and every user save with stored bases. The committed file lists `"pieces"` per chunk **only for
    chunks with stamped pieces**; the comparison is symmetric (a missing or an extra key is a mismatch), so existing
    entries need no rewrite.
  - Coverage: `TestTerrainGenerator` **version 4** adds one site of a new test prefab `test_piece_wall` (pieces, one
    static part with a collision asset) on space 0 (versions 1-3 unchanged); `content_hashes.json` gains a v4 entry
    (a new version is a new entry, AGENTS.md "Content hashes"), whose listed chunks include the site's chunk.
    Flight's file is unchanged (its prefab has no pieces). Cost: the v4 entry adds one plan and its listed chunks to
    `ContentHash.CommittedHashesReproduce` (`test_engine_content`, a 6 s binary); the entry lists few chunks (the
    site's chunk and a 1 x 1 digest block) and the time is measured before and after; if the binary grows by more than
    0.1 s, the v4 chunks share the test's `hashCheckCache()` with the other v4 tests.
  - Rejected: regenerating every entry with a new total (`total.v2`): breaks the S27d goldens and user saves for no
    gain, since the per-chunk total is a determinism check and the pieces section is checked alongside it.

- **Q10 Rendering: one piece set per chunk, near only.** `pieces/PieceRenderSystem` (owned by the World): per chunk
  that has pieces (placed or stamped, not removed; Q17) one static instance set at
  `RegionId{space, 0, x, z}` (a second set in the region besides the content set; Risk 1) with the stamped pieces in
  counter order, then the placed ones: chunk-relative float position, the float rotation, scale 1, the type's mesh
  (unknown: scale 0), key `slot << 24 | counter`, flags 0 (never far-managed). Which chunks: the same centres as the
  content render sets (`ContentRenderSettings::centres`: View = the camera's space within `fullRadius`, Players =
  every `Player`'s within `fullRadius`; a set goes beyond `fullRadius + 256 m`); driven from the World's two call
  sites of the content render system (`World.cpp:142`, the view update, and the phase-8 players pass), **not** from
  inside `ContentRenderSystem::playersPass` / `viewUpdate` (their early returns on centres and far-content spaces,
  `ContentRenderSystem.cpp:319`, `:339`, would skip pieces), so far-content spaces and spaces without tier-1 content
  get piece sets too. A `Placed` / `Removed` change of a chunk with a live set rebuilds it at once
  (`removeInstanceSet` + `addInstanceSet`, also inside `stepNetworkOnly`); a sink change, `None`,
  `replaceGeneration`, a load and a Resync drop all sets. Synchronous (the store is in memory): no pool, no readiness
  term. Far nodes draw no pieces (deferred; pieces pop at `fullRadius`).

- **Q11 Lights: one list per chunk, with the set.** `RenderSink` gains the bulk path of S36b
  (`addLights(ChunkId, std::vector<LightData>) -> LightListHandle`, `removeLights(LightListHandle)`;
  `VulkanRenderSink` forwards to `RenderScene::addLights`, `RecordingRenderSink` keeps the live lists). The chunk's
  list holds, per piece with a type light and `lightOn`, the type's `LightSource` placed at `position + rotation *
  offset` with direction `rotation * light.rotation * -z`, chunk relative; the flicker seed from `(chunk, key)` (the
  same on every peer and after a load). The conversion shares one helper with the extract (`lightData(const
  LightSource&, pose)`, factored out of `ExtractSystem.cpp`). The list is rebuilt with the set; a chunk without lit
  pieces has none. Rejected: an entity per torch (the reason the bulk path exists).

- **Q12 Colliders: pieces are members of the chunk's compound cells** (§11 "Piece edits (S30) reuse the cells").
  - `CellInputs` gains `pieces` (shape, chunk-relative double position, double rotation, key), copied on the main
    thread by `prepareCells` from the chunk's pieces (Q17) with a collider; `buildCells` bins each by the cell of its
    position (clamped into the chunk) after tier 1 and the statics. The members' order is fixed (tier 1, statics,
    stamped, placed by counter); each cell keeps the keys of its piece members.
  - `World::onPiecesChanged(chunk, Placed | Removed)` -> `PhysicsWorld::piecesChanged(chunk, cell)`: a built chunk
    rebuilds **only the cell of the piece's position** (`rebuildCells(chunk, c, {cell})`); `Replaced` rebuilds every
    cell of the chunk (`rebuildCells(chunk, c, {})`); a `State` or `Light` change touches no collider. The cell is
    computed by one shared helper `cellOf(chunk-relative position)`, the same function `buildCells` bins with
    (`ColliderCells.cpp:86-91`; the tombstone path's integer duplicate at `:351-352` uses it too). The wake after a
    piece rebuild covers the chunk's box grown by `kMaxPieceRadius` (`rebuildCells` wakes only the chunk's own box,
    `ColliderCells.cpp:298-304`; a piece overhangs into the neighbour, and a sleeping body there resting on a removed
    slab must fall). **A pending residency build**: its job was built from the `CellInputs` copied at request time
    (`ColliderPart.cpp:167-169`), and its `recordChanged` flag only diffs placement versions and tombstones
    (`ColliderCells.cpp:312-340`, returns on an empty diff). So `PendingChunk` gains a `piecesChanged` flag
    (`PhysicsWorldImpl.h:160`); after `applyChunkBuild` such a chunk is rebuilt with `rebuildCells(chunk, c, {})`; an
    `incomplete` chunk takes `recordChanged`'s `dropChunk` + `buildChunkNow` branch. Wholesale per cell, synchronous
    (Q2).
  - `spaceHasCells` is true for every space when any piece type has a collider (`refreshSpaceFlags`). This makes flat
    and enclosed spaces of such a game build chunk colliders and gate `chunkReady` on them (stated in the §11
    amendment).
  - A streaming world with `PhysicsConfig::terrainColliders` false builds no chunk colliders (`wantsColliders`,
    `ColliderPart.cpp:73`), so its pieces do not collide: documented in §11 (a game that wants piece colliders keeps
    terrain colliders on), no new path.
  - `collisionHash` (§11, `JoinRequest` and the generation info) adds the piece types' collider names and their
    assets' integer data (in type ID order), so host and client agree.
  - `RayHit` gains `PieceKey piece` (valid for a hit on a piece member: the cell's sub-shape index mapped to the
    member's key; kind stays `Cell`), so a game can remove the piece a player aims at.
  - Rejected: a static body per piece (thousands of bodies in the broad phase for a base; the cells exist), a
    `MutableCompoundShape` (S28 measured static as faster; rebuilding a cell is cheap enough without a gate).

- **Q13 Queries.** A piece's box is its type's `halfExtents` / `boxOffset` in its pose (an oriented box, double).

  ```cpp
  std::vector<PieceKey> World::piecesInBox(SpaceId space, const Vec3& min, const Vec3& max) const;
  std::vector<PieceKey> World::pieceNeighbours(PieceKey key) const;   // touching pieces
  std::optional<PieceView> World::piece(PieceKey key) const;
  void World::forEachPiece(ChunkId chunk, const std::function<void(const PieceView&)>& fn) const;
  ```

  `piecesInBox`: the pieces whose oriented box overlaps the axis-aligned box (separating axis test, closed);
  `pieceNeighbours`: the pieces whose oriented box overlaps the piece's oriented box grown by `kPieceContactEpsilon`
  (1 cm) on every axis (15-axis SAT), the piece itself excluded. Both scan the chunks the query box grown by
  `kMaxPieceRadius` overlaps, brute force, and return keys sorted by (chunk, key). Removed stamped pieces are absent.
  Reads are const and thread safe; they are refused in declared systems (`exclusiveOnly`-style check "pieces"; a
  `SystemResource::Pieces` bit is deferred: the last free bit, and building logic is exclusive anyway). Rejected:
  AABB overlap (a yawed wall block would "touch" its diagonal neighbours), collider contacts (only where colliders are
  built, and Jolt-dependent).

- **Q14 Saves.**
  - Blob: a new optional section **`PIEC`** (version 1) after `BASE`, before `EGRP` (`kSaveSections`), only with
    piece modifications: the piece type table used (count; per type the name and the state struct name), then per
    space with pieces (SpaceId order) the chunks (ChunkId order): x, z, `nextCounter`, the placed pieces (counter,
    type index, position 3 x f64, rotation 4 x f64, owner u64, lightOn u8, state length u32 + the binary form), the
    removed stamped counters, the overrides (counter, lightOn, state). The state structs are in `SCHM`
    (`SchemaTable::fromWorld` adds every registered piece state struct as `SchemaKind::Struct`); a load maps the
    type by name and decodes the state through the schema path of nested structs (`compareTypes`: Same decodes with
    the type's reader (Q6), Compatible / Migrate go through the existing lone-struct decode
    `SaveDecoder::decode(savedType, reader, target, json, error)` (`GenericDecode.h:40`) and `MigrationList`). An unknown type name, an unknown
    stamped counter or a placed piece outside its chunk is a load error naming the chunk. Old saves have no `PIEC`.
  - Save directory: a new record section **`RPCE`** (version 1, after `RBAS`, before `RGRP`) with the chunk's pieces in
    the `PIEC` per-chunk form plus the schema table number (as `RGRP`) and the type name table; **`CIDX` format 3**
    adds the summary flag "has a piece entry" (u8 after `storedBase`; format 2 reads as 0); `needsRecord` includes
    it. A flag, not a piece count: a chunk whose placed pieces were all removed still has `nextCounter > 0` and must
    keep its `RPCE`, or a directory open would reuse its counters (`SaveDirectory.cpp:675` writes no record for a
    summary-only chunk). A `PIEC` / `RPCE` chunk of an open-world space needs a `TERR` sequence > 0 (else a load
    error). The
    world-state blob of a directory excludes `PIEC` (as `TERR`, `CREC`). `World::onPiecesChanged` marks the chunk dirty
    in the chunk store (host, not during a load).
  - `SaveDiff` (`diffSaves`) reports a `PIEC` difference as a section difference naming the first differing chunk
    (no per-piece detail).
  - Goldens: new `data/tests/engine/save_s30.bin` (a world with placed pieces, a removed stamped piece, an override)
    and `save_dir_s30/`, each in a dedicated commit, rewritten only for a new `PIEC` / `RPCE` / `CIDX` format version;
    every existing golden keeps loading unchanged.
  - Rejected: a new `CREC` version with pieces (a version bump of a section that every streaming save has, for data
    most chunks lack), pieces in entity groups (they are not entities and must not unload).

- **Q15 `World::hash()`** appends, only when the piece store is non-empty, per chunk in (space, chunk) order the
  chunk, `nextCounter`, per placed piece counter, type, the position and rotation bits, owner, lightOn and the state
  bytes, the removed counters and the overrides. Worlds without pieces hash as before (no committed hash value moves).

- **Q16 The wire (S30b).**
  - `PieceModification` (raw engine message, host -> clients, `Channel::State`, reliable, with the epoch; S22/S23b's
    pattern): epoch (u32), space (u16), entry count (u16, 1..1024); per entry chunk x, z (i32), the chunk's sequence
    after the change (u32), op (u8: 0 place, 1 remove, 2 update), slot (u8: 253 or 254), counter (u32 < 2^24); place
    (slot 253 only): type (u16), position (3 x f64 bits), rotation (4 x f64 bits), owner (u64), lightOn (u8), state
    length (u16) + bytes; update: lightOn (u8), state length + bytes. The decoder checks the structure and bounds
    (`kMaxPieceStateBytes`, op / slot combinations, no bytes left over).
  - Host state list: a third kind `PieceModification` (appended like tombstones: to the last unsent entry of the same
    kind and space below 1024 entries, else a new entry; application order kept, so one chunk's sequence order across
    kinds holds); per-peer filtering of entries by subscription (S26 D8).
  - `ChunkSnapshot` flag bit 4 `kSnapshotPieces` (after the base): the chunk's `ChunkPieces` in the `PIEC` per-chunk
    form with type IDs (the network schema fixes the table, below); the existing 8 MB body limit holds a chunk at
    the cap (Q3). A snapshot replaces the chunk's piece state. `kProtocolVersion` **6**. The host's
    `ChunkIndex` needs no change (pieces bump the sequence).
  - Client validation of a message as a whole into scratch (else `NetStats::rejected`, nothing applied): epoch, an
    open-world space, chunks in range, sequence > 0, a known type, finite pose with the position inside the entry's
    chunk, the state bytes decoded by the type's reader (Q6), a stamped counter below the chunk's stamped list size. Routing per
    entry by the chunk's state (S26 D9): `Pending` queues (`Queued` gains a piece entry, counted in the byte bound),
    `Synced` applies at `current + 1` (a gap re-requests); a `Synced` chunk's place of an existing counter, or an
    update / remove of a piece it does not have, is a desync: counted as a gap and re-requested (the host is
    authoritative; idempotent host writes never send such entries).
  - Drop (D10) and Resync (`clearReplicatedChunkState`) clear the chunk's / every chunk's piece modifications (the
    stamped pieces of the plan stay) and call `onPiecesChanged(chunk, Replaced, {})` where the effective set changed. A re-request
    (`ClientChunkSync::rerequest`) keeps the present pieces until the new snapshot replaces them.
  - Network schema: a seventh section **pieces** (`NetSchema::fromWorld`: per type ID name, mesh, box, collider name,
    light fields, the state struct's schema; `JoinReject` names the section). The collision part is in
    `collisionHash` (Q12).

- **Q17 What a peer has: as tier 1.** Stamped pieces exist on every peer from the plan (generated content), placed
  pieces once received; a client's modifications (removed stamped pieces, overrides, placed pieces) arrive with the
  chunk snapshot and the live entries. Rendering (Q10), colliders (Q12) and queries (Q13) always use the chunk's
  current effective set, as `ContentRenderSystem` draws tier 1 from the plan before the snapshot applies its
  tombstones (it never reads the chunk sync). A snapshot, a live entry, a drop and a Resync call
  `onPiecesChanged` (`Replaced` for the bulk paths) when the effective set changes. So there is no "known" gate and no notification is needed on the
  None / Pending / Synced transitions (`onIndex` making unlisted chunks Synced, `rerequest` setting a chunk back to
  Pending): a chunk without modifications has exactly its stamped pieces either way. Consequence (same as tier 1): a
  client may briefly draw and collide with a stamped piece the host has removed, until the chunk's snapshot arrives.
  Rejected: a `piecesKnown` gate (it duplicates `World::chunkSynced`, would need notifications on every transition,
  and makes pieces vanish during a re-request, dropping a character standing on a floor piece in a world without
  streaming).

- **Q18 Spaces.** Stamped pieces exist in every space with a site (also enclosed spaces: authored dungeons), drawn
  and colliding. **Modifications (place, remove, state, light) are refused in enclosed spaces** in S30, as tombstones
  (S22's store and S26's snapshot carry no sequence there); deferred (Open question 1). Pieces do not move between
  spaces; `setSubtreeSpace` / `teleportTo` concern entities only.

- **Q19 Streaming and unloading.** The store stays in memory (Q3); S25's unloading moves entities only. Colliders
  follow the residency part `PartColliders` (the request copies the pieces with the rest of `CellInputs`; a change
  while pending sets `recordChanged`); render sets follow the content centres (Q10). A host edit of a non-resident
  chunk needs nothing generated (pieces need no base; stamped lists are plan-only).

- **Q20 World API and MCP tools.** `WorldApi` ops and the engine tools (registered in `registerWorldTools`):
  `place_piece {space, type, position, rotation | yaw_deg, owner}` -> `{chunk, slot, counter, sequence}`;
  `remove_piece {space, chunk, slot, counter}` -> `{changed, sequence}`; `set_piece_state {space, chunk, slot,
  counter, state?: {fields}, light?: bool}` (the state in its visit JSON, checked against the type's struct);
  `list_pieces {space, min, max}` -> at most 200 pieces `{chunk, slot, counter, type, position, rotation, owner,
  stamped, light, state}` and a `truncated` flag. Host only for the writes (a client answers with the client error;
  S30a: a networked host answers with an error, Q1), between steps; an invalid argument or a refused placement is an
  error answer, never a stop. `chunk_info` gains `pieces {placed, stamped, removed_stamped, overrides, next_counter}`,
  `world_status` gains `pieces {chunks, placed, sets, light_lists, stats}`. `ScenarioWorld::call` reaches them.

- **Q21 Tech demo: `game_world`.** `--fort` (game flag, host world) places a small fort about 40 m in front of the
  start camera on the terrain (walls of `world/wall` blocks on the terrain height, a gate gap, `world/pillar` corners,
  `world/torch` pieces with a warm flickering point light; types with box colliders). No interactive build mode
  (it cannot be verified headless; cut by the simplification): pieces are placed and removed at run time through the
  MCP tools `place_piece` / `remove_piece` (Q20). With `--coop` the fort is placed in the host world and reaches the
  rendered client (S30b; in S30a `--coop --fort` is a command-line error). A game scenario `fort_is_built` checks the
  piece count, the light lists and a removal (`localOnly` in S30a, every variant from S30b).
  Screenshots (headless):
  `SAIGA_SCREENSHOT=/tmp/fort_noon.png ./build/samples/games/game_world --headless --fort --time-of-day 12` and
  `--time-of-day 22` (the torches). Rejected: the platformer (its scenarios pin the demo runner's goal time; a bridge
  of pieces on its route would change the recorded behaviour; porting its `LevelGeometry` to stamped pieces is the
  deferred transitional row of §18.4).

- **Q22 Tests follow the speed rules** (AGENTS.md): new binaries of about a second, small flat worlds, the content
  cache shared where nothing counts generations, no wall-clock waits.

## API (public headers; sketches become [exists] in the design doc)

```cpp
// engine/pieces/PieceTypes.h
using PieceTypeId = uint16_t;
constexpr uint32_t kPlacedPieceSlot = 253, kStampedPieceSlot = 254;   // 255: prefab static parts
constexpr size_t kMaxChunkPieces = 4096, kMaxPieceStateBytes = 256;
constexpr double kMaxPieceRadius = 16, kPieceContactEpsilon = 0.01;
struct PieceKey { ChunkId chunk; InstanceKey key; bool valid() const; /* visit, ==, < */ };   // invalid: a refused placement
struct PieceView { PieceKey key; PieceTypeId type; Vec3 position; Quat rotation; uint64_t owner; bool lightOn;
                   bool stamped; const std::vector<uint8_t>* state; };   // valid until the next piece write
struct PieceTypeInfo { Vec3 halfExtents, boxOffset; std::string collider; std::optional<LightSource> light; };

// engine/pieces/PieceTypeList.h
class PieceTypeList
{
   public:
    template <class State> void add(PieceTypeId id, const char* name, const char* mesh, const PieceTypeInfo& info);
    void add(PieceTypeId id, const char* name, const char* mesh, const PieceTypeInfo& info);
    struct Entry { PieceTypeId id; std::string name, mesh; PieceTypeInfo info; StateInfo state; };
    const Entry* find(PieceTypeId id) const; const Entry* find(const std::string& name) const;
    const std::vector<Entry>& entries() const;   // ID order
};
// StateInfo: struct name, version, default bytes, size, schema fields, a tag, JSON <-> bytes (world API)

// engine/world/World.h (additions)
PieceKey placePiece(SpaceId space, PieceTypeId type, const Vec3& position, const Quat& rotation,
                    uint64_t ownerCharacter);
void removePiece(PieceKey key);
template <class State> State pieceState(PieceKey key) const;
template <class State> void setPieceState(PieceKey key, const State& state);
void setPieceLight(PieceKey key, bool on);
std::optional<PieceView> piece(PieceKey key) const;
void forEachPiece(ChunkId chunk, const std::function<void(const PieceView&)>& fn) const;
std::vector<PieceKey> piecesInBox(SpaceId space, const Vec3& min, const Vec3& max) const;
std::vector<PieceKey> pieceNeighbours(PieceKey key) const;
const PieceTypeList& pieceTypes() const;
const PieceStore& pieces() const;            // engine-internal writers: piecesForUpdate()
enum class PieceChange { Placed, Removed, Light, State, Replaced };
void onPiecesChanged(const ChunkId& chunk, PieceChange kind, const Vec3& position);  // engine-internal (Q2)

// engine/sync/RenderSink.h (additions; VulkanRenderSink, RecordingRenderSink)
virtual LightListHandle addLights(const ChunkId& chunk, const std::vector<LightData>& lights) = 0;
virtual void removeLights(LightListHandle list) = 0;

// engine/physics/PhysicsTypes.h
struct RayHit { ...; PieceKey piece; bool hasPiece = false; };

// engine/content/Prefab.h, ChunkContent.h, GenerationPipeline.h
struct PrefabPiece { std::string type; int64_t x = 0, z = 0; int32_t y = 0; uint16_t yaw = 0; };   // Prefab::pieces
struct StampedPiece { uint32_t siteIndex, siteKey, piece; std::string type; int64_t x, z; int32_t y; uint16_t yaw; };
const std::vector<StampedPiece>& GenerationPipeline::stampedPieceList(ChunkId chunk) const;
uint64_t hashPieces(const std::vector<StampedPiece>& pieces);   // gen/SectionHash (not in hashTotal)

// engine/net/PieceMessages.h (S30b)
void encodePieceModification(uint32_t epoch, SpaceId space, const std::vector<PieceEntry>& entries,
                             std::vector<uint8_t>& out);
bool decodePieceModification(const uint8_t* data, size_t size, PieceModificationMessage& out, std::string& error);
```

## Algorithms

### Apply a placement (host, at the flush or between steps)

1. The call validated everything but existence (Q7) and the caps (refused: an invalid key), and handed out `counter =
   nextCounter + reserved(chunk)` (Q4; the reservation is step-scoped, the store is not touched).
2. Reserve: S22's entry (`makeEntry` if the chunk has none), `reserveHostState` / piece entry capacity, the chunk's
   `placed` capacity. An exhausted sequence: refused, logged, nothing changes.
3. Commit: insert the `PlacedPiece` in counter order, `nextCounter = max(nextCounter, counter + 1)`, `bumpSequence`,
   append the host state entry (S30b; S30a refuses writes on a networked World, Q1), `onPiecesChanged(chunk, Placed,
   position)`.

Remove: placed -> erase; stamped -> insert into `removedStamped` and erase its override; nothing if absent. Update:
placed -> replace lightOn and state; stamped -> set or erase the override (equal to the default: erased).
`onPiecesChanged(chunk, kind, position)`: `store->markDirty` (host, not in a load; every kind); `Placed` / `Removed`:
`PieceRenderSystem::piecesChanged` (rebuild a live set and its light list) and `PhysicsWorld::piecesChanged(chunk,
cellOf(position))`; `Light`: the light list only; `State`: nothing else.

### Piece set and light list of a chunk

For the chunk: stamped list (plan) minus `removedStamped`, with overrides; then `placed`. Per piece the
`StaticInstance` (chunk-relative float position, `setRotation`, mesh or scale 0, key) and, if lit, the `LightData`.
`removeInstanceSet` / `removeLights` of the old handles, then `addInstanceSet` (if any piece) and `addLights` (if any
light).

### Cells

`prepareCells` copies the chunk's pieces with a collider into `CellInputs::pieces`; `buildCells` bins them by
`cellOf(position)` (clamped), the member pose relative to the cell corner in float from double.
`piecesChanged(chunk, cell)`: `rebuildCells(chunk, c, {cell})` with the chunk's current pieces of that cell. A client
snapshot / drop (S30b) rebuilds the union of `ChunkColliders::pieceCells` (cells that had piece members) and the cells
of the current pieces.

### Neighbours (SAT)

For boxes A, B with centres, axes (rotation columns) and half extents (B grown by epsilon): test the 15 axes (3 + 3 +
9 cross products, skipping near-zero cross products); overlap iff no axis separates. `piecesInBox` uses the same test
with the query box as an axis-aligned oriented box.

### Client (S30b)

Snapshot with bit 4: validate (state bytes decoded, Q6), replace the chunk's `ChunkPieces` (with its `nextCounter`),
then drain the queue (S26); `onPiecesChanged(chunk, Replaced, {})` if the effective set changed. A snapshot without bit 4 clears the chunk's
modifications (the host has none). Live entry of a `Synced` chunk at `current + 1`: apply as the host does (without
the host state list; `nextCounter` by the max rule), `onPiecesChanged(chunk, kind, position)`.

## Scope

### S30a: Pieces in one world

1. `PieceTypeList`, `WorldSetup::pieceTypes`, registration checks, the state structs in `SchemaTable::fromWorld`.
2. `PieceStore`, the World writes and reads (Q3-Q8), `PieceStats`, `hash()` (Q15).
3. Queries (Q13).
4. Prefab `pieces`, `stampedPieceList`, phase B, `hashPieces`, the hash file's `pieces` key, `TestTerrainGenerator` v4
   with `test_piece_wall`, the v4 entry (Q9).
5. Blob `PIEC`, `SaveReader`, `SaveDiff`, load; the directory's `RPCE`, `CIDX` 3, dirty marks; goldens (Q14).
6. `RenderSink::addLights` / `removeLights`, `PieceRenderSystem`, the light helper (Q10, Q11).
7. Colliders in cells, `RayHit::piece`, `collisionHash` (Q12).
8. World API ops, MCP tools, `chunk_info`, `world_status` (Q20).
9. Engine scenarios (local only until S30b), the Vulkan golden, `game_world --fort` (Q21).

### S30b: Pieces over the network

10. `PieceModification` codec, the host state list kind, per-peer filtering, `WireFormat` f64 helpers.
11. `ChunkSnapshot` bit 4, protocol 6, the client's validation, queue, drop and Resync; the S30a refusal of writes on a
    networked World lifted.
12. The network schema's pieces section.
13. `ScenarioWorld::compareChunks` compares the piece state (incl. `nextCounter`); the piece scenarios' network
    variants on; `--coop` demo.

## Out of scope

Deferred by the simplification (recorded in the design doc as [deferred]):

- Merged far meshes per region (`addGeneratedMesh` / `removeGeneratedMesh`, the top-of-range mesh IDs of
  `RenderSceneTypes.h:160`), pieces in the far summary and region snapshots, the site far meshes of stamped pieces, the
  tombstoned stamped keys in region summaries. Pieces are drawn within `fullRadius` of the content centres only.
- Partial updates of piece sets (`updateInstances` ranges, growing capacities), budgeted / incremental / asynchronous
  set, light or cell rebuilds, a shape filter for removed sub-shapes, the 10^4-pieces-per-chunk measurements, the
  "synchronous cell rebuild in a full base cell within the step budget" gate, the `host_step` re-run with a
  placed-piece base, S25's save benchmark with pieces.

Not in S30 for other reasons:

- Modifications in enclosed spaces (Q18), a `Removed` policy for piece types (an unknown saved type is a load error),
  piece state in prefabs (stamped pieces start with the default state), moving a piece in place, piece contact events,
  a `PieceChangedEvent` broadcast, `SystemResource::Pieces` for declared systems, structural stability and any other
  building rule (policy), interest-based filtering beyond S26's subscriptions (S32), the platformer's level as stamped
  pieces (§18.4's transitional row stays open), the Engine tab's piece line.

## Tests

New binaries (inside `if (MODULE_ENGINE)`, `saiga_test(... "saiga_engine")`; expected times alone; flat open worlds
unless noted; a shared test header `tests/piece_test_setup.h` with the test piece types: `test/block` (half extents
0.5 m, box collider, state `BlockState {int32 health = 100; uint8 marks = 0}`), `test/slab` (2 x 0.1 x 1 m, no state),
`test/torch` (no collider, a point light)):

- `tests/test_engine_pieces.cpp` (S30a, ~0.8 s):
  `PieceTypes.RegistrationChecks` (death tests: duplicate ID / name, an empty mesh, a box beyond 16 m, an unknown
  collider asset, an invalid light, a state struct with a string, a state above 256 bytes), `PlaceRemoveBetweenSteps`
  (keys 253/0, 253/1; the sequence bumps; idempotent remove: no sequence change), `WritesDuringStepAreCommands` (a
  system places, the key is returned at once, the piece exists after the phase flush; place then remove in one phase
  leaves nothing; a remove of a missing key changes nothing), `RefusedCalls` (death tests: a client, an enclosed
  space, out of range, a NaN position, a zero quaternion, a wrong state struct type, a write on a networked World in
  S30a), `Caps` (a chunk at `kMaxChunkPieces` via a test injection: refused with an invalid key, `PieceStats::refused`,
  nothing stored), `CounterOnlyAtApply` (a placement refused at the apply (exhausted sequence, injected) and a
  placement in an aborted step leave `nextCounter`, `hash()` and the save unchanged, and the next placement gets that
  counter again; two placements in one phase get distinct keys; a placement in phase Input then one in Gameplay of the
  same step get consecutive counters (the reservation is cleared at the flush); a reservation in `stepNetworkOnly`
  does not survive into a between-step placement), `StateBytesDecoded` (a bool byte 2 and an unnamed enum value in `PIEC` / `RPCE` are load errors),
  `StateAndLight` (`setPieceState` round trip, an equal write changes nothing, `setPieceLight`),
  `StampedPieces` (the v4 site's pieces exist on a fresh world, keys 254/i in plan order, remove adds the counter,
  an override, an override equal to the default is erased), `PiecesInBox` and `Neighbours` (a 4 x 3 wall: a middle
  block has 4 neighbours, a corner 2; a block yawed by 45 degrees beside an axis-aligned one at a gap of 2 cm is not a
  neighbour, at 0.5 cm it is; a piece in the neighbouring chunk is found across the border; results sorted),
  `HashCoversPieces` (two worlds with the same writes hash equal; any field differs -> differs; a world without
  pieces hashes as before S30: the existing hash tests (`test_engine_save`, the scenarios' repeat variants) pass
  unchanged), `SaveLoadBlob` (save -> load -> save equal, `hash()`
  equal, the state decoded through a changed schema: a `BlockState` version 2 with a migration), `LoadErrors`
  (an unknown type name, a placed piece outside its chunk, a stamped counter beyond the list), `SaveDirectoryRoundTrip`
  (a `MemorySaveFileSystem`: commit, open in a fresh world, equal `hash()`; a pieces-only chunk needs its record per
  `CIDX` 3; place, remove, commit, open: `hash()` equal and the next key equal (a counter-only chunk keeps its
  `RPCE`)), `LoadIntoLiveWorld` (a blob load into a world with live piece sets and built cells: sets, light lists and
  cells are replaced, none left over), `CommittedSaves` (`save_s30.bin`, `save_dir_s30/` load; written with `SAIGA_UPDATE_GOLDEN=1`; the
  older goldens are covered by their own tests unchanged), `RenderSetsAndLights` (`RecordingRenderSink`, Players
  centres: one set per chunk with the instance count, keys and scale 0 for an unknown mesh, one light list with the
  torch's chunk-relative position; a removal rebuilds both; beyond `fullRadius + 256 m` both go; a far-content space
  gets piece sets), `Colliders` (a dynamic box falls onto a slab and rests on it; `raycast` hits a block with
  `hasPiece` and its key; after `removePiece` the ray passes and the resting box falls; only the touched cells are
  rebuilt (a placement or removal: one cell, `cellRebuilds` delta 1; `setPieceState` and `setPieceLight`: 0, no body
  woken); a removal of a slab overhanging into the neighbouring chunk wakes the sleeping box resting on it there; a
  world with `terrainColliders` false and streaming builds no piece colliders (documented); a placement while the
  chunk's collider build is pending (streaming setup, a pool job held back) is in the cells after the build applies),
  `MixedModificationsInOneChunk` (the content test setup, for the tier-1 instance to tombstone; one chunk, one step: a terrain edit, a tombstone and a piece placement in that order;
  the sequence grows by 3; save/load and, S30b, a client reproduce the order), `RpceUnderOlderSchema` (an `RPCE` written
  with `BlockState` v1 under an older schema table number, opened after a v2 migration), `CollisionHashCoversPieceTypes`, `Prefab.Pieces` parse tests (accepted, outside the
  footprint, an inexact position, an unknown key; the old "pieces is an error" expectations of
  `test_engine_content.cpp` replaced), `WorldTools` `handleMessage` tests of `place_piece`, `remove_piece`,
  `set_piece_state`, `list_pieces` (a client's error, an unknown type, a bad state field, truncation).
- `tests/test_engine_piece_scenarios.cpp` (S30a single-world variants, S30b all; ~1.2 s; `runScenarios` with plain,
  repeat with `varyThreads`, save/load with `strictContinuation` and the directory round trip; from S30b
  `HostClient`, `HostClientDelay`, `HostClientAsync`; `builds_a_wall` at most 200 steps, the others at most 100; a
  test case above 0.5 s carries its reason in its comment (AGENTS.md); the budget is measured, and if the binary
  exceeds 2 s the streaming scenario drops the repeat variant):
  - **`builds_a_wall`** (the §22 acceptance): a test-only host system (exclusive, phase Gameplay) places a 4 x 3 wall
    of `test/block` one block every 5 steps (owner: the player's `characterId`), two torches on top, then damages the
    middle bottom block (`setPieceState`, health -40 twice) and removes it at health <= 0 (the test's policy); a
    character player walks into the wall and is stopped, then walks through the gap after the removal. Checks:
    `piecesInBox` counts, the middle block's neighbours, the light lists' light count on the recording sink, the hole
    in the render set, the character's x before and after; on clients (S30b): the same counts and `compareChunks`
    equality. The character is the host's player (owned by the host in every variant, so delay 2 and the
    asynchronous variant do not move it); "stopped" and "walks through" are checked after settle steps (the character
    at rest against the wall: x below the wall face for 10 consecutive steps; after the removal: x beyond the wall
    within 100 steps), never at fixed step numbers.
  - `stamped_pieces_change` (the v4 content setup with the shared cache, a player at the `test_piece_wall` site):
    removes a stamped piece and overrides another's state; the collider of the removed one is gone (a ray passes).
  - `pieces_in_streaming_world` (`streamingTestSetup()`): a wall in a chunk the player leaves (beyond the kept
    distance) and re-enters: the colliders and the set are rebuilt with the pieces; on a client (S30b) the chunk is
    re-subscribed and its snapshot carries the pieces.
  - `enclosed_stamped_pieces` (S30b variants; a test-local setup whose enclosed authored space carries a
    `test_piece_wall` site, not in the committed hash file): the client draws and collides with the stamped pieces
    without any snapshot carrying pieces (an enclosed space has no modifications).
- `tests/test_engine_piece_net.cpp` (S30b, ~0.3 s): codec round trip and malformed inputs (truncated, a place with
  slot 254, a state above the bound, bytes left over), client validation (unknown type, position outside the chunk,
  wrong state length: rejected, nothing applied), queue behind a pending snapshot (entries at or below the snapshot's
  sequence dropped), gap -> re-request, a desync place of an existing counter -> re-request, a re-request keeps the
  present pieces until the new snapshot, unsubscribe drops the modifications (stamped pieces return), Resync clears
  them, a chunk with stamped pieces and no modifications in a streaming world and in an indexed world without
  streaming (its pieces exist and collide before and after its sync), mixed terrain / tombstone / piece entries of one
  chunk in the client queue drained in sequence order, a snapshot at the piece cap within the 8 MB body limit, the
  colliders after a drop and after a Resync (the removed stamped piece collides again, placed ones are gone),
  `JoinReject` naming the pieces section for another piece type table, protocol 6 (a protocol-5 request rejected).
- `tests/test_engine_piece_render.cpp` (S30a, ~0.5 s, `RenderSceneTest`): golden `pieces_wall` (clay, 128 x 96: a
  wall of blocks and slabs on flat ground with one removed block; `VulkanRenderSink` over the scene) and the torch
  lights in `RenderScene::localLights()` with the chunk-relative positions right after `addLights` (counts, no frame,
  no golden). Golden created on lavapipe in a dedicated commit (AGENTS.md).
- Updated: `tests/test_engine_content.cpp` (the pieces expectations; `ContentHash.CommittedHashesReproduce` covers v4;
  the lint still passes with `StampedPiece`), `tests/content_test_generator.h` (v4), `tests/test_engine_save.cpp`
  only if the section table test lists the sections.

Budgets: the four new binaries <= 1.5 s each; no existing binary slower by more than 0.1 s.

## Benchmarks (R-TEST-2, reported only)

No new benchmark and no gate (Q2). Before / after on the bench build: `test_engine_physics_benchmark` (cells) and
`test_engine_ecs_benchmark` quick forms. `game_world --benchmark` needs a window
and is not run (it does not create pieces without `--fort`).

## Done when

- S30a and S30b merged; CI green on GCC, Clang (with `SAIGA_CONTENT_UBSAN=ON`) and MSVC.
- `builds_a_wall` passes in every variant (plain, repeat, save/load incl. the directory round trip, host + client
  with delay 0 and 2 and asynchronous) in CI; `stamped_pieces_change` and `pieces_in_streaming_world` too.
- The committed content hashes reproduce on every CI compiler, including the v4 entry with its `pieces` section; the
  v1-v3 entries and flight's file are unchanged.
- The new and the existing golden saves load; `pieces_wall` matches on lavapipe.
- `game_world --fort` screenshots at 12:00 and 22:00 show the fort and the torch lights (headless); `--coop --fort`
  shows them on the client; the game scenario `fort_is_built` passes locally.
- Merged far meshes, the step-budget gate and the `host_step` re-run are recorded as deferred in the design doc.

## Verification

```shell
# CI recipe (AGENTS.md "Build (Linux)")
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DSAIGA_BUILD_SAMPLES=OFF -DSAIGA_ARCHNATIVE=OFF \
  -DSAIGA_WRITE_PROJECT_DIR_TO_HEADER=ON -DSAIGA_WARNINGS_AS_ERRORS=ON
cmake --build build --parallel -- -k 0
(cd build && VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json ctest --output-on-failure --parallel 4)
# the new binaries alone (time)
for t in test_engine_pieces test_engine_piece_scenarios test_engine_piece_net test_engine_piece_render; do
  VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json ./build/tests/$t --gtest_print_time=1; done
# content hashes (v4 entry, dedicated commit)
SAIGA_UPDATE_CONTENT_HASHES=1 ./build/tests/test_engine_content --gtest_filter='ContentHash.*'
# goldens (lavapipe, dedicated commits)
SAIGA_UPDATE_GOLDEN=1 ./build/tests/test_engine_pieces --gtest_filter='PieceSave.Committed*'
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json SAIGA_UPDATE_GOLDEN=1 ./build/tests/test_engine_piece_render \
  --gtest_filter='PieceRenderTest.PiecesWallGolden'
# Clang with samples and SAIGA_CONTENT_UBSAN=ON (games compile, the content lint and hashes under UBSan)
# games (local, headless), from a samples build:
./build/samples/games/game_world --scenarios
SAIGA_SCREENSHOT=/tmp/fort_noon.png ./build/samples/games/game_world --headless --fort --time-of-day 12
SAIGA_SCREENSHOT=/tmp/fort_night.png ./build/samples/games/game_world --headless --fort --time-of-day 22
SAIGA_SCREENSHOT=/tmp/fort_coop.png ./build/samples/games/game_world --headless --coop --fort --time-of-day 22  # S30b
./build/samples/games/game_flight --scenarios flight_content_hashes   # unchanged file
./build/samples/games/game_platformer --scenarios && ./build/samples/games/game_racing --scenarios
```

## Implementation steps

Each step builds and passes the tests that exist at that point.

S30a:

1. `pieces/PieceTypes.h`, `PieceTypeList.h/.cpp`; `WorldSetup::pieceTypes`; World constructor: registration after
   `collisionAssets`, checks; `SchemaTable::fromWorld` adds the state structs. Tests `PieceTypes.*`.
2. `pieces/PieceStore.h/.cpp`; World writes / reads (`Pieces.cpp`: checks, `recordOrRun`, apply), `onPiecesChanged`
   (store dirty mark only), `PieceStats`, `hash()`. Tests: place / remove / state / commands / refusals / hash.
3. `pieces/PieceQueries.cpp` (SAT, box, neighbours). Tests.
4. Prefab `pieces` (parse, hash only when non-empty), `PrefabPiece`, `StampedPiece`, `stampedPieceList`, phase B,
   `hashPieces`, `ContentHashFile` `pieces` key; the store's stamped side (remove / override); test prefab
   `data/tests/engine/prefabs/test_piece_wall.json`, `TestTerrainGenerator` v4. Then the v4 entry of
   `content_hashes.json` **in a dedicated commit** (reason: a new generator version).
5. Blob `PIEC` (writer, `SaveReader`, loader, `SaveDiff`). Tests.
6. Directory `RPCE`, `CIDX` 3, `IndexSummary`, `ChunkStore` dirty marks, the world-state blob without `PIEC`. Tests.
7. Golden saves `save_s30.bin`, `save_dir_s30/` **in a dedicated commit**.
8. `RenderSink::addLights` / `removeLights` (+ the two sinks), the light helper factored out of the extract,
   `pieces/PieceRenderSystem.h/.cpp` driven from the World's two content-render call sites (`World.cpp:142`, `:2050`),
   dropped at `World.cpp:300`, `setRenderSink` (`:2838`) and `setContentRenderSettings` (`:1158`). Tests
   `RenderSetsAndLights`.
9. Cells with pieces, `piecesChanged`, `spaceHasCells`, `RayHit::piece`, `collisionHash`. Tests `Colliders`.
10. `WorldApi` ops, the four tools, `chunk_info`, `world_status`. `handleMessage` tests.
11. `tests/test_engine_piece_scenarios.cpp` (local only), `tests/piece_test_setup.h`.
12. `tests/test_engine_piece_render.cpp`; the golden `pieces_wall` **in a dedicated commit** (lavapipe).
13. `game_world`: piece types and assets, `--fort`, `fort_is_built`; screenshots.
14. Design doc amendments and AGENTS.md (S30a part). PR S30a.

S30b (stacked on S30a):

15. `WireFormat` f64 helpers; `net/PieceMessages.h/.cpp`; the host state list kind; per-peer filtering; the handler
    registration. Codec tests.
16. `ChunkSnapshot` bit 4, `kProtocolVersion` 6; host encoding; `ClientChunkSync` (validation, queue, routing, drop,
    Resync); lift the S30a refusal of networked writes. Net tests.
17. `NetSchema` pieces section; the `JoinReject` text. Test.
18. `ScenarioWorld::compareChunks` piece comparison (incl. `nextCounter`); the piece scenarios' network variants on;
    `--coop --fort`.
19. Design doc and AGENTS.md (S30b part). PR S30b.

## Files

New: `src/saiga/engine/pieces/{PieceTypes.h, PieceTypeList.h, PieceTypeList.cpp, PieceStore.h, PieceStore.cpp,
Pieces.cpp, PieceQueries.cpp, PieceRenderSystem.h, PieceRenderSystem.cpp, PieceCodec.h, PieceCodec.cpp}` (PieceCodec:
the per-chunk form shared by `PIEC`, `RPCE` and the snapshot), `src/saiga/engine/net/PieceMessages.{h,cpp}` (S30b),
`tests/{test_engine_pieces.cpp, test_engine_piece_scenarios.cpp, test_engine_piece_net.cpp,
test_engine_piece_render.cpp, piece_test_setup.h}`, `data/tests/engine/prefabs/test_piece_wall.json`,
`data/tests/engine/save_s30.bin`, `data/tests/engine/save_dir_s30/`, `data/tests/golden/pieces_wall.png`.

Changed: `engine/world/{World.h, World.cpp}` (setup field, API, hash, `onPiecesChanged`), `engine/content/{Prefab.h,
Prefab.cpp, ChunkContent.h, GenerationPipeline.h, GenerationPipeline.cpp, ContentHashFile.cpp,
gen/SectionHash.h, gen/SectionHash.cpp}`, `engine/save/{SaveFormat.h, SaveReader.cpp,
WorldSave.cpp, WorldLoad.cpp, SaveDiff.cpp, SchemaTable.cpp, ChunkRecordCodec.h, ChunkRecordCodec.cpp,
SaveDirectoryFormat.h, ChunkStore.cpp, WorldSaveDirectory.cpp}`, `engine/sync/{RenderSink.h, VulkanRenderSink.h/.cpp,
RecordingRenderSink.h/.cpp, ExtractSystem.cpp}`, `engine/physics/{ColliderCells.cpp, internal/ColliderCells.h,
internal/PhysicsWorldImpl.h, PhysicsWorld.h, PhysicsQueries.cpp, PhysicsTypes.h, CollisionAssets.cpp}`,
`engine/api/{WorldApi.h, WorldApi.cpp}`, `engine/tools/WorldTools.cpp`, `engine/tools/ScenarioWorld.cpp` (S30b),
`engine/net/{Replication.h, Replication.cpp, ChunkMessages.h, ChunkMessages.cpp, ClientChunkSync.h,
ClientChunkSync.cpp, HostChunkSubscriptions.cpp, JoinMessages.h, NetSchema.h, NetSchema.cpp, WireFormat.h,
EngineMessages.cpp}` (S30b), `vulkan/scene/RenderSceneTypes.h` (the S30 comment), `tests/{CMakeLists.txt,
test_engine_content.cpp, content_test_generator.h}`, `data/tests/engine/content_hashes.json`,
`samples/games/world/{main.cpp, Fort.h, Fort.cpp}` (Fort: the types, assets, `--fort`, the scenario),
`docs/engine_design.md`, `AGENTS.md`.

## Risks

1. **Two sets per region.** The piece set shares `RegionId{space, 0, x, z}` with the content set;
   `RecordingRenderSink::instanceSetAt` asserts one live set per region. Piece tests use handles
   (`PieceRenderSystem::setOf`); an existing test that calls `instanceSetAt` on a chunk with pieces would assert (none
   today: no existing test has pieces). RenderScene itself keys sets by handle (checked at implementation).
2. **The state through the schema path.** `SaveDecoder::decode(savedType, reader, target, json, error)`
   (`GenericDecode.h:40`) already decodes a lone struct with its migrations; the risk is only the bookkeeping of the
   per-type saved struct (the `PIEC` type table names the state struct).
3. **Test generator v4.** Tests that build `contentTestSetup()` with the newest version would see the new site;
   grep the uses and pin the version where counts are asserted.
4. **Cells across chunk borders.** A piece reaches up to 16 m into the neighbour. The S28 hold applies to the body's
   own chunk: a body in a built chunk within 16 m of an unbuilt streaming neighbour can miss that neighbour's
   overhanging piece until the neighbour is built (tier 1 and statics have the same limit; accepted). Without
   streaming every chunk's cells exist.
5. **Rebuild cost** is unbounded per step (Q2): a scripted mass placement in one step rebuilds once per change. Fine
   for the demo and the tests; a build-heavy game needs the deferred batching.
6. **`hash()` of doubles**: positions are hashed as bits; the host stores them as given (normalized rotation) and
   they travel as bits, so every peer and a load hold the same bits (no `-0.0` normalization needed).

## Open questions for the user

1. **Enclosed spaces**: modifications (place, remove, state) refused in enclosed spaces in S30, as tombstones are
   (stamped pieces still exist there)? Enabling them needs sequences for enclosed spaces in S22's store, `TERR` and
   S26's snapshot. *Recommendation: refuse in S30, defer.*
2. **Content hash rule**: the design says S30 regenerates the committed hashes once. The plan instead adds a
   `pieces` section outside the chunk total plus a v4 entry, because the total is pinned by stored bases in saves
   (S27d goldens and user saves would stop loading). *Recommendation: the additive form (Q9).*
3. **The demo**: `game_world --fort` (a fort with torches placed at start; changes at run time over the MCP tools; no
   interactive build mode, no character interaction with the pieces in the demo; the scenarios cover colliders)
   instead of changing the platformer. *Recommendation: `game_world`.*
4. **State API by value** (`pieceState` returns a copy, `setPieceState` writes) instead of §12.5's `State&`.
   *Recommendation: by value (Q6).*
5. **The split**: S30a (pieces in one world) and S30b (the network) as two stacked PRs, with piece writes refused on a
   networked World until S30b (Q1), or one PR of about 55 files. *Recommendation: two PRs with the refusal* (smaller
   reviews; `master` is never inconsistent).
6. **The S30a window** (only if 5 is "two PRs"): between the two PRs a networked World (a host with a transport, incl.
   `--coop`) refuses piece writes, the piece MCP tools answer with an error, and a save with pieces does not load
   into it (Q1). *Recommendation: as planned* (the alternative, allowing it, leaves clients silently without the
   pieces until S30b).
7. **Terraforming under pieces**: terrain edits neither move nor remove pieces, so pieces can float or sink after an
   edit; a game handles it over `piecesInBox` (Q8). *Recommendation: as planned (policy, no engine rule).*
8. **Stamped pieces beyond `fullRadius`**: drawn only near (no merging), while a prefab's static parts appear in far
   nodes (`FarContentSystem.cpp:516`): a site's walls built of pieces pop in at `fullRadius`. *Recommendation: accept
   for the simplified stage (the deferred far meshes fix it).*

## User decisions (2026-12-12)

All eight recommendations accepted: modifications refused in enclosed spaces (deferred); the additive content hash
(Q9); the `game_world --fort` demo; the state API by value; two stacked PRs (S30a, S30b) with the S30a window of Q1;
terrain edits do not move pieces; stamped pieces drawn near only.

## Design-doc amendments (R-DOC-2, with the implementation)

- §22 row S30: "Placed pieces (simplified)": remove "merged far meshes per region and summary input" and the two
  local gates; done when: the build-a-wall scenario incl. save/load and host + client (CI). Add a deferred row or note
  "S30 deferred: merged far meshes per region and far summary input; budgeted rebuilds, shape filter, the step-budget
  gate and the `host_step` re-run with a placed-piece base".
- §12.5 [exists: S30 (simplified)]: the data model (Q3), keys (Q4), types (Q5), the value API (Q6), the write rules
  (Q7), poses and terrain edits (Q8), rendering near only (Q10), lights (Q11), cells (Q12), queries (Q13), spaces
  (Q18); "far representation per region rebuilt after edits" and "updated ranges" marked [deferred].
- §12.1: stamped pieces (Q9: prefab key, `stampedPieceList`, the `pieces` section outside the total and why, the v4
  entry); replace "Stamped pieces are added in S30 (which regenerates the committed content hashes once)"; the "site
  far mesh" and region-summary sentences marked [deferred].
- §10.1: `addGeneratedMesh` / `removeGeneratedMesh` and the top-of-range IDs [deferred]; "A set grows by being
  re-created" -> piece sets are rebuilt wholesale; the piece render sets beside the content sets; `RenderSink::
  addLights` / `removeLights` [exists: S30].
- §10.4: no pieces in far nodes [deferred]. §10.7: piece lights [exists: S30].
- §12.5 "neighbors and contacts of a piece": contacts [deferred] (neighbours by the box test, Q13); the key-reuse rule
  (Q4) at `placePiece`; the caps (Q3) as refusals.
- §6 tier table (the tier 1p row: "GPU buffers" -> one instance set and light list per chunk, near only).
- §21's intro stub sentence ("S36 renders piece lights if S30 is done ...": done).
- §11: explicitly, every space of a game with piece colliders builds chunk colliders and gates `chunkReady` on them
  (Q12); `kMaxPieceRadius <= requiredMargin`; no piece colliders with `terrainColliders` false in streaming worlds.
- The S30a window (Q1) in the S30a PR's §13.2 text, removed again by S30b.
- §11: pieces in cells, `piecesChanged`, `RayHit::piece`, `collisionHash` covers piece types; "their 10^4-pieces
  rebuild cost is measured in S30" -> deferred. §20/§21: the shape filter stays a deferred fallback.
- §12.2: terrain edits do not move pieces (Q8; replace "S30 adds pieces"). §12.3: pieces in memory, colliders by
  residency (Q19).
- §13.1/§13.2: `PieceModification`, snapshot bit 4, protocol 6, the pieces schema section, pieces on clients as tier 1
  (Q17).
- §15.1/§15.2: `PIEC`, `RPCE`, `CIDX` 3, piece state structs in `SCHM`; the `Removed` policy for piece types
  [deferred]. §17.4: `hash()` piece block. §17.7/§17.10: the placed-piece base of `host_step` deferred.
- §7.9: `WorldSetup::pieceTypes` [exists: S30]; §7.10 core API additions. §16.2: the four tools.
- §18.4: `game_world --fort`; the `LevelGeometry` row stays open (S30's port deferred).
- §3: the current state.

## AGENTS.md changes

- Layout: `engine/pieces/` (PieceTypeList, PieceStore, the World's piece writes and queries, PieceRenderSystem,
  PieceCodec), `net/PieceMessages`, the new tests, `game_world --fort`.
- Tests: the new goldens (`save_s30.bin`, `save_dir_s30/`: rewritten only for a new `PIEC` / `RPCE` / `CIDX` format
  version, dedicated commit; `pieces_wall` with its recipe); the v4 content hash entry; the binaries' budgets; the
  "Content hashes" paragraph notes that stamped pieces are a separate section outside the total (Q9).
- Game Engine: the `--fort` screenshot commands.
- Test count in "Build options" (the new binaries).

## Results (S30a)

S30a (plan steps 1-14) is implemented on `stage-s30a` (stacked on `stage-s30`). Measurements on the 24-thread desktop
(GCC RelWithDebInfo with asserts, the CI recipe with `SAIGA_WARNINGS_AS_ERRORS`; the games from a second build with
Clang 19, samples and `SAIGA_CONTENT_UBSAN`).

**Commits**: the engine core of steps 1-4 with the code of steps 8-9 (one commit: `World.cpp`'s hooks, the render
system and the cells share the notification `onPiecesChanged`); the v4 entry of `content_hashes.json` (dedicated); the
blob `PIEC` and the directory `RPCE` / `CIDX` 3 (steps 5-6); the golden saves (step 7, dedicated); the render and
collider tests (steps 8-9); the world API and the tools (step 10); the scenarios (step 11); the render test (step 12)
and its golden `pieces_wall` (dedicated, lavapipe, Mesa with LLVM 21.1.8); `game_world --fort` (step 13); docs (step
14).

**Deviations** (the smallest sound change each):

- `pieceNeighbours`: the closed 15-axis test with the box grown by 1 cm on every axis (as Q13 specifies) makes blocks
  that touch at an edge neighbours, so in a 4 x 3 wall of touching 1 m blocks a middle block has **8** neighbours and a
  corner **3** (the plan's 4 and 2 assumed face contacts only). The tests (`Pieces.Neighbours`, `builds_a_wall`)
  expect 8 / 3; the definition is unchanged.
- `builds_a_wall`: two hits of **50** (not 40: two hits of 40 leave 20 of 100), and the test's policy removes the
  broken block **and the blocks it carried** (its column, found with `piecesInBox`): a 1 m hole cannot pass the 1.8 m
  test character. The character is the host's player as planned.
- `RecordingRenderSink::instanceSetAt` skips piece sets (all keys of the slots 253 / 254) and `pieceSetAt` finds
  them: Risk 1 removed instead of relying on handles only (an existing test with pieces in a region with a content
  set no longer asserts).
- `PIEC` / `RPCE` type table: it lists the types of the placed pieces **and of the stamped pieces with overrides** (an
  override's state is decoded through its type's saved struct; the type name comes from the loaded plan's stamped
  list). A load also checks that a pieces chunk lies in an open-world space.
- A cell of one member is not a compound in Jolt (`StaticCompoundShapeSettings` returns the member): `RayHit::piece`
  maps such a hit to the cell's only piece.
- `CounterOnlyAtApply`: the reservation of `stepNetworkOnly` is covered by its flush (a placement between steps after
  it gets the next counter); the refused and aborted placements leave `hash()` unchanged (the abort case compares
  `hash()`, the refused case the stored counter and pieces).
- `enclosed_stamped_pieces` is not in S30a: it has only network variants (S30b).
- `game_world --fort`: the fort stands on the **flattest spot of the first 200 m** in front of the start camera
  (nearest of equally flat ones; exactly 40 m put it on the start hill's steep flank), its gate towards the camera;
  the camera moves to 24 m in front of the gate, 12 m up. The torch mesh (post and flame) uses one glowing material (a
  material is per mesh).
- `test_engine_content`: 6.35 s before, **6.66 s** after (+0.31 s, above the plan's 0.1 s). The v4 entry's digest
  generates every site chunk of the v4 plan (79 chunks, the digest's definition) and no other test of the binary
  generates v4 chunks, so `hashCheckCache()` (already shared, now `contentTestSetup(4)`) cannot help; the hash-file
  tests that shared it moved to the v4 setup (it checks every older entry).
- `test_engine_save`'s `SaveSections.OrderErrors` lists `PIEC` in the expected section order.

**S30a window** (Q1) as planned: piece writes on a World with a transport stop the program ("piece writes over the
network come with S30b"), the tools and `checkPlacePiece` / `checkPieceKey` answer with that error, a load with
`PIEC` / `RPCE` into such a World is refused, `fort_is_built` and the piece scenarios are local-only, `game_world --coop
--fort` is a command-line error. `onPiecesChanged`'s `Replaced` and `PieceCodec`'s per-chunk form are ready for S30b.

**Tests** (alone on lavapipe, wall clock incl. process start): `test_engine_pieces` 0.10 s (29 tests),
`test_engine_piece_scenarios` 0.15 s (3 scenarios x 3 single-world variants; `builds_a_wall` within 200 steps, the
others within 100), `test_engine_piece_render` 0.26 s (the golden 0.25 s). Existing binaries after S30a:
`test_engine_physics_content` 0.27 s, `test_engine_world_api` 0.36 s, `test_engine_save` 0.61 s. Full `ctest --parallel
4` (GCC): 135 of 135 pass, on the default device and on lavapipe. Game scenarios (Clang build, headless):
`game_world` 6 passed (`lamp_hand_switch_holds`, `fort_is_built`, 3 variants each), `game_platformer` 78,
`game_racing` 24, `game_flight` 39.

**Screenshots** (headless, `--fort`): at 12:00 the fort (walls of two rows with the gate gap, the pillars, the torch
posts) on the slope below the start hill; at 22:00 the six torch lights light the walls and the ground around the
gate.

**Benchmarks**: not run (R-TEST-2, reported only per Q2): no benchmark world creates pieces; the piece types of
`game_world` make every space build chunk colliders around bodies (§11), and `game_world` has none outside `--fort`.


### Local review round 1 (S30a)

One Fable reviewer, no blocking bugs; fixed in the main session:

- `RayHit::piece` of a lone piece whose collider is a multi-part asset at a cell corner (identity rotation): Jolt
  collapses the cell to the asset's own compound; the cell's bookkeeping decides a one-member cell first
  (`PieceColliders.LoneMultiPartPieceAtACellCorner`, fails without the fix).
- `setPieceStateBytes` of a piece placed earlier in the same phase: the state is validated at the apply too.
- Imported overrides equal to the type's defaults are dropped (the store's invariant after a load).
- A migrated state keeps non-finite values (`mergeJson(..., finiteOnly)`: the world API true, a load false).
- Two types sharing a state struct name must have the same schema (fields, enum values, nested structs).
- `place_piece`'s string owner: digits only, below 2^64.
- Apply-time refusals logged once per chunk.
- `CounterOnlyAtApply` asserts the unchanged store instead of computing an unused hash; the `importChunkPieces`
  comment names the caller's checks; AGENTS.md's `test_engine_content` budget 6.7 s; World.h's comment placement.

### CodeRabbit round 1 (S30a, #137)

18 findings, all fixed: the stamped-piece cap per chunk (also from #138: bounds a snapshot's overrides); stamped piece
centres on the far world edge rejected by the plan; reservations released when their placement settles
(`SettledReservationsDoNotCount`); piece writes in configure / onLoad refused like `editTerrain`, and only the load's
own installation skips the dirty mark (a load listener's write marks its chunk); `forEachPiece` safe against writes
from its callback; the query box without overflow; a cell whose body could not be created marks the chunk incomplete
(retried); the neighbours' wake after a pending piece build; the collider's own reach checked against
`kMaxPieceRadius`; `set_piece_state` applies both fields or neither at the end of the sequence; `diffSaves` compares
pieces by type name and state schema, not table codes; a piece state struct conflicting with another struct of its name
is fatal; `place_piece`'s owner as integer or decimal string; Fort's `worldPoint` returns a `Vec3` (real Eigen); the
pending-build test's gate owned by its jobs; the hash test with equal sequences; the golden's filter in the plan.

### CodeRabbit round 2 (S30a, #137)

Two findings, fixed: `forEachPiece` does not keep the stamped list across its callbacks (a callback's load with other
pins cleared it), and the incomplete-chunk retry wakes the pieces' reach into the neighbours.

## Results (S30b)

S30b (plan steps 15-19) is implemented on `stage-s30b` (stacked on `stage-s30a`). Same machine and builds as S30a.

**Commits**: the wire, the host and the client with their tests (steps 15-17: `PieceModification`, the host state
list kind, `ChunkSnapshot` bit 4, protocol 6, `ClientChunkSync`, the pieces schema section, the S30a window lifted,
`test_engine_piece_net`); the scenarios, `compareChunks` and `game_world --coop --fort` (step 18); docs (step 19).

**Deviations** (the smallest sound change each):

- The store side of a piece write is shared: `PieceStore::insertPlaced` (with the next-counter max rule), `remove` and
  `update` (the override rule) are used by the host's applies and the client's live entries (the plan named only the
  apply "as the host does").
- A placed piece's **update** entry is decoded against the piece's type when it applies (the client may not have the
  piece at validation time: a `Pending` chunk queues it, or an earlier entry of the same message places it); an
  invalid state there is rejected input and re-requests the chunk. Placements and stamped updates are decoded in the
  whole-message validation as planned.
- `enclosed_stamped_pieces` uses a new test prefab `data/tests/engine/prefabs/test_piece_cellar.json` (the pieces and
  the static part of `test_piece_wall` without its terrain patch): an authored enclosed space refuses a prefab with a
  terrain patch (no terrain). It runs the network variants only (filtered in the test binary) and uses a character
  player (the host builds cells around characters, the client around its own players).
- The piece scenarios' host + client variants move the player with `World::moveToSpace` on the host (S30a used
  `ScenarioWorld::edit`, which applies on the owner; a client cannot move a replicated entity). `builds_a_wall` keeps
  the character the host's (peer 0) explicitly.
- `game_world` turns on `EngineAppSetup::networkVariants` (it had none): `fort_is_built` runs in every variant, with
  client checks (pieces, drawn instances, six lights); `lamp_hand_switch_holds` stays local-only. The unused `--coop`
  flag scan of S30a's command-line error is removed.
- `test_engine_world_net`'s `JoinMessages.RoundTripsAndBounds` computed a flag offset with 6 sections: now
  `kNetSchemaSections`. `Retirement.ProtocolVersion3` expects 6.
- Test placement: the plan's list of `test_engine_piece_net` cases is covered by 11 tests (codec, cap snapshot, live
  writes + join snapshot, validation, gaps and desyncs incl. the kept pieces of a re-request, the queue behind a
  pending snapshot, mixed terrain / tombstone / piece entries live and queued, drop with returning stamped pieces in a
  streaming world, Resync with the colliders of the stamped and placed pieces in an indexed world, protocol 6 and the
  pieces section's `JoinReject`). The colliders after a drop are not tested separately (a dropped chunk of a
  streaming client is no longer resident, so it has no colliders); the Resync case covers "the removed stamped piece
  collides again, the placed one is gone".

**Tests** (alone, wall clock incl. process start): `test_engine_piece_net` 0.08 s (11 tests),
`test_engine_piece_scenarios` 0.20 s (4 scenarios, 21 variants), `test_engine_pieces` 0.09 s, `test_engine_world_net`
1.08 s, `test_engine_replication` 0.10 s, `test_engine_retired_versions` 0.26 s. Full `ctest --parallel 4` (GCC):
136 of 136 pass, on the default device and on lavapipe. Game scenarios (Clang build, headless): `game_world` 9 passed
(`fort_is_built` in 6 variants, `lamp_hand_switch_holds` in 3), `game_platformer` 78, `game_racing` 24, `game_flight`
39.

**Screenshot** (`game_world --headless --coop --fort --time-of-day 22`): the rendered client shows the fort (walls with
the gate gap, pillars) with the torch lights lighting the walls and the ground, as the local run of S30a.

**Benchmarks**: not run (Q2; no benchmark world has pieces or clients that receive pieces).

### Local review round 2 (S30a + S30b, one combined reviewer)

No blocking bug; fixed in the main session:

- A piece's height is bounded (`kMaxPieceHeight` = 10^6 m) at the call, in `PIEC` / `RPCE` / snapshot decoding and in
  `PieceModification`; the chunk tests compare in double (`pieceInsideChunk`), without converting an unbounded value
  to int (a finite huge y became inf in the float render data and the collider cells) (S30a commit).
- The network schema's pieces section holds each type's default state bytes (another default initializer gave
  stamped pieces another state on each peer).
- A snapshot's override equal to the type's defaults is rejected (the store's invariant, as a load); a live placement
  beyond the host's cap is a desync.
- `ClientChunkSync.h` states the exception to "validated as a whole" (a placed piece's update state at the apply).
- Tests: `QueuedEntriesApplyAfterTheSnapshot` (queued piece entries above the snapshot's sequence apply in order; a
  queued desync re-requests), `SnapshotWithoutPiecesClearsModifications` (fails without the clearing),
  `EntriesOnlyToSubscribers` (per-peer filtering with two clients), the decoder's pose / slot / counter cases.

### CodeRabbit rounds (S30b, #138)

Round 1: the stamped-piece cap per chunk (fixed in S30a; bounds a snapshot's overrides), the cap test with overrides.
Round 2: the piece entry's capacity is reserved before the store changes (`Replication::reservePiece`: the last
entry's pieces or a spare vector for a new entry), so the append after the commit cannot throw.
