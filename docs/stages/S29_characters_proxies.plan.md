# S29: Characters and proxies

Status: S29a and S29b implemented (Results (S29a), Results (S29b)). Plan written 2026-12-11 on branch `stage-s29`, based on `master` at 5f2f28607 (S28a and S28b merged; Jolt
v5.7.0 plus the height-field fixes, commit 46d7ecd3ae, double precision). Reviewed in two rounds (findings applied); open questions for the user at the end.

Sections follow the S28 plan (`docs/stages/S28_physics_core.plan.md`), the template of S05 extended by "Current
state", "Interfaces used", "Decisions", "API", "Algorithms", "Implementation steps", "Files", "Risks", "Open questions
for the user", "Design-doc amendments" and "AGENTS.md changes". Decision IDs use the letter **C** (no earlier plan uses
it).

**Split (C1).** One plan, two parts, each its own PR, opened as stacked PRs (AGENTS.md "Pull Requests"). Every commit
builds without warnings on GCC, Clang and MSVC, every PR passes CI, and a component registration lands in the same
commit as the regenerated `data/tests/engine/schema.json`:

- **S29a: Character movers (about 35 files).** `CharacterBody` on `JPH::CharacterVirtual` with an inner body, the
  phase-5 mover on the owner (host-owned characters on the host, client-owned ones on their client), the hold on
  missing colliders, save/load, space moves, character vs character, the floor-plane opt-out, the platformer on
  `CharacterVirtual`, the `host_step` benchmark.
- **S29b: Proxies and pushing (about 20 files).** Client proxy bodies within `clientPhysicsRadius`, the narrowed
  client collision sets, `PushImpulse` (`WorldConfig::clientPush`), `ownerImpulse` on client-owned characters
  (`OwnerCommand` version 3), the network forms of the character scenarios, pushable crates in the platformer demo.

S29a is complete without S29b: an owner's character collides with the world and with the host's own bodies on the
host; what a client cannot collide with before S29b is the replicated bodies of others (the scenarios that need them
are S29b's).

## Goal

Characters move with Jolt's `CharacterVirtual` (§11, §13.3, row S29 of §22):

- A character is an entity with `Collider` + `RigidBody{Kinematic}` + `CharacterBody`, moved by the peer that owns it
  in phase 5 from `CharacterIntent` (desired velocity, jump); it walks up stairs and slopes within its limits, slides
  on steeper ones, stands on and rides moving bodies, pushes dynamic bodies, is pushed and hit by them (its inner
  body), and is found by raycasts and overlaps on every peer.
- Characters are state in components: ground state and velocity written back, the `CharacterVirtual` recreated from
  the components after a load, a chunk reload or a space change; held (no gravity, no movement) where the colliders
  under them are not built.
- Clients collide their own characters with kinematic **proxies** of the replicated bodies around them, moved on the
  interpolation timeline, and push host-owned dynamic bodies through `PushImpulse`.
- Character scenarios pass in every variant (plain, repeat with varying threads, save/load, host + client with delay
  0 and 2 and asynchronous stepping).
- Tech demo: the platformer's hero runs on `CharacterVirtual` against the level as collision geometry.
- `host_step` (8 players in 4 islands, 50 edited chunks, 30 containers, 20 NPCs) is defined, run without clients and
  reported against §17.10.

## Depends on

S28 (`PhysicsWorld`, colliders, residency part, contacts), S16 (ownership, owner states, `OwnerCommand`, interpolation
buffers), S16b (the platformer's co-op layout: hero owned by its peer, `RestartRun`, `DemoPilot`), S26c (declared and
exclusive systems).

## Rules that apply

- R-MECH-1: step height, slope, push strength, gravity factor, whether characters collide with each other, the floor
  plane and the proxy radius are parameters; jump policy (coyote time, buffering), acceleration and air control stay in
  the game.
- R-STATE-1 / R-STATE-3: `CharacterBody` holds every state the mover needs across steps; `Transform` through its
  setters; the `CharacterVirtual` and its inner body are derived.
- R-NET-1 / R-NET-2: every character scenario runs host + client; `CharacterBody` is `OwnerAuthoritative`, written only
  by the owner's mover and the owner's game code; the host never writes it for client-owned characters (the exception
  stays `ownerPoseSystem`).
- R-SYS-1 / R-PAR-1: the mover is an exclusive system (it mutates Jolt); declared systems that read `CharacterBody`
  declare it; Jolt's jobs stay on Jolt's pool.
- R-DET-1 / §8.6: characters update in entity-index order, proxies in entity-index order, pushes in (peer, character, body)
  order; scenarios reproducible across thread counts.
- R-SAVE-1: `CharacterIntent` gains a field with a default (no migration); `CharacterBody` is new; the platformer's
  `CharacterMotion` version 2 drops fields (migration).
- R-TEST-1 / R-TEST-2: unit tests per mechanism, engine scenarios with test-only objects, benchmarks before and after
  (physics, net and ECS changes).
- R-DOC-2; AGENTS.md "Test speed" (new binaries about 1 s, their budget lines in AGENTS.md).
- C++17; GCC/Clang/MSVC without warnings; `SAIGA_ENGINE_API` on exported symbols; Jolt only in `physics/*.cpp` and
  `physics/internal/` (S28 P4, `PhysicsLint.JoltOnlyInPhysics`).

## Current state (grep of `src/`, `samples/`, `tests/` at 5f2f28607)

- **Kinematic mover.** `gameplay/CharacterMoveSystem.cpp`: phase 4, `RunOn::Both`, over `ownedBy<Transform, const
  CharacterIntent>(localPeer)`: `position += desiredVelocity * dt`, `y = terrainHeight`; idle characters written only
  when their y differs from the terrain; streaming holds (`moverHolds`) when the current or destination chunk is not
  ready. Registered declared in `world/TransformSystem.cpp:163-168` (`view<Transform, const CharacterIntent>`, Terrain
  and Residency read, Residency write). `playerControlSystem` (`gameplay/PlayerControlSystem.cpp`) writes
  `CharacterIntent::desiredVelocity = move * Player::moveSpeed`. Users of the kinematic mover: `ScenarioWorld::
  spawnPlayer` (adds `Player`, `PlayerInput`, `CharacterIntent`, `ScenarioWorld.cpp:415-417`) and through it the
  streaming, spaces, replication, world-net, scheduler, extract and game-object tests (`tests/streaming_test_setup.h`,
  `test_engine_streaming*.cpp`, `test_engine_spaces.cpp`, `test_engine_world_net.cpp`, ...).
- **`CharacterIntent`** (`components/CharacterIntent.h`): `desiredVelocity`, `target`; version 1; `Replicate::Never`,
  saved (so a client default-constructs it from the spawn's presence list, `net/Replication.cpp:72-79`).
- **Physics** (`engine/physics/`, 4908 lines): `PhysicsWorld` (pimpl `physics/internal/PhysicsWorldImpl.h`), bodies
  from the structural log (`BodySync.cpp`: `consumeLog`, `createMarked`, `createBody`, `syncBodies`, `writeBack`,
  `updateChildren`); **clients create no bodies** (`BodySync.cpp:164`, "proxies are S29"); a client-owned root gets a
  kinematic body on the host (`BodyEntry::forcedKinematic`, moved with `MoveKinematic` to the pose `ownerPoseSystem`
  wrote); the object layer `Character = 2` is defined but unused (`internal/SpaceSystem.h:35`; `layersCollide` in
  `SpaceSystem.cpp:60-63` already lets `Character` collide with everything, `Trigger` included);
  `CollisionLayer::Character` is "reserved for S29's movers" (`PhysicsTypes.h:42`). The physics system runs on both
  roles; a client only consumes the log and maintains the collision sets (`PhysicsSystem.cpp`, `step`: no `syncBodies`,
  no `Update` on clients). Contacts (`processContacts`) only know entities in `Impl::bodies`.
- **Client collision sets** (`CollisionSet.cpp:125-140`): centred on every replicated root with a `Collider` plus the
  client's own players (S28 P12 says "S29's proxies ... narrow it").
- **Floor plane**: every terrain-less space gets a static `PlaneShape` at y = 0 when its Jolt system is created
  (`PhysicsWorld.cpp:81-92`); no opt-out.
- **Replication**: `Collider` `HostReliable`, `RigidBody` and `WheeledVehicle` `Never` (`components/
  EngineComponents.cpp:85-87`); `RigidBody` is saved, so clients default-construct it from the presence list (type
  `Dynamic`, mass 1: its values mean nothing on a client). `OwnerCommandMessage` version 2 has only `kTeleport`
  (`net/EngineMessages.h:79-101`). `World::ownerImpulse` asserts on a client-owned root ("S29",
  `world/World.cpp:2246-2258`; tested by a death test, `tests/test_engine_physics.cpp:448-450`). The
  `InterpolationBuffer` (`net/InterpolationSystem.h`) has only the stateful `sample(t, ...)` (it pops old samples and
  tracks the snap flag), called once per step by `interpolationSystem` in phase 8 at `t = hostStep - interpolationDelaySteps`.
- **Not in code yet** (design only): `SpaceTemplate::clientPhysicsRadius`, `interestRadius`, `WorldConfig::clientPush`,
  `PushImpulse`. `ScenarioWorld` lowers `fullRadius` and `simulationRadius` to 128 m (`ScenarioWorld.cpp:36-43`), not
  the (missing) `clientPhysicsRadius`.
- **`host_step` does not exist**: the only matches of `host_step` are the `coop.host_step` field of `app_status`
  (`app/AppTools.cpp:466,493`, `tests/test_engine_app.cpp:2082`).
- **Platformer** (`samples/games/platformer/`): `CharacterController` (a kinematic axis-aligned box, half width 0.35,
  height 1.8, moved axis by axis in sub-steps against `Level::boxes`; coyote time, jump buffer, variable jump height by
  doubled gravity, ground / air acceleration; `CharacterController.h/.cpp`), run by `characterControllerSystem` (phase
  4, declared, `RunOn::Both`, `ownedBy<Transform, CharacterMotion, const PlayerInput>`) on a copy of `Transform` +
  `CharacterMotion` (`PlatformerWorld.cpp:55-90`). `CharacterMotion` (version 1, `OwnerAuthoritative`) holds velocity,
  yaw, grounded, airTime, landingSpeed, jumped, the jump buffer and the jump bit's history. The level boxes are not
  collision geometry (no `collisionAssets`); space 0 is the flat default template (so S28 gives it a floor plane at
  y = 0 the moment a body appears, which would catch every fall through a gap; the kill height is -12 m), space 1 the
  enclosed cellar. `PlatformerDemo` plans the runner's input from a `CharacterController` (`characterOf`) and
  `Level::supportHeight`. The scenarios (8, 48 runs with the variants) pin the demo runner's goal time 7.25 s and the
  cellar stays; `main.cpp` pins `kSoloCellarSteps` 108 / `kCoopCellarSteps` 142 from them. Heroes do not collide with
  each other.
- **Jolt facts** (verified in `build/_deps/joltphysics-src/Jolt/Physics/Character/CharacterVirtual.cpp` of v5.7.0+):
  the inner body is created `Kinematic` in `mInnerBodyLayer` with the character's user data (`:143-158`) and moved
  with `SetPositionAndRotation(..., DontActivate)` after every update or `SetPosition` (`UpdateInnerBodyTransform`,
  `:172-176`); the character's own queries ignore it (`IgnoreSingleBodyFilterChained`, `:399`, `:421`, `:591`,
  `:677`); contacts are sorted for determinism (`:428-429`); impulses go only to `Dynamic` bodies (`:765`), clamped to
  `mMaxStrength * dt` with the downward part removed (`:799-811`), applied with `AddImpulse` at the contact; standing on
  a body adds `mass * g * dt` to it (`:1479-1488`); `CharacterVsCharacterCollisionSimple` collides the characters in
  its list in list order.

## Interfaces used (existing names)

`World::registry()`, `structuralLog()`, `ownedBy`, `localPeer`, `isHost`, `ownerOf`, `rootOf`, `streaming()`,
`chunkReady`, `spaceHasTerrain`, `stepIndex`, `stepDt`, `profiler`, `events`, `send`, `replication()` (`netIdOf`,
`entityOfNetId`, `buffers`, `hostClock`), `ownerTeleport`, `moveToSpace`, `residency().statsForUpdate().moverHolds`,
`worldConfig().physics`, `spaceTemplate`; `Transform` setters, `teleport`, `wasTeleported`; `PhysicsWorld::Impl`
(`bodies`, `consumeLog`, `markForCreation`, `createMarked`, `removeBody`, `updateChildren`, `processContacts`,
`pairKeyOf`, `updateCollisionSets`, `chunksAround`, `chunkReady`, `ensureSpace`, `tempAllocator`, `colliderShape`,
`dropAllBodies`, `logOnce`, `statistics`); `PhysicsWorld::collisionReady`, `raycast`, `overlapSphere`;
`CollisionAssetList::add` / `addStatic`; `OwnerCommandMessage`, `ownerPoseSystem`, `InterpolationBuffer`,
`MessageList::add`, `NetSchema` (templates); `SystemList::add`, `SystemAccess`; `ScenarioWorld` (`spawnPlayer` with
initial components, `edit`, `move`, `client`, `onClient`, `networked`, `defaultPeer`, `addStepListener`),
`ScenarioList`, `runScenarios`; `TerrainTestHooks`, `tests/physics_test_setup.h`, `tests/streaming_test_setup.h`.

## Decisions

- **C1 Two parts** (above). One PR would hold the engine mover, the network path and a game port (about 55 files);
  S29a is testable alone (host + client variants of scenarios that need no remote bodies), S29b adds the parts that
  change the wire (a message, `OwnerCommand` 3) and the client's body set.

- **C2 A character is `Collider` + `RigidBody{Kinematic}` + `CharacterBody`** (the §11 rule "every character has
  Collider + RigidBody{Kinematic}" kept, so the non-owner paths are S28's: the host's forced-kinematic body of a
  client-owned root, S29b's client proxies).
  - `CharacterBody` (`components/CharacterBody.h`, `EngineComponent::CharacterBody` after `WheeledVehicle`, saved,
    `Replicate::OwnerAuthoritative`) holds the settings and the written-back state in one component (like
    `WheeledVehicle`, S28 P19): the owner's game may change a setting per step (the platformer's variable jump writes
    `gravityFactor`), which a `Host` settings component would forbid (R-NET-2); about 150 bytes in a snapshot, well
    within 1100. Rejected: a separate `Host` settings component (the owner could not write it), state in `RigidBody`
    (not replicated, and its velocity semantics are the dynamic body's).
  - Validation at creation (no character and one log line per entity, data errors are not fatal at run time): a root
    (a child with `CharacterBody` is refused), `RigidBody::type == Kinematic` **on the host only** (`RigidBody` is
    `Replicate::Never`: an owning client default-constructs it from the presence list as `Dynamic`, so a client checks
    only that `RigidBody` is present; for a client-owned character the host's `createMarked` logs a wrong type once and creates no forced body (the owning
  client cannot tell and moves its character anyway: a data error the host's log names; `RefusedSetups` covers both
  roles), a convex `Collider` (box, sphere,
    capsule, cylinder, or a mesh asset without a triangle mesh), not `CollisionLayer::Trigger`, finite settings with
    `mass > 0`, `maxStrength >= 0`, `maxSlope` in (0, pi/2], `stepHeight`, `stickDown` >= 0.
  - `characterCapsule(radius, height)` (inline in `CharacterBody.h`) returns the `Collider` of an upright capsule whose
    bottom is at the entity (`halfExtents (r, h/2 - r)`, `offset (0, h/2, 0)`): `Transform` of a character is its feet.

- **C3 One mover, on the owner, in phase 5 after the Jolt update.** The new system `character_physics`
  (`characterPhysicsSystem`, `physics/Systems.h`) is registered in `Phase::Physics` after `physics`, `RunOn::Both`,
  exclusive (it mutates Jolt). It moves the characters the local peer owns (`ownedBy(localPeer)`: the host's own
  players and NPCs on the host, a client's characters on that client) in entity-index order. After the update means:
  the character sees this step's poses of bodies and platforms; its impulses on dynamic bodies act in the next update
  (Jolt's sample updates characters before the physics update; either order lags the other side by one step, and
  after keeps the existing `physics` system untouched and lets the mover read this step's contacts). The kinematic
  children of moved characters are re-placed after the mover (the S28 rule for children, applied to these roots again).
  - **The kinematic mover stays** for entities without `CharacterBody` (`character_move`, phase 4): it is §11's
    "cheaper mover for many creatures", the scenario players of every non-physics test use it, and replacing it would
    rewrite the streaming, spaces and network tests without a gain. It skips entities with `CharacterBody`
    (declared `reads<CharacterBody>()`). Rejected: renaming it (churn), moving it to phase 5 (the design's sentence
    "From S29 the system is registered in Phase::Physics" is amended: the physics mover is the new system).

- **C4 The `CharacterVirtual` of a character.** Created by the physics system's `createMarked` (phase 5, log order)
  when the entity is a locally owned character (instead of `createBody`); removed with the entity, its `Collider`,
  `RigidBody` or `CharacterBody`, its unload or a load (`dropAllBodies`); recreated on a space change (the other space's
  Jolt system, velocity from the component) and after a `Collider` / `RigidBody` / `CharacterBody` add. Settings from
  the component: `mMass`, `mMaxStrength`, `mMaxSlopeAngle`, `mShape` = the collider's shape (the shape offset is the
  collider's offset), `mInnerBodyShape` = the same shape, `mInnerBodyLayer = CharacterInner` (C6), user data = the
  entity's (`entityUserData`, so rays, overlaps and contacts name the entity), `mSupportingVolume = Plane(up,
  -(bottomY + h))` (`bottomY` the bottom of the shape's local bounds incl. the collider offset, so any convex collider
  works, not only `characterCapsule`'s whose bottom is at the entity; h derived from the shape: the capsule's or
  sphere's radius, else the smallest horizontal half extent; not a setting), `mEnhancedInternalEdgeRemoval = true`, the other Jolt defaults (padding 2 cm, predictive distance
  0.1 m). After creation and after every teleport: `RefreshContacts` (the ground state of the first update is right).
  Settings changed by the game are applied in place before the update (`SetMass`, `SetMaxStrength`,
  `SetMaxSlopeAngle`); a changed `collideWithCharacters` rebuilds the space's simple-collision list on the owner and
  moves the forced body (host) or proxy (clients) between `Character` and `CharacterPassThrough` (`SetObjectLayer`);
  a replicated `Collider` change reaches a client as an in-place `kChangeSet` without a structural record
  (`Replication.cpp:1217-1249`, `:1805-1808`), so the client's `ComponentChange` handling for `Collider` marks the
  entity for recreation (the `RenderInstance` precedent, `:1803-1810`): the owning client's character and every proxy
  get the new shape; a `Collider` change is remove + add (S28's rule).

- **C5b What `CharacterBody::velocity` means.** Jolt's `GetLinearVelocity()` after `ExtendedUpdate` is the commanded
  velocity (`Update` moves with it and writes no solved velocity back; only `CancelVelocityTowardsSteepSlopes`,
  `CharacterVirtual.cpp:1466`, `:1808`), so a jump into a ceiling would keep rising speed and a character blocked by a
  wall would report full speed. The write-back therefore removes, for every active contact with `mHadCollision` against
  a body the character collides with, the velocity component into the contact (`v -= min(0, v · n) n`; a ceiling
  zeroes the rising speed, a wall the speed into it), and stores it **without** `externalVelocity` (C5: that part is
  kept separately, so `physics().velocity(e)` = `velocity + externalVelocity` counts it once). Tests
  `CeilingStopsJump`, `WallBlocksVelocity`. The platformer keeps its own commanded horizontal velocity in
  `CharacterMotion` (its acceleration must not feed back a knockback or a wall's correction).

- **C4b Characters in the S28 tables and gates.** Jolt adds the inner body activated with sleeping off
  (`CharacterVirtual.cpp:146,158`), so a space with a character is active in every step: the update gate of
  `PhysicsSystem.cpp:71-76` (`!bodies.empty()` and active bodies) counts the character table too (a world with only
  characters must still update, or sensors and contacts never fire), and every space with a character updates every
  step (measured in `CharacterStep` with idle characters; C8 is about writes, not about skipping Jolt's update).
  `updateCollisionSets` takes its host centres from `bodies` (`CollisionSet.cpp:113-121`): it adds the character table
  (C9 relies on characters being centres). The other `bodies`-keyed paths: `hasBody(e)` stays false for a character
  (`hasCharacter` is the query), `physics().velocity(e)` reads `CharacterBody::velocity` (+ `externalVelocity`),
  `setVelocity` / `addImpulse` on a character are refused like on a static body (characters move by intent and
  `ownerImpulse`), `statistics.active` counts inner bodies. An inner body that cannot be created (`maxBodies` full)
  creates no character, counts in `PhysicsStats::overflows` and is retried like S28's incomplete chunks once capacity
  is freed.

- **C5 `CharacterIntent` → velocity: the engine's rule, the game's policy.** The game writes `CharacterIntent` in phase
  4 (`playerControlSystem` for players, a game system or AI otherwise): `desiredVelocity` (its horizontal part: the
  velocity relative to the ground; y is ignored) and the new `jumpSpeed` (> 0: jump this step; the game decides when a
  jump is allowed: coyote time, buffers and double jumps are policy). `jumpSpeed` is an edge: the mover consumes it
  (sets it to 0 after reading; the mover therefore writes `CharacterIntent`), so a value set once jumps once, also
  across a save. The mover's rule, from Jolt's `CharacterVirtual`
  sample: after `UpdateGroundVelocity`, `base = groundVelocity` when on ground and not moving away from it (`v.y -
  ground.y < 0.1`), else `(0, v.y, 0)`; a jump sets `base.y = (onGround ? ground.y : 0) + jumpSpeed`; `v = base +
  gravity * gravityFactor * dt + desired.xz`. So a character on a moving platform is carried, a jump sets the vertical
  speed (the platformer's `vy = jumpSpeed`), and acceleration and air control are whatever the game puts into
  `desiredVelocity` (the platformer keeps its accelerations; `playerControlSystem` keeps its instant speed). The mover
  then calls `ExtendedUpdate(dt, gravity * gravityFactor, {stickToFloorStepDown = -stickDown, walkStairsStepUp =
  stepHeight}, filters)` and writes back `Transform` position (rotation stays the game's: the mover sets the
  character's rotation from `Transform` but never writes it), `CharacterBody::velocity`, `ground`, `groundNormal`,
  `groundVelocity`, `groundEntity`. Rejected: engine-side acceleration and jump rules (policy), the game writing the
  full velocity into `CharacterBody` (the ground velocity and the stick-to-floor rule would move into every game).
  - **External velocity (knockback).** Horizontal motion is otherwise intent-only, so a horizontal impulse would vanish
    after one step. `CharacterBody::externalVelocity` (horizontal; written by `ownerImpulse` (C15) or the game) is added
    to `v` every step and decays by `exp(-externalDamping * dt)` (`externalDamping` 4 /s by default; 0 keeps it until
    the game clears it); the vertical part of an impulse goes into `velocity.y` as before. Rejected: keeping the
    previous step's horizontal velocity (the instant-speed `playerControlSystem` and the platformer's acceleration both
    assume intent-only horizontal motion).

- **C6 Layers and character vs character.** A new object layer `CharacterInner` (4) for the inner bodies of locally
  simulated characters (broad phase `Moving`; collides with `Moving` and `Trigger` only); `Character` (2) is the layer
  of every *non-simulated* character body: the host's forced-kinematic body of a client-owned character and S29b's
  proxies of characters (whatever `Collider::layer` says); a new `CharacterPassThrough` (5) is the same for characters
  with `collideWithCharacters` false (`CharacterBody` is replicated, so every peer knows the flag). The mover's object
  layer filter: `NonMoving`, `Moving`, and `Character` only when its own `collideWithCharacters` is true; never
  `CharacterPassThrough`, `Trigger` or `CharacterInner`. So a character with the flag false passes through every
  character and every character passes through it, the same on the host and on every client (solo, co-op host-owned
  and client-owned alike). Locally simulated
  characters meet each other through one `CharacterVsCharacterCollisionSimple` per space (§11), listing that space's
  characters with `collideWithCharacters` in entity-index order (rebuilt when one is added or removed), so characters
  push each other (`mCanPushCharacter`); a character with `collideWithCharacters` false is not in the list and does not
  query it. Without the extra layer a mover would hit other characters twice (inner body and the simple collision).
  **Pushing between characters** is Jolt's moving-contact rule, not an impulse: a character is pushed out of the way by
  the velocity of the contact point (`CharacterContactSettings::mCanPushCharacter`, default true; another
  `CharacterVirtual` "can only be moved in its own update", `CharacterVirtual.h:77-80`). The same rule pushes a local
  character away from a moving *remote* character: the client sees the other character's proxy with its derived
  velocity (C13), the host sees a client's character as the forced-kinematic body moved with `MoveKinematic` (which
  carries the velocity). So characters owned by different peers block and push each other with no message; the push
  acts on the pushed character's owner, against the pusher's interpolated past on a client (Risk 5).
  Dynamic bodies collide with inner bodies and character bodies alike, so a box thrown at a character bounces off on
  every peer that simulates it, and Jolt's contact listener reports the pair: inner bodies are entity bodies for S28's
  contact sets (P9), so `ContactEvent {character, box}` reaches both game objects. A character's own collisions with
  the world are **not** `ContactEvent`s (one per step would be noise); its ground (`ground`, `groundEntity`) is the
  "still touching" query of S28 P9.

- **C6b One layer function for every peer.** `objectLayerOf(Collider, const CharacterBody*, role)` (in
  `SpaceSystem.cpp`) gives the layer of every body: S28's bodies, inner bodies, the host's forced bodies and the
  client's proxies. `Collider::layer == Character` on an entity **without** `CharacterBody` maps to `Moving` (today
  `objectLayer()` maps it to `Layer::Character` for any body, `BodySync.cpp:55-60`; the layer was reserved for S29's
  movers, and a non-character body in it would be walked through by pass-through characters); `Trigger` stays
  `Trigger`; a character body is `Character` or `CharacterPassThrough` by its flag (C6).

- **C6c Characters and kinematic or static bodies produce no `ContactEvent`.** The inner body is kinematic and Jolt
  skips kinematic-vs-non-dynamic pairs (`Body.inl:39-44`), so a moving hazard or a kinematic door touching a character
  raises no event. The paths are `groundEntity` (standing on it) and a `Trigger` sensor on the hazard (which does see
  the inner body). Rejected: `mCollideKinematicVsNonDynamic` on inner bodies (a contact pair per character and nearby
  static body every step).

- **C7 Determinism and the schedule.** The mover is single-threaded and exclusive; characters update in entity-index
  order (`ownedBy` iterates by index), the simple collision lists are in entity order, Jolt sorts a character's contacts
  (`CharacterVirtual.cpp:428`) and the bodies it sees come from S28's thread-count-independent update (P10). So the
  repeat variant's 1- and 3-thread runs (`compareSchedules`) compare characters too; `CharacterDeterminism.
  ThreadCountIndependent` checks it directly. Jolt state is not saved: a loaded character starts with fresh contacts
  and ground velocity (`RefreshContacts`), so the save/load variant compares within tolerances (as S28 P10).

- **C8 Idle characters cost little and dirty nothing.** Every owned, simulated character is updated each step (a
  resting character must still react to a box hitting it); the mover writes `Transform` only when the position moved
  more than `kCharacterWriteEpsilon` (1e-6 m) from the last written one and writes `CharacterBody` fields only when they
  differ, so a resting character marks no `Transform` block (S26b) and sends nothing new. A frozen character (not
  `Simulated`) is skipped by `ownedBy`; its inner body stays where it is.

- **C9 Holds: no gravity and no movement where the colliders are missing** (§12.3, G11). Before the update the mover
  checks the chunks the character's bounds touch, at its position and at `position + v * dt`: in a streaming world
  `chunkReady` (residency incl. `PartColliders` and, on a client, the modification gate), elsewhere
  `physics().collisionReady`. If any is not ready the character is held: no update, velocity kept, counted in
  `moverHolds` (the residency statistic of the kinematic mover) and `PhysicsStats::characterHolds`. Worlds without
  streaming build the required chunks around centres synchronously earlier in phase 5 (S28 P12: characters are centres,
  their `RigidBody` is not static), so a hold there means a chunk outside the space or a capacity failure.

- **C10 Game moves and teleports.** As S28 P8, but only a `Transform` **position** that differs from the last written
  one is a game move (the platformer writes its yaw every step; a rotation change must not reset the position): the position is set (`SetPosition`, then `RefreshContacts`; a teleport also clears the velocity
  only if the game cleared `CharacterBody::velocity` and `externalVelocity`); the rotation is set every step from
  `Transform`. A vertical velocity the game wrote into `CharacterBody::velocity` and a horizontal one written into
  `externalVelocity` (an impulse, a reset) start the next update (C5; the mover reads the component, never Jolt's copy). So `ownerTeleport`, `moveToSpace`, arrivals and the platformer's
  restart need no character-specific path; the teleport counter of §13.3 is unchanged.

- **C11 Save/load, unloading, streaming.** `CharacterBody` is saved; the `CharacterVirtual` is created in the first
  phase 5 after a load or a chunk reload, from `Transform`, `Collider`, `CharacterBody` (S28 P7's rule: never at load
  time, so a save right after a load equals the loaded bytes). Entity unloading (S25) removes it through the log's
  `unloaded` records. A save taken in the step of a push: the mover's `AddImpulse` on a dynamic body runs after the
  write-back, so that impulse exists only in Jolt until the next step's write-back and is lost by a save/load at that
  point (tolerated: the save/load variant compares within tolerances). A character in an unloaded chunk does not exist; a player root is never unloaded (S25).

- **C12 The floor plane becomes optional: `SpaceTemplate::floorPlane` (default true).** The platformer's outdoor level
  hangs over a void (kill height -12 m); a plane at y = 0 would catch every fall between platforms. A template with
  `floorPlane = false` gets no plane (its `terrainHeight` stays 0: a height query, not collision). Host and client agree
  through S28's `collisionHash` (the per-template flag is hashed with the setup statics), which exists for collider
  agreement; the handshake encoding and `kProtocolVersion` (4) do not change in S29a. S29b bumps `kProtocolVersion` to
  5 (`PushImpulse`, `OwnerCommand` 3).

- **C13 Proxies on clients (S29b).** A client creates a kinematic proxy body (its layer from C6b: `Character` or
  `CharacterPassThrough` for characters, else `Moving`; **no proxy for a `Trigger` collider**: sensors are the host's
  gameplay) for each replicated **root** with `Collider` + `RigidBody` (the presence of `RigidBody`: its
  values are the client's defaults and are ignored) that the client does not own, within `SpaceTemplate::
  clientPhysicsRadius` of one of its own player roots in the same space, removed beyond `clientPhysicsRadius + 16 m`
  (hysteresis), checked every step in entity-index order. Its pose for step n is the interpolation buffer's at `t =
  hostClock.estimate(n) - interpolationDelaySteps` (the `RenderPose` timeline of the same step), read with a new const
  `InterpolationBuffer::peek(t, ...)` (no bookkeeping: `sample` stays phase 8's), set with `SetPositionAndRotation`;
  its velocities are the forward difference `peek(t + 1) - peek(t)` (linear from the positions, angular from the
  relative rotation; the buffer holds the future, and it is the velocity a rider needs; `t - 1` may already be popped
  by `sample` when the host clock slews) and set with `SetLinearAndAngularVelocity`, so a character standing on a
  moving proxy gets its ground velocity. A missing `t + 1` (a dry buffer) falls back to the displacement from the last
  placed pose over `dt`; an empty buffer (a spawn pushes no sample, only snapshots do, `Replication.cpp:2240-2263`: a
  root that never moved) places the proxy at the entity's `Transform` with zero velocity; a snap (another teleport counter or space between the two samples) sets zero velocities. A
  pose bitwise equal to the placed one is not set again. Clients still never call `PhysicsSystem::Update`: proxies and
  inner bodies are kinematic and placed directly. Jolt's quad tree only widens a moved body's bounds
  (`QuadTree.cpp:958`), so on a client every directly placed body that moved counts in S28's `broadPhaseChurn` (today
  adds and removes only, `SpaceSystem.h:118-124`) and the broad phase is rebuilt at most once per step when the churn
  reaches `kBroadPhaseChurn`; this rule lands in **S29a** for the owning client's inner bodies (they move every step
  there too) and S29b adds proxies to it; `ProxyStep` in the physics benchmark measures it. Child bodies are not
  proxied in S29 (no buffer; their pose is derived; out of scope). **Client collision sets** are centred on the client's
  own players, its own characters and its proxies (no longer on every replicated root with a `Collider`), so a client
  builds colliders only within its physics radius (S28 P12's narrowing). `ScenarioWorld` lowers `clientPhysicsRadius`
  to 128 m like the other radii; validation: finite, > 0 (and `<= interestRadius` once S32 adds it).
  The client simulates no other bodies of its own (owners simulate only characters, C15). Rejected: proxies from the
  previous step's `RenderPose` (one step behind the drawn body), replicating `RigidBody`
  (velocities every step for nothing: §11 derives them).

- **C14 `PushImpulse` (S29b).** The design's `PushImpulse {NetId body; Vec3 impulse, point}` cannot be computed on the
  client: the impulse needs the body's mass and inertia, which the client does not have (`RigidBody` is not replicated,
  C13). The client sends what Jolt computes before the mass enters (`CharacterVirtual.cpp:775-779`), the host finishes
  it with its body:
  - Client: after the mover's update, the owner reads each character's `GetActiveContacts()` (`mHadCollision`,
    `mDistance`, `mBodyB`, position, normal; `OnContactSolve` has no distance) for proxies of **host-owned
    non-character** entities and records the contact point (in the proxy's local frame), the normal and the velocity
    the mover set before the update. The proxy is 6 or more steps in the past
    (`interpolationDelaySteps`), so the client does not compute the relative speed: a contact whose impulse would be
    zero after Jolt removes the downward part (the character standing on top of the body) is dropped on the client.
    After the mover, per (character, proxy) in entity-index order, the deepest contact (ties: the smaller sub-shape) is
    sent as `PushImpulseMessage {NetId character; NetId body; Vec3 localPoint; Vec3 normal; Vec3 characterVelocity}`
    (owner -> host, `Channel::State`, unreliable; `EngineMessage::PushImpulse`, the next ID after `RegionSnapshot`),
    when `WorldConfig::clientPush` is true. At most one message per character and proxy per client step.
  - Host: the handler (phase 1) rejects it (counted `PhysicsStats::pushesRejected`, `net/rejected` for malformed
    input) unless the sender owns `character` (an alive root with `CharacterBody`), `body` is an alive host-owned root
    in the character's space and has no `CharacterBody` (characters are pushed by nobody), the values are finite,
    `normal` is a unit vector (`| |n| - 1 | <= 1e-3`, then renormalized: a long normal would multiply the clamped
    impulse), `|characterVelocity|` is within 2x the character's replicated velocity + 1 m/s, `localPoint` lies within
    the body's bounding radius + 0.1 m, and that contact point (in the body's present frame) lies within the character's
    collider bounds at the host's copy of the owner pose + 2 m (latency slack: a client cannot push bodies away from its
    character). The host's copy of the owner's `CharacterBody` is untrusted bytes (`Replication.cpp:1665`): its
    `maxStrength`, `mass` and `velocity` must pass C2's validation at use, else the push is rejected. A valid push for a body whose
    effective type is not `Dynamic` on the host (static, kinematic, frozen or held: the client cannot tell) is ignored
    silently (`pushesIgnored`, not a
    rejection). The rest is queued, keeping only the newest message per (character, body) per host step (a client
    stepping faster than the host cannot multiply its pushes; S32 adds rate limits). The physics system applies the
    queue in (peer, character, body) order in its sync step (before the update) with Jolt's formula (without its penetration term, `CharacterVirtual.cpp:776`) against the
    **present** body: the point is `localPoint` in the body's current frame, the relative speed `-(characterVelocity -
    bodyVelocityAt(point)) · normal * 0.9` (none when not positive: the box already moves away, so the push is
    self-limiting), `impulse = min(speed / invEffectiveMass(point, normal), maxStrength * dt)` from the host's copy of
    the owner's `CharacterBody`, the downward part removed, `AddImpulse(body, -impulse * normal, point)`; the
    write-back after the update puts the result into `RigidBody`. With `clientPush` false the host drops every push
    (counted) and clients send none: the host's value reaches clients in `JoinAccept` / `Resync` (S29b's protocol 5),
    so a client never uses its own `WorldConfig::clientPush`.
  - On the host a client-owned character is also a kinematic body at the owner's pose (S28), which shoves dynamic
    bodies it overlaps; both effects stay (the kinematic body alone cannot push a box the client sees in its past:
    the client's character is blocked by the box's interpolated pose and never reaches the box's present one).
    Measured by the scenario `client_pushes_box` (C17's bound).
  Rejected: client-side impulse with the defaults of the presence `RigidBody` (wrong mass), replicating mass and
  inertia (another component on every body for one consumer), transferring ownership of pushed bodies (§13.3 forbids
  runtime ownership changes).

- **C15 `ownerImpulse` on characters (S29b; S28 P18's open half).** `World::ownerImpulse(e, J)` on a root with
  `CharacterBody`: host-owned: `J / mass` at once, the vertical part into `CharacterBody::velocity.y`, the horizontal part into
  `externalVelocity` (C5; host); client-owned: `OwnerCommand`
  `kImpulse` (version 3 adds `Vec3 impulse`; the pose fields are unused for this kind), reliable, applied by the owner in
  phase 1 the same way; it takes no teleport counter (no pose): `Replication::onOwnerCommand` today ends with
  `ce->command = m.counter` for every kind (`net/Replication.cpp:2376`), so the handler takes the counter and checks the
  space only for `kTeleport` (else a `kImpulse` after a teleport would reset the counter and the host would drop every
  later owner state as stale). A client-owned root without `CharacterBody` stays
  refused (assert, a log line in release: owners simulate no other bodies). Host-owned roots with a dynamic
  `RigidBody` keep S28's `addImpulse`.

- **C16 (cut)** `raycast` ignoring an entity: its consumer is S35's camera collision, which adds it; nothing in S29
  needs it (the platformer's demo uses `Level::supportHeight`).

- **C17 The platformer on `CharacterVirtual`.** See "Platformer port" under Scope. Decided here (user decisions pending
  where marked): the hero is a capsule of radius 0.35 m and height 1.8 m (open question 2), `collideWithCharacters`
  **true** (user decision 7: co-op heroes block and push each other; before S29 they passed through each other; the
  co-op client's hero must not block the demo runner's route: Risk 7), the level boxes become collision assets placed as setup statics
  (the boxes' bounds rounded to the 1/1024 m grid of `CollisionPart`, at most 0.49 mm from the drawn mesh), space 0
  without a floor plane (C12), the demo numbers re-recorded (open question 3).

- **C18 `host_step` is a headless engine benchmark binary** (open question 1): `tests/test_engine_host_step_benchmark.cpp`,
  non-gating, quick in CI and `SAIGA_HOST_STEP_BENCHMARK=full` locally (the pattern of the streaming, save and physics
  benchmarks). No game builds the §17.7 world (streaming with 4 islands, 50 edited chunks, containers and NPCs), the
  measurement is of the engine, and S32 adds its 7 loopback clients in the same process. The §22 row's
  "`--benchmark host_step`" becomes "`host_step` (`SAIGA_HOST_STEP_BENCHMARK=full`)".

## API (public headers; sketches become [exists] in the design doc)

```cpp
// engine/components/CharacterBody.h (EngineComponent::CharacterBody, Saved, Replicate::OwnerAuthoritative)
enum class GroundState : uint8_t { OnGround, OnSteepGround, NotSupported, InAir, Count };   // Jolt's EGroundState
struct CharacterBody
{
    // Settings (applied in place in the next phase 5; a Collider change recreates the character)
    double mass = 70, maxStrength = 100;          // kg; N (pushing dynamic bodies: impulse <= maxStrength * dt)
    double maxSlope = 0.872664626;                // radians (50 degrees): steeper ground is OnSteepGround
    double stepHeight = 0.4, stickDown = 0.5;     // m: stairs (WalkStairs) and stick to floor; 0: off
    double gravityFactor = 1;                     // times WorldConfig::physics.gravity (the owner may change it)
    double externalDamping = 4;                   // 1/s: decay of externalVelocity (C5); 0: kept until cleared
    bool collideWithCharacters = true;
    // State (written by the owner's mover)
    Vec3 velocity = Vec3::Zero();
    Vec3 externalVelocity = Vec3::Zero();         // horizontal knockback (C5), written by ownerImpulse or the game
    GroundState ground = GroundState::InAir;
    Vec3 groundNormal = Vec3::Zero(), groundVelocity = Vec3::Zero();
    Entity groundEntity;                          // the body it stands on (none: a world collider, or not supported)
};
inline Collider characterCapsule(double radius, double height);   // upright capsule, bottom at the entity

// engine/components/CharacterIntent.h (version 1; one field added)
struct CharacterIntent { Vec3 desiredVelocity = Vec3::Zero(); Entity target; double jumpSpeed = 0; };

// engine/physics/Systems.h
SAIGA_ENGINE_API void characterPhysicsSystem(World& world, double dt);   // phase 5 after physics, both, exclusive

// engine/physics/PhysicsTypes.h
// PhysicsStats gains: uint32_t characters, proxies; uint64_t characterHolds, pushesSent, pushesApplied, pushesIgnored,
// pushesRejected

// engine/physics/PhysicsWorld.h
bool hasCharacter(Entity e) const;   // tests and tools: a CharacterVirtual exists for e on this peer
bool hasProxy(Entity e) const;       // S29b
// engine-internal: stepCharacters(dt), queuePush(peer, message) (S29b)

// engine/world/SpaceTemplate.h
bool floorPlane = true;              // S29a (C12): the collision plane at y = 0 of a terrain-less space
double clientPhysicsRadius = 384;    // S29b (C13): client proxies around the client's players; finite, > 0

// engine/world/World.h (WorldConfig)
bool clientPush = true;              // S29b (C14)

// engine/net/EngineMessages.h (S29b)
struct PushImpulseMessage { NetId character = 0, body = 0; Vec3 localPoint = Vec3::Zero(), normal = Vec3::Zero(),
                            characterVelocity = Vec3::Zero(); };   // owner -> host, State, unreliable
// OwnerCommandMessage version 3: kImpulse = 1, Vec3 impulse = Vec3::Zero()

// engine/net/InterpolationSystem.h (S29b)
bool InterpolationBuffer::peek(double t, SpaceId& space, Vec3& position, Quat& rotation) const;   // no bookkeeping
```

`World::ownerImpulse` keeps its signature (C15). The registered engine IDs append `CharacterBody` after
`WheeledVehicle`; `data/tests/engine/schema.json` is regenerated in the same commit (`CharacterIntent` gains a field
there too).

## Algorithms

### The physics system (phase 5, unchanged position; additions)

1. `consumeLog`: `CharacterBody` adds and removes mark the entity like `Collider` / `RigidBody` (C4).
2. `createMarked`, per marked entity in log order: a locally owned root with a valid character setup → `createCharacter`
   (C2's checks, C4's settings; the space's `CharacterVsCharacterCollisionSimple` list rebuilt); on the host a
   client-owned character → S28's forced-kinematic body with layer `Character`; on a client (S29b) a remote root with
   `Collider` + `RigidBody` → a proxy candidate (created in step 4 when within the radius); else S28's path (host).
3. Collision sets (S28) with S29b's client centres (C13).
4. Clients (S29b): proxies in entity-index order: create / remove by the radius rule, place from `peek` with derived
   velocities.
5. Host: S28's sync; then the queued pushes in (peer, character, body) order (S29b, C14); Jolt's update; write-back; children;
   contacts (inner bodies count as entity bodies: `processContacts` looks the entity up in `bodies` and in the
   character table).

### The mover (`characterPhysicsSystem`, phase 5 after `physics`)

Per owned, simulated character in entity-index order (`ownedBy<Transform, CharacterIntent, CharacterBody>`):

1. Space changed → recreate (C4). Game move → `SetPosition`, `RefreshContacts` (C10). `SetRotation(Transform)`.
   Changed settings applied in place.
2. `UpdateGroundVelocity`; velocity by C5's rule from `CharacterBody::velocity`, the intent and the ground.
3. Hold check (C9, with the velocity of 2) → skip (`moverHolds`, `characterHolds`); else `SetLinearVelocity`.
4. `ExtendedUpdate(dt, g * gravityFactor, settings, broad-phase and object-layer filters (C6), no body filter (Jolt
   ignores the inner body), the World's temp allocator)`; on a client the push listener records (S29b).
5. Write-back (C8): position if moved more than 1e-6 m; `velocity` by C5b (contacts removed, without the external
   part), `ground`, `groundNormal`,
   `groundVelocity`, `groundEntity` (the ground body's user data: an entity body or proxy → its entity; a world
   collider → none) when they differ.

Then the kinematic children of the moved characters (S28's `updateChildren` for those roots) and, on a client, the
pushes (C14). Profiler scope `physics/characters`, counter `physics/characters`.

### Velocity rule (C5), in code form

```cpp
const Vec3 g = gravity * body.gravityFactor, up(0, 1, 0);
const Vec3 ground = fromF(c.GetGroundVelocity());
const bool onGround = c.GetGroundState() == EGroundState::OnGround;
Vec3 v = (onGround && body.velocity.y() - ground.y() < 0.1) ? ground : Vec3(0, body.velocity.y(), 0);
if (intent.jumpSpeed > 0) v.y() = (onGround ? ground.y() : 0.0) + intent.jumpSpeed;
v += g * dt + Vec3(intent.desiredVelocity.x(), 0, intent.desiredVelocity.z()) + body.externalVelocity;
body.externalVelocity *= std::exp(-body.externalDamping * dt);   // written back with the other state (C8)
```

## Scope

### S29a: Character movers

1. `CharacterBody`, `CharacterIntent::jumpSpeed`, `characterCapsule`; registration, schema regeneration.
2. `physics/CharacterBodies.cpp` (+ `physics/internal/CharacterBodies.h`): creation, removal, recreation, the mover,
   the layers `CharacterInner` / `CharacterPassThrough` and `objectLayerOf` (C6b), the per-space character list, holds, write-back; `characterPhysicsSystem` registered
   after `physics`; `character_move` skips `CharacterBody` entities; contacts of inner bodies; C4b's tables and gates;
   `PhysicsStats` / `world_status.physics` / the Engine tab's physics line (`characters`, `characterHolds`).
3. `SpaceTemplate::floorPlane` (+ `collisionHash`).
4. `World::ownerImpulse` on host-owned characters (C15's host half).
5. Unit tests, character scenarios (the ones without remote bodies), the character step in the physics benchmark.
6. Platformer port (below).
7. `host_step` benchmark (below).

### S29b: Proxies and pushing

8. `SpaceTemplate::clientPhysicsRadius` (+ `ScenarioWorld`'s 128 m), `InterpolationBuffer::peek`, client proxies,
   the client's broad-phase churn, the narrowed client collision sets (C13).
9. `PushImpulseMessage`, `WorldConfig::clientPush`, the client's push listener, the host's queue (C14).
10. `OwnerCommand` version 3 `kImpulse`, `ownerImpulse` on client-owned characters (C15).
11. The network character scenarios; the platformer's crates.

### Platformer port (S29a, crates S29b)

- The hero (`HeroBase::onSpawn`) gets `characterCapsule(0.35, 1.8)`, `RigidBody{Kinematic}`, `CharacterBody`
  (`stepHeight` 0.3, `stickDown` 0.3, `collideWithCharacters` true (user decision 7), the rest default) and `CharacterIntent`.
  `CharacterParameters` (data file) keeps its fields; `radius` / `height` now size the capsule (a `reload_data` applies
  on the next restart, which re-adds the `Collider`), version 2 adds `stepHeight`, which the owner writes into
  `CharacterBody` after a `reload_data` (the owner's component: the host may not write a client hero's). `onRestartRun`
  clears `CharacterBody::velocity` and `externalVelocity` on the owner (C10 keeps velocity across a teleport).
- `CharacterController` (class and files) is removed. `characterControllerSystem` (phase 4, `RunOn::Both`, declared,
  registered after `player_control`, so it overwrites the intent `player_control` wrote for the hero) computes from
  `PlayerInput`, `CharacterMotion` and the previous step's `CharacterBody`: facing (`Transform` rotation from yaw),
  `desiredVelocity.xz` (the old ground / air acceleration towards the run or walk speed, from `CharacterMotion::velocity`,
  the hero's own commanded horizontal velocity, C5b), the jump (buffer and coyote time from `CharacterMotion`, grounded = `ground == OnGround`) as
  `jumpSpeed`, `gravityFactor = parameters.gravity / |physics gravity|`, doubled while rising without the jump bit, and
  the landing (`landingSpeed` from the vertical speed of the previous step when `ground` becomes `OnGround`).
- `CharacterMotion` version 2: without `grounded` (now `CharacterBody::ground`), `velocity` kept as the commanded
  horizontal velocity (C5b), with `fallSpeed` (the last vertical speed in the air); migration drops `grounded`. The renderer's motion cache and the GUI read velocity
  and ground state from `CharacterBody` (`OwnerAuthoritative`, so remote heroes animate as before).
- `PlatformerDemo::input` / `reachedGoal` take `{position, grounded}` instead of a `CharacterController`; the ledge
  test keeps `Level::supportHeight`.
- Collision: `platformerWorldSetup` gains `collisionAssets`: one asset per level ("platformer/level0",
  "platformer/level1") of box parts from `Level::boxes` (integer centre and half extents on the 1/1024 m grid),
  placed with `addStatic(space, name, 0, identity)`. Space 0's template sets `floorPlane = false`; the cellar keeps its
  plane (its floor box's top is at y = 0).
- Shown in the demo: a short staircase (four 0.2 m steps) and a 30-degree ramp on the start island next to the start
  (S29a; the demo route does not use them; open question 4), three pushable crates (`Collider` box, `RigidBody`
  dynamic 20 kg, `RenderInstance "platformer/crate"`, host-owned, spawned by `spawnDoors`' sibling `spawnCrates`) on
  the start island (S29b; with `--coop` the client's hero pushes them through `PushImpulse`).
- Scenarios: the existing eight keep their checks with re-recorded numbers (the goal time, the cellar stays and
  entries; `main.cpp`'s `kSoloCellarSteps` / `kCoopCellarSteps` re-pinned from the logs); new `climbs_the_stairs`
  (S29a: the hero walks up the staircase, ends on the top step, never `OnSteepGround`), `heroes_push_each_other`
  (S29a: Risk 7; across peers in the network variants once S29b's proxies exist, before that host-side only) and `pushes_a_crate` (S29b: the
  default peer's hero walks into a crate; the crate moves at least 1 m on the host; in the network variants through
  `PushImpulse`). `DemoRunner` is retuned only if it no longer reaches the goal.

### `host_step` (S29a; `tests/test_engine_host_step_benchmark.cpp`)

The §17.7 definition, headless, no game: a streaming world on the prototype hook at 1 m (as the streaming benchmark,
`TerrainTestHooks`), 4 islands 2 km apart; 8 host-owned players (peer 0, two per island; S32's clients move 7 of them off the host, so the
S29 number is an upper bound of the host's character cost) as characters (`characterCapsule`, run speed 6.5
m/s) scripted on circles of 150 m (islands 0-2, centred at (4, 4), (6, 4), (4, 6) km of an 8 km space) and, in island
3, both side by side on a straight line at 30 m/s from (6, 6) km towards +x +z for 1.8 km (the streaming stress; they
stay one island and never come within 2 km of another); island 0 holds 50 terrain-edited chunks (one crater per chunk with
`editTerrain` before the measurement; their colliders patched), 30 container entities (dynamic 1 m boxes with a test
`Container` component of 32 item IDs, `HostReliable`, resting) and 20 NPCs (host-owned characters with a test wander
system: a new seeded target every 4 s within 40 m, `world.random()`). World worker threads 4, the asynchronous
streaming pool with 2 workers, profiling on. **Full** (`SAIGA_HOST_STEP_BENCHMARK=full`): 3600 steps paced at 60 Hz
after the players' residency is completed, the first 300 excluded; prints and writes `benchmark_host_step.json` (the
working directory): `build`, `cpu`, `threads`, `steps`, `step_ms {median, p95, max}`, the parts (`physics/sync`,
`physics/update`, `physics/characters`, `physics/writeback`, `streaming`, `simulation`, step start, `tick`,
`behaviour`), `islands`, `characters`, `bodies`, `streaming_stalls`, `mover_holds`, resident chunks. Asserts 0
streaming stalls in the full form (the stage's acceptance with the step time within §17.10's 4 ms, reported), only
correctness in CI. `mover_holds > 0` is expected and reported (island 3's characters at 30 m/s on 1 m terrain wait for
collider deliveries; a hold is not a stall). **CI**: 2 islands, 4 players, 5 edited chunks, 5 containers, 4 NPCs, scaled radii (the streaming
test setup), 60 steps unpaced (about 0.3 s).

## Out of scope

- S32: snapshot rate and interest (proxies on a 20 Hz buffer), loss and reordering (`PushImpulse` is unreliable: a lost
  push is lost), push aggregation and rate limits, quantization options of `CharacterBody`, validating owner poses
  against the owner's character (no server-side reconciliation: movement stays owner-authoritative, §13.3).
- Proxies of child bodies; proxies or characters standing on another client's character; a pose relative to a moving
  platform in owner states (a client character riding a host platform is seen on the host at the owner's pose, which
  follows the platform's interpolated past: documented).
- The ground impulse of a client character standing on a host dynamic body (Jolt's `mass * g * dt` on the ground body,
  `CharacterVirtual.cpp:1479-1488`, happens only on the host for host-owned characters).
- Crouching / shape changes in place (`SetShape`), swimming, flying, ladders, root motion; a cheaper mover than the
  kinematic one; character animation in the engine (the platformer's stays cosmetic).
- Contact events of characters against the world (C6); the chunk-border contact listener of S28 Risk 4.
- `raycast` ignoring an entity (S35's camera collision adds it).

## Tests

New binaries (all inside `if (MODULE_ENGINE)`, `saiga_test(... "saiga_engine")`; no GPU; expected times alone):

- `tests/test_engine_character.cpp` (S29a, ~0.5 s; flat physics setups and one 2 m hook chunk;
  `tests/character_test_setup.h` with `spawnCharacter`, the test stair and ramp assets):
  `CharacterBody.CreatedOnTheOwner` (a host-owned character has a `CharacterVirtual` and no S28 body; a client-owned
  one has the forced-kinematic body with layer `Character` on the host and a `CharacterVirtual` on the owning client,
  whose presence `RigidBody` is `Dynamic`: C2's host-only type check), `RefusedSetups` (child, `Dynamic`
  `RigidBody`, triangle mesh, trigger, invalid settings: no character, one log line each), `IntentToVelocity` (C5:
  desired horizontal velocity reached in one step on flat ground, y ignored, a jump's apex `v^2 / 2g` within 2 %,
  `gravityFactor`), `GroundStateWrittenBack` (in air, on ground, on a 60-degree ramp `OnSteepGround`, `groundEntity`
  on a kinematic platform), `StairsAndSlopes` (0.3 m steps climbed with `stepHeight` 0.4, a 0.6 m step blocks, a
  40-degree ramp walked up, a 60-degree ramp not), `RidesKinematicPlatform` (carried within 1 cm over 60 steps),
  `GameMoveAndTeleport` (C10), `ExternalVelocityDecays` (a horizontal `externalVelocity` moves the character and decays),
  `CeilingStopsJump`, `WallBlocksVelocity` (C5b), `CentredShapeSupport` (a centred sphere character against a wall is
  not `OnGround`; C4's supporting plane), `CollideWithCharactersChanged` (the flag flipped at run time: the simple list
  and the forced body's layer follow), `ArrivalHoldsCharacter` (an S24 arrival with a `CharacterBody` player: held,
  then placed), `IdleWritesNothing` (C8: a resting character's `Transform` block and `CharacterBody` stay
  unmarked over 60 steps), `HeldOnMissingColliders` (an asynchronous streaming world with a latched hook, as S28's
  `DeliveredWithPriorDeltas`: no movement and no gravity until the chunk is delivered, `moverHolds` counted),
  `SaveLoadRecreates` (a save right after the load equals; velocity and ground state continue within tolerance),
  `UnloadAndReload` (`unloadNow`: the character goes and comes back), `MovesBetweenSpaces` (recreated in the other
  system, lands on the floor), `CharacterVsCharacter` (two NPCs walking into each other stop or push; with
  `collideWithCharacters` false they pass), `PushesDynamicBox` (host: a 20 kg box moves, at most `maxStrength * dt` per
  step), `BoxHitsCharacter` (`ContactEvent {character, box}` reaches both objects; the box bounces), `EntersTrigger` (a
  host-owned character's inner body and a client-owned character's forced body enter a `Trigger` sensor: `ContactEvent`
  on the host), `TerrainRaisedUnderCharacter` (an S22 edit raises the ground under a standing character: it ends on
  top, never below; a collider chunk dropped and rebuilt under it holds it, C9), `OnlyCharactersUpdate` (a world whose
  only physics entities are characters still updates; C4b), `InnerBodyOverflow` (`maxBodies` full: no character,
  `overflows` counted, created after a body is removed), `FloorPlaneOff` (C12: a character falls below 0), `KinematicMoverSkipsCharacterBody`, `OwnerImpulseHostCharacter`
  (C15 host half: a vertical and a horizontal impulse, the horizontal one moves the character sideways over several
  steps), `ThreadCountIndependent` (C7: 120 steps of 10 characters among 30 boxes at 1 and 3 threads: equal
  `world.hash()`).
- `tests/test_engine_character_scenarios.cpp` (S29a, extended in S29b; ~1 s; `runScenarios` with every variant: plain,
  repeat with `varyThreads` and `compareSchedules`, save/load without `strictContinuation`, `HostClient`,
  `HostClientDelay`, `HostClientAsync`; each at most 240 steps; players through the test helper `spawnCharacterPlayer(world, position, peer)` in `character_test_setup.h` (it
  spawns with `Player`, `PlayerInput`, `CharacterIntent` and the character components; `ScenarioWorld::spawnPlayer`'s
  initial-components overload is the game-object one and adds no `CharacterIntent`), so the network variants run the
  character on the client):
  S29a: `character_walks_and_stops` (on hook terrain; within 5 cm of the scripted end), `character_falls_and_lands`,
  `character_climbs_stairs` (a setup static staircase), `character_slides_on_steep_ramp`, `character_jumps_onto_ledge`,
  `character_crosses_chunk_border` (Risk 3: the speed loss across the border bounded by a recorded tolerance),
  `npc_knocked_back` (a horizontal `ownerImpulse` on a host-owned NPC; in the network variants the NPC is the host's),
  `character_waits_for_colliders` (streaming setup: never below the terrain, never moved on a chunk without colliders),
  `character_uses_space_link` (into the enclosed test space and back; lands on its floor), `npc_wanders` (a host-owned
  NPC with the wander system; equal in every variant); S29b: `client_pushes_box` (the default peer's character pushes a
  host box at least 1 m; in the network variants through `PushImpulse` (`pushesApplied > 0`, `pushesRejected == 0`),
  the box's speed never above the character's + 1 m/s: the C14 double push bounded), `character_rides_platform` (a
  host kinematic platform moved by a test system; the character stays on it within 0.1 m; on the client through the
  proxy's derived velocity), `characters_block_each_other` (a host NPC and the default peer's character walk into each
  other and stop apart; on the client through the NPC's proxy), `character_pushes_character` (the default peer's
  character walks into a standing host NPC and pushes it at least 1 m; and a walking host NPC pushes the standing
  default peer's character at least 1 m; in the network variants across peers through the proxy and the forced body), `box_hits_client_character` (a host box thrown at the
  default peer's character bounces; `ContactEvent` on the host), `owner_impulse_launches_character` (C15: in the network
  variants through `OwnerCommand` `kImpulse`; a horizontal and a vertical impulse).
- `tests/test_engine_character_net.cpp` (S29b, ~0.5 s; a host and a client over loopback, `tests/world_net_test_setup.h`
  style): `ProxyWithinRadius` (created inside `clientPhysicsRadius`, kept within the 16 m hysteresis, removed beyond),
  `ProxyOnRenderPoseTimeline` (the proxy's pose equals the entity's `RenderPose` of the same step; velocity from two
  peeks; a snap gives zero velocity), `ProxyOfStillBody` (a root that never moved: proxy at its `Transform`),
  `ProxyFollowsSpaceChange` (the remote entity changes space: the proxy is removed and recreated in the new space when
  within the radius), `ColliderChangeReachesClient` (a host `Collider` change: the owning client's character and a
  proxy get the new shape), `ClientDropsOnResync` (a host load / Resync while a client character and proxies exist:
  dropped and recreated), `TriggerHasNoProxy`, `PeekHasNoSideEffects` (`peek` then `sample` equals `sample` alone),
  `ClientCentresNarrowed` (a client builds no colliders around replicated bodies outside its radius),
  `PushImpulseValidated` (a push from a non-owner, for a character body, a far point, a point far from the character,
  a normal of length 1000, a velocity far above the character's, an owner `CharacterBody` with NaN `maxStrength`, NaN:
  rejected and counted; a frozen dynamic body: ignored; a static or kinematic target: ignored, counted in `pushesIgnored`; a valid
  one applied with Jolt's clamp against the present body; repeated pushes of one host step collapse to one),
  `PushOnLightBody` (a 1 kg box pushed for 60 steps never moves faster than the character + 0.5 m/s: the relative
  speed against the present body limits it), `ClientPushOff` (`clientPush` false: none sent, a crafted
  one rejected), `OwnerImpulseClientCharacter` (after an `ownerTeleport` (counter != 0): velocity on the owner after the command, the
  counter unchanged, the owner's states still accepted by the host),
  `OwnerImpulseRefusesOtherClientRoots` (death test; replaces `test_engine_physics.cpp:448-450`).
- `tests/test_engine_host_step_benchmark.cpp` (S29a, non-gating, ~0.3 s quick; C18).

Changed tests: `test_engine_save` (`SaveFormat.EngineSchemaIsCommitted` after the schema regeneration),
`test_engine_world` and `test_engine_scheduler` (the phase-5 registration list and levels with `character_physics`;
`character_move`'s declared access), `test_engine_physics` (the layer table; the `ownerImpulse` death test moves to the
net binary in S29b; `PhysicsLint` covers the new sources), `test_engine_physics_benchmark` (C: the character step,
below), `test_engine_world_api` / `test_engine_app` (`world_status.physics` keys), `test_engine_replication` (S29b:
`OwnerCommand` version 3 round trip), `test_engine_world_net` (S29b: the narrowed client centres; measured, P12's
non-streaming client test updated). The streaming and network binaries are measured before and after (client bodies
and the narrowed centres change their work) and must stay within their AGENTS.md budgets.

CI: every test above runs in all three jobs (no Vulkan driver needed); the gtest XML skip check applies. The
platformer scenarios are local (games are not tested in CI): `./build/samples/games/game_platformer --scenarios`.

## Benchmarks (R-TEST-2)

- Before / after S29a and S29b: `test_engine_ecs_benchmark` full (the idle step with the new system; an empty
  `character_physics` must not add measurable time to the 10^6-entity idle step), `SAIGA_STREAMING_BENCHMARK=full`
  (0 stalls; its players are kinematic-mover players, so the change is the physics system's), `SAIGA_PHYSICS_BENCHMARK=
  full` with the new `CharacterStep` part (10, 100 and 1000 characters walking on a 2 m height field with 100 boxes:
  per-character mover cost in us, and idle characters; the O(n²) of `CharacterVsCharacterCollisionSimple` (every
  character's query walks the space's list) is reported at 1000; if it dominates, the follow-up is a per-character
  list from the spatial grid, not part of S29), `ProxyStep` (a client with 100 and 1000 moving proxies: placement and
  the churn rebuilds), `SAIGA_HOST_STEP_BENCHMARK=full` (the acceptance).
- `test_engine_net_benchmark` before and after: `CharacterBody` (~160 bytes, settings resent with the state) per
  moving character per step; the bytes go into Results.
- Expected per-character cost: tens of microseconds (an `ExtendedUpdate` is a few shape casts); `host_step`'s 28
  characters should cost well below 1 ms of the 4 ms step budget. The release recipe of AGENTS.md (`build-bench`) is
  used; the result goes into Results with the CPU (the §17.10 reference CPU is not available: "reported, the target
  open" as for the other host budgets).

## Done when

- S29a: the character unit tests and scenarios pass in CI in every variant, incl. host + client with delay 0 and 2 and
  asynchronous stepping; every binary within its budget; `host_step` full run without clients: 0 streaming stalls,
  step time reported against §17.10's 4 ms (local); the platformer demo runs on `CharacterVirtual`: its scenarios pass
  in every variant, `--demo`, `--demo --cellar` and `--coop --demo` screenshots reviewed (local).
- S29b: the proxy and push tests and the network character scenarios pass in CI; `game_platformer --scenarios` incl.
  `pushes_a_crate` passes; a `--coop --demo` screenshot with a crate pushed by the client's hero reviewed (local).
- `docs/engine_design.md` and `AGENTS.md` updated (below).

## Verification

```shell
# CI recipe (AGENTS.md "Build (Linux)")
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DSAIGA_BUILD_SAMPLES=OFF -DSAIGA_ARCHNATIVE=OFF \
  -DSAIGA_WRITE_PROJECT_DIR_TO_HEADER=ON -DSAIGA_WARNINGS_AS_ERRORS=ON
cmake --build build --parallel -- -k 0
(cd build && ctest --output-on-failure --parallel 4)
./build/tests/test_engine_character --gtest_print_time=1        # and the other new binaries
# schema (same commit as the CharacterBody registration):
SAIGA_UPDATE_GOLDEN=1 ./build/tests/test_engine_save --gtest_filter='SaveFormat.EngineSchemaIsCommitted'
# Clang with samples and SAIGA_CONTENT_UBSAN=ON (the games compile; the CI recipe above builds no samples)
CC=clang-19 CXX=clang++-19 cmake -S . -B build-clang -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DSAIGA_BUILD_SAMPLES=ON -DSAIGA_ARCHNATIVE=OFF -DSAIGA_WRITE_PROJECT_DIR_TO_HEADER=ON -DSAIGA_WARNINGS_AS_ERRORS=ON \
  -DSAIGA_CONTENT_UBSAN=ON
cmake --build build-clang --parallel -- -k 0
# games (local, headless), from the samples build:
./build-clang/samples/games/game_platformer --scenarios
SAIGA_SCREENSHOT=/tmp/platformer.png ./build-clang/samples/games/game_platformer --demo --headless
SAIGA_SCREENSHOT=/tmp/cellar.png ./build-clang/samples/games/game_platformer --demo --cellar --headless
SAIGA_SCREENSHOT=/tmp/platformer_coop.png ./build-clang/samples/games/game_platformer --coop --demo --headless
./build-clang/samples/games/game_racing --scenarios; ./build-clang/samples/games/game_flight --scenarios   # unchanged games
# benchmarks: the AGENTS.md bench recipe with -DSAIGA_BUILD_TESTS=ON, then
SAIGA_HOST_STEP_BENCHMARK=full ./build-bench/tests/test_engine_host_step_benchmark
SAIGA_PHYSICS_BENCHMARK=full ./build-bench/tests/test_engine_physics_benchmark
```

## Implementation steps

S29a (each step builds and passes the tests that exist at that point):

1. **Components.** `components/CharacterBody.h`, `EngineIds.h` (`CharacterBody` after `WheeledVehicle`),
   `EngineComponents.cpp` (`OwnerAuthoritative`), `CharacterIntent.h` (`jumpSpeed`), schema regeneration (same commit).
2. **Characters in the physics world.** `physics/internal/CharacterBodies.h`, `physics/CharacterBodies.cpp`
   (create / remove / recreate, settings, the simple collision lists), `internal/SpaceSystem.h/.cpp` (`CharacterInner`,
   `CharacterPassThrough`, `objectLayerOf`, the filters, the client churn of moved inner bodies), `BodySync.cpp` (`consumeLog`, `createMarked`'s character branch, layer `Character` for forced bodies of
   characters), `PhysicsSystem.cpp` (contacts of inner bodies), `PhysicsWorldImpl.h`, `PhysicsWorld.h/.cpp`
   (`hasCharacter`, `dropAllBodies`), `CollisionSet.cpp` (characters as centres), C4b's gates and tables;
   `tests/character_test_setup.h` (`spawnCharacter`, the stair and ramp assets); tests `CreatedOnTheOwner`,
   `RefusedSetups`, `BoxHitsCharacter`, `OnlyCharactersUpdate`, `InnerBodyOverflow`.
3. **The mover.** `characterPhysicsSystem` in `CharacterBodies.cpp`, `physics/Systems.h`, registration in
   `world/TransformSystem.cpp` after `physics`; `gameplay/CharacterMoveSystem.cpp` (skip `CharacterBody`; declared
   `reads<CharacterBody>()`); holds; write-back; `PhysicsTypes.h` statistics; `api/WorldApi.cpp`,
   `app/EngineAppDebugUi.cpp`; the unit tests of the mover (all but `FloorPlaneOff` and `OwnerImpulseHostCharacter`;
   `ExternalVelocityDecays` writes `externalVelocity` directly).
4. **Floor plane and `ownerImpulse`.** `world/SpaceTemplate.h`, `physics/CollisionAssets.cpp` (`collisionHash`),
   `PhysicsWorld.cpp` (C12); `world/World.cpp` (C15 host half); tests `FloorPlaneOff`, `OwnerImpulseHostCharacter`.
5. **Scenarios and benchmarks.** `tests/test_engine_character_scenarios.cpp`,
   `tests/test_engine_physics_benchmark.cpp` (`CharacterStep`), `tests/test_engine_host_step_benchmark.cpp`,
   `tests/CMakeLists.txt`; measure the affected binaries; the full benchmarks.
6. **Platformer.** `samples/games/platformer/{PlatformerWorld.h, PlatformerWorld.cpp, PlatformerDemo.h,
   PlatformerDemo.cpp, PlatformerRender.cpp, Level.h, Level.cpp, main.cpp}` (removed: `CharacterController.h/.cpp`;
   `CharacterParameters` moves to `PlatformerWorld.h` or its own `CharacterParameters.h`),
   `data/platformer/character_parameters.json`; scenarios re-recorded, screenshots.
7. **Docs** for S29a (design doc, AGENTS.md), Results (S29a).

S29b:

8. **Proxies.** `world/SpaceTemplate.h` (`clientPhysicsRadius`, validation), `tools/ScenarioWorld.cpp` (128 m),
   `net/InterpolationSystem.h/.cpp` (`peek`), `physics/Proxies.cpp` (+ `internal/Proxies.h`), `CollisionSet.cpp`
   (client centres), `BodySync.cpp`; `tests/test_engine_character_net.cpp` (proxy tests); measure `test_engine_world_net`.
9. **Pushing.** `net/NetIds.h` (`PushImpulse`), `net/EngineMessages.h/.cpp` (message, handler), `world/World.h`
   (`clientPush`), `physics/CharacterPush.cpp` (listener, sending, the host queue and Jolt's formula); push tests.
10. **`ownerImpulse`.** `net/EngineMessages.h` (`OwnerCommand` 3), `net/Replication.cpp` (send and apply),
    `world/World.cpp`; tests; `tests/test_engine_physics.cpp` (death test moved).
11. **Scenarios and the platformer's crates.** The S29b scenarios; `samples/games/platformer/` (`spawnCrates`, the
    crate mesh, `pushes_a_crate`); screenshots; benchmarks re-run; docs; Results (S29b).

## Files

New (S29a): `src/saiga/engine/components/CharacterBody.h`, `src/saiga/engine/physics/CharacterBodies.cpp`,
`src/saiga/engine/physics/internal/CharacterBodies.h`, `tests/test_engine_character.cpp`,
`tests/test_engine_character_scenarios.cpp`, `tests/character_test_setup.h`,
`tests/test_engine_host_step_benchmark.cpp`. (S29b): `src/saiga/engine/physics/Proxies.cpp`,
`src/saiga/engine/physics/CharacterPush.cpp`, `src/saiga/engine/physics/internal/Proxies.h`,
`tests/test_engine_character_net.cpp`.

Changed (S29a): `src/saiga/engine/components/{EngineIds.h, EngineComponents.cpp, CharacterIntent.h}`,
`src/saiga/engine/gameplay/CharacterMoveSystem.cpp`, `src/saiga/engine/physics/{Systems.h, PhysicsTypes.h,
PhysicsWorld.h, PhysicsWorld.cpp, BodySync.cpp, PhysicsSystem.cpp, PhysicsQueries.cpp, SpaceSystem.cpp}`,
`physics/{CollisionSet.cpp, CollisionAssets.cpp}`, `physics/internal/{PhysicsWorldImpl.h, SpaceSystem.h}`,
`src/saiga/engine/world/{SpaceTemplate.h, World.cpp, TransformSystem.cpp}`, `src/saiga/engine/gameplay/PlayerControlSystem.cpp`, `src/saiga/engine/net/NetSchema.cpp`, `src/saiga/engine/api/WorldApi.cpp`,
`src/saiga/engine/app/EngineAppDebugUi.cpp`, `data/tests/engine/schema.json`, `tests/CMakeLists.txt`, the changed
tests above, `samples/games/platformer/*` (above), `data/platformer/character_parameters.json`,
`docs/engine_design.md`, `AGENTS.md`. (S29b): `src/saiga/engine/net/{NetIds.h, EngineMessages.h, EngineMessages.cpp,
Replication.cpp, InterpolationSystem.h, InterpolationSystem.cpp}`, `src/saiga/engine/world/{World.h, World.cpp,
SpaceTemplate.h}`, `src/saiga/engine/tools/ScenarioWorld.cpp`, `src/saiga/engine/physics/{CollisionSet.cpp,
BodySync.cpp, PhysicsSystem.cpp, PhysicsTypes.h, PhysicsWorld.h, PhysicsWorld.cpp, CharacterBodies.cpp, SpaceSystem.cpp}`,
`physics/internal/{PhysicsWorldImpl.h, SpaceSystem.h}`, `src/saiga/engine/api/WorldApi.cpp`,
`src/saiga/engine/net/JoinMessages.h/.cpp` (`kProtocolVersion` 5, `clientPush` in `JoinAccept` / `Resync`),
`samples/games/platformer/{PlatformerWorld.h,
PlatformerWorld.cpp, main.cpp}`, tests, docs.

## Risks

1. **The platformer's feel and its demo route** (C17): a capsule slides off ledges a box stood on by a corner; the
   runner's jump points (0.6 m look-ahead, `PlatformerDemo`) may miss. Mitigation: re-record; retune the runner's
   look-ahead or waypoints; if the capsule fails the route, a cylinder hero (open question 2).
2. **Idle drift**: if `ExtendedUpdate` moves a resting character by tiny amounts each step, C8's 1e-6 m write epsilon
   hides it from `Transform`; `IdleWritesNothing` checks it. If Jolt's position drifts beyond it (penetration recovery
   against a height field), the fallback is skipping the update of a supported character with zero intent, zero ground
   velocity and no `Moving` body within its bounds + 0.1 m (one broad-phase query).
3. **Chunk borders and compound seams**: a character walking across a height-field border may snag on the edge of the
   next chunk (S28 Risk 4; Jolt's edge removal works within one body). `character_crosses_chunk_border` measures the
   speed loss; `mHitReductionCosMaxAngle` and the stair walk usually hide a shared edge with no height step. Mitigation
   if it snags: the S28 follow-up contact listener (drop contacts whose normal deviates from the face normal at chunk
   borders), applied in `OnContactValidate` of the character listener.
4. **The double push on the host** (C14): a client's character pushes a host box both by impulses and by its
   kinematic body at the owner's pose; the box may be shoved faster than the character walks. The impulse is computed
   against the present body (self-limiting), and `client_pushes_box` bounds the box's speed; mitigation: the host's forced body of a client-owned character skips `Moving` dynamic bodies
   while `clientPush` is on (a body filter), so only impulses push.
5. **Proxy lag**: clients collide with remote bodies' 100 ms past (the interpolation delay); a fast host box can pass
   through a client character on the client's screen. Accepted (S32 tunes the delay); documented.
6. **Test speed**: characters on clients and proxies add work to every host + client variant of the existing scenarios
   that have bodies (the physics scenarios); measured in steps 5 and 8.
7. **Heroes blocking the demo route** (user decision 7): in `--coop --demo` the client's hero spawns next to the demo
   runner; if both stand in the runner's path the runner is blocked. Mitigation: the client's hero spawns and idles
   off the route (beside the start, 2 m to the side), checked by the existing co-op scenarios with re-recorded numbers;
   the platformer scenario `heroes_push_each_other` (the default peer's hero walks into the idle second hero and
   pushes it at least 1 m, in every variant) shows the feature.

## Open questions for the user

1. **`host_step`'s form** (C18): a headless benchmark binary `test_engine_host_step_benchmark` with
   `SAIGA_HOST_STEP_BENCHMARK=full` (recommended: engine-only, the pattern of the streaming / save / ECS benchmarks,
   S32 adds its loopback clients in the same process) instead of a game's `--benchmark host_step` (no game has a
   streaming world with islands, NPCs and containers; `game_world` is not streaming). The §22 row and §17.7 are amended
   accordingly.
2. **The hero's shape** (C17): a capsule r 0.35 m, 1.8 m (recommended: Jolt's tested character shape, smooth on steps
   and slopes) instead of a cylinder (flat bottom: closer to the old box on ledges) or the old box.
3. **Platformer numbers**: the demo runner's 7.25 s goal time, the cellar stays and the `--cellar` pre-simulation
   steps are re-recorded (recommended, as for racing in S28b; the runner is retuned only if it fails the route).
4. **Platformer demo additions**: a staircase and a ramp on the start island (S29a) and three pushable crates (S29b)
   to show stairs, slopes and client pushing (recommended; small, off the demo route) or a pure port without new
   level content.

5. **The kinematic mover stays** (C3): `character_move` remains the phase-4 mover for entities without
   `CharacterBody` (the scenario players of the streaming, spaces and network tests), and the design's sentence that
   it moves to `Phase::Physics` in S29 is dropped (recommended) instead of porting every test player to `CharacterVirtual`.
6. **`PushImpulse`'s wire form** (C14): `{character, body, localPoint, normal, characterVelocity}` with the impulse
   finished on the host (recommended: the client does not know the body's mass), instead of the design's `{body,
   impulse, point}`; `RigidBody` stays unreplicated. The host validates a unit normal, the contact's proximity to the
   character's owner pose and the owner's `CharacterBody` values, and computes against the present body.
7. **Decided (2026-12-11): co-op heroes block and push each other** (C6, C17): `collideWithCharacters` true for the
   platformer's heroes; pushing across peers through Jolt's moving-contact rule (C6).
8. **Horizontal knockback** (C5): `ownerImpulse` and the game move characters sideways through a decaying
   `externalVelocity` (recommended) or impulses on characters are vertical only and knockback is game policy.

9. **Risk 4's mitigation decided after measuring** (recommended): the host's forced body of a client-owned character
   keeps shoving dynamic bodies; only if `client_pushes_box` shows a double push beyond its bound does it skip `Moving`
   dynamic bodies while `clientPush` is on.

## User decisions (2026-12-11)

Questions 1-6, 8 and 9: the recommendations are accepted. Question 7: co-op heroes block and push each other
(`collideWithCharacters` true; C6, C17, Risk 7).

## Design-doc amendments (R-DOC-2, with the implementation)

- **§3**: rows "Characters (S29a)" and "Proxies and pushing (S29b)" with their files.
- **§7.9**: `WorldConfig::clientPush` [exists: S29b]; `SpaceTemplate::clientPhysicsRadius` [exists: S29b] with
  `ScenarioWorld`'s 128 m; `floorPlane` [exists: S29a].
- **§7.10**: `ownerImpulse` [exists: S28 host-owned bodies; S29 characters, client-owned through `OwnerCommand`].
- **§8.2**: `character_physics` after `physics` in phase 5 (exclusive); the comment "From S29 the system is registered
  in Phase::Physics ..." becomes: `character_move` stays the kinematic mover in phase 4 for entities without
  `CharacterBody` (C3). **§8.6**: characters in the repeat variant (C7).
- **§9.3**: `CharacterIntent` gains `jumpSpeed`; the velocity rule (C5); the kinematic mover's paragraph: skips
  `CharacterBody`; `ContactEvent`: inner bodies produce events with dynamic bodies, character-vs-world contacts are not
  events (C6).
- **§11** "Characters": as implemented: `CharacterBody` (fields, `OwnerAuthoritative`), the mover in phase 5 after the
  update on the owner (not "this is characterMoveSystem"), the layers `Character` / `CharacterInner` and the simple
  character collision (C6), holds (C9), save/load (C11), `characterCapsule`; "Clients": proxies as C13 (the `peek`,
  derived velocities, no `Update` on clients, roots only, the narrowed collision sets, the hysteresis); "Pushing": the
  message as C14 (`localPoint`, `normal`, `characterVelocity` instead of `impulse`, the host's validation and formula,
  the layers `CharacterInner` / `CharacterPassThrough`, the kept kinematic
  shove); [planned: S29] → [exists: S29a / S29b].
- **§12.3**: the mover hold covers the physics mover (C9); **§12.4**: `floorPlane`.
- **Line 986** (`CharacterIntent` / the mover sentence), **line 2468** (`RigidBody` "`Replicate::Never` until S29":
  it stays `Never`; proxies use its presence only, C2/C13), **line 2864** and **line 3415** (the S29 references of
  §12.3 and §13.3): amended as C3, C13 and C15 decide.
- **§13.3**: `OwnerCommand` version 3 with `kImpulse` (no teleport counter; `kProtocolVersion` 5 in S29b); the host's view of a client-owned
  character (forced-kinematic body, layer `Character`). **§13.4**: `PushImpulse` in the message list (S29b);
  `InterpolationBuffer::peek`.
- **§17.2**: `clientPhysicsRadius = 128` [exists]; **§17.7**: `host_step` as C18 (binary, quick / full forms, the JSON
  keys) and the physics benchmark's `CharacterStep`; **§17.10**: the measured `host_step` (reported, reference CPU
  open); **§17.11**: the new binaries.
- **§18.4**: the platformer's table row and the transitional table (`CharacterController` → `CharacterVirtual`
  [done: S29]); the replication table (`CharacterBody` `OwnerAuthoritative`, `CharacterMotion` v2); the level as
  collision assets, no floor plane outdoors, stairs / ramp / crates.
- **§22**: row S29 status (done, the parts) and its acceptance wording for `host_step` (C18).

## AGENTS.md changes

- Repository layout, `engine/`: `physics/` gains `CharacterBodies` (S29a: `CharacterBody` on `CharacterVirtual`, the
  `character_physics` mover), `Proxies`, `CharacterPush` (S29b); `components/` lists `CharacterBody`; the test files.
- Test speed: budget lines for `test_engine_character` (0.5 s), `test_engine_character_scenarios` (1 s),
  `test_engine_character_net` (0.5 s), `test_engine_host_step_benchmark` (0.3 s quick); changed budgets if a measured
  binary moves.
- Benchmarks: `SAIGA_HOST_STEP_BENCHMARK=full ./build-bench/tests/test_engine_host_step_benchmark`; the physics
  benchmark's character part.
- Game engine: the platformer on `CharacterVirtual` (S29), its stairs, ramp and crates, `--coop` pushing.
- The test count (109 + the new binaries).

## Results (S29a)

S29a (plan steps 1-7) is implemented on `stage-s29`. Measurements on the 24-thread desktop (Intel Core Ultra 9 275HX;
GCC RelWithDebInfo with asserts for the tests, the CI recipe with `SAIGA_WARNINGS_AS_ERRORS`; the games and a second
build from Clang 19 with samples; the benchmarks from a release build without asserts, `build-bench`).

**Commits**: the component and the schema (step 1); the characters in the physics world and the mover in one commit
(steps 2 and 3 share `CharacterBodies.cpp`); floor plane and `ownerImpulse` (step 4); scenarios and benchmarks (step
5); the platformer (step 6); docs (step 7).

**Tests** (alone, wall clock incl. process start, best of three): `test_engine_character` 0.09 s (29 tests),
`test_engine_character_scenarios` 0.43 s (10 scenarios x 6 variants), `test_engine_host_step_benchmark` 0.13 s (quick
form). Before / after S29a (the base `5f2f28607` built with the same recipe): `test_engine_physics` 0.32 / 0.32 s,
`test_engine_physics_scenarios` 0.44 / 0.44 s, `test_engine_physics_terrain` 0.38 / 0.38 s,
`test_engine_physics_content` 0.28 / 0.28 s, `test_engine_physics_benchmark` 0.20 / 0.32 s (+ `CharacterStep`),
`test_engine_streaming` 1.68 / 1.69 s, `test_engine_streaming_scenarios` 0.74 / 0.75 s, `test_engine_world_net` 1.09 /
1.09 s, `test_engine_replication` 0.09 / 0.10 s, `test_engine_net` 0.04 / 0.04 s, `test_engine_app` 10.97 / 11.00 s
(above its 8.5 s budget on this machine already at the base: not changed by S29a). Full `ctest --parallel 4` (GCC):
128 of 128 pass. Game scenarios (Clang build): `game_platformer` 66 passed (11 scenarios x 6 variants),
`game_racing` 24, `game_flight` 39.

**Benchmarks**: `host_step` full (release): 3300 measured steps paced at 60 Hz, step median 2.05 ms, p95 2.40 ms, max
3.51 ms (§17.10's 4 ms: within, reported), **0 streaming stalls**, 28 characters, 30 bodies, 366 resident chunks, 4
islands; parts (median / p95): `physics/characters` 0.88 / 1.12 ms (about 31 us per character on 1 m terrain: more
than the plan's "well below 1 ms" estimate at p95), `physics/update` 0.09 / 0.14 ms, `physics/sync` 0.02 ms,
`streaming` 0.89 / 1.00 ms, `simulation` 0.006 / 0.11 ms. `mover_holds` 0 (the plan expected holds of island 3's
characters at 30 m/s; the collider deliveries kept up). `CharacterStep` (release, 4 threads, 2 m height field, 100
boxes; mover median per step): 10 walking 0.035 ms (3.5 us each), idle 0.027 ms; 100 walking 0.68 ms (6.8 us), idle
0.53 ms (5.2 us); 1000 walking 37.9 ms (37.9 us), idle 29.1 ms: the O(n^2) of `CharacterVsCharacterCollisionSimple`
dominates at 1000 (the follow-up, a per-character list from the spatial grid, is not part of S29). The net benchmark
(quick form) is unchanged (no characters in it); a moving character adds its `CharacterBody` (about 190 bytes raw) to
the owner state per step (not measured separately). The ECS benchmark was not re-run in full (the new system returns at
once without characters).

**Platformer (re-recorded)**: the demo runner's goal 7.25 s (unchanged; the runner needed no retuning), the cellar
entry 33 / stay 270 steps (solo) and entry 67 / stay 270 (HostClientDelay): `kSoloCellarSteps` 108 and
`kCoopCellarSteps` 142 unchanged. `heroes_push_each_other`: 1.75 m in the single-world variants, 6.6 m in the network
variants (the host's forced body of the client's hero shoves the idle hero). Screenshots (headless): `--demo` the hero
running on the thin platform ("speed 6.2 m/s, on the ground"), `--demo --cellar` the hero jumping between the cellar's
platforms, `--coop --demo` both heroes on the same platform: on the client they overlap (no proxies before S29b; on the
host they block and push).

**Deviations from the plan:**

1. **C5b's write-back is split by the contact's kind** instead of the full projection `v -= min(0, v . n) n`: a
   walkable floor stops the fall (`v.y >= contact v.y`), a surface facing down stops the rise, and walls, steep slopes
   and ceilings remove the horizontal speed into them (relative to the contact's velocity; also from
   `externalVelocity`). With the full projection the horizontal intent into the 60-degree ramp became rising speed that
   the next update started with, and the character climbed the ramp (`StairsAndSlopes`).
2. **Supporting plane**: the bottom is Jolt's local bounds plus the shape's centre of mass (Jolt's local bounds are
   relative to the centre of mass; without it every capsule was `NotSupported`).
3. **Terrain raised under a character** (`TerrainRaisedUnderCharacter`): after a terrain change of its space a
   character whose feet are below the new surface is lifted onto it before its next update (a 1.5 m raise left the
   capsule inside the height field and it fell out below by 6.7 m). The test's second part (a dropped and rebuilt
   collider chunk) is not tested; holds cover it (C9).
4. **`Collider::layer` `Character` without `CharacterBody`** counts as `Auto` (a static body stays `NonMoving`) instead
   of always `Moving`.
5. **Character IDs** by entity index (`CharacterID(index + 1)`, deterministic) instead of Jolt's global counter.
6. **`IntentToVelocity`**: the apex is compared with the discrete `v^2 / 2g - v dt / 2` within 2 % (the semi-implicit
   step lies 3 % below `v^2 / 2g`).
7. **`PushesDynamicBox`**: Jolt applies the clamped impulse per contact solve, several times per update: the bound is
   `4 maxStrength dt` per step (measured 3.1x); with `maxStrength` 0 the box does not move (the inner body never
   penetrates).
8. **`BoxHitsCharacter`** drops a 50 kg box onto the character's head: a light thrown box is stopped by the character's
   own impulses, and the character is pushed ahead of a fast one (Jolt's moving-contact rule), so neither touched the
   inner body.
9. **`IdleWritesNothing`** checks the changed list and the `CharacterBody` values (`Registry::blockMarked` is private).
   The kinematic mover now iterates a const `Transform` and takes the writable one only when it writes (a writable
   view marks every block it visits).
10. **Scenario checks read the owner's world**: the host's copy of a client-owned pose is extrapolated up to 6 steps
    (§13.4), so a falling client character dipped below the terrain there. `character_crosses_chunk_border` measured
    no snag (the slowest velocity over the border 5.0 m/s, highest y 8.8 mm); its tolerance is 4.5 m/s and 2 cm.
11. **`PhysicsStats`** gains only `characters` and `characterHolds` (S29b adds the proxy and push counters); a held
    character keeps an unconsumed `jumpSpeed`; `ownerImpulse` on a host character writes `CharacterBody` at once.
12. **Platformer**: the new scenario `coop_runners_reach_the_goal` (Risk 7: `--coop --demo` runs the host's runner and
    the client's pilot hero on the route at once; both reach the goal, the runner never falls, in every variant);
    `climbs_the_stairs` walks (2.5 m/s) onto the landing; `heroes_push_each_other` walks 3.3 s. `CharacterParameters`
    moved to its own `CharacterParameters.h` (with `CharacterInput` and the animation's `CharacterState`); the demo's
    stairs rise along +x right of the start (x 1.5-3.1, z -4.5..-2.5), the ramp (`LevelRamp`, drawn as a wedge, a
    convex hull part) at x 1.5-4.5, z -1..0.6.

**Not verified**: MSVC (no Windows machine; CI checks it); the windowed games (headless screenshots only); the
`ColliderChangeReachesClient` path of C4 is implemented (the client's `Collider` change recreates its character) but
its test is S29b's.

### Local review round 1 (S29a)

- Idle characters crept down walkable slopes (Jolt projects gravity onto the ground): the mover installs the sample's
  contact listener (no sliding without intent on non-moving walkable ground); `IdleWritesNothing` now also on a
  30-degree ramp and on hook terrain; `character_walks_and_stops` checks 1 mm instead of 5 cm.
- A character collided with the solid kinematic bodies of its own subtree: a body filter skips them
  (`IgnoresOwnChildBodies`).
- An overflowed character was retried every step after any removal: the freed flag is taken once per step, after the
  log (`InnerBodyOverflow` with two characters).
- The mover walks the character table: a missing `CharacterIntent` is a zero intent (`MovesWithoutIntent`); frozen,
  held and invalid characters get a zero Jolt velocity (others read it as the contact's velocity); a frozen character
  moved to another space leaves the old one at once.
- Tests for C2's client-owned role (`RefusedClientOwnedType`) and C6b's layer (`CharacterLayerWithoutCharacterBody`);
  `std::numeric_limits` instead of `INFINITY`.
- Platformer: `HeroBase::onLoad` adds the character components (saves from before S29a); only a new jump is written
  into `jumpSpeed` (the mover consumes it).

### Local review round 2 (S29a)

- `externalVelocity` decayed exponentially and never reached zero: after a knockback an idle character slid down slopes
  and wrote its `CharacterBody` every step for minutes. Below 1 mm/s it is zero (`IdleWritesNothing`, ramp after a
  knockback).
- A terrain edit lifted every character of the space whose feet were below the surface: only characters over the
  edited samples are checked (`TerrainLiftOnlyUnderTheEdit`).
- The mover's contact listener is set only around the update.

### CodeRabbit round 1 (S29a, #133)

20 findings, all fixed: the mover applies space transfers (only with valid settings), the pass-through flags and the
zero Jolt velocity of frozen or invalid characters before any character moves; a non-finite position is refused and
the Transform restored; a removed ground body refreshes the contacts before the velocity is chosen; the commanded
velocity is clamped to `kMaxCharacterSpeed` (500 m/s) and `chunksAround` clamps before the integer conversion; the
terrain lift applies only over the edited area at the mover's position; `ownerImpulse` refuses results whose vertical speed or horizontal knockback exceeds 500 m/s (each part separately)
and checks presence before the declared access (as `PhysicsWorld::velocity` does); a valid `Collider` after a rejected
one recreates the character; clients count their active characters; the platformer adds the character components of
an old save's hero in its first tick (`onLoad` may not change saved components) and renders only heroes with a
`CharacterBody`; the Engine tab's physics line is two lines; docs (the held jump, S29a's client pass-through, the
samples build in Verification). Tests: `TransferWaitsForValidSettings`, `NonFinitePositionRestored`,
`RemovedPlatformCarriesNothing`, `HugeIntentClamped`, `OwnerImpulseRefusesOverflow`, `ClientCountsActiveCharacters`.

### CodeRabbit round 2 (S29a, #133)

7 findings, all fixed: the speed clamp scales by the largest component first (the norm of 1e200 overflowed);
a transfer waits for a finite position too; the pre-pass zeroes the Jolt velocity of characters held at their position
(a hold only at the step's endpoint is known in the character's own turn); pending terrain edits are kept as separate
rectangles; the platformer adds an old save's character components once per tick (`restart()` adds them itself);
docs (pass-through is for character movers; the impulse limit per part). Tests: `HugeIntentClamped` with 1e200,
`TransferWaitsForFinitePosition`. Follow-up: the demo runner's restart after the goal also queued the components
twice; the upgrade now runs after every restart branch (platformer scenario `old_save_runner_restarts_once`).

## Results (S29b)

S29b (plan steps 8-11) is implemented on `stage-s29b` (stacked on `stage-s29`). Same machine and builds as S29a (GCC
RelWithDebInfo with asserts and `SAIGA_WARNINGS_AS_ERRORS` for the tests; Clang 19 with samples for the games; the
benchmarks from `build-bench`, release without asserts).

**Commits**: proxies, `peek`, the narrowed client collision sets (step 8); `PushImpulse`, `clientPush`, protocol 5 (step
9); `OwnerCommand` 3 `kImpulse` (step 10); the network character scenarios with `CharacterBody::moveVelocity`; no
extrapolation of client-owned characters on the host; the platformer's crates and `pushes_a_crate`; `ProxyStep`; docs
(step 11).

**Tests** (alone, wall clock incl. process start, best of three): `test_engine_character_net` 0.06 s (14 tests),
`test_engine_character_scenarios` 0.63 s (16 scenarios x 6 variants; 0.43 s in S29a with 10), `test_engine_character`
0.09 s, `test_engine_world_net` 1.09 s (1.09 s before), `test_engine_replication` 0.10 s, `test_engine_physics` 0.32 s,
`test_engine_physics_scenarios` 0.41 s, `test_engine_physics_terrain` 0.37 s, `test_engine_physics_content` 0.28 s,
`test_engine_physics_benchmark` 0.33 s (+ `ProxyStep`), `test_engine_streaming` 1.68 s, `test_engine_streaming_scenarios`
0.74 s, `test_engine_host_step_benchmark` 0.13 s: every binary within its budget. Full `ctest --parallel 4` (GCC): 129 of
129 pass. Game scenarios (Clang build): `game_platformer` 72 passed (12 scenarios x 6 variants), `game_racing` 24,
`game_flight` 39.

**Benchmarks** (release): `host_step` full: step median 2.20 ms, p95 3.20 ms, max 3.74 ms (S29a: 2.05 / 2.40 / 3.51;
`physics/characters` 0.95 ms median against 0.88 ms: the `moveVelocity` write-back; run-to-run noise of the paced run is
of the same order), 0 streaming stalls, 0 mover holds. `CharacterStep` unchanged (10 / 100 / 1000 walking: 4.0 / 6.7 /
37.4 us per character). `ProxyStep`: a client among 100 moving host bodies 0.029 ms per client physics step (the sync
with the proxies 0.019 ms), 1000: 0.275 ms (0.192 ms); the client's broad phase is rebuilt once per step at both (the
churn of 64 moved bodies is reached). A walking character's `CharacterBody` is 186 bytes encoded (Transform 39), sent in
its owner state when it changes; `moveVelocity` adds a `Vec3`. `test_engine_net_benchmark` has no characters, its paths
are unchanged by S29b (after: 10^4 small messages 1.93 ms per step, snapshots of 10^4 moving entities: host 3.82 ms,
client 2.33 ms, 84 KB per step).

**Push distances** (the scenario logs): `heroes_push_each_other` 1.75 m in the single-world variants, 1.77 / 2.73 /
2.13 m with a client (delay 0 / 2 / asynchronous; S29a without proxies: 6.6 m: Risk 4's over-shove is gone).
`client_pushes_box` (10 kg, 2.5 m/s, 2 s): 3.5 m and at most 2.40 m/s in one world, 2.4-3.4 m and at most 2.53 m/s with a
client (bound: the character's 2.5 + 1 m/s). `character_pushes_character` (2.5 s at 2.5 m/s): the player pushes the NPC
2.4 m and the NPC the player 3.2 m in one world; 1.5-2.3 m and 1.3-1.8 m across peers. `character_rides_platform`: the
largest drift 0 / 0.05 / 0.17 / 0.09 m (single world / delay 0 / 2 / asynchronous). Platformer `pushes_a_crate` (20 kg,
the hero walking): 1.59 m in one world (Jolt's pushes), 1.59-1.70 m with a client, at most 2.56 m/s.
`Push.OnLightBody` (1 kg at 3 m/s): at most 3.94 m/s (the box tips; a host character's own Jolt pushes: 2.90 m/s).

**Deviations from the plan:**

1. **`CharacterBody::moveVelocity`** (new field of the unreleased component, version 1 kept; `schema.json`
   regenerated): the velocity the mover commanded in the last update. C6's "the forced body moved with `MoveKinematic`
   carries the velocity" and C13's derived proxy velocities do not push across peers: a character blocked by the other
   one's representation does not move, so neither does its body or proxy, and Jolt does not push a resting character
   with a moving plane at contact distance 0 (it solves the floor first and stops at the velocity reversal; found with
   prints in `SolveConstraints`). After the update the host's body of a client-owned character and every client's
   proxy of a character carry `moveVelocity` and lie one step ahead along its horizontal part (penetrating, as a local
   character's own update would); the host restores the body's pose before its next update. Raycasts see such a body
   or proxy up to `v · dt` ahead.
2. **`PushImpulse`'s velocity bound** is 2x the host's copy of `moveVelocity` + 1 m/s, not the copy's `velocity`: the
   written-back velocity has no part into the contacts (S29a C5b), so a character blocked by the box it pushes has
   none and every push was rejected.
3. **Risk 4 (decision 9) measured and resolved without the forced-body filter**: the host extrapolated the owner pose up
   to 6 steps, and the extrapolated body ran into the crate that blocked the client's hero on its owner (54 m/s with a
   delayed client in `pushes_a_crate`). Client-owned characters are no longer extrapolated on the host (§13.4; their
   pushes are `PushImpulse`). The filter would also have let thrown boxes pass client characters on the host
   (`box_hits_client_character`).
4. **Push strength**: the host applies one clamped impulse per host step and (peer, character, body); Jolt applies its
   clamp per contact solve (S29a deviation 7: about 3x). With the default `maxStrength` 100 N a client could not move a
   20 kg box on a 0.5-friction floor (98 N). `client_pushes_box` uses 10 kg; the platformer's crates are 20 kg with
   friction 0.3 and the hero has `maxStrength` 300 N (an asynchronous client sends fewer pushes per host step).
5. **Proxy centres**: the client's own players and its own characters (the plan names the player roots).
6. **`InterpolationBuffer::peek`** has an optional `counter` output and the buffer `newestStep()` (the snap and the dry
   test of the velocity); `PhysicsWorld::proxyPose` is a test accessor.
7. **Scenario bounds**: `character_rides_platform` 0.05 m in one world and 0.2 m with a client (plan 0.1 m; measured
   0.17 m with delay 2: the client's clock slews by up to 1/8 host step per step while the proxy's velocity is per host
   step); `character_pushes_character` runs 2.5 s per direction.
8. **`Push.Validated`** has no frozen-body case (it needs a streaming world; frozen, held, static and kinematic share
   the `effectiveType` check, static and kinematic are tested).
9. **`ownerImpulse` on a client-owned character before its spawn** is dropped with a log line (no command can reach the
   owner yet).
10. **Platformer**: the crates are off the demo route; the crate route (route 2, `DemoWaypoint::walk`) takes the
    co-op client's demo pilot through the first crate at walking speed, then aside and over the level (a running hero
    shoved the crate off the island); `--crates` pre-simulates the co-op demo for 100 steps, to the push, instead of the usual pre-simulation.
11. `kProtocolVersion` 5 landed with `PushImpulse` (step 9), `OwnerCommand` 3 in step 10.

**Screenshots** (headless): `--coop --demo`: the client's hero in the air between the first platforms, the host's
runner beside it; `--coop --demo --crates --screenshot-frame 3` (pre-simulated to the push): the client's hero walking behind the first
crate, pushed ahead of the other two.

**Not verified**: MSVC (CI checks it); windowed runs.

### Local review round 1 (S29b)

- The host used the owner's `CharacterBody` bytes unchecked: a `moveVelocity` of 1e300 (inf as float) aborted the
  host in Jolt's assert, and a NaN `moveVelocity` or a huge `maxStrength` let a client launch bodies.
  `validCharacterBody` now bounds `velocity`, `externalVelocity` and `moveVelocity` (finite, at most 500 m/s, Jolt's
  maximum linear velocity) and is applied at every use of the owner's bytes (the host's character body, proxies,
  pushes); the velocity bound of a push is written negated (NaN fails); the host caps the push strength at 1000 N;
  a push's normal must point towards the character (no pulling or lifting). Tests `Push.HugeMoveVelocity`, the new
  cases of `Push.Validated`.
- `moveVelocity` carried the step's gravity, so an idle client character's body on the host never slept: it is now
  published without it (`Push.IdleClientCharacterSleeps`); frozen characters publish none.
- A character proxy kept its owner's `moveVelocity` across a snap (teleport): zero on a snap.
- Proxies are no longer collision-set centres on clients (kinematic, they never touch world colliders; a client near
  many remote bodies built colliders around each) — a deviation from C13.
- `OwnerImpulse.KeepsTheCounter` sends a `kImpulse` with another counter to a real character (the earlier test could
  not tell); the dead lookup in `box_hits_client_character` is gone.
- Not changed: honest clients can see counted rejections when a body or character accelerates between the owner state
  and the push (`pushesRejected` is not a pure "bad client" signal); the plan's +0.5 m/s bound of `Push.OnLightBody` is
  +1 m/s (measured 3.94 m/s at 3 m/s, the box tips); `box_hits_client_character` drops the box on the head instead of
  throwing it (a thrown light box was stopped by the character's own push before touching it).

### Local review round 2 (S29b)

- The proxy range was measured to the body's origin: a large body whose origin lay beyond `clientPhysicsRadius` got no
  proxy while a client's character stood on it. It is measured to the body's bounds (`Proxy.RangeToTheBodysBounds`).
- A downward normal at a point beside the character (above its centre) still lifted a box: an upward push must touch
  the character's top (the new case of `Push.Validated`).
- The host applied the last `moveVelocity` of a client character forever when its owner left (or a save was loaded
  without that client): only while the owner is connected. A stalled but connected client is not detected (S32).
- `Proxy.ProxiesAreNotCentres` guards round 1's narrowing (a proxied body in a chunk beyond the character's prefetch
  radius).
- Not changed: a client-owned character puts no weight on dynamic bodies it stands on (Jolt's `mass · g · dt` on the
  ground body happens only for host-owned characters; the host sees a kinematic body); documented as a limitation.
  Within the 500 m/s bound a client still controls its own character's velocity and with it the push speed (movement
  is owner-authoritative, §13.3; server-side movement validation is S32's).

### After S29a's CodeRabbit round 2 (S29b)

- A character moving at the clamped 500 m/s published a `moveVelocity` slightly above it (the clamp is on the command
  with the step's gravity; `moveVelocity` is without it), which S29b's validation of the owner's bytes refused, so the
  character stopped for good (`HugeIntentClamped` after the rebase). Every written velocity (`velocity`,
  `externalVelocity`, `moveVelocity`) is clamped just below `kMaxCharacterSpeed`.

### CodeRabbit round 1 (S29b, #134)

8 findings, all fixed: `addCharacterImpulse` checks the complete resulting `velocity` (a vertical part on a fast
horizontal velocity was refused by the mover afterwards); a client's `kImpulse` waits (bounded) for a `CharacterBody` that
is still on the State channel; the host stops reapplying the last state of an owner that left and zeroes its character's
`moveVelocity` (observers' proxies pushed with it); the push's top contact uses the collider's own vertical extent (the
bounding radius counted the offset twice) and only a top contact may lift (an oblique normal from beside kept an upward
part); proxy velocities are those of the collider's centre (an offset box turning about the entity had none);
`ScenarioWorld` clamps the implicit default space too; `--crates` pre-simulates to the push (frame-rate independent
screenshot). Tests: see `Push.Validated` (oblique lift), `OwnerImpulse.WaitsForCharacterBody`, `ImpulseBeyondTheLimit`.

### CodeRabbit round 2 (S29b, #134)

16 findings; 13 fixed: proxies skip spaces without a centre before computing bounds and cache a mesh asset's bound;
proxy velocities at the shape's centre of mass (from Jolt's shape, also for meshes); a proxy moved to another space
snaps (no carried command); a teleport is not held back by an impulse waiting for a `CharacterBody` (the impulse is
dropped); characters of a departed owner command no velocity also without an owner record; the push's top contact uses
the posed shape's extent along world up; queued pushes recheck the spaces and drop zero impulses (not counted); pushes
of a `stepNetworkOnly` pass are dropped; `--cellar --crates` is refused; docs; `Proxy.RangeToTheBodysBounds` without
the floor plane. Tests: `OwnerImpulse.DoesNotBlockATeleport`, `Push.ZeroStrengthIsNotApplied`.
Not changed (replied on the PR): an impulse racing a replaced (not added) `CharacterBody` (a component revision in the
command, out of proportion for a corner case: the impulse is overwritten once); a push validated against the owner state
of a later step (accepted: a lost push in the first step of a contact, counted as rejected; the contact usually lasts
longer); the proxy range by the bounding sphere (a conservative coarse test: a long thin body may get a proxy a bit
early, never too late).
