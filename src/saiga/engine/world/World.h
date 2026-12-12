/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "saiga/core/util/assert.h"
#include "saiga/engine/components/EngineIds.h"
#include "saiga/engine/components/Parent.h"
#include "saiga/engine/components/Persistent.h"
#include "saiga/engine/components/RenderInstance.h"
#include "saiga/engine/content/ChunkRecords.h"
#include "saiga/engine/content/ContentRenderSystem.h"
#include "saiga/engine/content/FarCache.h"
#include "saiga/engine/content/FarContentSystem.h"
#include "saiga/engine/core/Hash.h"
#include "saiga/engine/core/JobPool.h"
#include "saiga/engine/core/Profiler.h"
#include "saiga/engine/core/Rng.h"
#include "saiga/engine/data/DataRef.h"
#include "saiga/engine/data/DataStore.h"
#include "saiga/engine/ecs/Registry.h"
#include "saiga/engine/gameplay/ActionList.h"
#include "saiga/engine/gameplay/ClassList.h"
#include "saiga/engine/gameplay/PlayerAction.h"
#include "saiga/engine/gameplay/TickPolicy.h"
#include "saiga/engine/lighting/EnvironmentSetup.h"
#include "saiga/engine/net/MessageList.h"
#include "saiga/engine/net/NetIds.h"
#include "saiga/engine/net/NetOwner.h"
#include "saiga/engine/net/NetSchema.h"
#include "saiga/engine/net/Transport.h"
#include "saiga/engine/physics/CollisionAssets.h"
#include "saiga/engine/physics/PhysicsConfig.h"
#include "saiga/engine/physics/PhysicsWorld.h"
#include "saiga/engine/pieces/PieceTypes.h"
#include "saiga/engine/save/LoadResult.h"
#include "saiga/engine/save/MigrationList.h"
#include "saiga/engine/save/SaveTypes.h"
#include "saiga/engine/streaming/StreamingSettings.h"
#include "saiga/engine/terrain/TerrainEdit.h"
#include "saiga/engine/world/Commands.h"
#include "saiga/engine/world/EventQueues.h"
#include "saiga/engine/world/EventRegistry.h"
#include "saiga/engine/world/Phase.h"
#include "saiga/engine/world/SpaceTemplate.h"
#include "saiga/engine/world/SpatialGrid.h"
#include "saiga/engine/world/StructuralLog.h"
#include "saiga/engine/world/SystemList.h"
#include "saiga/engine/world/SystemSchedule.h"
#include "saiga/engine/world/SystemTask.h"
#include "saiga/export.h"
#include "saiga/vulkan/scene/RenderSceneTypes.h"

#include <algorithm>
#include <array>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <typeinfo>
#include <utility>
#include <vector>

#include <type_traits>
#include <unordered_map>

namespace Saiga
{
namespace Engine
{
class GeneratorList;
class ContentCache;
class GenerationPipeline;
struct GenerationPlans;

class PieceTypeList;
class PieceStore;
struct StampedPiece;
class PieceRenderSystem;
struct PieceStats;
struct PieceEntry;

// The host's chunk sync limits (docs/engine_design.md §13.2; S26, R-MECH-1)
struct NetworkConfig
{
    // The encoded ChunkSnapshot bytes per step, all peers together (D12; at least one snapshot per step)
    size_t chunkSnapshotBytesPerStep = size_t(1) << 20;
    // The per-chunk subscriptions of one peer (a ChunkInterest beyond it is rejected input)
    size_t maxChunksPerPeer = 16384;
    // S27b (H11): the encoded RegionSnapshot bytes per step, all peers together (at least one snapshot per step); the
    // steps between two resends of a subscribed far node whose chunks changed; the far-node subscriptions of one peer
    // (a RegionInterest beyond it is rejected input; in the network schema as maxChunksPerPeer)
    size_t regionSnapshotBytesPerStep = size_t(256) << 10;
    int regionResendSteps             = 30;
    size_t maxRegionsPerPeer          = 4096;
};

// Game policies of a world (R-MECH-1; docs/engine_design.md §7.9). Later stages add their fields.
struct WorldConfig
{
    double stepsPerSecond  = 60;
    int maxStepsPerAdvance = 4;
    TickPolicy ticking;  // §8.4 (S10)
    // RenderPose samples the interpolation buffer this many steps behind the (estimated) host step (§13.4, S16)
    int interpolationDelaySteps = 6;
    // The spaces of the world (§7.9, §12.4; S20), SpaceId = index: an explicit list (R-REG-1). Empty: one default
    // template (flat, no hook: no terrain, D1). Checked by validateSpaceTemplates (fatal in every build)
    std::vector<SpaceTemplate> spaceTemplates;
    // Streaming (§12.3; S24, G1): chunks become resident around the streaming centres (players, StreamingAnchor
    // entities, pending player arrivals), only the entities near players are Simulated, movers hold on missing
    // chunks, arrivals wait for their island. Off (default): every entity is Simulated, nothing is resident and
    // transitions complete in the next step (S23b)
    bool streaming = false;
    // The island limits (§12.3, G14): IslandLimitEvent when the islands of players exceed maxSimulationIslands; with
    // hardIslandLimit requestArrival refuses an arrival that would exceed it
    int maxSimulationIslands = 4;
    bool hardIslandLimit     = false;
    // The host's chunk sync limits (S26)
    NetworkConfig network;
    // S28a: the physics (capacities, gravity, the collider parameters; §11)
    PhysicsConfig physics;
    // S29b (§11 "Pushing", C14): clients push host-owned dynamic bodies with their characters (PushImpulse, validated
    // and finished on the host); false: the host drops every push and clients send none (the host's value reaches them
    // in JoinAccept / Resync)
    bool clientPush = true;
};

struct WorldSetup
{
    uint64_t seed = 1;
    // Threads of the frame JobPool for parallelEach and the parallel schedule, including the calling thread (1: serial)
    int workerThreads = 1;
    // S26c: the declared systems of a level run concurrently on the frame JobPool (with more than 1 thread); false: the
    // serial order (registration order, one system at a time; validation and routing as with the schedule)
    bool parallelSchedule = true;
    WorldConfig config;
    // The game's registration lists; the engine's lists are always registered first
    void (*components)(Registry&)  = nullptr;
    void (*events)(EventRegistry&) = nullptr;
    void (*systems)(SystemList&)   = nullptr;
    void (*classes)(ClassList&)    = nullptr;  // game object classes (S10)
    void (*actions)(ActionList&)   = nullptr;  // player actions and held buttons by name (S13)
    // Network messages (§13.6, S15): the engine's first, then the game's (IDs from 64)
    void (*messages)(MessageList&) = nullptr;
    // The transport to the other peers (not owned; it outlives the world's use of it); null: single player
    Transport* transport = nullptr;
    // Host (default; single player is a host without peers) or Client (S16, §13.1); localPeer must equal
    // transport->localPeer() when a transport is set (the host is peer 0)
    NetRole role      = NetRole::Host;
    uint8_t localPeer = 0;
    // Migrations of changed and removed saved types (§15.2, S11)
    void (*migrations)(MigrationList&) = nullptr;
    // Data files (§14, S11): one JSON file per registered type in dataDirectory, loaded by the constructor (an error
    // stops the program in every build, R-DATA-1). sharedData: an already loaded store of the same types (worlds of
    // one setup, e.g. scenario runs) instead of reading the files
    void (*dataTypes)(DataTypeList&) = nullptr;
    std::string dataDirectory;
    std::shared_ptr<DataStore> sharedData;
    // The content generators (§12.1; S23a): the engine registers FlatGenerator as 0 first; a space template names its
    // generator by ID (SpaceTemplate::generator)
    void (*generators)(GeneratorList&) = nullptr;
    // The cache of generated content (plans, prefabs, chunks; §12.1, S23a): shared by the worlds of a setup like
    // sharedData (null: the world creates its own)
    std::shared_ptr<ContentCache> sharedContent;
    // The far disk cache (S27a, §10.4: FarCache; an empty directory and no file system: memory only) and the budget of
    // the in-memory far bases (set on the content cache)
    FarCacheSetup farCache;
    // The shared store must not be reloaded by this world (reloadData and the reload_data operation fail): the worlds
    // run_scenario creates share the live world's store (S14)
    bool sharedDataReadOnly = false;
    // Times every step, phase, system and command flush and counts entities, objects and updates (Profiler, S10);
    // false: no clock calls
    bool profiling = true;
    // The time of day and the weather (S36, §10.7): enabled makes WorldTime a global and Weather space state
    // (registerEngineComponents); the celestial model and the cloud wind scale (constant after the world exists)
    EnvironmentSetup environment;

    // Registers the meshes and materials by name (World::registerMesh / registerMaterial, §7.9; S19b), called once at
    // the end of the World's construction; build each MeshLods once per process (a static cache of shared_ptr<const
    // MeshLods>), so the many scenario worlds share them
    void (*renderAssets)(World&) = nullptr;
    // S28a (§7.9, §11, P15): the collision assets by name (Collider::mesh; a tier-1 or static-part mesh name with an
    // asset of the same name collides) and the setup statics (addStatic: a level, a track in every World of the setup,
    // never saved), called once at the end of the World's construction after renderAssets (a game builds its assets
    // from its context or data files); validated there (fatal in every build)
    void (*collisionAssets)(CollisionAssetList& list, const World& world) = nullptr;
    // S30 (§12.5): the piece types (tier 1p) by ID from the game's enum (R-REG-1): name, mesh, box, collider, light and
    // state struct; validated after collisionAssets (fatal in every build)
    void (*pieceTypes)(PieceTypeList& list) = nullptr;

    // Constant configuration that is not a data file (a level, a track, a height field; §7.9, S13b): built once per
    // process before the worlds, shared by every world of this setup (scenario runs too), read in configure() and in
    // systems through World::context<T>(). Not state: it is not saved and must not change after a world exists.
    template <class T>
    void setContext(std::shared_ptr<const T> c)
    {
        context     = std::move(c);
        contextType = context ? &typeid(T) : nullptr;
    }
    // A non-const pointer (std::make_shared<Level>()): stored as const
    template <class T>
    void setContext(std::shared_ptr<T> c)
    {
        setContext(std::shared_ptr<const T>(std::move(c)));
    }
    std::shared_ptr<const void> context;
    const std::type_info* contextType = nullptr;
};

/**
 * The simulation (docs/engine_design.md §7.6-§7.10, §8.1-§8.3, §8.6). Owns the Registry and runs fixed steps through
 * the phases of §8.1; the systems of a phase run in registration order and the commands they record are applied after
 * the phase.
 *
 * Structural changes (create, destroy, add, remove):
 * - between steps (setup code, tests, loading, tool handlers) and while commands are applied: immediately;
 * - during a step (systems): as commands, applied at the end of the phase in recording order. create() reserves the
 *   entity and returns it at once; views skip it and get/read/has assert until the command is applied; add on it is
 *   allowed (also a command). Commands on an entity that was destroyed earlier in the same flush are dropped.
 * Every applied change is appended to the structural log. Destroying a parent destroys its descendants (§7.4).
 */
class Replication;
class RenderSink;
class Generator;
struct HookGrassRule;
// S23b: the grass thresholds of a generator's space (TerrainSpace::grassRule): a HookGenerator's exact ones, else the
// generator's grassEditRule converted (none: disabled)
SAIGA_ENGINE_API std::optional<HookGrassRule> grassRuleOf(const Generator& generator);
class ExtractSystem;
class TerrainSystem;
class TerrainEditStore;
class ChunkResidency;
class SimulationSet;
class ChunkStore;
class EntityUnloading;
class SaveDirectory;
class StoredBases;
class StoredBaseConversion;
class GroupLoader;
struct DirectoryLoad;
struct PendingTransition;
struct StagedValues;

class SAIGA_ENGINE_API World
{
   public:
    explicit World(const WorldSetup& setup);
    ~World();
    World(const World&)            = delete;
    World& operator=(const World&) = delete;

    // ---- entities and components (§7.10) -------------------------------------------------------------------------

    Entity create();
    // create() in a space (between steps; the world API's spawn without a class)
    Entity createIn(SpaceId space);
    // A game object of class T at position (spawn: space 0; spawnIn: any space < spaceCount()): Transform, Behaviour
    // and the initial components, then configure() and onSpawn() (§9.2). During a step the entity is reserved and
    // returned at once, the rest happens at the flush; between steps at once. Defined in gameplay/Behaviour.h.
    template <class T, class... C>
    Entity spawn(const Vec3& position, C&&... initial);
    template <class T, class... C>
    Entity spawnIn(SpaceId space, const Vec3& position, C&&... initial);
    // The game object's onDestroy() runs first (children before parents in the cascade). World-state entities cannot
    // be destroyed.
    void destroy(Entity e);
    bool alive(Entity e) const { return reg.alive(e); }

    template <class T, class... A>
    void add(Entity e, A&&... args);
    template <class T>
    void remove(Entity e);
    // Parent is read-only through the World: change it with remove + add (the hierarchy order and the cycle check
    // depend on it)
    template <class T>
    T& get(Entity e)
    {
        static_assert(T::id != ComponentId(EngineComponent::Parent), "Parent: use remove<Parent> and add<Parent>");
        static_assert(T::id != ComponentId(EngineComponent::Persistent), "Persistent is read-only (makePersistent)");
        static_assert(T::id != ComponentId(EngineComponent::NetOwner), "NetOwner is read-only (setOwner)");
        static_assert(T::id != ComponentId(EngineComponent::RenderInstance),
                      "RenderInstance is read-only (setRenderMesh)");
        return reg.get<T>(e);
    }
    template <class T>
    T* tryGet(Entity e)
    {
        static_assert(T::id != ComponentId(EngineComponent::Parent), "Parent: use remove<Parent> and add<Parent>");
        static_assert(T::id != ComponentId(EngineComponent::Persistent), "Persistent is read-only (makePersistent)");
        static_assert(T::id != ComponentId(EngineComponent::NetOwner), "NetOwner is read-only (setOwner)");
        static_assert(T::id != ComponentId(EngineComponent::RenderInstance),
                      "RenderInstance is read-only (setRenderMesh)");
        return reg.tryGet<T>(e);
    }
    template <class T>
    const T& read(Entity e) const
    {
        return reg.read<T>(e);
    }
    template <class T>
    const T* tryRead(Entity e) const
    {
        return reg.tryRead<T>(e);
    }
    template <class T>
    bool has(Entity e) const
    {
        return reg.has<T>(e);
    }
    // In phases 2-5 only Simulated entities (§12.3); viewAll: all alive entities
    template <class... C>
    View<C...> view()
    {
        static_assert(parentReadOnly<C...>(),
                      "Parent, Persistent, NetOwner and RenderInstance in a view must be const (Parent: remove and "
                      "add; Persistent: makePersistent; NetOwner: setOwner; RenderInstance: setRenderMesh)");
        return reg.view<C...>(simulatedOnly(phase) ? Registry::kSimulated : 0);
    }
    template <class... C>
    View<C...> viewAll()
    {
        static_assert(parentReadOnly<C...>(),
                      "Parent, Persistent, NetOwner and RenderInstance in a view must be const (Parent: remove and "
                      "add; Persistent: makePersistent; NetOwner: setOwner; RenderInstance: setRenderMesh)");
        return reg.view<C...>(0);
    }
    template <class... C>
    static ComponentMask mask()
    {
        return Registry::mask<C...>();
    }

    EventQueues events;

    // ---- gameplay (§7.8, §9.3, §9.6) ------------------------------------------------------------------------------

    // A one-shot player action: delivered on the host as ActionEvent, readable in the next step, in (peer, sequence)
    // order, exactly once. The player must be alive and have a Player component. On a client the player must be owned
    // by this peer: the action is sent to the host as a PlayerAction message (S16).
    void queueAction(const PlayerAction& action);

    // ---- network messages (§13.6; S15) ---------------------------------------------------------------------------

    // Cumulative counts of the world's message traffic (not reset by aborted steps)
    struct NetStats
    {
        uint64_t messagesIn = 0, messagesOut = 0, bytesIn = 0, bytesOut = 0;
        uint64_t rejected                 = 0;  // malformed packets, unknown IDs, payloads that do not decode
        uint64_t handlerExceptions        = 0;
        uint64_t droppedOnLoad            = 0;  // outbox entries a load discarded
        uint64_t droppedDuringObjectStart = 0;  // sends from configure / onLoad of a load
        // S22, S26: received terrain parts or tombstones whose sequence skipped one (logged, counted, not applied: the
        // chunk is re-requested; a bug on a lossless transport)
        uint64_t modificationGaps = 0;
        // S26: JoinRequests the host rejected; messages not sent because the peer was not admitted (host) or this
        // client had not joined; chunks this client re-requested (a gap or a queue overflow)
        uint64_t joinsRejected = 0, droppedNotJoined = 0, chunkRerequests = 0;
    };
    // A registered message to a peer: encoded at once into the outbox (flushed after phase 8, or at once between steps
    // outside a batching scope). An unregistered type, no transport or the own peer stop the program in every build.
    template <class M>
    void send(uint8_t peer, const M& message)
    {
        const MessageList::Entry* e = messages.find(M::id);
        if (!e || e->raw || e->name != M::name)
            SAIGA_EXIT_ERROR(std::string("World::send: the message ") + M::name + " is not registered");
        std::vector<uint8_t> payload;
        std::string error;
        if (!toBytes(message, payload, &error)) SAIGA_EXIT_ERROR(std::string("World::send ") + M::name + ": " + error);
        enqueueMessage(peer, *e, std::move(payload));
    }
    // A raw message (MessageList::addRaw): the size is checked before the buffer is read
    void sendRaw(uint8_t peer, MessageId id, const uint8_t* data, size_t size);
    // Sends the outbox now (coalesced into packets per peer, channel and reliability)
    void flushOutbox();
    // Sends between steps are batched while a scope is open (world API calls, step listener dispatch, loads) and
    // flushed when the outermost closes
    void beginSendBatch() { sendBatchDepth++; }
    void endSendBatch();
    Transport* transport() const { return net; }
    const MessageList& messageList() const { return messages; }
    // The admitted peers (S26, D13: the host accepted the peer's JoinRequest; a client lists the host once it joined);
    // the peers admitted / disconnected in the last receive (kept until a step completes)
    const std::vector<uint8_t>& connectedPeers() const { return peers; }
    const std::vector<uint8_t>& peersJoined() const { return joined; }
    const std::vector<uint8_t>& peersLeft() const { return left; }
    const NetStats& netStats() const { return netCounts; }
    // The network schema of this world (S26, D4; built at the end of the construction, constant) and its hash
    const NetSchema& netSchema() const { return schemaOfNet; }
    uint64_t netSchemaHash() const { return schemaHashOfNet; }
    // The handshake (S26, §13.2): Local for a host or without transport; a client is Joining until the host's
    // JoinAccept (Joined) or JoinReject / a failed adoption of the host's generation (Rejected, joinRejection() names
    // the reason; for a schema the differing sections)
    JoinState joinState() const { return joinStateValue; }
    const std::string& joinRejection() const { return joinRejectionText; }
    // S26 (D18): the chunk's modification state is the host's: always on the host; on a client the chunk is Synced
    // (its snapshot applied)
    bool chunkSynced(const ChunkId& chunk) const;
    // The role of this world (WorldSetup::role, localPeer; S16)
    uint8_t localPeer() const { return selfPeer; }
    bool isHost() const { return role == NetRole::Host; }
    NetRole netRole() const { return role; }
    // The entities whose root is owned by peer (R-NET-2, §13.3): NetOwner of the root, peer 0 (the host) without one.
    // One lookup per entity in a cached owner table (rebuilt after a Parent or NetOwner change and after a load). As
    // view() otherwise (Simulated in phases 2-5).
    template <class... C>
    View<C...> ownedBy(uint8_t peer)
    {
        static_assert(parentReadOnly<C...>(),
                      "Parent, Persistent, NetOwner and RenderInstance in a view must be const (remove and add, "
                      "makePersistent, setOwner, setRenderMesh)");
        return reg.ownedView<C...>(simulatedOnly(phase) ? Registry::kSimulated : 0, ownerTable, peer);
    }
    // The owner of the entity's root (0: the host)
    uint8_t ownerOf(Entity e) const
    {
        if (ownerCacheDirty) rebuildOwnerCacheChecked();
        return e.index < ownerCache.size() ? ownerCache[e.index] : uint8_t(0);
    }
    // Host: the owner of a replicated root (and its subtree), before the entity's spawn was sent (asserted); no
    // transfer later (§13.3). A Player's Player.peer must equal peer. Peer 0 is the host.
    void setOwner(Entity root, uint8_t peer);
    // Host: a teleport of a root. Before its spawn or for a host-owned entity a plain Transform::teleport; for a
    // spawned client-owned entity the pose is applied here too and sent to the owner as an OwnerCommand with the
    // incremented command counter (owner states with an older counter are dropped, §13.3). moveToSpace with the
    // root's current space.
    void ownerTeleport(Entity root, const Vec3& position, const Quat& rotation);
    // Moves a root and its descendants to `space` at the pose (§7.4; S21): a teleport (no interpolation; the spatial
    // grid, ticking, the extract and the replication follow). Applied at once, between steps and during a step (a
    // space change is a pose write, not a structural change). The descendants take the space at once and their poses
    // in phase 6. On the host, for a spawned client-owned root, the pose is applied here and sent to the owner as an
    // OwnerCommand with the space and the incremented command counter. The same space is a plain teleport. Asserts a
    // dead or reserved entity, a child, a state entity, an unknown space, a call inside parallelEach and, on a client,
    // a replicated entity (R-NET-2). S25: into an unloaded space during a step, the move is deferred to the phase's
    // flush together with the space's load (a root destroyed meanwhile is not moved).
    void moveToSpace(Entity e, SpaceId space, const Vec3& position, const Quat& rotation);
    // Host: starts a transition of a root (a player, a vehicle, ...) to the link's SpaceLink target at its arrival pose
    // (copied now; §12.4, S21): an arrival (requestArrival's rules, S24) with the link. Between steps applied at once,
    // during a step a command (the flush drops it with a log line if the entity died, got a parent or a
    // PendingTransition meanwhile). Asserts on a client, a dead or reserved entity, a child, a state entity, a dead
    // link or one without SpaceLink; refused with a log line and false (every build): a target that is not a space, an
    // entity that already has a PendingTransition (the first request wins), the hard island limit.
    bool requestTransition(Entity e, Entity link);
    // Engine messages only (receive, owner poses without extrapolation, phase 6's transform system, replication and
    // owner state, the flush): no game systems, listeners, actions or events; the step index and the transform flags
    // do not change (end-of-scenario sync, §17.3)
    void stepNetworkOnly();
    // Replication state (engine-internal; S16)
    Replication& replication()
    {
        exclusiveOnly("replication");
        return *repl;
    }
    const Replication& replication() const { return *repl; }
    // World-state components (registerGlobal) on the world-state entity, space-state components (registerSpaceState)
    // on the space-state entity of the space (one per space, S21). A component that is not registered as global or
    // space state asserts.
    // S26c: in a declared system the component is checked as usual, plus the resource Globals (read)
    template <class T>
    T& global()
    {
        checkResource(SystemResource::Globals, false, "global");
        return reg.get<T>(globalEntity<T>());
    }
    template <class T>
    const T& readGlobal() const
    {
        checkResource(SystemResource::Globals, false, "readGlobal");
        return reg.read<T>(const_cast<World*>(this)->globalEntity<T>());
    }
    template <class T>
    T& spaceState(SpaceId space)
    {
        checkResource(SystemResource::Globals, false, "spaceState");
        return reg.get<T>(spaceStateEntityOf<T>(space));
    }
    template <class T>
    const T& readSpaceState(SpaceId space) const
    {
        checkResource(SystemResource::Globals, false, "readSpaceState");
        return reg.read<T>(const_cast<World*>(this)->spaceStateEntityOf<T>(space));
    }
    // The world-state entity (Entity{} if no global component is registered) and the space-state entity of a space
    Entity worldStateEntity() const { return worldState; }
    Entity spaceStateEntity(SpaceId space) const { return space < spaceStates.size() ? spaceStates[space] : Entity{}; }
    // A referable ID that survives saving (§9.6): the existing one, or the next value of the world's counter (the
    // Persistent component is added at once between steps, at the flush during a step)
    PersistentId makePersistent(Entity e);
    // The alive entity with this ID, Entity{} otherwise
    Entity resolve(PersistentId id) const;

    // ---- spatial queries (§9.5) ----------------------------------------------------------------------------------

    // The alive entities of the space within radius of center (Euclidean distance, boundary included) that have all
    // components of mask, sorted by entity index (deterministic). Positions as of the last phase 6: an entity moved
    // since is found at its old position, one created since is not found until then; destroyed entities are never
    // returned. Reserved entities are not found. Allowed in parallelEach (reads only).
    std::vector<Entity> queryRadius(SpaceId space, const Vec3& center, double radius,
                                    const ComponentMask& mask = ComponentMask()) const;
    // The same into out (cleared first; allocates only if out's capacity is smaller than the result)
    void queryRadius(SpaceId space, const Vec3& center, double radius, const ComponentMask& mask,
                     std::vector<Entity>& out) const;

    // ---- spaces and terrain (§7.9, §7.10, §12.2; S20) -------------------------------------------------------------

    // The template of a space (WorldConfig::spaceTemplates, or the flat default); asserts an unknown space
    const SpaceTemplate& spaceTemplate(SpaceId space) const;
    // The number of spaces: one per space instance of the plans (SpaceId = instance index, §12.1; S23a: a template can
    // have several instances, e.g. one per site)
    size_t spaceCount() const;
    // The seed of a space: WorldSetup::seed for space 0, hashCombine(seed, index) for index >= 1 (§12.1, §12.4)
    uint64_t spaceSeed(SpaceId space) const;
    // The exact terrain surface height at (x, z) in metres (§12.2): x and z clamped to the space, the integer heights
    // of the base grid interpolated along the (0,0)-(1,1) diagonal; the same value whether or not a tile is resident
    // (R-DET-1). 0 for a space without terrain (a hook-less open world, an enclosed space's floor plane until S23 /
    // S28). Const and thread safe (parallelEach)
    double terrainHeight(SpaceId space, double x, double z) const;
    // A sample of the space's base grid with the terrain edits (§12.2; S22): clampTerrainHeight(base + delta), the base
    // from TerrainSystem::sample (a resident level-0 tile or the height source), the delta 0 where nothing was edited.
    // Never allocates; const and thread safe (parallelEach)
    int32_t terrainSample(SpaceId space, int64_t i, int64_t k) const;
    // The terrain modification state (tests, tools, the visual path; read-only)
    const TerrainEditStore& terrainEdits() const
    {
        checkResource(SystemResource::Terrain, false, "terrainEdits");
        return *terrainEditStore;
    }
    // Engine-internal: the mutable state (the edit path, the replication's handlers, loads; store tests)
    TerrainEditStore& terrainEditsForUpdate()
    {
        exclusiveOnly("terrainEditsForUpdate");
        return *terrainEditStore;
    }
    // Host: terraforms a space with a brush (§12.2; S22). The space must exist and be an open world (with or without a
    // height hook: base 0 without one, D1) and the brush must pass validateBrush for it; the role, the space and the
    // brush are checked at the call (also during a step, before anything is recorded): a violation stops the program
    // in every build. During a step a command (the brush copied), applied at the phase flush in recording order;
    // between steps at once. Not inside parallelEach (R-PAR-1). In a load's configure / onLoad: std::logic_error (the
    // loader reports it as the hook's error)
    void editTerrain(SpaceId space, const TerrainBrush& brush);
    // The checks of editTerrain without stopping: false with the error (the world API)
    bool checkTerrainEdit(SpaceId space, const TerrainBrush& brush, std::string* error) const;
    // The in-step terrain changes whose TerrainEditedEvents are not emitted yet (global sample boxes, application
    // order): those of the running step plus the kept ones of aborted steps; empty between steps unless a step aborted
    const std::vector<TerrainChange>& pendingTerrainChanges() const { return terrainChanges; }
    // Engine-internal: the single function every applied terrain change goes through (a host edit: one call per
    // edit; a client message: one per message; a Resync clear and loads: per chunk). Records the change for the
    // TerrainEditedEvent (emitted at once between steps, listed inside a step; load: no event) and feeds the visual
    // dirty queue (S22 step 8)
    void onTerrainChanged(SpaceId space, const SampleRect& box, bool load = false);
    // Engine-internal: capacity for n more in-step changes (an edit's or a message's reserve step)
    void reserveTerrainChange(size_t n = 1)
    {
        // Geometric growth (an exact reserve would reallocate on every edit of a batch)
        if (terrainChanges.capacity() - terrainChanges.size() < n)
            terrainChanges.reserve(std::max(2 * terrainChanges.capacity(), terrainChanges.size() + n));
    }
    // How much of the visual data around camera within radius is resident and sent (E8; S21): the one readiness the app
    // reads (its loading screen). In S21 the terrain's (TerrainSystem::readiness: the fraction of the desired tiles
    // plus the pyramid that have been sent, 0 while the pyramid is not, 1 for a space without terrain; monotone only
    // for a fixed camera); S23b adds the content sets, S27a the far nodes (the installed fraction of the desired nodes
    // within the radius)
    double spaceReadiness(SpaceId space, const Vec3& camera, double radius) const;
    // ---- content generation (§12.1, §15.3; S23a) ------------------------------------------------------------------

    // The content generators by GeneratorId
    const GeneratorList& generators() const;
    // The generation pipeline: the pinned versions, the plans of every space, heights, chunk content, stamp lists
    const GenerationPipeline& generation() const { return *pipeline; }
    // WorldSetup::seed (D11: the seed is part of the setup)
    uint64_t generationSeed() const { return setupSeed; }
    // E6: the space's generator has terrain (terrain and sea drawn and streamed, terrainHeight from it)
    bool spaceHasTerrain(SpaceId space) const;
    // Client (S23a, S26): the host's generation info could not be adopted (JoinState::Rejected; the host + client
    // variants fail on it) / it was adopted (the plans equal the host's)
    bool generationMismatch() const { return generationMismatchFlag; }
    bool generationChecked() const { return generationCheckedFlag; }
    // Engine-internal (S26): other plans of the same space table replace the current ones (a host load's commit, a
    // client's adoption of the host's pins): the plans, the terrain sources, the content sets and the residency
    void replaceGeneration(GenerationPlans&& plans);
    // GENR, the generation info of JoinAccept / Resync (S26) and the generation part of hash(): a non-legacy generator
    // or chunk records (§15.1, S23a)
    bool writesGenerationState() const;
    // The chunk records (state: the placement version and the tombstones per recorded chunk, the host's stamped chunks)
    const ChunkRecords& contentRecords() const { return *chunkRecords; }
    ChunkRecords& contentRecordsForUpdate()
    {
        exclusiveOnly("contentRecordsForUpdate");
        return *chunkRecords;
    }
    // S23b: the effective record of a chunk (§12.1): its record, else {the space's current placement version, no
    // tombstones} (equal on host and clients: a client adopts the host's pins, S26)
    uint16_t effectivePlacementVersion(const ChunkId& chunk) const;
    ChunkRecord effectiveRecord(const ChunkId& chunk) const;
    // S23b: the one notification of every record writer after it changed a record (created, removed, version changed,
    // keys added or removed): host tombstones and tombstone-on-edit, stamping, the client's record messages and Resync,
    // a host load's commit. Forwards to the content render sets and the grass masks
    void onRecordChanged(const ChunkId& chunk);
    // Host: tombstones one generated tier-1 instance (§12.5; S23b). Checked at the call in every build, also during a
    // step (SAIGA_EXIT_ERROR, as editTerrain): the role, the space, the chunk range, the slot, the counter and that the
    // key names an accepted, not excluded instance at the chunk's effective placement version (generated
    // synchronously through the cache). Between steps at once; during a step a command applied at the phase flush;
    // not inside parallelEach. Idempotent: a tombstoned key changes nothing (no sequence, message or notification)
    void tombstone(ChunkId chunk, InstanceKey key);
    // The checks of tombstone without stopping: false with the error (the world API)
    bool checkTombstone(ChunkId chunk, InstanceKey key, std::string* error) const;
    bool isTombstoned(ChunkId chunk, InstanceKey key) const;
    // The exact position of a tier-1 instance (§12.2; S23b; generates the chunk's placement synchronously):
    // ReSnapOnEdit instances at the current surface, TombstoneOnEdit ones at their generated y; empty for a key that is
    // not an accepted, not excluded candidate or out of range; a tombstoned key still has its position (callers check
    // isTombstoned). For game code and tests (nothing in the simulation collides with tier 1 before S28)
    std::optional<Vec3> tierOnePosition(ChunkId chunk, InstanceKey key) const;
    // The chunk's record (null: none; the effective record is {current version, no tombstones})
    const ChunkRecord* chunkRecord(ChunkId chunk) const;
    // S27d (H16, §15.3): the stored placement bases of chunks whose record is at a retired placement version (state:
    // saved in BASE / RBAS, sent with ChunkSnapshot bit 3; not in hash()); the background conversion after a load or
    // an open (host)
    const StoredBases& storedBases() const { return *storedBaseStore; }
    StoredBases& storedBasesForUpdate()
    {
        exclusiveOnly("storedBasesForUpdate");
        return *storedBaseStore;
    }
    const StoredBaseConversion& storedBaseConversion() const { return *baseConversion; }
    StoredBaseConversion& storedBaseConversionForUpdate()
    {
        exclusiveOnly("storedBaseConversionForUpdate");
        return *baseConversion;
    }
    // Engine-internal: the listeners of onRecordChanged (the content render system, the terrain's grass path)
    int addRecordListener(std::function<void(const ChunkId&)> fn)
    {
        recordListeners.push_back({nextListenerId, std::move(fn)});
        return nextListenerId++;
    }
    void removeRecordListener(int id)
    {
        for (size_t i = 0; i < recordListeners.size(); ++i)
            if (recordListeners[i].first == id) recordListeners.erase(recordListeners.begin() + std::ptrdiff_t(i));
    }
    // The total content hash of a chunk at the current placement version (generated synchronously through the
    // cache; the stamp and static lists come from the plan)
    uint64_t contentHash(ChunkId chunk) const;
    // S23b: the content render sets (§10.1, §12.1): ContentRenderSettings::centres None (default) / View (EngineApp) /
    // Players (ScenarioWorld); a mode other than None needs a render sink (asserted)
    void setContentRenderSettings(const ContentRenderSettings& settings);
    const ContentRenderSystem& contentRender() const { return *contentRenderSys; }
    ContentRenderSystem& contentRenderForUpdate()
    {
        exclusiveOnly("contentRenderForUpdate");
        return *contentRenderSys;
    }
    // S27a (§10.4): the far content of the view camera's space (spaces with farLevels > 0 and View centres); runtime
    // settings (not saved; between steps)
    void setFarContentSettings(const FarContentSettings& settings);
    const FarContentSystem& farContent() const { return *farContentSys; }
    FarContentSystem& farContentForUpdate()
    {
        exclusiveOnly("farContentForUpdate");
        return *farContentSys;
    }
    // The terrain of the spaces (streaming, samples; engine-internal and the app)
    TerrainSystem& terrain()
    {
        exclusiveOnly("terrain");
        return *terrainSys;
    }
    const TerrainSystem& terrain() const
    {
        exclusiveOnly("terrain");
        return *terrainSys;
    }

    // ---- streaming (§12.3, §12.4; S24) ----------------------------------------------------------------------------

    // WorldConfig::streaming
    bool streaming() const { return config.streaming; }
    // Runtime settings (not saved; between steps): the residency's jobs in flight and the synchronous mode (every
    // requested chunk built inline in the requesting update, no pool: ScenarioWorld, §8.6)
    void setStreamingSettings(const StreamingSettings& settings);
    const StreamingSettings& streamingSettings() const { return streamSettings; }
    void setStreamingSynchronous(bool on);
    // The resident chunk set (engine-internal; tests, tools)
    // S26c: in a declared system the resource Residency (write; const: read)
    ChunkResidency& residency()
    {
        checkResource(SystemResource::Residency, true, "residency");
        return *residencyPtr;
    }
    const ChunkResidency& residency() const
    {
        checkResource(SystemResource::Residency, false, "residency");
        return *residencyPtr;
    }
    // The chunk at (x, z) (clamped to the space's chunk range) is requested and resident (G7); true in a world without
    // streaming (everything is available on demand)
    bool chunkReady(SpaceId space, double x, double z) const;
    // The chunk containing (x, z) clamped to the space's chunk range
    ChunkId chunkAt(SpaceId space, double x, double z) const;
    // Between steps: applies what is ready and runs the pool on the caller until every required chunk of every centre
    // is resident; false at the deadline (the rest arrives asynchronously). True at once without streaming
    bool completeResidency(double timeoutSeconds = 120);
    // The entity is Simulated (§12.3): its systems and its game object run in phases 2-5
    bool simulated(Entity e) const { return reg.alive(e) && (reg.flags(e) & Registry::kSimulated); }
    // Re-evaluates the Simulated tag of e's root (and its subtree) at once (an alwaysSimulate edit, a teleport); a
    // no-op without streaming
    void refreshSimulated(Entity e);
    // The Simulated evaluation (engine-internal; tests)
    SimulationSet& simulationSet()
    {
        exclusiveOnly("simulationSet");
        return *simulation;
    }
    const SimulationSet& simulationSet() const { return *simulation; }
    // Host: an arrival of a root at a pose in a space (§12.4; G12): adds PendingTransition (rotation: the root's
    // current one). In a streaming world a player root is held (frozen, hidden, its pose unchanged) until the arrival's
    // island is resident, then moved in phase 1; other roots and worlds without streaming arrive in the next step
    // (S21's rule). Between steps applied at once, during a step a command. Asserts on a client, a dead or reserved
    // entity, a child, a state entity; refused with a log line and false (every build): an unknown space, a non-finite
    // position or one outside the space's x/z range, a pending arrival (the first request wins), the hard island limit
    bool requestArrival(Entity e, SpaceId space, const Vec3& position, std::optional<Quat> rotation = std::nullopt);
    // The refusal checks of requestArrival without a change (the world API): false with the error
    bool checkArrival(Entity e, SpaceId space, const Vec3& position, std::string* error) const;
    // The island progress of e's pending arrival in [0, 1] (none: no pending arrival; 1 without streaming)
    std::optional<double> arrivalProgress(Entity e) const;
    // The islands of players (G14): the residency's count of the last update (host; computed now between steps)
    int islandCount() const;
    // Engine-internal: the root of an entity (itself for a root)
    Entity rootOf(Entity e) const;
    // Engine-internal (G23): a root whose subtree contains an alive Player
    bool isPlayerRoot(Entity root) const;
    // Engine-internal (G12): a player root with a pending arrival in a streaming world (frozen, hidden, no owner poses;
    // on a client also until the move's OwnerCommand is applied)
    bool heldRoot(Entity root) const;
    // Engine-internal: the entity and its descendants, parents before children; whether it has children
    std::vector<Entity> subtree(Entity root) const
    {
        exclusiveOnly("subtree");
        return collectSubtree(root);
    }
    bool hasChildren(Entity e) const { return childCount(e) > 0; }
    // Engine-internal (S24 interface 5, added by S25): fn runs at every step start of a streaming world, after the
    // residency refresh and before phase 1 (between steps: structural changes apply at once)
    int addStepStartHook(std::function<void()> fn)
    {
        stepStartHooks.push_back({nextListenerId, std::move(fn)});
        return nextListenerId++;
    }
    // Also from inside a hook: a hook removed during the dispatch does not run any more in it (the running one
    // finishes, it is a copy)
    void removeStepStartHook(int id)
    {
        for (size_t i = 0; i < stepStartHooks.size(); ++i)
            if (stepStartHooks[i].first == id)
            {
                stepStartHooks.erase(stepStartHooks.begin() + std::ptrdiff_t(i));
                return;
            }
    }

    // ---- the save directory, entity and space unloading (§9.6, §12.3, §12.4, §15.1; S25) -----------------------

    // Opens (or creates) a save directory (host, between steps, not in a game hook; asserts otherwise like save()). An
    // existing directory replaces the world through the load path (the newest valid commit; its backup only when the
    // newest is corrupt: a newer format or an IO error fails the open and changes nothing); a new or
    // empty one adopts the current world and commits it as commit 1. A second open while one is open is refused
    SaveOpenResult openSaveDirectory(const std::string& path, const SaveDirectoryOptions& options = {});
    bool hasSaveDirectory() const;
    // Freezes commit c now and hands it to the IO queue; returns c, or 0 if refused (a client, inside a step or a hook,
    // no directory) or deferred (a commit in flight: committed at the first step boundary after it completed)
    uint64_t commit();
    // Not inside a step, a game hook or a load: commit and closeSaveDirectory may run (a request made in a hook is
    // refused, not retained)
    bool saveCallsAllowed() const;
    // Runs the IO queue on the caller until no commit is in flight (quit, tests); false if the last one failed
    bool waitForCommits();
    // waitForCommits, reads every disk-only group back into memory, unlocks; the world keeps a memory store
    bool closeSaveDirectory();
    SaveStatus saveStatus() const;
    // A space is loaded unless it was unloaded (a streaming world's space without streaming centres)
    bool spaceLoaded(SpaceId space) const;
    // The stored entity groups and space records (tools, tests)
    const ChunkStore& chunkStoreView() const { return *store; }
    // Engine-internal
    ChunkStore& chunkStore()
    {
        exclusiveOnly("chunkStore");
        return *store;
    }
    EntityUnloading& entityUnloading()
    {
        exclusiveOnly("entityUnloading");
        return *unloading;
    }
    SaveDirectory* saveDirectory()
    {
        exclusiveOnly("saveDirectory");
        return saveDir.get();
    }
    // Engine-internal: the unload command of a root into the chunk's groups (at once between steps and at a flush,
    // else a command); no onDestroy, the structural log's records are unloaded
    void unloadNow(Entity root, const ChunkId& chunk);
    // Engine-internal: the reload of every group of a chunk (at once; the step-start hook, a flush)
    void reloadChunkNow(const ChunkId& chunk);
    // Engine-internal: a space's state entity into its space record / back
    void unloadSpaceNow(SpaceId space);
    void loadSpaceNow(SpaceId space);

    // ---- time and steps (§8.3, §8.6) -----------------------------------------------------------------------------

    // The world's random stream (PCG32 seeded from WorldSetup::seed; part of the hash and saves). Not in parallelEach.
    // S26c: in a declared system the resource Random (write)
    Rng& random();
    double dt() const { return stepDt; }
    // The setup's context (WorldSetup::setContext); a missing context or another type stops the program in every build
    // (the cast would read another type)
    template <class T>
    const T& context() const
    {
        if (!contextPtr || !contextType || *contextType != typeid(T))
            SAIGA_EXIT_ERROR(std::string("World::context: no context of type ") + typeid(T).name() +
                             " (WorldSetup::setContext)");
        return *static_cast<const T*>(contextPtr.get());
    }
    bool hasContext() const { return contextPtr != nullptr; }
    // WorldSetup::environment (S36): constant after the world exists
    const EnvironmentSetup& environmentSetup() const { return envSetup; }
    // timeBase: a loaded save keeps its time also if it was saved with another step rate (S11)
    // On a client the estimated host time (§13.4, S16)
    double time() const { return timeBase + (double(steps - stepBase) + hostStepOffset) * stepDt; }
    uint64_t stepIndex() const { return steps; }
    // Interpolation factor between the last two steps, in [0, 1) (set by advance)
    double alpha() const { return accumulator / stepDt; }
    // accumulator += frameDt * timeScale; runs whole steps, at most maxStepsPerAdvance; the remaining backlog is
    // dropped (counted in droppedSteps). No steps while paused.
    void advance(double frameDt);
    // The steps advance(frameDt) would run, without running them (S16b, the app's co-op stepping of a host and a
    // client world from one accumulator): adds frameDt * timeScale to the accumulator, takes the whole steps (at most
    // maxStepsPerAdvance) out of it and drops the remaining backlog as advance does (droppedSteps). 0 while paused. The
    // caller runs the returned steps (alpha() already reflects them).
    int stepsForAdvance(double frameDt);
    // Runs exactly n steps (also while paused)
    void step(int n = 1);
    void setPaused(bool p) { paused = p; }
    bool isPaused() const { return paused; }
    void setTimeScale(double s);
    double timeScale() const { return scale; }
    uint64_t droppedSteps() const { return dropped; }
    // Threads of parallelEach and the parallel schedule including the caller (1: serial); between steps
    void setWorkerThreads(int n);
    int workerThreads() const { return pool.workerThreads() + 1; }
    // S26c (docs/engine_design.md §8.2): the declared systems of a level run concurrently when this is on and the
    // frame pool has workers (WorldSetup::parallelSchedule); off or with 1 thread: the serial order. The result of a
    // step that succeeds is the same either way. A failed step (a system throws) is outside this: in a concurrent
    // level the other systems of the level still run to completion and their direct component writes stay, where the
    // serial order stops at the throwing system; in both modes the routed calls of the step are dropped and abortStep()
    // restores no component values. Between steps
    void setParallelSchedule(bool on);
    bool parallelSchedule() const { return parallelFlag; }
    // The levels of a phase for this world's role (built once at the end of the constructor)
    const PhaseSchedule& schedule(Phase p) const { return schedules[isHost() ? 0 : 1][size_t(p)]; }
    // The time not yet stepped by advance (app state, not saved; a replacement world of a scenario continues with it)
    double accumulatedTime() const { return accumulator; }
    void setAccumulatedTime(double t) { accumulator = t; }

    // FNV-1a 64 over the saved components of the alive entities (index order), the free list, the RNG state, the
    // pending events and the step index (§17.4). Between steps; not inside parallelEach.
    uint64_t hash() const;

    // ---- data (§14, S11) -------------------------------------------------------------------------------------------

    // The entry of a registered data type; throws DataError for an unknown name or type (fatal unless caught: a load
    // and the world API report it)
    template <class T>
    const T& data(const std::string& name) const
    {
        const DataTable<T>* t = dataStore->table<T>();
        if (!t)
            throw DataError(std::string("data: the type ") + T::name + " is not registered (WorldSetup::dataTypes)");
        const T* v = t->find(name);
        if (!v) throw DataError(std::string("data: ") + t->file + " has no entry \"" + name + "\"");
        return *v;
    }
    // Through a DataRef field: resolved once per data store, then without a string lookup
    template <class T>
    const T& data(const DataRef<T>& ref) const
    {
        const uint64_t name = fnv1a64Bytes(ref.entry.data(), ref.entry.size());
        if (ref.resolvedStore.load(std::memory_order_acquire) != dataStore->id() ||
            ref.resolvedName.load(std::memory_order_relaxed) != name)
        {
            const T* entry = &data<T>(ref.entry);
            ref.cached.store(entry, std::memory_order_relaxed);
            ref.resolvedName.store(name, std::memory_order_relaxed);
            ref.resolvedStore.store(dataStore->id(), std::memory_order_release);
            return *entry;
        }
        return *ref.cached.load(std::memory_order_relaxed);
    }
    template <class T>
    bool hasData(const std::string& name) const
    {
        const DataTable<T>* t = dataStore->table<T>();
        return t && t->find(name);
    }
    template <class T>
    std::vector<std::string> dataNames() const
    {
        const DataTable<T>* t = dataStore->table<T>();
        return t ? t->names() : std::vector<std::string>();
    }
    // Reads the data files again: applied only if all are valid and no entry was removed (entries are updated in
    // place: DataRefs and references see the new values; members set in configure() keep theirs until configured
    // again). False with the error and nothing changed otherwise.
    bool reloadData(std::string& error)
    {
        if (dataReadOnly)
        {
            error = "this world shares the data of another world and must not reload it";
            return false;
        }
        return dataStore->reload(error);
    }
    const DataStore& dataTables() const { return *dataStore; }
    // The store itself (worlds of one setup share it: WorldSetup::sharedData)
    std::shared_ptr<DataStore> sharedDataStore() const { return dataStore; }

    // ---- render assets and the render sink (§7.10, §10.1, §10.3; S19b) ---------------------------------------------

    // The name tables: the World assigns the IDs (meshes and materials from Vulkan::kGameReservedIds upward, in
    // registration order) and keeps the data; every registration is forwarded to the sink whenever one is set (also
    // when it is set later). A name is registered once (a second registration stops the program in every build). Not
    // inside a step.
    Vulkan::MeshId registerMesh(const std::string& name, std::shared_ptr<const Vulkan::MeshLods> lods,
                                Vulkan::MaterialId material);
    Vulkan::MaterialId registerMaterial(const std::string& name, const Vulkan::MaterialData& data);
    // A renamed mesh: saves and RenderInstance writes that name oldName get name (which must be registered)
    void registerMeshAlias(const std::string& oldName, const std::string& name);
    // The ID of a registered mesh name (aliases resolved; 0: none)
    Vulkan::MeshId findMesh(const std::string& name) const;
    Vulkan::MaterialId findMaterial(const std::string& name) const;
    // The registered name of an ID (empty: none)
    std::string meshName(Vulkan::MeshId id) const;
    size_t meshCount() const { return meshTable.size(); }
    size_t materialCount() const { return materialTable.size(); }
    // FNV-1a over the names and IDs of the meshes, materials and aliases (S26's handshake compares it)
    uint64_t renderTableHash() const;
    // The render sink (not owned; null allowed; any time between steps): the registrations are forwarded, the old
    // sink's instances removed and the render instances of the existing entities created
    void setRenderSink(RenderSink* sink);
    RenderSink* renderSink() const;
    // The extract (catch-up, interpolatedPose; §10.3)
    ExtractSystem& extract()
    {
        exclusiveOnly("extract");
        return *extractor;
    }
    const ExtractSystem& extract() const { return *extractor; }
    // The mesh an entity renders (adds RenderInstance if missing; empty: tracked, not drawn). An unknown name is
    // refused in every build (asserts). During a step a command (applied at the phase's flush)
    void setRenderMesh(Entity e, const std::string& name);
    // Engine-internal: the single path of every RenderInstance name write (the world API, the add path, replication,
    // loads): resolves aliases, logs an unknown name (kept, cached as 0: tracked, not drawn until the mesh is
    // registered), caches the MeshId and, for a change of an existing component (added false) whose name differs from
    // previous, appends a remove + add record of RenderInstance (the extract recreates the instance)
    void renderMeshWritten(Entity e, bool added, const std::string* previous = nullptr);
    // Engine-internal: resolves aliases and validates a name; false for an unknown name (name unchanged)
    bool resolveRenderMesh(std::string& name, Vulkan::MeshId& id) const;

    // ---- saves (§15, S11) ------------------------------------------------------------------------------------------

    // The saved state as a byte blob (docs/engine_design.md §15.1): the schema table, the slot table, the saved
    // components (Saved::Yes) in dense order, the pending events, the queued actions, the RNG, the Persistent counter,
    // the step index and the time. Deterministic. Between steps, not inside a game hook.
    std::vector<uint8_t> save() const;
    // Replaces the world with a save (§15.2): checks everything first (rejected: the world is unchanged), maps the
    // saved types to the registered ones by name (migrations, removed types), then commits and recreates the game
    // objects (configure, then onLoad; a hook that throws removes its entity, see LoadResult). Between steps, not
    // inside a game hook.
    LoadResult tryLoad(const std::vector<uint8_t>& data);
    // tryLoad; stops the program unless the result is ok()
    void load(const std::vector<uint8_t>& data);
    // The saved components of one entity (or of all, in index order) as JSON, for debugging (§15.1)
    std::string dumpJson(Entity e = Entity{}) const;
    // The differences of the saved state of two worlds, one line each (at most maxLines, then "... and N more");
    // empty if equal. Components are compared by name (diffSaves of a.save() and b.save())
    static std::string diff(const World& a, const World& b, int maxLines = 20);
    // Committed loads so far
    uint64_t loadCount() const { return loads; }
    // Runs fn after every committed load (render caches, the world API); returns an ID for removal
    int addLoadListener(std::function<void(const LoadInfo&)> fn)
    {
        loadListeners.push_back({nextListenerId, std::move(fn)});
        return nextListenerId++;
    }
    void removeLoadListener(int id)
    {
        for (size_t i = 0; i < loadListeners.size(); ++i)
            if (loadListeners[i].first == id) loadListeners.erase(loadListeners.begin() + std::ptrdiff_t(i));
    }
    const MigrationList& migrations() const { return migrationList; }

    // ---- placed pieces (tier 1p, §12.5; S30) ---------------------------------------------------------------------

    // Host: places a piece of a registered type in an open-world space (Q7). Checked at the call in every build, also
    // during a step (SAIGA_EXIT_ERROR, as tombstone): the role, not inside a declared system or parallelEach, the space
    // (open world), the type, a finite position inside the space's chunk range, a finite rotation with norm in
    // [0.5, 2] (stored normalized). The piece belongs to the chunk of its position for its life (S30b: replicated to
    // the clients that subscribed the chunk, PieceModification). Returns its key at once: counter = the chunk's next
    // counter plus the placements reserved in the running step. Between steps applied at once; during a step a command
    // applied at the phase flush. Refused without stopping (an invalid key, PieceStats::refused, logged once per
    // chunk): kMaxChunkPieces placed pieces or 2^24 counters in the chunk (with the step's reservations), an exhausted
    // chunk sequence at the apply. Key reuse: the counter of a placement refused at the apply or lost with an aborted
    // step is handed out again; never keep the key of such a placement
    PieceKey placePiece(SpaceId space, PieceTypeId type, const Vec3& position, const Quat& rotation,
                        uint64_t ownerCharacter);
    // The checks of placePiece without stopping (incl. the caps): false with the error (the world API)
    bool checkPlacePiece(SpaceId space, PieceTypeId type, const Vec3& position, const Quat& rotation,
                         std::string* error) const;
    // Host: removes a placed or stamped piece (the key's checks at the call as placePiece's; existence at the apply:
    // a missing or removed piece changes nothing, no sequence or notification)
    void removePiece(PieceKey key);
    // The key checks of removePiece / setPieceState / setPieceLight without stopping (the world API)
    bool checkPieceKey(PieceKey key, std::string* error) const;
    // The piece's state (the stored one, or the type's default; a missing piece: State{}). A piece of a type with
    // another state struct stops the program in every build
    template <class State>
    State pieceState(PieceKey key) const
    {
        State value{};
        const std::vector<uint8_t>* bytes = pieceStateBytes(key, State::name);
        std::string error;
        if (bytes && !fromBytes(value, *bytes, &error))
            SAIGA_EXIT_ERROR(std::string("World::pieceState<") + State::name + ">: " + error);
        return value;
    }
    // Host: writes the piece's state (a modification; an equal value changes nothing; a missing piece at the apply
    // changes nothing and counts PieceStats::missing). The checks of removePiece plus the state struct
    template <class State>
    void setPieceState(PieceKey key, const State& state)
    {
        std::vector<uint8_t> bytes;
        std::string error;
        if (!toBytes(state, bytes, &error))
            SAIGA_EXIT_ERROR(std::string("World::setPieceState<") + State::name + ">: " + error);
        setPieceStateBytes(key, State::name, std::move(bytes));
    }
    // Host: the piece's light switch (as setPieceState)
    void setPieceLight(PieceKey key, bool on);
    // Engine-internal (the world API): setPieceState with the binary form of the struct named structName
    void setPieceStateBytes(PieceKey key, const std::string& structName, std::vector<uint8_t> bytes);
    // The stored or default state bytes of an existing piece (null: missing); a type with another state struct than
    // structName stops the program in every build
    const std::vector<uint8_t>* pieceStateBytes(PieceKey key, const std::string& structName) const;
    // Reads (const, thread safe; not in declared systems): a piece (empty: missing or removed), every piece of a chunk
    // (stamped by counter, then placed by counter), the pieces whose oriented box overlaps an axis-aligned box and the
    // pieces touching a piece (oriented boxes grown by kPieceContactEpsilon, the piece excluded); keys sorted by
    // (chunk, key)
    std::optional<PieceView> piece(PieceKey key) const;
    void forEachPiece(ChunkId chunk, const std::function<void(const PieceView&)>& fn) const;
    std::vector<PieceKey> piecesInBox(SpaceId space, const Vec3& min, const Vec3& max) const;
    std::vector<PieceKey> pieceNeighbours(PieceKey key) const;
    // The registered types (WorldSetup::pieceTypes, constant)
    const PieceTypeList& pieceTypes() const { return *pieceTypeList; }
    // The piece store (World state; tests, tools, saves) and its counters; engine-internal writers: piecesForUpdate
    const PieceStore& pieces() const { return *pieceStore; }
    PieceStore& piecesForUpdate()
    {
        exclusiveOnly("piecesForUpdate");
        return *pieceStore;
    }
    const PieceStats& pieceStats() const;
    // The chunk's stamped pieces from the plan (Q9; plan order: sites, then the prefab's pieces)
    const std::vector<StampedPiece>& stampedPieces(ChunkId chunk) const;
    // The piece render sets (§10.1; S30 Q10)
    const PieceRenderSystem& pieceRender() const { return *pieceRenderSys; }
    PieceRenderSystem& pieceRenderForUpdate()
    {
        exclusiveOnly("pieceRenderForUpdate");
        return *pieceRenderSys;
    }
    // Engine-internal (Q2): the one notification of every piece writer after a chunk's pieces changed: the save's dirty
    // mark (host, not in a load); Placed / Removed: the chunk's render set and light list and the compound cell of
    // position; Light: the light list; Replaced: the set, the light list and every cell of the chunk
    void onPiecesChanged(const ChunkId& chunk, PieceChange kind, const Vec3& position);

    // ---- physics (§11; S28a) --------------------------------------------------------------------------------------

    // The collision assets of WorldSetup::collisionAssets (constant after the construction)
    const CollisionAssetList& collisionAssets() const { return *collisionAssetList; }
    // The rigid bodies, queries and contacts (§11). Queries in a declared system need reads(SystemResource::Physics)
    // (checked by the query); addImpulse / setVelocity write RigidBody (writes<RigidBody>())
    PhysicsWorld& physics() { return *physicsPtr; }
    const PhysicsWorld& physics() const { return *physicsPtr; }
    // Engine-internal: the physics system and the engine's collider paths (exclusive)
    PhysicsWorld& physicsForUpdate()
    {
        exclusiveOnly("physicsForUpdate");
        return *physicsPtr;
    }
    // Host (P18): an impulse on a root's body: for a host-owned root physics().addImpulse; S29a: a host-owned
    // character (CharacterBody) gets J / mass at once, the vertical part in CharacterBody::velocity, the horizontal
    // part in its decaying externalVelocity; S29b (C15): a client-owned character through OwnerCommand kImpulse,
    // applied the same way by its owner in phase 1 (sent once the root is spawned). Another client-owned root is
    // refused (asserts, a log line in release: owners simulate no other bodies)
    void ownerImpulse(Entity e, const Vec3& impulse);
    // Engine-internal: the resource check of the validation mode for World services outside World (the physics
    // queries)
    void checkResourceAccess(SystemResource r, bool write, const char* operation) const
    {
        checkResource(r, write, operation);
    }

    // ---- engine-internal -----------------------------------------------------------------------------------------

    // S26c: the escape hatches below (non-const) are exclusive-only: a fatal error inside a declared system. The const
    // registry() is allowed (registration queries; component reads through it are checked by the registry)
    Registry& registry()
    {
        exclusiveOnly("registry");
        return reg;
    }
    const Registry& registry() const { return reg; }
    const ClassList& classList() const { return classes; }
    const SystemList& systemList() const { return systems; }
    const ActionList& actionList() const { return actionNames; }
    // Step timings and counters (§17.1, S10); the app adds frame and GPU numbers from S13
    Profiler& profiler()
    {
        exclusiveOnly("profiler");
        return prof;
    }
    int objectsUpdatedCounter() const { return updatedCounter; }
    const Profiler& profiler() const { return prof; }
    const WorldConfig& worldConfig() const { return config; }
    // Every game object ticks every step regardless of the rings (ScenarioWorld's default, §8.4; S12). Not saved (a
    // test or tool setting); the next tickSystem evaluates every object again when it changes.
    void setTickEveryStep(bool on) { tickAll = on; }
    bool tickEveryStep() const { return tickAll; }
    // The public members below are engine state of exclusive systems (S26c: exclusive-only, not guarded)
    // The value the last tick evaluation used (gameplay/TickSystem)
    bool tickEveryStepApplied = false;
    // Player cells of the last tick evaluation (space, x, z in TickPolicy::ringSize cells), sorted
    // (gameplay/TickSystem)
    std::vector<std::array<int64_t, 3>> tickPlayerCells;
    StructuralLog& structuralLog()
    {
        exclusiveOnly("structuralLog");
        return log;
    }
    // Unsorted queryRadius for order-insensitive engine callers (interest sets, ticking): fn(Entity, const Vec3&
    // gridPosition) for each alive entity of the space within radius that has all components of mask, in an
    // unspecified order. gridPosition is the position the decision was made with (the last phase 6), so a caller that
    // needs the distance (hysteresis, nearest player) uses the same state as the query. fn must not change the grid,
    // directly or indirectly (no step(), no rebuildSpatialGrid while the query runs); copy gridPosition to keep it.
    // Nested read-only queries are fine.
    template <class F>
    void forEachWithin(SpaceId space, const Vec3& center, double radius, const ComponentMask& mask, F&& fn) const
    {
        checkResource(SystemResource::SpatialGrid, false, "queryRadius");
        grid.forEachWithin(space, center, radius,
                           [&](const SpatialGrid::Item& it)
                           {
                               // Destroyed since the last update (the slot may be reused: the generation differs)
                               if (!reg.alive(it.entity) || !reg.hasAll(it.entity, mask)) return;
                               fn(it.entity, it.position);
                           });
    }
    // The grid of queryRadius (updated by spatialGridSystem in phase 6) and its structural log consumer
    SpatialGrid& spatialGrid()
    {
        exclusiveOnly("spatialGrid");
        return grid;
    }
    const SpatialGrid& spatialGrid() const
    {
        exclusiveOnly("spatialGrid");
        return grid;
    }
    int spatialGridConsumer() const { return gridConsumer; }
    Phase currentPhase() const { return phase; }
    bool inStep() const { return phase != Phase::None; }
    // save() is allowed: between steps and not inside a game hook (save() asserts otherwise); never on a client (S16)
    bool canSave() const { return isHost() && !inStep() && hookDepth == 0 && loadHookPhase == 0; }
    // Entities whose Transform changed in this or the previous step, sorted by index (built in phase 6)
    const std::vector<uint32_t>& changedTransforms() const { return changed; }
    std::vector<uint32_t>& changedTransformsForUpdate()
    {
        exclusiveOnly("changedTransformsForUpdate");
        return changed;
    }
    // Set when Parent components or entities change: phase 6 rebuilds the depth-sorted child list
    bool hierarchyDirty = true;
    // The entities with a Parent, parents before children (depth, then index); rebuilt by phase 6 when dirty
    std::vector<Entity> hierarchyOrder;
    // Children whose parent was teleported after their last update in a step (phase 8): teleported in the next
    // phase 6, sorted by index
    std::vector<Entity> pendingChildTeleports;
    // The roots whose transition was requested during the running step (or an aborted one; cleared when a step
    // completes and by a load): spaceTransitionSystem leaves them for the next step, also a request of a message
    // handler, which runs before it in phase 1 (PR review, S21)
    std::vector<Entity> transitionsRequestedInStep;
    // ---- type-erased access for the world API (between steps; S10) ----
    // Adds a default component by ID with its log record (not Transform, Behaviour, Persistent or Parent)
    void addDefaultNow(Entity e, ComponentId id);
    // The flush-safe form (S23a, the shared component-JSON path of the world API and prefab stamping): the typed
    // addNow's rules: allowed between steps and while the world applies commands, refused while systems run
    // (asserts), a no-op on an entity destroyed earlier in the same flush; the special components as addDefaultNow
    void addDefaultById(Entity e, ComponentId id);
    // Removes a component by ID with its log record (Parent, Persistent and NetOwner keep their bookkeeping and
    // checks; not Transform)
    void removeByIdNow(Entity e, ComponentId id);
    // Replaces the Parent of a child in one change (no intermediate root: the owner rule of a spawned entity is checked
    // for the new parent only, §13.3); false if refused (a dead parent, a cycle, another owner)
    bool reparentNow(Entity child, Entity parent);
    // Spawns a class by its registration: Transform, Behaviour, then initial(e) adds the initial components, then the
    // tick interval, configure() and onSpawn()
    Entity spawnByClass(const ClassList::ClassInfo& info, SpaceId space, const Vec3& position,
                        const std::function<void(Entity)>& initial);
    // The type-erased spawn of a class during a step (S23a, prefab stamping) or between steps: the entity is reserved
    // now; one command (at once between steps) runs the spawn (Transform at the pose, Behaviour), configure() and
    // onSpawn(), then afterStart(world, e) (e.g. component values merged after onSpawn)
    Entity spawnByClassDeferred(const ClassList::ClassInfo& info, SpaceId space, const Vec3& position,
                                const Quat& rotation, std::function<void(World&, Entity)> afterStart);
    // Engine-internal: fn as a command during a step (applied at the phase's flush in recording order), at once
    // between steps and while commands are applied
    void recordOrRun(std::function<void(World&)> fn);
    // Engine-internal: destroys an entity spawned in the running command at once, without its onDestroy (the rollback
    // of a chunk stamp whose later spawn threw, S23a)
    void rollbackSpawn(Entity e) { abandonSpawn(e); }
    // Runs fn after every completed step (also of step(n) and advance); fn returns false to be removed
    int addStepListener(std::function<bool()> fn)
    {
        stepListeners.push_back({nextListenerId, std::move(fn)});
        return nextListenerId++;
    }
    // Removes a step listener (also while the listeners run: it is not called any more)
    void removeStepListener(int id)
    {
        for (size_t i = 0; i < stepListeners.size(); ++i)
            if (stepListeners[i].first == id) stepListeners.erase(stepListeners.begin() + std::ptrdiff_t(i));
        // Only while the listeners run (the running pass must skip it); otherwise nothing is recorded
        if (dispatchingStepListeners) removedStepListeners.push_back(id);
    }
    size_t stepListenerCount() const { return stepListeners.size(); }
    std::vector<int> stepListenerIds() const
    {
        std::vector<int> ids;
        for (const auto& l : stepListeners) ids.push_back(l.first);
        return ids;
    }
    // True while the step listeners run (a listener must not step the world: the dispatch is not re-entrant)
    bool dispatchingListeners() const { return dispatchingStepListeners; }
    // Runs fn when the world is destroyed (observers such as the world API detach); returns an ID for removal
    int addDestroyListener(std::function<void()> fn)
    {
        destroyListeners.push_back({nextListenerId, std::move(fn)});
        return nextListenerId++;
    }
    void removeDestroyListener(int id)
    {
        for (size_t i = 0; i < destroyListeners.size(); ++i)
            if (destroyListeners[i].first == id) destroyListeners.erase(destroyListeners.begin() + std::ptrdiff_t(i));
    }
    // While at least one user asked for it: the alive entities whose Transform changed during the last completed step
    // (any phase), collected during the flag shift at the end of the step (the world API's change journal)
    void retainStepChanges() { trackStepChanges++; }
    void releaseStepChanges() { trackStepChanges = std::max(0, trackStepChanges - 1); }
    const std::vector<Entity>& changedDuringLastStep() const { return stepChanged; }

    // Recounts the children per entity from the Parent pool and marks the hierarchy order dirty (after the registry was
    // filled directly, e.g. by load in S11)
    // Returns false (and changes nothing, in every build: the caller can repair the fill) if a Parent names an entity
    // that is not alive or the Parents form a cycle
    bool rebuildHierarchyState();

    // Tests only: runs in phase 8 right after the replication (an exception aborts the step after the bookkeeping was
    // staged, S16); on a client after its owner state and chunk interest (S26)
    std::function<void()> debugAfterReplication;

   private:
    friend class WorldLoader;
    // S25: the staging core of loads and groups, the group loader, the unloading and the save directory
    friend class StagingCore;
    friend class GroupLoader;
    friend class EntityUnloading;
    friend class SaveDirectory;
    // ---- render assets (S19b)
    struct MeshEntry
    {
        std::string name;
        std::shared_ptr<const Vulkan::MeshLods> lods;
        Vulkan::MaterialId material;
    };
    struct MaterialEntry
    {
        std::string name;
        Vulkan::MaterialData data;
    };
    std::vector<MeshEntry> meshTable;  // by ID - kGameReservedIds
    std::vector<MaterialEntry> materialTable;
    std::unordered_map<std::string, Vulkan::MeshId> meshByName;
    std::unordered_map<std::string, Vulkan::MaterialId> materialByName;
    std::vector<std::pair<std::string, std::string>> meshAliases;  // (old, new) in registration order
    std::unique_ptr<ExtractSystem> extractor;
    int extractScope = -1;

    friend class Replication;
    // S26: the chunk sync of both roles (rejected input, the net counters)
    friend class HostChunkSubscriptions;
    friend class ClientChunkSync;
    // S27b: the region-level sync (rejected input)
    friend class HostRegionSubscriptions;
    friend class ClientRegionSync;
    // S29b: the PushImpulse handler rejects malformed input (PhysicsWorld::queuePush)
    friend class PhysicsWorld;
    NetRole role     = NetRole::Host;
    uint8_t selfPeer = 0;
    std::unique_ptr<Replication> repl;
    // The owner of each entity's root by index (ownedBy); rebuilt when dirty
    mutable std::vector<uint8_t> ownerCache;
    mutable bool ownerCacheDirty = true;
    void rebuildOwnerCache() const;
    // The lazy rebuild of ownerOf/ownedBy: never inside parallelEach (the step loop rebuilds before every system, and
    // owner changes inside a system rebuild at once, R-PAR-1)
    void rebuildOwnerCacheChecked() const;
    // The owner table of ownedBy views: rebuilt when a view starts iterating with a stale cache
    struct OwnerTableOfWorld final : OwnerTable
    {
        const World* world;
        explicit OwnerTableOfWorld(const World* w) : world(w) {}
        const std::vector<uint8_t>& table() const override;
    };
    OwnerTableOfWorld ownerTable{this};
    // Client: the entity or one of its descendants is replicated (a destroy would remove a replica, §13.5)
    bool clientSubtreeReplicated(Entity e) const;
    // Client (R-NET-2, S21): a local attach (the parent is not replicated) that would move a replicated entity of the
    // child's subtree into the parent's other space; refused in every build (asserts). The replication's own links
    // (a replicated parent) follow the host
    bool clientAttachRefused(Entity child, Entity parent) const;
    // Host: an add/remove of Parent or NetOwner that would change the owner of a spawned entity (no transfer after
    // the spawn, §13.3); refused in every build (asserts)
    bool netChangeRefused(Entity e, ComponentId c, bool add, Entity parent);
    void markOwnersDirty() { ownerCacheDirty = true; }
    // Client hook calls (§13.5): a replicated destroy and the addition of a component by ID inside a step
    void addDefaultInternal(Entity e, ComponentId id);
    void removeInternal(Entity e, ComponentId id);
    std::shared_ptr<DataStore> dataStore;
    bool dataReadOnly = false;  // WorldSetup::sharedDataReadOnly
    MigrationList migrationList;
    uint64_t loads = 0;
    std::vector<std::pair<int, std::function<void(const LoadInfo&)>>> loadListeners;
    bool tickAll      = false;
    double timeBase   = 0;
    uint64_t stepBase = 0;
    // The hooks of a load run (1: configure, 2: onLoad of loadHookEntity): structural changes are restricted
    int loadHookPhase   = 0;
    bool loadInProgress = false;  // a load runs (until its listeners ran)
    // S30: the load installs its saved pieces (their chunks are marked by the load itself, not by onPiecesChanged; a
    // load listener's piece write is a write and marks its chunk; PR review)
    bool installingPieces = false;
    Entity loadHookEntity;
    // False (and an assert) for a structural change a load hook may not make; refused in every build
    bool checkLoadHook(const char* operation, Entity e, ComponentId id) const;

    // Structural changes are deferred during a step, except while commands are applied
    bool deferring() const { return phase != Phase::None && !flushing; }

    // ---- network (S15)
    struct OutboxEntry
    {
        uint8_t peer;
        Channel channel;
        Reliability reliability;
        Phase phase;  // the phase that sent it (an aborted phase's entries are dropped)
        uint64_t sequence;
        MessageId id;
        std::vector<uint8_t> payload;
    };
    struct ReceivedMessage
    {
        uint8_t peer;
        uint64_t sequence;
        MessageId id;
        std::vector<uint8_t> payload;
    };
    void enqueueMessage(uint8_t peer, const MessageList::Entry& entry, std::vector<uint8_t> payload);
    // Phase 1: polls the transport and runs the handlers in (peer, sequence) order
    // engineOnly (stepNetworkOnly): game messages stay queued for the next step
    void receiveMessages(bool engineOnly = false);
    bool decodePacket(uint8_t peer, const std::vector<uint8_t>& packet, std::vector<ReceivedMessage>& out);
    void rejectInput(uint8_t peer, const std::string& why);
    // A load: discards the outbox (encoded from the replaced state)
    void discardOutboxAfterLoad();
    MessageList messages;
    Transport* net = nullptr;
    std::vector<OutboxEntry> outbox;
    std::vector<ReceivedMessage> inbox;  // the batch of a receive; a leftover of an aborted step is handled first
    std::array<uint64_t, 256> sendSequence{};
    std::vector<uint8_t> peers, joined, left;
    bool peerListsCommitted = true;  // the last receive's step completed (the lists are replaced at the next receive)
    // S26 (D13): host: the connected peers whose JoinRequest was not admitted yet; client: the handshake state and the
    // messages that arrived while Joining (handled right after Joined)
    std::vector<uint8_t> joining;
    JoinState joinStateValue = JoinState::Local;
    std::string joinRejectionText;
    std::vector<ReceivedMessage> deferredWhileJoining;
    static constexpr size_t kMaxDeferredWhileJoining = 1024;
    std::array<int, 256> rejectLogs{};
    bool loggedRejectedDrops = false;  // S26: a rejected client logs its dropped messages once
    int sendBatchDepth       = 0;
    NetStats netCounts;
    int counterSentBytes = -1, counterReceivedBytes = -1, counterMessagesIn = -1, counterMessagesOut = -1,
        counterRejected = -1, counterSnapshotBytes = -1, counterSnapshots = -1;
    void record(std::unique_ptr<Command> c);
    void flushCommands();
    void runStep();
    void checkNotParallel(const char* operation) const;

    // ---- the parallel schedule (S26c)
    // A fatal error in every build inside a declared system (the exclusive-only APIs, the escape hatches)
    void exclusiveOnly(const char* operation) const
    {
        if (const AccessCheck* a = activeAccessCheck()) exclusiveViolation(*a, operation);
    }
    static void exclusiveViolation(const AccessCheck& a, const char* operation);
    // The resource checks of the validation mode (builds with asserts)
    void checkResource(SystemResource r, bool write, const char* operation) const
    {
#ifdef SAIGA_ASSERTS
        if (const AccessCheck* a = activeAccessCheck())
        {
            const uint8_t bit = SystemAccess::bit(r);
            if (write ? !(a->resourceWrites & bit) : !((a->resourceReads | a->resourceWrites) & bit))
                resourceViolation(*a, r, write, operation);
        }
#else
        (void)r;
        (void)write;
        (void)operation;
#endif
    }
    static void resourceViolation(const AccessCheck& a, SystemResource r, bool write, const char* operation);
    // The systems of one level of phase p
    void runLevel(Phase p, const std::vector<SystemList::System>& list, const ScheduleLevel& level, bool parallel);
    // Builds the schedules of both roles (the end of the constructor)
    void buildSchedules();
    // [0]: the host's, [1]: a client's; by phase
    std::array<std::array<PhaseSchedule, size_t(kLastPhase) + 1>, 2> schedules;
    bool parallelFlag = true;
    // The tasks of the running level (reused: their deferred lists keep their capacity)
    std::vector<SystemTask> levelTasks;
    int levelsCounter = -1;

    void activateNow(Entity e);
    // spawn: the entity (reserved during a step), then at the flush Transform and Behaviour, the initial components,
    // and the start (tick interval, configure, onSpawn)
    Entity beginSpawn(SpaceId space);
    void finishSpawn(Entity e, const ClassList::ClassInfo& info, SpaceId space, const Vec3& position);
    void startObject(Entity e);
    // A spawn that failed halfway (an exception in configure, onSpawn or an initial add): the entity is destroyed
    // without its onDestroy, so no half-started object ticks
    void abandonSpawn(Entity e);
    template <class T>
    Entity globalEntity()
    {
        SAIGA_ASSERT(reg.isGlobal(T::id), std::string(T::name) + " is not registered as a global (registerGlobal)");
        return worldState;
    }
    template <class T>
    Entity spaceStateEntityOf(SpaceId space)
    {
        SAIGA_ASSERT(reg.isSpaceState(T::id),
                     std::string(T::name) + " is not registered as space state (registerSpaceState)");
        SAIGA_ASSERT(space < spaceStates.size(), "spaceState: the space " + std::to_string(space) + " is not loaded");
        // S25: an unloaded space has no state entity (its values are in the space record until it loads again)
        SAIGA_ASSERT(spaceStates[space].valid(), "spaceState: the space " + std::to_string(space) +
                                                     " is not loaded (unloaded: no streaming centre)");
        return spaceStates[space];
    }
    void createStateEntities();
    // The staged defaults of the state components of one state entity, by component ID (the loader; null: the
    // constructor)
    using StateDefaults = std::vector<std::unique_ptr<StagedValues>>;
    // A state entity (flag kWorldState or kSpaceState; a space-state entity gets its space, writer 6 of S21) with
    // every registered state component of its kind, each from defaults or default-constructed, with its log records
    Entity makeStateEntity(uint8_t flag, SpaceId space, StateDefaults* defaults);
    void addStateComponent(Entity e, ComponentId id, StateDefaults* defaults);
    void deliverActions();
    // add<Parent>: false if the child was destroyed because its parent is gone (during a flush); asserts between steps
    // for a dead parent and always for a cycle
    bool acceptParent(Entity child, Entity parent);
    // On an exception in a step: drops the pending commands and releases the entities they would have activated
    void abortStep();
    // Children per entity index (destroy skips the cascade for entities without children)
    uint32_t childCount(Entity e) const;
    void changeChildCount(Entity parent, int delta);
    // Allocates the parent's count slot (before Parent is added, so the add cannot leave a count missing)
    void reserveChildSlot(Entity parent);
    void destroyNow(Entity e);
    void destroyOne(Entity e);
    std::vector<Entity> collectDoomed(Entity e) const;
    // The entity and its descendants, parents before children (the cached (parent, child) links, verified by the child
    // counts and rebuilt when stale; cycle-safe; not hierarchyOrder, which can be dirty in the middle of a step)
    std::vector<Entity> collectSubtree(Entity e) const;
    // The sorted (parent index, child) links of collectSubtree, verified by the child counts at every use
    mutable std::vector<std::pair<uint32_t, Entity>> linkCache;
    mutable bool linkCacheValid = false;
    // ---- the space primitive (S21): the only code that writes Transform::space (with makeStateEntity and the spawn)
    // The space of a root and every descendant (no pose, no teleport flag); a child is always in its parent's space
    void setSubtreeSpace(Entity root, SpaceId space);
    // setSubtreeSpace if the space differs, then a teleport of the root (teleports grows by exactly 1; the
    // descendants follow in phase 6)
    void teleportTo(Entity root, SpaceId space, const Vec3& position, const Quat& rotation);
    // Attaching a child (writer 5): a child in another space than its new parent takes the parent's space with its
    // subtree and is teleported at its current pose (phase 6 writes the parent-relative pose). subtreeToFollow
    // collects the subtree before the attach (empty: the same space; it allocates), followParentSpace applies it
    // without allocating (the attach is committed then). A RenderPose in the subtree is set to the new space at the
    // current pose and its interpolation buffer dropped: its samples are from the old space (PR review, S21)
    std::vector<Entity> subtreeToFollow(Entity child, Entity parent) const;
    void followParentSpace(Entity child, const std::vector<Entity>& subtree);
    int destroyDepth = 0;              // destroyOne is running (nested destroys are queued)
    std::vector<Entity> destroyQueue;  // destroys requested by hooks during a destroy
    // Game objects of destroyed entities and removed Behaviours, released when no hook runs (a hook may destroy its
    // own entity and keep running)
    std::vector<std::unique_ptr<GameObject>> retired;
    int hookDepth = 0;
    void releaseRetired();
    template <class T>
    void addNow(Entity e, T&& value);
    void validateRenderInstance(Entity e, RenderInstance& value) const;
    template <class T>
    void removeNow(Entity e);

    template <class... C>
    static constexpr bool parentReadOnly()
    {
        return (
            ((!std::is_same_v<std::remove_cv_t<C>, Parent> && !std::is_same_v<std::remove_cv_t<C>, Persistent> &&
              !std::is_same_v<std::remove_cv_t<C>, NetOwner> && !std::is_same_v<std::remove_cv_t<C>, RenderInstance>) ||
             std::is_const_v<C>) &&
            ...);
    }

    template <class T, class... A>
    static T makeComponent(A&&... args)
    {
        if constexpr (std::is_constructible_v<T, A...>)
            return T(std::forward<A>(args)...);
        else
            return T{std::forward<A>(args)...};
    }

    Registry reg;
    ClassList classes;
    ActionList actionNames;
    Profiler prof;
    // Scope IDs: the step, per phase, per system (in SystemList order), per command flush; counter IDs
    int stepScope = -1;
    std::array<int, size_t(kLastPhase) + 1> phaseScopes{}, flushScopes{};
    std::array<std::vector<int>, size_t(kLastPhase) + 1> systemScopes;
    int entitiesCounter = -1, objectsCounter = -1, commandsCounter = -1, recordsCounter = -1, gridCounter = -1,
        updatedCounter          = -1;
    uint64_t recordsAtStepStart = 0;
    void setupProfiler();
    StructuralLog log;
    SpatialGrid grid;
    int gridConsumer = -1;
    SystemList systems;
    JobPool pool;
    Rng rng;
    std::shared_ptr<const void> contextPtr;
    const std::type_info* contextType = nullptr;
    std::vector<std::unique_ptr<Command>> commands;
    std::vector<Entity> pendingReserved;  // reserved by create() since the last flush
    std::vector<uint32_t> children;       // number of Parent components naming each entity index
    bool stepEventsBegun = false;
    std::vector<uint32_t> changed;
    // Queued actions with their (peer, sequence) key
    struct QueuedAction
    {
        uint8_t peer;
        uint64_t sequence;
        PlayerAction action;
    };
    std::vector<QueuedAction> actions;
    uint64_t actionSequence = 0;
    Entity worldState;
    std::vector<Entity> spaceStates;  // by SpaceId
    std::vector<std::pair<int, std::function<bool()>>> stepListeners;
    std::vector<int> removedStepListeners;  // removed while the listeners run
    bool dispatchingStepListeners = false;
    std::vector<std::pair<int, std::function<void()>>> destroyListeners;
    int nextListenerId   = 0;
    int trackStepChanges = 0;
    std::vector<Entity> stepChanged;
    void runStepListeners();
    uint64_t persistentCounter = 0;
    std::vector<std::pair<Entity, PersistentId>> pendingPersistent;  // assigned in this phase, added at the flush
    std::unordered_map<uint64_t, Entity> persistentIndex;

    WorldConfig config;
    double stepDt;
    // The terrain modification state (S22); TerrainSystem (destroyed first) reads it through a const pointer
    std::unique_ptr<TerrainEditStore> terrainEditStore;
    // In-step terrain changes not emitted as events yet (kept by an aborted step)
    std::vector<TerrainChange> terrainChanges;
    void emitTerrainChanges();
    void emitTerrainEvent(const TerrainChange& c);
    std::array<int, size_t(kLastPhase) + 1> terrainEditScopes{};
    // S24: the residency and the Simulated evaluation; declared before terrainSys (the pool goes first: its completions
    // hold only the residency's shared delivery queue) and before the content render sets
    StreamingSettings streamSettings;
    std::unique_ptr<ChunkResidency> residencyPtr;
    std::unique_ptr<SimulationSet> simulation;
    // S25: the chunk store, the unloading (its listeners and log consumer), the save directory (its IO lane runs on the
    // terrain's streaming pool, which is destroyed first: its completions hold only shared state) and the step-start
    // hooks
    std::unique_ptr<ChunkStore> store;
    std::unique_ptr<EntityUnloading> unloading;
    std::unique_ptr<SaveDirectory> saveDir;
    std::vector<std::pair<int, std::function<void()>>> stepStartHooks;
    // destroyOne appends its records as unloaded (unloadNow, unloadSpaceNow)
    bool unloadRecords = false;
    // A committed load: the unloading's full passes, the directory's commit clock (WorldLoader)
    void afterStoreLoad(bool fromDirectory);
    // save() and the world-state form of a save directory's world-state file (without TERR, CREC and EGRP)
    std::vector<uint8_t> saveBlob(bool worldStateForm) const;
    std::vector<uint8_t> saveWorldState() const;
    // A directory open's load of a world-state blob with the state assembled from the records (WorldLoad.cpp)
    LoadResult loadDirectoryState(const std::vector<uint8_t>& blob, DirectoryLoad& dir);
    // A reloaded entity's Transform (the staged value, flagged as a teleport)
    void setLoadedTransform(Entity e, const Transform& t);
    // The hooks of reloaded objects in passes: configure, onLoad (load rules), onCatchUp(elapsed) (no load rules);
    // a throwing hook removes its entity with its descendants without hooks
    void startReloadedObjects(const std::vector<std::pair<Entity, double>>& objects);
    // The profiler counter streaming/stalls and the scope of the step start (step/streaming_start)
    int stallsCounter = -1, stepStartScope = -1;
    // The step start of a streaming world (G5): the refresh when the centres changed, the evaluation of the changes
    // made between steps
    void streamingStepStart();
    // Adds the arrival between steps / at a flush, or records it as a command (requestArrival, requestTransition)
    void addArrival(Entity e, const PendingTransition& arrival, const char* operation);
    // G14: false (with the error) when hardIslandLimit is set and the arrival of the player root e would raise the
    // island count above maxSimulationIslands
    bool checkIslandLimit(Entity e, SpaceId space, const Vec3& position, std::string* error) const;
    // S23b: the content render sets; declared before terrainSys, so the streaming pool (and its completions) goes first
    std::unique_ptr<ContentRenderSystem> contentRenderSys;
    // S27a: the far nodes (also before terrainSys) and the far disk cache
    std::unique_ptr<FarContentSystem> farContentSys;
    std::shared_ptr<FarCache> farDiskCache;
    // The spaces' terrain (S20)
    std::unique_ptr<TerrainSystem> terrainSys;
    // The content generation (S23a); generationSetup: the setup fields phase A reads (a load builds the plans of the
    // saved pins with them)
    std::unique_ptr<GenerationPipeline> pipeline;
    WorldSetup generationSetup;
    std::unique_ptr<ChunkRecords> chunkRecords;
    // S27d: the stored bases (shared with the pipeline's spaces: pool jobs read them) and their conversion
    std::shared_ptr<StoredBases> storedBaseStore;
    std::unique_ptr<StoredBaseConversion> baseConversion;
    std::vector<std::pair<int, std::function<void(const ChunkId&)>>> recordListeners;
    bool generationMismatchFlag = false, generationCheckedFlag = false, nonIntegerWarned = false;
    uint64_t setupSeed = 0;
    // S26: the network schema and its hash (built last in the constructor)
    NetSchema schemaOfNet;
    uint64_t schemaHashOfNet = 0;
    EnvironmentSetup envSetup;
    // S28a: the collision assets (WorldSetup::collisionAssets) and the physics (its log consumer exists before any
    // entity)
    std::shared_ptr<const CollisionAssetList> collisionAssetList;
    std::unique_ptr<PhysicsWorld> physicsPtr;
    // S30: the piece types, the piece store and the piece render sets
    std::unique_ptr<PieceTypeList> pieceTypeList;
    std::unique_ptr<PieceStore> pieceStore;
    std::unique_ptr<PieceRenderSystem> pieceRenderSys;
    std::vector<ChunkId> pieceRefusalsLogged;
    bool pieceMissingLogged = false;
    // The checks of a piece key (role, space, slot, chunk, stamped counter); fatal: stop on a violation
    bool checkPieceWrite(const PieceKey& key, const char* operation, std::string* error) const;
    // checkPlacePiece; capRefusal: set when only the caps refuse (placePiece refuses without stopping then)
    bool placeChecks(SpaceId space, PieceTypeId type, const Vec3& position, const Quat& rotation, std::string* error,
                     bool* capRefusal) const;
    // The applies of the writes (at the flush or at once)
    bool applyPlacePiece(const PieceKey& key, PieceTypeId type, const Vec3& position, const Quat& rotation,
                         uint64_t owner);
    void applyRemovePiece(const PieceKey& key);
    void applyPieceUpdate(const PieceKey& key, const std::optional<bool>& lightOn,
                          const std::optional<std::vector<uint8_t>>& state);
    // S30b: the host state list entry of an applied piece write (the chunk and its sequence after the bump)
    void appendPieceEntry(const ChunkId& chunk, PieceEntry&& e);
    // The effective view of a piece (stamped: the plan with the overrides; placed: the store)
    std::optional<PieceView> pieceViewOf(const PieceKey& key) const;
    double accumulator    = 0;
    double scale          = 1;
    bool paused           = false;
    bool flushing         = false;
    uint64_t steps        = 0;
    uint64_t dropped      = 0;
    double hostStepOffset = 0;  // a client's estimated host step - its step index (HostClock)
    Phase phase           = Phase::None;
};

// ---- template definitions ------------------------------------------------------------------------------------------

template <class T, class... A>
void World::add(Entity e, A&&... args)
{
    static_assert(T::id != ComponentId(EngineComponent::Behaviour), "Behaviour is added by spawn<T>");
    static_assert(T::id != ComponentId(EngineComponent::Persistent), "Persistent is added by makePersistent");
    checkNotParallel("add");
    T value = makeComponent<T>(std::forward<A>(args)...);
    // S26c: inside a declared system the call is routed: replayed (this function again, with its checks) after the
    // level in registration order
    if (SystemTask* task = routedTask(this, "add"))
    {
        task->defer(makeCommand([e, v = std::move(value)](World& w) mutable { w.add<T>(e, std::move(v)); }));
        return;
    }
    // During a flush an entity (or a parent) reserved later in the phase is not active yet: the add follows its
    // activation
    bool defer = deferring() || (flushing && reg.reserved(e));
    if constexpr (T::id == ComponentId(EngineComponent::Parent))
        defer = defer || (flushing && reg.reserved(value.entity));
    if (defer)
    {
        SAIGA_ASSERT(reg.alive(e) || reg.reserved(e), std::string("add<") + T::name + ">: the entity is not alive");
        // Whether e has T is checked when the command is applied (earlier commands of the phase may add or remove T:
        // remove + add re-parents, §7.4); the flush asserts with the component and the entity named
        if constexpr (T::id == ComponentId(EngineComponent::Parent))
        {
            // The parent must exist now (it may be destroyed before the flush; then the child follows it); refused in
            // every build
            if (!reg.alive(value.entity) && !reg.reserved(value.entity))
            {
                SAIGA_ASSERT(false, "add<Parent>: the parent is not alive");
                return;
            }
        }
        record(makeCommand([e, v = std::move(value)](World& w) mutable { w.addNow<T>(e, std::move(v)); }));
        return;
    }
    addNow<T>(e, std::move(value));
}

template <class T>
void World::remove(Entity e)
{
    checkNotParallel("remove");
    if (SystemTask* task = routedTask(this, "remove"))
    {
        task->defer(makeCommand([e](World& w) { w.remove<T>(e); }));
        return;
    }
    if (deferring() || (flushing && reg.reserved(e)))
    {
        SAIGA_ASSERT(reg.alive(e) || reg.reserved(e), std::string("remove<") + T::name + ">: the entity is not alive");
        record(makeCommand([e](World& w) { w.removeNow<T>(e); }));
        return;
    }
    removeNow<T>(e);
}

template <class T>
void World::addNow(Entity e, T&& value)
{
    // A command on an entity destroyed earlier in the same flush is dropped
    if (flushing && !reg.alive(e)) return;
    if (loadHookPhase && !checkLoadHook("add", e, T::id)) return;
    // Two deferred adds (hooks see the state before the flush): refused in every build (the pool must not get a
    // second entry)
    if (reg.alive(e) && reg.has<T>(e))
    {
        SAIGA_ASSERT(false, std::string("add<") + T::name + ">: the entity already has " + T::name);
        return;
    }
    if constexpr (T::id == ComponentId(EngineComponent::Parent))
    {
        // Ownership is defined on roots (§13.3): an owned root cannot become a child; refused in every build
        if (reg.alive(e) && reg.has<NetOwner>(e))
        {
            SAIGA_ASSERT(false, "add<Parent>: the entity has a NetOwner (ownership is defined on roots, §13.3)");
            return;
        }
        // A parent that is gone: the child follows it (destroyed); a cycle asserts
        if (!acceptParent(e, value.entity)) return;
        if (netChangeRefused(e, T::id, true, value.entity)) return;
        if (clientAttachRefused(e, value.entity)) return;
    }
    if constexpr (T::id == ComponentId(EngineComponent::NetOwner))
    {
        if (!isHost())
        {
            // Refused in every build: ownership comes from the host (the replication adds it through its own path)
            SAIGA_ASSERT(false, "add<NetOwner> on a client (ownership is set by the host, §13.3)");
            return;
        }
        if (reg.alive(e) && reg.has<Parent>(e))
        {
            SAIGA_ASSERT(false, "NetOwner on a child (ownership is defined on roots, §13.3)");
            return;
        }
        if (netChangeRefused(e, T::id, true, Entity{})) return;
    }
    // RenderInstance: the add path of renderMeshWritten (an unknown name is logged and kept, not drawn)
    if constexpr (T::id == ComponentId(EngineComponent::RenderInstance)) validateRenderInstance(e, value);
    // Everything that can allocate first (the log record, the parent's count slot); after the add nothing can fail
    auto record = log.prepare(1);
    if constexpr (T::id == ComponentId(EngineComponent::Persistent))
    {
        SAIGA_ASSERT(value.persistentId.valid() && !persistentIndex.count(value.persistentId.value),
                     "Persistent: the ID is invalid or already used");
    }
    if constexpr (T::id == ComponentId(EngineComponent::Parent))
    {
        const Entity parent               = value.entity;
        const std::vector<Entity> subtree = subtreeToFollow(e, parent);
        reserveChildSlot(parent);
        reg.add<T>(e, std::move(value));
        changeChildCount(parent, +1);
        hierarchyDirty  = true;
        ownerCacheDirty = true;
        followParentSpace(e, subtree);
    }
    else if constexpr (T::id == ComponentId(EngineComponent::Persistent))
    {
        // The index entry first (it allocates), rolled back if the add fails
        const uint64_t id = value.persistentId.value;
        persistentIndex.emplace(id, e);
        try
        {
            reg.add<T>(e, std::move(value));
        }
        catch (...)
        {
            persistentIndex.erase(id);
            throw;
        }
    }
    else
        reg.add<T>(e, std::move(value));
    if constexpr (T::id == ComponentId(EngineComponent::NetOwner)) ownerCacheDirty = true;
    record.append(e, T::id, true);
}

template <class T>
void World::removeNow(Entity e)
{
    if (flushing && !reg.alive(e)) return;
    if (loadHookPhase && !checkLoadHook("remove", e, T::id)) return;
    // Two deferred removes, or none to remove: refused in every build
    if (!reg.alive(e) || !reg.has<T>(e))
    {
        SAIGA_ASSERT(false, std::string("remove<") + T::name + ">: the entity has no " + T::name);
        return;
    }
    if ((reg.flags(e) & (Registry::kWorldState | Registry::kSpaceState)) &&
        (reg.isGlobal(T::id) || reg.isSpaceState(T::id)))
    {
        // Refused in every build: global<T>() and spaceState<T>() rely on them
        SAIGA_ASSERT(false, std::string("remove<") + T::name + ">: world-state components cannot be removed");
        return;
    }
    if constexpr (T::id == ComponentId(EngineComponent::NetOwner))
        if (!isHost())
        {
            // Refused in every build: ownership comes from the host (the replication removes it through its own path)
            SAIGA_ASSERT(false, "remove<NetOwner> on a client (ownership is set by the host, §13.3)");
            return;
        }
    if constexpr (T::id == ComponentId(EngineComponent::Parent) || T::id == ComponentId(EngineComponent::NetOwner))
        if (netChangeRefused(e, T::id, false, Entity{})) return;
    auto record = log.prepare(1);
    if constexpr (T::id == ComponentId(EngineComponent::Behaviour))
    {
        // The object may be running (a hook removing its own Behaviour): released when no hook runs
        retired.reserve(retired.size() + 1);
        if (reg.read<T>(e).object) retired.push_back(std::move(reg.get<T>(e).object));
    }
    if constexpr (T::id == ComponentId(EngineComponent::Parent))
    {
        changeChildCount(reg.read<Parent>(e).entity, -1);
        hierarchyDirty = true;
    }
    if constexpr (T::id == ComponentId(EngineComponent::Parent) || T::id == ComponentId(EngineComponent::NetOwner))
        ownerCacheDirty = true;
    if constexpr (T::id == ComponentId(EngineComponent::Persistent))
        persistentIndex.erase(reg.read<T>(e).persistentId.value);
    reg.remove<T>(e);
    record.append(e, T::id, false);
    if constexpr (T::id == ComponentId(EngineComponent::Behaviour)) releaseRetired();
}

}  // namespace Engine
}  // namespace Saiga
