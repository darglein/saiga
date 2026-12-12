/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The state of a PhysicsWorld (the pimpl of physics/PhysicsWorld.h), shared by the physics sources: the spaces' Jolt
// systems, the entity bodies, the world colliders' table, the contact sets (P9), Jolt's job system and temp allocator.
// Physics sources only (S28 P4).

#pragma once

#include "saiga/core/math/ChunkId.h"
#include "saiga/core/math/Quaternion.h"
#include "saiga/core/math/Types.h"
#include "saiga/engine/ecs/Entity.h"
#include "saiga/engine/physics/PhysicsConfig.h"
#include "saiga/engine/physics/PhysicsTypes.h"
#include "saiga/engine/physics/PhysicsWorld.h"
#include "saiga/engine/physics/internal/CharacterBodies.h"
#include "saiga/engine/physics/internal/ColliderCells.h"
#include "saiga/engine/physics/internal/JoltIncludes.h"
#include "saiga/engine/physics/internal/Proxies.h"
#include "saiga/engine/physics/internal/SpaceSystem.h"
#include "saiga/engine/physics/internal/TerrainCollider.h"
#include "saiga/engine/physics/internal/VehicleBodies.h"
#include "saiga/engine/terrain/SampleRect.h"
#include "saiga/engine/world/Events.h"

#include <functional>
#include <map>
#include <memory>
#include <set>
#include <tuple>
#include <vector>

namespace Saiga
{
namespace Engine
{
class World;
struct Collider;
class CollisionAssetList;
struct ChunkPlacement;

namespace PhysicsDetail
{
// A world collider (not an entity body): its kind (HitKind Terrain / Floor / Cell / SetupStatic), the chunk and the
// cell (SetupStatic: cell = the static's index)
struct ColliderKey
{
    HitKind kind  = HitKind::None;
    SpaceId space = 0;
    int32_t x = 0, z = 0;
    uint32_t cell = 0;
    bool operator<(const ColliderKey& o) const
    {
        return std::tie(kind, space, x, z, cell) < std::tie(o.kind, o.space, o.x, o.z, o.cell);
    }
    bool operator==(const ColliderKey& o) const
    {
        return kind == o.kind && space == o.space && x == o.x && z == o.z && cell == o.cell;
    }
    ChunkId chunk() const
    {
        ChunkId c;
        c.space = space;
        c.x     = x;
        c.z     = z;
        return c;
    }
};

// The key of a touching pair (P9): entity a (the smaller index), then entity b or a world collider (after entities)
struct PairKey
{
    uint32_t aIndex = 0, aGen = 0;
    bool world      = false;
    uint32_t bIndex = 0, bGen = 0;
    ColliderKey collider;
    bool operator<(const PairKey& o) const
    {
        return std::tie(aIndex, aGen, world, bIndex, bGen, collider) <
               std::tie(o.aIndex, o.aGen, o.world, o.bIndex, o.bGen, o.collider);
    }
};

struct PairState
{
    std::set<SubKey> subs;
    // Sleep-caused removals keep the pair (P9) until a body of it is active again
    bool retained = false;
    SpaceId space = 0;
    JPH::BodyID body1, body2;
};

// An entity body (P7, P8)
struct BodyEntry
{
    Entity entity;
    SpaceId space = 0;
    JPH::BodyID id;
    MotionType type      = MotionType::Dynamic;  // RigidBody::type as applied
    bool forcedKinematic = false;                // a client-owned root (§13.3)
    bool character       = false;                // S29a: the host's body of a client-owned character (C6)
    bool child           = false;
    bool frozen          = false;  // not Simulated: Static in Jolt
    bool held            = false;  // streaming: on a chunk without a built collider (Static in Jolt)
    bool sensor          = false;
    bool triangleMesh    = false;
    CollisionLayer layer = CollisionLayer::Auto;
    double radius        = 1;  // a bounding radius of the shape around the entity (collision sets, the held check)
    // The last written pose (read back from Transform) or the last kinematic target; the last written velocities
    Vec3 lastPos = Vec3::Zero();
    Quat lastRot = Quat::Identity();
    Vec3 lastLin = Vec3::Zero(), lastAng = Vec3::Zero();
    // The RigidBody fields the body was created or last updated with
    double mass = 1, linearDamping = 0.05, angularDamping = 0.05, gravityFactor = 1;
    bool continuous      = false;
    bool kinematicMoving = false;  // a MoveKinematic in the last step (its velocity is cleared when it stops)
    // S29b: the body of a client-owned character got its moveVelocity and the step-ahead pose after the update
    // (restored before the next one)
    bool characterVelocity    = false;
    bool activeBefore         = false;
    JPH::EMotionType joltType = JPH::EMotionType::Static;  // the motion type set in Jolt

    MotionType effectiveType() const
    {
        if (frozen || held) return MotionType::Static;
        if (forcedKinematic) return MotionType::Kinematic;
        return type;
    }
};

// The world colliders of a chunk (P11, P14): the terrain height field (spaces with terrain) and the compound cells
struct ChunkColliders
{
    JPH::BodyID terrain;
    JPH::Ref<JPH::HeightFieldShape> heightField;
    int32_t ref = 0, samples = 0, spacing = 1;
    struct Cell
    {
        uint32_t index = 0;
        JPH::BodyID body;
        std::vector<InstanceKey> keys;  // the tier-1 instances it holds
        bool hasReSnap   = false;
        uint32_t members = 0;
        std::vector<PieceKey> pieceKeys;  // S30: the pieces it holds (sub-shape user data 1 + index)
    };
    std::vector<Cell> cells;  // sorted by index
    // What the cells were built with: the effective placement version and the tombstones
    uint16_t placementVersion = 0;
    std::vector<InstanceKey> tombstones;
    // A body could not be created (maxBodies exhausted): the chunk is not ready and is built again once capacity is
    // freed (CodeRabbit: a failed build was published as ready and released held bodies)
    bool incomplete = false;
};

// A chunk whose colliders are being built on the pool (P12): the request's token (a late result of a dropped or reset
// request is discarded) and what changed since the request (applied with the result)
struct PendingChunk
{
    uint64_t token = 0;
    SampleRect box;  // the union of the terrain changes that touched the chunk
    bool recordChanged = false;
    // S30 (Q12): the chunk's pieces changed since the request (the cells are rebuilt after the build applies)
    bool piecesChanged = false;
};

// What a chunk's build produced (pool or main thread)
struct ChunkBuild
{
    bool terrain = false;
    JPH::Ref<JPH::HeightFieldShape> heightField;
    int32_t ref = 0, samples = 0, spacing = 1;
    std::string error;
    std::vector<CellBuild> cells;
    uint16_t placementVersion = 0;
    std::vector<InstanceKey> tombstones;
};

// A bounding radius of a collider around its entity (shape and offset)
double colliderRadius(const Collider& c, const CollisionAssetList& assets);

}  // namespace PhysicsDetail

struct PhysicsWorld::Impl
{
    using SpaceSystem    = PhysicsDetail::SpaceSystem;
    using BodyEntry      = PhysicsDetail::BodyEntry;
    using ColliderKey    = PhysicsDetail::ColliderKey;
    using PairKey        = PhysicsDetail::PairKey;
    using PairState      = PhysicsDetail::PairState;
    using SubKey         = PhysicsDetail::SubKey;
    using ChunkColliders = PhysicsDetail::ChunkColliders;
    using PendingChunk   = PhysicsDetail::PendingChunk;
    using ChunkBuild     = PhysicsDetail::ChunkBuild;

    Impl(World& world, PhysicsWorld& self);
    ~Impl();

    World& w;
    PhysicsWorld& self;
    PhysicsConfig cfg;
    int consumer = -1;

    // ---- spaces (PhysicsWorld.cpp)
    std::vector<std::unique_ptr<SpaceSystem>> spaces;  // by SpaceId (null: no system yet)
    SpaceSystem* space(SpaceId s) const { return s < spaces.size() ? spaces[s].get() : nullptr; }
    // The space's system (created with its floor plane and setup statics on first use)
    SpaceSystem& ensureSpace(SpaceId s);
    JPH::JobSystem& jobSystem();
    JPH::TempAllocator& tempAllocator();
    std::unique_ptr<JPH::TempAllocator> temp;
    std::unique_ptr<JPH::JobSystem> jobs;
    int jobThreadsNow = 0;
    int workerThreads = 1;

    // ---- world colliders: the user data slots
    std::vector<ColliderKey> colliderSlots;
    std::vector<uint32_t> freeColliderSlots;
    uint64_t addColliderSlot(const ColliderKey& key);
    void freeColliderSlot(uint64_t userData);
    // A static body of a world collider (NonMoving); invalid on a full system (counted)
    JPH::BodyID addStaticCollider(SpaceSystem& s, const JPH::Shape* shape, const JPH::RVec3& position,
                                  const JPH::Quat& rotation, const ColliderKey& key, float friction = 0.5f);
    void removeStaticCollider(SpaceSystem& s, JPH::BodyID& id);

    // ---- collision assets (CollisionAssets.cpp)
    std::vector<JPH::RefConst<JPH::Shape>> assetShapes;
    std::vector<uint8_t> assetState;  // 0: not tried, 1: created, 2: failed
    const JPH::Shape* assetShape(int index);

    // ---- bodies (BodySync.cpp)
    std::map<uint32_t, BodyEntry> bodies;  // by entity index
    std::vector<Entity> marked;            // (re)creation in log order
    std::set<Entity> markedSet;
    std::set<Entity> logged;  // entities with a logged refusal (one line each)
    void consumeLog();
    void markForCreation(Entity e);
    void createMarked();
    void createBody(Entity e);
    // A non-static root body whose bounds touch a chunk without built colliders (streaming, §12.3)
    bool heldOnColliders(const BodyEntry& b, const Vec3& position);
    void removeBody(uint32_t index);
    // The body's shape from its Collider (null: refused, logged)
    JPH::RefConst<JPH::Shape> colliderShape(Entity e, bool dynamic, bool& triangleMesh);
    void syncBodies(double dt);
    void writeBack();
    void updateChildren();
    // S29b (C6): after the update the host's bodies of client-owned characters carry the owner's commanded velocity
    // (CharacterBody::moveVelocity) and lie one step ahead along it, so the host's characters are pushed by them as by
    // a local character (Jolt's moving-contact rule); the sync before the next update restores their pose
    void characterBodyVelocities(double dt);
    void setMotion(BodyEntry& b, MotionType t);
    void logOnce(Entity e, const std::string& message);

    // The entity of a body or a character's inner body by entity index (Entity{}: none)
    Entity entityAt(uint32_t index) const;

    // ---- characters (CharacterBodies.cpp, S29a)
    std::map<uint32_t, PhysicsDetail::CharacterEntry> characters;  // by entity index
    // Characters whose inner body could not be created (maxBodies): retried when capacity is freed (C4b)
    std::set<Entity> characterOverflow;
    // The entity's components form a valid character (C2; checkType: RigidBody must be Kinematic, the host); logged
    bool characterSetupValid(Entity e, bool checkType);
    void createCharacter(Entity e);
    void removeCharacter(uint32_t index);
    void rebuildCharacterList(SpaceSystem& s);
    // The mover (characterPhysicsSystem): the owned, simulated characters in entity order
    void stepCharacters(double dt);
    int scopeCharacters = -1, counterCharacters = -1;

    // ---- client proxies (Proxies.cpp, S29b C13)
    std::map<uint32_t, PhysicsDetail::ProxyEntry> proxies;  // by entity index
    std::map<std::string, double> assetRadius;  // the bounding radius of a mesh asset at the origin (S29b, proxies)
    // Clients: create, remove and place the proxies around the own players and characters (in entity order)
    void updateProxies();
    bool createProxy(Entity e, SpaceId space, const Vec3& position, const Quat& rotation);
    void removeProxy(uint32_t index);
    // The proxy of e (null: none)
    const PhysicsDetail::ProxyEntry* proxyOf(Entity e) const;
    std::vector<Entity> proxyCandidates;

    // ---- pushes (CharacterPush.cpp, S29b C14)
    // Client, after the mover: per (character, proxy of a host-owned non-character) the deepest contact, sent as
    // PushImpulse
    void sendPushes(Entity character, const JPH::CharacterVirtual& v, const Vec3& velocity);
    // Host: the validated pushes of the current host step, applied before the update in key order
    std::map<PhysicsDetail::PushKey, PhysicsDetail::QueuedPush> pushQueue;
    void applyPushes(double dt);

    // ---- wheeled vehicles (VehicleBodies.cpp, S28b P19)
    std::map<uint32_t, PhysicsDetail::VehicleEntry> vehicles;  // by entity index
    // The entity's WheeledVehicle can be created on a body of this type (host, dynamic root); null: none (logged)
    const WheeledVehicle* vehicleOf(Entity e, const BodyEntry& b);
    // The body's shape with the vehicle's centre of mass offset
    JPH::RefConst<JPH::Shape> vehicleShape(const WheeledVehicle& v, JPH::RefConst<JPH::Shape> shape);
    // The constraint on the new body, its state restored from the component
    void createVehicle(BodyEntry& b, const WheeledVehicle& v);
    void removeVehicle(uint32_t index);
    // Before the update: the input and the enabled state (a frozen, held or not dynamic body: disabled)
    void syncVehicles();
    // After the update: the state of vehicles whose body was active before or after it
    void writeVehicles();

    // ---- contacts (PhysicsSystem.cpp)
    std::map<PairKey, PairState> touching;
    std::map<SubKey, PairKey> subToPair;
    // The pair key of two bodies' user data (false: not an entity pair or entity-world pair); swapped: body 1 is b
    bool pairKeyOf(uint64_t user1, uint64_t user2, PairKey& key, bool& swapped) const;
    void processContacts();
    void eraseContactsOf(uint32_t entityIndex);
    void eraseContactsOfBody(SpaceId space, JPH::BodyID id);

    // ---- chunk colliders (ColliderPart.cpp, TerrainCollider.cpp, CollisionSet.cpp)
    std::map<ChunkId, ChunkColliders> chunkColliders;  // built
    std::map<ChunkId, PendingChunk> pendingChunks;     // requested on the pool
    uint64_t nextToken = 1;
    // Late pool completions check it (the World may be gone)
    std::shared_ptr<bool> alive = std::make_shared<bool>(true);
    // Worlds without streaming: the chunks the collision sets hold (built or pending)
    std::set<ChunkId> setChunks;
    // The chunk wants colliders: a space with terrain (S28a step 5 adds cells)
    bool wantsColliders(const ChunkId& chunk);
    // The chunk's colliders are built (true for a chunk that wants none)
    bool chunkReady(const ChunkId& chunk);
    // The chunks a box around (x, z) with radius r touches, clamped to the space
    void chunksAround(SpaceId space, double x, double z, double r, std::vector<ChunkId>& out) const;
    // Synchronous build (the residency's synchronous mode, required set chunks, rebuilds): a pending request is
    // superseded
    void buildChunkNow(const ChunkId& chunk);
    // A pool job from the chunk's state now (P12); done() after the result was applied (or discarded)
    void requestChunk(const ChunkId& chunk, int priority, std::function<void()> done);
    void applyChunkBuild(const ChunkId& chunk, ChunkBuild&& build);
    void dropChunk(const ChunkId& chunk);
    void resetColliders();
    void terrainChanged(SpaceId space, const SampleRect& box);
    bool currentHeights(const ChunkId& chunk, PhysicsDetail::ChunkHeights& out) const;
    void patchTerrain(const ChunkId& chunk, ChunkColliders& c, const SampleRect& box);
    void rebuildTerrain(const ChunkId& chunk, ChunkColliders& c);
    void attachResidency();
    // The contact events of the last physics step and its index (re-emitted when that step was aborted)
    std::vector<ContactEvent> lastContacts;
    uint64_t lastContactsStep = ~uint64_t(0);
    // Chunks with an incomplete build (sorted) and whether a body was removed since: retried at the physics step
    std::set<ChunkId> incompleteChunks;
    bool capacityFreed = false;
    void retryIncomplete();
    void updateCollisionSets();

    // ---- compound cells (ColliderCells.cpp)
    // Per space: bit 1 terrain, bit 2 cells (the generator has a non-cosmetic slot or a prefab static part whose mesh
    // has a collision asset). Computed on the main thread when the plans are known (attach, the step-start hook after
    // a reset), so the readiness queries of declared systems only read them (CodeRabbit: the lazy fill raced, and
    // World::spaceHasTerrain needed the Residency resource)
    std::vector<uint8_t> spaceFlags;
    bool spaceFlagsDirty = true;
    int stepStartHook    = -1;
    void refreshSpaceFlags();
    bool spaceHasCells(SpaceId space);
    bool spaceHasTerrainColliders(SpaceId space);
    void prepareCells(const ChunkId& chunk, PhysicsDetail::CellInputs& in);
    std::shared_ptr<const ChunkPlacement> placementNow(const ChunkId& chunk, uint16_t version) const;
    // false if a cell's body could not be created (the caller marks the chunk incomplete)
    bool addCells(const ChunkId& chunk, ChunkColliders& c, std::vector<PhysicsDetail::CellBuild>&& cells);
    void removeCells(const ChunkId& chunk, ChunkColliders& c, const std::vector<uint32_t>& only);
    // Synchronous (only: these cells, sorted; empty: all)
    void rebuildCells(const ChunkId& chunk, ChunkColliders& c, const std::vector<uint32_t>& only);
    void recordChanged(const ChunkId& chunk);
    void piecesChanged(const ChunkId& chunk, PieceChange kind, const Vec3& position);
    // S30: wakes the bodies over the chunk grown by kMaxPieceRadius (a piece overhangs into the neighbours)
    void wakePieceReach(const ChunkId& chunk);
    void reSnapCells(const ChunkId& chunk, ChunkColliders& c, const SampleRect& box);
    // Some space has terrain (the held check of bodies); a scratch list
    bool anyTerrain = false;
    std::vector<ChunkId> scratchChunks;

    // ---- statistics and profiling
    PhysicsStats statistics;
    uint32_t overflowKinds = 0;  // logged once per kind
    void countOverflow(uint32_t kind, const char* what);
    int scopeSync = -1, scopeUpdate = -1, scopeWriteback = -1;
    int counterBodies = -1, counterActive = -1, counterContacts = -1;
};

}  // namespace Engine
}  // namespace Saiga
