/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// World: registration, commands, the step loop, advance and the hash.

#include "saiga/engine/world/World.h"

#include "saiga/engine/components/CharacterBody.h"
#include "saiga/engine/components/EngineComponents.h"
#include "saiga/engine/components/LocalTransform.h"
#include "saiga/engine/components/Parent.h"
#include "saiga/engine/components/PendingTransition.h"
#include "saiga/engine/components/Player.h"
#include "saiga/engine/components/RenderPose.h"
#include "saiga/engine/components/SpaceLink.h"
#include "saiga/engine/content/ChunkRecords.h"
#include "saiga/engine/content/ContentConvert.h"
#include "saiga/engine/content/GenerationPipeline.h"
#include "saiga/engine/content/GeneratorList.h"
#include "saiga/engine/content/StoredBaseConversion.h"
#include "saiga/engine/content/StoredBases.h"
#include "saiga/engine/content/Systems.h"
#include "saiga/engine/content/Tombstones.h"
#include "saiga/engine/core/Hash.h"
#include "saiga/engine/core/Log.h"
#include "saiga/engine/ecs/EntityLog.h"
#include "saiga/engine/gameplay/Behaviour.h"
#include "saiga/engine/gameplay/Systems.h"
#include "saiga/engine/net/Replication.h"
#include "saiga/engine/net/Varint.h"
#include "saiga/engine/physics/CpuCheck.h"
#include "saiga/engine/pieces/PieceRenderSystem.h"
#include "saiga/engine/pieces/PieceStore.h"
#include "saiga/engine/pieces/PieceTypeList.h"
#include "saiga/engine/save/ChunkStore.h"
#include "saiga/engine/save/EntityUnloading.h"
#include "saiga/engine/save/SaveDirectory.h"
#include "saiga/engine/save/SaveDirectoryFormat.h"
#include "saiga/engine/save/Systems.h"
#include "saiga/engine/streaming/ChunkResidency.h"
#include "saiga/engine/streaming/SimulationSet.h"
#include "saiga/engine/streaming/Systems.h"
#include "saiga/engine/sync/ExtractSystem.h"
#include "saiga/engine/sync/RenderSink.h"
#include "saiga/engine/terrain/HookGenerator.h"
#include "saiga/engine/terrain/TerrainEditStore.h"
#include "saiga/engine/terrain/TerrainSystem.h"
#include "saiga/engine/world/Events.h"
#include "saiga/engine/world/TransformSystem.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <stdexcept>

#include <unordered_set>

namespace Saiga
{
namespace Engine
{

std::optional<HookGrassRule> grassRuleOf(const Generator& g)
{
    // A hook generator's exact thresholds (its masks stay byte-equal to S20's); another generator's integer rule
    if (const HookGenerator* h = dynamic_cast<const HookGenerator*>(&g)) return h->grassRule();
    const GrassEditRule r = g.grassEditRule();
    if (!r.enabled) return std::nullopt;
    HookGrassRule out;
    out.minNormalY  = double(r.minNormalYQ16) / 65536.0;
    out.minAboveSea = double(r.minAboveSeaUnits) / 1024.0;
    return out;
}

World::World(const WorldSetup& setup)
    : events(&reg),
      pool(std::max(0, setup.workerThreads - 1)),
      rng(setup.seed),
      contextPtr(setup.context),
      contextType(setup.contextType),
      config(setup.config),
      stepDt(1.0 / setup.config.stepsPerSecond)
{
    // S28a (P2): the physics code needs an x86-64-v3 CPU (a no-op after the load-time check)
    checkPhysicsCpu();
    SAIGA_ASSERT(setup.workerThreads >= 1, "WorldSetup::workerThreads must be at least 1 (the calling thread)");
    SAIGA_ASSERT(std::isfinite(setup.config.stepsPerSecond) && setup.config.stepsPerSecond > 0 &&
                     setup.config.maxStepsPerAdvance >= 1,
                 "invalid WorldConfig");
    reg.setJobPool(&pool);
    parallelFlag = setup.parallelSchedule;
    // S30: the piece store and the (filled after the collision assets) type list exist before anything reads them
    pieceTypeList = std::make_unique<PieceTypeList>();
    pieceStore    = std::make_unique<PieceStore>();
    envSetup      = setup.environment;
    // The spaces (S20) and their content generation (S23a, phase A of the pipeline): the templates are checked first (a
    // template error is a setup error, fatal in every build, D1), then the generators, the space list and every plan
    {
        validateSpaceTemplates(setup.config.spaceTemplates, setup.config.streaming);
        setupSeed                             = setup.seed;
        generationSetup.seed                  = setup.seed;
        generationSetup.config.spaceTemplates = setup.config.spaceTemplates;
        generationSetup.generators            = setup.generators;
        generationSetup.dataDirectory         = setup.dataDirectory;
        std::shared_ptr<ContentCache> cache =
            setup.sharedContent ? setup.sharedContent : std::make_shared<ContentCache>();
        GenerationPlans plans = GenerationPipeline::build(setup, GenerationPins(), *cache);
        if (!plans.ok()) SAIGA_EXIT_ERROR("content generation: " + plans.error);
        const std::string retirement = GenerationPipeline::checkRetirement(plans);
        if (!retirement.empty()) SAIGA_EXIT_ERROR("content generation: " + retirement);
        storedBaseStore = std::make_shared<StoredBases>();
        pipeline        = std::make_unique<GenerationPipeline>(std::move(plans), std::move(cache), storedBaseStore);
        chunkRecords    = std::make_unique<ChunkRecords>();
        std::vector<TerrainSpace> spaces;
        std::vector<SpaceTemplate> templates;
        for (size_t i = 0; i < pipeline->spaceCount(); ++i)
        {
            const SpaceGeneration& g = pipeline->space(SpaceId(i));
            TerrainSpace t;
            t.settings   = g.settings;
            t.seed       = g.instance.seed;
            t.source     = pipeline->heightSource(SpaceId(i));
            t.hasTerrain = g.hasTerrain;
            // S23b (E3): the grass masks from the generator, or S20's rule with a hook generator's thresholds
            t.generatorMasks = !g.generator->legacyTerrain();
            if (t.generatorMasks) t.content = pipeline->contentSource(SpaceId(i));
            t.grassRule = grassRuleOf(*g.generator);
            templates.push_back(g.settings);
            spaces.push_back(std::move(t));
        }
        terrainSys       = std::make_unique<TerrainSystem>(std::move(spaces));
        terrainEditStore = std::make_unique<TerrainEditStore>(templates);
        terrainSys->setEdits(terrainEditStore.get());
        terrainSys->setPlacementVersions([this](const ChunkId& c) { return effectivePlacementVersion(c); });
        // S27d: the conversion of retired records into stored bases (host; started by loads)
        baseConversion = std::make_unique<StoredBaseConversion>(*this);
        // S23b: the content render sets and their part of the view updates
        contentRenderSys = std::make_unique<ContentRenderSystem>(*this);
        // S27a: the far nodes after the content sets (both run)
        farContentSys = std::make_unique<FarContentSystem>(*this);
        // S30: the piece sets (synchronous, also in far-content spaces and spaces without tier-1 content)
        pieceRenderSys = std::make_unique<PieceRenderSystem>(*this);
        terrainSys->setContentView(
            [this](SpaceId space, const Vec3& camera, bool complete, double deadline)
            {
                pieceRenderSys->viewUpdate(space, camera);
                const bool content  = contentRenderSys->viewUpdate(space, camera, complete, deadline);
                const bool farNodes = farContentSys->viewUpdate(space, camera, complete, deadline);
                return content && farNodes;
            });
        // The far disk cache: the world's far spaces' plan directories are stamped and the cache bounded
        pipeline->cache().setFarBudget(size_t(setup.farCache.memoryBytes));
        farDiskCache = std::make_shared<FarCache>(setup.farCache);
        if (farDiskCache->enabled())
        {
            std::vector<std::string> plans;
            for (size_t i = 0; i < pipeline->spaceCount(); ++i)
                if (pipeline->space(SpaceId(i)).settings.farLevels > 0)
                    plans.push_back(FarCache::planDirectory(pipeline->space(SpaceId(i))));
            farDiskCache->openWorld(plans);
        }
        farContentSys->setDiskCache(farDiskCache);
    }
    extractor = std::make_unique<ExtractSystem>(*this);
    // Before any entity exists: every create reaches the grid through the log
    gridConsumer = log.addConsumer();
    // S28a: the physics (its log consumer, before any entity; Jolt and the spaces' systems on first use)
    physicsPtr = std::make_unique<PhysicsWorld>(*this);
    // S24: the residency and the Simulated evaluation (used only with WorldConfig::streaming; the consumer is created
    // only then, so worlds without streaming keep their log)
    residencyPtr = std::make_unique<ChunkResidency>(*this);
    simulation   = std::make_unique<SimulationSet>(*this);
    if (config.streaming) simulation->attach();
    // S25: the chunk store (every world), the unloading (a streaming host, G18); the pool notifies the IO lane before
    // a reset
    store     = std::make_unique<ChunkStore>();
    unloading = std::make_unique<EntityUnloading>(*this);
    if (config.streaming && setup.role == NetRole::Host) unloading->attach();
    terrainSys->beforePoolReset = [this]()
    {
        if (saveDir) saveDir->beforePoolReset();
    };

    // Engine lists first, then the game's (§7.9, §18.2)
    registerEngineComponents(reg, setup);
    if (setup.components) setup.components(reg);
    reg.validateRegistration();

    EventRegistry eventRegistry(events);
    registerEngineEvents(eventRegistry);
    if (setup.events) setup.events(eventRegistry);
    events.validateRegistration();

    registerEngineSystems(systems);
    // S24: the residency update and the Simulated evaluation, phase 7 before stamping (stamping follows the ready
    // chunks)
    if (config.streaming)
    {
        systems.add(Phase::Streaming, "streaming", streamingSystem, RunOn::Both);
        systems.add(Phase::Streaming, "simulation", simulationSystem, RunOn::Both);
        // S25: the state entities of spaces that got a centre, before stamping and the chunk reloads
        systems.add(Phase::Streaming, "space_load", spaceLoadSystem, RunOn::Host);
    }
    // S23a: prefab stamping, the first system of phase 7, when some plan has sites or a generator in use is not legacy
    // (a load can replace the plans with the saved pins' plans, which may have sites; PR review: they were never
    // stamped); before setupProfiler: it gets its profiler scope. Legacy worlds (no sites possible) have neither
    if (pipeline->plans().anySites || pipeline->nonLegacy())
        systems.add(Phase::Streaming, "chunk_stamp", chunkStampSystem, RunOn::Host);
    // S25: the reloads, the records of resident chunks and the one unload pass; then the space unloads
    if (config.streaming)
    {
        systems.add(Phase::Streaming, "chunk_entities", chunkEntitySystem, RunOn::Host);
        systems.add(Phase::Streaming, "space_unload", spaceUnloadSystem, RunOn::Host);
    }
    if (setup.systems) setup.systems(systems);
    // S26c: the list is fixed now (WorldSetup owns it); the levels of both roles
    buildSchedules();

    if (setup.classes) setup.classes(classes);
    classes.validateRegistration();
    if (setup.migrations) setup.migrations(migrationList);
    if (setup.actions) setup.actions(actionNames);
    // Network messages: the engine's, then the game's (R-REG-1; errors are fatal in every build)
    registerEngineMessages(messages);
    messages.beginGameMessages();
    if (setup.messages) setup.messages(messages);
    net      = setup.transport;
    role     = setup.role;
    selfPeer = setup.localPeer;
    if (net && net->localPeer() != selfPeer)
        SAIGA_EXIT_ERROR("WorldSetup::localPeer " + std::to_string(selfPeer) + " differs from the transport's peer " +
                         std::to_string(net->localPeer()));
    if (role == NetRole::Host && selfPeer != 0) SAIGA_EXIT_ERROR("WorldSetup: the host is peer 0");
    if (role == NetRole::Client && (selfPeer == 0 || !net))
        SAIGA_EXIT_ERROR("WorldSetup: a client needs a transport and a peer other than 0");
    // S26: a client joins through the handshake (its JoinRequest goes out when the transport connects)
    joinStateValue = role == NetRole::Client ? JoinState::Joining : JoinState::Local;

    // Data files: an error stops the program in every build (R-DATA-1: a game must not run on half-read data)
    dataReadOnly = setup.sharedDataReadOnly;
    if (setup.sharedData)
        dataStore = setup.sharedData;
    else
    {
        DataTypeList types;
        if (setup.dataTypes) setup.dataTypes(types);
        dataStore = std::make_shared<DataStore>(std::move(types), setup.dataDirectory);
        std::string error;
        if (!dataStore->load(error)) SAIGA_EXIT_ERROR("data files: " + error);
    }

    prof.enabled = setup.profiling;
    setupProfiler();

    // Before the state entities: the host's replication consumer sees their creation (S16)
    repl = std::make_unique<Replication>(*this);
    // S27b (H12): a streaming client's coarse terrain shows the far edits of its region summaries
    if (role == NetRole::Client && config.streaming) terrainSys->setFarDeltas(&repl->regionSync());
    createStateEntities();
    // The game's meshes and materials by name (S19b); a sink set later receives them
    if (setup.renderAssets) setup.renderAssets(*this);
    // S28a (P15): the collision assets and setup statics, validated (fatal in every build)
    {
        validatePhysicsConfig(config.physics);
        auto assets = std::make_shared<CollisionAssetList>();
        if (setup.collisionAssets) setup.collisionAssets(*assets, *this);
        assets->validate(spaceCount());
        collisionAssetList = std::move(assets);
    }
    // S30 (Q5): the piece types, validated (fatal in every build) before phase B checks the prefabs' piece type names
    if (setup.pieceTypes) setup.pieceTypes(*pieceTypeList);
    pieceTypeList->validate(*collisionAssetList, config.physics);
    // Phase B of the content generation (S23a): the prefab entities against the classes, components and meshes
    const std::string contentError = GenerationPipeline::validateEntities(*this, pipeline->plans());
    if (!contentError.empty()) SAIGA_EXIT_ERROR("content generation: " + contentError);
    // S26 (D4): the network schema of the finished registration
    schemaOfNet     = NetSchema::fromWorld(*this);
    schemaHashOfNet = schemaOfNet.hash();
    // S26 (D18): on a streaming client a chunk is resident only with the host's snapshot applied (S24's mover hold,
    // stall counters and loading screen wait for it)
    if (config.streaming && role == NetRole::Client)
        residencyPtr->setModificationGate([this](const ChunkId& c) { return chunkSynced(c); });
    // S28a (P12): the colliders of a streaming world's chunks are a residency part (after S25's PartStored)
    physicsPtr->attachResidency();
}

bool World::chunkSynced(const ChunkId& chunk) const
{
    return isHost() || repl->chunkSync().state(chunk) == ClientChunkSync::State::Synced;
}

void World::replaceGeneration(GenerationPlans&& plans)
{
    // S28a (P12): the colliders of the old plans go first
    physicsPtr->resetColliders();
    pipeline->replacePlans(std::move(plans));
    std::vector<TerrainHeightSource> sources;
    std::vector<ContentSource> content;
    for (size_t i = 0; i < pipeline->spaceCount(); ++i)
    {
        sources.push_back(pipeline->heightSource(SpaceId(i)));
        content.push_back(pipeline->space(SpaceId(i)).generator->legacyTerrain() ? ContentSource()
                                                                                 : pipeline->contentSource(SpaceId(i)));
    }
    terrainSys->replaceSources(std::move(sources), std::move(content));
    // S23b: the content sets of the old plans; S24 (interface 5): the residency's held placements and pinned tiles
    // belong to the old plans, the next update requests every chunk again
    contentRenderSys->dropAll();
    farContentSys->dropAll();
    // S30: the piece sets (the stamped pieces belong to the plans)
    pieceRenderSys->dropAll();
    residencyPtr->dropAll();
}

void World::setupProfiler()
{
    stepScope = prof.scope("step");
    for (int p = kFirstPhase; p <= kLastPhase; ++p)
    {
        const std::string phasePath = std::string("step/phase:") + phaseName(Phase(p));
        phaseScopes[size_t(p)]      = prof.scope(phasePath);
        for (const SystemList::System& s : systems.systems(Phase(p)))
            systemScopes[size_t(p)].push_back(prof.scope(phasePath + "/system:" + s.name));
        flushScopes[size_t(p)] = prof.scope(phasePath + "/commands");
        // Terrain edits applied at the flush (S22)
        terrainEditScopes[size_t(p)] = prof.scope(phasePath + "/commands/terrain_edit");
    }
    // The extract after phase 8's systems, replication and interpolation (S19b)
    extractScope = prof.scope(std::string("step/phase:") + phaseName(Phase::Extract) + "/extract");
    // S24: the step start of a streaming world (the refresh and the evaluation of the changes between steps) and the
    // stall counter
    if (config.streaming)
    {
        stepStartScope = prof.scope("step/streaming_start");
        stallsCounter  = prof.counter("streaming/stalls");
    }
    entitiesCounter = prof.counter("entities");
    objectsCounter  = prof.counter("game_objects");
    updatedCounter  = prof.counter("objects_updated");  // behaviourSystem adds to it
    commandsCounter = prof.counter("commands_applied");
    recordsCounter  = prof.counter("structural_records");
    gridCounter     = prof.counter("grid_items");
    // S26c: the levels run concurrently per step
    levelsCounter = prof.counter("schedule.levels");
    if (net)
    {
        counterSentBytes     = prof.counter("net/sent_bytes");
        counterReceivedBytes = prof.counter("net/received_bytes");
        counterMessagesIn    = prof.counter("net/messages_in");
        counterMessagesOut   = prof.counter("net/messages_out");
        counterRejected      = prof.counter("net/rejected");
        // S26: the host's chunk snapshots per step
        counterSnapshotBytes = prof.counter("net/chunk_snapshot_bytes");
        counterSnapshots     = prof.counter("net/chunk_snapshots");
    }
}

void World::createStateEntities()
{
    // The world-state entity and one space-state entity per space (SpaceId order, S21) exist when components are
    // registered for them (§7.8)
    bool anyGlobal = false, anySpace = false;
    for (size_t id = 0; id < kMaxComponents; ++id)
    {
        anyGlobal = anyGlobal || reg.isGlobal(ComponentId(id));
        anySpace  = anySpace || reg.isSpaceState(ComponentId(id));
    }
    if (anyGlobal) worldState = makeStateEntity(Registry::kWorldState, 0, nullptr);
    if (anySpace)
        for (size_t space = 0; space < spaceCount(); ++space)
            spaceStates.push_back(makeStateEntity(Registry::kSpaceState, SpaceId(space), nullptr));
}

Entity World::makeStateEntity(uint8_t flag, SpaceId space, StateDefaults* defaults)
{
    // Not World::create: the loader creates state entities outside a step's rules
    Entity e;
    {
        auto record = log.prepare(1);
        e           = reg.create();
        record.append(e, Transform::id, true);
    }
    reg.setFlags(e, uint8_t(reg.flags(e) | flag));
    // A space-state entity's identity is its Transform::space (writer 6); the world-state entity stays in space 0
    if (flag & Registry::kSpaceState) reg.get<Transform>(e).setSpaceInternal(space);
    for (size_t id = 0; id < kMaxComponents; ++id)
    {
        const bool state =
            (flag & Registry::kWorldState) ? reg.isGlobal(ComponentId(id)) : reg.isSpaceState(ComponentId(id));
        if (state) addStateComponent(e, ComponentId(id), defaults);
    }
    return e;
}

void World::addStateComponent(Entity e, ComponentId id, StateDefaults* defaults)
{
    auto record = log.prepare(1);
    if (defaults && (*defaults)[id])
        reg.addStaged(e, id, *(*defaults)[id]);
    else
        reg.addDefault(e, id);
    record.append(e, id, true);
}

// ---- game objects and gameplay
// -------------------------------------------------------------------------------------------

void World::addDefaultNow(Entity e, ComponentId id)
{
    SAIGA_ASSERT(!inStep(), "addDefaultNow: between steps");
    SAIGA_ASSERT(id != Transform::id && id != Behaviour::id && id != Persistent::id && id != Parent::id,
                 "addDefaultNow: this component has its own path");
    addDefaultInternal(e, id);
}

void World::addDefaultById(Entity e, ComponentId id)
{
    SAIGA_ASSERT(!deferring(), "addDefaultById: between steps or while commands are applied (not inside a system)");
    SAIGA_ASSERT(id != Transform::id && id != Behaviour::id && id != Persistent::id && id != Parent::id,
                 "addDefaultById: this component has its own path");
    // A command on an entity destroyed earlier in the same flush is dropped
    if (flushing && !reg.alive(e)) return;
    if (reg.hasId(e, id))
    {
        SAIGA_ASSERT(false, "addDefaultById: the entity already has " + std::string(reg.componentInfo(id).name));
        return;
    }
    addDefaultInternal(e, id);
}

void World::removeByIdNow(Entity e, ComponentId id)
{
    SAIGA_ASSERT(!inStep(), "removeByIdNow: between steps");
    if (id == Parent::id) return removeNow<Parent>(e);
    if (id == Persistent::id) return removeNow<Persistent>(e);
    if (id == Behaviour::id) return removeNow<Behaviour>(e);  // the object may be running: retired
    if (id == NetOwner::id) return removeNow<NetOwner>(e);    // the owner rules of add/remove
    removeInternal(e, id);
}

bool World::reparentNow(Entity child, Entity parent)
{
    SAIGA_ASSERT(!inStep(), "reparentNow: between steps");
    checkNotParallel("reparentNow");
    exclusiveOnly("reparentNow");
    if (!reg.alive(child) || !reg.has<Parent>(child))
    {
        // Refused in every build
        SAIGA_ASSERT(false, "reparentNow: the entity is not an alive child");
        return false;
    }
    if (!acceptParent(child, parent)) return false;
    // The owner before (the old root) against the owner after (the new root): no intermediate owner change
    if (netChangeRefused(child, Parent::id, true, parent)) return false;
    if (clientAttachRefused(child, parent)) return false;
    auto record                       = log.prepare(2);
    const std::vector<Entity> subtree = subtreeToFollow(child, parent);
    reserveChildSlot(parent);
    Parent& p        = reg.get<Parent>(child);
    const Entity old = p.entity;
    p.entity         = parent;
    changeChildCount(old, -1);
    changeChildCount(parent, +1);
    hierarchyDirty  = true;
    ownerCacheDirty = true;
    // As a remove and an add (the replication sends one Hierarchy message)
    record.append(child, Parent::id, false);
    record.append(child, Parent::id, true);
    followParentSpace(child, subtree);
    return true;
}

Entity World::spawnByClass(const ClassList::ClassInfo& info, SpaceId space, const Vec3& position,
                           const std::function<void(Entity)>& initial)
{
    exclusiveOnly("spawn");
    SAIGA_ASSERT(!inStep(), "spawnByClass: between steps");
    const Entity e = beginSpawn(space);
    if (!e.valid()) return e;
    try
    {
        finishSpawn(e, info, space, position);
        if (initial) initial(e);
    }
    catch (...)
    {
        abandonSpawn(e);
        throw;
    }
    startObject(e);
    return e;
}

Entity World::spawnByClassDeferred(const ClassList::ClassInfo& info, SpaceId space, const Vec3& position,
                                   const Quat& rotation, std::function<void(World&, Entity)> afterStart)
{
    exclusiveOnly("spawn");
    const Entity e = beginSpawn(space);
    if (!e.valid()) return e;
    const ClassList::ClassInfo* type = &info;
    auto apply                       = [e, type, space, position, rotation, after = std::move(afterStart)](World& w)
    {
        // A command on an entity destroyed earlier in the same flush is dropped
        if (!w.alive(e)) return;
        try
        {
            w.finishSpawn(e, *type, space, position);
            w.reg.get<Transform>(e).setRotation(rotation);
        }
        catch (...)
        {
            w.abandonSpawn(e);
            throw;
        }
        w.startObject(e);
        if (after) after(w, e);
    };
    if (deferring())
        record(makeCommand(std::move(apply)));
    else
        apply(*this);
    return e;
}

void World::recordOrRun(std::function<void(World&)> fn)
{
    checkNotParallel("recordOrRun");
    // S26c: routed inside a declared system (replayed after the level, then recorded as today)
    if (SystemTask* task = routedTask(this, "recordOrRun"))
    {
        task->defer(makeCommand([f = std::move(fn)](World& w) mutable { w.recordOrRun(std::move(f)); }));
        return;
    }
    if (deferring())
        record(makeCommand(std::move(fn)));
    else
        fn(*this);
}

void World::runStepListeners()
{
    // Listeners may add listeners (kept) and remove themselves (return false). A throwing listener is removed; the
    // others are still notified of this (committed) step, then the first exception is rethrown.
    std::vector<std::pair<int, std::function<bool()>>> current;
    current.swap(stepListeners);
    removedStepListeners.clear();
    dispatchingStepListeners = true;
    // Their sends between steps go out together when the dispatch ends (also when a listener threw)
    beginSendBatch();
    std::exception_ptr first;
    for (auto& l : current)
    {
        if (std::find(removedStepListeners.begin(), removedStepListeners.end(), l.first) != removedStepListeners.end())
            continue;
        try
        {
            if (l.second()) stepListeners.push_back(std::move(l));
        }
        catch (...)
        {
            if (!first) first = std::current_exception();
        }
    }
    removedStepListeners.clear();
    dispatchingStepListeners = false;
    endSendBatch();
    if (first) std::rethrow_exception(first);
}

Entity World::beginSpawn(SpaceId space)
{
    checkNotParallel("spawn");
    exclusiveOnly("spawn");
    // An unknown space is refused in every build too (no entity, no hooks; PR review, S21)
    if (space >= spaceCount())
    {
        SAIGA_ASSERT(false, "spawnIn: unknown space " + std::to_string(space));
        return Entity{};
    }
    // A replicated game object only arrives on a client (§13.5); refused in every build (no entity, no hooks)
    if (!isHost())
    {
        SAIGA_ASSERT(false, "spawn<T> on a client (game objects arrive through replication)");
        return Entity{};
    }
    return create();
}

void World::finishSpawn(Entity e, const ClassList::ClassInfo& info, SpaceId space, const Vec3& position)
{
    Transform& t = reg.get<Transform>(e);
    t.setSpaceInternal(space);
    t.setPosition(position);
    Behaviour b;
    b.object        = info.factory();
    b.object->owner = this;
    b.object->self  = e;
    b.classId       = info.id;
    addNow<Behaviour>(e, std::move(b));
}

void World::startObject(Entity e)
{
    // configure or onSpawn may destroy the object (a command during the flush applies at once)
    if (!reg.alive(e)) return;
    Behaviour& b = reg.get<Behaviour>(e);
    assignTickInterval(*this, e, b, true);
    GameObject* o = b.object.get();
    // The object stays valid while its hooks run, also if they destroy its entity (released afterwards)
    hookDepth++;
    try
    {
        o->configure();
        if (reg.alive(e) && reg.has<Behaviour>(e)) o->onSpawn();
    }
    catch (...)
    {
        hookDepth--;
        // A half-started object must not tick: the entity is destroyed (without its onDestroy)
        abandonSpawn(e);
        throw;
    }
    hookDepth--;
    releaseRetired();
}

void World::abandonSpawn(Entity e)
{
    if (!reg.alive(e)) return;
    // The whole subtree without hooks (a hook of a child created by the failed configure must not stop the cleanup)
    for (Entity x : collectDoomed(e))
        if (Behaviour* b = reg.tryGet<Behaviour>(x)) b->destroying = true;
    // At once, also inside a destroy (the queue would be dropped by the exception that is propagating)
    destroyOne(e);
}

void World::queueAction(const PlayerAction& action)
{
    checkNotParallel("queueAction");
    exclusiveOnly("queueAction");
    if (!reg.alive(action.player) || !reg.has<Player>(action.player))
    {
        // Refused in every build
        SAIGA_ASSERT(false, "queueAction: the player is not alive or has no Player component");
        return;
    }
    if (!isHost())
    {
        // A client sends the actions of the players it owns (§9.3); refused in every build otherwise
        if (ownerOf(action.player) != selfPeer)
        {
            SAIGA_ASSERT(false, "queueAction: a client queues actions only for the players it owns");
            return;
        }
        repl->sendPlayerAction(action);
        return;
    }
    actions.push_back(QueuedAction{reg.read<Player>(action.player).peer, actionSequence++, action});
}

void World::setOwner(Entity root, uint8_t peer)
{
    checkNotParallel("setOwner");
    exclusiveOnly("setOwner");
    // Refused in every build
    if (!isHost())
    {
        SAIGA_ASSERT(false, "setOwner on a client (ownership is set by the host)");
        return;
    }
    if (!reg.alive(root) && !reg.reserved(root))
    {
        SAIGA_ASSERT(false, "setOwner: the entity is not alive");
        return;
    }
    if (reg.alive(root))
    {
        if (reg.has<Parent>(root))
        {
            SAIGA_ASSERT(false, "setOwner: the entity is a child (ownership is defined on roots, §13.3)");
            return;
        }
        if (repl->spawned(root))
        {
            SAIGA_ASSERT(false, "setOwner: the entity's spawn was sent already (no ownership transfer, §13.3)");
            return;
        }
        if (childCount(root) > 0)
            for (Entity x : collectDoomed(root))
                if (repl->spawned(x))
                {
                    // A spawned descendant would change its owner through its root (any NetOwner change, as add/remove)
                    SAIGA_ASSERT(false,
                                 "setOwner: a descendant's spawn was sent already (no ownership transfer, §13.3)");
                    return;
                }
        if (const Player* p = reg.tryRead<Player>(root); p && p->peer != peer)
        {
            SAIGA_ASSERT(false, "setOwner: Player.peer " + std::to_string(p->peer) + " differs from the owner " +
                                    std::to_string(peer));
            return;
        }
        if (NetOwner* o = reg.tryGet<NetOwner>(root))
        {
            // Applied at once, also inside a system: the cache is rebuilt now (the system's parallel loops read it)
            o->peer = peer;
            rebuildOwnerCache();
            return;
        }
    }
    add<NetOwner>(root, NetOwner{peer});
}

void World::ownerTeleport(Entity root, const Vec3& position, const Quat& rotation)
{
    checkNotParallel("ownerTeleport");
    exclusiveOnly("ownerTeleport");
    if (!isHost())
    {
        SAIGA_ASSERT(false, "ownerTeleport on a client (a host command)");
        return;
    }
    if (!reg.alive(root) || reg.has<Parent>(root))
    {
        SAIGA_ASSERT(false, "ownerTeleport: the entity is not an alive root");
        return;
    }
    moveToSpace(root, reg.read<Transform>(root).space(), position, rotation);
}

void World::moveToSpace(Entity e, SpaceId space, const Vec3& position, const Quat& rotation)
{
    checkNotParallel("moveToSpace");
    exclusiveOnly("moveToSpace");
    // Code errors (the world API checks them and returns errors instead); refused without asserts too
    if (!reg.alive(e))
    {
        SAIGA_ASSERT(false, "moveToSpace: the entity is not alive (or reserved)");
        return;
    }
    if (reg.has<Parent>(e))
    {
        SAIGA_ASSERT(false, "moveToSpace: the entity is a child (its parent decides)");
        return;
    }
    if (reg.flags(e) & (Registry::kWorldState | Registry::kSpaceState))
    {
        SAIGA_ASSERT(false, "moveToSpace: a world-state or space-state entity");
        return;
    }
    if (space >= spaceCount())
    {
        SAIGA_ASSERT(false, "moveToSpace: unknown space " + std::to_string(space));
        return;
    }
    if (clientSubtreeReplicated(e))
    {
        // R-NET-2: clients never move replicated entities (the owner applies the host's OwnerCommand), also not as the
        // descendants of a local root. Regression (PR review, S21): only the root was checked
        SAIGA_ASSERT(false, "moveToSpace: a client cannot move a replicated entity (or a subtree with one)");
        return;
    }
    // S25: an unloaded target space loads at once. During a step the load waits for the phase's flush, and so does
    // the move (a later system must not see the root in a space without its state entity); the root is rechecked then
    if (isHost() && store->spaceUnloaded(space))
    {
        if (deferring())
        {
            record(makeCommand(
                [e, space, position, rotation](World& w)
                {
                    if (w.reg.alive(e)) w.moveToSpace(e, space, position, rotation);
                }));
            return;
        }
        loadSpaceNow(space);
    }
    if (isHost())
        repl->ownerMove(e, space, position, rotation);
    else
        teleportTo(e, space, position, rotation);
    // S24 (G8): the moved root's Simulated tag at once (its effect on the coverage follows in the next evaluation)
    refreshSimulated(e);
}

bool World::requestTransition(Entity e, Entity link)
{
    checkNotParallel("requestTransition");
    exclusiveOnly("requestTransition");
    if (!isHost())
    {
        SAIGA_ASSERT(false, "requestTransition on a client (a host command)");
        return false;
    }
    if (!reg.alive(e))
    {
        SAIGA_ASSERT(false, "requestTransition: the entity is not alive (or reserved)");
        return false;
    }
    if (reg.has<Parent>(e))
    {
        SAIGA_ASSERT(false, "requestTransition: the entity is a child (its parent decides)");
        return false;
    }
    if (reg.flags(e) & (Registry::kWorldState | Registry::kSpaceState))
    {
        SAIGA_ASSERT(false, "requestTransition: a world-state or space-state entity");
        return false;
    }
    if (!reg.alive(link) || !reg.has<SpaceLink>(link))
    {
        SAIGA_ASSERT(false, "requestTransition: the link is not alive or has no SpaceLink");
        return false;
    }
    const SpaceLink& l = reg.read<SpaceLink>(link);
    // Data errors (a hand-written or tool-edited link, a second request): refused in every build
    if (l.target >= spaceCount())
    {
        SAIGA_LOG_E("world", e, "requestTransition refused: the link e%u:%u targets the unknown space %d", link.index,
                    link.generation, int(l.target));
        return false;
    }
    if (reg.has<PendingTransition>(e))
    {
        SAIGA_LOG_E("world", e, "requestTransition refused: a transition is pending already (the first request wins)");
        return false;
    }
    // S24 (G14): the hard island limit
    std::string error;
    if (!checkIslandLimit(e, l.target, l.arrival, &error))
    {
        SAIGA_LOG_E("world", e, "requestTransition refused: %s", error.c_str());
        return false;
    }
    PendingTransition p;
    p.link     = link;
    p.target   = l.target;
    p.position = l.arrival;
    p.rotation = l.arrivalRotation;
    addArrival(e, p, "requestTransition");
    return true;
}

void World::addArrival(Entity e, const PendingTransition& arrival, const char* operation)
{
    if (!deferring())
    {
        if (inStep()) transitionsRequestedInStep.push_back(e);
        addNow<PendingTransition>(e, PendingTransition(arrival));
        // S24: a player root is held at once (frozen; the extract hides it)
        refreshSimulated(e);
        return;
    }
    const std::string what = operation;
    record(makeCommand(
        [e, p = arrival, what](World& w) mutable
        {
            // Re-checked at the flush: the entity may have died or got a parent (or a request) in the same phase
            if (!w.reg.alive(e) || w.reg.has<Parent>(e) || w.reg.has<PendingTransition>(e))
            {
                SAIGA_LOG_E("world", e,
                            "%s dropped at the flush: not an alive root without a pending transition any more",
                            what.c_str());
                return;
            }
            // Several requests recorded in one phase each passed against the applied state: the hard island limit is
            // checked again with the arrivals applied before this one (countAccepted counts them at their targets)
            std::string error;
            if (!w.checkIslandLimit(e, p.target, p.position, &error))
            {
                SAIGA_LOG_E("world", e, "%s dropped at the flush: %s", what.c_str(), error.c_str());
                return;
            }
            w.transitionsRequestedInStep.push_back(e);
            w.addNow<PendingTransition>(e, std::move(p));
        }));
}

void World::setSubtreeSpace(Entity root, SpaceId space)
{
    for (Entity x : collectSubtree(root))
    {
        Transform& t = reg.get<Transform>(x);
        if (t.space() == space) continue;
        t.setSpaceInternal(space);
        repl->noteWritten(x, Transform::id);
    }
}

void World::teleportTo(Entity root, SpaceId space, const Vec3& position, const Quat& rotation)
{
    Transform& t = reg.get<Transform>(root);
    if (space != t.space()) setSubtreeSpace(root, space);
    reg.get<Transform>(root).teleport(position, rotation);
    repl->noteWritten(root, Transform::id);
}

std::vector<Entity> World::subtreeToFollow(Entity child, Entity parent) const
{
    if (reg.read<Transform>(child).space() == reg.read<Transform>(parent).space()) return {};
    return collectSubtree(child);
}

void World::followParentSpace(Entity child, const std::vector<Entity>& subtree)
{
    if (subtree.empty()) return;
    const SpaceId space    = reg.read<Transform>(reg.read<Parent>(child).entity).space();
    const bool renderPoses = reg.registered(RenderPose::id);
    for (Entity x : subtree)
    {
        Transform& t = reg.get<Transform>(x);
        if (t.space() == space) continue;
        t.setSpaceInternal(space);
        repl->noteWritten(x, Transform::id);
        // Regression (PR review, S21): a RenderPose kept the old space (the extract drew the entity there) when no
        // ancestor's RenderPose rewrote it, and its buffer's old-space samples would rewrite it again
        if (renderPoses)
            if (RenderPose* rp = reg.tryGet<RenderPose>(x))
            {
                rp->position = t.position();
                rp->rotation = t.rotation();
                rp->space    = space;
                rp->flags    = uint8_t(rp->flags | RenderPose::kChanged | RenderPose::kTeleported);
                repl->buffers.erase(x.index);
            }
    }
    // At its current pose: phase 6 writes the parent-relative one; the flag keeps the extract and the interpolation
    // from blending across spaces
    Transform& c = reg.get<Transform>(child);
    c.teleport(c.position(), c.rotation());
    repl->noteWritten(child, Transform::id);
}

void World::rebuildOwnerCacheChecked() const
{
    SAIGA_ASSERT(!reg.inParallelEach(), "ownerOf/ownedBy: the owner cache is stale inside parallelEach (R-PAR-1)");
    rebuildOwnerCache();
}

const std::vector<uint8_t>& World::OwnerTableOfWorld::table() const
{
    if (world->ownerCacheDirty) world->rebuildOwnerCacheChecked();
    return world->ownerCache;
}

bool World::clientSubtreeReplicated(Entity e) const
{
    if (isHost() || !reg.alive(e)) return false;
    for (Entity x : collectDoomed(e))
        if (repl->netIdOf(x) != 0) return true;
    return false;
}

bool World::clientAttachRefused(Entity child, Entity parent) const
{
    if (isHost() || !reg.alive(child) || !reg.alive(parent) || repl->netIdOf(parent) != 0) return false;
    if (reg.read<Transform>(child).space() == reg.read<Transform>(parent).space()) return false;
    if (!clientSubtreeReplicated(child)) return false;
    // Regression (CodeRabbit, S21): the replica took the local parent's space, and the host's snapshots, which leave a
    // replica with a local parent in its parent's space, never corrected it
    SAIGA_ASSERT(false,
                 "add<Parent>: a client cannot move a replicated entity (or a subtree with one) into the local "
                 "parent's space");
    return true;
}

void World::rebuildOwnerCache() const
{
    ownerCache.assign(size_t(reg.slotCount()), uint8_t(0));
    ownerCacheDirty = false;
    if (!reg.registered(NetOwner::id)) return;
    Registry& r = const_cast<Registry&>(reg);
    bool any    = false;
    r.view<const NetOwner>().each(
        [&](Entity e, const NetOwner& o)
        {
            ownerCache[e.index] = o.peer;
            any                 = any || o.peer != 0;
        });
    if (!any || !reg.registered(Parent::id)) return;
    // Descendants inherit the root's owner (bounded walk: a broken registry cannot loop)
    const uint32_t max = reg.slotCount();
    r.view<const Parent>().each(
        [&](Entity e, const Parent& p)
        {
            Entity a = p.entity;
            for (uint32_t depth = 0; depth <= max && reg.alive(a); ++depth)
            {
                const Parent* up = reg.tryRead<Parent>(a);
                if (!up) break;
                a = up->entity;
            }
            if (reg.alive(a)) ownerCache[e.index] = ownerCache[a.index];
        });
}

void World::addDefaultInternal(Entity e, ComponentId id)
{
    auto record = log.prepare(1);
    reg.addDefault(e, id);
    record.append(e, id, true);
    if (id == NetOwner::id) ownerCacheDirty = true;
}

void World::removeInternal(Entity e, ComponentId id)
{
    if (id == Parent::id) return removeNow<Parent>(e);
    if (id == Persistent::id) return removeNow<Persistent>(e);
    if (id == Behaviour::id) return removeNow<Behaviour>(e);
    auto record = log.prepare(1);
    reg.removeById(e, id);
    record.append(e, id, false);
    if (id == NetOwner::id) ownerCacheDirty = true;
}

void World::deliverActions()
{
    // (peer, sequence) order, exactly once: the queue becomes pending ActionEvents, readable in this step
    std::stable_sort(actions.begin(), actions.end(), [](const QueuedAction& a, const QueuedAction& b)
                     { return a.peer != b.peer ? a.peer < b.peer : a.sequence < b.sequence; });
    for (const QueuedAction& a : actions) events.emit(ActionEvent{a.action.player, a.action.action, a.action.aim});
    actions.clear();
}

PersistentId World::makePersistent(Entity e)
{
    checkNotParallel("makePersistent");
    exclusiveOnly("makePersistent");
    // The client's counter would collide with the host's IDs; refused in every build
    if (!isHost())
    {
        SAIGA_ASSERT(false, "makePersistent on a client (Persistent IDs come from the host)");
        return PersistentId{};
    }
    if (loadHookPhase && !checkLoadHook("makePersistent", e, Persistent::id)) return PersistentId{};
    if (!reg.alive(e) && !reg.reserved(e))
    {
        // Refused in every build
        SAIGA_ASSERT(false, "makePersistent: the entity is not alive");
        return PersistentId{};
    }
    if (reg.alive(e))
        if (const Persistent* p = reg.tryRead<Persistent>(e)) return p->persistentId;
    // Assigned earlier in this phase (the component is added at the flush): the same ID (idempotent)
    for (const auto& pending : pendingPersistent)
        if (pending.first == e) return pending.second;
    const PersistentId id{++persistentCounter};
    Persistent value;
    value.persistentId = id;
    if (deferring() || (flushing && reg.reserved(e)))
    {
        pendingPersistent.push_back({e, id});
        record(makeCommand([e, value](World& w) mutable { w.addNow<Persistent>(e, std::move(value)); }));
    }
    else
        addNow<Persistent>(e, std::move(value));
    return id;
}

Entity World::resolve(PersistentId id) const
{
    auto it = persistentIndex.find(id.value);
    if (it == persistentIndex.end() || !reg.alive(it->second)) return Entity{};
    return it->second;
}

// ---- spaces and terrain (S20)

const SpaceTemplate& World::spaceTemplate(SpaceId space) const
{
    return terrainSys->spaceTemplate(space);
}

size_t World::spaceCount() const
{
    return terrainSys->spaceCount();
}

uint64_t World::spaceSeed(SpaceId space) const
{
    SAIGA_ASSERT(space < pipeline->spaceCount(), "World::spaceSeed: unknown space");
    // The pipeline's instance (a load can replace the plans with the saved pins' ones; PR review: the terrain system's
    // seed of the construction was returned)
    return pipeline->space(space).instance.seed;
}

const GeneratorList& World::generators() const
{
    return pipeline->generators();
}

bool World::spaceHasTerrain(SpaceId space) const
{
    checkResource(SystemResource::Residency, false, "spaceHasTerrain");
    SAIGA_ASSERT(space < spaceCount(), "World::spaceHasTerrain: unknown space");
    return pipeline->spaceHasTerrain(space);
}

bool World::writesGenerationState() const
{
    return pipeline->nonLegacy() || !chunkRecords->empty();
}

uint16_t World::effectivePlacementVersion(const ChunkId& chunk) const
{
    if (const ChunkRecord* r = chunkRecords->find(chunk)) return r->placementVersion;
    return pipeline->space(chunk.space).current;
}

ChunkRecord World::effectiveRecord(const ChunkId& chunk) const
{
    if (const ChunkRecord* r = chunkRecords->find(chunk)) return *r;
    ChunkRecord r;
    r.placementVersion = pipeline->space(chunk.space).current;
    return r;
}

bool World::checkTombstone(ChunkId chunk, InstanceKey key, std::string* error) const
{
    return Engine::checkTombstone(*this, chunk, key, error);
}

void World::tombstone(ChunkId chunk, InstanceKey key)
{
    checkNotParallel("tombstone");
    exclusiveOnly("tombstone");
    std::string error;
    // Checked at the call in every build, also during a step (the error points at the caller); the placement version
    // cannot change before the flush (only tombstones and loads change records)
    if (!checkTombstone(chunk, key, &error)) SAIGA_EXIT_ERROR(error);
    recordOrRun([chunk, key](World& w) { applyTombstone(w, chunk, key); });
}

std::optional<Vec3> World::tierOnePosition(ChunkId chunk, InstanceKey key) const
{
    if (chunk.space >= spaceCount()) return std::nullopt;
    const SpaceGeneration& g = pipeline->space(chunk.space);
    if (chunk.x < 0 || chunk.z < 0 || chunk.x >= g.settings.sizeChunks || chunk.z >= g.settings.sizeChunks)
        return std::nullopt;
    const auto& slots = generators().find(g.generatorId)->slots;
    if (key.generatorSlot >= slots.size()) return std::nullopt;
    // S24 (G17): a resident chunk's held placement first (it never regenerates when the cache evicts)
    const uint16_t version = effectivePlacementVersion(chunk);
    auto p                 = residencyPtr->heldPlacement(chunk, version);
    if (!p) p = pipeline->chunkPlacement(chunk, version);
    const TierOneInstance* t = findInstance(*p, key);
    if (!t) return std::nullopt;
    // ReSnapOnEdit instances stand on the current surface, TombstoneOnEdit ones at their generated y
    const int32_t y = (slots[key.generatorSlot].flags & ReSnapOnEdit) && g.hasTerrain
                          ? tierOneSurface(*this, chunk, t->x, t->z)
                          : t->y;
    return contentPosition(chunk, t->x, y, t->z);
}

bool World::isTombstoned(ChunkId chunk, InstanceKey key) const
{
    const ChunkRecord* r = chunkRecords->find(chunk);
    return r && r->tombstoned(key);
}

const ChunkRecord* World::chunkRecord(ChunkId chunk) const
{
    return chunkRecords->find(chunk);
}

void World::setContentRenderSettings(const ContentRenderSettings& settings)
{
    SAIGA_ASSERT(!inStep(), "World::setContentRenderSettings inside a step");
    const bool changed = settings.centres != contentRenderSys->settings().centres;
    contentRenderSys->setSettings(settings);
    // S27a: the far nodes follow the View centres; S30: the piece sets follow the centres
    if (changed) farContentSys->dropAll();
    if (changed) pieceRenderSys->dropAll();
}

void World::setFarContentSettings(const FarContentSettings& settings)
{
    SAIGA_ASSERT(!inStep(), "World::setFarContentSettings inside a step");
    farContentSys->setSettings(settings);
}

void World::onRecordChanged(const ChunkId& chunk)
{
    // S25: the chunk's record differs from the newest commit (host; a no-op without a save directory)
    // (not inside a load: a blob load marks its chunks itself, a directory open starts clean)
    if (isHost() && !loadInProgress) store->markDirty(chunk);
    contentRenderSys->recordChanged(chunk);
    farContentSys->recordChanged(chunk);
    // S27b: the host's chunk revision of the region summaries (a streaming host)
    if (repl && isHost() && !loadInProgress) repl->regionSubscriptions().chunkChanged(chunk);
    // The chunk's generator grass mask (a placement-version change)
    terrainSys->recordChanged(chunk);
    // S28a (P14): the chunk's compound cells (tombstones, placement versions)
    physicsPtr->recordChanged(chunk);
    for (const auto& l : recordListeners) l.second(chunk);
}

uint64_t World::contentHash(ChunkId chunk) const
{
    exclusiveOnly("contentHash");
    SAIGA_ASSERT(chunk.space < spaceCount(), "World::contentHash: unknown space");
    const SpaceGeneration& g = pipeline->space(chunk.space);
    return pipeline->chunkPlacement(chunk, g.current)->hashes.total;
}

double World::terrainHeight(SpaceId space, double x, double z) const
{
    checkResource(SystemResource::Terrain, false, "terrainHeight");
    return terrainSys->height(space, x, z);
}

int32_t World::terrainSample(SpaceId space, int64_t i, int64_t k) const
{
    checkResource(SystemResource::Terrain, false, "terrainSample");
    SAIGA_ASSERT(space < terrainSys->spaceCount(), "World::terrainSample: unknown space");
    return terrainSys->editedSample(space, i, k);
}

namespace
{
const char* const kTerrainEditDuringLoad =
    "editTerrain during a load: configure and onLoad change no terrain (the load installs the saved terrain)";
}  // namespace

bool World::checkTerrainEdit(SpaceId space, const TerrainBrush& brush, std::string* error) const
{
    auto fail = [&](const std::string& m)
    {
        if (error) *error = m;
        return false;
    };
    if (!isHost()) return fail("editTerrain on a client (terrain edits are host commands, R-NET-1)");
    // PR review: an object's configure / onLoad changed the terrain the load had just installed
    if (loadHookPhase != 0) return fail(kTerrainEditDuringLoad);
    if (space >= spaceCount()) return fail("editTerrain: unknown space " + std::to_string(space));
    const SpaceTemplate& t = spaceTemplate(space);
    if (t.kind != SpaceKind::OpenWorld)
        return fail("editTerrain: the space " + std::to_string(space) + " ('" + t.name +
                    "') is enclosed (only open-world spaces have a height-map terrain)");
    std::string why;
    if (!validateBrush(brush, t, &why)) return fail("editTerrain: " + why);
    return true;
}

void World::editTerrain(SpaceId space, const TerrainBrush& brush)
{
    checkNotParallel("editTerrain");
    exclusiveOnly("editTerrain");
    // Refused like the other mutations of a load hook: catchable, the loader reports it as the hook's error
    if (loadHookPhase != 0) throw std::logic_error(kTerrainEditDuringLoad);
    std::string error;
    // Checked at the call in every build, also during a step (the error points at the caller)
    if (!checkTerrainEdit(space, brush, &error)) SAIGA_EXIT_ERROR(error);
    if (!deferring())
    {
        // Between steps the caller times it (the benchmark); at a flush (a command's own call) under the flush
        if (!inStep())
        {
            applyTerrainEdit(*this, space, brush);
            return;
        }
        Profiler::Timer timer(prof, terrainEditScopes[size_t(phase)]);
        applyTerrainEdit(*this, space, brush);
        return;
    }
    record(makeCommand(
        [space, brush](World& w)
        {
            Profiler::Timer timer(w.prof, w.terrainEditScopes[size_t(w.phase)]);
            applyTerrainEdit(w, space, brush);
        }));
}

void World::onTerrainChanged(SpaceId space, const SampleRect& box, bool load)
{
    exclusiveOnly("onTerrainChanged");
    if (box.empty()) return;
    // S25: every chunk whose closed range intersects the box differs from the newest commit (host, with a directory)
    if (isHost() && !load && !loadInProgress && store->trackingDirty() && space < terrainEditStore->spaceCount())
    {
        const int64_t S = terrainEditStore->chunkSamples(space), n = terrainEditStore->sizeChunks(space);
        const int64_t x0 = std::max<int64_t>(0, (box.i0 + S - 1) / S - 1), x1 = std::min<int64_t>(n - 1, box.i1 / S);
        const int64_t z0 = std::max<int64_t>(0, (box.k0 + S - 1) / S - 1), z1 = std::min<int64_t>(n - 1, box.k1 / S);
        for (int64_t z = z0; z <= z1; ++z)
            for (int64_t x = x0; x <= x1; ++x)
            {
                ChunkId id;
                id.space = space;
                id.x     = int32_t(x);
                id.z     = int32_t(z);
                store->markDirty(id);
            }
    }
    TerrainChange c;
    c.space = space;
    c.box   = box;
    if (!load)
    {
        if (inStep())
            terrainChanges.push_back(c);
        else
        {
            // The changes kept by an aborted step first (PR review: a between-step edit was emitted before them)
            emitTerrainChanges();
            emitTerrainEvent(c);
        }
    }
    // S28a (P13): the chunk colliders the box touches are patched now (every peer, loads too)
    physicsPtr->terrainChanged(space, box);
    // The visual dirty queue (only while a render sink is attached)
    terrainSys->terrainChanged(space, box);
    // S23b: the re-snap queue of the content sets (only while sets exist)
    contentRenderSys->terrainChanged(space, box);
    farContentSys->terrainChanged(space, box);
    // S27b: the host's chunk revisions of the region summaries (a streaming host)
    if (repl && isHost() && !load && !loadInProgress) repl->regionSubscriptions().terrainChanged(space, box);
}

void World::emitTerrainEvent(const TerrainChange& c)
{
    const double sp = double(terrainEditStore->spacing(c.space));
    TerrainEditedEvent e;
    e.space = c.space;
    e.x0    = double(c.box.i0) * sp;
    e.z0    = double(c.box.k0) * sp;
    e.x1    = double(c.box.i1) * sp;
    e.z1    = double(c.box.k1) * sp;
    events.emit(e);
}

void World::emitTerrainChanges()
{
    for (const TerrainChange& c : terrainChanges) emitTerrainEvent(c);
    terrainChanges.clear();
}

double World::spaceReadiness(SpaceId space, const Vec3& camera, double radius) const
{
    SAIGA_ASSERT(space < spaceCount(), "World::spaceReadiness: unknown space");
    // S21: the terrain's (S20, D6); S23b: and the content sets; S27a: and the far nodes
    double r =
        std::min({terrainSys->readiness(space, camera, radius), contentRenderSys->readiness(space, camera, radius),
                  farContentSys->readiness(space, camera, radius)});
    // S26 (D18): on a client the synced fraction of the subscribed chunks inside the radius (unsubscribed chunks count
    // as ready: a free camera far from the players does not block)
    if (!isHost())
    {
        const ClientChunkSync& sync = repl->chunkSync();
        size_t subscribed = 0, synced = 0;
        for (const auto& [c, e] : sync.chunks())
        {
            if (c.space != space) continue;
            const double dx = std::max({double(c.x) * 256 - camera.x(), 0.0, camera.x() - double(c.x + 1) * 256});
            const double dz = std::max({double(c.z) * 256 - camera.z(), 0.0, camera.z() - double(c.z + 1) * 256});
            if (dx * dx + dz * dz > radius * radius) continue;
            subscribed++;
            synced += e.state == ClientChunkSync::State::Synced ? 1 : 0;
        }
        if (subscribed > 0) r = std::min(r, double(synced) / double(subscribed));
    }
    return r;
}

World::~World()
{
    // S25: an in-flight commit is finished (no new one is made)
    if (saveDir) saveDir->waitForCommits();
    // Observers (the world API, waiting tools) stop using the world
    for (auto& l : destroyListeners) l.second();
    // S25: the save directory and the entity unloading while every member lives (~EntityUnloading removes its
    // step-start hook from stepStartHooks, a member declared after it and destroyed first)
    saveDir.reset();
    unloading.reset();
    // Before the structural log (a member declared after it): its consumer goes; the sink is not called
    extractor.reset();
}

// ---- spatial queries
// ----------------------------------------------------------------------------------------------

std::vector<Entity> World::queryRadius(SpaceId space, const Vec3& center, double radius,
                                       const ComponentMask& mask) const
{
    std::vector<Entity> out;
    queryRadius(space, center, radius, mask, out);
    return out;
}

void World::queryRadius(SpaceId space, const Vec3& center, double radius, const ComponentMask& mask,
                        std::vector<Entity>& out) const
{
    out.clear();
    forEachWithin(space, center, radius, mask, [&](Entity e, const Vec3&) { out.push_back(e); });
    std::sort(out.begin(), out.end());
}

// ---- structural changes
// ----------------------------------------------------------------------------------------------

Entity World::create()
{
    checkNotParallel("create");
    exclusiveOnly("create");
    // A refused create still returns an entity handle the caller expects: refused only with asserts
    if (loadHookPhase) checkLoadHook("create", Entity{}, Transform::id);
    if (deferring())
    {
        // Reserved now (views skip it), alive when the command is applied; reserving never moves a Transform
        // Everything the abort cleanup needs is allocated now (it must not allocate while an exception propagates)
        // (the registry keeps room for releasing every reserved entity)
        // Geometric growth: reserving exactly size + 1 reallocated on every create (quadratic in creates per phase)
        if (pendingReserved.capacity() == pendingReserved.size())
            pendingReserved.reserve(std::max<size_t>(16, 2 * pendingReserved.capacity()));
        Entity e = reg.reserve();
        pendingReserved.push_back(e);
        record(makeCommand([e](World& w) { w.activateNow(e); }));
        return e;
    }
    auto record = log.prepare(1);  // the record cannot be lost after the change (append does not allocate)
    Entity e    = reg.create();
    record.append(e, Transform::id, true);
    return e;
}

Entity World::createIn(SpaceId space)
{
    SAIGA_ASSERT(!inStep(), "createIn: between steps");
    SAIGA_ASSERT(space < spaceCount(), "createIn: unknown space " + std::to_string(space));
    const Entity e = create();
    reg.get<Transform>(e).setSpaceInternal(space);
    return e;
}

void World::destroy(Entity e)
{
    checkNotParallel("destroy");
    // S26c: routed inside a declared system before any check (the checks read and may rebuild the link cache):
    // replayed after the level in registration order, where they run exactly as in the serial order
    if (SystemTask* task = routedTask(this, "destroy"))
    {
        task->defer(makeCommand([e](World& w) { w.destroy(e); }));
        return;
    }
    if (loadHookPhase && !checkLoadHook("destroy", e, Transform::id)) return;
    if (!isHost() && repl->netIdOf(e) != 0)
    {
        // Refused in every build: replicated entities are destroyed by the host (§13.5)
        SAIGA_ASSERT(false, "destroy: a client cannot destroy a replicated entity");
        return;
    }
    if (clientSubtreeReplicated(e))
    {
        // A replicated entity parented under a local one would be destroyed by the cascade
        SAIGA_ASSERT(false, "destroy: a client cannot destroy a replicated entity (a descendant)");
        return;
    }
    if (reg.alive(e) && (reg.flags(e) & (Registry::kWorldState | Registry::kSpaceState)))
    {
        // Refused in every build (the world state must stay; asserts in builds with asserts)
        SAIGA_ASSERT(false, "destroy: world-state and space-state entities cannot be destroyed");
        return;
    }
    // During a flush an entity reserved later in the phase is not active yet: the destroy follows its activation
    if (deferring() || (flushing && reg.reserved(e)))
    {
        SAIGA_ASSERT(reg.alive(e) || reg.reserved(e), "destroy: the entity is not alive");
        // Dropped if the entity is gone when the command is applied (e.g. destroyed with its parent)
        record(makeCommand(
            [e](World& w)
            {
                if (!w.reg.alive(e)) return;
                // The subtree may have changed since (a replica linked under it earlier in the flush)
                if (w.clientSubtreeReplicated(e))
                {
                    SAIGA_ASSERT(false, "destroy: a client cannot destroy a replicated entity (a descendant)");
                    return;
                }
                w.destroyNow(e);
            }));
        return;
    }
    destroyNow(e);
}

void World::activateNow(Entity e)
{
    auto record = log.prepare(1);
    reg.activate(e);
    record.append(e, Transform::id, true);
}

std::vector<Entity> World::collectDoomed(Entity e) const
{
    return collectSubtree(e);
}

std::vector<Entity> World::collectSubtree(Entity e) const
{
    // The entity and its descendants (§7.4), parents before children (children by entity index). The (parent index,
    // child) links of the Parent pool, sorted, are cached (S25: the unload pass collects many subtrees per flush): a
    // traversal is exact when every visited parent's found children (alive, Parent naming it) number its childCount;
    // otherwise the links are rebuilt once. The visited set stops at cycles (add<Parent> rejects them, this keeps
    // destroy finite regardless).
    std::vector<Entity> doomed{e};
    if (childCount(e) == 0) return doomed;
    // It writes the link cache: not inside a parallelEach body (R-PAR-1)
    checkNotParallel("subtree");
    using Links   = std::vector<std::pair<uint32_t, Entity>>;
    auto traverse = [&](const Links& links)
    {
        doomed.assign(1, e);
        std::unordered_set<uint32_t> visited{e.index};
        for (size_t i = 0; i < doomed.size(); ++i)
        {
            const Entity parent = doomed[i];
            const uint32_t want = childCount(parent);
            if (want == 0) continue;
            uint32_t found = 0;
            auto it =
                std::lower_bound(links.begin(), links.end(), parent.index,
                                 [](const std::pair<uint32_t, Entity>& l, uint32_t index) { return l.first < index; });
            for (; it != links.end() && it->first == parent.index; ++it)
            {
                const Entity child = it->second;
                // A cached child may have lost its Parent since (a remove<Parent>): skipped, the count check rebuilds
                if (!reg.alive(child) || !reg.has<Parent>(child) || reg.read<Parent>(child).entity != parent) continue;
                found++;
                if (!visited.insert(child.index).second) continue;
                doomed.push_back(child);
            }
            if (found != want) return false;
        }
        return true;
    };
    if (linkCacheValid && traverse(linkCache)) return doomed;
    auto build = [&](Links& links)
    {
        links.clear();
        const_cast<Registry&>(reg).view<const Parent>().each([&](Entity child, const Parent& p)
                                                             { links.push_back({p.entity.index, child}); });
        std::sort(links.begin(), links.end(),
                  [](const std::pair<uint32_t, Entity>& a, const std::pair<uint32_t, Entity>& b)
                  { return a.first != b.first ? a.first < b.first : a.second.index < b.second.index; });
    };
    // A declared system may run concurrently with others of its level (isPlayerRoot reaches here without the hold of
    // subtree()): it reads the shared cache but rebuilds into its own links, never the cache (CodeRabbit #112)
    if (activeAccessCheck())
    {
        Links local;
        build(local);
        traverse(local);
        return doomed;
    }
    build(linkCache);
    linkCacheValid = true;
    traverse(linkCache);
    return doomed;
}

void World::destroyNow(Entity e)
{
    // A destroy requested while a destroy runs (an onDestroy hook) is queued and applied after it, iteratively: no
    // recursion depth per chained destroy
    if (destroyDepth > 0)
    {
        destroyQueue.push_back(e);
        return;
    }
    destroyQueue.push_back(e);
    try
    {
        for (size_t i = 0; i < destroyQueue.size(); ++i)
            if (reg.alive(destroyQueue[i])) destroyOne(destroyQueue[i]);
    }
    catch (...)
    {
        destroyQueue.clear();
        throw;
    }
    destroyQueue.clear();
}

void World::destroyOne(Entity e)
{
    std::vector<Entity> doomed = collectDoomed(e);
    // The game objects first, children before parents, while all components are present. A hook may destroy other
    // entities (queued, applied after this destroy), spawn new ones or attach entities to a doomed parent: the
    // descendants are collected again after the hooks, and the new ones are destroyed without their onDestroy (a
    // hook that keeps adding children cannot loop).
    std::vector<Entity> hooked;
    destroyDepth++;
    hookDepth++;
    try
    {
        for (auto it = doomed.rbegin(); it != doomed.rend(); ++it)
        {
            if (!reg.alive(*it)) continue;
            Behaviour* b = reg.tryGet<Behaviour>(*it);
            if (!b || !b->object || b->destroying) continue;
            b->destroying = true;
            hooked.push_back(*it);
            b->object->onDestroy();
        }
        if (reg.alive(e)) doomed = collectDoomed(e);
        for (Entity x : doomed)
            if (Behaviour* b = reg.tryGet<Behaviour>(x)) b->destroying = true;
    }
    catch (...)
    {
        // Nothing was destroyed: the entities can be destroyed again later (their onDestroy runs again then)
        for (Entity x : hooked)
            if (Behaviour* b = reg.alive(x) ? reg.tryGet<Behaviour>(x) : nullptr) b->destroying = false;
        destroyDepth--;
        hookDepth--;
        throw;
    }
    destroyDepth--;
    hookDepth--;
    for (auto it = doomed.rbegin(); it != doomed.rend(); ++it)
    {
        const Entity x = *it;
        // A hook (onDestroy) may have destroyed it already
        if (!reg.alive(x)) continue;
        // Snapshot, reserve the log records and the room for the retired object, then destroy (the only step that
        // can throw, before any change); the bookkeeping is committed afterwards without allocation
        const ComponentMask m = reg.entityMask(x);
        auto prepared         = log.prepare(size_t(m.count()));
        retired.reserve(retired.size() + 1);
        const Parent* p        = reg.tryRead<Parent>(x);
        const Entity oldParent = p ? p->entity : Entity{};
        const Persistent* pid  = reg.tryRead<Persistent>(x);
        const uint64_t oldId   = pid ? pid->persistentId.value : 0;
        // The game object may still be running (a hook that destroyed its own entity): it is released when no hook
        // runs any more
        if (Behaviour* b = reg.tryGet<Behaviour>(x); b && b->object) retired.push_back(std::move(b->object));
        reg.destroy(x);
        if (oldId) persistentIndex.erase(oldId);
        if (oldParent.valid()) changeChildCount(oldParent, -1);
        if (x.index < children.size()) children[x.index] = 0;
        // One removed record per component in ID order, Transform (ID 0) first
        m.forEachSet([&](ComponentId id) { prepared.append(x, id, false, unloadRecords); });
        if (m.test(Parent::id) || doomed.size() > 1) hierarchyDirty = true;
        if (m.test(Parent::id) || m.test(NetOwner::id) || doomed.size() > 1) ownerCacheDirty = true;
    }
    // An entity whose onDestroy ran but that a hook released from the cascade (e.g. removed its Parent) lives on:
    // its flag is reset, so its real destroy later calls onDestroy again
    for (Entity x : hooked)
        if (Behaviour* b = reg.alive(x) ? reg.tryGet<Behaviour>(x) : nullptr) b->destroying = false;
    releaseRetired();
}

void World::releaseRetired()
{
    // Game objects of destroyed entities (or removed Behaviours) live until no hook runs any more
    if (hookDepth == 0) retired.clear();
}

bool World::rebuildHierarchyState()
{
    // Built separately and validated before it replaces the old counts: every Parent must name an alive entity (a
    // stale or out-of-range handle from a direct registry fill is rejected in every build)
    std::vector<uint32_t> counts(size_t(reg.slotCount()), 0);
    bool ok = true;
    if (reg.registered(Parent::id))
        reg.view<const Parent>().each(
            [&](Entity, const Parent& p)
            {
                if (!reg.alive(p.entity))
                    ok = false;
                else
                    counts[p.entity.index]++;
            });
    if (!ok) return false;
    // No cycles: every chain must reach a root within slotCount links
    if (reg.registered(Parent::id))
    {
        const uint32_t max = reg.slotCount();
        reg.view<const Parent>().each(
            [&](Entity, const Parent& p)
            {
                Entity a = p.entity;
                for (uint32_t depth = 0; ok; ++depth)
                {
                    const Parent* up = reg.tryRead<Parent>(a);
                    if (!up) break;
                    if (depth > max || !reg.alive(up->entity)) ok = false;
                    a = up->entity;
                }
            });
    }
    if (!ok) return false;
    children.swap(counts);
    hierarchyDirty  = true;
    ownerCacheDirty = true;
    return true;
}

uint32_t World::childCount(Entity e) const
{
    return e.index < children.size() ? children[e.index] : 0;
}

void World::reserveChildSlot(Entity parent)
{
    if (parent.index >= children.size()) children.resize(size_t(reg.slotCount()), 0);
}

void World::changeChildCount(Entity parent, int delta)
{
    reserveChildSlot(parent);
    SAIGA_ASSERT(delta > 0 || children[parent.index] > 0, "child count underflow");
    children[parent.index] = uint32_t(int64_t(children[parent.index]) + delta);
}

bool World::acceptParent(Entity child, Entity parent)
{
    // World-state entities are never children (a parent's destroy would take them along); refused in every build
    if (reg.flags(child) & (Registry::kWorldState | Registry::kSpaceState))
    {
        SAIGA_ASSERT(false, "add<Parent>: world-state and space-state entities cannot have a parent");
        return false;
    }
    if (!reg.alive(parent))
    {
        // During a flush the parent may have been destroyed earlier in the same flush: the child follows it
        // Between steps a dead parent is an error (refused without asserts); during a flush the parent may have been
        // destroyed earlier in the same flush: the child follows it
        SAIGA_ASSERT(flushing, "add<Parent>: the parent is not alive");
        // A client does not destroy replicas (§13.5): the link is dropped and the child stays
        if (flushing && !clientSubtreeReplicated(child)) destroyNow(child);
        return false;
    }
    // No cycles: the child must not be an ancestor of the parent (or the parent itself). An acyclic chain has fewer
    // links than there are slots, so a longer walk means an existing cycle: refused as well (never accepted early).
    Entity a           = parent;
    const uint32_t max = reg.slotCount();
    for (uint32_t depth = 0;; ++depth)
    {
        SAIGA_ASSERT(a != child, "add<Parent>: the parent is the child or one of its descendants (a cycle)");
        if (a == child || depth > max) return false;
        const Parent* p = reg.tryRead<Parent>(a);
        if (!p) return true;
        a = p->entity;
    }
}

void World::abortStep()
{
    // The outbox entries of the interrupted phase are dropped like its commands (in place: no allocation); those of the
    // finished phases stay and are sent with the next flush
    const Phase aborted = phase;
    outbox.erase(
        std::remove_if(outbox.begin(), outbox.end(), [aborted](const OutboxEntry& e) { return e.phase == aborted; }),
        outbox.end());
    // The kept entries belong to no phase any more (a later abort in their phase must not drop them)
    for (OutboxEntry& e : outbox) e.phase = Phase::None;
    // The world leaves the step first (whatever happens below, the next step can run)
    phase              = Phase::None;
    flushing           = false;
    const bool restore = stepEventsBegun;
    stepEventsBegun    = false;
    // The commands of the interrupted phase are dropped, the entities they would have activated released, and the
    // events of the step are restored: the readable ones become pending again, the ones the aborted step emitted are
    // dropped like its commands. None of this allocates (the capacity for the releases was reserved when the entities
    // were reserved; the event restore is a swap), so the cleanup cannot fail while the exception propagates.
    commands.clear();
    // S26c: the routed calls of an interrupted level
    for (SystemTask& t : levelTasks) t.deferred.clear();
    if (restore) events.abortStep();
    // The replication bookkeeping staged in the aborted phase is dropped (S16)
    repl->abort(aborted);
    // The extract's staged pairs too (S19b)
    extractor->abort();
    pendingPersistent.clear();
    // S30 (Q4): the reserved piece counters of the lost commands are handed out again
    pieceStore->clearReservations();
    for (Entity e : pendingReserved)
        if (reg.reserved(e)) reg.release(e);
    pendingReserved.clear();
}

void World::record(std::unique_ptr<Command> c)
{
    commands.push_back(std::move(c));
}

void World::flushCommands()
{
    // Changes made by a command apply immediately (flushing is set, so nothing is recorded during a flush)
    flushing = true;
    for (size_t i = 0; i < commands.size(); ++i)
    {
        std::unique_ptr<Command> c = std::move(commands[i]);
        c->apply(*this);
    }
    commands.clear();
    pendingReserved.clear();
    pendingPersistent.clear();
    // S30 (Q4): every reserved piece counter of the phase is applied or refused now
    pieceStore->clearReservations();
    flushing = false;
    releaseRetired();
}

bool World::netChangeRefused(Entity e, ComponentId c, bool add, Entity parent)
{
    if (!isHost() || !reg.alive(e)) return false;
    if (c == ComponentId(EngineComponent::NetOwner) && !repl->spawned(e) && childCount(e) > 0)
    {
        // A NetOwner change of an unspawned root changes the owner of its spawned descendants too
        for (Entity x : collectDoomed(e))
            if (repl->spawned(x))
            {
                SAIGA_ASSERT(false, std::string(add ? "add<" : "remove<") +
                                        "NetOwner>: it would change the owner of a spawned descendant (no transfer "
                                        "after the spawn, §13.3)");
                return true;
            }
        return false;
    }
    if (c == ComponentId(EngineComponent::Parent))
    {
        // The moved subtree's owner before and after (a child has no NetOwner: without a parent it belongs to the
        // host); refused when it changes for a spawned entity in the subtree, also below an unspawned root
        const uint8_t before = ownerOf(e);
        const uint8_t after  = add ? (reg.alive(parent) ? ownerOf(parent) : before) : uint8_t(0);
        if (after == before) return false;
        bool spawned = repl->spawned(e);
        if (!spawned && childCount(e) > 0)
            for (Entity x : collectDoomed(e))
                if (repl->spawned(x))
                {
                    spawned = true;
                    break;
                }
        if (!spawned) return false;
    }
    else if (!repl->spawned(e))
        return false;  // NetOwner of an unspawned root without spawned descendants
    // Any NetOwner change of a spawned root is a transfer
    SAIGA_ASSERT(false, std::string(add ? "add<" : "remove<") + reg.componentInfo(c).name +
                            ">: it would change the owner of a spawned entity (no transfer after the spawn, §13.3)");
    return true;
}

void World::checkNotParallel(const char* operation) const
{
    SAIGA_ASSERT(!reg.inParallelEach(), std::string(operation) + " inside parallelEach (R-PAR-1)");
}

// ---- steps
// -----------------------------------------------------------------------------------------------------------

Rng& World::random()
{
    checkNotParallel("random");
    checkResource(SystemResource::Random, true, "random");
    return rng;
}

void World::exclusiveViolation(const AccessCheck& a, const char* operation)
{
    SAIGA_EXIT_ERROR(std::string(operation) + " in the declared system " + a.system + ": register it exclusive");
}

void World::resourceViolation(const AccessCheck& a, SystemResource r, bool write, const char* operation)
{
    SAIGA_EXIT_ERROR(std::string(a.system) + ": " + operation + (write ? " writes " : " reads ") + resourceName(r) +
                     ", not declared (SystemAccess::" + (write ? "writes" : "reads") +
                     "(SystemResource::" + resourceName(r) + "))");
}

void World::setParallelSchedule(bool on)
{
    SAIGA_ASSERT(!inStep(), "World::setParallelSchedule inside a step");
    parallelFlag = on;
}

void World::buildSchedules()
{
    for (int p = kFirstPhase; p <= kLastPhase; ++p)
    {
        schedules[0][size_t(p)] = buildPhaseSchedule(systems.systems(Phase(p)), RunOn::Client);
        schedules[1][size_t(p)] = buildPhaseSchedule(systems.systems(Phase(p)), RunOn::Host);
    }
}

namespace
{
// Installs a task (and its access) on this thread for its call; restores the previous ones (also on an exception)
class TaskScope
{
   public:
    explicit TaskScope(SystemTask& task) : previousTask(currentSystemTask()), previousCheck(activeAccessCheck())
    {
        currentSystemTask() = &task;
        setCurrentAccessCheck(&task.check);
    }
    ~TaskScope()
    {
        currentSystemTask() = previousTask;
        setCurrentAccessCheck(previousCheck);
    }
    TaskScope(const TaskScope&)            = delete;
    TaskScope& operator=(const TaskScope&) = delete;

   private:
    SystemTask* previousTask;
    const AccessCheck* previousCheck;
};
}  // namespace

void World::runLevel(Phase p, const std::vector<SystemList::System>& list, const ScheduleLevel& level, bool parallel)
{
    // ownerOf/ownedBy must not rebuild the cache inside the systems or their parallel loops (R-PAR-1); nothing inside
    // a level dirties it (setOwner is exclusive-only, NetOwner and Parent changes are routed commands)
    if (ownerCacheDirty) rebuildOwnerCache();
    if (level.exclusive)
    {
        const uint32_t i = level.systems[0];
        Profiler::Timer systemTimer(prof, systemScopes[size_t(p)][i]);
        list[i].fn(*this, stepDt);
        return;
    }
    const size_t n        = level.systems.size();
    const bool concurrent = parallel && n >= 2;
    if (levelTasks.size() < n) levelTasks.resize(n);
    for (size_t k = 0; k < n; ++k)
    {
        SystemTask& t                = levelTasks[k];
        const SystemList::System& sy = list[level.systems[k]];
        t.world                      = this;
        t.events                     = &events;
        t.systemIndex                = level.systems[k];
        t.name                       = sy.name.c_str();
        t.access                     = &*sy.access;
        t.check.reads                = &sy.access->readMask;
        t.check.writes               = &sy.access->writeMask;
        t.check.system               = t.name;
        t.check.resourceReads        = sy.access->resourceReads;
        t.check.resourceWrites       = sy.access->resourceWrites;
        // The task's own parallelEach depth only where its parallelEach is nested (a concurrent level, item 6)
        t.check.parallelDepth = concurrent ? &t.parallelDepth : nullptr;
        t.deferred.clear();
        t.replayIndex   = 0;
        t.parallelDepth = 0;
        t.milliseconds  = 0;
        t.error         = nullptr;
    }
    if (concurrent)
    {
        // One chunk per system, also when only one of them has work this step (no per-step decision)
        const bool timing = prof.enabled;
        pool.parallelFor(
            0, int64_t(n), 1,
            [&](int64_t b, int64_t e)
            {
                for (int64_t k = b; k < e; ++k)
                {
                    SystemTask& t = levelTasks[size_t(k)];
                    TaskScope scope(t);
                    const auto start =
                        timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
                    try
                    {
                        list[t.systemIndex].fn(*this, stepDt);
                    }
                    catch (...)
                    {
                        t.error = std::current_exception();
                    }
                    if (timing)
                        t.milliseconds =
                            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
                }
            });
        prof.addCounter(levelsCounter, 1);
        // The profiler is main-thread only: the systems' times in registration order
        if (timing)
            for (size_t k = 0; k < n; ++k)
                prof.add(systemScopes[size_t(p)][levelTasks[k].systemIndex], levelTasks[k].milliseconds);
        // The error of the lowest system index; the step aborts and no deferred call is applied
        for (size_t k = 0; k < n; ++k)
            if (levelTasks[k].error)
            {
                std::exception_ptr error = levelTasks[k].error;
                for (size_t j = 0; j < n; ++j)
                {
                    levelTasks[j].deferred.clear();
                    levelTasks[j].error = nullptr;
                }
                std::rethrow_exception(error);
            }
    }
    else
    {
        // The serial order with the same routing and validation (an exception propagates at once, as before)
        for (size_t k = 0; k < n; ++k)
        {
            SystemTask& t = levelTasks[k];
            Profiler::Timer systemTimer(prof, systemScopes[size_t(p)][t.systemIndex]);
            TaskScope scope(t);
            list[t.systemIndex].fn(*this, stepDt);
        }
    }
    // The routed calls of the level on this thread: tasks in registration order, calls in recording order (the original
    // calls, with their checks, on the unchanged structural state)
    for (size_t k = 0; k < n; ++k)
    {
        SystemTask& t = levelTasks[k];
        for (t.replayIndex = 0; t.replayIndex < t.deferred.size(); ++t.replayIndex)
            t.deferred[t.replayIndex]->apply(*this);
        t.deferred.clear();
    }
}

void World::runStep()
{
    // Timed by hand: an aborted step's time must not reach the next sample (a scope timer would add it after the
    // discard)
    const auto stepStart = prof.enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
    recordsAtStepStart   = log.appendedTotal();
    // S24 (G5): the refresh when the centres changed between steps, the evaluation of the changes made between steps
    if (config.streaming) streamingStepStart();
    // Queued player actions become ActionEvents; with the events of the last step they become readable
    deliverActions();
    // The terrain changes kept by an aborted step become readable in this one (S22)
    emitTerrainChanges();
    events.beginStep();
    stepEventsBegun = true;
    try
    {
        for (int p = kFirstPhase; p <= kLastPhase; ++p)
        {
            phase = Phase(p);
            Profiler::Timer phaseTimer(prof, phaseScopes[size_t(p)]);
            // Teleports made in phase 7 reach the children before extract reads them (§7.4)
            if (phase == Phase::Extract) propagateTeleportsBeforeExtract(*this);
            // Received messages before the phase's systems (§8.1 phase 1); a client applies the newest snapshot
            if (phase == Phase::Input && net)
            {
                receiveMessages();
                repl->afterReceive(false);
            }
            // The levels of the phase's schedule (S26c; RunOn filtered for this role, §8.2): concurrently with the
            // parallel schedule and workers, else in registration order
            const auto& list    = systems.systems(phase);
            const bool parallel = parallelFlag && pool.workerThreads() > 0;
            for (const ScheduleLevel& level : schedule(phase).levels) runLevel(phase, list, level, parallel);
            {
                Profiler::Timer flushTimer(prof, flushScopes[size_t(p)]);
                prof.addCounter(commandsCounter, double(commands.size()));
                flushCommands();
                // S24 (G8): the entities created by the flush and the held toggles before the next phase's views
                if (config.streaming) simulation->evaluateCreated();
            }
            // After phase 8's systems and their commands: replication (host), owner state (owners), interpolation
            if (phase == Phase::Extract)
            {
                repl->extract(false);
                // The render extract (S19b): after the interpolation, its own scope
                Profiler::Timer extractTimer(prof, extractScope);
                extractor->run();
                // S23b: the content render sets around the players (ScenarioWorld's Players centres)
                contentRenderSys->playersPass();
                // S30: the piece sets around the players
                pieceRenderSys->playersPass();
            }
        }
        // Children whose parent was teleported after their last update (phase 8) follow in the next phase 6
        collectLateChildTeleports(*this);
        // The step's messages go out after phase 8
        flushOutbox();
    }
    catch (...)
    {
        // The world stays usable: the step is incomplete (the changes of the finished phases remain), the pending
        // commands are dropped and their reserved entities released; the step index does not advance
        abortStep();
        prof.discardSample();
        throw;
    }
    phase              = Phase::None;
    stepEventsBegun    = false;
    peerListsCommitted = true;
    // The step completed: the staged replication bookkeeping is committed
    repl->commit();
    // The step's terrain changes become events (readable in the next step, S22)
    emitTerrainChanges();
    stepChanged.clear();
#ifdef SAIGA_ASSERTS
    // The change tracking and the hot bytes against full scans (S26b): a write path that bypasses the marking fails
    // here instead of hiding a changed entity from the scans
    {
        std::string derivedError;
        SAIGA_ASSERT(reg.checkDerivedState(&derivedError), "World::step: " + derivedError);
    }
#endif
    reg.shiftTransformFlags(trackStepChanges > 0 ? &stepChanged : nullptr);
    // The extract's staged pairs become current (an aborted step does not shift them; S19b)
    extractor->commit();
    // The records of this step (consumers that read after the step, e.g. the world API, keep older ones a step longer)
    prof.setCounter(recordsCounter, double(log.appendedTotal() - recordsAtStepStart));
    log.truncate();
    transitionsRequestedInStep.clear();
    steps++;
    prof.setCounter(entitiesCounter, double(reg.aliveCount()));
    prof.setCounter(objectsCounter, double(reg.registered(Behaviour::id) ? reg.poolById(Behaviour::id)->size() : 0));
    prof.setCounter(gridCounter, double(grid.size()));
    if (config.streaming) prof.setCounter(stallsCounter, double(residencyPtr->stats().streamingStalls));
    if (prof.enabled)
        prof.add(stepScope,
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - stepStart).count());
}

void World::stepNetworkOnly()
{
    SAIGA_ASSERT(!inStep(), "World::stepNetworkOnly inside a step");
    if (dispatchingStepListeners)
    {
        SAIGA_ASSERT(false, "World::stepNetworkOnly inside a step listener (not supported)");
        throw std::logic_error("World::stepNetworkOnly inside a step listener (not supported)");
    }
    try
    {
        phase = Phase::Input;
        if (net)
        {
            receiveMessages(true);
            repl->afterReceive(true);
        }
        flushCommands();
        // S29b: no physics step consumes the pushes of this pass
        physicsPtr->dropQueuedPushes();
        if (isHost())
        {
            phase = Phase::Physics;
            repl->ownerPose(false);
            flushCommands();
        }
        // Derived child transforms follow (phase 6's hierarchy)
        phase = Phase::Transform;
        transformSystem(*this, stepDt);
        flushCommands();
        phase = Phase::Extract;
        repl->extract(true);
        flushCommands();
        flushOutbox();
    }
    catch (...)
    {
        abortStep();
        throw;
    }
    phase              = Phase::None;
    peerListsCommitted = true;
    repl->commit();
    emitTerrainChanges();
}

void World::step(int n)
{
    SAIGA_ASSERT(!inStep(), "World::step inside a step");
    if (dispatchingStepListeners)
    {
        // Refused in every build: the listener dispatch is not re-entrant
        SAIGA_ASSERT(false, "World::step inside a step listener (not supported)");
        throw std::logic_error("World::step inside a step listener (not supported)");
    }
    for (int i = 0; i < n; ++i)
    {
        runStep();
        // After runStep: its step timer has stopped
        prof.endSample();
        // S25: a requested or automatic commit, the IO lane's completions (between steps, before the listeners)
        if (saveDir) saveDir->afterStep();
        // S27d: the stored-base conversion's completions and jobs
        baseConversion->update();
        runStepListeners();
    }
}

void World::advance(double frameDt)
{
    SAIGA_ASSERT(!inStep(), "World::advance inside a step");
    if (dispatchingStepListeners)
    {
        SAIGA_ASSERT(false, "World::advance inside a step listener (not supported)");
        throw std::logic_error("World::advance inside a step listener (not supported)");
    }
    // A paused world or a frame without a step still completes commits (commit_save on a paused game)
    if (paused)
    {
        if (saveDir) saveDir->afterStep();
        baseConversion->update();
        return;
    }
    // NaN would poison the accumulator for good; +inf is a very long frame (the backlog is dropped below)
    if (std::isnan(frameDt)) frameDt = 0;
    if (std::isinf(frameDt)) frameDt = frameDt > 0 ? stepDt * (config.maxStepsPerAdvance + 1) : 0;
    accumulator += std::max(frameDt, 0.0) * scale;
    int n = 0;
    while (accumulator >= stepDt && n < config.maxStepsPerAdvance)
    {
        {
            runStep();
            // After runStep: its step timer has stopped
            prof.endSample();
            if (saveDir) saveDir->afterStep();
            baseConversion->update();
            runStepListeners();
        }
        accumulator -= stepDt;
        n++;
    }
    if (n == 0 && saveDir) saveDir->afterStep();
    if (n == 0) baseConversion->update();
    if (accumulator >= stepDt)
    {
        // The backlog beyond maxStepsPerAdvance is dropped (a slow frame does not cause a spiral of catch-up steps)
        // The whole steps that are discarded (0.999 dt of the backlog is kept)
        const double kept      = 0.999 * stepDt;
        const double discarded = std::floor((accumulator - kept) / stepDt);
        // Clamped before the conversion (a huge or infinite backlog)
        dropped += discarded >= 1e18 ? uint64_t(1e18) : uint64_t(discarded);
        accumulator = kept;
    }
}

int World::stepsForAdvance(double frameDt)
{
    // The guards of advance (local review: the caller steps right after it)
    SAIGA_ASSERT(!inStep(), "World::stepsForAdvance inside a step");
    if (dispatchingStepListeners)
    {
        SAIGA_ASSERT(false, "World::stepsForAdvance inside a step listener (not supported)");
        throw std::logic_error("World::stepsForAdvance inside a step listener (not supported)");
    }
    if (paused) return 0;
    // As advance: NaN is ignored, +inf is a long frame
    if (std::isnan(frameDt)) frameDt = 0;
    if (std::isinf(frameDt)) frameDt = frameDt > 0 ? stepDt * (config.maxStepsPerAdvance + 1) : 0;
    accumulator += std::max(frameDt, 0.0) * scale;
    int n = 0;
    while (accumulator >= stepDt && n < config.maxStepsPerAdvance)
    {
        accumulator -= stepDt;
        n++;
    }
    if (accumulator >= stepDt)
    {
        const double kept      = 0.999 * stepDt;
        const double discarded = std::floor((accumulator - kept) / stepDt);
        dropped += discarded >= 1e18 ? uint64_t(1e18) : uint64_t(discarded);
        accumulator = kept;
    }
    return n;
}

void World::setTimeScale(double s)
{
    SAIGA_ASSERT(std::isfinite(s) && s >= 0, "World::setTimeScale: the scale must be finite and not negative");
    scale = s;
}

void World::ownerImpulse(Entity e, const Vec3& impulse)
{
    SAIGA_ASSERT(isHost(), "World::ownerImpulse on a client (host only)");
    if (!isHost() || !reg.alive(e)) return;
    const Entity root = rootOf(e);
    if (ownerOf(root) != 0)
    {
        // S29b (C15): a client-owned character gets it through OwnerCommand kImpulse, applied by its owner; owners
        // simulate no other bodies
        if (reg.has<CharacterBody>(root))
        {
            repl->ownerImpulse(root, impulse);
            return;
        }
        SAIGA_ASSERT(false, "World::ownerImpulse: a client-owned root without CharacterBody");
        SAIGA_LOG("physics", "ownerImpulse on the client-owned entity %u without CharacterBody refused",
                  unsigned(e.index));
        return;
    }
    // S29a (C15, host half): a host-owned character: J / mass at once, the vertical part into CharacterBody::velocity,
    // the horizontal part into the decaying externalVelocity (C5)
    // Presence first: a declared system that only reads/writes RigidBody may impulse plain bodies (CodeRabbit)
    if (reg.has<CharacterBody>(root))
    {
        if (!addCharacterImpulse(*reg.tryGet<CharacterBody>(root), impulse))
            SAIGA_LOG("physics", "ownerImpulse on the character %u refused (non-finite, or beyond 500 m/s)",
                      unsigned(e.index));
        return;
    }
    physicsPtr->addImpulse(e, impulse);
}

void World::setWorkerThreads(int n)
{
    SAIGA_ASSERT(n >= 1, "World::setWorkerThreads: at least 1 (the calling thread)");
    SAIGA_ASSERT(!inStep(), "World::setWorkerThreads inside a step");
    pool.setWorkerThreads(n - 1);
    // S28a (P5): Jolt's job system follows the world's worker count
    physicsPtr->setWorkerThreads(n);
}

uint64_t World::hash() const
{
    // TerrainEditStore::contentHash caches without synchronization (PR review): not from parallelEach bodies
    checkNotParallel("hash");
    exclusiveOnly("hash");
    SAIGA_ASSERT(!inStep() && commands.empty(), "World::hash inside a step");
    Hasher h;
    reg.hashInto(h);
    const Rng::State s = rng.state();
    h.addU64(s.state).addU64(s.increment);
    events.hashPending(h);
    // The queued actions (input that becomes events) and the Persistent counter (S10)
    h.addU64(uint64_t(actions.size()));
    for (const QueuedAction& a : actions)
    {
        // The queue order (the sequence counter itself is not state: only the order matters)
        h.addU64(a.peer).addU32(a.action.player.index).addU32(a.action.player.generation);
        h.addU32(a.action.action);
        for (int i = 0; i < 3; ++i) h.addDouble(a.action.aim[i]);
    }
    h.addU64(persistentCounter);
    h.addU64(steps);
    // The terrain modification state (S22, §17.4): per chunk with state in ChunkId order; nothing without one
    const TerrainEditStore& st = *terrainEditStore;
    for (size_t i = 0; i < st.spaceCount(); ++i)
        for (const auto& [c, e] : st.chunks(SpaceId(i)))
        {
            h.addU32(c.space).addI32(c.x).addI32(c.z).addU32(e.sequence);
            const bool deltas = e.nonZeroSamples > 0;
            h.addU8(deltas ? 1 : 0);
            if (deltas) h.addU64(st.contentHash(c));
        }
    // The generation state (S23a): only when the world writes it (flat and hook worlds hash as before)
    if (writesGenerationState())
    {
        const GenerationPlans& plans = pipeline->plans();
        h.addU64(plans.seed);
        const std::vector<const GeneratorList::Entry*> gens = plans.generators->byName();
        h.addU32(uint32_t(gens.size()));
        for (const GeneratorList::Entry* g : gens)
        {
            const std::string name = g->generator->name();
            h.addString(name).addU32(plans.pinned.at(name)).addU32(plans.current.at(name));
        }
        const ChunkRecords& rec = *chunkRecords;
        h.addU32(uint32_t(rec.records().size()));
        for (const auto& [c, r] : rec.records())
        {
            h.addU32(c.space).addI32(c.x).addI32(c.z).addU32(r.placementVersion).addU8(rec.isStamped(c) ? 1 : 0);
            // S23b: the tombstones (only inside a record: worlds without records hash as before)
            h.addU32(uint32_t(r.tombstones.size()));
            for (const InstanceKey& k : r.tombstones) h.addU32(k.generatorSlot).addU32(k.counter);
        }
    }
    // S25 (§17.4): the stored groups (their byte hashes, kept when the bytes leave memory) and the unloaded spaces;
    // nothing without them (worlds without unloading hash as before)
    if (store->hasContent())
    {
        for (const auto& [c, e] : store->chunks())
        {
            if (isSpaceRecordKey(c) || e.groups.empty()) continue;
            h.addU32(c.space).addI32(c.x).addI32(c.z).addU32(uint32_t(e.groups.size()));
            for (const StoredGroup& g : e.groups) h.addU64(g.hash);
        }
        for (SpaceId s : store->unloadedSpaces())
        {
            const ChunkEntry* e = store->entry(spaceRecordKey(s));
            h.addU32(s).addU64(e && !e->groups.empty() ? e->groups[0].hash : 0);
        }
    }
    // S30 (Q15): the piece modifications per chunk in (space, chunk) order; nothing without them (worlds without
    // pieces hash as before)
    if (!pieceStore->empty())
    {
        h.addU32(uint32_t(pieceStore->chunks().size()));
        for (const auto& [c, p] : pieceStore->chunks())
        {
            h.addU32(c.space).addI32(c.x).addI32(c.z).addU32(p.nextCounter);
            h.addU32(uint32_t(p.placed.size()));
            for (const PlacedPiece& q : p.placed)
            {
                h.addU32(q.counter).addU32(q.type);
                for (int i = 0; i < 3; ++i) h.addDouble(q.position(i));
                h.addDouble(q.rotation.w())
                    .addDouble(q.rotation.x())
                    .addDouble(q.rotation.y())
                    .addDouble(q.rotation.z());
                h.addU64(q.owner).addU8(q.lightOn ? 1 : 0).addU32(uint32_t(q.state.size()));
                for (uint8_t b : q.state) h.addU8(b);
            }
            h.addU32(uint32_t(p.removedStamped.size()));
            for (uint32_t r : p.removedStamped) h.addU32(r);
            h.addU32(uint32_t(p.overrides.size()));
            for (const PieceOverride& o : p.overrides)
            {
                h.addU32(o.counter).addU8(o.lightOn ? 1 : 0).addU32(uint32_t(o.state.size()));
                for (uint8_t b : o.state) h.addU8(b);
            }
        }
    }
    return h.value();
}

// ---- network messages (S15)
// -----------------------------------------------------------------------------------------------------------

void World::enqueueMessage(uint8_t peer, const MessageList::Entry& entry, std::vector<uint8_t> payload)
{
    checkResource(SystemResource::Outbox, true, "send");
    checkNotParallel("send");
    if (!net) SAIGA_EXIT_ERROR("World::send " + entry.name + ": the world has no transport");
    if (peer == net->localPeer()) SAIGA_EXIT_ERROR("World::send " + entry.name + ": to the own peer");
    if (entry.reliability == Reliability::Unreliable && payload.size() > kMaxMessagePayload)
        SAIGA_EXIT_ERROR("World::send: the unreliable message " + entry.name + " has " +
                         std::to_string(payload.size()) + " bytes (at most " + std::to_string(kMaxMessagePayload) +
                         ")");
    if (payload.size() > kMaxReliablePayload)
        SAIGA_EXIT_ERROR("World::send: the message " + entry.name + " has " + std::to_string(payload.size()) +
                         " bytes (at most " + std::to_string(kMaxReliablePayload) + ")");
    if (loadHookPhase != 0)
    {
        // configure / onLoad rebuild local state from the save; telling the peers is the load listeners' job
        netCounts.droppedDuringObjectStart++;
        SAIGA_LOG("net", "send of %s during a load's object start dropped", entry.name.c_str());
        SAIGA_ASSERT(false, "World::send during configure / onLoad of a load (dropped)");
        return;
    }
    // S26 (D13): only the handshake reaches a peer that is not admitted (host) or the host before this client joined
    const bool handshake = entry.id == MessageId(EngineMessage::JoinRequest) ||
                           entry.id == MessageId(EngineMessage::JoinReject) ||
                           entry.id == MessageId(EngineMessage::JoinAccept);
    if (!handshake &&
        (isHost() ? std::find(peers.begin(), peers.end(), peer) == peers.end() : joinStateValue != JoinState::Joined))
    {
        netCounts.droppedNotJoined++;
        return;
    }
    outbox.push_back(
        OutboxEntry{peer, entry.channel, entry.reliability, phase, sendSequence[peer]++, entry.id, std::move(payload)});
    if (!inStep() && sendBatchDepth == 0) flushOutbox();
}

void World::sendRaw(uint8_t peer, MessageId id, const uint8_t* data, size_t size)
{
    exclusiveOnly("sendRaw");
    const MessageList::Entry* e = messages.find(id);
    if (!e || !e->raw) SAIGA_EXIT_ERROR("World::sendRaw: the message " + std::to_string(id) + " is not a raw message");
    // The size before the buffer is read
    if (e->reliability == Reliability::Unreliable ? size > kMaxMessagePayload : size > kMaxReliablePayload)
        SAIGA_EXIT_ERROR("World::sendRaw: the message " + e->name + " has " + std::to_string(size) + " bytes");
    enqueueMessage(peer, *e, std::vector<uint8_t>(data, data + size));
}

void World::endSendBatch()
{
    SAIGA_ASSERT(sendBatchDepth > 0, "endSendBatch without beginSendBatch");
    if (--sendBatchDepth == 0 && !inStep()) flushOutbox();
}

void World::flushOutbox()
{
    exclusiveOnly("flushOutbox");
    if (outbox.empty() || !net) return;
    // Groups per (peer, channel, reliability) in first-seen order; send order inside a group
    struct Group
    {
        uint8_t peer;
        Channel channel;
        Reliability reliability;
        std::vector<size_t> entries;
    };
    std::vector<Group> groups;
    for (size_t i = 0; i < outbox.size(); ++i)
    {
        const OutboxEntry& e = outbox[i];
        Group* g             = nullptr;
        for (Group& x : groups)
            if (x.peer == e.peer && x.channel == e.channel && x.reliability == e.reliability) g = &x;
        if (!g)
        {
            groups.push_back(Group{e.peer, e.channel, e.reliability, {}});
            g = &groups.back();
        }
        g->entries.push_back(i);
    }
    uint64_t bytes = 0;
    for (const Group& g : groups)
    {
        size_t k = 0;
        while (k < g.entries.size())
        {
            // [base sequence][count] then per message [sequence delta][id u16][length][payload]: the messages of
            // the packet are chosen first, then written straight into it (one copy of each payload)
            const uint64_t base = outbox[g.entries[k]].sequence;
            uint64_t previous   = base;
            size_t end = k, bodySize = 0;
            while (end < g.entries.size())
            {
                const OutboxEntry& e = outbox[g.entries[end]];
                const size_t size =
                    varintSize(e.sequence - previous) + 2 + varintSize(e.payload.size()) + e.payload.size();
                // A packet holds what fits kMaxPacket; a single larger (reliable) message is a packet of its own
                if (end > k && kMaxPacketHeader + bodySize + size > kMaxPacket) break;
                bodySize += size;
                previous = e.sequence;
                end++;
            }
            std::vector<uint8_t> packet;
            packet.reserve(varintSize(base) + varintSize(end - k) + bodySize);
            writeVarint(packet, base);
            writeVarint(packet, end - k);
            previous = base;
            for (; k < end; ++k)
            {
                const OutboxEntry& e = outbox[g.entries[k]];
                writeVarint(packet, e.sequence - previous);
                packet.push_back(uint8_t(e.id & 0xFF));
                packet.push_back(uint8_t(e.id >> 8));
                writeVarint(packet, e.payload.size());
                packet.insert(packet.end(), e.payload.begin(), e.payload.end());
                previous = e.sequence;
            }
            bytes += packet.size();
            net->send(g.peer, g.channel, packet, g.reliability);
        }
    }
    netCounts.messagesOut += outbox.size();
    netCounts.bytesOut += bytes;
    if (counterMessagesOut >= 0)
    {
        prof.addCounter(counterMessagesOut, double(outbox.size()));
        prof.addCounter(counterSentBytes, double(bytes));
    }
    outbox.clear();
}

void World::discardOutboxAfterLoad()
{
    netCounts.droppedOnLoad += outbox.size();
    outbox.clear();
}

void World::rejectInput(uint8_t peer, const std::string& why)
{
    netCounts.rejected++;
    if (counterRejected >= 0) prof.addCounter(counterRejected, 1);
    // At most 8 lines per peer and step (input from outside the process must not flood the log)
    if (rejectLogs[peer]++ < 8) SAIGA_LOG("net", "rejected input from peer %d: %s", int(peer), why.c_str());
}

bool World::decodePacket(uint8_t peer, const std::vector<uint8_t>& packet, std::vector<ReceivedMessage>& out)
{
    const uint8_t* d = packet.data();
    const size_t n   = packet.size();
    size_t pos       = 0;
    uint64_t base, count;
    if (!readVarint(d, n, pos, base) || !readVarint(d, n, pos, count) || count == 0 || count > (n - pos) / 4)
    {
        rejectInput(peer, "a malformed packet header");
        return false;
    }
    const size_t first = out.size();
    uint64_t sequence  = base;
    for (uint64_t i = 0; i < count; ++i)
    {
        uint64_t delta, length;
        // The first message has the base sequence, each later one a delta of at least 1 (send order, gaps allowed)
        if (!readVarint(d, n, pos, delta) || (i == 0 ? delta != 0 : delta == 0 || sequence + delta < sequence) ||
            pos + 2 > n)
        {
            out.resize(first);
            rejectInput(peer, "a malformed message header");
            return false;
        }
        sequence += delta;
        const MessageId id = MessageId(d[pos] | (uint16_t(d[pos + 1]) << 8));
        pos += 2;
        if (!readVarint(d, n, pos, length) || length > n - pos)
        {
            out.resize(first);
            rejectInput(peer, "a message length beyond the packet");
            return false;
        }
        out.push_back(ReceivedMessage{peer, sequence, id, std::vector<uint8_t>(d + pos, d + pos + length)});
        pos += size_t(length);
    }
    if (pos != n)
    {
        out.resize(first);
        rejectInput(peer, "bytes after the last message");
        return false;
    }
    return true;
}

void World::receiveMessages(bool engineOnly)
{
    // The peer lists of a completed step are replaced; after an aborted step they stay until a step completes
    if (peerListsCommitted)
    {
        joined.clear();
        left.clear();
        peerListsCommitted = false;
    }
    rejectLogs.fill(0);
    std::vector<ReceivedMessage> received;
    uint64_t bytes = 0;
    TransportEvent ev;
    while (net->poll(ev))
    {
        if (ev.type == TransportEvent::Connected)
        {
            // S26 (D13): a connection is not an admission; the host waits for the JoinRequest, a client sends it
            if (isHost())
            {
                if (std::find(joining.begin(), joining.end(), ev.peer) == joining.end() &&
                    std::find(peers.begin(), peers.end(), ev.peer) == peers.end())
                    joining.push_back(ev.peer);
            }
            else if (ev.peer == 0 && joinStateValue == JoinState::Joining)
            {
                // The Connected event is consumed here: the request must survive an abort of this step's phase 1
                // (the outbox drops the aborted phase's entries; nothing would send it again)
                const size_t mark = outbox.size();
                repl->sendJoinRequest();
                for (size_t k = mark; k < outbox.size(); ++k) outbox[k].phase = Phase::None;
            }
        }
        else if (ev.type == TransportEvent::Disconnected)
        {
            joining.erase(std::remove(joining.begin(), joining.end(), ev.peer), joining.end());
            if (std::find(peers.begin(), peers.end(), ev.peer) != peers.end())
            {
                peers.erase(std::remove(peers.begin(), peers.end(), ev.peer), peers.end());
                left.push_back(ev.peer);
            }
        }
        else
        {
            bytes += ev.packet.size();
            decodePacket(ev.peer, ev.packet, received);
        }
    }
    netCounts.bytesIn += bytes;
    if (counterReceivedBytes >= 0) prof.addCounter(counterReceivedBytes, double(bytes));
    // Within a round the order is (peer, sequence), independent of the arrival order; a leftover of an aborted step
    // comes first
    std::stable_sort(received.begin(), received.end(), [](const ReceivedMessage& a, const ReceivedMessage& b)
                     { return a.peer != b.peer ? a.peer < b.peer : a.sequence < b.sequence; });
    for (auto& m : received) inbox.push_back(std::move(m));
    size_t i = 0;
    // stepNetworkOnly: game messages stay queued (in order) for the next step
    std::vector<ReceivedMessage> deferred;
    try
    {
        for (; i < inbox.size(); ++i)
        {
            const ReceivedMessage& m = inbox[i];
            // S26 (D13): the host accepts only a JoinRequest from a peer that is not admitted (checked before the
            // engine-only deferral, so stepNetworkOnly and a full step treat it alike); a joining client defers
            // everything but the host's answer (channels are ordered only per channel: a Control message of the
            // admission step may overtake JoinAccept), a rejected client handles nothing
            if (isHost() && m.id != MessageId(EngineMessage::JoinRequest) &&
                std::find(peers.begin(), peers.end(), m.peer) == peers.end())
            {
                rejectInput(m.peer, "a message from a peer that was not admitted");
                continue;
            }
            if (!isHost() && joinStateValue == JoinState::Rejected)
            {
                // Before the engine-only deferral: dropped in network-only passes too (not carried in the inbox).
                // Counted, logged once (a rejected client would otherwise log 8 lines every step for ever)
                netCounts.rejected++;
                if (counterRejected >= 0) prof.addCounter(counterRejected, 1);
                if (!loggedRejectedDrops)
                {
                    loggedRejectedDrops = true;
                    SAIGA_LOG("net", "the join was rejected: every later message of the host is dropped");
                }
                continue;
            }
            if (engineOnly && m.id >= MessageId(EngineMessage::FirstGame))
            {
                deferred.push_back(std::move(inbox[i]));
                continue;
            }
            else if (joinStateValue == JoinState::Joining && m.id != MessageId(EngineMessage::JoinAccept) &&
                     m.id != MessageId(EngineMessage::JoinReject))
            {
                // Unreliable messages (per-step snapshots, poses) are dropped, not deferred: they would fill the bound
                // and push out the reliable ones that must not be lost (a newer one follows anyway)
                const MessageList::Entry* de = messages.find(m.id);
                if (de && de->reliability == Reliability::Unreliable) continue;
                if (deferredWhileJoining.size() >= kMaxDeferredWhileJoining)
                {
                    // A lost reliable message would leave the client diverged for good: the join fails instead
                    rejectInput(m.peer, "more than 1024 messages before JoinAccept");
                    joinStateValue    = JoinState::Rejected;
                    joinRejectionText = "more than 1024 reliable messages arrived before JoinAccept";
                    deferredWhileJoining.clear();
                }
                else
                    deferredWhileJoining.push_back(std::move(inbox[i]));
                continue;
            }
            const MessageList::Entry* e = messages.find(m.id);
            if (!e)
            {
                rejectInput(m.peer, "an unknown message " + std::to_string(m.id));
                continue;
            }
            std::string error;
            const size_t outboxMark = outbox.size();
            const bool wasJoining   = joinStateValue == JoinState::Joining;
            if (!e->dispatch(*this, m.peer, m.payload.data(), m.payload.size(), error))
            {
                rejectInput(m.peer, e->name + ": " + error);
                continue;
            }
            netCounts.messagesIn++;
            if (counterMessagesIn >= 0) prof.addCounter(counterMessagesIn, 1);
            // The handler's structural changes apply before the next handler: a message is consumed together with them
            // and with its sends (an abort later in phase 1 must not drop a consumed message's reply)
            flushCommands();
            for (size_t k = outboxMark; k < outbox.size(); ++k) outbox[k].phase = Phase::None;
            // S26: the messages deferred while joining are handled right after JoinAccept, merged with the round's rest
            // in (peer, sequence) order (an OwnerCommand that overtook JoinAccept on Control follows the spawn sent
            // before it on State when both are here)
            if (wasJoining && joinStateValue != JoinState::Joining && !deferredWhileJoining.empty())
            {
                if (joinStateValue == JoinState::Joined)
                {
                    inbox.insert(inbox.begin() + std::ptrdiff_t(i + 1),
                                 std::make_move_iterator(deferredWhileJoining.begin()),
                                 std::make_move_iterator(deferredWhileJoining.end()));
                    std::stable_sort(inbox.begin() + std::ptrdiff_t(i + 1), inbox.end(),
                                     [](const ReceivedMessage& a, const ReceivedMessage& b)
                                     { return a.peer != b.peer ? a.peer < b.peer : a.sequence < b.sequence; });
                }
                deferredWhileJoining.clear();
            }
        }
    }
    catch (...)
    {
        // The throwing message is consumed too (a poison message must not abort every later step); its partial
        // commands are dropped by abortStep; the rest is handled first in the next step
        netCounts.handlerExceptions++;
        inbox.erase(inbox.begin(), inbox.begin() + std::ptrdiff_t(i + 1));
        inbox.insert(inbox.begin(), std::make_move_iterator(deferred.begin()), std::make_move_iterator(deferred.end()));
        throw;
    }
    inbox.swap(deferred);
    // OwnerCommands whose Spawn has arrived by now (in this pass or an earlier one) are applied
    if (!isHost()) repl->retryOwnerCommands();
}

}  // namespace Engine
}  // namespace Saiga

namespace Saiga
{
namespace Engine
{
// ---- render assets and the render sink (S19b)
// ----------------------------------------------------------------------------------------------

Vulkan::MeshId World::registerMesh(const std::string& name, std::shared_ptr<const Vulkan::MeshLods> lods,
                                   Vulkan::MaterialId material)
{
    SAIGA_ASSERT(!inStep(), "World::registerMesh inside a step");
    if (name.empty()) SAIGA_EXIT_ERROR("World::registerMesh: an empty name");
    if (meshByName.count(name)) SAIGA_EXIT_ERROR("World::registerMesh: the mesh \"" + name + "\" is registered twice");
    if (!lods || lods->lods.empty()) SAIGA_EXIT_ERROR("World::registerMesh: the mesh \"" + name + "\" has no LODs");
    if (material < Vulkan::kGameReservedIds || material - Vulkan::kGameReservedIds >= materialTable.size())
        SAIGA_EXIT_ERROR("World::registerMesh: the mesh \"" + name + "\" names an unregistered material");
    if (Vulkan::kGameReservedIds + meshTable.size() > 0xFFFF) SAIGA_EXIT_ERROR("World::registerMesh: too many meshes");
    const Vulkan::MeshId id = Vulkan::MeshId(Vulkan::kGameReservedIds + meshTable.size());
    meshTable.push_back(MeshEntry{name, std::move(lods), material});
    meshByName[name] = id;
    if (RenderSink* sink = extractor->sink())
    {
        sink->registerMesh(id, name, meshTable.back().lods, material);
        extractor->meshRegistered();
    }
    return id;
}

Vulkan::MaterialId World::registerMaterial(const std::string& name, const Vulkan::MaterialData& data)
{
    SAIGA_ASSERT(!inStep(), "World::registerMaterial inside a step");
    if (name.empty()) SAIGA_EXIT_ERROR("World::registerMaterial: an empty name");
    if (materialByName.count(name))
        SAIGA_EXIT_ERROR("World::registerMaterial: the material \"" + name + "\" is registered twice");
    if (Vulkan::kGameReservedIds + materialTable.size() > 0xFFFF)
        SAIGA_EXIT_ERROR("World::registerMaterial: too many materials");
    const Vulkan::MaterialId id = Vulkan::MaterialId(Vulkan::kGameReservedIds + materialTable.size());
    materialTable.push_back(MaterialEntry{name, data});
    materialByName[name] = id;
    if (RenderSink* sink = extractor->sink()) sink->registerMaterial(id, name, data);
    return id;
}

void World::registerMeshAlias(const std::string& oldName, const std::string& name)
{
    SAIGA_ASSERT(!inStep(), "World::registerMeshAlias inside a step");
    if (!meshByName.count(name))
        SAIGA_EXIT_ERROR("World::registerMeshAlias: \"" + name + "\" is not a registered mesh");
    if (meshByName.count(oldName))
        SAIGA_EXIT_ERROR("World::registerMeshAlias: \"" + oldName + "\" is a registered mesh");
    for (const auto& a : meshAliases)
        if (a.first == oldName) SAIGA_EXIT_ERROR("World::registerMeshAlias: \"" + oldName + "\" has an alias already");
    meshAliases.push_back({oldName, name});
    // Entities that name oldName (kept unresolved by a load or the add path) are drawn now
    if (extractor->sink()) extractor->meshRegistered();
}

Vulkan::MeshId World::findMesh(const std::string& name) const
{
    auto it = meshByName.find(name);
    if (it != meshByName.end()) return it->second;
    for (const auto& a : meshAliases)
        if (a.first == name) return findMesh(a.second);
    return 0;
}

Vulkan::MaterialId World::findMaterial(const std::string& name) const
{
    auto it = materialByName.find(name);
    return it == materialByName.end() ? Vulkan::MaterialId(0) : it->second;
}

std::string World::meshName(Vulkan::MeshId id) const
{
    if (id < Vulkan::kGameReservedIds || id - Vulkan::kGameReservedIds >= meshTable.size()) return {};
    return meshTable[id - Vulkan::kGameReservedIds].name;
}

uint64_t World::renderTableHash() const
{
    Hasher h;
    h.addU64(meshTable.size());
    for (size_t i = 0; i < meshTable.size(); ++i)
        h.addU32(uint32_t(Vulkan::kGameReservedIds + i)).addString(meshTable[i].name).addU32(meshTable[i].material);
    h.addU64(materialTable.size());
    for (size_t i = 0; i < materialTable.size(); ++i)
        h.addU32(uint32_t(Vulkan::kGameReservedIds + i)).addString(materialTable[i].name);
    h.addU64(meshAliases.size());
    for (const auto& a : meshAliases) h.addString(a.first).addString(a.second);
    return h.value();
}

void World::setRenderSink(RenderSink* sink)
{
    SAIGA_ASSERT(!inStep(), "World::setRenderSink inside a step");
    if (sink)
    {
        // Every registration so far (materials first: meshes name them)
        for (size_t i = 0; i < materialTable.size(); ++i)
            sink->registerMaterial(Vulkan::MaterialId(Vulkan::kGameReservedIds + i), materialTable[i].name,
                                   materialTable[i].data);
        for (size_t i = 0; i < meshTable.size(); ++i)
            sink->registerMesh(Vulkan::MeshId(Vulkan::kGameReservedIds + i), meshTable[i].name, meshTable[i].lods,
                               meshTable[i].material);
        // The render settings per space (S21): one call per SpaceId (from S23a several spaces may share a template)
        for (size_t i = 0; i < spaceCount(); ++i)
        {
            const SpaceTemplate& t = spaceTemplate(SpaceId(i));
            Vulkan::SpaceRenderSettings settings;
            settings.openWorld  = t.kind == SpaceKind::OpenWorld;
            settings.background = t.background.cast<float>();
            sink->setSpaceSettings(SpaceId(i), settings);
        }
    }
    extractor->setSink(sink);
    // The terrain's send point (S20): a new sink receives what the store holds
    terrainSys->setSink(sink);
    // S23b: the content sets are built again on the new sink
    contentRenderSys->setSink(sink);
    farContentSys->setSink(sink);
    // S30: the piece sets and light lists are built again on the new sink
    pieceRenderSys->setSink(sink);
}

RenderSink* World::renderSink() const
{
    return extractor->sink();
}

bool World::resolveRenderMesh(std::string& name, Vulkan::MeshId& id) const
{
    id = 0;
    if (name.empty()) return true;
    auto it = meshByName.find(name);
    if (it != meshByName.end())
    {
        id = it->second;
        return true;
    }
    for (const auto& a : meshAliases)
        if (a.first == name)
        {
            std::string renamed = a.second;
            if (!resolveRenderMesh(renamed, id)) return false;
            name = renamed;
            return true;
        }
    return false;
}

void World::validateRenderInstance(Entity e, RenderInstance& value) const
{
    Vulkan::MeshId id = 0;
    if (!resolveRenderMesh(value.mesh, id))
    {
        // Logged in every build (once per write); the name is kept: tracked, not drawn until a mesh of that name is
        // registered (World::registerMesh creates the instance then). A load still rejects an unknown name
        SAIGA_LOG_E("render", e,
                    "RenderInstance: the mesh \"%s\" is not registered (tracked, drawn once it is registered)",
                    value.mesh.c_str());
        id = 0;
    }
    value.cachedMesh = id;
}

void World::renderMeshWritten(Entity e, bool added, const std::string* previous)
{
    RenderInstance& ri = reg.get<RenderInstance>(e);
    validateRenderInstance(e, ri);
    if (added || (previous && *previous == ri.mesh)) return;
    // The name record: the extract recreates the instance (replication presence and changes_since report it so)
    auto record = log.prepare(2);
    record.append(e, RenderInstance::id, false);
    record.append(e, RenderInstance::id, true);
}

void World::setRenderMesh(Entity e, const std::string& name)
{
    checkNotParallel("setRenderMesh");
    exclusiveOnly("setRenderMesh");
    std::string resolved = name;
    Vulkan::MeshId id    = 0;
    if (!resolveRenderMesh(resolved, id))
    {
        SAIGA_ASSERT(false, "World::setRenderMesh: the mesh \"" + name + "\" is not registered");
        return;
    }
    if (deferring() || (flushing && reg.reserved(e)))
    {
        SAIGA_ASSERT(reg.alive(e) || reg.reserved(e), "setRenderMesh: the entity is not alive");
        record(makeCommand([e, resolved](World& w) { w.setRenderMesh(e, resolved); }));
        return;
    }
    if (flushing && !reg.alive(e)) return;
    SAIGA_ASSERT(reg.alive(e), "setRenderMesh: the entity is not alive");
    if (!reg.has<RenderInstance>(e))
    {
        addNow<RenderInstance>(e, RenderInstance(resolved));
        return;
    }
    const std::string previous = reg.read<RenderInstance>(e).mesh;
    // A load hook must not change saved state (the add branch is checked by addNow); the same name is no change
    if (loadHookPhase && previous != resolved && !checkLoadHook("setRenderMesh", e, RenderInstance::id)) return;
    reg.get<RenderInstance>(e).mesh = resolved;
    renderMeshWritten(e, false, &previous);
}

}  // namespace Engine
}  // namespace Saiga
