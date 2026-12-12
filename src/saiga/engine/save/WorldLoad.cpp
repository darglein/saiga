/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// World::tryLoad (docs/engine_design.md §15.2, S11): the save is parsed, every value decoded into staged values and
// every rule checked before the world changes (a rejected save leaves it unchanged); then the commit replaces the
// entities, restores the world state, rebuilds the derived state and recreates the game objects.

#include "saiga/engine/components/PendingTransition.h"
#include "saiga/engine/components/Player.h"
#include "saiga/engine/components/RenderInstance.h"
#include "saiga/engine/components/SpaceLink.h"
#include "saiga/engine/content/ChunkRecords.h"
#include "saiga/engine/content/ContentHash.h"
#include "saiga/engine/content/GenerationPipeline.h"
#include "saiga/engine/content/StoredBaseCodec.h"
#include "saiga/engine/content/StoredBaseConversion.h"
#include "saiga/engine/content/StoredBases.h"
#include "saiga/engine/core/Log.h"
#include "saiga/engine/gameplay/Behaviour.h"
#include "saiga/engine/net/Replication.h"
#include "saiga/engine/pieces/PieceCodec.h"
#include "saiga/engine/pieces/PieceRenderSystem.h"
#include "saiga/engine/pieces/PieceStore.h"
#include "saiga/engine/save/ChunkStore.h"
#include "saiga/engine/save/EntityGroup.h"
#include "saiga/engine/save/EntityUnloading.h"
#include "saiga/engine/save/GenericDecode.h"
#include "saiga/engine/save/SaveDirectory.h"
#include "saiga/engine/save/SaveDirectoryFormat.h"
#include "saiga/engine/save/SaveReader.h"
#include "saiga/engine/save/StagingCore.h"
#include "saiga/engine/streaming/ChunkResidency.h"
#include "saiga/engine/streaming/SimulationSet.h"
#include "saiga/engine/sync/ExtractSystem.h"
#include "saiga/engine/terrain/TerrainEditStore.h"
#include "saiga/engine/terrain/TerrainSystem.h"
#include "saiga/engine/world/SpatialGridSystem.h"
#include "saiga/engine/world/World.h"

#include <algorithm>
#include <chrono>
#include <map>
#include <optional>
#include <set>

#include <unordered_set>

namespace Saiga
{
namespace Engine
{
class WorldLoader : public StagingCore
{
   public:
    explicit WorldLoader(World& w) : StagingCore(w) {}
    // dir: a directory open (the store part, the terrain and the records come from the records, Scope 5 of S25)
    LoadResult run(const std::vector<uint8_t>& data, DirectoryLoad* dir = nullptr);

   private:
    bool checkSlots();
    bool stageEvents(const std::vector<uint8_t>& data);
    bool checkFreedStateEntities();
    // S21: the SPCE rows against the setup (the prefix rule), before anything is staged
    bool checkSpaceTable();
    // The defaults of the state components the commit will add, per (state entity, component), before the commit
    bool buildStateDefaults(std::string& error);
    // S25: EGRP (the stored groups and unloaded spaces of a blob) into the staged store: chunks inside their spaces,
    // group forms structurally valid, PersistentIds unique across COMP and every group, unloaded spaces without a
    // state entity in ENTS
    bool stageStore(const std::vector<uint8_t>& data);
    // S22: TERR decoded and checked against the world (spaces, spacing, N, the chunk range, the border rule) into a
    // staged TerrainEditStore (only blocks with a non-zero delta); no hook is called
    bool stageTerrain(const std::vector<uint8_t>& data);
    // S23a: GENR and CREC against the setup (seed, generator names, versions, slot tables; the plans of the saved
    // pins with their phase B: the combined plan hash and the space table), the records against the plans; a save
    // without GENR only with legacyTerrain generators
    bool stageGeneration();
    // S27d: BASE (or the directory's RBAS) against the staged records and plans: a stored base only for a record at
    // a retired version, its version and pin equal to the record's and the space's, the codec's bounds and hashes;
    // every record below the build's callableFrom has one; the current versions are not retired
    bool stageStoredBases(const std::vector<uint8_t>& data);
    // S30 (Q14): PIEC (or the directory's RPCE) against the world and the plans the load commits: open-world spaces
    // with a TERR sequence > 0 per chunk, the chunks' pieces imported (types by name, the states through the saved
    // schema, the stamped counters, the positions); S30a: refused on a World with a transport
    bool stagePieces(const std::vector<uint8_t>& data);
    // S30: the staged pieces replace the store; every chunk with pieces before or after is Replaced
    void commitPieces();
    // S23a: other pins replace the plans and drop everything derived from the old ones; the records are replaced
    void commitGeneration();
    // S22: the staged terrain replaces the store; every chunk with deltas before or after goes through
    // onTerrainChanged (no event); the host state list and the change list are cleared
    void commitTerrain();
    void commit();
    void restoreStateEntities();
    void startObjects(LoadResult& result);
    // S24 (Scope 9): a streaming world drops its residency, completes the required chunks of the loaded centres and
    // evaluates every Simulated flag before tryLoad returns; a world without streaming sets the flag on every entity
    void rebuildStreaming();

    std::vector<std::unique_ptr<StagedValues>> stagedEvents;
    // The defaults of the state components the commit will add, built before it (restoreStateEntities moves them in):
    // index 0 the world-state entity, 1 + s the space-state entity of space s; each by component ID
    std::vector<World::StateDefaults> stateDefaults;
    std::vector<std::string> droppedEvents;
    DirectoryLoad* directory = nullptr;
    StoreStage stagedStore;
    std::unique_ptr<TerrainEditStore> stagedTerrain;
    std::optional<GenerationPlans> stagedPlans;  // only when the pins change the plans
    std::map<ChunkId, ChunkRecord> stagedRecords;
    std::set<ChunkId> stagedStamped;
    std::map<ChunkId, StoredBase> stagedBases;
    PieceStore::Map stagedPieces;
};

namespace
{
bool alive(const ParsedSave::Slot& s)
{
    return s.state == uint8_t(SlotState::Alive);
}
}  // namespace

bool WorldLoader::checkSlots()
{
    const auto& slots = p.slots;
    if (slots.empty()) return fail("the slot table is empty");
    const uint8_t knownFlags = Registry::kSimulated | Registry::kWorldState | Registry::kSpaceState;
    int worldStates          = 0;
    for (size_t i = 1; i < slots.size(); ++i)
    {
        const auto& s = slots[i];
        if (s.state != uint8_t(SlotState::Free) && s.state != uint8_t(SlotState::Alive))
            return fail("slot " + std::to_string(i) + " has the invalid state " + std::to_string(s.state));
        if (s.flags & ~knownFlags) return fail("slot " + std::to_string(i) + " has unknown flags");
        if (!alive(s) && s.flags) return fail("the free slot " + std::to_string(i) + " has flags");
        if ((s.flags & Registry::kWorldState) && (s.flags & Registry::kSpaceState))
            return fail("slot " + std::to_string(i) + " is world state and space state");
        worldStates += (s.flags & Registry::kWorldState) ? 1 : 0;
    }
    if (worldStates > 1) return fail("more than one world-state entity");
    // At most one space-state entity per space: checkSpaces (on the staged spaces)
    std::vector<bool> listed(slots.size(), false);
    for (uint32_t index : p.freeList)
    {
        if (index == 0 || index >= slots.size() || alive(slots[index]))
            return fail("the free list names the slot " + std::to_string(index) + ", which is not a free slot");
        if (listed[index]) return fail("the free list names the slot " + std::to_string(index) + " twice");
        listed[index] = true;
    }
    // A free slot that is not in the free list was retired (its generation wrapped around to 0)
    for (size_t i = 1; i < slots.size(); ++i)
        if (!alive(slots[i]) && !listed[i] && slots[i].generation != 0)
            return fail("the free slot " + std::to_string(i) + " is neither in the free list nor retired");
    drop.assign(slots.size(), false);
    return true;
}

bool StagingCore::claim(ComponentId id, uint32_t index, const std::string& what)
{
    if (index == 0 || index >= p.slots.size() || !alive(p.slots[index]))
        return fail(what + ": the entity index " + std::to_string(index) + " is not an alive slot");
    auto& s = seen[id];
    if (s.empty()) s.assign(p.slots.size(), false);
    if (s[index]) return fail(what + ": entity index " + std::to_string(index) + " has it twice");
    s[index] = true;
    return true;
}

bool StagingCore::stageComponents(const std::vector<uint8_t>& data)
{
    SaveDecoder decoder(p.schema, &current, &w.migrationList);
    bool transformSeen = false;
    for (const ParsedSave::Block& b : p.components)
    {
        const SchemaType& savedType = p.schema.types[b.schemaIndex];
        const std::string& name     = savedType.name;
        // A type without values needs no counterpart (Transform is required below anyway)
        if (b.count == 0 && name != Transform::name)
        {
            if (b.end != b.begin) return fail("component " + name + ": bytes in an empty block");
            continue;
        }
        BinaryReader r(data.data() + b.begin, b.end - b.begin);
        const std::string what = "component " + name;

        enum class Mode
        {
            Fast,
            Slow,
            Skip,
            DropEntity,
            Replace
        } mode                       = Mode::Slow;
        int target                   = reg.findComponent(name);
        const SchemaType* targetType = nullptr;
        if (name == Transform::name) target = Transform::id;
        if (target >= 0 && reg.registered(ComponentId(target)))
        {
            if (!reg.savedComponent(ComponentId(target)))
                mode = Mode::Skip;  // now Saved::No: dropped silently
            else
            {
                targetType = current.find(SchemaKind::Component, name);
                std::string reason;
                const SchemaMatch m = compareTypes(p.schema, savedType, current, *targetType, reason);
                if (m == SchemaMatch::Incompatible) return fail(reason);
                mode = m == SchemaMatch::Same ? Mode::Fast : Mode::Slow;
            }
        }
        else
        {
            const MigrationList::Removed* removed = w.migrationList.findRemoved(name);
            if (!removed)
                return fail("the save contains the component " + name +
                            ", which is not registered and has no Removed entry (MigrationList::addRemoved)");
            if (removed->policy == RemovedPolicy::DropComponent)
                mode = Mode::Skip;
            else if (removed->policy == RemovedPolicy::DropEntity)
                mode = Mode::DropEntity;
            else
            {
                mode   = Mode::Replace;
                target = reg.findComponent(removed->replacement);
                if (target < 0 || !reg.savedComponent(ComponentId(target)) || target == Transform::id)
                    return fail("the replacement " + removed->replacement + " of the removed component " + name +
                                " is not a registered saved component");
                targetType = current.find(SchemaKind::Component, removed->replacement);
            }
        }
        if (mode == Mode::Skip)
        {
            // Dropped, but checked like every other value (a malformed save must not replace the world): alive, each
            // entity once, every value readable
            std::vector<bool> seen(p.slots.size(), false);
            for (uint64_t k = 0; k < b.count; ++k)
            {
                uint32_t index = 0;
                r.read(index);
                if (!r.ok()) return fail(what + ": " + r.error());
                if (index == 0 || index >= p.slots.size() || !alive(p.slots[index]))
                    return fail(what + ": the entity index " + std::to_string(index) + " is not an alive slot");
                if (seen[index]) return fail(what + ": the entity index " + std::to_string(index) + " appears twice");
                seen[index] = true;
                std::string e;
                if (!decoder.skip(savedType, r, e))
                    return fail(what + ", entity index " + std::to_string(index) + ": " + e);
            }
            if (!r.atEnd()) return fail(what + ": bytes left over");
            continue;
        }
        if (target == Transform::id) transformSeen = true;
        const ComponentId id = ComponentId(std::max(target, 0));
        if ((mode == Mode::Fast || mode == Mode::Slow || mode == Mode::Replace) && id != Transform::id && !staged[id])
            staged[id] = reg.poolById(id)->newStage();

        for (uint64_t k = 0; k < b.count; ++k)
        {
            uint32_t index = 0;
            r.read(index);
            if (!r.ok()) return fail(what + ": " + r.error());
            const std::string where = what + ", entity index " + std::to_string(index);
            if (mode == Mode::DropEntity)
            {
                if (index == 0 || index >= p.slots.size() || !alive(p.slots[index]))
                    return fail(where + ": not an alive slot");
                drop[index] = true;
                json11::Json ignored;
                std::string e;
                if (!decoder.decode(savedType, r, nullptr, ignored, e)) return fail(where + ": " + e);
                continue;
            }
            if (!claim(id, index, what)) return false;
            if (mode == Mode::Fast)
            {
                if (id == Transform::id)
                {
                    Transform t;
                    r.read(t);
                    transforms.indices.push_back(index);
                    transforms.values.push_back(std::move(t));
                }
                else
                    reg.poolById(id)->stageBinary(*staged[id], index, r);
                if (!r.ok()) return fail(where + ": " + r.error());
                continue;
            }
            json11::Json json;
            std::string e;
            // Slow: migrated to the registered version; Replace: the removed type's own migrations, then by name
            if (!decoder.decode(savedType, r, mode == Mode::Slow ? targetType : nullptr, json, e))
                return fail(where + ": " + e);
            if (mode == Mode::Replace)
            {
                FieldMap fm;
                fm.fields = json.object_items();
                for (auto it = fm.fields.begin(); it != fm.fields.end();)
                {
                    bool known = false;
                    for (const FieldInfo& f : targetType->fields) known = known || f.name == it->first;
                    it = known ? std::next(it) : fm.fields.erase(it);
                }
                json = json11::Json(fm.fields);
            }
            if (id == Transform::id)
            {
                Transform t;
                if (!fromJson(json, t, &e, false)) return fail(where + ": " + e);
                transforms.indices.push_back(index);
                transforms.values.push_back(std::move(t));
            }
            else if (!reg.poolById(id)->stageJson(*staged[id], index, json, e))
                return fail(where + ": " + e);
        }
        if (!r.atEnd()) return fail(what + ": bytes left over");
    }
    // Every alive entity has a Transform
    for (size_t i = 1; i < p.slots.size(); ++i)
        if (alive(p.slots[i]) && (!transformSeen || seen[Transform::id].empty() || !seen[Transform::id][i]))
            return fail("the alive entity index " + std::to_string(i) + " has no Transform");
    return true;
}

bool WorldLoader::stageEvents(const std::vector<uint8_t>& data)
{
    SaveDecoder decoder(p.schema, &current, &w.migrationList);
    stagedEvents.resize(w.events.all().size());
    for (const ParsedSave::Block& b : p.events)
    {
        const SchemaType& savedType = p.schema.types[b.schemaIndex];
        BinaryReader r(data.data() + b.begin, b.end - b.begin);
        EventQueueBase* q = w.events.find(savedType.name);
        if (!q)
        {
            // Events live one step: a type that no longer exists is dropped (logged after the commit), after its
            // values were checked
            for (uint64_t k = 0; k < b.count; ++k)
            {
                std::string e;
                if (!decoder.skip(savedType, r, e)) return fail("event " + savedType.name + ": " + e);
            }
            if (!r.atEnd()) return fail("event " + savedType.name + ": bytes left over");
            droppedEvents.push_back(savedType.name + " (" + std::to_string(b.count) + ")");
            continue;
        }
        const SchemaType* targetType = current.find(SchemaKind::Event, savedType.name);
        std::string reason;
        const SchemaMatch m = compareTypes(p.schema, savedType, current, *targetType, reason);
        if (m == SchemaMatch::Incompatible) return fail(reason);
        auto& stage = stagedEvents[q->id];
        if (!stage) stage = q->newStage();
        for (uint64_t k = 0; k < b.count; ++k)
        {
            const std::string where = "event " + savedType.name;
            if (m == SchemaMatch::Same)
            {
                if (!q->stageBinary(*stage, r)) return fail(where + ": " + r.error());
                continue;
            }
            json11::Json json;
            std::string e;
            if (!decoder.decode(savedType, r, targetType, json, e) || !q->stageJson(*stage, json, e))
                return fail(where + ": " + e);
        }
        if (!r.atEnd()) return fail("event " + savedType.name + ": bytes left over");
    }
    return true;
}

bool StagingCore::mapClasses()
{
    if (!staged[Behaviour::id]) return true;
    auto& s = static_cast<StagedOf<Behaviour>&>(*staged[Behaviour::id]);
    std::vector<bool> keep(s.values.size(), true);
    for (size_t i = 0; i < s.values.size(); ++i)
    {
        Behaviour& b = s.values[i];
        if (s.indices[i] < p.slots.size() &&
            (p.slots[s.indices[i]].flags & (Registry::kWorldState | Registry::kSpaceState)))
            return fail("entity index " + std::to_string(s.indices[i]) + ": a world-state entity has a game object");
        const std::string* name = p.schema.className(b.classId);
        const std::string where = "entity index " + std::to_string(s.indices[i]);
        if (!name) return fail(where + ": the class ID " + std::to_string(b.classId) + " is not in the saved schema");
        const ClassList::ClassInfo* c = w.classes.find(*name);
        if (!c)
        {
            const MigrationList::Removed* removed = w.migrationList.findRemoved(*name);
            if (!removed)
                return fail(where + ": the class " + *name +
                            " is not registered and has no Removed entry (MigrationList::addRemoved)");
            if (removed->policy == RemovedPolicy::DropEntity)
                drop[s.indices[i]] = true;
            else if (removed->policy == RemovedPolicy::DropComponent)
                keep[i] = false;
            else
            {
                c = w.classes.find(removed->replacement);
                if (!c)
                    return fail("the replacement class " + removed->replacement + " of " + *name +
                                " is not registered");
            }
        }
        if (c) b.classId = c->id;
    }
    filterStage(s, keep);
    return true;
}

bool StagingCore::dropEntities()
{
    // The descendants of dropped entities are dropped too (breadth first over the staged Parents)
    std::vector<std::vector<uint32_t>> childrenOf;
    if (staged[Parent::id])
    {
        const auto& s = static_cast<StagedOf<Parent>&>(*staged[Parent::id]);
        childrenOf.resize(p.slots.size());
        for (size_t i = 0; i < s.values.size(); ++i)
            if (s.values[i].entity.index < p.slots.size()) childrenOf[s.values[i].entity.index].push_back(s.indices[i]);
    }
    std::vector<uint32_t> queue;
    for (uint32_t i = 1; i < uint32_t(drop.size()); ++i)
        if (drop[i]) queue.push_back(i);
    for (size_t k = 0; k < queue.size(); ++k)
    {
        const uint32_t i = queue[k];
        if (p.slots[i].flags & (Registry::kWorldState | Registry::kSpaceState))
            return fail("the world-state entity " + std::to_string(i) + " would be dropped by a removed type");
        if (childrenOf.empty()) continue;
        for (uint32_t c : childrenOf[i])
            if (!drop[c])
            {
                drop[c] = true;
                queue.push_back(c);
            }
    }
    // Dropped slots become free like destroyed ones: the next generation, appended to the free list in index order
    // (a wrapped generation retires the slot)
    std::vector<uint32_t> dropped;
    for (uint32_t i = 1; i < uint32_t(drop.size()); ++i)
        if (drop[i]) dropped.push_back(i);
    for (uint32_t i : dropped)
    {
        auto& s      = p.slots[i];
        s.state      = uint8_t(SlotState::Free);
        s.flags      = 0;
        s.generation = s.generation + 1;
        if (s.generation != 0) p.freeList.push_back(i);
    }
    generation.assign(p.slots.size(), -1);
    for (size_t i = 1; i < p.slots.size(); ++i)
        if (alive(p.slots[i])) generation[i] = int64_t(p.slots[i].generation);
    return true;
}

bool StagingCore::checkHierarchy()
{
    if (!staged[Parent::id]) return true;
    const auto& s = static_cast<StagedOf<Parent>&>(*staged[Parent::id]);
    std::vector<int64_t> parentOf(p.slots.size(), -1);
    for (size_t i = 0; i < s.values.size(); ++i)
    {
        const uint32_t child = s.indices[i];
        if (generation[child] < 0) continue;
        const Entity parent     = s.values[i].entity;
        const std::string where = "entity index " + std::to_string(child);
        if (parent.index == 0 || parent.index >= generation.size() ||
            generation[parent.index] != int64_t(parent.generation))
            return fail(where + ": its Parent names an entity that is not alive");
        if (p.slots[child].flags & (Registry::kWorldState | Registry::kSpaceState))
            return fail(where + ": a world-state entity has a Parent");
        parentOf[child] = parent.index;
    }
    // No cycles: 0 unvisited, 1 on the current path, 2 done
    std::vector<uint8_t> state(p.slots.size(), 0);
    std::vector<uint32_t> path;
    for (uint32_t start = 1; start < uint32_t(parentOf.size()); ++start)
    {
        if (state[start] != 0) continue;
        path.clear();
        int64_t x = start;
        while (x >= 0 && state[size_t(x)] == 0)
        {
            state[size_t(x)] = 1;
            path.push_back(uint32_t(x));
            x = parentOf[size_t(x)];
        }
        if (x >= 0 && state[size_t(x)] == 1)
            return fail("the Parents form a cycle (entity index " + std::to_string(x) + ")");
        for (uint32_t y : path) state[y] = 2;
    }
    return true;
}

bool StagingCore::checkPersistent(uint64_t counter)
{
    if (!staged[Persistent::id]) return true;
    const auto& s = static_cast<StagedOf<Persistent>&>(*staged[Persistent::id]);
    std::unordered_set<uint64_t> ids;
    for (size_t i = 0; i < s.values.size(); ++i)
    {
        if (generation[s.indices[i]] < 0) continue;
        const uint64_t v = s.values[i].persistentId.value;
        if (v == 0) return fail("entity index " + std::to_string(s.indices[i]) + ": an invalid PersistentId");
        if (!ids.insert(v).second) return fail("the PersistentId " + std::to_string(v) + " is used twice");
        if (v > counter) return fail("the PersistentId " + std::to_string(v) + " is above the saved counter");
    }
    return true;
}

bool WorldLoader::checkFreedStateEntities()
{
    // A state entity whose components are no longer registered as world or space state is freed by the load; it must
    // not have children, a game object or a PersistentId (they would be left dangling)
    bool anyGlobal = false, anySpace = false;
    for (size_t id = 0; id < kMaxComponents; ++id)
    {
        anyGlobal = anyGlobal || reg.isGlobal(ComponentId(id));
        anySpace  = anySpace || reg.isSpaceState(ComponentId(id));
    }
    for (uint32_t i = 1; i < uint32_t(p.slots.size()); ++i)
    {
        if (generation[i] < 0) continue;
        const uint8_t f  = p.slots[i].flags;
        const bool freed = ((f & Registry::kWorldState) && !anyGlobal) || ((f & Registry::kSpaceState) && !anySpace);
        if (!freed) continue;
        auto has = [&](ComponentId id)
        {
            const auto& s = seen[id];
            return !s.empty() && s[i];
        };
        bool hasChildren = false;
        if (staged[Parent::id])
        {
            const auto& sp = static_cast<StagedOf<Parent>&>(*staged[Parent::id]);
            for (size_t k = 0; k < sp.values.size() && !hasChildren; ++k)
                hasChildren = generation[sp.indices[k]] >= 0 && sp.values[k].entity.index == i;
        }
        if (hasChildren || has(Persistent::id) || has(Behaviour::id))
            return fail("the state entity " + std::to_string(i) +
                        " would be freed (no state components are registered any more), but it has children, a "
                        "PersistentId or a game object");
    }
    return true;
}

bool WorldLoader::checkSpaceTable()
{
    saveSpaces = 1;
    if (!p.spaces) return true;
    const std::vector<SpaceTable::Row>& rows = p.spaces->rows;
    if (rows.size() > w.spaceCount())
        return fail("the save has " + std::to_string(rows.size()) + " spaces and the setup " +
                    std::to_string(w.spaceCount()) + " (space templates are append-only)");
    auto kindName = [](SpaceKind k) { return std::string(k == SpaceKind::Enclosed ? "enclosed" : "open world"); };
    for (size_t i = 0; i < rows.size(); ++i)
    {
        const SpaceTemplate& t = w.spaceTemplate(SpaceId(i));
        if (rows[i].name != t.name)
            return fail("space " + std::to_string(i) + " is '" + rows[i].name + "' in the save and '" + t.name +
                        "' in the setup");
        if (rows[i].kind != t.kind)
            return fail("space " + std::to_string(i) + " ('" + t.name + "') is " + kindName(rows[i].kind) +
                        " in the save and " + kindName(t.kind) + " in the setup");
    }
    saveSpaces = rows.size();
    return true;
}

bool StagingCore::checkSpaces()
{
    stagedSpace.assign(p.slots.size(), -1);
    for (size_t k = 0; k < transforms.indices.size(); ++k)
    {
        const uint32_t i = transforms.indices[k];
        if (generation[i] < 0) continue;
        const SpaceId space = transforms.values[k].space();
        if (space >= saveSpaces)
            return fail("entity index " + std::to_string(i) + " is in space " + std::to_string(space) +
                        ", but the save has " + std::to_string(saveSpaces) + " space" + (saveSpaces == 1 ? "" : "s"));
        stagedSpace[i] = space;
    }
    std::vector<int64_t> stateOf(saveSpaces, -1);
    for (uint32_t i = 1; i < uint32_t(p.slots.size()); ++i)
    {
        if (generation[i] < 0 || !(p.slots[i].flags & Registry::kSpaceState)) continue;
        const size_t space = size_t(stagedSpace[i]);
        if (stateOf[space] >= 0)
            return fail("two space-state entities of space " + std::to_string(space) + " (entity indices " +
                        std::to_string(stateOf[space]) + " and " + std::to_string(i) + ")");
        stateOf[space] = i;
    }
    // The targets of the transitions and entrances (S21 step 5): spaces of the setup
    if (staged[PendingTransition::id])
    {
        const auto& st = static_cast<StagedOf<PendingTransition>&>(*staged[PendingTransition::id]);
        for (size_t k = 0; k < st.values.size(); ++k)
            if (generation[st.indices[k]] >= 0 && st.values[k].target >= w.spaceCount())
                return fail("entity index " + std::to_string(st.indices[k]) +
                            ": a PendingTransition to the unknown space " + std::to_string(st.values[k].target));
    }
    if (staged[SpaceLink::id])
    {
        const auto& st = static_cast<StagedOf<SpaceLink>&>(*staged[SpaceLink::id]);
        for (size_t k = 0; k < st.values.size(); ++k)
            if (generation[st.indices[k]] >= 0 && st.values[k].target >= w.spaceCount())
                return fail("entity index " + std::to_string(st.indices[k]) + ": a SpaceLink to the unknown space " +
                            std::to_string(st.values[k].target));
    }
    if (staged[Parent::id])
    {
        const auto& sp = static_cast<StagedOf<Parent>&>(*staged[Parent::id]);
        for (size_t k = 0; k < sp.values.size(); ++k)
        {
            const uint32_t child = sp.indices[k], parent = sp.values[k].entity.index;
            if (generation[child] < 0) continue;
            if (stagedSpace[child] != stagedSpace[parent])
                return fail("entity index " + std::to_string(child) + " is in space " +
                            std::to_string(stagedSpace[child]) + ", its parent " + std::to_string(parent) +
                            " in space " + std::to_string(stagedSpace[parent]));
        }
    }
    return true;
}

bool WorldLoader::buildStateDefaults(std::string& message)
{
    bool anyGlobal = false, anySpace = false;
    for (size_t id = 0; id < kMaxComponents; ++id)
    {
        anyGlobal = anyGlobal || reg.isGlobal(ComponentId(id));
        anySpace  = anySpace || reg.isSpaceState(ComponentId(id));
    }
    // The saved state entity of each target (-1: none; the commit creates it with every component)
    std::vector<int64_t> target(1 + w.spaceCount(), -1);
    for (uint32_t i = 1; i < uint32_t(p.slots.size()); ++i)
    {
        if (generation[i] < 0) continue;
        if (p.slots[i].flags & Registry::kWorldState) target[0] = i;
        if (p.slots[i].flags & Registry::kSpaceState) target[1 + size_t(stagedSpace[i])] = i;
    }
    stateDefaults.clear();
    stateDefaults.resize(target.size());
    for (size_t t = 0; t < target.size(); ++t)
    {
        if ((t == 0 && !anyGlobal) || (t > 0 && !anySpace)) continue;             // restore returns before using them
        if (t > 0 && stagedStore.unloadedSpaces.count(SpaceId(t - 1))) continue;  // S25: no state entity
        stateDefaults[t].resize(kMaxComponents);
        for (size_t id = 1; id < kMaxComponents; ++id)
        {
            const bool state = t == 0 ? reg.isGlobal(ComponentId(id)) : reg.isSpaceState(ComponentId(id));
            if (!state) continue;
            // An existing state entity needs only the components it lacks
            const auto& s = seen[id];
            if (target[t] >= 0 && !s.empty() && s[size_t(target[t])]) continue;
            try
            {
                stateDefaults[t][id] = reg.poolById(ComponentId(id))->stageDefault();
            }
            catch (const std::exception& x)
            {
                message =
                    std::string("the default of ") + reg.componentInfo(ComponentId(id)).name + " threw: " + x.what();
                return false;
            }
        }
    }
    return true;
}

void WorldLoader::commit()
{
    // The old entities leave (records as for a destroy: Transform first, then the components in ID order); no hooks
    for (uint32_t i = 1; i < reg.slotCount(); ++i)
    {
        const Entity e = reg.aliveAt(i);
        if (!e.valid()) continue;
        const ComponentMask m = reg.entityMask(e);
        auto prepared         = w.log.prepare(size_t(m.count()));
        m.forEachSet([&](ComponentId id) { prepared.append(e, id, false); });
    }
    reg.clearForLoad();

    // The members that are not saved are reset (rebuilt below)
    w.commands.clear();
    w.pendingReserved.clear();
    w.children.clear();
    w.changed.clear();
    w.hierarchyOrder.clear();
    w.hierarchyDirty = true;
    w.transitionsRequestedInStep.clear();
    w.pendingChildTeleports.clear();
    w.persistentIndex.clear();
    w.pendingPersistent.clear();
    w.retired.clear();
    w.destroyQueue.clear();
    w.stepChanged.clear();
    w.tickPlayerCells.clear();
    w.worldState = Entity{};
    w.spaceStates.clear();

    std::vector<Registry::SlotRecord> table(p.slots.size());
    for (size_t i = 0; i < p.slots.size(); ++i)
        table[i] = Registry::SlotRecord{p.slots[i].generation, SlotState(p.slots[i].state), p.slots[i].flags};
    reg.restoreSlots(table, p.freeList, transforms);
    for (size_t id = 1; id < kMaxComponents; ++id)
        if (staged[id]) reg.commitStage(ComponentId(id), *staged[id], generation);

    // The loaded entities arrive (records as for a create and the adds)
    for (uint32_t i = 1; i < reg.slotCount(); ++i)
    {
        const Entity e = reg.aliveAt(i);
        if (!e.valid()) continue;
        const ComponentMask m = reg.entityMask(e);
        auto prepared         = w.log.prepare(size_t(m.count()));
        m.forEachSet([&](ComponentId id) { prepared.append(e, id, true); });
    }

    const auto& queues = w.events.all();
    for (size_t id = 0; id < queues.size(); ++id)
        if (queues[id]) queues[id]->restore(id < stagedEvents.size() ? stagedEvents[id].get() : nullptr);
    w.actions.clear();
    // As in the live world: a queued action stays also if its player is gone (deliverActions emits it with the stale
    // handle), so a loaded world delivers the same events
    for (const ParsedSave::Action& a : p.actions)
        w.actions.push_back(World::QueuedAction{a.peer, a.sequence, PlayerAction{a.player, a.action, a.aim}});
    w.actionSequence = p.actionSequence;
    w.rng.setState(Rng::State{p.rngState, p.rngIncrement});
    w.persistentCounter = p.persistentCounter;
    w.steps             = p.steps;
    // The same step rate and a time that is exactly steps * dt: time() stays steps * dt (a loaded world continues with
    // the same time values bit for bit); otherwise the saved time is the base
    if (p.stepsPerSecond == w.config.stepsPerSecond && p.time == double(p.steps) * w.stepDt)
    {
        w.stepBase = 0;
        w.timeBase = 0;
    }
    else
    {
        w.stepBase = p.steps;
        w.timeBase = p.time;
    }

    // Derived state
    const bool hierarchyOk = w.rebuildHierarchyState();
    SAIGA_ASSERT(hierarchyOk, "load: the hierarchy was checked before the commit");
    if (reg.registered(Persistent::id))
        reg.view<const Persistent>().each([&](Entity e, const Persistent& x)
                                          { w.persistentIndex.emplace(x.persistentId.value, e); });
    // S28a (P7, P12): the colliders and bodies of the replaced world go before the terrain state changes (the bodies
    // are recreated from the loaded components in the first phase 5, the colliders by the residency or the collision
    // sets)
    w.physicsPtr->resetColliders();
    w.physicsPtr->dropAllBodies();
    // S25: the stored groups and unloaded spaces (before the state entities: an unloaded space gets none)
    w.store->replace(std::move(stagedStore));
    restoreStateEntities();
    reg.markAllTransformsChanged();
    rebuildSpatialGrid(w);
    // S23a: the generation state before the terrain (the loaded deltas lie on the loaded pins' base)
    commitGeneration();
    commitTerrain();
    commitPieces();
    // S25: a blob load into a world with a save directory: every chunk with state is written by the next commit
    if (!directory && w.store->trackingDirty())
    {
        const TerrainEditStore& st = w.terrainEdits();
        for (size_t i = 0; i < st.spaceCount(); ++i)
            for (const auto& kv : st.chunks(SpaceId(i))) w.store->markDirty(kv.first);
        for (const auto& kv : w.chunkRecords->records()) w.store->markDirty(kv.first);
        for (const ChunkId& c : w.chunkRecords->stamped()) w.store->markDirty(c);
        for (const auto& kv : w.storedBaseStore->all()) w.store->markDirty(kv.first);
        for (const auto& kv : w.pieceStore->chunks()) w.store->markDirty(kv.first);
    }
    w.afterStoreLoad(directory != nullptr);
}

bool WorldLoader::stageTerrain(const std::vector<uint8_t>& data)
{
    std::vector<SpaceTemplate> templates;
    for (size_t i = 0; i < w.spaceCount(); ++i) templates.push_back(w.spaceTemplate(SpaceId(i)));
    stagedTerrain = std::make_unique<TerrainEditStore>(templates, w.terrainEdits().changeCounter());
    TerrainSection t;
    if (directory && directory->terrain)
        t = std::move(*directory->terrain);  // S25: assembled from the records (checked by the record decoder)
    else
    {
        if (!p.terrain) return true;
        std::string e;
        if (!parseTerrainSection(data.data() + p.terrain->begin, p.terrain->end - p.terrain->begin, p.terrain->version,
                                 t, e))
            return fail("TERR: " + e);
    }
    TerrainEditStore& st = *stagedTerrain;
    for (const TerrainSection::Space& sp : t.spaces)
    {
        const std::string where = "TERR: space " + std::to_string(sp.space);
        if (sp.space >= w.spaceCount()) return fail(where + ": not a space of this world");
        const SpaceTemplate& tpl = w.spaceTemplate(sp.space);
        if (tpl.kind != SpaceKind::OpenWorld) return fail(where + " ('" + tpl.name + "'): not an open-world space");
        // A changed spacing would need a migration (not offered)
        if (sp.spacing != tpl.baseSpacing || sp.N != 256 / tpl.baseSpacing + 1)
            return fail(where + " ('" + tpl.name + "'): saved with base spacing " + std::to_string(sp.spacing) +
                        ", the world has " + std::to_string(tpl.baseSpacing));
        const int64_t S = st.chunkSamples(sp.space), N = S + 1;
        std::map<std::pair<int32_t, int32_t>, const TerrainSection::Chunk*> byChunk;
        for (const TerrainSection::Chunk& c : sp.chunks)
        {
            if (c.x < 0 || c.z < 0 || c.x >= tpl.sizeChunks || c.z >= tpl.sizeChunks)
                return fail(where + ": chunk (" + std::to_string(c.x) + ", " + std::to_string(c.z) +
                            ") outside the space");
            byChunk[{c.x, c.z}] = &c;
        }
        // The border rule (a save is one complete state): a shared sample has one value in every chunk that contains
        // it; a chunk without deltas counts as all zero
        std::vector<ChunkId> owners;
        for (const TerrainSection::Chunk& c : sp.chunks)
        {
            if (!c.hasDeltas) continue;
            for (int64_t b = 0; b < 4 * N; ++b)
            {
                const int64_t side = b / N, t2 = b % N;
                const int64_t li = side == 0 ? t2 : (side == 1 ? t2 : (side == 2 ? 0 : S));
                const int64_t lk = side == 0 ? 0 : (side == 1 ? S : t2);
                const int32_t v  = c.deltas[size_t(lk * N + li)];
                const int64_t gi = int64_t(c.x) * S + li, gk = int64_t(c.z) * S + lk;
                st.chunksOfSample(sp.space, gi, gk, owners);
                for (const ChunkId& o : owners)
                {
                    if (o.x == c.x && o.z == c.z) continue;
                    auto it = byChunk.find({o.x, o.z});
                    const int32_t other =
                        (it == byChunk.end() || !it->second->hasDeltas)
                            ? 0
                            : it->second->deltas[size_t((gk - int64_t(o.z) * S) * N + (gi - int64_t(o.x) * S))];
                    if (other != v)
                        return fail(where + ": the border sample (" + std::to_string(gi) + ", " + std::to_string(gk) +
                                    ") differs between chunk (" + std::to_string(c.x) + ", " + std::to_string(c.z) +
                                    ") and chunk (" + std::to_string(o.x) + ", " + std::to_string(o.z) + ")");
                }
            }
        }
        // Staged: only blocks with a non-zero delta (shared samples are written once: the second write is equal)
        for (const TerrainSection::Chunk& c : sp.chunks)
        {
            if (!c.hasDeltas) continue;
            for (int64_t k = 0; k < N; ++k)
                for (int64_t i = 0; i < N; ++i)
                {
                    const int32_t v  = c.deltas[size_t(k * N + i)];
                    const int64_t gi = int64_t(c.x) * S + i, gk = int64_t(c.z) * S + k;
                    st.reserveFor(sp.space, gi, gk, v);
                    st.writeDelta(sp.space, gi, gk, v);
                }
        }
        for (const TerrainSection::Chunk& c : sp.chunks)
        {
            ChunkId id;
            id.space = sp.space;
            id.x     = c.x;
            id.z     = c.z;
            st.setSequence(id, c.sequence);
        }
    }
    return true;
}

bool WorldLoader::stageStore(const std::vector<uint8_t>& data)
{
    stagedStore = StoreStage();
    if (directory)
        stagedStore = std::move(directory->store);
    else if (p.storedGroups)
    {
        StoredGroupsSection s;
        std::string e;
        if (!parseStoredGroups(data.data() + p.storedGroups->begin, p.storedGroups->end - p.storedGroups->begin,
                               p.storedGroups->version, p.schema, s, e))
            return fail(e);
        stagedStore.tables.push_back(std::make_shared<const SchemaTable>(p.schema));
        for (SchemaTable& t : s.extraTables)
        {
            t.buildIndex();
            stagedStore.tables.push_back(std::make_shared<const SchemaTable>(std::move(t)));
        }
        // PersistentIds unique across COMP and every group (a group's IDs without decoding it)
        std::unordered_set<uint64_t> ids;
        if (staged[Persistent::id])
        {
            const auto& sp = static_cast<StagedOf<Persistent>&>(*staged[Persistent::id]);
            for (size_t i = 0; i < sp.values.size(); ++i)
                if (generation[sp.indices[i]] >= 0) ids.insert(sp.values[i].persistentId.value);
        }
        auto stage = [&](const StoredGroupsSection::Group& g, std::vector<StoredGroup>& out, const std::string& where)
        {
            GroupForm f;
            std::string ge;
            if (!parseGroupForm(g.bytes.data(), g.bytes.size(), stagedStore.tables[g.table]->types.size(), f, ge))
                return fail("EGRP: " + where + ": " + ge);
            for (uint64_t id : f.persistentIds)
            {
                if (!ids.insert(id).second)
                    return fail("EGRP: " + where + ": the PersistentId " + std::to_string(id) + " is used twice");
                if (id > p.persistentCounter)
                    return fail("EGRP: " + where + ": the PersistentId " + std::to_string(id) +
                                " is above the saved counter");
            }
            StoredGroup sg;
            sg.schema = g.table;
            sg.bytes  = std::make_shared<const std::vector<uint8_t>>(g.bytes);
            sg.hash   = fnv1a64Bytes(g.bytes.data(), g.bytes.size());
            out.push_back(std::move(sg));
            return true;
        };
        for (const StoredGroupsSection::Chunk& c : s.chunks)
        {
            const std::string where = "chunk (" + std::to_string(c.chunk.space) + ", " + std::to_string(c.chunk.x) +
                                      ", " + std::to_string(c.chunk.z) + ")";
            if (c.chunk.space >= w.spaceCount()) return fail("EGRP: " + where + ": not a space of this world");
            const int32_t n = w.spaceTemplate(c.chunk.space).sizeChunks;
            if (c.chunk.x < 0 || c.chunk.z < 0 || c.chunk.x >= n || c.chunk.z >= n)
                return fail("EGRP: " + where + ": outside the space");
            std::vector<StoredGroup>& list = stagedStore.groups[c.chunk];
            for (const auto& g : c.groups)
                if (!stage(g, list, where)) return false;
        }
        for (const StoredGroupsSection::Space& sp : s.spaces)
        {
            const std::string where = "unloaded space " + std::to_string(sp.space);
            if (sp.space >= w.spaceCount()) return fail("EGRP: " + where + ": not a space of this world");
            stagedStore.unloadedSpaces.insert(sp.space);
            if (sp.hasGroup && !stage(sp.group, stagedStore.groups[spaceRecordKey(sp.space)], where)) return false;
        }
    }
    // Stored groups and unloaded spaces come back only through the entity unloading of a streaming host world: in
    // any other world they would stay stored for good, so such a save is refused
    if (!w.unloading->attached())
    {
        bool stored = !stagedStore.unloadedSpaces.empty();
        for (const auto& kv : stagedStore.groups) stored = stored || !kv.second.empty();
        // A directory's disk-only groups are listed in its index entries (their bytes are read lazily)
        for (const auto& kv : stagedStore.indexEntries) stored = stored || !kv.second.groups.empty();
        if (stored)
            return fail(
                "the save has unloaded entities or spaces: it loads only into a streaming host world "
                "(WorldConfig::streaming)");
    }
    // An unloaded space has no space-state entity in ENTS
    for (uint32_t i = 1; i < uint32_t(p.slots.size()); ++i)
        if (generation[i] >= 0 && (p.slots[i].flags & Registry::kSpaceState) &&
            stagedStore.unloadedSpaces.count(SpaceId(stagedSpace[i])))
            return fail("the unloaded space " + std::to_string(stagedSpace[i]) + " has a space-state entity");
    return true;
}

void WorldLoader::commitTerrain()
{
    TerrainEditStore& st = w.terrainEditsForUpdate();
    // The chunks with deltas before and after (the visual path re-patches them to the loaded state)
    std::set<ChunkId> changed;
    for (size_t i = 0; i < st.spaceCount(); ++i)
    {
        for (const auto& [c, e] : st.chunks(SpaceId(i)))
            if (e.nonZeroSamples > 0) changed.insert(c);
        for (const auto& [c, e] : stagedTerrain->chunks(SpaceId(i)))
            if (e.nonZeroSamples > 0) changed.insert(c);
    }
    st.replaceState(std::move(*stagedTerrain));
    stagedTerrain.reset();
    w.terrainChanges.clear();
    w.repl->clearHostStates();
    for (const ChunkId& c : changed)
    {
        const int64_t S = st.chunkSamples(c.space);
        SampleRect box;
        box.i0 = int64_t(c.x) * S;
        box.k0 = int64_t(c.z) * S;
        box.i1 = box.i0 + S;
        box.k1 = box.k0 + S;
        w.onTerrainChanged(c.space, box, true);
    }
}

bool WorldLoader::stageGeneration()
{
    const GenerationPipeline& pipe = *w.pipeline;
    const GenerationPlans& cur     = pipe.plans();
    stagedPlans.reset();
    stagedRecords.clear();
    stagedStamped.clear();
    auto generatorOf = [&](const SpaceTemplate& t) { return cur.generators->find(t.generator)->generator; };
    if (!p.generation)
    {
        if (p.chunkRecords) return fail("CREC without GENR");
        // A save from before S23 (or of a flat / hook world): heights equal the hooks the templates had
        for (const SpaceTemplate& t : cur.templates)
            if (!generatorOf(t)->legacyTerrain())
                return fail("save from before S23: template '" + t.name + "' now uses generator '" +
                            generatorOf(t)->name() + "'");
        return true;
    }
    const GenerationSection& gs = *p.generation;
    if (gs.seed != w.setupSeed)
        return fail("save seed " + std::to_string(gs.seed) + ", setup seed " + std::to_string(w.setupSeed) +
                    ": the seed is part of the setup");
    if (gs.templateGenerators.size() > cur.templates.size())
        return fail("the save has " + std::to_string(gs.templateGenerators.size()) + " space templates, the setup " +
                    std::to_string(cur.templates.size()) + " (space templates are append-only)");
    for (size_t i = 0; i < gs.templateGenerators.size(); ++i)
        if (gs.templateGenerators[i] != generatorOf(cur.templates[i])->name())
            return fail("space template '" + cur.templates[i].name + "' used generator '" + gs.templateGenerators[i] +
                        "', now '" + generatorOf(cur.templates[i])->name() + "'");
    GenerationPins pins;
    std::map<std::string, uint16_t> savedPins;
    for (const GenerationSection::Generator& g : gs.generators)
    {
        const GeneratorList::Entry* e = cur.generators->findByName(g.name);
        if (!e) return fail("the save's generator '" + g.name + "' is not registered");
        const uint16_t version = e->generator->version();
        if (g.pinned > version || g.current > version)
            return fail("save from a newer generator " + g.name + " v" + std::to_string(std::max(g.pinned, g.current)) +
                        " (this build has v" + std::to_string(version) + ")");
        if (g.pinned == 0 || g.current < g.pinned)
            return fail("generator " + g.name + ": the saved versions are invalid");
        if (g.slots.size() > e->slots.size())
            return fail("generator " + g.name + ": the save has " + std::to_string(g.slots.size()) +
                        " slots, this build " + std::to_string(e->slots.size()) + " (slots are append-only)");
        for (size_t k = 0; k < g.slots.size(); ++k)
            if (g.slots[k].name != e->slots[k].name || g.slots[k].flags != e->slots[k].flags)
                return fail("generator " + g.name + ": slot " + std::to_string(k) + " is '" + g.slots[k].name +
                            "' in the save and '" + e->slots[k].name + "' in this build (slots are append-only)");
        pins.pinned[g.name] = g.pinned;
        savedPins[g.name]   = g.pinned;
    }
    // The plans of the saved pins (phase A and B before the commit)
    GenerationPlans plans = GenerationPipeline::build(w.generationSetup, pins, pipe.cache());
    if (!plans.ok()) return fail("the plans of the save's generator versions: " + plans.error);
    const std::string entities = GenerationPipeline::validateEntities(w, plans);
    if (!entities.empty()) return fail(entities);
    std::string versions;
    for (const auto& [name, v] : savedPins)
        versions += (versions.empty() ? "" : ", ") + name + " v" + std::to_string(v);
    if (gs.spaceCount > plans.spaces.size())
        return fail("the save has " + std::to_string(gs.spaceCount) + " spaces, its generator versions (" + versions +
                    ") produce " + std::to_string(plans.spaces.size()));
    std::vector<CombinedPlanEntry> prefix;
    for (size_t i = 0; i < gs.spaceCount; ++i)
        prefix.push_back(
            {plans.spaces[i]->instance.templateIndex, plans.spaces[i]->generatorName, plans.spaces[i]->planHash});
    if (combinedPlanHash(prefix) != gs.combinedHash)
        return fail("the generator versions of the save (" + versions +
                    ") produce another plan than the saved one: a released version changed");
    // No run-time rebuild of the space table: the saved pins must give the world's current list
    bool sameTable = plans.spaces.size() == cur.spaces.size();
    for (size_t i = 0; sameTable && i < cur.spaces.size(); ++i)
        sameTable = plans.spaces[i]->instance.templateIndex == cur.spaces[i]->instance.templateIndex;
    if (!sameTable)
        return fail("the save's generator versions (" + versions + ") produce another space list than this build's (" +
                    std::to_string(plans.spaces.size()) + " vs " + std::to_string(cur.spaces.size()) + " spaces)");
    // The records: spaces with slots or sites, chunks inside their space, versions between the pin and the newest
    if (p.chunkRecords)
        for (const ChunkRecordSection::Space& sp : p.chunkRecords->spaces)
        {
            if (sp.space >= plans.spaces.size())
                return fail("CREC: space " + std::to_string(sp.space) + " is not a space of this world");
            const SpaceGeneration& g = *plans.spaces[sp.space];
            if (g.plan->sites.empty() && cur.generators->find(g.generatorId)->slots.empty())
                return fail("CREC: space " + std::to_string(sp.space) + " ('" + g.settings.name +
                            "') has records, but its generator has no slots and its plan no sites");
            const uint16_t newest = g.generator->version();
            for (const ChunkRecordSection::Record& r : sp.records)
            {
                const std::string where = "CREC: space " + std::to_string(sp.space) + " chunk (" + std::to_string(r.x) +
                                          ", " + std::to_string(r.z) + ")";
                if (r.x < 0 || r.z < 0 || r.x >= g.settings.sizeChunks || r.z >= g.settings.sizeChunks)
                    return fail(where + ": outside the space");
                if (r.placementVersion < g.pinned || r.placementVersion > newest)
                    return fail(where + ": the placement version " + std::to_string(r.placementVersion) +
                                " is not in v" + std::to_string(g.pinned) + "..v" + std::to_string(newest));
                // S23b: the tombstones (sorted and unique, only in a space whose generator has slots, each slot and
                // counter in range)
                if (!r.tombstones.empty())
                {
                    if (!sortedUniqueKeys(r.tombstones))
                        return fail(where + ": the tombstones are not sorted and unique");
                    const uint32_t slots = uint32_t(cur.generators->find(g.generatorId)->slots.size());
                    if (slots == 0) return fail(where + ": tombstones in a space whose generator has no slots");
                    for (const InstanceKey& k : r.tombstones)
                    {
                        if (k.generatorSlot >= slots)
                            return fail(where + ": a tombstone of slot " + std::to_string(k.generatorSlot) +
                                        " (the generator has " + std::to_string(slots) + ")");
                        if (k.counter >= g.generator->candidatesPerChunk(k.generatorSlot))
                            return fail(where + ": a tombstone counter " + std::to_string(k.counter) + " of slot " +
                                        std::to_string(k.generatorSlot) + " is out of range");
                    }
                }
                ChunkId c;
                c.space                           = sp.space;
                c.x                               = r.x;
                c.z                               = r.z;
                stagedRecords[c].placementVersion = r.placementVersion;
                stagedRecords[c].tombstones       = r.tombstones;
                if (r.stamped) stagedStamped.insert(c);
            }
        }
    if (plans.combinedHash != cur.combinedHash || plans.pinned != cur.pinned) stagedPlans = std::move(plans);
    return true;
}

bool WorldLoader::stageStoredBases(const std::vector<uint8_t>& data)
{
    stagedBases.clear();
    const GenerationPlans& plans = stagedPlans ? *stagedPlans : w.pipeline->plans();
    const std::string retirement = GenerationPipeline::checkRetirement(plans);
    if (!retirement.empty()) return fail(retirement);
    // The frames by chunk (BASE of a blob, RBAS of a directory's records)
    std::map<ChunkId, std::vector<uint8_t>> frames;
    if (p.storedBases)
    {
        StoredBaseSection section;
        std::string e;
        if (!parseStoredBaseSection(data.data() + p.storedBases->begin, p.storedBases->end - p.storedBases->begin,
                                    p.storedBases->version, section, e))
            return fail(e);
        for (StoredBaseSection::Space& sp : section.spaces)
            for (StoredBaseSection::Chunk& c : sp.chunks)
            {
                ChunkId id;
                id.space   = sp.space;
                id.x       = c.x;
                id.z       = c.z;
                frames[id] = std::move(c.frame);
            }
    }
    if (directory)
        for (auto& kv : directory->storedBases) frames[kv.first] = std::move(kv.second);
    for (auto& [c, frame] : frames)
    {
        const std::string where =
            "BASE: chunk (" + std::to_string(c.space) + ", " + std::to_string(c.x) + ", " + std::to_string(c.z) + ")";
        auto rec = stagedRecords.find(c);
        if (c.space >= plans.spaces.size() || rec == stagedRecords.end())
            return fail(where + ": a stored base without a chunk record");
        const SpaceGeneration& g = *plans.spaces[c.space];
        const uint16_t version   = rec->second.placementVersion;
        if (!g.retirement.retired(version))
            return fail(where + ": a stored base of placement version " + std::to_string(version) +
                        ", which is not retired (storeBelow " + std::to_string(g.retirement.storeBelow) + ")");
        ChunkPlacement placement;
        std::string e;
        if (!decompressStoredBase(frame.data(), frame.size(), c, placement, e)) return fail(where + ": " + e);
        if (placement.placementVersion != version)
            return fail(where + ": the stored base has placement version " +
                        std::to_string(placement.placementVersion) + ", its record " + std::to_string(version));
        if (placement.pinnedVersion != g.pinned)
            return fail(where + ": the stored base has pinned version " + std::to_string(placement.pinnedVersion) +
                        ", the space " + std::to_string(g.pinned));
        if (placement.hashes.stamps != hashStamps(computeStampList(g, c)) ||
            placement.hashes.statics != hashStatics(computeStaticList(g, c)))
            return fail(where + ": the stored base's stamp or static hashes differ from the plan's");
        // Each instance's slot and counter in the generator's range (S27 review: an index into the slot table later)
        {
            const uint32_t slots = uint32_t(plans.generators->find(g.generatorId)->slots.size());
            for (const TierOneInstance& t : placement.instances)
                if (t.key.generatorSlot >= slots ||
                    t.key.counter >= g.generator->candidatesPerChunk(t.key.generatorSlot))
                    return fail(where + ": an instance of slot " + std::to_string(t.key.generatorSlot) + ", counter " +
                                std::to_string(t.key.counter) + " beyond the generator's slots or counters");
        }
        StoredBase b;
        b.version      = version;
        b.frame        = std::make_shared<const std::vector<uint8_t>>(std::move(frame));
        stagedBases[c] = std::move(b);
    }
    // A record this build can no longer generate needs its stored base
    for (const auto& [c, r] : stagedRecords)
    {
        if (c.space >= plans.spaces.size()) continue;
        const SpaceGeneration& g = *plans.spaces[c.space];
        if (!g.retirement.callable(r.placementVersion) && !stagedBases.count(c))
            return fail("chunk (" + std::to_string(c.space) + ", " + std::to_string(c.x) + ", " + std::to_string(c.z) +
                        ") needs placement version " + std::to_string(r.placementVersion) + " of generator '" +
                        g.generatorName +
                        "', which this build no longer generates: open the world once with a build that stores it");
    }
    return true;
}

bool WorldLoader::stagePieces(const std::vector<uint8_t>& data)
{
    stagedPieces.clear();
    const GenerationPlans& plans = stagedPlans ? *stagedPlans : w.pipeline->plans();
    auto stageChunk =
        [&](const ChunkId& c, const PieceTypeTable& types, const SchemaTable& schema, DecodedChunkPieces&& decoded)
    {
        const std::string where =
            "space " + std::to_string(c.space) + " chunk (" + std::to_string(c.x) + ", " + std::to_string(c.z) + ")";
        // S30a (Q1): until S30b a client never learns of piece modifications
        if (w.transport()) return fail("pieces over the network come with S30b");
        if (c.space >= plans.spaces.size()) return fail("pieces: " + where + ": not a space of this world");
        const SpaceGeneration& g = *plans.spaces[c.space];
        if (!g.openWorld) return fail("pieces: " + where + ": not an open-world space");
        if (c.x < 0 || c.z < 0 || c.x >= g.settings.sizeChunks || c.z >= g.settings.sizeChunks)
            return fail("pieces: " + where + ": outside the space");
        // Every piece modification bumped the chunk's sequence (Q3)
        if (stagedTerrain->sequence(c) == 0) return fail("pieces: " + where + ": no TERR sequence");
        ChunkPieces out;
        std::string e;
        if (!importChunkPieces(w, c, types, schema, current, w.migrationList, computeStampedPieceList(g, c),
                               std::move(decoded), out, e))
            return fail("pieces: " + e);
        if (!out.empty()) stagedPieces[c] = std::move(out);
        return true;
    };
    if (p.pieces)
    {
        PieceSection section;
        std::string e;
        if (!parsePieceSection(data.data() + p.pieces->begin, p.pieces->end - p.pieces->begin, p.pieces->version,
                               section, e))
            return fail(e);
        for (PieceSection::Chunk& c : section.chunks)
            if (!stageChunk(c.chunk, section.types, p.schema, std::move(c.pieces))) return false;
    }
    if (directory)
        for (auto& [c, rec] : directory->pieces)
            if (!stageChunk(c, rec.types, rec.schema ? *rec.schema : p.schema, std::move(rec.pieces))) return false;
    return true;
}

void WorldLoader::commitPieces()
{
    std::set<ChunkId> changed;
    for (const auto& kv : w.pieceStore->chunks()) changed.insert(kv.first);
    for (const auto& kv : stagedPieces) changed.insert(kv.first);
    w.pieceStore->clear();
    for (auto& [c, pieces] : stagedPieces) w.pieceStore->set(c, std::move(pieces));
    stagedPieces.clear();
    w.pieceStore->clearReservations();
    // The sets of the replaced state (stamped pieces of other plans included) are built again by the next pass
    w.pieceRenderSys->dropAll();
    w.installingPieces = true;
    for (const ChunkId& c : changed) w.onPiecesChanged(c, PieceChange::Replaced, Vec3::Zero());
    w.installingPieces = false;
}

void WorldLoader::rebuildStreaming()
{
    if (!w.config.streaming)
    {
        for (uint32_t i = 1; i < reg.slotCount(); ++i)
        {
            const Entity e = reg.aliveAt(i);
            if (e.valid()) reg.setFlags(e, uint8_t(reg.flags(e) | Registry::kSimulated));
        }
        return;
    }
    const auto start = std::chrono::steady_clock::now();
    w.residencyPtr->dropAll();
    w.simulation->invalidate();
    // Derived data: a timeout still commits the load (the rest arrives asynchronously, movers hold)
    if (!w.residencyPtr->complete(120))
    {
        std::string missing;
        int n = 0;
        for (const ChunkStatus& s : w.residencyPtr->chunkStatuses())
            if (s.distance <= w.spaceTemplate(s.chunk.space).requiredDistance() && s.ready != s.wanted && n++ < 8)
                missing += " (" + std::to_string(s.chunk.space) + ", " + std::to_string(s.chunk.x) + ", " +
                           std::to_string(s.chunk.z) + ")";
        SAIGA_LOG("streaming", "load: the residency of the required chunks did not complete:%s", missing.c_str());
    }
    w.simulation->stepStart();
    w.residencyPtr->statsForUpdate().lastLoadRebuildMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

void WorldLoader::commitGeneration()
{
    if (stagedPlans)
    {
        // The plans, the terrain sources, the content sets and the residency (S26: shared with a client's adoption)
        w.replaceGeneration(std::move(*stagedPlans));
        stagedPlans.reset();
    }
    // S23b: every chunk with a record before or after the load goes through onRecordChanged (the render sets follow)
    std::set<ChunkId> changed;
    for (const auto& kv : w.chunkRecords->records()) changed.insert(kv.first);
    for (const auto& kv : stagedRecords) changed.insert(kv.first);
    // S27d: the stored bases before the records' listeners (they read the placements)
    for (const auto& kv : w.storedBaseStore->all()) changed.insert(kv.first);
    for (const auto& kv : stagedBases) changed.insert(kv.first);
    w.storedBaseStore->replace(std::move(stagedBases));
    w.chunkRecords->replace(std::move(stagedRecords), std::move(stagedStamped));
    for (const ChunkId& c : changed) w.onRecordChanged(c);
}

void WorldLoader::restoreStateEntities()
{
    // The loaded state entities; a space-state entity by its Transform::space (not by slot order: spaces added to a
    // setup get their entities at free slots)
    std::vector<Entity> bySpace(w.spaceCount());
    for (uint32_t i = 1; i < reg.slotCount(); ++i)
    {
        const Entity e = reg.aliveAt(i);
        if (!e.valid()) continue;
        if (reg.flags(e) & Registry::kWorldState) w.worldState = e;
        if (reg.flags(e) & Registry::kSpaceState) bySpace[reg.read<Transform>(e).space()] = e;
    }
    // Components registered as world or space state since the save get their state entity (the first free slot, in
    // SpaceId order) and their defaults (staged before the commit); a state entity without any registered state
    // component is freed
    auto restore = [&](Entity& e, uint8_t flag, SpaceId space, bool (Registry::*is)(ComponentId) const,
                       World::StateDefaults& defaults)
    {
        bool any = false;
        for (size_t id = 0; id < kMaxComponents; ++id) any = any || (reg.*is)(ComponentId(id));
        if (!any)
        {
            if (e.valid())
            {
                const ComponentMask m = reg.entityMask(e);
                auto prepared         = w.log.prepare(kMaxComponents);
                reg.destroy(e);
                for (size_t id = 0; id < kMaxComponents; ++id)
                    if (m.test(ComponentId(id))) prepared.append(e, ComponentId(id), false);
                e = Entity{};
            }
            return;
        }
        if (!e.valid())
        {
            e = w.makeStateEntity(flag, space, &defaults);
            return;
        }
        for (size_t id = 0; id < kMaxComponents; ++id)
        {
            if (!(reg.*is)(ComponentId(id)) || reg.hasId(e, ComponentId(id))) continue;
            w.addStateComponent(e, ComponentId(id), &defaults);
        }
    };
    restore(w.worldState, Registry::kWorldState, 0, &Registry::isGlobal, stateDefaults[0]);
    bool anySpace = false;
    for (size_t id = 0; id < kMaxComponents; ++id) anySpace = anySpace || reg.isSpaceState(ComponentId(id));
    for (size_t space = 0; space < bySpace.size(); ++space)
    {
        // S25: an unloaded space gets no state entity (its group is in the space record)
        if (w.store->spaceUnloaded(SpaceId(space))) continue;
        restore(bySpace[space], Registry::kSpaceState, SpaceId(space), &Registry::isSpaceState,
                stateDefaults[1 + space]);
    }
    w.spaceStates.clear();
    if (anySpace) w.spaceStates = bySpace;
}

void WorldLoader::startObjects(LoadResult& result)
{
    if (!reg.registered(Behaviour::id)) return;
    std::vector<Entity> objects;
    for (uint32_t i = 1; i < reg.slotCount(); ++i)
    {
        const Entity e = reg.aliveAt(i);
        if (e.valid() && reg.has<Behaviour>(e)) objects.push_back(e);
    }
    std::vector<Entity> failed;
    auto failure = [&](Entity e, const std::string& message)
    {
        const Behaviour* b            = reg.alive(e) ? reg.tryRead<Behaviour>(e) : nullptr;
        const ClassList::ClassInfo* c = b ? w.classes.find(b->classId) : nullptr;
        result.hookErrors.push_back(LoadResult::HookError{e, c ? c->name : "?", message});
        failed.push_back(e);
    };
    // A failed object is removed at once with its descendants, without hooks (their later hooks do not run); the
    // descendants are reported as removed
    auto removeFailed = [&](Entity e)
    {
        if (!reg.alive(e)) return;
        for (Entity x : w.collectDoomed(e))
            if (x != e) result.removed.push_back(x);
        w.abandonSpawn(e);
    };
    // Pass 1: every object exists before any hook runs (a hook may look at other objects)
    for (Entity e : objects)
    {
        Behaviour& b                  = reg.get<Behaviour>(e);
        const ClassList::ClassInfo* c = w.classes.find(b.classId);
        try
        {
            b.object        = c->factory();
            b.object->owner = &w;
            b.object->self  = e;
        }
        catch (const std::exception& x)
        {
            failure(e, std::string("the factory threw: ") + x.what());
        }
        catch (...)
        {
            failure(e, "the factory threw");
        }
    }
    for (Entity e : failed) removeFailed(e);
    // Pass 2: configure; pass 3: onLoad
    for (int phase = 1; phase <= 2; ++phase)
    {
        w.loadHookPhase = phase;
        for (Entity e : objects)
        {
            if (!reg.alive(e) || !reg.has<Behaviour>(e) || !reg.read<Behaviour>(e).object) continue;
            GameObject* o    = reg.get<Behaviour>(e).object.get();
            w.loadHookEntity = e;
            w.hookDepth++;
            bool threw = false;
            try
            {
                if (phase == 1)
                    o->configure();
                else
                    o->onLoad();
            }
            catch (const std::exception& x)
            {
                threw = true;
                failure(e, std::string(phase == 1 ? "configure" : "onLoad") + " threw: " + x.what());
            }
            catch (...)
            {
                threw = true;
                failure(e, std::string(phase == 1 ? "configure" : "onLoad") + " threw");
            }
            w.hookDepth--;
            if (threw)
            {
                w.loadHookPhase = 0;
                removeFailed(e);
                w.loadHookPhase = phase;
            }
        }
    }
    w.loadHookPhase  = 0;
    w.loadHookEntity = Entity{};
    w.releaseRetired();
}

LoadResult WorldLoader::run(const std::vector<uint8_t>& data, DirectoryLoad* dir)
{
    LoadResult result;
    directory = dir;
    // A client's state comes from the host (S16); refused in every build
    if (!w.isHost())
    {
        SAIGA_ASSERT(false, "load on a client (its state comes from the host)");
        result.error = "a client cannot load (its state comes from the host)";
        return result;
    }
    // Refused in every build (the running game object and the views of the step would be destroyed under them)
    if (w.inStep() || !w.commands.empty() || w.hookDepth != 0 || w.loadHookPhase != 0 || w.reg.iterating() ||
        w.loadInProgress)
    {
        result.error = "a load only between steps, not inside a game hook, a view or another load (its listeners)";
        return result;
    }
    // Held until the listeners of this load ran (a nested load would hand the observers its records first)
    struct LoadGuard
    {
        bool& flag;
        ~LoadGuard() { flag = false; }
    } guard{w.loadInProgress = true};
    if (!parseSave(data, p, error) || !checkSpaceTable() || !checkSlots())
    {
        result.error = error;
        return result;
    }
    if (directory)
    {
        // S25: the world-state form carries no store state (it comes from the records and the index)
        if (p.terrain || p.chunkRecords || p.storedGroups || p.storedBases || p.pieces)
        {
            result.error = "the world-state blob of a save directory contains TERR, CREC, BASE, PIEC or EGRP";
            return result;
        }
        if (directory->records) p.chunkRecords = std::move(directory->records);
    }
    current = SchemaTable::fromWorld(w);
    if (!stageComponents(data) || !stageEvents(data) || !mapClasses() || !dropEntities() || !checkHierarchy() ||
        !checkSpaces() || !checkPersistent(p.persistentCounter) || !checkFreedStateEntities() || !checkRenderMeshes() ||
        !stageTerrain(data) || !stageGeneration() || !stageStoredBases(data) || !stagePieces(data) || !stageStore(data))
    {
        result.error = error;
        return result;
    }
    // The defaults of the state components the commit will add are built before the world changes and moved in by the
    // commit (a throwing constructor rejects the load instead of leaving half a world)
    if (!buildStateDefaults(result.error)) return result;

    const uint64_t logBegin = w.log.appendedTotal();
    const uint64_t fromStep = w.steps;
    commit();
    result.committed = true;
    w.loads++;
    // S27d: the records at retired versions without a stored base are converted in the background from here
    w.baseConversion->start();
    // The extract's catch-up between steps sends the loaded poses (the structural log recreates the instances); marked
    // before the hooks and listeners, so a listener that renders (catchUp) sees the load
    w.extractor->markDirty();
    for (const std::string& e : droppedEvents)
        SAIGA_LOG("save", "load: dropped the pending events of the unregistered type %s", e.c_str());
    if (!unknownMeshes.empty())
    {
        std::string names;
        for (const std::string& n : unknownMeshes) names += (names.empty() ? "\"" : ", \"") + n + "\"";
        SAIGA_LOG("render",
                  "load: %zu entities name meshes that are not registered (%s): tracked, drawn once registered "
                  "(World::registerMesh, registerMeshAlias)",
                  unknownMeshEntities, names.c_str());
    }
    startObjects(result);
    rebuildStreaming();
    // Messages encoded from the replaced state are not sent (S15); the listeners' sends go out (a Resync, S16)
    w.discardOutboxAfterLoad();
    // A new replication epoch: the clients resync and receive every entity again (S16)
    w.repl->onHostLoad();

    result.hash = w.hash();
    LoadInfo info;
    info.loadCount = w.loads;
    info.logBegin  = logBegin;
    info.logEnd    = w.log.appendedTotal();
    info.fromStep  = fromStep;
    info.toStep    = w.steps;
    // The listeners' sends go out together when they ran (flushed by end() on the normal path, where an exception
    // propagates; the destructor never flushes, it only leaves the batch while unwinding)
    struct SendBatch
    {
        World& w;
        bool ended = false;
        explicit SendBatch(World& world) : w(world) { w.beginSendBatch(); }
        void end()
        {
            ended = true;
            w.endSendBatch();
        }
        ~SendBatch()
        {
            if (!ended) w.sendBatchDepth--;
        }
    } batch(w);
    // A copy: a listener may add or remove listeners
    auto listeners = w.loadListeners;
    for (auto& l : listeners)
    {
        // A listener removed by an earlier one (e.g. a world API rebound to another world) is not called
        bool registered = false;
        for (const auto& now : w.loadListeners) registered = registered || now.first == l.first;
        if (!registered) continue;
        // A throwing listener must not hide the committed load from the others (the world API's journal)
        try
        {
            l.second(info);
        }
        catch (const std::exception& x)
        {
            result.listenerErrors.push_back(x.what());
        }
        catch (...)
        {
            result.listenerErrors.push_back("a load listener threw");
        }
    }
    batch.end();
    return result;
}

bool StagingCore::checkRenderMeshes()
{
    if (!staged[RenderInstance::id]) return true;
    auto& s = static_cast<StagedOf<RenderInstance>&>(*staged[RenderInstance::id]);
    for (size_t i = 0; i < s.values.size(); ++i)
    {
        if (generation[s.indices[i]] < 0) continue;
        RenderInstance& r = s.values[i];
        if (!w.resolveRenderMesh(r.mesh, r.cachedMesh))
        {
            // Kept, as the add path and replication do: the save stays loadable
            r.cachedMesh = 0;
            unknownMeshes.insert(r.mesh);
            unknownMeshEntities++;
        }
    }
    return true;
}

LoadResult World::loadDirectoryState(const std::vector<uint8_t>& blob, DirectoryLoad& dir)
{
    WorldLoader loader(*this);
    return loader.run(blob, &dir);
}

LoadResult World::tryLoad(const std::vector<uint8_t>& data)
{
    // S25: a commit's completion must not land in a replaced store, and the record files must be consistent before the
    // new store is used; the queued reads are dropped (their chunks go with the residency)
    if (saveDir && isHost() && !inStep()) saveDir->beforeLoad();
    WorldLoader loader(*this);
    // The extract is marked dirty at the commit, before the load listeners (WorldLoader::run)
    return loader.run(data);
}

void World::load(const std::vector<uint8_t>& data)
{
    const LoadResult r = tryLoad(data);
    if (!r.committed) SAIGA_EXIT_ERROR("World::load: " + r.error);
    if (!r.listenerErrors.empty()) SAIGA_EXIT_ERROR("World::load: a load listener threw: " + r.listenerErrors[0]);
    if (!r.hookErrors.empty())
        SAIGA_EXIT_ERROR("World::load: the game object of entity " + std::to_string(r.hookErrors[0].entity.index) +
                         " (" + r.hookErrors[0].className + ") failed: " + r.hookErrors[0].message);
}

}  // namespace Engine
}  // namespace Saiga
