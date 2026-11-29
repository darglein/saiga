/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// Registry: entity slots, the built-in Transform storage and registration checks.

#include "saiga/engine/ecs/Registry.h"

#include "saiga/engine/core/Log.h"

#include <algorithm>

namespace Saiga
{
namespace Engine
{
Registry::Registry()
{
    // Slot 0 is never used: {0, 0} is never alive
    slots.push_back();
    transforms.push_back();
    hot.push_back(0);
    transformMarks.push_back().store(0, std::memory_order_relaxed);

    // Transform (ID 0) is built in: stored by entity index, present on every entity
    ComponentInfo& t = infos[Transform::id];
    t.name           = Transform::name;
    t.version        = Transform::version;
    t.replicate      = Replicate::OwnerAuthoritative;
    t.saved          = Saved::Yes;
    t.registered     = true;
    registeredComponents++;
}

Registry::~Registry()
{
    // As clearForLoad: every pool's memberships first, then the components, while every pool is still alive (a
    // component destructor that asks has() or entityMask() reads the other pools; the member destructors would destroy
    // the pools one by one)
    destroying = true;
    for (auto& p : pools)
        if (p) p->detachAll();
    for (auto& p : pools)
        if (p) p->destroyDetached();
}

void Registry::countRegistration()
{
    registeredComponents++;
    if (registeredComponents == 200)
        SAIGA_LOG("ecs", "200 component types registered (limit 256): prefer fields on existing components or tags");
}

void Registry::validateRegistration() const
{
    // Each range must be a prefix: no registered ID after an unregistered one
    auto checkRange = [&](int first, int last, const char* range)
    {
        bool gap  = false;
        int gapId = -1;
        (void)gapId;  // read only in the assert message (unused without SAIGA_ASSERTS)
        for (int id = first; id <= last; ++id)
        {
            if (!infos[id].registered)
            {
                if (!gap) gapId = id;
                gap = true;
            }
            else
            {
                SAIGA_ASSERT(!gap, std::string("validateRegistration: ") + range + " component ID " +
                                       std::to_string(gapId) + " is not registered, but " + infos[id].name + " (ID " +
                                       std::to_string(id) + ") is");
            }
        }
    };
    checkRange(0, kFirstGameComponent - 1, "engine");
    checkRange(kFirstGameComponent, int(kMaxComponents) - 1, "game");
}

Entity Registry::create()
{
    checkNotIterating("create");
    Entity e = reserveSlot();
    reservedSlots++;
    activate(e);
    return e;
}

Entity Registry::reserveSlot()
{
    uint32_t index;
    // A new element of the paged arrays has its constructed value (the Transform needs no reset)
    bool freshTransform = false;
    if (!freeEmpty())
    {
        index = freeSlots[freeHead++];
        // Compact now and then (moves, no allocation; the capacity stays)
        if (freeHead >= 1024 && 2 * freeHead >= freeSlots.size())
        {
            freeSlots.erase(freeSlots.begin(), freeSlots.begin() + std::ptrdiff_t(freeHead));
            freeHead = 0;
        }
    }
    else
    {
        SAIGA_ASSERT(slots.size() < 0xFFFFFFFFu, "create: out of entity slots");
        index = uint32_t(slots.size());
        // The arrays grow together: if an allocation throws, the earlier ones are undone. Pages never move, so this
        // is safe while a view holds references.
        const bool newBlock = (index >> kChangeBlockShift) >= transformMarks.size();
        int grown           = 0;
        try
        {
            transforms.push_back(&freshTransform);
            grown = 1;
            // A new slot starts at generation 0 (after a load the paged array may hand back an old element)
            slots.push_back().generation = 0;
            grown                        = 2;
            hot.push_back(0);
            grown = 3;
            if (newBlock) transformMarks.push_back().store(0, std::memory_order_relaxed);
        }
        catch (...)
        {
            if (grown >= 3) hot.pop_back();
            if (grown >= 2) slots.pop_back();
            if (grown >= 1) transforms.pop_back();
            throw;
        }
    }
    Slot& s    = slots[index];
    s.state    = SlotState::Reserved;
    s.flags    = 0;
    hot[index] = 0;
    // A reused slot: no view holds a reference to this Transform
    if (!freshTransform) transforms[index] = Transform();
    return Entity{index, s.generation};
}

Entity Registry::reserve()
{
    SAIGA_ASSERT(!destroying, "reserve while destroy removes the components of an entity");
    SAIGA_ASSERT(!inParallelEach(), "reserve inside parallelEach");
    // Room for its release first (a pop from the free list only shrinks the size)
    ensureFreeCapacity(1);
    Entity e = reserveSlot();
    reservedSlots++;
    return e;
}

void Registry::activate(Entity e)
{
    checkNotIterating("activate");
    SAIGA_ASSERT(reserved(e), "activate: " + describe(e) + " is not reserved");
    Slot& s = slots[e.index];
    s.state = SlotState::Alive;
    s.flags = kSimulated;
    setHot(e.index);
    reservedSlots--;
    aliveEntities++;
}

void Registry::release(Entity e)
{
    SAIGA_ASSERT(!inParallelEach(), "release inside parallelEach");
    SAIGA_ASSERT(reserved(e), "release: " + describe(e) + " is not reserved");
    Slot& s                       = slots[e.index];
    const uint32_t nextGeneration = s.generation + 1;
    // No allocation: reserve made room and destroy keeps it (ensureFreeCapacity)
    SAIGA_ASSERT(canReleaseWithoutAllocation(), "release: the free list has no room for the reserved slots");
    reservedSlots--;
    if (nextGeneration != 0) freeSlots.push_back(e.index);
    s.state      = SlotState::Free;
    s.generation = nextGeneration;
    hot[e.index] = 0;
}

void Registry::shiftTransformFlags(std::vector<Entity>* changedOut)
{
    // Only the marked blocks can hold a flag (the invariant of the change tracking); every slot of such a block is
    // shifted, whatever its state, as the full scan did. A block stays marked while a flag of this step remains as a
    // flag of the previous step.
    const uint32_t n = uint32_t(slots.size());
    for (uint32_t b = 0; b < changeBlockCount(); ++b)
    {
        if (!blockMarked(b)) continue;
        const uint32_t first = std::max(b << kChangeBlockShift, 1u);
        const uint32_t last  = std::min((b + 1) << kChangeBlockShift, n);
        uint8_t remaining    = 0;
        for (uint32_t i = first; i < last; ++i)
        {
            Transform& t = transforms[i];
            if (changedOut && t.changedThisStep && slots[i].state == SlotState::Alive)
                changedOut->push_back(Entity{i, slots[i].generation});
            t.changedLastStep    = t.changedThisStep;
            t.teleportedLastStep = t.teleported;
            t.changedThisStep    = 0;
            t.teleported         = 0;
            remaining |= t.changedLastStep | t.teleportedLastStep;
        }
        transformMarks[b].store(remaining ? 1 : 0, std::memory_order_relaxed);
    }
}

void Registry::collectChangedThisStep(std::vector<uint32_t>& out) const
{
    forEachSlotInMarkedBlocks(
        [&](uint32_t i)
        {
            if (slots[i].state == SlotState::Alive && transforms[i].changedInThisStep()) out.push_back(i);
        });
}

void Registry::collectChangedRecently(std::vector<uint32_t>& out) const
{
    forEachSlotInMarkedBlocks(
        [&](uint32_t i)
        {
            const Transform& t = transforms[i];
            if (slots[i].state == SlotState::Alive && (t.changedInThisStep() || t.changedInLastStep()))
                out.push_back(i);
        });
}

bool Registry::checkDerivedState(std::string* error) const
{
    auto fail = [&](const std::string& message)
    {
        if (error) *error = message;
        return false;
    };
    if (hot.size() != slots.size())
        return fail("hot states: " + std::to_string(hot.size()) + " for " + std::to_string(slots.size()) + " slots");
    if (changeBlockCount() < ((uint32_t(slots.size()) + 63) >> kChangeBlockShift))
        return fail("change tracking: too few blocks");
    for (uint32_t i = 0; i < uint32_t(slots.size()); ++i)
    {
        const Slot& s           = slots[i];
        const uint16_t expected = uint16_t((s.state == SlotState::Alive ? kAliveBit : 0) | s.flags);
        if (hot[i] != expected)
            return fail("hot state of slot " + std::to_string(i) + ": " + std::to_string(int(hot[i])) + ", expected " +
                        std::to_string(int(expected)));
        const Transform& t = transforms[i];
        if ((t.changedThisStep | t.changedLastStep | t.teleported | t.teleportedLastStep) &&
            !blockMarked(i >> kChangeBlockShift))
            return fail("change tracking: the Transform of slot " + std::to_string(i) +
                        " has a change flag, but its block is not marked (a write that bypassed get<Transform> or a "
                        "writable view)");
    }
    return true;
}

void Registry::ensureFreeCapacity(size_t extra)
{
    const size_t needed = freeSlots.size() + extra + reservedSlots;
    if (freeSlots.capacity() < needed) freeSlots.reserve(std::max(needed, 2 * freeSlots.capacity()));
}

void Registry::hashInto(Hasher& h) const
{
    std::vector<uint8_t> bytes;
    h.addU64(uint64_t(slots.size()));
    for (uint32_t i = 1; i < uint32_t(slots.size()); ++i)
    {
        const Slot& s = slots[i];
        if (s.state != SlotState::Alive) continue;
        bytes.clear();
        BinaryWriter w(bytes);
        w.write(transforms[i]);
        // The saved components in ID order, each with its ID
        pooledIds.forEachSet(
            [&](ComponentId id)
            {
                if (!savedComponent(id) || !pools[id]->has(i)) return;
                bytes.push_back(uint8_t(id));
                pools[id]->appendBytes(i, bytes);
            });
        h.addU32(i).addU32(s.generation).addU64(uint64_t(bytes.size())).add(bytes.data(), bytes.size());
    }
    // The free list decides the indices and generations of future entities
    h.addU64(uint64_t(freeSlots.size() - freeHead));
    for (size_t i = freeHead; i < freeSlots.size(); ++i) h.addU32(freeSlots[i]).addU32(slots[freeSlots[i]].generation);
}

void Registry::destroy(Entity e)
{
    checkNotIterating("destroy");
    checkAlive(e, "destroy");
    Slot& s = slots[e.index];
    // The only step that can throw (the free list allocates) comes first: on failure nothing changed. A slot whose
    // generation wraps around is retired (a stale handle could match again).
    const uint32_t nextGeneration = s.generation + 1;
    if (nextGeneration != 0)
    {
        // Keeps the room for the releases of the reserved slots (a destroy must not use it up)
        ensureFreeCapacity(1);
        freeSlots.push_back(e.index);
    }
    // Components in ascending ID order (deterministic: the component destructors run in this order; the World appends
    // the structural-log records from its own snapshot, entityMask). One membership test per registered pool. Cannot
    // throw: components have noexcept moves and the sparse pages exist. A component leaves its pool before its
    // destructor runs: a destructor sees has() == false for its own and every earlier component.
    destroying = true;
    pooledIds.forEachSet(
        [&](ComponentId id)
        {
            if (pools[id]->has(e.index)) pools[id]->remove(e.index);
        });
    destroying   = false;
    s.state      = SlotState::Free;
    s.flags      = 0;
    s.generation = nextGeneration;
    hot[e.index] = 0;
    aliveEntities--;
}

void Registry::clearForLoad()
{
    checkNotIterating("load");
    SAIGA_ASSERT(reservedSlots == 0, "load with reserved entities (inside a step)");
    // The memberships of every pool first (a component destructor that asks has() sees a consistent state: nothing),
    // then the components, then the slots
    // Structural changes from a component destructor assert meanwhile (as during destroy): an add between the two
    // passes would construct over a detached component
    destroying = true;
    for (auto& p : pools)
        if (p) p->detachAll();
    for (auto& p : pools)
        if (p) p->destroyDetached();
    destroying = false;
    slots.clear();
    transforms.clear();
    hot.clear();
    transformMarks.clear();
    freeSlots.clear();
    freeHead      = 0;
    aliveEntities = 0;
}

void Registry::restoreSlots(const std::vector<SlotRecord>& table, const std::vector<uint32_t>& free,
                            StagedOf<Transform>& stagedTransforms)
{
    SAIGA_ASSERT(slots.size() == 0 && !table.empty(), "restoreSlots: clearForLoad first");
    for (size_t i = 0; i < table.size(); ++i)
    {
        transforms.push_back() = Transform();
        slots.push_back();
        hot.push_back(0);
        // The paged arrays hand back old elements after clearForLoad: every element is reset
        if ((i & 63) == 0) transformMarks.push_back().store(0, std::memory_order_relaxed);
        Slot& s      = slots[i];
        s.generation = table[i].generation;
        s.state      = table[i].state;
        s.flags      = table[i].flags;
        if (s.state == SlotState::Alive) aliveEntities++;
        setHot(uint32_t(i));
    }
    for (size_t k = 0; k < stagedTransforms.indices.size(); ++k)
    {
        const uint32_t index = stagedTransforms.indices[k];
        if (index < slots.size() && slots[index].state == SlotState::Alive)
            transforms[index] = std::move(stagedTransforms.values[k]);
    }
    freeSlots = free;
    freeHead  = 0;
    ensureFreeCapacity(0);
}

void Registry::commitStage(ComponentId id, StagedValues& stage, const std::vector<int64_t>& generation)
{
    SAIGA_ASSERT(id != Transform::id && pools[id], "commitStage: not a pooled component");
    pools[id]->commitStage(stage, generation);
}

void Registry::markAllTransformsChanged()
{
    for (uint32_t i = 1; i < uint32_t(slots.size()); ++i)
        if (slots[i].state == SlotState::Alive) transforms[i].changedThisStep = 1;
    for (uint32_t b = 0; b < changeBlockCount(); ++b) transformMarks[b].store(1, std::memory_order_relaxed);
}

void Registry::debugSetGeneration(uint32_t index, uint32_t generation)
{
    // Only free slots: an alive entity's handles are also stored in the pools
    SAIGA_ASSERT(index != 0 && index < slots.size() && slots[index].state == SlotState::Free,
                 "debugSetGeneration: only on free slots");
    slots[index].generation = generation;
}

uint8_t Registry::flags(Entity e) const
{
    checkAlive(e, "flags");
    return slots[e.index].flags;
}

void Registry::setFlags(Entity e, uint8_t f)
{
    checkAlive(e, "setFlags");
    slots[e.index].flags = f;
    setHot(e.index);
}

ComponentMask Registry::entityMask(Entity e) const
{
    checkAlive(e, "entityMask");
    ComponentMask m;
    m.set(Transform::id);
    pooledIds.forEachSet(
        [&](ComponentId id)
        {
            if (pools[id]->has(e.index)) m.set(id);
        });
    return m;
}

bool Registry::hasAll(Entity e, const ComponentMask& m) const
{
    checkAlive(e, "hasAll");
    const auto& words = m.words();
    for (size_t w = 0; w < words.size(); ++w)
    {
        uint64_t bits = words[w];
        while (bits)
        {
            const ComponentId id = ComponentId(w * 64 + size_t(countTrailingZeros64(bits)));
            bits &= bits - 1;
            if (id == Transform::id) continue;
            if (!pools[id] || !pools[id]->has(e.index)) return false;
        }
    }
    return true;
}

void Registry::failNotAlive(Entity e, const char* operation) const
{
    SAIGA_ASSERT(alive(e), std::string(operation) + ": " + describe(e) + " is not alive");
}

void Registry::failIterating(const char* operation) const
{
    SAIGA_ASSERT(iterationDepth == 0, std::string(operation) +
                                          " while a view iterates (structural changes move "
                                          "components; use commands, S08)");
    // A component destructor that changes the registry while destroy removes the components would get the slot that
    // is being destroyed (it is already in the free list)
    SAIGA_ASSERT(!destroying, std::string(operation) + " while destroy removes the components of an entity");
}

std::string Registry::describe(Entity e) const
{
    std::string s = "entity " + std::to_string(e.index) + ":" + std::to_string(e.generation);
    if (e.index == 0)
        s += " (invalid handle)";
    else if (e.index >= slots.size())
        s += " (index out of range)";
    else if (slots[e.index].generation != e.generation)
        s += " (stale, slot generation " + std::to_string(slots[e.index].generation) + ")";
    else if (slots[e.index].state == SlotState::Reserved)
        s += " (reserved)";
    return s;
}

int Registry::findComponent(const std::string& name) const
{
    for (size_t i = 0; i < kMaxComponents; ++i)
        if (infos[i].registered && name == infos[i].name) return int(i);
    return -1;
}

void Registry::addDefault(Entity e, ComponentId id)
{
    checkNotIterating("add");
    checkAlive(e, "add");
    SAIGA_ASSERT(id != Transform::id && infos[id].registered && pools[id], "addDefault: not a registered pool");
    SAIGA_ASSERT(!pools[id]->has(e.index), "add: " + describe(e) + " already has " + infos[id].name);
    pools[id]->emplaceDefault(e);
}

void Registry::addStaged(Entity e, ComponentId id, StagedValues& stage)
{
    checkNotIterating("add");
    checkAlive(e, "add");
    SAIGA_ASSERT(id != Transform::id && infos[id].registered && pools[id], "addStaged: not a registered pool");
    SAIGA_ASSERT(!pools[id]->has(e.index), "add: " + describe(e) + " already has " + infos[id].name);
    pools[id]->emplaceStaged(e, stage);
}

void Registry::addStagedAt(Entity e, ComponentId id, StagedValues& stage, size_t i)
{
    checkNotIterating("add");
    checkAlive(e, "add");
    SAIGA_ASSERT(id != Transform::id && infos[id].registered && pools[id], "addStagedAt: not a registered pool");
    SAIGA_ASSERT(!pools[id]->has(e.index), "add: " + describe(e) + " already has " + infos[id].name);
    pools[id]->emplaceStagedAt(e, stage, i);
}

void Registry::removeById(Entity e, ComponentId id)
{
    checkNotIterating("remove");
    checkAlive(e, "remove");
    SAIGA_ASSERT(id != Transform::id && infos[id].registered && pools[id], "removeById: not a registered pool");
    SAIGA_ASSERT(pools[id]->has(e.index), "remove: " + describe(e) + " has no " + infos[id].name);
    pools[id]->remove(e.index);
}

}  // namespace Engine
}  // namespace Saiga
