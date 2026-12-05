/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "saiga/core/util/assert.h"
#include "saiga/engine/components/Transform.h"
#include "saiga/engine/core/Hash.h"
#include "saiga/engine/core/JobPool.h"
#include "saiga/engine/ecs/AccessCheck.h"
#include "saiga/engine/ecs/ComponentMask.h"
#include "saiga/engine/ecs/ComponentPool.h"
#include "saiga/engine/ecs/Entity.h"
#include "saiga/engine/ecs/Ids.h"
#include "saiga/engine/ecs/PagedArray.h"
#include "saiga/engine/ecs/Visit.h"
#include "saiga/export.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <type_traits>

namespace Saiga
{
namespace Engine
{
template <class... C>
class View;

// The owner table of World::ownedBy (§13.3): table() brings it up to date (a rebuild when it is stale) and returns it;
// the returned vector is always the same object
class OwnerTable
{
   public:
    virtual const std::vector<uint8_t>& table() const = 0;

   protected:
    ~OwnerTable() = default;
};

enum class SlotState : uint8_t
{
    Free,
    Reserved,  // created during a step, not yet applied (S08 commands): skipped by views
    Alive,
};

/**
 * The entity-component store (docs/engine_design.md §7.1-§7.5). The World (S08) owns one and forwards these calls,
 * adding commands, reserved entities and the Simulated filter.
 *
 * - Entities: slot index + generation; destroy increments the generation (old handles become stale) and the slot is
 *   reused in FIFO order. Slot 0 is never used, {0, 0} is never alive.
 * - Components: registered by T::id (enum per module, engine 0..63, game 64..255) with registerComponent<T>();
 *   Transform (ID 0) is built in, every alive entity has one.
 * - Structural changes (create, destroy, add, remove) are not allowed while a view iterates (asserted), and they may
 *   move components: references stay valid only until the next structural change. Slots and Transforms live in
 *   stable pages: reserve() (allowed during a view) never moves a Transform.
 * - A mutable Transform (get/tryGet, a view with a writable Transform) marks the change tracking when it is handed out:
 *   write it in the step it was obtained in (a reference kept across a step end is not marked again; asserts builds
 *   report such a write at the end of the step, checkDerivedState).
 * - Not thread-safe; parallelEach reads and writes components of disjoint entities only.
 */
class SAIGA_ENGINE_API Registry
{
   public:
    struct ComponentInfo
    {
        const char* name    = nullptr;
        uint32_t version    = 0;
        Replicate replicate = Replicate::Never;
        Saved saved         = Saved::Yes;
        bool registered     = false;
        // World state (§7.8): on the world-state entity (global) or on each space-state entity
        bool global     = false;
        bool spaceState = false;
    };

    Registry();
    ~Registry();
    Registry(const Registry&)            = delete;
    Registry& operator=(const Registry&) = delete;

    // ---- registration ----------------------------------------------------------------------------------------------

    // Asserts that T::id is unused; checks the visit field types at compile time
    template <class T>
    void registerComponent(Replicate mode = Replicate::Never, Saved saved = Saved::Yes);
    // The registered engine IDs are 0..n and the game IDs 64..m without gaps (every enum value up to the last
    // registered one is registered); asserts otherwise. The world calls it after the registration lists (S08).
    void validateRegistration() const;
    // A world-state component (§7.8, S10): registered like registerComponent and added to the world-state entity, or
    // to each space-state entity, when the World creates them
    template <class T>
    void registerGlobal(Replicate mode = Replicate::Never)
    {
        registerComponent<T>(mode);
        infos[T::id].global = true;
    }
    template <class T>
    void registerSpaceState(Replicate mode = Replicate::Never)
    {
        registerComponent<T>(mode);
        infos[T::id].spaceState = true;
    }
    bool isGlobal(ComponentId id) const { return infos[id].global; }
    bool isSpaceState(ComponentId id) const { return infos[id].spaceState; }
    bool registered(ComponentId id) const { return infos[id].registered; }
    const ComponentInfo& componentInfo(ComponentId id) const { return infos[id]; }
    int registeredCount() const { return registeredComponents; }

    // ---- entities --------------------------------------------------------------------------------------------------

    Entity create();
    // A Reserved slot (the World's create during a step, §7.6): not alive, skipped by views, allowed while a view
    // iterates. activate() makes it an alive entity with a Transform; release() returns it unused.
    Entity reserve();
    void activate(Entity e);
    void release(Entity e);
    // The free list always has room for releasing every Reserved slot (reserve allocates it, destroy keeps it): release
    // never allocates, so an aborted step can return its reserved entities while an exception propagates
    size_t reservedCount() const { return reservedSlots; }
    bool canReleaseWithoutAllocation() const { return freeSlots.capacity() >= freeSlots.size() + reservedSlots; }
    bool reserved(Entity e) const
    {
        return e.index != 0 && e.index < slots.size() && slots[e.index].generation == e.generation &&
               slots[e.index].state == SlotState::Reserved;
    }
    // Removes all components; the handle becomes stale
    void destroy(Entity e);
    bool alive(Entity e) const
    {
        return e.index != 0 && e.index < slots.size() && slots[e.index].generation == e.generation &&
               slots[e.index].state == SlotState::Alive;
    }
    uint32_t aliveCount() const { return aliveEntities; }
    // The alive entity with this index, Entity{} if the slot is not alive (lists of indices, e.g. the changed list)
    Entity aliveAt(uint32_t index) const
    {
        return index != 0 && index < slots.size() && slots[index].state == SlotState::Alive
                   ? Entity{index, slots[index].generation}
                   : Entity{};
    }
    // Slots including the unused slot 0 (an upper bound of the entity indices)
    uint32_t slotCount() const { return uint32_t(slots.size()); }
    // Flags of an alive entity, not component IDs. kSimulated (§12.3) is set on every new entity (streaming clears it
    // from S24); views in phases 2-5 skip entities without it.
    static constexpr uint8_t kSimulated = 1;
    // The world-state entity and the space-state entities (§7.8): not destroyable, not in the grid or ticking
    static constexpr uint8_t kWorldState = 2;
    static constexpr uint8_t kSpaceState = 4;
    uint8_t flags(Entity e) const;
    void setFlags(Entity e, uint8_t flags);
    // The components of an alive entity (Transform included), derived from the pools: one membership test per
    // registered component type (S26b: no mask is stored per entity, so add and remove touch only the pool). Prefer
    // hasId / hasAll for single tests.
    ComponentMask entityMask(Entity e) const;
    // The alive entity has the component with this ID (Transform: always; an unregistered ID: never)
    bool hasId(Entity e, ComponentId id) const
    {
        checkAlive(e, "hasId");
        if (id == Transform::id) return true;
        const PoolBase* p = pools[id].get();
        return p && p->has(e.index);
    }
    // The alive entity has every component of the mask
    bool hasAll(Entity e, const ComponentMask& m) const;

    // ---- components ------------------------------------------------------------------------------------------------

    // Asserts if e already has T (use get to change it). Aggregates are brace-initialized from args: the argument
    // types must match the fields exactly (add<Health>(e, 50.0, 100.0)); a narrowing conversion (50 for a double) is a
    // warning on GCC but an error on Clang and MSVC.
    template <class T, class... A>
    void add(Entity e, A&&... args);
    template <class T>
    void remove(Entity e);
    template <class T>
    bool has(Entity e) const;
    template <class T>
    T& get(Entity e);
    template <class T>
    T* tryGet(Entity e);
    template <class T>
    const T& read(Entity e) const;
    template <class T>
    const T* tryRead(Entity e) const;

    template <class... C>
    static ComponentMask mask();
    // View<const A, B>: A read-only, B writable
    // requiredFlags: only entities that have all these flags (the World passes kSimulated in phases 2-5)
    template <class... C>
    View<C...> view(uint8_t requiredFlags = 0);
    // A view of the entities whose owner (owners.table()[index]) is peer (World::ownedBy, S16)
    template <class... C>
    View<C...> ownedView(uint8_t requiredFlags, const OwnerTable& owners, uint8_t peer);

    // True while a view iterates (structural changes assert); atomic: views nested in parallelEach run on workers
    bool iterating() const { return iterationDepth.load(std::memory_order_relaxed) > 0; }
    // True while a parallelEach body runs (structural changes, commands, events and random() assert). S26c: inside a
    // declared system of a level with two or more systems, the task's own depth (its parallelEach is nested and runs
    // on its thread; another system of the level is not inside it); everywhere else the global depth
    bool inParallelEach() const
    {
        const AccessCheck* a = currentAccessCheck();
        if (a && a->parallelDepth) return *a->parallelDepth > 0;
        return parallelDepth.load(std::memory_order_relaxed) > 0;
    }
    // The pool of parallelEach (the World's frame JobPool); without one parallelEach runs serially
    void setJobPool(JobPool* pool) { jobPool = pool; }

    // End of a world step for every entity (§7.4): changedLastStep = changedThisStep, teleportedLastStep = teleported,
    // changedThisStep = teleported = 0
    // changedOut (optional): receives the alive entities (full handles) changed in the step that ends
    // Visits only the marked blocks of the change tracking (S26b): an idle world does no per-entity work.
    void shiftTransformFlags(std::vector<Entity>* changedOut = nullptr);
    // The indices of the alive entities whose Transform changed since the last shift (S24: the step start of a
    // streaming world finds the changes made between steps), in index order, appended to out
    void collectChangedThisStep(std::vector<uint32_t>& out) const;
    // The indices of the alive entities whose Transform changed in this or the previous step, in index order, appended
    // to out (the changed list of phase 6, §7.4)
    void collectChangedRecently(std::vector<uint32_t>& out) const;

    // Checks the derived per-slot state against the slots and Transforms with full scans (tests and asserts builds;
    // false with a message on the first mismatch): the hot state of every slot (alive bit and flags), and that every
    // Transform with a change flag lies in a marked block of the change tracking (a write path that bypasses the
    // marking would make the scans above skip an entity)
    bool checkDerivedState(std::string* error = nullptr) const;

    // world.hash(): every alive entity in index order (index, generation, the saved components in ID order, Transform
    // first), then the free list
    void hashInto(Hasher& h) const;
    // Saved components only (Saved::No components are derived)
    bool savedComponent(ComponentId id) const { return infos[id].registered && infos[id].saved == Saved::Yes; }

    // ---- type-erased access (the World API and MCP boundary, S10; strings only here, R-REG-2) -----------------------

    // The ID of the component with this name, -1 if none is registered
    int findComponent(const std::string& name) const;
    // The pool of a registered component other than Transform (nullptr for Transform)
    PoolBase* poolById(ComponentId id) const { return pools[id].get(); }
    // Adds a default-constructed component by ID (the entity must not have it; not Transform)
    void addDefault(Entity e, ComponentId id);
    // Adds the value of a stage (PoolBase::stageDefault) without constructing another
    void addStaged(Entity e, ComponentId id, StagedValues& stage);
    // Adds staged value i of a stage (the entity groups' reload, S25)
    void addStagedAt(Entity e, ComponentId id, StagedValues& stage, size_t i);
    // Removes a component by ID (the entity must have it; not Transform)
    void removeById(Entity e, ComponentId id);

    // Tests only: sets the generation of a free slot (generation wrap-around)
    void debugSetGeneration(uint32_t index, uint32_t generation);

    // ---- saves (S11) ------------------------------------------------------------------------------------------------

    struct SlotRecord
    {
        uint32_t generation = 0;
        SlotState state     = SlotState::Free;
        uint8_t flags       = 0;
    };
    SlotRecord slotRecord(uint32_t index) const
    {
        const Slot& s = slots[index];
        return SlotRecord{s.generation, s.state, s.flags};
    }
    // The free list in reuse order
    std::vector<uint32_t> freeList() const
    {
        return std::vector<uint32_t>(freeSlots.begin() + std::ptrdiff_t(freeHead), freeSlots.end());
    }
    // The Transform of a slot (any state; the value of a free slot is meaningless)
    const Transform& transformAt(uint32_t index) const { return transforms[index]; }
    // Removes every entity and component without checks of the world rules (a load replaces everything); not while a
    // view iterates and not with reserved slots
    void clearForLoad();
    // A load: the slot table (slots[0] is the unused slot), the free list in reuse order and the Transforms of the
    // alive slots (by index; consumed)
    void restoreSlots(const std::vector<SlotRecord>& table, const std::vector<uint32_t>& free,
                      StagedOf<Transform>& stagedTransforms);
    // A load: adds the staged components of a type (generation[index] < 0: dropped entity)
    void commitStage(ComponentId id, StagedValues& stage, const std::vector<int64_t>& generation);
    // A load: every alive Transform counts as changed in this step (the grid, ticking and observers see every entity)
    void markAllTransformsChanged();

   private:
    template <class... C>
    friend class View;

    struct Slot
    {
        uint32_t generation = 0;
        SlotState state     = SlotState::Free;
        uint8_t flags       = 0;
    };

    template <class T>
    ComponentPool<T>& pool() const;
    // The checks of the asserts builds, inline (no call in a build without asserts); the messages are built out of line
    void checkAlive(Entity e, const char* operation) const
    {
#ifdef SAIGA_ASSERTS
        if (!alive(e)) failNotAlive(e, operation);
#else
        (void)e;
        (void)operation;
#endif
    }
    void failNotAlive(Entity e, const char* operation) const;

    // ---- derived per-slot state (S26b) -------------------------------------------------------------------------

    // The hot state of a slot: kAliveBit if it is alive, plus its flags (all 8 bits: saves keep any flag byte). Views
    // read it instead of the 40-byte Slot. Written wherever state or flags change (reserveSlot, activate, release,
    // destroy, setFlags, restoreSlots).
    static constexpr uint16_t kAliveBit = 0x100;
    void setHot(uint32_t index)
    {
        const Slot& s = slots[index];
        hot[index]    = uint16_t((s.state == SlotState::Alive ? kAliveBit : 0) | s.flags);
    }
    // Transform change tracking: one mark per block of 64 slots. A block is marked when a Transform in it may have been
    // written (get/tryGet<Transform>, a view with a writable Transform, markAllTransformsChanged) and stays marked
    // while a Transform in it has a flag of the previous step. Invariant: every Transform with a change flag lies in a
    // marked block (checkDerivedState). Relaxed atomics: parallelEach bodies mark the blocks of their entities, and
    // several workers may mark the same block.
    static constexpr uint32_t kChangeBlockShift = 6;
    void markTransformWritten(uint32_t index) const
    {
        transformMarks[index >> kChangeBlockShift].store(1, std::memory_order_relaxed);
    }
    bool blockMarked(uint32_t block) const { return transformMarks[block].load(std::memory_order_relaxed) != 0; }
    uint32_t changeBlockCount() const { return uint32_t(transformMarks.size()); }
    // Calls fn(index) for every slot index >= 1 of the marked blocks, in ascending order (slots beyond the end skipped)
    template <class F>
    void forEachSlotInMarkedBlocks(F&& fn) const
    {
        const uint32_t n = uint32_t(slots.size());
        for (uint32_t b = 0; b < changeBlockCount(); ++b)
        {
            if (!blockMarked(b)) continue;
            const uint32_t first = std::max(b << kChangeBlockShift, 1u);
            const uint32_t last  = std::min((b + 1) << kChangeBlockShift, n);
            for (uint32_t i = first; i < last; ++i) fn(i);
        }
    }

    void checkNotIterating(const char* operation) const
    {
#ifdef SAIGA_ASSERTS
        if (iterationDepth.load(std::memory_order_relaxed) != 0 || destroying) failIterating(operation);
#else
        (void)operation;
#endif
    }
    void failIterating(const char* operation) const;
    std::string describe(Entity e) const;
    // Counts the registered types; logs a warning at 200 (prefer fields on existing components or tags)
    void countRegistration();

    Entity reserveSlot();

    PagedArray<Slot> slots;
    PagedArray<Transform> transforms;  // by entity index
    // By entity index (setHot). Contiguous (one load per view candidate): it may reallocate when reserve() adds a slot
    // during a serial view, so views index it anew for every candidate and never keep a pointer into it
    std::vector<uint16_t> hot;
    // By block of 64 slots (markTransformWritten); mutable: const views of the registry still hand out writable
    // Transforms through get (read() does not mark)
    mutable PagedArray<std::atomic<uint8_t>> transformMarks;
    // FIFO reuse: a vector with a head index. Its capacity covers the size plus one entry per Reserved slot
    // (canReleaseWithoutAllocation), so release does not allocate
    std::vector<uint32_t> freeSlots;
    size_t freeHead      = 0;
    size_t reservedSlots = 0;  // slots in state Reserved (reserve, not yet activated or released)
    bool freeEmpty() const { return freeHead == freeSlots.size(); }
    // Grows the free list (geometrically) to hold `extra` more entries plus the reserved slots' releases
    void ensureFreeCapacity(size_t extra);
    std::array<std::unique_ptr<PoolBase>, kMaxComponents> pools;
    ComponentMask pooledIds;  // the registered component types that have a pool (all but Transform)
    std::array<ComponentInfo, kMaxComponents> infos;
    uint32_t aliveEntities   = 0;
    int registeredComponents = 0;
    std::atomic<int> iterationDepth{0};
    std::atomic<int> parallelDepth{0};
    JobPool* jobPool = nullptr;
    bool destroying  = false;  // structural changes from component destructors during destroy assert
};

// ---- template definitions
// --------------------------------------------------------------------------------------------

template <class T>
void Registry::registerComponent(Replicate mode, Saved saved)
{
    static_assert(std::is_same_v<std::remove_cv_t<decltype(T::id)>, ComponentId>, "T::id must be a ComponentId");
    static_assert(std::is_default_constructible_v<T>, "components must be default constructible");
    // Removal (swap-and-pop) and destroy must not throw halfway: moves must be noexcept
    static_assert(std::is_nothrow_move_constructible_v<T> && std::is_nothrow_move_assignable_v<T>,
                  "components must have noexcept move construction and assignment");
    checkVisitFields<T>();
    // In every build: a second registration would replace the first type's pool (or describe the wrong type)
    if (infos[T::id].registered)
        SAIGA_EXIT_ERROR(std::string("registerComponent: ID ") + std::to_string(int(T::id)) + " of " + T::name +
                         " is already used by " + (infos[T::id].name ? infos[T::id].name : "?"));
    // Names are unique (saves load components by name, §15.2)
    for (size_t i = 0; i < kMaxComponents; ++i)
        SAIGA_ASSERT(
            !infos[i].registered || std::strcmp(infos[i].name, T::name) != 0,
            std::string("registerComponent: the name ") + T::name + " is already used by ID " + std::to_string(i));
    // Allocate first, publish afterwards: a failed allocation leaves the ID unregistered
    std::unique_ptr<PoolBase> pool;
    if constexpr (T::id != Transform::id) pool = std::make_unique<ComponentPool<T>>();
    ComponentInfo& info = infos[T::id];
    if constexpr (T::id != Transform::id) pooledIds.set(T::id);
    info.name       = T::name;
    info.version    = T::version;
    info.replicate  = mode;
    info.saved      = saved;
    info.registered = true;
    pools[T::id]    = std::move(pool);
    countRegistration();
}

template <class T>
ComponentPool<T>& Registry::pool() const
{
    static_assert(T::id != Transform::id, "Transform has no pool");
    PoolBase* p = pools[T::id].get();
    SAIGA_ASSERT(p, std::string("component ") + T::name + " (ID " + std::to_string(int(T::id)) + ") is not registered");
    // The registered type must be T (e.g. a copy-pasted component that kept another's ID): the name, pointer equality
    // first (strcmp across DLLs, where the literal may have another address)
    SAIGA_ASSERT(p->name == T::name || std::strcmp(p->name, T::name) == 0,
                 std::string("component ID ") + std::to_string(int(T::id)) + " is registered as " + p->name + ", not " +
                     T::name);
    // The registered C++ type itself (a copy that kept name, ID and size is still another type)
    SAIGA_ASSERT(p->holds<T>(), std::string("component ") + T::name + " is another C++ type than the registered one");
    return static_cast<ComponentPool<T>&>(*p);
}

template <class T, class... A>
void Registry::add(Entity e, A&&... args)
{
    static_assert(T::id != Transform::id, "every entity has a Transform; use get<Transform>");
    checkNotIterating("add");
    checkAlive(e, "add");
    auto& p = pool<T>();
    SAIGA_ASSERT(!p.has(e.index), "add: " + describe(e) + " already has " + T::name);
    p.emplace(e, std::forward<A>(args)...);
}

template <class T>
void Registry::remove(Entity e)
{
    static_assert(T::id != Transform::id, "Transform cannot be removed (destroy the entity)");
    checkNotIterating("remove");
    checkAlive(e, "remove");
    auto& p = pool<T>();
    SAIGA_ASSERT(p.has(e.index), "remove: " + describe(e) + " has no " + T::name);
    p.remove(e.index);
}

template <class T>
bool Registry::has(Entity e) const
{
    checkAlive(e, "has");
    if constexpr (T::id == Transform::id)
        return true;
    else
    {
        SAIGA_ASSERT(infos[T::id].registered, std::string("component ") + T::name + " (ID " +
                                                  std::to_string(int(T::id)) + ") is not registered");
        // Like the typed pool access: a component that kept another one's ID is not answered with that one's bit
        SAIGA_ASSERT(infos[T::id].name == T::name || std::strcmp(infos[T::id].name, T::name) == 0,
                     std::string("component ID ") + std::to_string(int(T::id)) + " is registered as " +
                         infos[T::id].name + ", not " + T::name);
        // A null pool (not registered) only in builds without asserts, or while the registry is destroyed
        const PoolBase* p = pools[T::id].get();
        return p && p->has(e.index);
    }
}

template <class T>
T& Registry::get(Entity e)
{
    checkComponentWrite<T>("get");
    checkAlive(e, "get");
    if constexpr (T::id == Transform::id)
    {
        markTransformWritten(e.index);
        return transforms[e.index];
    }
    else
    {
        auto& p = pool<T>();
        SAIGA_ASSERT(p.has(e.index), "get: " + describe(e) + " has no " + T::name);
        return p.at(e.index);
    }
}

template <class T>
T* Registry::tryGet(Entity e)
{
    checkComponentWrite<T>("tryGet");
    checkAlive(e, "tryGet");
    if constexpr (T::id == Transform::id)
    {
        markTransformWritten(e.index);
        return &transforms[e.index];
    }
    else
        return pool<T>().find(e.index);
}

// S26c: read and tryRead have their own path (a read checks a declared read, never a write)
template <class T>
const T& Registry::read(Entity e) const
{
    checkComponentRead<T>("read");
    if constexpr (T::id == Transform::id)
    {
        // No change mark: read-only
        checkAlive(e, "get");
        return transforms[e.index];
    }
    else
    {
        checkAlive(e, "get");
        const auto& p = pool<T>();
        SAIGA_ASSERT(p.has(e.index), "get: " + describe(e) + " has no " + T::name);
        return p.at(e.index);
    }
}

template <class T>
const T* Registry::tryRead(Entity e) const
{
    checkComponentRead<T>("tryRead");
    if constexpr (T::id == Transform::id)
    {
        checkAlive(e, "tryGet");
        return &transforms[e.index];
    }
    else
    {
        checkAlive(e, "tryGet");
        return pool<T>().find(e.index);
    }
}

template <class... C>
ComponentMask Registry::mask()
{
    ComponentMask m;
    (m.set(std::remove_cv_t<C>::id), ...);
    return m;
}

}  // namespace Engine
}  // namespace Saiga

#include "saiga/engine/ecs/View.h"

namespace Saiga
{
namespace Engine
{
template <class... C>
View<C...> Registry::view(uint8_t requiredFlags)
{
    checkViewAccess<C...>();
    return View<C...>(*this, requiredFlags);
}
template <class... C>
View<C...> Registry::ownedView(uint8_t requiredFlags, const OwnerTable& owners, uint8_t peer)
{
    checkViewAccess<C...>();
    return View<C...>(*this, requiredFlags, owners, peer);
}

}  // namespace Engine
}  // namespace Saiga
