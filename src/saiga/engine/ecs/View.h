/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "saiga/engine/ecs/Registry.h"

#include <algorithm>
#include <cstddef>
#include <tuple>
#include <utility>
#include <vector>

#include <type_traits>

namespace Saiga
{
namespace Engine
{
/**
 * Iteration over the entities that have all components C... (docs/engine_design.md §7.5). `const C` gives read-only
 * access. The view walks the dense entity array of its smallest pool (or the entity slots for a Transform-only view)
 * and looks the other components up in their pools, so the order follows from the history of structural changes: two
 * registries with the same history iterate in the same order. Entities that are not alive (free or reserved slots) are
 * skipped, and entities without the required flags (the World requires Simulated in phases 2-5). Structural changes
 * during each() assert.
 *
 * Hot path (S26b): a pool holds only alive entities (add needs an alive entity, destroy empties the pools first), so
 * a pooled view tests neither the slot state nor the mask: the walked pool's component is taken by its dense position,
 * every other one by one sparse lookup that is also the membership test. The flags come from the registry's hot state.
 * A writable Transform marks its block for the change tracking (Registry::markTransformWritten).
 */
template <class... C>
class View
{
    static_assert(sizeof...(C) >= 1, "a view needs at least one component");

   public:
    explicit View(Registry& registry, uint8_t requiredFlags = 0) : reg(&registry), flags(requiredFlags) {}
    // Only the entities whose owner (table()[index], 0 beyond its size) is peer (World::ownedBy, §13.3): one lookup
    // per candidate. The World's owner table is brought up to date when an iteration starts (a view kept across an
    // owner change never reads a stale or reallocated table); owners must not change while the view iterates.
    View(Registry& registry, uint8_t requiredFlags, const OwnerTable& ownerTable, uint8_t peer)
        : reg(&registry),
          flags(requiredFlags),
          ownerTable(&ownerTable),
          owners(&ownerTable.table()),
          peer(peer),
          filtered(true)
    {
    }

    // fn(Entity, C&...)
    template <class F>
    void each(F&& fn)
    {
        checkViewAccess<C...>();  // also a view made outside the declared system (asserts builds; cheap without one)
        refreshOwners();
        IterationGuard guard(*reg);
        const Traversal tr = traversal();
        run(fn, tr, 0, tr.count);
    }

    /**
     * Like each(), on the registry's JobPool (serially without one) in fixed chunks of the candidate list, so the
     * result does not depend on the thread count. The body may write only components of its own entity and read
     * components of other entities only if the view does not write that type; it makes no structural changes, commands,
     * events or random() calls (asserted by the World, R-PAR-1). No reductions: do them in a serial pass.
     */
    template <class F>
    void parallelEach(F&& fn, int64_t chunk = 256)
    {
        checkViewAccess<C...>();
        refreshOwners();  // before the parallel guard (a rebuild inside parallelEach asserts)
        IterationGuard guard(*reg);
        ParallelGuard parallel(*reg);
        const Traversal tr = traversal();
        const int64_t n    = int64_t(tr.count);
        // S26c: the declared system's access is installed on the workers for each chunk (validation of the bodies)
        const AccessCheck* check = activeAccessCheck();
        auto body                = [&](int64_t begin, int64_t end)
        {
            AccessCheckScope scope(check);
            run(fn, tr, size_t(begin), size_t(end));
        };
        if (reg->jobPool)
            reg->jobPool->parallelFor(0, n, chunk, body);
        else if (n > 0)
            body(0, n);
    }

    // Number of entities each() would visit
    size_t count()
    {
        size_t n = 0;
        each([&n](Entity, C&...) { n++; });
        return n;
    }

   private:
    static constexpr bool onlyTransform = ((std::remove_cv_t<C>::id == Transform::id) && ...);

    struct IterationGuard
    {
        Registry& r;
        explicit IterationGuard(Registry& r) : r(r) { r.iterationDepth++; }
        ~IterationGuard() { r.iterationDepth--; }
        IterationGuard(const IterationGuard&)            = delete;
        IterationGuard& operator=(const IterationGuard&) = delete;
    };
    // S26c: a task inside a level of two or more systems counts its own depth (its parallelEach runs nested on its
    // thread), everything else the registry's global depth (Registry::inParallelEach)
    struct ParallelGuard
    {
        Registry& r;
        int* local;
        explicit ParallelGuard(Registry& r) : r(r)
        {
            const AccessCheck* a = activeAccessCheck();
            local                = a ? a->parallelDepth : nullptr;
            if (local)
                ++*local;
            else
                r.parallelDepth++;
        }
        ~ParallelGuard()
        {
            if (local)
                --*local;
            else
                r.parallelDepth--;
        }
        ParallelGuard(const ParallelGuard&)            = delete;
        ParallelGuard& operator=(const ParallelGuard&) = delete;
    };

    // The candidates of one traversal: the slots (Transform-only view) or the dense entities of the smallest pool.
    // Local to each each()/parallelEach() call (no shared state: nested calls on the same View from worker threads do
    // not race). Their number does not change during the traversal (no structural changes; reserving adds slots that
    // are not alive yet).
    struct Traversal
    {
        PoolBase* pool = nullptr;
        size_t count   = 0;
    };
    // The storage of one component type, looked up once per traversal (per chunk in parallelEach). The walked pool's
    // components are addressed by page (beginPage) and dense position; locate() finds the candidate's component (false:
    // the entity has none), get() returns it.
    template <class Q>
    struct Accessor
    {
        using T                           = std::remove_cv_t<Q>;
        static constexpr bool isTransform = T::id == Transform::id;
        static constexpr bool marks       = isTransform && !std::is_const_v<Q>;
        Accessor(Registry& r, const PoolBase* walked) : reg(&r)
        {
            if constexpr (isTransform)
                transforms = &r.transforms;
            else
            {
                pool   = &r.pool<T>();
                driven = pool == walked;
            }
        }
        // The walked pool's page that holds dense index first (first is the page's first index or the chunk start)
        void beginPage(size_t first)
        {
            if constexpr (!isTransform)
                if (driven)
                {
                    // The page's first index: the chunk start may lie inside the page
                    pageBytes = pool->pageBytesOf(uint32_t(first));
                    pageFirst = first & ~size_t(PoolBase::kDataPageSize - 1);
                }
        }
        // index: the entity index, k: the candidate's dense position in the walked pool
        bool locate(uint32_t index, size_t k)
        {
            if constexpr (isTransform)
            {
                (void)k;
                if constexpr (marks)
                {
                    // One store per block of 64 slots (consecutive candidates often share it)
                    const uint32_t block = index >> Registry::kChangeBlockShift;
                    if (block != markedBlock)
                    {
                        reg->markTransformWritten(index);
                        markedBlock = block;
                    }
                }
                current = &(*transforms)[index];
                return true;
            }
            else
            {
                if (driven)
                {
                    current = ComponentPool<T>::elementAt(pageBytes, k - pageFirst);
                    return true;
                }
                const uint32_t d = pool->denseIndex(index);
                if (d == PoolBase::kNone) return false;
                current = &pool->atDense(d);
                return true;
            }
        }
        Q& get() const { return *current; }
        Registry* reg;
        PagedArray<Transform>* transforms = nullptr;
        ComponentPool<T>* pool            = nullptr;
        bool driven                       = false;
        unsigned char* pageBytes          = nullptr;
        size_t pageFirst                  = 0;
        T* current                        = nullptr;
        uint32_t markedBlock              = 0xFFFFFFFFu;
    };

    // The candidates [begin, end) of a traversal
    template <class F>
    void run(F& fn, const Traversal& tr, size_t begin, size_t end) const
    {
        runWith(fn, tr, begin, end, std::index_sequence_for<C...>{});
    }
    template <class F, size_t... I>
    void runWith(F& fn, const Traversal& tr, size_t begin, size_t end, std::index_sequence<I...>) const
    {
        auto access = std::make_tuple(Accessor<C>(*reg, tr.pool)...);
        if constexpr (onlyTransform)
        {
            // The slots: alive and the flags from the hot state, the generation only for accepted ones
            const uint16_t need = uint16_t(Registry::kAliveBit | flags);
            for (size_t k = std::max<size_t>(begin, 1); k < end; ++k)
            {
                const uint32_t index = uint32_t(k);
                if ((reg->hot[index] & need) != need || !ownedOk(index)) continue;
                const Entity e{index, reg->slots[index].generation};
                (std::get<I>(access).locate(index, k), ...);
                fn(e, std::get<I>(access).get()...);
            }
        }
        else
        {
            const Entity* entities = tr.pool->denseEntities().data();
            // Page by page of the walked pool: its components are contiguous inside a page
            for (size_t first = begin; first < end;)
            {
                const size_t pageEnd =
                    std::min(end, ((first >> PoolBase::kDataPageShift) + 1) << PoolBase::kDataPageShift);
                (std::get<I>(access).beginPage(first), ...);
                for (size_t k = first; k < pageEnd; ++k)
                {
                    const Entity e = entities[k];
                    if (flags && (reg->hot[e.index] & flags) != flags) continue;
                    if (!ownedOk(e.index)) continue;
                    if (!(std::get<I>(access).locate(e.index, k) && ...)) continue;
                    fn(e, std::get<I>(access).get()...);
                }
                first = pageEnd;
            }
        }
    }

    Traversal traversal() const
    {
        Traversal t;
        if constexpr (onlyTransform)
            t.count = reg->slots.size();
        else
        {
            t.pool  = smallestPool();
            t.count = t.pool->size();
        }
        return t;
    }
    PoolBase* smallestPool() const
    {
        PoolBase* best = nullptr;
        auto consider  = [&](PoolBase* p)
        {
            if (p && (!best || p->size() < best->size())) best = p;
        };
        (consider(poolOf<C>()), ...);
        return best;
    }
    template <class Q>
    PoolBase* poolOf() const
    {
        using T = std::remove_cv_t<Q>;
        if constexpr (T::id == Transform::id)
            return nullptr;
        else
            return &reg->pool<T>();
    }

    // The table object never moves (owners stays valid); only its content is brought up to date
    void refreshOwners() const
    {
        if (ownerTable) ownerTable->table();
    }

    bool ownedOk(uint32_t index) const
    {
        if (!filtered) return true;
        return (index < owners->size() ? (*owners)[index] : uint8_t(0)) == peer;
    }

    Registry* reg;
    uint8_t flags;
    const OwnerTable* ownerTable       = nullptr;
    const std::vector<uint8_t>* owners = nullptr;
    uint8_t peer                       = 0;
    bool filtered                      = false;
};

}  // namespace Engine
}  // namespace Saiga
