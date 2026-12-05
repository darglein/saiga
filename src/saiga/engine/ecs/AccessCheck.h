/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "saiga/engine/ecs/ComponentMask.h"
#include "saiga/export.h"

#include <atomic>
#include <cstdint>

#include <type_traits>

namespace Saiga
{
namespace Engine
{
/**
 * The access a running declared system may make (docs/engine_design.md §8.2; S26c). The World's scheduler installs it
 * on the thread that runs the system (and on the workers of the system's parallelEach chunks); the registry checks
 * every view, get and read against it in builds with asserts. Null on a thread that runs no declared system (exclusive
 * systems, code between steps): everything is allowed. ecs/ must not include world/, so the masks are plain pointers.
 */
struct AccessCheck
{
    const ComponentMask* reads  = nullptr;
    const ComponentMask* writes = nullptr;
    const char* system          = "";
    // World resources (SystemResource bits; the World checks them)
    uint8_t resourceReads = 0, resourceWrites = 0;
    // The task's own parallelEach depth: only for a task inside a level of two or more systems, whose parallelEach is
    // a nested parallelFor on the task's thread (Registry::inParallelEach reads it there); null otherwise (the global
    // counter, which the workers of a fanned-out parallelEach see)
    int* parallelDepth = nullptr;

    bool allowsRead(ComponentId id) const { return reads->test(id) || writes->test(id); }
    bool allowsWrite(ComponentId id) const { return writes->test(id); }
};

// The access of the system running on this thread (null: none). A function-local thread_local behind an exported
// function: no thread_local variable crosses the DLL boundary. Install it with setCurrentAccessCheck
SAIGA_ENGINE_API const AccessCheck*& currentAccessCheck();
// The threads (of all worlds) that have an access installed. The checks read it first: while no declared system runs
// anywhere (the common case: exclusive systems, code between steps) they skip the thread-local lookup, so the checks
// of get / read loops in exclusive systems cost one relaxed load. A thread's own installation is visible to itself
SAIGA_ENGINE_API extern std::atomic<int> installedAccessChecks;
// The access of this thread, with the fast path above
inline const AccessCheck* activeAccessCheck()
{
    return installedAccessChecks.load(std::memory_order_relaxed) ? currentAccessCheck() : nullptr;
}
// Installs check on this thread (null: none) and keeps installedAccessChecks up to date
SAIGA_ENGINE_API void setCurrentAccessCheck(const AccessCheck* check);

// Installs an access for a scope and restores the previous one
class AccessCheckScope
{
   public:
    explicit AccessCheckScope(const AccessCheck* check) : previous(activeAccessCheck())
    {
        if (check != previous) setCurrentAccessCheck(check);
    }
    ~AccessCheckScope()
    {
        if (activeAccessCheck() != previous) setCurrentAccessCheck(previous);
    }
    AccessCheckScope(const AccessCheckScope&)            = delete;
    AccessCheckScope& operator=(const AccessCheckScope&) = delete;

   private:
    const AccessCheck* previous;
};

// Stops the program (every build; only reached from the checks): "<system>: <operation> <reads|writes> <name>, not
// declared (SystemAccess::<hint><name>>)"
SAIGA_ENGINE_API void accessViolation(const AccessCheck& check, const char* operation, bool write, const char* name,
                                      const char* hint);

// The checks of one access (cheap without a declared system: one load and a null test). Compiled out without asserts
template <class T>
inline void checkComponentRead(const char* operation)
{
#ifdef SAIGA_ASSERTS
    if (const AccessCheck* a = activeAccessCheck(); a && !a->allowsRead(T::id))
        accessViolation(*a, operation, false, T::name, "reads<");
#else
    (void)operation;
#endif
}
template <class T>
inline void checkComponentWrite(const char* operation)
{
#ifdef SAIGA_ASSERTS
    if (const AccessCheck* a = activeAccessCheck(); a && !a->allowsWrite(T::id))
        accessViolation(*a, operation, true, T::name, "writes<");
#else
    (void)operation;
#endif
}
template <class T>
struct AccessTypeTag
{
    using type = T;
};
// A view's types as written: `const C` needs a read of C, `C` a write
template <class... C>
inline void checkViewAccess()
{
#ifdef SAIGA_ASSERTS
    const AccessCheck* a = activeAccessCheck();
    if (!a) return;
    auto one = [a](auto tag)
    {
        using Q = typename decltype(tag)::type;
        using T = std::remove_cv_t<Q>;
        if constexpr (std::is_const_v<Q>)
        {
            if (!a->allowsRead(T::id)) accessViolation(*a, "view", false, T::name, "view<const ");
        }
        else if (!a->allowsWrite(T::id))
            accessViolation(*a, "view", true, T::name, "view<");
    };
    (one(AccessTypeTag<C>{}), ...);
#endif
}

}  // namespace Engine
}  // namespace Saiga
