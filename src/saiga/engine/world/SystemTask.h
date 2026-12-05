/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "saiga/engine/ecs/AccessCheck.h"
#include "saiga/engine/world/Commands.h"
#include "saiga/engine/world/SystemAccess.h"
#include "saiga/export.h"

#include <cstdint>
#include <exception>
#include <memory>
#include <vector>

namespace Saiga
{
namespace Engine
{
class World;

/**
 * A declared system while it runs (S26c, engine-internal; docs/engine_design.md §8.2). Installed on the system's
 * thread for its call, in serial runs too, so routing and validation behave the same with 1 thread. The routed World
 * calls (add, remove, destroy, events.emit, recordOrRun) are appended to `deferred` as commands that make the original
 * call; the step loop replays them on the main thread after the level, tasks in registration order, calls in recording
 * order.
 */
struct SystemTask
{
    World* world               = nullptr;
    const void* events         = nullptr;  // &world->events (EventQueues cannot include World.h)
    uint32_t systemIndex       = 0;        // into the phase's SystemList entries
    const char* name           = "";
    const SystemAccess* access = nullptr;  // never null inside a task (exclusive systems run without a task)
    AccessCheck check;                     // installed with the task (also on the workers of its parallelEach)
    // Routed calls (makeCommand: add<T> moves possibly move-only components, std::function would need copyable
    // closures)
    std::vector<std::unique_ptr<Command>> deferred;
    size_t replayIndex  = 0;  // the deferred call being replayed (a debugger shows which call of which system failed)
    int parallelDepth   = 0;  // parallelEach depth of this task (only inside a level of two or more systems)
    double milliseconds = 0;  // the system's time (parallel levels: added to the profiler after the level)
    std::exception_ptr error;

    void defer(std::unique_ptr<Command> c) { deferred.push_back(std::move(c)); }
};

// The task running on this thread (null: none). A function-local thread_local (no exported thread_local variable)
SAIGA_ENGINE_API SystemTask*& currentSystemTask();

// A routed call from a declared system that targets another World (or its events) stops the program in every build:
// it would be replayed on the task's own World. Calls on other worlds belong into exclusive systems
[[noreturn]] SAIGA_ENGINE_API void crossWorldCall(const SystemTask& task, const char* op);

// The task a routed call on `owner` (a World, or a World's EventQueues with `events`) defers into; null: run the call
inline SystemTask* routedTask(const void* owner, const char* op, bool events = false)
{
    SystemTask* task = currentSystemTask();
    if (task && (events ? task->events : static_cast<const void*>(task->world)) != owner) crossWorldCall(*task, op);
    return task;
}

}  // namespace Engine
}  // namespace Saiga
