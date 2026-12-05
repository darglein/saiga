/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// SystemTask: the thread's running declared system (S26c).

#include "saiga/engine/world/SystemTask.h"

#include "saiga/core/util/assert.h"

#include <cstdlib>
#include <string>

namespace Saiga
{
namespace Engine
{
SystemTask*& currentSystemTask()
{
    thread_local SystemTask* task = nullptr;
    return task;
}

void crossWorldCall(const SystemTask& task, const char* op)
{
    SAIGA_EXIT_ERROR(std::string(op) + " on another World in the declared system " + task.name +
                     ": register it exclusive");
    std::abort();  // saiga_assert_fail is not declared noreturn
}

}  // namespace Engine
}  // namespace Saiga
