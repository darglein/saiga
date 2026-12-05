/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// SystemTask: the thread's running declared system (S26c).

#include "saiga/engine/world/SystemTask.h"

namespace Saiga
{
namespace Engine
{
SystemTask*& currentSystemTask()
{
    thread_local SystemTask* task = nullptr;
    return task;
}

}  // namespace Engine
}  // namespace Saiga
