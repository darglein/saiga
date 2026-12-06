/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// AccessCheck: the thread's declared access and the violation message (S26c).

#include "saiga/engine/ecs/AccessCheck.h"

#include "saiga/core/util/assert.h"

#include <string>

namespace Saiga
{
namespace Engine
{
const AccessCheck*& currentAccessCheck()
{
    thread_local const AccessCheck* check = nullptr;
    return check;
}

std::atomic<int> installedAccessChecks{0};

void setCurrentAccessCheck(const AccessCheck* check)
{
    const AccessCheck*& current = currentAccessCheck();
    if (!current && check) installedAccessChecks.fetch_add(1, std::memory_order_relaxed);
    if (current && !check) installedAccessChecks.fetch_sub(1, std::memory_order_relaxed);
    current = check;
}

void accessViolation(const AccessCheck& check, const char* operation, bool write, const char* name, const char* hint)
{
    SAIGA_EXIT_ERROR(std::string(check.system) + ": " + operation + (write ? " writes " : " reads ") + name +
                     ", not declared (SystemAccess::" + hint + name + ">)");
}

}  // namespace Engine
}  // namespace Saiga
