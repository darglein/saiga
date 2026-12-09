/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The Jolt process state (S28 P6) and the build information of the physics code (physicsBuildInfo).

#include "saiga/engine/physics/internal/JoltIncludes.h"
#ifndef JPH_DOUBLE_PRECISION
#    error "the physics sources need JPH_DOUBLE_PRECISION"
#endif

#include "saiga/engine/physics/CpuCheck.h"
#include "saiga/engine/physics/PhysicsWorld.h"

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace Saiga
{
namespace Engine
{
namespace
{
void joltTrace(const char* format, ...)
{
    va_list args;
    va_start(args, format);
    char buffer[1024];
    std::vsnprintf(buffer, sizeof(buffer), format, args);
    va_end(args);
    std::fprintf(stderr, "Jolt: %s\n", buffer);
}

#ifdef JPH_ENABLE_ASSERTS
// Prints and aborts like SAIGA_ASSERT (Jolt's asserts follow SAIGA_ASSERTS, cmake/Dependencies_jolt.cmake)
bool joltAssertFailed(const char* expression, const char* message, const char* file, JPH::uint line)
{
    std::fprintf(stderr, "Jolt assert failed: %s (%s) at %s:%u\n", expression, message ? message : "", file,
                 unsigned(line));
    std::fflush(stderr);
    std::abort();
}
#endif
}  // namespace

void initJoltProcess()
{
    static std::once_flag once;
    std::call_once(once,
                   []()
                   {
                       checkPhysicsCpu();
                       JPH::RegisterDefaultAllocator();
                       JPH::Trace = joltTrace;
#ifdef JPH_ENABLE_ASSERTS
                       JPH::AssertFailed = joltAssertFailed;
#endif
                       JPH::Factory::sInstance = new JPH::Factory();
                       JPH::RegisterTypes();
                   });
}

PhysicsBuildInfo physicsBuildInfo()
{
    initJoltProcess();
    PhysicsBuildInfo info;
#ifdef JPH_DOUBLE_PRECISION
    info.doublePrecision = true;
#endif
#ifdef JPH_USE_AVX2
    info.avx2 = true;
#endif
#ifdef JPH_ENABLE_ASSERTS
    info.joltAsserts = true;
#endif
    info.joltVersion = std::to_string(JPH_VERSION_MAJOR) + "." + std::to_string(JPH_VERSION_MINOR) + "." +
                       std::to_string(JPH_VERSION_PATCH);
    info.cpuSupported   = physicsCpuSupported();
    info.processStateUp = JPH::Factory::sInstance != nullptr;
    return info;
}

}  // namespace Engine
}  // namespace Saiga
