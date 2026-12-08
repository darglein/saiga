/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The physics of a World (docs/engine_design.md §11; S28). No Jolt type in this header (S28 P4).

#pragma once

#include "saiga/export.h"

#include <string>

namespace Saiga
{
namespace Engine
{
// What the physics code was built with (tests cannot include Jolt, S28 P4)
struct PhysicsBuildInfo
{
    bool doublePrecision = false;  // JPH_DOUBLE_PRECISION
    bool avx2            = false;  // JPH_USE_AVX2 (x86-64)
    bool joltAsserts     = false;  // JPH_ENABLE_ASSERTS (follows SAIGA_ASSERTS)
    std::string joltVersion;
    bool cpuSupported   = false;  // the CPU check (physicsCpuSupported)
    bool processStateUp = false;  // the Jolt process state is initialized (Factory, types)
};
// Initializes the Jolt process state if needed
SAIGA_ENGINE_API PhysicsBuildInfo physicsBuildInfo();

}  // namespace Engine
}  // namespace Saiga
