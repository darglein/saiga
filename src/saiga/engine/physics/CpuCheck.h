/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The CPU check of the physics code (docs/engine_design.md §5.3; S28 P2, user decision 3): Jolt and the physics sources
// are compiled for x86-64-v3 (AVX2, FMA, BMI1, LZCNT, F16C) on x86-64. CpuCheck.cpp (compiled without AVX) runs the
// check as a load-time initializer before Jolt's static initializers and aborts with a message on an older CPU, instead
// of an illegal instruction. Other architectures (ARM64: Jolt's NEON path) always pass.

#pragma once

#include "saiga/export.h"

namespace Saiga
{
namespace Engine
{
// The CPU supports the physics code's instruction sets (and the OS saves the YMM state); true on non-x86 targets
SAIGA_ENGINE_API bool physicsCpuSupported();
// Aborts with "saiga_engine needs an x86-64-v3 CPU (AVX2)" unless physicsCpuSupported(); the load-time initializer runs
// it, the World constructor again (a no-op after the first run)
SAIGA_ENGINE_API void checkPhysicsCpu();

}  // namespace Engine
}  // namespace Saiga
