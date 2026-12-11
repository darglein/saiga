/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// PhysicsConfig (WorldConfig::physics; docs/engine_design.md §7.9, §11; S28a): the capacities, gravity and the collider
// parameters of a World's physics (R-MECH-1). Constant after the World exists.

#pragma once

#include "saiga/core/math/Types.h"
#include "saiga/core/util/assert.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

namespace Saiga
{
namespace Engine
{
struct PhysicsConfig
{
    Vec3 gravity = Vec3(0, -9.81, 0);
    // Per space (one Jolt system each, S28 P6)
    uint32_t maxBodies = 65536, maxBodyPairs = 65536, maxContactConstraints = 16384;
    // Must be 1 (S28 P9: a sub-shape pair is never added and removed in one update)
    int collisionSteps = 1;
    // Jolt's temp allocator (one per World, created on first use)
    size_t tempAllocatorBytes = size_t(16) << 20;
    // The threads of Jolt's job system incl. the caller; 0: the world's worker count (S28 P5, P10)
    int jobThreads = 0;
    // The terrain height fields (S28 P11): bits per sample (1..16; 16: no drift under patches) and the block size
    // (2..8)
    int terrainBitsPerSample = 16, terrainBlockSize = 4;
    // The compound cells of tier 1 and static parts per chunk side (1..64; S28 P14) and their shape kind
    int cellsPerChunkSide = 8;
    bool mutableCells     = false;  // MutableCompoundShape instead of StaticCompoundShape (the P14 measurement)
    // Worlds without streaming (S28 P12): chunks within requiredMargin of a centre body are built synchronously, within
    // prefetchRadius prefetched, dropped beyond prefetchRadius + 64 m of every centre
    double requiredMargin = 32, prefetchRadius = 192;
    // Streaming worlds: the residency part PartColliders (false: a world that never uses physics builds no colliders)
    bool terrainColliders = true;
    // S29b (C14): a PushImpulse's characterVelocity (the velocity the owner's mover commanded before the update) must
    // be within 2x the host's copy of the character's velocity + 1 m/s or within this speed (m/s): a character blocked
    // by the box it pushes writes back no velocity into it (S29a C5b)
    double maxPushSpeed = 10;
};

// The checks of WorldConfig::physics (the World constructor; SAIGA_EXIT_ERROR in every build, naming the field)
inline void validatePhysicsConfig(const PhysicsConfig& c)
{
    const std::string what = "WorldConfig::physics: ";
    if (!c.gravity.allFinite()) SAIGA_EXIT_ERROR(what + "gravity must be finite");
    if (c.maxBodies < 1 || c.maxBodyPairs < 1 || c.maxContactConstraints < 1)
        SAIGA_EXIT_ERROR(what + "maxBodies, maxBodyPairs and maxContactConstraints must be positive");
    if (c.collisionSteps != 1) SAIGA_EXIT_ERROR(what + "collisionSteps must be 1 (S28 P9)");
    if (c.tempAllocatorBytes < (size_t(1) << 16)) SAIGA_EXIT_ERROR(what + "tempAllocatorBytes must be at least 64 KiB");
    // Jolt's allocator takes a 32-bit size (CodeRabbit: 4 GiB narrowed to 0)
    if (uint64_t(c.tempAllocatorBytes) > uint64_t(1) << 31)
        SAIGA_EXIT_ERROR(what + "tempAllocatorBytes must be at most 2 GiB");
    if (c.jobThreads < 0) SAIGA_EXIT_ERROR(what + "jobThreads must not be negative");
    if (c.terrainBitsPerSample < 1 || c.terrainBitsPerSample > 16)
        SAIGA_EXIT_ERROR(what + "terrainBitsPerSample must be in 1..16");
    if (c.terrainBlockSize < 2 || c.terrainBlockSize > 8) SAIGA_EXIT_ERROR(what + "terrainBlockSize must be in 2..8");
    if (c.cellsPerChunkSide < 1 || c.cellsPerChunkSide > 64)
        SAIGA_EXIT_ERROR(what + "cellsPerChunkSide must be in 1..64");
    if (!std::isfinite(c.requiredMargin) || !std::isfinite(c.prefetchRadius) || c.requiredMargin < 0 ||
        c.prefetchRadius < c.requiredMargin)
        SAIGA_EXIT_ERROR(what +
                         "requiredMargin must be finite and not negative, prefetchRadius at least requiredMargin");
    if (!std::isfinite(c.maxPushSpeed) || c.maxPushSpeed < 0)
        SAIGA_EXIT_ERROR(what + "maxPushSpeed must be finite and not negative");
}

}  // namespace Engine
}  // namespace Saiga
