/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// FarThinning (docs/engine_design.md §10.4, §12.1; S27a, H4 of docs/stages/S27_far_content.plan.md): the thinning curve
// of a generator slot, the content part of far thinning. Per far level L >= 1 a keep fraction in Q16 and a minimum
// fraction: kept(0) = n, kept(L) = max(min(n, ceil(n * minimumQ16 / 65536)), (kept(L - 1) * keepQ16[L - 1]) >> 16),
// constant beyond level kMaxFarLevels - 1 (the products in 64 bits: n <= 2^24 by the registration bound). The curve is
// the slowest thinning a game will show (it fixes which instances exist at each level); faster thinning is a render
// setting (FarContentSettings::levelRatio). A changed curve is a new generator version. Integer only (content code,
// linted).

#pragma once

#include <cstdint>

namespace Saiga
{
namespace Engine
{
// Far levels 0..kMaxFarLevels - 1 (9: the 512-chunk maximum of a space); the importance levels λ stay below the
// reserved flag values 14 and 15 of StaticInstance::flags
constexpr int32_t kMaxFarLevels = 10;

struct FarThinning
{
    uint32_t keepQ16[kMaxFarLevels - 1] = {};
    uint32_t minimumQ16                 = 0;
};

// The same keep fraction at every level
constexpr FarThinning farThinningUniform(uint32_t keepQ16, uint32_t minimumQ16)
{
    FarThinning t;
    for (int32_t l = 0; l < kMaxFarLevels - 1; ++l) t.keepQ16[l] = keepQ16;
    t.minimumQ16 = minimumQ16;
    return t;
}

// The default: very slow (keep 0.85 per level, at least 1/32 of the candidates)
constexpr FarThinning kDefaultFarThinning = farThinningUniform(55706, 2048);

// kept(level) of a slot with candidatesPerChunk n (level <= 0: n; beyond kMaxFarLevels - 1: the value there)
inline uint32_t farKeptCount(const FarThinning& t, uint32_t candidatesPerChunk, int32_t level)
{
    const uint64_t n = candidatesPerChunk;
    if (level <= 0 || n == 0) return candidatesPerChunk;
    const int32_t last = level < kMaxFarLevels - 1 ? level : kMaxFarLevels - 1;
    uint64_t minimum   = (n * uint64_t(t.minimumQ16) + 65535) >> 16;
    if (minimum > n) minimum = n;
    uint64_t kept = n;
    for (int32_t l = 1; l <= last; ++l)
    {
        const uint64_t next = (kept * uint64_t(t.keepQ16[l - 1])) >> 16;
        kept                = next > minimum ? next : minimum;
        if (kept > n) kept = n;
    }
    return uint32_t(kept);
}

}  // namespace Engine
}  // namespace Saiga
