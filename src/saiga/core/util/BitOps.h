/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include <cstdint>

#if defined(_MSC_VER) && !defined(__clang__)
#    include <intrin.h>
#endif

namespace Saiga
{
// Bit helpers for C++17 (std::countr_zero and std::popcount are C++20)

// The index of the lowest set bit; x must not be 0
inline int countTrailingZeros64(uint64_t x)
{
#if defined(_MSC_VER) && !defined(__clang__)
#    if defined(_M_X64) || defined(_M_ARM64)
    unsigned long index;
    _BitScanForward64(&index, x);
    return int(index);
#    else
    unsigned long index;
    if (_BitScanForward(&index, uint32_t(x))) return int(index);
    _BitScanForward(&index, uint32_t(x >> 32));
    return int(index) + 32;
#    endif
#else
    return __builtin_ctzll(x);
#endif
}

// The number of set bits
inline int popCount64(uint64_t x)
{
#if defined(_MSC_VER) && !defined(__clang__)
    // __popcnt64 needs POPCNT (not guaranteed on every x64 CPU without /arch): the portable form
    x = x - ((x >> 1) & 0x5555555555555555ull);
    x = (x & 0x3333333333333333ull) + ((x >> 2) & 0x3333333333333333ull);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0Full;
    return int((x * 0x0101010101010101ull) >> 56);
#else
    return __builtin_popcountll(x);
#endif
}

// Calls fn(index) for every set bit of x, lowest first
template <class F>
inline void forEachSetBit64(uint64_t x, F&& fn)
{
    while (x)
    {
        fn(countTrailingZeros64(x));
        x &= x - 1;
    }
}

}  // namespace Saiga
