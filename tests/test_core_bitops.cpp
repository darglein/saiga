/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The C++17 bit helpers of saiga/core/util/BitOps.h (S26b)

#include "saiga/core/util/BitOps.h"

#include "gtest/gtest.h"

#include <vector>

using namespace Saiga;

TEST(BitOps, CountTrailingZeros)
{
    EXPECT_EQ(countTrailingZeros64(1), 0);
    EXPECT_EQ(countTrailingZeros64(2), 1);
    EXPECT_EQ(countTrailingZeros64(uint64_t(1) << 31), 31);
    EXPECT_EQ(countTrailingZeros64(uint64_t(1) << 32), 32);
    EXPECT_EQ(countTrailingZeros64(uint64_t(1) << 63), 63);
    EXPECT_EQ(countTrailingZeros64(~uint64_t(0)), 0);
    EXPECT_EQ(countTrailingZeros64(0xFF00000000000000ull), 56);
    for (int i = 0; i < 64; ++i) EXPECT_EQ(countTrailingZeros64((uint64_t(1) << i) | (uint64_t(1) << 63)), i);
}

TEST(BitOps, PopCount)
{
    EXPECT_EQ(popCount64(0), 0);
    EXPECT_EQ(popCount64(1), 1);
    EXPECT_EQ(popCount64(uint64_t(1) << 63), 1);
    EXPECT_EQ(popCount64(~uint64_t(0)), 64);
    EXPECT_EQ(popCount64(0x5555555555555555ull), 32);
    EXPECT_EQ(popCount64(0x8000000100000001ull), 3);
    uint64_t x = 0;
    for (int i = 0; i < 64; i += 3)
    {
        x |= uint64_t(1) << i;
        EXPECT_EQ(popCount64(x), i / 3 + 1);
    }
}

TEST(BitOps, ForEachSetBitVisitsAscending)
{
    std::vector<int> seen;
    forEachSetBit64(0, [&](int b) { seen.push_back(b); });
    EXPECT_TRUE(seen.empty());
    forEachSetBit64(0x8000000000000005ull, [&](int b) { seen.push_back(b); });
    EXPECT_EQ(seen, (std::vector<int>{0, 2, 63}));
    seen.clear();
    forEachSetBit64(~uint64_t(0), [&](int b) { seen.push_back(b); });
    ASSERT_EQ(seen.size(), 64u);
    for (int i = 0; i < 64; ++i) EXPECT_EQ(seen[size_t(i)], i);
}
