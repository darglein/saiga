/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// HierarchicalOrder (docs/engine_design.md §10.4, §12.1; S27a, H2 of docs/stages/S27_far_content.plan.md): the
// hierarchical counter order of a generator slot. hierarchicalCell maps a candidate counter to a cell (i, j) of a
// 2^bits x 2^bits grid: the counter's base-4 digits, the least significant first, choose the quadrant of each
// subdivision from the coarsest to the finest, each digit XOR-scrambled with contentHash64(seed, k, prefix, 0, 0) & 3
// (prefix: the scrambled digits chosen so far). It is a bijection of [0, 4^bits), and every prefix [0, q * 4^k) of
// the counters holds exactly q cells of every block of the depth-k subdivision (stratified at every level), so the
// prefix counter < keptCount(v, slot, L) of a far level is a spatially even subset of the chunk. The order is content
// of a generator version (the counters name instances in hashes and tombstones): a new version adopts it. Integer only
// (content code, linted).

#pragma once

#include "saiga/export.h"

#include <cstdint>

namespace Saiga
{
namespace Engine
{
// bits in 0..15; counter < 4^bits (asserted); i, j in [0, 2^bits)
SAIGA_ENGINE_API void hierarchicalCell(uint64_t seed, uint32_t counter, int32_t bits, int32_t& i, int32_t& j);

}  // namespace Engine
}  // namespace Saiga
