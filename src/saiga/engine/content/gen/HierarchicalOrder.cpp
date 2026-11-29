/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/engine/content/gen/HierarchicalOrder.h"

#include "saiga/core/util/assert.h"
#include "saiga/engine/content/gen/IntNoise.h"

namespace Saiga
{
namespace Engine
{
void hierarchicalCell(uint64_t seed, uint32_t counter, int32_t bits, int32_t& i, int32_t& j)
{
    SAIGA_ASSERT(bits >= 0 && bits <= 15, "hierarchicalCell: bits must be in 0..15");
    SAIGA_ASSERT(uint64_t(counter) < (uint64_t(1) << (2 * bits)), "hierarchicalCell: the counter is beyond 4^bits");
    i               = 0;
    j               = 0;
    uint64_t prefix = 0;
    for (int32_t k = 0; k < bits; ++k)
    {
        // Digit k of the counter (the least significant first) chooses the quadrant of subdivision k (the coarsest
        // first), scrambled per block
        const uint32_t a = (counter >> (2 * k)) & 3u;
        const uint32_t d = a ^ uint32_t(contentHash64(seed, uint64_t(k), prefix, 0, 0) & 3u);
        i |= int32_t(d & 1u) << (bits - 1 - k);
        j |= int32_t(d >> 1) << (bits - 1 - k);
        prefix = prefix * 4 + d;
    }
}

}  // namespace Engine
}  // namespace Saiga
