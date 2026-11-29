/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// Far generation (docs/engine_design.md §10.4, §12.1; S27a, H8 of docs/stages/S27_far_content.plan.md): the tier-1
// candidates of a chunk without its chunk base. evaluateCandidate is the one code path of a candidate (the generator's
// candidate, the bounds check, the exclusion, the surface y): with the chunk's base heights (full generation,
// generateChunkPlacement) or without (far: the four corner samples of the candidate's base cell through composedHeight,
// the values the base holds), so a far band equals the full chunk's instances of the same counters field by field.
// generateFarBand evaluates the counters [begin, end) of one slot. Pure and thread safe; integer only (content code,
// linted).

#pragma once

#include "saiga/engine/content/ChunkContent.h"
#include "saiga/engine/content/gen/ChunkGeneration.h"
#include "saiga/export.h"

#include <cstdint>
#include <vector>

namespace Saiga
{
namespace Engine
{
// The instance of a candidate (false: none, outside every exclusion check or rejected by the generator). base: the
// chunk's base (its heights) or null (far: composed heights at the cell corners; an enclosed space: y = 0). A
// candidate outside its chunk stops the program (every build)
SAIGA_ENGINE_API bool evaluateCandidate(const ChunkInputs& in, const ChunkId& chunk, uint16_t version, uint32_t slot,
                                        uint32_t counter, const ChunkBase* base, TierOneInstance& out);
// The instances of the counters [begin, end) of a slot in counter order, appended to out
SAIGA_ENGINE_API void generateFarBand(const ChunkInputs& in, const ChunkId& chunk, uint16_t version, uint32_t slot,
                                      uint32_t begin, uint32_t end, std::vector<TierOneInstance>& out);

}  // namespace Engine
}  // namespace Saiga
