/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// GeneratorList (docs/engine_design.md §7.9, §12.1, R-REG-1; S23a): the content generators of a world by GeneratorId.
// The engine registers FlatGenerator as 0, then WorldSetup::generators adds the game's. makeGeneratorList runs the
// registration checks (SAIGA_EXIT_ERROR in every build).

#pragma once

#include "saiga/engine/content/Generator.h"
#include "saiga/engine/ecs/Ids.h"
#include "saiga/export.h"

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace Saiga
{
namespace Engine
{
struct SpaceTemplate;

class SAIGA_ENGINE_API GeneratorList
{
   public:
    // Held by shared_ptr so streaming-pool jobs can keep a generator alive (D8: jobs never capture the World)
    void add(GeneratorId id, std::shared_ptr<const Generator> generator);

    struct Entry
    {
        GeneratorId id = 0;
        std::shared_ptr<const Generator> generator;
        // The slot table at registration (slots() is called once)
        std::vector<GeneratorSlot> slots;
        // S27a (H4): FNV-1a 64 seeded "saiga.far.thinning.v1" over the name and every keptCount(v, s, L) of the
        // versions 1..version(), the slots and the levels 0..kMaxFarLevels - 1 (the far cache key; S27b's handshake)
        uint64_t farHash = 0;
        // S27d: retirement() at registration
        GeneratorRetirement retirement;
    };
    // Null if not registered
    const Entry* find(GeneratorId id) const;
    const Entry* findByName(const std::string& name) const;
    // By ID
    const std::map<GeneratorId, Entry>& entries() const { return byId; }
    // The registered generators in name order (saves, messages)
    std::vector<const Entry*> byName() const;

    // The registration checks (every build, SAIGA_EXIT_ERROR): at most 200 slots, candidatesPerChunk <= 2^24, unique
    // slot names, exactly one of ReSnapOnEdit / TombstoneOnEdit per slot, per version 1..version() keptCount(v, slot,
    // 0) == candidatesPerChunk and non-increasing over the levels 0..kMaxFarLevels - 1 (S27a), unique names and IDs
    // (add), a legacyTerrain generator without slots, every template's generator registered; S27d: the retirement
    // (callableFrom <= storeBelow <= version(), or storeBelow 0 and callableFrom 1)
    void validate(const std::vector<SpaceTemplate>& templates) const;

   private:
    std::map<GeneratorId, Entry> byId;
};

// The far hash of a generator with its slot table (GeneratorList::Entry::farHash): the thinning of the versions 1 ..
// upTo (0: the generator's version). A committed hash entry bounds it by its placement version, so a new version does
// not change the hashes of the released ones
SAIGA_ENGINE_API uint64_t farThinningHash(const Generator& generator, uint32_t slotCount, uint32_t upTo = 0);
// S27b: the far hash of the placement versions first..last and the first slotCount slots (FNV-1a 64 seeded
// "saiga.far.thinning.range.v1" over the name, first, last, slotCount and every keptCount(v, s, L)): the generation
// info's far hash over a world's pinned..current versions and the host's slots (a client of a newer build compares
// the versions the host's world uses)
SAIGA_ENGINE_API uint64_t farThinningRangeHash(const Generator& generator, uint32_t slotCount, uint16_t first,
                                               uint16_t last);

// FlatGenerator as 0, then the game's generators (null: none); validated against the templates
SAIGA_ENGINE_API GeneratorList makeGeneratorList(void (*games)(GeneratorList&),
                                                 const std::vector<SpaceTemplate>& templates);

}  // namespace Engine
}  // namespace Saiga
