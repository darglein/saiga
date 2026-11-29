/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/engine/content/GeneratorList.h"

#include "saiga/core/util/assert.h"
#include "saiga/engine/content/gen/FarThinning.h"
#include "saiga/engine/content/gen/FlatGenerator.h"
#include "saiga/engine/core/Hash.h"
#include "saiga/engine/world/SpaceTemplate.h"

#include <algorithm>
#include <set>

namespace Saiga
{
namespace Engine
{
void GeneratorList::add(GeneratorId id, std::shared_ptr<const Generator> generator)
{
    if (!generator) SAIGA_EXIT_ERROR("WorldSetup::generators: generator " + std::to_string(id) + " is null");
    const std::string name = generator->name() ? generator->name() : "";
    if (name.empty()) SAIGA_EXIT_ERROR("WorldSetup::generators: generator " + std::to_string(id) + " has no name");
    if (byId.count(id))
        SAIGA_EXIT_ERROR("WorldSetup::generators: the generator ID " + std::to_string(id) + " of '" + name +
                         "' is used by '" + byId.at(id).generator->name() + "'" +
                         (id == 0 ? " (0 is the engine's FlatGenerator)" : ""));
    if (findByName(name))
        SAIGA_EXIT_ERROR("WorldSetup::generators: the generator name '" + name + "' is registered twice");
    Entry e;
    e.id         = id;
    e.slots      = generator->slots();
    e.farHash    = farThinningHash(*generator, uint32_t(e.slots.size()));
    e.retirement = generator->retirement();
    e.generator  = std::move(generator);
    byId[id]     = std::move(e);
}

const GeneratorList::Entry* GeneratorList::find(GeneratorId id) const
{
    auto it = byId.find(id);
    return it == byId.end() ? nullptr : &it->second;
}

const GeneratorList::Entry* GeneratorList::findByName(const std::string& name) const
{
    for (const auto& [id, e] : byId)
        if (name == e.generator->name()) return &e;
    return nullptr;
}

std::vector<const GeneratorList::Entry*> GeneratorList::byName() const
{
    std::vector<const Entry*> out;
    for (const auto& [id, e] : byId) out.push_back(&e);
    std::sort(out.begin(), out.end(),
              [](const Entry* a, const Entry* b) { return std::string(a->generator->name()) < b->generator->name(); });
    return out;
}

void GeneratorList::validate(const std::vector<SpaceTemplate>& templates) const
{
    for (const auto& [id, e] : byId)
    {
        const Generator& g     = *e.generator;
        const std::string what = "generator '" + std::string(g.name()) + "': ";
        if (e.slots.size() > 200)
            SAIGA_EXIT_ERROR(what + std::to_string(e.slots.size()) +
                             " slots (at most 200; slot values 200-255 are reserved for engine keys)");
        // S27d (H16): the retirement
        const GeneratorRetirement& r = e.retirement;
        if (r.storeBelow == 0 ? r.callableFrom != 1
                              : (r.callableFrom < 1 || r.callableFrom > r.storeBelow || r.storeBelow > g.version()))
            SAIGA_EXIT_ERROR(what + "retirement storeBelow " + std::to_string(r.storeBelow) + ", callableFrom " +
                             std::to_string(r.callableFrom) + " (needs 1 <= callableFrom <= storeBelow <= version " +
                             std::to_string(g.version()) + ", or storeBelow 0 and callableFrom 1)");
        if (r.storeBelow > 0 && g.legacyTerrain())
            SAIGA_EXIT_ERROR(what + "a legacyTerrain generator retires no versions (it has no placement)");
        if (g.legacyTerrain() && !e.slots.empty())
            SAIGA_EXIT_ERROR(what + "a legacyTerrain generator has no slots (it writes no generation state)");
        std::set<std::string> names;
        for (uint32_t s = 0; s < uint32_t(e.slots.size()); ++s)
        {
            const GeneratorSlot& slot = e.slots[s];
            const std::string sw      = what + "slot '" + slot.name + "': ";
            if (slot.name.empty()) SAIGA_EXIT_ERROR(what + "slot " + std::to_string(s) + " has no name");
            if (!names.insert(slot.name).second) SAIGA_EXIT_ERROR(sw + "the slot name is used twice");
            const uint32_t edit = slot.flags & (ReSnapOnEdit | TombstoneOnEdit);
            if (edit != ReSnapOnEdit && edit != TombstoneOnEdit)
                SAIGA_EXIT_ERROR(sw + "exactly one of ReSnapOnEdit and TombstoneOnEdit");
            const uint32_t n = g.candidatesPerChunk(s);
            if (n > (uint32_t(1) << 24))
                SAIGA_EXIT_ERROR(sw + "candidatesPerChunk " + std::to_string(n) + " is above 2^24");
            // S27a (H3): per version, the levels of a far node
            for (uint32_t v = 1; v <= g.version(); ++v)
            {
                const std::string vw = sw + "version " + std::to_string(v) + ": ";
                if (g.keptCount(uint16_t(v), s, 0) != n)
                    SAIGA_EXIT_ERROR(vw +
                                     "keptCount(version, slot, 0) = " + std::to_string(g.keptCount(uint16_t(v), s, 0)) +
                                     " differs from candidatesPerChunk = " + std::to_string(n));
                for (int level = 1; level < kMaxFarLevels; ++level)
                    if (g.keptCount(uint16_t(v), s, level) > g.keptCount(uint16_t(v), s, level - 1))
                        SAIGA_EXIT_ERROR(vw + "keptCount increases at level " + std::to_string(level));
            }
        }
    }
    const std::vector<SpaceTemplate> defaults(1);
    const std::vector<SpaceTemplate>& list = templates.empty() ? defaults : templates;
    for (const SpaceTemplate& t : list)
        if (!find(t.generator))
            SAIGA_EXIT_ERROR("space template '" + t.name + "': the generator " + std::to_string(t.generator) +
                             " is not registered (WorldSetup::generators)");
}

uint64_t farThinningHash(const Generator& g, uint32_t slotCount, uint32_t upTo)
{
    const uint32_t last = upTo == 0 ? g.version() : std::min<uint32_t>(upTo, g.version());
    Hasher h(fnv1a64("saiga.far.thinning.v1"));
    h.addString(g.name() ? g.name() : "");
    h.addU32(last).addU32(slotCount);
    for (uint32_t v = 1; v <= last; ++v)
        for (uint32_t s = 0; s < slotCount; ++s)
            for (int level = 0; level < kMaxFarLevels; ++level) h.addU32(g.keptCount(uint16_t(v), s, level));
    return h.value();
}

uint64_t farThinningRangeHash(const Generator& g, uint32_t slotCount, uint16_t first, uint16_t last)
{
    Hasher h(fnv1a64("saiga.far.thinning.range.v1"));
    h.addString(g.name() ? g.name() : "");
    h.addU32(first).addU32(last).addU32(slotCount);
    for (uint32_t v = first; v <= last; ++v)
        for (uint32_t s = 0; s < slotCount; ++s)
            for (int level = 0; level < kMaxFarLevels; ++level) h.addU32(g.keptCount(uint16_t(v), s, level));
    return h.value();
}

GeneratorList makeGeneratorList(void (*games)(GeneratorList&), const std::vector<SpaceTemplate>& templates)
{
    GeneratorList list;
    list.add(0, std::make_shared<FlatGenerator>());
    if (games) games(list);
    list.validate(templates);
    return list;
}

}  // namespace Engine
}  // namespace Saiga
