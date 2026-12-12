/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// parseSave: the sections of a save blob (SaveFormat.h), checked for structure.

#include "saiga/engine/save/SaveReader.h"

#include "saiga/engine/content/ChunkRecords.h"
#include "saiga/engine/ecs/Registry.h"
#include "saiga/engine/net/WireFormat.h"
#include "saiga/engine/save/EntityGroup.h"
#include "saiga/engine/save/SaveFormat.h"
#include "saiga/engine/terrain/TerrainDeltaCodec.h"

#include <cmath>
#include <cstring>
#include <tuple>
#include <utility>

namespace Saiga
{
namespace Engine
{
namespace
{
bool readBlocks(BinaryReader& r, size_t base, const SchemaTable& schema, SchemaKind kind,
                std::vector<ParsedSave::Block>& out, std::string& error)
{
    uint32_t n = 0;
    r.read(n);
    if (r.ok() && n > schema.types.size())
    {
        error = "more value blocks than schema types";
        return false;
    }
    std::vector<bool> seen(schema.types.size(), false);
    for (uint32_t i = 0; i < n && r.ok(); ++i)
    {
        ParsedSave::Block b;
        uint64_t length = 0;
        r.read(b.schemaIndex);
        r.read(b.count);
        r.read(length);
        if (!r.ok()) break;
        if (b.schemaIndex >= schema.types.size() || schema.types[b.schemaIndex].kind != kind)
        {
            error = "a value block names schema entry " + std::to_string(b.schemaIndex) + ", which is not a " +
                    (kind == SchemaKind::Component ? "component" : "event");
            return false;
        }
        if (seen[b.schemaIndex])
        {
            error = "two value blocks of " + schema.types[b.schemaIndex].name;
            return false;
        }
        seen[b.schemaIndex] = true;
        b.begin             = base + r.position();
        if (!r.skip(length)) break;
        b.end = base + r.position();
        // Every value takes at least one byte (components at least their 4-byte index)
        if (b.count > uint64_t(b.end - b.begin) && (kind == SchemaKind::Component || b.count > kMaxEmptyElements))
        {
            error = "a value block of " + schema.types[b.schemaIndex].name + " has more values than bytes";
            return false;
        }
        out.push_back(b);
    }
    if (!r.ok())
    {
        if (error.empty()) error = r.error();
        return false;
    }
    if (!r.atEnd())
    {
        error = "bytes left over after the value blocks";
        return false;
    }
    return true;
}
}  // namespace

bool parseTerrainSection(const uint8_t* data, size_t size, uint32_t version, TerrainSection& out, std::string& error)
{
    out = TerrainSection();
    if (version != kTerrainSectionVersion)
    {
        error = "unknown version " + std::to_string(version);
        return false;
    }
    BinaryReader r(data, size);
    auto fail = [&](const std::string& m)
    {
        error = m;
        return false;
    };
    uint32_t spaceCount = 0;
    r.read(spaceCount);
    // Each space takes at least 9 bytes
    if (!r.ok() || spaceCount == 0 || spaceCount > 65536 || uint64_t(spaceCount) * 9 > r.remaining())
        return fail("the space count " + std::to_string(spaceCount) + " does not fit into the section");
    out.spaces.resize(spaceCount);
    std::vector<int32_t> scratch;
    for (uint32_t si = 0; si < spaceCount; ++si)
    {
        TerrainSection::Space& sp = out.spaces[si];
        r.read(sp.space);
        r.read(sp.spacing);
        r.read(sp.N);
        uint32_t chunks = 0;
        r.read(chunks);
        if (!r.ok()) return fail(r.error());
        const std::string where = "space " + std::to_string(sp.space);
        if (si > 0 && sp.space <= out.spaces[si - 1].space) return fail(where + ": the spaces are not ascending");
        if (sp.spacing != 1 && sp.spacing != 2)
            return fail(where + ": the base spacing " + std::to_string(sp.spacing) + " is not 1 or 2");
        if (sp.N != 256 / sp.spacing + 1)
            return fail(where + ": N " + std::to_string(sp.N) + " does not match the base spacing");
        // Each chunk takes at least 13 bytes
        if (chunks == 0 || uint64_t(chunks) * 13 > r.remaining())
            return fail(where + ": the chunk count " + std::to_string(chunks) + " does not fit into the section");
        sp.chunks.resize(chunks);
        const size_t count = size_t(sp.N) * sp.N;
        for (uint32_t ci = 0; ci < chunks; ++ci)
        {
            TerrainSection::Chunk& c = sp.chunks[ci];
            uint8_t flags            = 0;
            r.read(c.x);
            r.read(c.z);
            r.read(c.sequence);
            r.read(flags);
            if (!r.ok()) return fail(r.error());
            const std::string at = where + " chunk (" + std::to_string(c.x) + ", " + std::to_string(c.z) + ")";
            if (ci > 0 && std::tie(c.x, c.z) <= std::tie(sp.chunks[ci - 1].x, sp.chunks[ci - 1].z))
                return fail(at + ": the chunks are not in ascending ChunkId order");
            if (c.sequence == 0) return fail(at + ": sequence 0");
            if (flags & ~uint8_t(1)) return fail(at + ": unknown flags " + std::to_string(flags));
            c.hasDeltas = (flags & 1) != 0;
            if (!c.hasDeltas) continue;
            uint64_t length = 0;
            r.read(length);
            if (!r.ok()) return fail(r.error());
            if (length > r.remaining()) return fail(at + ": the encoded deltas are longer than the section");
            c.deltas.resize(count);
            std::string e;
            if (!TerrainDeltaCodec::decode(data + r.position(), size_t(length), true, count, c.deltas.data(), &e))
                return fail(at + ": " + e);
            r.skip(length);
            bool any = false;
            for (int32_t v : c.deltas) any = any || v != 0;
            if (!any) return fail(at + ": deltas present but all zero");
        }
    }
    if (!r.atEnd()) return fail("bytes left over");
    return true;
}

bool parseGenerationSection(BinaryReader& r, uint32_t version, GenerationSection& out, std::string& error)
{
    out = GenerationSection();
    if (version != kGenerationSectionVersion)
    {
        error = "unknown version " + std::to_string(version);
        return false;
    }
    auto count = [&](uint32_t n, uint64_t minBytes, const char* what)
    {
        if (n > 65535 || uint64_t(n) * minBytes > r.remaining())
        {
            error = std::string("the ") + what + " count " + std::to_string(n) + " is above 65535 or does not fit";
            return false;
        }
        return true;
    };
    r.read(out.seed);
    uint32_t templates = 0;
    r.read(templates);
    if (!r.ok() || !count(templates, 8, "template")) return false;
    out.templateGenerators.resize(templates);
    for (uint32_t i = 0; i < templates && r.ok(); ++i) r.read(out.templateGenerators[i]);
    uint32_t generators = 0;
    r.read(generators);
    if (!r.ok() || !count(generators, 14, "generator")) return false;
    out.generators.resize(generators);
    for (uint32_t i = 0; i < generators && r.ok(); ++i)
    {
        GenerationSection::Generator& g = out.generators[i];
        r.read(g.name);
        r.read(g.pinned);
        r.read(g.current);
        uint16_t slots = 0;
        r.read(slots);
        if (!r.ok() || !count(slots, 12, "slot")) return false;
        g.slots.resize(slots);
        for (uint16_t k = 0; k < slots && r.ok(); ++k)
        {
            r.read(g.slots[k].name);
            r.read(g.slots[k].flags);
        }
        if (r.ok() && i > 0 && !(out.generators[i - 1].name < g.name))
        {
            error = "the generators are not in name order";
            return false;
        }
    }
    r.read(out.spaceCount);
    r.read(out.combinedHash);
    if (!r.ok()) return false;
    if (out.spaceCount == 0 || out.spaceCount > 65535)
    {
        error = "the space count " + std::to_string(out.spaceCount) + " is not in 1..65535";
        return false;
    }
    if (r.remaining() != 0)
    {
        error = std::to_string(r.remaining()) + " bytes left over";
        return false;
    }
    return true;
}

bool parseStoredBaseSection(const uint8_t* data, size_t size, uint32_t version, StoredBaseSection& out,
                            std::string& error)
{
    out = StoredBaseSection();
    if (version != kStoredBaseSectionVersion)
    {
        error = "BASE: unknown version " + std::to_string(version);
        return false;
    }
    WireReader r(data, size);
    const uint32_t spaces = r.u32();
    if (!r.ok || spaces == 0 || spaces > 65535 || uint64_t(spaces) * 6 > r.remaining())
    {
        error = "BASE: the space count is not in 1..65535 or does not fit";
        return false;
    }
    out.spaces.resize(spaces);
    for (uint32_t si = 0; si < spaces; ++si)
    {
        StoredBaseSection::Space& sp = out.spaces[si];
        sp.space                     = r.u16();
        const uint32_t n             = r.u32();
        if (!r.ok || (si > 0 && sp.space <= out.spaces[si - 1].space) || n == 0 || uint64_t(n) * 12 > r.remaining())
        {
            error =
                "BASE: space " + std::to_string(sp.space) + ": not ascending, or the chunk count is 0 or does not fit";
            return false;
        }
        sp.chunks.resize(n);
        for (uint32_t k = 0; k < n; ++k)
        {
            StoredBaseSection::Chunk& c = sp.chunks[k];
            c.x                         = r.i32();
            c.z                         = r.i32();
            const uint32_t length       = r.u32();
            const uint8_t* bytes        = r.bytes(length);
            if (!r.ok || length == 0)
            {
                error = "BASE: space " + std::to_string(sp.space) + ": a chunk does not fit";
                return false;
            }
            if (k > 0 && !(std::make_pair(sp.chunks[k - 1].x, sp.chunks[k - 1].z) < std::make_pair(c.x, c.z)))
            {
                error = "BASE: space " + std::to_string(sp.space) + ": the chunks are not ascending and unique";
                return false;
            }
            c.frame.assign(bytes, bytes + length);
        }
    }
    if (!r.atEnd())
    {
        error = "BASE: bytes left over";
        return false;
    }
    return true;
}

bool parsePieceSection(const uint8_t* data, size_t size, uint32_t version, PieceSection& out, std::string& error)
{
    out = PieceSection();
    if (version != kPieceSectionVersion)
    {
        error = "PIEC: format version " + std::to_string(version);
        return false;
    }
    BinaryReader r(data, size);
    auto fail = [&](const std::string& m)
    {
        error = "PIEC: " + m;
        return false;
    };
    std::string e;
    if (!readPieceTypeTable(r, out.types, e)) return fail(e);
    uint32_t spaces = 0;
    r.read(spaces);
    if (!r.ok()) return fail(r.error());
    if (spaces > 65536) return fail(std::to_string(spaces) + " spaces");
    int64_t lastSpace = -1;
    for (uint32_t si = 0; si < spaces; ++si)
    {
        SpaceId space   = 0;
        uint32_t chunks = 0;
        r.read(space);
        r.read(chunks);
        if (!r.ok()) return fail(r.error());
        if (int64_t(space) <= lastSpace) return fail("the spaces must ascend");
        lastSpace = space;
        if (chunks == 0 || chunks > r.remaining() / 20)
            return fail("space " + std::to_string(space) + ": " + std::to_string(chunks) + " chunks");
        for (uint32_t k = 0; k < chunks; ++k)
        {
            PieceSection::Chunk c;
            c.chunk.space = space;
            r.read(c.chunk.x);
            r.read(c.chunk.z);
            if (!r.ok()) return fail(r.error());
            if (!out.chunks.empty() && !(out.chunks.back().chunk < c.chunk)) return fail("the chunks must ascend");
            const std::string where = "space " + std::to_string(space) + " chunk (" + std::to_string(c.chunk.x) + ", " +
                                      std::to_string(c.chunk.z) + "): ";
            if (!decodeChunkPieces(r, c.pieces, e)) return fail(where + e);
            for (const PlacedPiece& q : c.pieces.pieces.placed)
                if (q.type >= out.types.size()) return fail(where + "a type code beyond the type table");
            out.chunks.push_back(std::move(c));
        }
    }
    if (!r.atEnd()) return fail(std::to_string(r.remaining()) + " bytes left over");
    return true;
}

bool parseChunkRecordSection(BinaryReader& r, uint32_t version, ChunkRecordSection& out, std::string& error)
{
    out = ChunkRecordSection();
    if (version != 1 && version != kChunkRecordSectionVersion)
    {
        error = "unknown version " + std::to_string(version);
        return false;
    }
    // The smallest record: x, z, version, stamped (and the tombstone count from format 2)
    const uint64_t recordBytes = version >= 2 ? 15 : 11;
    uint32_t spaces            = 0;
    r.read(spaces);
    if (!r.ok()) return false;
    if (spaces == 0 || spaces > 65535 || uint64_t(spaces) * 6 > r.remaining())
    {
        error = "the space count " + std::to_string(spaces) + " is not in 1..65535 or does not fit";
        return false;
    }
    out.spaces.resize(spaces);
    for (uint32_t si = 0; si < spaces && r.ok(); ++si)
    {
        ChunkRecordSection::Space& sp = out.spaces[si];
        r.read(sp.space);
        uint32_t n = 0;
        r.read(n);
        if (!r.ok()) break;
        if (si > 0 && sp.space <= out.spaces[si - 1].space)
        {
            error = "the spaces are not ascending";
            return false;
        }
        if (n == 0 || uint64_t(n) * recordBytes > r.remaining())
        {
            error = "space " + std::to_string(sp.space) + ": the record count " + std::to_string(n) +
                    " is 0 or does not fit";
            return false;
        }
        sp.records.resize(n);
        for (uint32_t k = 0; k < n && r.ok(); ++k)
        {
            ChunkRecordSection::Record& rec = sp.records[k];
            uint8_t stamped                 = 0;
            r.read(rec.x);
            r.read(rec.z);
            r.read(rec.placementVersion);
            r.read(stamped);
            if (!r.ok()) break;
            if (stamped > 1)
            {
                error = "space " + std::to_string(sp.space) + ": a stamped flag of " + std::to_string(stamped);
                return false;
            }
            rec.stamped = stamped == 1;
            if (version >= 2)
            {
                uint32_t keys = 0;
                r.read(keys);
                if (!r.ok()) break;
                if (uint64_t(keys) * 5 > r.remaining())
                {
                    error = "space " + std::to_string(sp.space) + ": a tombstone count of " + std::to_string(keys) +
                            " does not fit";
                    return false;
                }
                // The cap of every record (S26, D14): a loaded record must fit a chunk snapshot, or it could never be
                // synchronized to a client
                if (keys > kMaxChunkTombstones)
                {
                    error = "space " + std::to_string(sp.space) + ": a tombstone count of " + std::to_string(keys) +
                            " exceeds the cap of " + std::to_string(kMaxChunkTombstones);
                    return false;
                }
                rec.tombstones.resize(keys);
                for (InstanceKey& key : rec.tombstones)
                {
                    uint8_t slot = 0;
                    r.read(slot);
                    r.read(key.counter);
                    key.generatorSlot = slot;
                }
                if (!r.ok()) break;
            }
            if (k > 0 && !(std::tie(sp.records[k - 1].x, sp.records[k - 1].z) < std::tie(rec.x, rec.z)))
            {
                error = "space " + std::to_string(sp.space) + ": the chunks are not in ChunkId order";
                return false;
            }
        }
    }
    if (!r.ok()) return false;
    if (r.remaining() != 0)
    {
        error = std::to_string(r.remaining()) + " bytes left over";
        return false;
    }
    return true;
}

bool parseSpaceTable(BinaryReader& r, uint32_t version, SpaceTable& out, std::string& error)
{
    out = SpaceTable();
    if (version != kSpaceTableVersion)
    {
        error = "unknown version " + std::to_string(version);
        return false;
    }
    uint32_t n = 0;
    r.read(n);
    if (!r.ok()) return false;
    // Each row takes at least 5 bytes (an empty name's length and the kind)
    if (n == 0 || n > 65535 || uint64_t(n) * 5 > r.remaining())
    {
        error = "the space count " + std::to_string(n) + " is not in 1..65535 or does not fit into the section";
        return false;
    }
    out.rows.resize(n);
    for (uint32_t i = 0; i < n && r.ok(); ++i)
    {
        uint32_t length = 0;
        r.read(length);
        if (!r.ok()) break;
        if (length > 256 || length > r.remaining())
        {
            error = "space " + std::to_string(i) + ": a name of " + std::to_string(length) + " bytes";
            return false;
        }
        std::string& name = out.rows[i].name;
        name.resize(length);
        for (uint32_t k = 0; k < length; ++k)
        {
            uint8_t c = 0;
            r.read(c);
            name[k] = char(c);
        }
        uint8_t kind = 0;
        r.read(kind);
        if (r.ok() && kind > uint8_t(SpaceKind::Enclosed))
        {
            error = "space " + std::to_string(i) + ": the unknown kind " + std::to_string(kind);
            return false;
        }
        out.rows[i].kind = SpaceKind(kind);
    }
    if (!r.ok()) return false;
    if (!r.atEnd())
    {
        error = "bytes left over";
        return false;
    }
    return true;
}

bool parseSave(const std::vector<uint8_t>& data, ParsedSave& out, std::string& error)
{
    out = ParsedSave();
    if (data.size() < 8 || std::memcmp(data.data(), kSaveMagic, 4) != 0)
    {
        error = "not a world save (no SGWS header)";
        return false;
    }
    BinaryReader top(data.data() + 4, data.size() - 4);
    uint32_t format = 0;
    top.read(format);
    if (format != kSaveFormatVersion)
    {
        error = "save format version " + std::to_string(format) + " (this build reads version " +
                std::to_string(kSaveFormatVersion) + ")";
        return false;
    }
    // The order table (D7): an optional entry whose tag is not the next section is absent
    constexpr size_t kEntries = sizeof(kSaveSections) / sizeof(kSaveSections[0]);
    size_t next               = 0;
    while (next < kEntries)
    {
        // The blob may end only when every remaining entry is optional
        bool requiredLeft = false;
        for (size_t i = next; i < kEntries; ++i) requiredLeft = requiredLeft || !kSaveSections[i].optional;
        if (top.atEnd() && !requiredLeft) break;
        uint32_t tag    = 0;
        uint64_t length = 0;
        top.read(tag);
        top.read(length);
        if (!top.ok())
        {
            error = "truncated save: " + top.error();
            return false;
        }
        // The candidates: the next entry and the optional ones after it, up to the first required one
        size_t found = kEntries;
        std::string expected;
        for (size_t i = next; i < kEntries; ++i)
        {
            expected += (expected.empty() ? "" : " or ") + tagName(kSaveSections[i].tag);
            if (kSaveSections[i].tag == tag)
            {
                found = i;
                break;
            }
            if (!kSaveSections[i].optional) break;
        }
        if (found == kEntries)
        {
            error = "unexpected section " + tagName(tag) + " (expected " + expected + ")";
            return false;
        }
        next                         = found + 1;
        const SaveSectionEntry entry = kSaveSections[found];
        if (length > top.remaining())
        {
            error = "section " + tagName(tag) + " is longer than the save";
            return false;
        }
        const size_t base = 4 + top.position();
        BinaryReader r(data.data() + base, size_t(length));
        top.skip(length);
        std::string sectionError;
        bool ok          = true;
        uint32_t version = 0;
        if (entry.optional)
        {
            r.read(version);
            if (r.ok() && (version == 0 || version > entry.maxVersion))
            {
                error = tagName(tag) + ": section format version " + std::to_string(version) + " (this build reads " +
                        std::to_string(entry.maxVersion) + ")";
                return false;
            }
        }
        if (entry.optional)
        {
            // One case per optional entry: its parse function or its raw range (the recipe of the S21 plan)
            switch (tag)
            {
                case kTagSpaces:
                    out.spaces.emplace();
                    ok = r.ok() && parseSpaceTable(r, version, *out.spaces, sectionError);
                    break;
                case kTagGeneration:
                    out.generation.emplace();
                    ok = r.ok() && parseGenerationSection(r, version, *out.generation, sectionError);
                    break;
                case kTagChunkRecords:
                    out.chunkRecords.emplace();
                    ok = r.ok() && parseChunkRecordSection(r, version, *out.chunkRecords, sectionError);
                    break;
                case kTagTerrain:
                    // A raw range, decoded by the loader's own pass (parseTerrainSection) before the commit
                    {
                        // (Assigned, not emplaced: Clang treats the nested aggregate with member initializers as not
                        // default-constructible inside std::optional)
                        ParsedSave::Range range;
                        range.version = version;
                        range.begin   = base + r.position();
                        range.end     = base + size_t(length);
                        out.terrain   = range;
                        ok            = r.ok() && r.skip(r.remaining());
                        break;
                    }
                case kTagStoredBases:
                    // S27d: a raw range, parsed by the loader (parseStoredBaseSection) and diffSaves
                    {
                        ParsedSave::Range range;
                        range.version   = version;
                        range.begin     = base + r.position();
                        range.end       = base + size_t(length);
                        out.storedBases = range;
                        ok              = r.ok() && r.skip(r.remaining());
                        break;
                    }
                case kTagPieces:
                    // S30: a raw range, parsed by the loader (parsePieceSection) and diffSaves
                    {
                        ParsedSave::Range range;
                        range.version = version;
                        range.begin   = base + r.position();
                        range.end     = base + size_t(length);
                        out.pieces    = range;
                        ok            = r.ok() && r.skip(r.remaining());
                        break;
                    }
                case kTagStoredGroups:
                    // S25: a raw range, parsed and checked by the loader (WorldLoader::stageStore) and diffSaves
                    {
                        ParsedSave::Range range;
                        range.version    = version;
                        range.begin      = base + r.position();
                        range.end        = base + size_t(length);
                        out.storedGroups = range;
                        ok               = r.ok() && r.skip(r.remaining());
                        break;
                    }
                default:
                    SAIGA_ASSERT(false, "parseSave: an optional section without a case");
                    break;
            }
        }
        else if (tag == kTagHeader)
        {
            r.read(out.engineVersion);
            r.read(out.stepsPerSecond);
            r.read(out.steps);
            r.read(out.time);
            if (r.ok() && (!std::isfinite(out.time) || !std::isfinite(out.stepsPerSecond) || out.stepsPerSecond <= 0))
            {
                error = "HEAD: the time and the step rate must be finite (and the step rate positive)";
                return false;
            }
        }
        else if (tag == kTagSchema)
            ok = out.schema.read(r, sectionError);
        else if (tag == kTagEntities)
        {
            uint32_t slots = 0;
            r.read(slots);
            // At most 2^24 slots (a few bytes per free slot in the save become a Transform each in memory)
            if (r.ok() && (slots == 0 || slots > (1u << 24) || uint64_t(slots - 1) * 6 > r.remaining()))
            {
                error = "ENTS: the slot table does not fit into the section";
                return false;
            }
            out.slots.resize(r.ok() ? slots : 0);
            for (uint32_t i = 1; i < slots && r.ok(); ++i)
            {
                ParsedSave::Slot& s = out.slots[i];
                r.read(s.generation);
                r.read(s.state);
                r.read(s.flags);
            }
            r.read(out.freeList);
        }
        else if (tag == kTagComponents)
            ok = readBlocks(r, base, out.schema, SchemaKind::Component, out.components, sectionError);
        else if (tag == kTagEvents)
            ok = readBlocks(r, base, out.schema, SchemaKind::Event, out.events, sectionError);
        else if (tag == kTagActions)
        {
            uint64_t n = 0;
            r.read(n);
            // Each action takes kActionBytes: peer (1), sequence (8), player (8), action (4), aim (24)
            constexpr uint64_t kActionBytes = 45;
            if (r.ok() && n > r.remaining() / kActionBytes)
            {
                error = "ACTN: more actions than bytes";
                return false;
            }
            for (uint64_t i = 0; i < n && r.ok(); ++i)
            {
                ParsedSave::Action a;
                r.read(a.peer);
                r.read(a.sequence);
                r.read(a.player);
                r.read(a.action);
                r.read(a.aim);
                out.actions.push_back(a);
            }
            r.read(out.actionSequence);
        }
        else if (tag == kTagState)
        {
            r.read(out.rngState);
            r.read(out.rngIncrement);
            r.read(out.persistentCounter);
            if (r.ok() && (out.rngIncrement & 1) == 0)
            {
                error = "STAT: the RNG increment must be odd";
                return false;
            }
        }
        if (!ok || !r.ok())
        {
            error = tagName(tag) + ": " + (sectionError.empty() ? r.error() : sectionError);
            return false;
        }
        if (!r.atEnd() && tag != kTagComponents && tag != kTagEvents && !entry.optional)
        {
            error = tagName(tag) + ": bytes left over";
            return false;
        }
    }
    if (!top.atEnd())
    {
        uint32_t tag = 0;
        top.read(tag);
        error = "unknown section " + tagName(tag) + " after the last one";
        return false;
    }
    return true;
}

bool parseStoredGroups(const uint8_t* data, size_t size, uint32_t version, const SchemaTable& schema,
                       StoredGroupsSection& out, std::string& error)
{
    out       = StoredGroupsSection();
    auto fail = [&](const std::string& m)
    {
        error = "EGRP: " + m;
        return false;
    };
    if (version != kStoredGroupsSectionVersion) return fail("version " + std::to_string(version));
    BinaryReader r(data, size);
    uint32_t extra = 0;
    r.read(extra);
    if (!r.ok() || extra > 65535) return fail("the table count does not fit");
    out.extraTables.resize(extra);
    for (uint32_t i = 0; i < extra; ++i)
    {
        std::string e;
        if (!out.extraTables[i].read(r, e)) return fail("table " + std::to_string(i + 1) + ": " + e);
    }
    auto tableTypes = [&](uint32_t t) { return t == 0 ? schema.types.size() : out.extraTables[t - 1].types.size(); };
    auto readGroup  = [&](StoredGroupsSection::Group& g, const std::string& where)
    {
        uint64_t length = 0;
        r.read(g.table);
        r.read(length);
        if (!r.ok() || length > r.remaining()) return fail(where + ": a group does not fit");
        if (g.table > extra) return fail(where + ": the table number " + std::to_string(g.table) + " is out of range");
        g.bytes.assign(data + r.position(), data + r.position() + length);
        r.skip(length);
        GroupForm f;
        std::string e;
        if (!parseGroupForm(g.bytes.data(), g.bytes.size(), tableTypes(g.table), f, e)) return fail(where + ": " + e);
        return true;
    };
    uint32_t chunks = 0;
    r.read(chunks);
    if (!r.ok() || uint64_t(chunks) * 14 > r.remaining()) return fail("the chunk count does not fit");
    out.chunks.resize(chunks);
    for (uint32_t i = 0; i < chunks; ++i)
    {
        StoredGroupsSection::Chunk& c = out.chunks[i];
        uint32_t groups               = 0;
        r.read(c.chunk.space);
        r.read(c.chunk.x);
        r.read(c.chunk.z);
        r.read(groups);
        const std::string where = "chunk (" + std::to_string(c.chunk.space) + ", " + std::to_string(c.chunk.x) + ", " +
                                  std::to_string(c.chunk.z) + ")";
        if (!r.ok() || groups == 0 || uint64_t(groups) * 12 > r.remaining())
            return fail(where + ": the group count does not fit");
        if (i > 0 && !(out.chunks[i - 1].chunk < c.chunk))
            return fail(where + ": the chunks are not sorted and unique");
        c.groups.resize(groups);
        for (StoredGroupsSection::Group& g : c.groups)
            if (!readGroup(g, where)) return false;
    }
    uint32_t spaces = 0;
    r.read(spaces);
    if (!r.ok() || uint64_t(spaces) * 3 > r.remaining()) return fail("the space count does not fit");
    out.spaces.resize(spaces);
    for (uint32_t i = 0; i < spaces; ++i)
    {
        StoredGroupsSection::Space& s = out.spaces[i];
        uint8_t flag                  = 0;
        r.read(s.space);
        r.read(flag);
        const std::string where = "unloaded space " + std::to_string(s.space);
        if (!r.ok() || flag > 1) return fail(where + ": malformed");
        if (i > 0 && s.space <= out.spaces[i - 1].space) return fail(where + ": the spaces are not sorted and unique");
        s.hasGroup = flag == 1;
        if (s.hasGroup && !readGroup(s.group, where)) return false;
    }
    if (!r.atEnd()) return fail("bytes left over");
    return true;
}

}  // namespace Engine
}  // namespace Saiga
