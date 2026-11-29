/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/engine/content/StoredBaseCodec.h"

#include "saiga/engine/net/Varint.h"
#include "saiga/engine/net/WireFormat.h"
#include "saiga/engine/save/ChunkRecordCodec.h"

#include <map>
#include <zstd.h>

namespace Saiga
{
namespace Engine
{
namespace
{
constexpr int kStoredBaseZstdLevel = 3;
// The fixed part of the form: two versions, six hashes, at least one byte of instance count and the grass size
constexpr size_t kFixedBytes = 2 + 2 + 6 * 8 + 1 + 2;
}  // namespace

void encodeChunkInstances(const TierOneInstance* first, const TierOneInstance* last, std::vector<uint8_t>& out)
{
    writeVarint(out, uint64_t(last - first));
    std::map<uint32_t, uint32_t> previous;  // per slot: the previous counter
    int32_t previousY = 0;
    for (const TierOneInstance* t = first; t != last; ++t)
    {
        putU8(out, uint8_t(t->key.generatorSlot));
        auto it = previous.find(t->key.generatorSlot);
        writeVarint(out, it == previous.end() ? t->key.counter : t->key.counter - it->second);
        previous[t->key.generatorSlot] = t->key.counter;
        writeVarint(out, t->meshSlot);
        putU16(out, uint16_t(t->x));
        putU16(out, uint16_t(t->z));
        writeVarint(out, zigzag(int64_t(t->y) - previousY));
        previousY = t->y;
        putU16(out, t->yaw);
        putU16(out, t->scale);
        writeVarint(out, t->flags);
    }
}

bool decodeChunkInstances(WireReader& r, uint64_t maxCount, std::vector<TierOneInstance>& out, std::string& error)
{
    auto fail = [&](const std::string& e)
    {
        error = e;
        return false;
    };
    const uint64_t m = r.varint();
    // Every instance takes at least 11 bytes
    if (!r.ok || m > maxCount || m > r.remaining() / 11) return fail("too many instances in a chunk");
    std::map<uint32_t, uint32_t> previous;
    int64_t previousY = 0;
    for (uint64_t i = 0; i < m && r.ok; ++i)
    {
        TierOneInstance inst;
        inst.key.generatorSlot = r.u8();
        const uint64_t c       = r.varint();
        // The delta itself first (S27 review: a delta near 2^64 wrapped the sum below 2^24)
        if (c >= (uint64_t(1) << 24)) return fail("a counter beyond 2^24");
        auto it                = previous.find(inst.key.generatorSlot);
        const uint64_t counter = it == previous.end() ? c : uint64_t(it->second) + c;
        if (counter >= (uint64_t(1) << 24)) return fail("a counter beyond 2^24");
        inst.key.counter                 = uint32_t(counter);
        previous[inst.key.generatorSlot] = inst.key.counter;
        const uint64_t mesh              = r.varint();
        if (mesh > 0xFFFF) return fail("a mesh slot beyond 65535");
        inst.meshSlot = uint16_t(mesh);
        inst.x        = r.u16();
        inst.z        = r.u16();
        // The delta against the interval before the sum (a signed overflow; CodeRabbit #97)
        const int64_t dy = unzigzag(r.varint());
        if (dy > kTerrainHeightLimit - previousY || dy < -kTerrainHeightLimit - previousY)
            return fail("a height beyond the limit");
        const int64_t y   = previousY + dy;
        inst.y            = int32_t(y);
        previousY         = y;
        inst.yaw          = r.u16();
        inst.scale        = r.u16();
        const uint64_t fl = r.varint();
        if (fl > 0xFFFFFFFFull) return fail("flags beyond 32 bits");
        inst.flags = uint32_t(fl);
        // Strictly in (slot, counter) order within the chunk (every caller relies on it: binary searches, merges)
        if (i > 0 && !(out.back().key < inst.key)) return fail("the instances are not in (slot, counter) order");
        out.push_back(inst);
    }
    if (!r.ok) return fail("truncated instances");
    return true;
}

void encodeStoredBase(const ChunkPlacement& p, std::vector<uint8_t>& out)
{
    putU16(out, p.placementVersion);
    putU16(out, p.pinnedVersion);
    for (uint64_t h :
         {p.hashes.heights, p.hashes.tier1, p.hashes.grass, p.hashes.stamps, p.hashes.statics, p.hashes.total})
        putU64(out, h);
    encodeChunkInstances(p.instances.data(), p.instances.data() + p.instances.size(), out);
    putU16(out, uint16_t(p.grass.size));
    out.insert(out.end(), p.grass.density.begin(), p.grass.density.end());
}

bool decodeStoredBase(const uint8_t* data, size_t size, const ChunkId& chunk, ChunkPlacement& out, std::string& error)
{
    auto fail = [&](const std::string& e)
    {
        error = "stored base: " + e;
        return false;
    };
    if (size < kFixedBytes) return fail("too short");
    if (size > kMaxStoredBaseBytes) return fail("above 64 MB");
    WireReader r(data, size);
    ChunkPlacement p;
    p.id               = chunk;
    p.placementVersion = r.u16();
    p.pinnedVersion    = r.u16();
    p.hashes.heights   = r.u64();
    p.hashes.tier1     = r.u64();
    p.hashes.grass     = r.u64();
    p.hashes.stamps    = r.u64();
    p.hashes.statics   = r.u64();
    p.hashes.total     = r.u64();
    if (p.placementVersion == 0 || p.pinnedVersion == 0 || p.placementVersion < p.pinnedVersion)
        return fail("invalid versions");
    std::string e;
    if (!decodeChunkInstances(r, r.remaining(), p.instances, e)) return fail(e);
    for (size_t i = 1; i < p.instances.size(); ++i)
        if (!(p.instances[i - 1].key < p.instances[i].key))
            return fail("the instances are not in (slot, counter) order");
    const uint16_t grass = r.u16();
    if (!r.ok || grass > 256) return fail("a grass size above 256");
    const size_t cells = size_t(grass) * grass;
    const uint8_t* d   = r.bytes(cells);
    if (!d) return fail("truncated grass");
    if (!r.atEnd()) return fail("bytes left over");
    p.grass.size = grass;
    p.grass.density.assign(d, d + cells);
    if (hashTierOne(p.instances) != p.hashes.tier1) return fail("the tier-1 hash differs from the instances");
    if (hashGrass(p.grass) != p.hashes.grass) return fail("the grass hash differs from the mask");
    if (hashTotal(chunk, p.pinnedVersion, p.placementVersion, p.hashes) != p.hashes.total)
        return fail("the total hash differs");
    out = std::move(p);
    return true;
}

std::shared_ptr<const std::vector<uint8_t>> compressStoredBase(const ChunkPlacement& placement)
{
    std::vector<uint8_t> raw;
    encodeStoredBase(placement, raw);
    auto frame = std::make_shared<std::vector<uint8_t>>();
    zstdCompress(raw.data(), raw.size(), kStoredBaseZstdLevel, *frame);
    return frame;
}

bool storedBaseRaw(const uint8_t* data, size_t size, std::vector<uint8_t>& out, std::string& error)
{
    const unsigned long long len = ZSTD_getFrameContentSize(data, size);
    if (len == ZSTD_CONTENTSIZE_ERROR || len == ZSTD_CONTENTSIZE_UNKNOWN || len > kMaxStoredBaseBytes)
    {
        error = "stored base: not a zstd frame of at most 64 MB";
        return false;
    }
    out.resize(size_t(len));
    const size_t n = ZSTD_decompress(out.data(), out.size(), data, size);
    if (ZSTD_isError(n) || n != len)
    {
        error = "stored base: the zstd frame does not decompress";
        return false;
    }
    return true;
}

bool decompressStoredBase(const uint8_t* data, size_t size, const ChunkId& chunk, ChunkPlacement& out,
                          std::string& error)
{
    std::vector<uint8_t> raw;
    if (!storedBaseRaw(data, size, raw, error)) return false;
    return decodeStoredBase(raw.data(), raw.size(), chunk, out, error);
}

}  // namespace Engine
}  // namespace Saiga
