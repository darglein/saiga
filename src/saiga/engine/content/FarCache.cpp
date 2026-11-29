/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/engine/content/FarCache.h"

#include "saiga/engine/content/FarSummary.h"
#include "saiga/engine/content/GenerationPipeline.h"
#include "saiga/engine/core/Hash.h"
#include "saiga/engine/core/Log.h"
#include "saiga/engine/net/Varint.h"
#include "saiga/engine/net/WireFormat.h"
#include "saiga/engine/save/ChunkRecordCodec.h"
#include "saiga/engine/save/SaveFileSystem.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <filesystem>
#include <map>

#ifdef _WIN32
#    include <process.h>
#else
#    include <unistd.h>
#endif

namespace Saiga
{
namespace Engine
{
namespace
{
constexpr uint32_t kFarMagic     = 0x43464753u;  // "SGFC"
constexpr uint32_t kFarFormat    = 1;
constexpr size_t kFarHeaderSize  = 32;
constexpr const char* kStampName = "last_used";

uint64_t processId()
{
#ifdef _WIN32
    return uint64_t(_getpid());
#else
    return uint64_t(getpid());
#endif
}

// Unique temporary names per process (several worlds of one process may share a directory: --coop)
std::atomic<uint64_t> temporaryCounter{0};

std::string hex16(uint64_t v)
{
    char buf[24];
    std::snprintf(buf, sizeof buf, "%016llx", static_cast<unsigned long long>(v));
    return buf;
}
}  // namespace

FarCache::FarCache(const FarCacheSetup& setup) : maxBytes(setup.maxBytes)
{
    if (setup.fileSystem)
        fs = setup.fileSystem;
    else if (!setup.directory.empty())
    {
        std::error_code ec;
        std::filesystem::create_directories(setup.directory, ec);
        fs = diskFileSystem(setup.directory, false);
    }
}

FarCache::~FarCache() = default;

std::string FarCache::planDirectory(const SpaceGeneration& space)
{
    return space.generatorName + "/" + std::to_string(space.pinned) + "/" + hex16(space.planHash);
}

std::string FarCache::nodePath(const SpaceGeneration& space, const RegionId& node)
{
    return planDirectory(space) + "/" + std::to_string(node.space) + "/" + std::to_string(int(node.level)) + "/" +
           std::to_string(node.x) + "." + std::to_string(node.z) + ".sgfar";
}

std::vector<uint8_t> FarCache::encode(const FarBase& b)
{
    std::vector<uint8_t> payload;
    payload.reserve(b.instances.size() * 14 + size_t(b.chunkCount()));
    for (int32_t k = 0; k < b.chunkCount(); ++k)
    {
        const uint32_t first = b.chunkFirst[size_t(k)], last = b.chunkFirst[size_t(k) + 1];
        writeVarint(payload, last - first);
        std::map<uint32_t, uint32_t> previous;  // per slot: the previous counter
        int32_t previousY = 0;
        for (uint32_t i = first; i < last; ++i)
        {
            const TierOneInstance& t = b.instances[i];
            putU8(payload, uint8_t(t.key.generatorSlot));
            auto it = previous.find(t.key.generatorSlot);
            writeVarint(payload, it == previous.end() ? t.key.counter : t.key.counter - it->second);
            previous[t.key.generatorSlot] = t.key.counter;
            writeVarint(payload, t.meshSlot);
            putU16(payload, uint16_t(t.x));
            putU16(payload, uint16_t(t.z));
            writeVarint(payload, zigzag(int64_t(t.y) - previousY));
            previousY = t.y;
            putU16(payload, t.yaw);
            putU16(payload, t.scale);
            writeVarint(payload, t.flags);
        }
    }
    std::vector<uint8_t> compressed;
    zstdCompress(payload.data(), payload.size(), 3, compressed);
    std::vector<uint8_t> out;
    out.reserve(kFarHeaderSize + compressed.size() + 8);
    putU32(out, kFarMagic);
    putU32(out, kFarFormat);
    putU64(out, b.key);
    putU32(out, uint32_t(b.chunkCount()));
    putU32(out, uint32_t(b.instances.size()));
    putU32(out, uint32_t(compressed.size()));
    putU32(out, uint32_t(payload.size()));
    out.insert(out.end(), compressed.begin(), compressed.end());
    putU64(out, fnv1a64Bytes(out.data(), out.size()));
    return out;
}

bool FarCache::decode(const std::vector<uint8_t>& file, uint64_t key, const RegionId& node, int32_t sizeChunks,
                      const std::vector<uint16_t>& versions, uint32_t slotCount, FarBase& out, std::string& error)
{
    auto fail = [&](const std::string& e)
    {
        error = e;
        return false;
    };
    if (file.size() < kFarHeaderSize + 8) return fail("too short");
    WireReader h(file.data(), file.size());
    const uint32_t magic = h.u32(), format = h.u32();
    const uint64_t fileKey = h.u64();
    const uint32_t chunks = h.u32(), count = h.u32(), payloadLength = h.u32(), rawLength = h.u32();
    if (magic != kFarMagic) return fail("not a far cache file");
    if (format != kFarFormat) return fail("format " + std::to_string(format));
    if (fileKey != key) return fail("another key");
    const FarNodeChunks n = farNodeChunks(node, sizeChunks);
    if (int32_t(chunks) != n.count() || int32_t(versions.size()) != n.count()) return fail("another chunk count");
    if (uint64_t(payloadLength) + kFarHeaderSize + 8 != file.size()) return fail("another length");
    WireReader t(file.data() + file.size() - 8, 8);
    if (t.u64() != fnv1a64Bytes(file.data(), file.size() - 8)) return fail("the checksum differs");
    std::vector<uint8_t> payload;
    std::string e;
    if (!zstdDecompress(file.data() + kFarHeaderSize, payloadLength, payload, e)) return fail(e);
    if (payload.size() != rawLength) return fail("another payload length");
    // A count byte per chunk, every instance at least 13 bytes (CodeRabbit #97: one byte per instance let a malformed
    // file reserve far more than its payload)
    if (payload.size() < size_t(n.count()) || uint64_t(count) > (payload.size() - size_t(n.count())) / 13)
        return fail("too many instances");
    FarBase b;
    b.node     = node;
    b.chunkX0  = n.x0;
    b.chunkZ0  = n.z0;
    b.chunksX  = n.nx;
    b.chunksZ  = n.nz;
    b.versions = versions;
    b.key      = key;
    b.instances.reserve(count);
    b.chunkFirst.reserve(size_t(n.count()) + 1);
    WireReader r(payload.data(), payload.size());
    for (int32_t k = 0; k < n.count() && r.ok; ++k)
    {
        b.chunkFirst.push_back(uint32_t(b.instances.size()));
        const uint64_t m = r.varint();
        if (m > count - b.instances.size()) return fail("too many instances in a chunk");
        std::map<uint32_t, uint32_t> previous;
        int64_t previousY = 0;
        for (uint64_t i = 0; i < m && r.ok; ++i)
        {
            TierOneInstance inst;
            inst.key.generatorSlot = r.u8();
            const uint64_t c       = r.varint();
            // The delta before the sum (an unsigned wrap passed the check after it)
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
            // The delta against the interval before the sum (a signed overflow)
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
            // In (slot, counter) order within the chunk (the binary searches of the far system), each slot in the
            // generator's table (CodeRabbit #97: convertTier indexes it)
            if (i > 0 && !(b.instances.back().key < inst.key)) return fail("the instances are not in key order");
            if (inst.key.generatorSlot >= slotCount) return fail("a slot beyond the generator's table");
            b.instances.push_back(inst);
        }
    }
    if (!r.ok || !r.atEnd() || b.instances.size() != count) return fail("the payload does not decode");
    b.chunkFirst.push_back(uint32_t(b.instances.size()));
    out = std::move(b);
    return true;
}

bool FarCache::read(const SpaceGeneration& space, const RegionId& node, uint64_t key,
                    const std::vector<uint16_t>& versions, FarBase& out)
{
    if (!fs) return false;
    std::vector<uint8_t> file;
    const std::string path = nodePath(space, node);
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (!fs->exists(path) || !fs->readAll(path, file, nullptr))
        {
            statistics.misses++;
            return false;
        }
        statistics.bytesRead += file.size();
    }
    std::string error;
    const uint32_t slots = uint32_t(space.generator->slots().size());
    if (!decode(file, key, node, space.settings.sizeChunks, versions, slots, out, error))
    {
        std::lock_guard<std::mutex> lock(mutex);
        statistics.misses++;
        statistics.invalid++;
        if (!loggedInvalid)
        {
            loggedInvalid = true;
            SAIGA_LOG("far", "far cache: %s (%s) is regenerated (logged once)", path.c_str(), error.c_str());
        }
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex);
    statistics.hits++;
    return true;
}

bool FarCache::makeDirectories(const std::string& path, std::string* error)
{
    size_t pos = 0;
    while (pos != std::string::npos)
    {
        pos                     = path.find('/', pos + 1);
        const std::string first = path.substr(0, pos);
        if (fs->isDirectory(first)) continue;
        // Something else at the path (a file, a symbolic link: isDirectory does not follow links) is not a directory
        // of the cache (CodeRabbit #97 round 2: makeDirectory succeeded for a link to a directory)
        if (fs->exists(first))
        {
            if (error) *error = first + ": not a directory";
            return false;
        }
        if (!fs->makeDirectory(first, error)) return false;
    }
    return true;
}

void FarCache::write(const SpaceGeneration& space, const FarBase& base)
{
    if (!fs) return;
    const std::vector<uint8_t> file = encode(base);
    const std::string path          = nodePath(space, base.node);
    const std::string dir           = path.substr(0, path.rfind('/'));
    std::lock_guard<std::mutex> lock(mutex);
    std::string error;
    const std::string tmp =
        dir + "/." + std::to_string(processId()) + "." + std::to_string(++temporaryCounter) + ".tmp";
    if (!makeDirectories(dir, &error) || !fs->writeNew(tmp, file.data(), file.size(), &error) ||
        !fs->rename(tmp, path, &error))
    {
        fs->remove(tmp, nullptr);
        statistics.writeErrors++;
        if (!loggedWrite)
        {
            loggedWrite = true;
            SAIGA_LOG("far", "far cache: %s cannot be written: %s (logged once)", path.c_str(), error.c_str());
        }
        return;
    }
    statistics.writes++;
    statistics.bytesWritten += file.size();
}

uint64_t FarCache::treeBytes(const std::string& dir)
{
    uint64_t total = 0;
    std::vector<std::string> names;
    if (!fs->list(dir, names, nullptr)) return 0;
    for (const std::string& n : names)
    {
        const std::string p = dir.empty() ? n : dir + "/" + n;
        if (fs->isDirectory(p))
            total += treeBytes(p);
        else
        {
            uint64_t size = 0;
            if (fs->fileSize(p, size, nullptr)) total += size;
        }
    }
    return total;
}

void FarCache::openWorld(const std::vector<std::string>& planDirectories)
{
    if (!fs) return;
    std::lock_guard<std::mutex> lock(mutex);
    // Every plan directory (three levels: generator / pinned / plan hash) with its stamp
    struct Plan
    {
        std::string dir;
        uint64_t stamp = 0, bytes = 0;
    };
    std::vector<Plan> plans;
    uint64_t newest = 0, total = 0;
    std::vector<std::string> generators;
    fs->list("", generators, nullptr);
    for (const std::string& g : generators)
    {
        if (!fs->isDirectory(g)) continue;
        std::vector<std::string> pins;
        fs->list(g, pins, nullptr);
        for (const std::string& p : pins)
        {
            std::vector<std::string> hashes;
            if (!fs->isDirectory(g + "/" + p)) continue;
            fs->list(g + "/" + p, hashes, nullptr);
            for (const std::string& h : hashes)
            {
                Plan plan;
                plan.dir = g + "/" + p + "/" + h;
                if (!fs->isDirectory(plan.dir)) continue;
                // Only a directory with the cache's stamp is a plan (CodeRabbit #97: anything else at this depth was
                // counted and could be removed first); it is neither counted nor removed
                std::vector<uint8_t> stamp;
                if (!fs->exists(plan.dir + "/" + kStampName) ||
                    !fs->readAll(plan.dir + "/" + kStampName, stamp, nullptr) || stamp.size() != 8)
                    continue;
                {
                    WireReader r(stamp.data(), stamp.size());
                    plan.stamp = r.u64();
                }
                plan.bytes = treeBytes(plan.dir);
                newest     = std::max(newest, plan.stamp);
                total += plan.bytes;
                plans.push_back(plan);
            }
        }
    }
    // The world's plan directories get the next stamp
    std::vector<uint8_t> stamp;
    putU64(stamp, newest + 1);
    const std::set<std::string> own(planDirectories.begin(), planDirectories.end());
    for (const std::string& d : own)
    {
        std::string error;
        // The old stamp unlinked first (a symbolic link is removed, never written through; CodeRabbit #97 round 2)
        if (!makeDirectories(d, &error)) continue;
        if (fs->exists(d + "/" + kStampName)) fs->remove(d + "/" + kStampName, nullptr);
        fs->writeNew(d + "/" + kStampName, stamp.data(), stamp.size(), &error);
    }
    // Other plans, the least recently used first, while the cache is too large
    std::sort(plans.begin(), plans.end(), [](const Plan& a, const Plan& b) { return a.stamp < b.stamp; });
    for (const Plan& p : plans)
    {
        if (total <= maxBytes) break;
        if (own.count(p.dir)) continue;
        if (fs->removeTree(p.dir, nullptr))
        {
            total -= p.bytes;
            statistics.removedPlans++;
        }
    }
}

FarCache::Stats FarCache::stats() const
{
    std::lock_guard<std::mutex> lock(mutex);
    return statistics;
}

}  // namespace Engine
}  // namespace Saiga
