/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/engine/content/StoredBases.h"

#include "saiga/core/util/assert.h"
#include "saiga/engine/content/StoredBaseCodec.h"

namespace Saiga
{
namespace Engine
{
std::optional<StoredBase> StoredBases::find(const ChunkId& chunk) const
{
    std::lock_guard<std::mutex> lock(mutex);
    auto it = byChunk.find(chunk);
    if (it == byChunk.end()) return std::nullopt;
    return it->second;
}

bool StoredBases::has(const ChunkId& chunk) const
{
    std::lock_guard<std::mutex> lock(mutex);
    return byChunk.count(chunk) != 0;
}

bool StoredBases::hasVersion(const ChunkId& chunk, uint16_t version) const
{
    std::lock_guard<std::mutex> lock(mutex);
    auto it = byChunk.find(chunk);
    return it != byChunk.end() && it->second.version == version;
}

bool StoredBases::placement(const ChunkId& chunk, uint16_t version, ChunkPlacement& out) const
{
    std::shared_ptr<const std::vector<uint8_t>> frame;
    {
        std::lock_guard<std::mutex> lock(mutex);
        auto it = byChunk.find(chunk);
        if (it != byChunk.end() && it->second.version == version)
            frame = it->second.frame;
        else if (auto s = superseded.find({chunk, version}); s != superseded.end())
            frame = s->second;
        else
            return false;
    }
    std::string error;
    if (!decompressStoredBase(frame->data(), frame->size(), chunk, out, error))
        SAIGA_EXIT_ERROR("the stored base of chunk (" + std::to_string(chunk.space) + ", " + std::to_string(chunk.x) +
                         ", " + std::to_string(chunk.z) + "): " + error);
    return true;
}

size_t StoredBases::count() const
{
    std::lock_guard<std::mutex> lock(mutex);
    return byChunk.size();
}

uint64_t StoredBases::bytes() const
{
    std::lock_guard<std::mutex> lock(mutex);
    return totalBytes;
}

StoredBases::Map StoredBases::all() const
{
    std::lock_guard<std::mutex> lock(mutex);
    return byChunk;
}

void StoredBases::set(const ChunkId& chunk, StoredBase base)
{
    SAIGA_ASSERT(base.frame, "StoredBases::set: no frame");
    std::lock_guard<std::mutex> lock(mutex);
    auto it = byChunk.find(chunk);
    if (it != byChunk.end())
    {
        totalBytes -= it->second.frame->size();
        if (it->second.version != base.version) superseded[{chunk, it->second.version}] = it->second.frame;
    }
    superseded.erase({chunk, base.version});
    totalBytes += base.frame->size();
    byChunk[chunk] = std::move(base);
}

void StoredBases::erase(const ChunkId& chunk)
{
    std::lock_guard<std::mutex> lock(mutex);
    auto it = byChunk.find(chunk);
    if (it == byChunk.end()) return;
    totalBytes -= it->second.frame->size();
    superseded[{chunk, it->second.version}] = it->second.frame;
    byChunk.erase(it);
}

void StoredBases::clear()
{
    std::lock_guard<std::mutex> lock(mutex);
    byChunk.clear();
    superseded.clear();
    totalBytes = 0;
}

size_t StoredBases::supersededCount() const
{
    std::lock_guard<std::mutex> lock(mutex);
    return superseded.size();
}

void StoredBases::replace(Map entries)
{
    std::lock_guard<std::mutex> lock(mutex);
    // The previous entries stay readable by version (CodeRabbit, round 2: a placement job that started under the
    // previous plans and reached its lookup after a load's replace found no frame and stopped the program); those of
    // the last replace only (the memory of every older load is not kept)
    superseded.clear();
    for (const auto& [chunk, base] : byChunk) superseded[{chunk, base.version}] = base.frame;
    byChunk    = std::move(entries);
    totalBytes = 0;
    for (const auto& kv : byChunk) totalBytes += kv.second.frame->size();
}

StoredBase makeStoredBase(const ChunkPlacement& placement)
{
    StoredBase b;
    b.version = placement.placementVersion;
    b.frame   = compressStoredBase(placement);
    return b;
}

}  // namespace Engine
}  // namespace Saiga
