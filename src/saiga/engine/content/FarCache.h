/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// FarCache (docs/engine_design.md §10.4, §15.1; S27a, H9 of docs/stages/S27_far_content.plan.md): the far disk cache,
// outside the save directory. One file per FarBase, keyed by generation only (worlds of one seed share them):
// <generator>/<pinned>/<planHash as 16 hex digits>/<space>/<level>/<x>.<z>.sgfar under the directory, written as a
// unique temporary file (".<pid>.<counter>.tmp") and renamed. A file with a wrong magic, format, key or checksum is a
// miss (counted, logged once); the caller regenerates and overwrites it. Each plan directory holds the stamp file
// last_used (a u64 counter of world creations; a directory without it is not a plan); openWorld stamps the world's plan
// directories and removes other plan directories, lowest stamp first, while the cache exceeds maxBytes. IO goes through
// SaveFileSystem (tests: a MemorySaveFileSystem), serialised by one mutex (SaveFileSystem is not specified as thread
// safe); read and write run in the far pool jobs. Without a directory and file system the cache is off (memory only:
// the ContentCache's far entries).
//
// File format 1:
//   magic "SGFC" (u32), format (u32) = 1, key (u64), chunk count (u32), instance count (u32), payload length (u32),
//   uncompressed length (u32); the payload: one zstd frame of, per chunk of the node (row-major, clipped to the
//   space): count (varint); per instance: slot (u8),
//   counter (varint, the difference to the previous counter of the same slot, the first absolute), meshSlot (varint),
//   x (u16), z (u16) (1/256 m, chunk relative), y (zigzag varint, the difference to the previous instance's y of the
//   chunk), yaw (u16), scale (u16), flags (varint); trailer: FNV-1a 64 over everything before it.

#pragma once

#include "saiga/engine/content/ChunkContent.h"
#include "saiga/export.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace Saiga
{
namespace Engine
{
class SaveFileSystem;
struct SpaceGeneration;

struct FarCacheSetup
{
    // Empty and no fileSystem: memory only (the default; tests, scenario and screenshot runs)
    std::string directory;
    // A file system over the directory (null: the disk at directory)
    std::shared_ptr<SaveFileSystem> fileSystem;
    // The in-memory far bases (the ContentCache's far LRU)
    uint64_t memoryBytes = uint64_t(256) << 20;
    // The disk cache's bound (other plans are removed at world creation while it is exceeded)
    uint64_t maxBytes = uint64_t(1) << 30;
};

class SAIGA_ENGINE_API FarCache
{
   public:
    explicit FarCache(const FarCacheSetup& setup);
    ~FarCache();
    FarCache(const FarCache&)            = delete;
    FarCache& operator=(const FarCache&) = delete;

    bool enabled() const { return fs != nullptr; }
    static std::string planDirectory(const SpaceGeneration& space);
    static std::string nodePath(const SpaceGeneration& space, const RegionId& node);

    // The file form of a base (pure)
    static std::vector<uint8_t> encode(const FarBase& base);
    // A file of the node with the expected key (false with the error: magic, format, key, counts, checksum, payload);
    // versions: per chunk of the node (the key covers them); slotCount: the generator's slots (an instance beyond them
    // is refused)
    static bool decode(const std::vector<uint8_t>& file, uint64_t key, const RegionId& node, int32_t sizeChunks,
                       const std::vector<uint16_t>& versions, uint32_t slotCount, FarBase& out, std::string& error);

    // A hit (true) or a miss (a missing or invalid file); thread safe
    bool read(const SpaceGeneration& space, const RegionId& node, uint64_t key, const std::vector<uint16_t>& versions,
              FarBase& out);
    // Writes the base's file (thread safe; an IO error is logged once and counted)
    void write(const SpaceGeneration& space, const FarBase& base);
    // At world creation: stamps the plan directories of the world's far spaces and bounds the cache
    void openWorld(const std::vector<std::string>& planDirectories);

    struct Stats
    {
        uint64_t hits = 0, misses = 0, writes = 0, invalid = 0, writeErrors = 0, removedPlans = 0;
        uint64_t bytesWritten = 0, bytesRead = 0;
    };
    Stats stats() const;

   private:
    std::shared_ptr<SaveFileSystem> fs;
    uint64_t maxBytes = 0;
    mutable std::mutex mutex;
    Stats statistics;
    bool loggedInvalid = false, loggedWrite = false;

    bool makeDirectories(const std::string& path, std::string* error);
    uint64_t treeBytes(const std::string& dir);
};

}  // namespace Engine
}  // namespace Saiga
