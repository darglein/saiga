/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// StoredBases (docs/engine_design.md §12.1, §15.1, §15.3; S27d, H16 of docs/stages/S27_far_content.plan.md): the
// World's stored placement bases. Per chunk whose record is at a retired placement version (Generator::retirement:
// below storeBelow) the generated ChunkPlacement of that version as one zstd frame of the stored base codec
// (StoredBaseCodec.h), kept in memory, saved in BASE (blobs) and RBAS (save directory records), sent to clients with
// ChunkSnapshot bit 3. World state that is not hashed by World::hash (a pure function of (seed, pin, chunk, record
// version); the record is hashed already, and the background conversion would make the hash depend on pool timing).
// Thread safe: the main thread writes (conversion completions, loads, client snapshots); generation reads it from pool
// jobs through SpaceGeneration::storedBases (generatePlacement, FarBaseBuilder), decoding a frame into the
// ContentCache on use. Entries are immutable (shared frames).

#pragma once

#include "saiga/core/math/ChunkId.h"
#include "saiga/engine/content/ChunkContent.h"
#include "saiga/export.h"

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

namespace Saiga
{
namespace Engine
{
struct StoredBase
{
    uint16_t version = 0;
    // One zstd frame of the stored base codec's form
    std::shared_ptr<const std::vector<uint8_t>> frame;
    bool operator==(const StoredBase& o) const
    {
        return version == o.version && (frame == o.frame || (frame && o.frame && *frame == *o.frame));
    }
};

class SAIGA_ENGINE_API StoredBases
{
   public:
    using Map = std::map<ChunkId, StoredBase>;

    // The chunk's entry (none: no stored base)
    std::optional<StoredBase> find(const ChunkId& chunk) const;
    bool has(const ChunkId& chunk) const;
    // The current entry of the chunk is at the version
    bool hasVersion(const ChunkId& chunk, uint16_t version) const;
    // The decoded placement of the chunk at the version (false: none stored at that version; also a superseded entry,
    // see set). A stored frame was validated when it entered (load, conversion, snapshot): a frame that does not decode
    // stops the program
    bool placement(const ChunkId& chunk, uint16_t version, ChunkPlacement& out) const;
    size_t count() const;
    // The compressed bytes of every frame
    uint64_t bytes() const;
    // A copy of every entry in ChunkId order (saves)
    Map all() const;

    // Main thread. set and erase keep the replaced entry readable by its version (placement) until clear or replace: a
    // pool job that started at the old version may still read it (CodeRabbit: a client's snapshot of a newer retired
    // version replaced the base a running residency job needed); replace (a load) keeps the previous entries readable
    // the same way (a job of the previous plans). Superseded entries are not counted, saved or listed
    void set(const ChunkId& chunk, StoredBase base);
    void erase(const ChunkId& chunk);
    void clear();
    void replace(Map entries);
    size_t supersededCount() const;

   private:
    mutable std::mutex mutex;
    Map byChunk;
    std::map<std::pair<ChunkId, uint16_t>, std::shared_ptr<const std::vector<uint8_t>>> superseded;
    uint64_t totalBytes = 0;
};

// A stored base of a generated placement (the conversion)
SAIGA_ENGINE_API StoredBase makeStoredBase(const ChunkPlacement& placement);

}  // namespace Engine
}  // namespace Saiga
