/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The region-level messages (docs/engine_design.md §13.2, §10.4; S27b, H11 of docs/stages/S27_far_content.plan.md):
// raw engine messages with the replication epoch, little-endian fixed-width integers and varints (WireFormat.h).
//
//   RegionInterest  client -> host, Control: epoch (u32); space (u16); remove count (u16), add count (u16); removes:
//                   level (u8), x, z (i32); adds: level (u8), x, z (i32), ticket (u32)
//   RegionSnapshot  host -> client, ChunkData: flags (u8: bit 0 zstd body, bit 1 deltas present, bit 2 far bases
//                   (S27d), bit 3 partial: only the chunks whose revision rose); epoch (u32); ticket (u32); space
//                   (u16); level (u8); x, z (i32); the body (zstd with bit 0) = encodeFarSummary (FarSummary.h),
//                   with bit 2 (full snapshots only) followed by encodeFarBases (the retired chunks' far bases)
//
// Bounds: an interest of 1..1024 entries, levels 1..9; a decompressed body of at most 8 MB; unknown flag bits, far
// bases in a partial snapshot and bytes left over are errors. The decoders check what needs no world; the handlers
// check the rest (the space, the level against its farLevels, the node inside the space, M, the entries against the
// generation).

#pragma once

#include "saiga/core/math/ChunkId.h"
#include "saiga/export.h"

#include <cstdint>
#include <string>
#include <vector>

namespace Saiga
{
namespace Engine
{
constexpr size_t kMaxRegionInterestEntries = 1024;
constexpr size_t kMaxRegionSnapshotBody    = size_t(8) << 20;
constexpr uint8_t kRegionZstd              = 1;
constexpr uint8_t kRegionDeltas            = 2;
constexpr uint8_t kRegionFarBases          = 4;  // S27d
constexpr uint8_t kRegionPartial           = 8;

struct RegionInterestMessage
{
    uint32_t epoch = 0;
    SpaceId space  = 0;
    struct Node
    {
        uint8_t level = 0;
        int32_t x = 0, z = 0;
        bool operator==(const Node& o) const { return level == o.level && x == o.x && z == o.z; }
    };
    struct Add
    {
        Node node;
        uint32_t ticket = 0;
    };
    std::vector<Node> removes;
    std::vector<Add> adds;
};

struct RegionSnapshotMessage
{
    bool partial     = false;
    bool hasDeltas   = false;
    bool hasFarBases = false;  // S27d
    uint32_t epoch   = 0;
    uint32_t ticket  = 0;
    RegionId node;
    // The body uncompressed (encodeFarSummary; decodeFarSummary with the node's M)
    std::vector<uint8_t> body;
};

SAIGA_ENGINE_API void encodeRegionInterest(const RegionInterestMessage& m, std::vector<uint8_t>& out);
SAIGA_ENGINE_API bool decodeRegionInterest(const uint8_t* data, size_t size, RegionInterestMessage& out,
                                           std::string& error);
// zstd for a body of at least 1 KB when it is smaller
SAIGA_ENGINE_API void encodeRegionSnapshot(const RegionSnapshotMessage& m, std::vector<uint8_t>& out);
SAIGA_ENGINE_API bool decodeRegionSnapshot(const uint8_t* data, size_t size, RegionSnapshotMessage& out,
                                           std::string& error);

}  // namespace Engine
}  // namespace Saiga
