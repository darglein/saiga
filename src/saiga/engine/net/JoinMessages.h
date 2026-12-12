/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The handshake messages (docs/engine_design.md §13.2, §13.6; S26): raw engine messages, little-endian fixed-width
// integers and strings as varint length + bytes (WireFormat.h). The IDs 0..2 and the prefixes of JoinRequest (the
// protocol version) and JoinReject (reason, text) never change (D3), so a peer of another protocol version always
// reads the rejection.
//
//   JoinRequest  client -> host, Control: protocol version (u32); schema hash (u64); the section hashes (count u8, u64
//                each: types, messages, classes, actions, templates, flags); render table hash (u64); seed (u64);
//                flags (u8: bit 0 environment enabled, bit 1 non-legacy generation); generator count (u16); per
//                generator in name order: name (string), version() (u16), slot count (u16), per slot its name (string),
//                S27b (protocol 2): the far hash (u64, GeneratorList::Entry::farHash); S27d (protocol 3): storeBelow
//                (u16, Generator::retirement); S28a (protocol 4): after the generators the collision hash (u64,
//                collisionHash over the client's own slot tables) and the static collision hash (u64, collisionHash
//                without slots: setup statics and terrain colliders)
//   JoinReject   host -> client, Control: reason (u8, JoinRejectReason); text (string)
//   JoinAccept   host -> client, State: epoch (u32); flags (u8: bit 0 generation info present; S29b (protocol 5) bit
//                1: WorldConfig::clientPush, the host accepts PushImpulse); generation info
//   Resync (v2)  host -> clients, State: the layout of JoinAccept (a host load)
//
// Bounds: names <= 256 bytes, <= 1024 generators, <= 255 slots, a JoinRequest <= 256 KB, a text <= 4096 bytes; unknown
// flag bits and bytes left over are errors.
//
// kProtocolVersion changes with the engine constants of the framing (S15's packet and fragment layout), the handshake
// fields after the frozen prefixes and the semantics of the chunk sync (ChunkMessages.h). Message IDs, names, versions
// and channels are covered by the network schema hash (NetSchema.h), not by the protocol version.

#pragma once

#include "saiga/engine/net/GenerationInfo.h"
#include "saiga/engine/net/NetSchema.h"
#include "saiga/export.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace Saiga
{
namespace Engine
{
// 2: S27b (the far hash in the generation info and JoinRequest, the region-level messages); 3: S27d (storeBelow in
// the generation info and JoinRequest, ChunkSnapshot bit 3 and RegionSnapshot bit 2: stored and far bases of retired
// placement versions); 4: S28a (the collision hash in JoinRequest and the generation info, JoinRejectReason::
// CollisionMismatch); 5: S29b (the clientPush flag of JoinAccept / Resync, PushImpulse, OwnerCommand version 3 with
// kImpulse); 6: S30b (the pieces of ChunkSnapshot, flag bit 4; the network schema's pieces section)
constexpr uint32_t kProtocolVersion        = 6;
constexpr size_t kMaxJoinRequestBytes      = size_t(256) << 10;
constexpr size_t kMaxJoinRejectTextBytes   = 4096;
constexpr uint8_t kJoinFlagEnvironment     = 1;
constexpr uint8_t kJoinFlagNonLegacy       = 2;
constexpr uint8_t kJoinAcceptHasGeneration = 1;
constexpr uint8_t kJoinAcceptClientPush    = 2;

enum class JoinRejectReason : uint8_t
{
    ProtocolVersion,
    Environment,
    Schema,
    RenderTables,
    Seed,
    Generators,
    Malformed,
    CollisionMismatch,  // S28a: the collision assets differ (collisionHash, P14)
    Count
};
SAIGA_ENGINE_API const char* joinRejectReasonName(JoinRejectReason reason);

struct JoinRequest
{
    uint32_t protocolVersion = kProtocolVersion;
    uint64_t schemaHash      = 0;
    std::array<uint64_t, kNetSchemaSections> sectionHashes{};
    uint64_t renderTableHash = 0;
    uint64_t seed            = 0;
    bool environment         = false;
    bool nonLegacy           = false;
    struct Generator
    {
        std::string name;
        uint16_t version = 0;
        std::vector<std::string> slots;
        // S27b: the thinning of versions 1..version() and every slot (GeneratorList::Entry::farHash)
        uint64_t farHash = 0;
        // S27d: Generator::retirement().storeBelow
        uint16_t storeBelow = 0;
    };
    std::vector<Generator> generators;  // name order
    // S28a: collisionHash of the client over its own slot tables
    uint64_t collisionHash = 0;
    // S28a: collisionHash without slots (the setup statics and the terrain colliders): compared when the host sends no
    // generation info (a legacy world) and the builds differ (CodeRabbit)
    uint64_t staticCollisionHash = 0;
};

struct JoinReject
{
    JoinRejectReason reason = JoinRejectReason::Malformed;
    std::string text;
};

// JoinAccept and Resync v2
struct JoinAccept
{
    uint32_t epoch     = 0;
    bool hasGeneration = false;
    // S29b: the host's WorldConfig::clientPush (clients send PushImpulse only when it is set)
    bool clientPush = false;
    GenerationInfo generation;
};

SAIGA_ENGINE_API void encodeJoinRequest(const JoinRequest& m, std::vector<uint8_t>& out);
// The frozen prefix: the protocol version of a JoinRequest of any version (false: fewer than 4 bytes)
SAIGA_ENGINE_API bool joinRequestVersion(const uint8_t* data, size_t size, uint32_t& version);
// Untrusted input of this protocol version: false with the error
SAIGA_ENGINE_API bool decodeJoinRequest(const uint8_t* data, size_t size, JoinRequest& out, std::string& error);
SAIGA_ENGINE_API void encodeJoinReject(const JoinReject& m, std::vector<uint8_t>& out);
SAIGA_ENGINE_API bool decodeJoinReject(const uint8_t* data, size_t size, JoinReject& out, std::string& error);
SAIGA_ENGINE_API void encodeJoinAccept(const JoinAccept& m, std::vector<uint8_t>& out);
// what: "JoinAccept" or "Resync" (the error text)
SAIGA_ENGINE_API bool decodeJoinAccept(const uint8_t* data, size_t size, JoinAccept& out, std::string& error,
                                       const char* what = "JoinAccept");

}  // namespace Engine
}  // namespace Saiga
