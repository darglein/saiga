/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/engine/net/RegionMessages.h"

#include "saiga/engine/net/WireFormat.h"
#include "saiga/engine/terrain/TerrainDeltaCodec.h"

#include <zstd.h>

namespace Saiga
{
namespace Engine
{
namespace
{
constexpr size_t kZstdBodyBytes = 1024;
// S27b knows no far bases (bit 2 comes with S27d)
constexpr uint8_t kRegionFlags = kRegionZstd | kRegionDeltas | kRegionFarBases | kRegionPartial;
}  // namespace

void encodeRegionInterest(const RegionInterestMessage& m, std::vector<uint8_t>& out)
{
    putU32(out, m.epoch);
    putU16(out, m.space);
    putU16(out, uint16_t(m.removes.size()));
    putU16(out, uint16_t(m.adds.size()));
    for (const RegionInterestMessage::Node& n : m.removes)
    {
        putU8(out, n.level);
        putI32(out, n.x);
        putI32(out, n.z);
    }
    for (const RegionInterestMessage::Add& a : m.adds)
    {
        putU8(out, a.node.level);
        putI32(out, a.node.x);
        putI32(out, a.node.z);
        putU32(out, a.ticket);
    }
}

bool decodeRegionInterest(const uint8_t* data, size_t size, RegionInterestMessage& out, std::string& error)
{
    out = RegionInterestMessage();
    WireReader r(data, size);
    out.epoch              = r.u32();
    out.space              = r.u16();
    const uint16_t removes = r.u16();
    const uint16_t adds    = r.u16();
    if (!r.ok) return (error = "RegionInterest: truncated", false);
    const size_t total = size_t(removes) + adds;
    if (total == 0 || total > kMaxRegionInterestEntries)
        return (error = "RegionInterest: " + std::to_string(total) + " entries (1..1024)", false);
    if (size_t(removes) * 9 + size_t(adds) * 13 != r.remaining())
        return (error = "RegionInterest: the entries do not match the payload", false);
    auto level = [&](uint8_t l) { return l >= 1 && l <= 9; };
    out.removes.resize(removes);
    for (RegionInterestMessage::Node& n : out.removes)
    {
        n.level = r.u8();
        n.x     = r.i32();
        n.z     = r.i32();
        if (!level(n.level)) return (error = "RegionInterest: a level outside 1..9", false);
    }
    out.adds.resize(adds);
    for (RegionInterestMessage::Add& a : out.adds)
    {
        a.node.level = r.u8();
        a.node.x     = r.i32();
        a.node.z     = r.i32();
        a.ticket     = r.u32();
        if (!level(a.node.level)) return (error = "RegionInterest: a level outside 1..9", false);
    }
    if (!r.atEnd()) return (error = "RegionInterest: bytes left over", false);
    return true;
}

void encodeRegionSnapshot(const RegionSnapshotMessage& m, std::vector<uint8_t>& out)
{
    bool zstd = false;
    std::vector<uint8_t> packed;
    if (m.body.size() >= kZstdBodyBytes)
    {
        packed.resize(ZSTD_compressBound(m.body.size()));
        const size_t n =
            ZSTD_compress(packed.data(), packed.size(), m.body.data(), m.body.size(), kTerrainDeltaZstdLevel);
        if (!ZSTD_isError(n) && n < m.body.size())
        {
            packed.resize(n);
            zstd = true;
        }
    }
    putU8(out, uint8_t((zstd ? kRegionZstd : 0) | (m.hasDeltas ? kRegionDeltas : 0) |
                       (m.hasFarBases ? kRegionFarBases : 0) | (m.partial ? kRegionPartial : 0)));
    putU32(out, m.epoch);
    putU32(out, m.ticket);
    putU16(out, m.node.space);
    putU8(out, m.node.level);
    putI32(out, m.node.x);
    putI32(out, m.node.z);
    const std::vector<uint8_t>& b = zstd ? packed : m.body;
    out.insert(out.end(), b.begin(), b.end());
}

bool decodeRegionSnapshot(const uint8_t* data, size_t size, RegionSnapshotMessage& out, std::string& error)
{
    out = RegionSnapshotMessage();
    WireReader r(data, size);
    const uint8_t flags = r.u8();
    out.epoch           = r.u32();
    out.ticket          = r.u32();
    out.node.space      = r.u16();
    out.node.level      = r.u8();
    out.node.x          = r.i32();
    out.node.z          = r.i32();
    if (!r.ok) return (error = "RegionSnapshot: truncated header", false);
    if (flags & ~kRegionFlags) return (error = "RegionSnapshot: unknown flags", false);
    if (out.node.level < 1 || out.node.level > 9) return (error = "RegionSnapshot: a level outside 1..9", false);
    out.hasDeltas   = (flags & kRegionDeltas) != 0;
    out.partial     = (flags & kRegionPartial) != 0;
    out.hasFarBases = (flags & kRegionFarBases) != 0;
    if (out.partial && out.hasFarBases) return (error = "RegionSnapshot: far bases in a partial snapshot", false);
    const uint8_t* body = data + r.pos;
    const size_t n      = r.remaining();
    if (flags & kRegionZstd)
    {
        const unsigned long long content = ZSTD_getFrameContentSize(body, n);
        if (content == ZSTD_CONTENTSIZE_ERROR || content == ZSTD_CONTENTSIZE_UNKNOWN ||
            content > kMaxRegionSnapshotBody)
            return (error = "RegionSnapshot: a compressed body of unknown size or above 8 MB", false);
        out.body.resize(size_t(content));
        const size_t got = ZSTD_decompress(out.body.data(), out.body.size(), body, n);
        if (ZSTD_isError(got) || got != out.body.size())
            return (error = "RegionSnapshot: a corrupt compressed body", false);
    }
    else
    {
        if (n > kMaxRegionSnapshotBody) return (error = "RegionSnapshot: a body above 8 MB", false);
        out.body.assign(body, body + n);
    }
    return true;
}

}  // namespace Engine
}  // namespace Saiga
