/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/engine/net/PieceMessages.h"

#include "saiga/core/util/assert.h"
#include "saiga/engine/net/WireFormat.h"

#include <cmath>

namespace Saiga
{
namespace Engine
{
void encodePieceModification(uint32_t epoch, SpaceId space, const std::vector<PieceEntry>& entries,
                             std::vector<uint8_t>& out)
{
    SAIGA_ASSERT(!entries.empty() && entries.size() <= kMaxPieceEntries, "PieceModification: 1..1024 entries");
    out.clear();
    putU32(out, epoch);
    putU16(out, space);
    putU16(out, uint16_t(entries.size()));
    for (const PieceEntry& e : entries)
    {
        SAIGA_ASSERT(e.state.size() <= kMaxPieceStateBytes, "PieceModification: a state above kMaxPieceStateBytes");
        putI32(out, e.x);
        putI32(out, e.z);
        putU32(out, e.sequence);
        putU8(out, uint8_t(e.op));
        putU8(out, e.slot);
        putU32(out, e.counter);
        if (e.op == PieceOp::Place)
        {
            putU16(out, e.type);
            for (int k = 0; k < 3; ++k) putF64(out, e.position(k));
            putF64(out, e.rotation.w());
            putF64(out, e.rotation.x());
            putF64(out, e.rotation.y());
            putF64(out, e.rotation.z());
            putU64(out, e.owner);
        }
        if (e.op != PieceOp::Remove)
        {
            putU8(out, e.lightOn ? 1 : 0);
            putU16(out, uint16_t(e.state.size()));
            out.insert(out.end(), e.state.begin(), e.state.end());
        }
    }
}

bool decodePieceModification(const uint8_t* data, size_t size, PieceModificationMessage& out, std::string& error)
{
    out = PieceModificationMessage();
    WireReader r(data, size);
    out.epoch            = r.u32();
    out.space            = r.u16();
    const uint16_t count = r.u16();
    if (!r.ok) return (error = "PieceModification: truncated header", false);
    // An entry takes at least 18 bytes (a removal)
    if (count == 0 || count > kMaxPieceEntries || size_t(count) * 18 > r.remaining())
        return (error = "PieceModification: an entry count not in 1..1024 or above the payload (" +
                        std::to_string(count) + ")",
                false);
    out.entries.resize(count);
    for (size_t i = 0; i < out.entries.size(); ++i)
    {
        PieceEntry& e        = out.entries[i];
        const std::string at = "PieceModification: entry " + std::to_string(i) + ": ";
        e.x                  = r.i32();
        e.z                  = r.i32();
        e.sequence           = r.u32();
        const uint8_t op     = r.u8();
        e.slot               = r.u8();
        e.counter            = r.u32();
        if (!r.ok) return (error = at + "truncated", false);
        if (op > uint8_t(PieceOp::Update)) return (error = at + "an unknown op " + std::to_string(op), false);
        e.op = PieceOp(op);
        if (e.slot != kPlacedPieceSlot && e.slot != kStampedPieceSlot)
            return (error = at + "the slot " + std::to_string(e.slot) + " is not a piece slot", false);
        if (e.op == PieceOp::Place && e.slot != kPlacedPieceSlot)
            return (error = at + "a placement of a stamped piece (slot 254)", false);
        if (e.counter >= kMaxPieceCounter) return (error = at + "a counter beyond 2^24", false);
        if (e.op == PieceOp::Place)
        {
            e.type      = r.u16();
            double v[7] = {0, 0, 0, 0, 0, 0, 0};
            for (double& x : v) x = r.f64();
            e.owner = r.u64();
            if (!r.ok) return (error = at + "truncated", false);
            for (double x : v)
                if (!std::isfinite(x)) return (error = at + "a non-finite pose", false);
            if (!(std::abs(v[1]) <= kMaxPieceHeight)) return (error = at + "a height beyond kMaxPieceHeight", false);
            e.position = Vec3(v[0], v[1], v[2]);
            e.rotation = Quat(v[3], v[4], v[5], v[6]);
            if (!(std::abs(e.rotation.coeffs().norm() - 1) < 1e-6)) return (error = at + "not a unit rotation", false);
        }
        if (e.op != PieceOp::Remove)
        {
            const uint8_t light = r.u8();
            const uint16_t n    = r.u16();
            if (!r.ok) return (error = at + "truncated", false);
            if (light > 1) return (error = at + "a light byte " + std::to_string(light) + " (0 or 1)", false);
            e.lightOn = light != 0;
            if (n > kMaxPieceStateBytes)
                return (error = at + "a state of " + std::to_string(n) + " bytes (at most " +
                                std::to_string(kMaxPieceStateBytes) + ")",
                        false);
            const uint8_t* b = r.bytes(n);
            if (!r.ok) return (error = at + "a truncated state", false);
            e.state.assign(b, b + n);
        }
    }
    if (!r.atEnd()) return (error = "PieceModification: bytes left over", false);
    return true;
}

}  // namespace Engine
}  // namespace Saiga
