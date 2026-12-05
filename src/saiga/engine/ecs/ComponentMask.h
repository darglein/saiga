/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "saiga/core/util/BitOps.h"
#include "saiga/engine/ecs/Ids.h"

#include <array>
#include <cstdint>

namespace Saiga
{
namespace Engine
{
// One bit per component ID (256 bits; docs/engine_design.md §7.1)
class ComponentMask
{
   public:
    void set(ComponentId id) { bits[id >> 6] |= uint64_t(1) << (id & 63); }
    void reset(ComponentId id) { bits[id >> 6] &= ~(uint64_t(1) << (id & 63)); }
    bool test(ComponentId id) const { return (bits[id >> 6] >> (id & 63)) & 1; }

    // Every bit of other is set in this mask
    bool containsAll(const ComponentMask& other) const
    {
        for (size_t i = 0; i < bits.size(); ++i)
            if ((bits[i] & other.bits[i]) != other.bits[i]) return false;
        return true;
    }
    // Some bit is set in both masks (S26c: the scheduler's conflict test)
    bool intersects(const ComponentMask& other) const
    {
        return ((bits[0] & other.bits[0]) | (bits[1] & other.bits[1]) | (bits[2] & other.bits[2]) |
                (bits[3] & other.bits[3])) != 0;
    }
    // The union with other
    ComponentMask& operator|=(const ComponentMask& other)
    {
        for (size_t i = 0; i < bits.size(); ++i) bits[i] |= other.bits[i];
        return *this;
    }
    bool any() const { return (bits[0] | bits[1] | bits[2] | bits[3]) != 0; }
    void clear() { bits = {}; }
    // The number of set bits
    int count() const { return popCount64(bits[0]) + popCount64(bits[1]) + popCount64(bits[2]) + popCount64(bits[3]); }
    // Calls fn(ComponentId) for every set bit in ascending ID order (each 64-bit word is copied before its bits are
    // visited: iterate a copy of the mask if fn changes it)
    template <class F>
    void forEachSet(F&& fn) const
    {
        for (size_t w = 0; w < bits.size(); ++w)
            forEachSetBit64(bits[w], [&](int b) { fn(ComponentId(w * 64 + size_t(b))); });
    }

    bool operator==(const ComponentMask& o) const { return bits == o.bits; }
    bool operator!=(const ComponentMask& o) const { return bits != o.bits; }

    const std::array<uint64_t, 4>& words() const { return bits; }

   private:
    std::array<uint64_t, 4> bits = {};
};

}  // namespace Engine
}  // namespace Saiga
