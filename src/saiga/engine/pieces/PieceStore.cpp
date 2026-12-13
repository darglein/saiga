/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/engine/pieces/PieceStore.h"

#include <algorithm>
#include <cstdint>

namespace Saiga
{
namespace Engine
{
const PlacedPiece* ChunkPieces::findPlaced(uint32_t counter) const
{
    auto it = std::lower_bound(placed.begin(), placed.end(), counter,
                               [](const PlacedPiece& p, uint32_t c) { return p.counter < c; });
    return it != placed.end() && it->counter == counter ? &*it : nullptr;
}

PlacedPiece* ChunkPieces::findPlaced(uint32_t counter)
{
    return const_cast<PlacedPiece*>(static_cast<const ChunkPieces*>(this)->findPlaced(counter));
}

bool ChunkPieces::stampedRemoved(uint32_t counter) const
{
    return std::binary_search(removedStamped.begin(), removedStamped.end(), counter);
}

const PieceOverride* ChunkPieces::findOverride(uint32_t counter) const
{
    auto it = std::lower_bound(overrides.begin(), overrides.end(), counter,
                               [](const PieceOverride& p, uint32_t c) { return p.counter < c; });
    return it != overrides.end() && it->counter == counter ? &*it : nullptr;
}

const ChunkPieces* PieceStore::find(const ChunkId& chunk) const
{
    auto it = map.find(chunk);
    return it == map.end() ? nullptr : &it->second;
}

void PieceStore::eraseIfEmpty(const ChunkId& chunk)
{
    auto it = map.find(chunk);
    if (it != map.end() && it->second.empty()) map.erase(it);
}

void PieceStore::set(const ChunkId& chunk, ChunkPieces pieces)
{
    if (pieces.empty())
        map.erase(chunk);
    else
        map[chunk] = std::move(pieces);
}

std::vector<ChunkId> PieceStore::chunksOf(SpaceId space) const
{
    std::vector<ChunkId> out;
    for (auto it = map.lower_bound(ChunkId{space, INT32_MIN, INT32_MIN}); it != map.end() && it->first.space == space;
         ++it)
        out.push_back(it->first);
    return out;
}

void PieceStore::insertPlaced(const ChunkId& chunk, PlacedPiece&& piece)
{
    ChunkPieces& c     = map[chunk];
    const uint32_t key = piece.counter;
    auto it            = std::lower_bound(c.placed.begin(), c.placed.end(), key,
                                          [](const PlacedPiece& a, uint32_t k) { return a.counter < k; });
    c.placed.insert(it, std::move(piece));
    c.nextCounter = std::max(c.nextCounter, key + 1);
}

void PieceStore::remove(const PieceKey& key)
{
    ChunkPieces& c         = map[key.chunk];
    const uint32_t counter = key.key.counter;
    auto byCounter         = [](const auto& a, uint32_t k) { return a.counter < k; };
    if (key.stamped())
    {
        auto it = std::lower_bound(c.removedStamped.begin(), c.removedStamped.end(), counter);
        if (it == c.removedStamped.end() || *it != counter) c.removedStamped.insert(it, counter);
        auto o = std::lower_bound(c.overrides.begin(), c.overrides.end(), counter, byCounter);
        if (o != c.overrides.end() && o->counter == counter) c.overrides.erase(o);
    }
    else
    {
        auto it = std::lower_bound(c.placed.begin(), c.placed.end(), counter, byCounter);
        if (it != c.placed.end() && it->counter == counter) c.placed.erase(it);
    }
    eraseIfEmpty(key.chunk);
}

void PieceStore::update(const PieceKey& key, bool lightOn, const std::vector<uint8_t>& state, bool defaultLightOn,
                        const std::vector<uint8_t>& defaultState)
{
    ChunkPieces& c         = map[key.chunk];
    const uint32_t counter = key.key.counter;
    if (key.stamped())
    {
        auto o            = std::lower_bound(c.overrides.begin(), c.overrides.end(), counter,
                                             [](const PieceOverride& a, uint32_t k) { return a.counter < k; });
        const bool exists = o != c.overrides.end() && o->counter == counter;
        if (lightOn == defaultLightOn && state == defaultState)
        {
            if (exists) c.overrides.erase(o);
        }
        else if (exists)
        {
            o->lightOn = lightOn;
            o->state   = state;
        }
        else
        {
            PieceOverride v;
            v.counter = counter;
            v.lightOn = lightOn;
            v.state   = state;
            c.overrides.insert(o, std::move(v));
        }
    }
    else if (PlacedPiece* p = c.findPlaced(counter))
    {
        p->lightOn = lightOn;
        p->state   = state;
    }
    eraseIfEmpty(key.chunk);
}

uint32_t PieceStore::reserved(const ChunkId& chunk) const
{
    auto it = reservations.find(chunk);
    return it == reservations.end() ? 0 : uint32_t(it->second.size());
}

uint32_t PieceStore::nextCounter(const ChunkId& chunk) const
{
    const ChunkPieces* cp = find(chunk);
    uint32_t next         = cp ? cp->nextCounter : 0;
    auto it               = reservations.find(chunk);
    if (it != reservations.end() && !it->second.empty()) next = std::max(next, *it->second.rbegin() + 1);
    return next;
}

void PieceStore::release(const ChunkId& chunk, uint32_t counter)
{
    auto it = reservations.find(chunk);
    if (it == reservations.end()) return;
    it->second.erase(counter);
    if (it->second.empty()) reservations.erase(it);
}

}  // namespace Engine
}  // namespace Saiga
