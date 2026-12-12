/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The World's piece writes and reads (docs/engine_design.md §12.5; S30 Q3-Q8): the checks at the call (fatal in every
// build, as World::tombstone; the caps refuse without stopping), the commands of a step, the applies (store, the
// next-counter max rule, S22's chunk sequence, onPiecesChanged), the effective view of a chunk's pieces (the stamped
// pieces of the plan minus the removed ones with their overrides, then the placed ones) and onPiecesChanged's fan-out.
// Runs on the main thread (R-PAR-1); the reads are const.

#include "saiga/core/util/assert.h"
#include "saiga/engine/content/ChunkContent.h"
#include "saiga/engine/content/ContentConvert.h"
#include "saiga/engine/content/GenerationPipeline.h"
#include "saiga/engine/core/Log.h"
#include "saiga/engine/pieces/PieceRenderSystem.h"
#include "saiga/engine/pieces/PieceStore.h"
#include "saiga/engine/pieces/PieceTypeList.h"
#include "saiga/engine/save/ChunkStore.h"
#include "saiga/engine/terrain/TerrainEditStore.h"
#include "saiga/engine/world/World.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace Saiga
{
namespace Engine
{
namespace
{
std::string chunkName(const ChunkId& c)
{
    return "space " + std::to_string(c.space) + " chunk (" + std::to_string(c.x) + ", " + std::to_string(c.z) + ")";
}

bool finiteVec(const Vec3& v)
{
    return std::isfinite(v(0)) && std::isfinite(v(1)) && std::isfinite(v(2));
}
}  // namespace

const PieceStats& World::pieceStats() const
{
    return pieceStore->stats;
}

const std::vector<StampedPiece>& World::stampedPieces(ChunkId chunk) const
{
    return pipeline->stampedPieceList(chunk);
}

namespace
{
// PR review: an object's configure / onLoad wrote pieces the load had just installed (as editTerrain)
const char* const kPieceWriteDuringLoad =
    "piece writes are not allowed in configure / onLoad of a load (the load installs the saved pieces)";
}  // namespace

bool World::checkPieceWrite(const PieceKey& key, const char* operation, std::string* error) const
{
    auto fail = [&](const std::string& m)
    {
        if (error) *error = std::string(operation) + ": " + m;
        return false;
    };
    if (!isHost()) return fail("on a client (piece writes are host commands, R-NET-2)");
    if (loadHookPhase != 0) return fail(kPieceWriteDuringLoad);
    // S30a (Q1): until S30b a client never learns of piece modifications
    if (net) return fail("piece writes over the network come with S30b");
    const ChunkId& c = key.chunk;
    if (c.space >= spaceCount()) return fail("unknown space " + std::to_string(c.space));
    const SpaceGeneration& g = pipeline->space(c.space);
    // Q18: S22's sequences exist only in open-world spaces (as tombstones)
    if (!g.openWorld)
        return fail("space " + std::to_string(c.space) + " ('" + g.settings.name +
                    "') is enclosed (piece modifications need an open-world space)");
    if (key.key.generatorSlot != kPlacedPieceSlot && key.key.generatorSlot != kStampedPieceSlot)
        return fail("the slot " + std::to_string(key.key.generatorSlot) +
                    " is not a piece slot (253 placed, 254 stamped)");
    if (c.x < 0 || c.z < 0 || c.x >= g.settings.sizeChunks || c.z >= g.settings.sizeChunks)
        return fail(chunkName(c) + " is outside the space (" + std::to_string(g.settings.sizeChunks) + " x " +
                    std::to_string(g.settings.sizeChunks) + " chunks)");
    if (key.key.generatorSlot == kStampedPieceSlot)
    {
        const size_t n = stampedPieces(c).size();
        if (key.key.counter >= n)
            return fail("stamped piece " + std::to_string(key.key.counter) + " of " + chunkName(c) +
                        " does not exist (" + std::to_string(n) + " stamped pieces)");
    }
    else if (key.key.counter >= kMaxPieceCounter)
        return fail("the counter " + std::to_string(key.key.counter) + " is beyond 2^24");
    return true;
}

bool World::checkPieceKey(PieceKey key, std::string* error) const
{
    return checkPieceWrite(key, "piece", error);
}

bool World::checkPlacePiece(SpaceId space, PieceTypeId type, const Vec3& position, const Quat& rotation,
                            std::string* error) const
{
    return placeChecks(space, type, position, rotation, error, nullptr);
}

bool World::placeChecks(SpaceId space, PieceTypeId type, const Vec3& position, const Quat& rotation, std::string* error,
                        bool* capRefusal) const
{
    auto fail = [&](const std::string& m)
    {
        if (error) *error = "placePiece: " + m;
        return false;
    };
    if (!isHost()) return fail("on a client (piece writes are host commands, R-NET-2)");
    if (loadHookPhase != 0) return fail(kPieceWriteDuringLoad);
    if (net) return fail("piece writes over the network come with S30b");
    if (space >= spaceCount()) return fail("unknown space " + std::to_string(space));
    const SpaceGeneration& g = pipeline->space(space);
    if (!g.openWorld)
        return fail("space " + std::to_string(space) + " ('" + g.settings.name +
                    "') is enclosed (piece modifications need an open-world space)");
    if (!pieceTypeList->find(type)) return fail("unknown piece type " + std::to_string(type));
    if (!finiteVec(position)) return fail("the position is not finite");
    if (!(std::abs(position.y()) <= kMaxPieceHeight))
        return fail("the height " + std::to_string(position.y()) + " is beyond kMaxPieceHeight");
    const double size = double(g.settings.sizeChunks) * chunkSize;
    if (!(position.x() >= 0 && position.x() < size && position.z() >= 0 && position.z() < size))
        return fail("the position (" + std::to_string(position.x()) + ", " + std::to_string(position.z()) +
                    ") is outside the space's chunk range");
    const Vec4 q = rotation.coeffs();
    if (!std::isfinite(q(0)) || !std::isfinite(q(1)) || !std::isfinite(q(2)) || !std::isfinite(q(3)))
        return fail("the rotation is not finite");
    const double n = q.norm();
    if (!(n >= 0.5 && n <= 2)) return fail("the rotation's norm " + std::to_string(n) + " is not in [0.5, 2]");
    // The caps (Q3), with the step's reservations
    ChunkId chunk;
    chunk.space            = space;
    chunk.x                = int32_t(std::floor(position.x() / chunkSize));
    chunk.z                = int32_t(std::floor(position.z() / chunkSize));
    const ChunkPieces* cp  = pieceStore->find(chunk);
    const uint32_t pending = pieceStore->reserved(chunk);
    if (capRefusal) *capRefusal = true;
    if ((cp ? cp->placed.size() : 0) + pending >= kMaxChunkPieces)
        return fail(chunkName(chunk) + " has " + std::to_string(kMaxChunkPieces) + " placed pieces (the cap)");
    if (pieceStore->nextCounter(chunk) >= kMaxPieceCounter)
        return fail(chunkName(chunk) + " has used every counter (2^24 placements)");
    return true;
}

PieceKey World::placePiece(SpaceId space, PieceTypeId type, const Vec3& position, const Quat& rotation,
                           uint64_t ownerCharacter)
{
    checkNotParallel("placePiece");
    exclusiveOnly("placePiece");
    // Refused like the other mutations of a load hook: catchable, the loader reports it as the hook's error
    if (loadHookPhase != 0) throw std::logic_error(kPieceWriteDuringLoad);
    std::string error;
    bool cap = false;
    if (!placeChecks(space, type, position, rotation, &error, &cap))
    {
        // The caps are reachable game states (refused, not fatal); everything else is a programming error
        if (!cap) SAIGA_EXIT_ERROR(error);
        ChunkId chunk;
        chunk.space = space;
        chunk.x     = int32_t(std::floor(position.x() / chunkSize));
        chunk.z     = int32_t(std::floor(position.z() / chunkSize));
        pieceStore->stats.refused++;
        if (std::find(pieceRefusalsLogged.begin(), pieceRefusalsLogged.end(), chunk) == pieceRefusalsLogged.end())
        {
            pieceRefusalsLogged.push_back(chunk);
            SAIGA_LOG("pieces", "%s (refused)", error.c_str());
        }
        return PieceKey();
    }
    PieceKey key;
    key.chunk.space       = space;
    key.chunk.x           = int32_t(std::floor(position.x() / chunkSize));
    key.chunk.z           = int32_t(std::floor(position.z() / chunkSize));
    key.key.generatorSlot = kPlacedPieceSlot;
    key.key.counter       = pieceStore->nextCounter(key.chunk);
    const Quat q          = rotation.normalized();
    if (deferring())
    {
        // Q4: the step-scoped reservation (cleared at the end of the flush)
        pieceStore->reserve(key.chunk, key.key.counter);
        recordOrRun([key, type, position, q, ownerCharacter](World& w)
                    { w.applyPlacePiece(key, type, position, q, ownerCharacter); });
        return key;
    }
    if (!applyPlacePiece(key, type, position, q, ownerCharacter)) return PieceKey();
    return key;
}

bool World::applyPlacePiece(const PieceKey& key, PieceTypeId type, const Vec3& position, const Quat& rotation,
                            uint64_t owner)
{
    const ChunkId& chunk = key.chunk;
    // The placement settles (applied or refused): its reservation no longer counts
    pieceStore->release(chunk, key.key.counter);
    const ChunkPieces* cp = pieceStore->find(chunk);
    TerrainEditStore& st  = *terrainEditStore;
    std::string refusal;
    if (cp && cp->placed.size() >= kMaxChunkPieces)
        refusal = chunkName(chunk) + " has " + std::to_string(kMaxChunkPieces) + " placed pieces";
    else if (cp && cp->findPlaced(key.key.counter))
        refusal = chunkName(chunk) + ": the counter " + std::to_string(key.key.counter) + " is in use";
    else if (st.sequence(chunk) == std::numeric_limits<uint32_t>::max())
        refusal = "the sequence of " + chunkName(chunk) + " is exhausted";
    if (!refusal.empty())
    {
        pieceStore->stats.refused++;
        // Logged once per chunk, as the refusals at the call (review S30a)
        if (std::find(pieceRefusalsLogged.begin(), pieceRefusalsLogged.end(), chunk) == pieceRefusalsLogged.end())
        {
            pieceRefusalsLogged.push_back(chunk);
            SAIGA_LOG("pieces", "placePiece: %s (refused)", refusal.c_str());
        }
        return false;
    }
    const PieceTypeList::Entry* t = pieceTypeList->find(type);
    SAIGA_ASSERT(t, "applyPlacePiece: unknown type");
    // Reserve: S22's entry of a chunk without one
    TerrainEditStore::EntryNode entry;
    if (!st.entry(chunk)) entry = st.makeEntry(chunk);
    PlacedPiece p;
    p.counter  = key.key.counter;
    p.type     = type;
    p.position = position;
    p.rotation = rotation;
    p.owner    = owner;
    p.lightOn  = t->defaultLightOn();
    p.state    = t->state.defaultBytes;
    // Commit
    ChunkPieces& c = pieceStore->get(chunk);
    auto it        = std::lower_bound(c.placed.begin(), c.placed.end(), p.counter,
                                      [](const PlacedPiece& a, uint32_t k) { return a.counter < k; });
    c.placed.insert(it, std::move(p));
    c.nextCounter = std::max(c.nextCounter, key.key.counter + 1);
    if (!entry.empty()) st.insertEntry(std::move(entry));
    st.bumpSequence(chunk);
    pieceStore->stats.placed++;
    onPiecesChanged(chunk, PieceChange::Placed, position);
    return true;
}

void World::removePiece(PieceKey key)
{
    checkNotParallel("removePiece");
    exclusiveOnly("removePiece");
    // Refused like the other mutations of a load hook: catchable, the loader reports it as the hook's error
    if (loadHookPhase != 0) throw std::logic_error(kPieceWriteDuringLoad);
    std::string error;
    if (!checkPieceWrite(key, "removePiece", &error)) SAIGA_EXIT_ERROR(error);
    recordOrRun([key](World& w) { w.applyRemovePiece(key); });
}

void World::applyRemovePiece(const PieceKey& key)
{
    // Existence at the apply (Q7): a missing or removed piece changes nothing
    const std::optional<PieceView> view = pieceViewOf(key);
    if (!view) return;
    const ChunkId& chunk = key.chunk;
    TerrainEditStore& st = *terrainEditStore;
    if (st.sequence(chunk) == std::numeric_limits<uint32_t>::max())
    {
        if (std::find(pieceRefusalsLogged.begin(), pieceRefusalsLogged.end(), chunk) == pieceRefusalsLogged.end())
        {
            pieceRefusalsLogged.push_back(chunk);
            SAIGA_LOG("pieces", "removePiece: the sequence of %s is exhausted (refused)", chunkName(chunk).c_str());
        }
        return;
    }
    TerrainEditStore::EntryNode entry;
    if (!st.entry(chunk)) entry = st.makeEntry(chunk);
    ChunkPieces& c = pieceStore->get(chunk);
    if (key.stamped())
    {
        auto it = std::lower_bound(c.removedStamped.begin(), c.removedStamped.end(), key.key.counter);
        c.removedStamped.insert(it, key.key.counter);
        auto o = std::lower_bound(c.overrides.begin(), c.overrides.end(), key.key.counter,
                                  [](const PieceOverride& a, uint32_t k) { return a.counter < k; });
        if (o != c.overrides.end() && o->counter == key.key.counter) c.overrides.erase(o);
    }
    else
    {
        auto it = std::lower_bound(c.placed.begin(), c.placed.end(), key.key.counter,
                                   [](const PlacedPiece& a, uint32_t k) { return a.counter < k; });
        SAIGA_ASSERT(it != c.placed.end() && it->counter == key.key.counter);
        c.placed.erase(it);
    }
    if (!entry.empty()) st.insertEntry(std::move(entry));
    st.bumpSequence(chunk);
    pieceStore->stats.removed++;
    onPiecesChanged(chunk, PieceChange::Removed, view->position);
}

void World::setPieceLight(PieceKey key, bool on)
{
    checkNotParallel("setPieceLight");
    exclusiveOnly("setPieceLight");
    // Refused like the other mutations of a load hook: catchable, the loader reports it as the hook's error
    if (loadHookPhase != 0) throw std::logic_error(kPieceWriteDuringLoad);
    std::string error;
    if (!checkPieceWrite(key, "setPieceLight", &error)) SAIGA_EXIT_ERROR(error);
    recordOrRun([key, on](World& w) { w.applyPieceUpdate(key, on, std::nullopt); });
}

void World::setPieceStateBytes(PieceKey key, const std::string& structName, std::vector<uint8_t> bytes)
{
    checkNotParallel("setPieceState");
    exclusiveOnly("setPieceState");
    // Refused like the other mutations of a load hook: catchable, the loader reports it as the hook's error
    if (loadHookPhase != 0) throw std::logic_error(kPieceWriteDuringLoad);
    std::string error;
    if (!checkPieceWrite(key, "setPieceState", &error)) SAIGA_EXIT_ERROR(error);
    // The struct of an existing piece's type (a piece placed earlier in the running phase is checked at the apply)
    if (const std::optional<PieceView> view = pieceViewOf(key))
    {
        const PieceTypeList::Entry* t = pieceTypeList->find(view->type);
        if (t->state.name != structName)
            SAIGA_EXIT_ERROR("setPieceState: the piece type '" + t->name + "' has the state struct '" + t->state.name +
                             "', not '" + structName + "'");
        if (!t->state.valid(bytes.data(), bytes.size(), &error))
            SAIGA_EXIT_ERROR("setPieceState: invalid state of '" + t->name + "': " + error);
    }
    if (bytes.size() > kMaxPieceStateBytes) SAIGA_EXIT_ERROR("setPieceState: more than kMaxPieceStateBytes");
    recordOrRun(
        [key, structName, b = std::move(bytes)](World& w) mutable
        {
            // A piece of another type at the apply (a key of a refused placement), or state bytes that its type's
            // reader refuses (a piece placed earlier in this phase is only checked here; review S30a): as a missing
            // piece
            const std::optional<PieceView> view = w.pieceViewOf(key);
            if (view)
            {
                const PieceTypeList::Entry* t = w.pieceTypes().find(view->type);
                if (t->state.name != structName || !t->state.valid(b.data(), b.size(), nullptr))
                {
                    w.pieceStore->stats.missing++;
                    return;
                }
            }
            w.applyPieceUpdate(key, std::nullopt, std::move(b));
        });
}

const std::vector<uint8_t>* World::pieceStateBytes(PieceKey key, const std::string& structName) const
{
    exclusiveOnly("pieces");
    const std::optional<PieceView> view = pieceViewOf(key);
    if (!view) return nullptr;
    const PieceTypeList::Entry* t = pieceTypeList->find(view->type);
    if (t->state.name != structName)
        SAIGA_EXIT_ERROR("World::pieceState: the piece type '" + t->name + "' has the state struct '" + t->state.name +
                         "', not '" + structName + "'");
    return view->state;
}

void World::applyPieceUpdate(const PieceKey& key, const std::optional<bool>& lightOn,
                             const std::optional<std::vector<uint8_t>>& state)
{
    const std::optional<PieceView> view = pieceViewOf(key);
    if (!view)
    {
        pieceStore->stats.missing++;
        if (!pieceMissingLogged)
        {
            pieceMissingLogged = true;
            SAIGA_LOG("pieces", "a state or light write of a missing piece (%s, slot %u, counter %u) changes nothing",
                      chunkName(key.chunk).c_str(), key.key.generatorSlot, key.key.counter);
        }
        return;
    }
    const bool newLight               = lightOn.value_or(view->lightOn);
    const std::vector<uint8_t>& oldSt = *view->state;
    const bool lightChanged           = newLight != view->lightOn;
    const bool stateChanged           = state && *state != oldSt;
    if (!lightChanged && !stateChanged) return;
    const ChunkId& chunk = key.chunk;
    TerrainEditStore& st = *terrainEditStore;
    if (st.sequence(chunk) == std::numeric_limits<uint32_t>::max())
    {
        if (std::find(pieceRefusalsLogged.begin(), pieceRefusalsLogged.end(), chunk) == pieceRefusalsLogged.end())
        {
            pieceRefusalsLogged.push_back(chunk);
            SAIGA_LOG("pieces", "a piece write: the sequence of %s is exhausted (refused)", chunkName(chunk).c_str());
        }
        return;
    }
    const std::vector<uint8_t> newState = stateChanged ? *state : oldSt;
    TerrainEditStore::EntryNode entry;
    if (!st.entry(chunk)) entry = st.makeEntry(chunk);
    ChunkPieces& c = pieceStore->get(chunk);
    if (key.stamped())
    {
        const PieceTypeList::Entry* t = pieceTypeList->find(view->type);
        auto o                        = std::lower_bound(c.overrides.begin(), c.overrides.end(), key.key.counter,
                                                         [](const PieceOverride& a, uint32_t k) { return a.counter < k; });
        const bool exists             = o != c.overrides.end() && o->counter == key.key.counter;
        // An override equal to the type's defaults is erased
        if (newLight == t->defaultLightOn() && newState == t->state.defaultBytes)
        {
            if (exists) c.overrides.erase(o);
        }
        else if (exists)
        {
            o->lightOn = newLight;
            o->state   = newState;
        }
        else
        {
            PieceOverride v;
            v.counter = key.key.counter;
            v.lightOn = newLight;
            v.state   = newState;
            c.overrides.insert(o, std::move(v));
        }
    }
    else
    {
        PlacedPiece* p = c.findPlaced(key.key.counter);
        SAIGA_ASSERT(p);
        p->lightOn = newLight;
        p->state   = newState;
    }
    pieceStore->eraseIfEmpty(chunk);
    if (!entry.empty()) st.insertEntry(std::move(entry));
    st.bumpSequence(chunk);
    if (stateChanged)
    {
        pieceStore->stats.stateChanges++;
        onPiecesChanged(chunk, PieceChange::State, view->position);
    }
    if (lightChanged)
    {
        pieceStore->stats.lightChanges++;
        onPiecesChanged(chunk, PieceChange::Light, view->position);
    }
}

std::optional<PieceView> World::pieceViewOf(const PieceKey& key) const
{
    const ChunkId& c = key.chunk;
    if (c.space >= spaceCount()) return std::nullopt;
    const SpaceGeneration& g = pipeline->space(c.space);
    if (c.x < 0 || c.z < 0 || c.x >= g.settings.sizeChunks || c.z >= g.settings.sizeChunks) return std::nullopt;
    const ChunkPieces* cp = pieceStore->find(c);
    PieceView v;
    v.key = key;
    if (key.key.generatorSlot == kStampedPieceSlot)
    {
        const std::vector<StampedPiece>& list = stampedPieces(c);
        if (key.key.counter >= list.size() || (cp && cp->stampedRemoved(key.key.counter))) return std::nullopt;
        const StampedPiece& s         = list[key.key.counter];
        const PieceTypeList::Entry* t = pieceTypeList->find(s.type);
        if (!t) return std::nullopt;
        v.type                 = t->id;
        v.position             = contentPosition(s.x, s.y, s.z);
        v.rotation             = contentRotation(s.yaw);
        v.stamped              = true;
        const PieceOverride* o = cp ? cp->findOverride(key.key.counter) : nullptr;
        v.lightOn              = o ? o->lightOn : t->defaultLightOn();
        v.state                = o ? &o->state : &t->state.defaultBytes;
        return v;
    }
    if (key.key.generatorSlot != kPlacedPieceSlot || !cp) return std::nullopt;
    const PlacedPiece* p = cp->findPlaced(key.key.counter);
    if (!p) return std::nullopt;
    v.type     = p->type;
    v.position = p->position;
    v.rotation = p->rotation;
    v.owner    = p->owner;
    v.lightOn  = p->lightOn;
    v.state    = &p->state;
    return v;
}

std::optional<PieceView> World::piece(PieceKey key) const
{
    exclusiveOnly("pieces");
    return pieceViewOf(key);
}

void World::forEachPiece(ChunkId chunk, const std::function<void(const PieceView&)>& fn) const
{
    exclusiveOnly("pieces");
    if (chunk.space >= spaceCount()) return;
    const SpaceGeneration& g = pipeline->space(chunk.space);
    if (chunk.x < 0 || chunk.z < 0 || chunk.x >= g.settings.sizeChunks || chunk.z >= g.settings.sizeChunks) return;
    PieceKey key;
    key.chunk = chunk;
    // The stamped count first: a callback may load a save with other pins, which clears the stamped lists (PR review);
    // each key is resolved again before its visit
    const uint32_t stampedCount = uint32_t(stampedPieces(chunk).size());
    key.key.generatorSlot       = kStampedPieceSlot;
    for (uint32_t i = 0; i < stampedCount; ++i)
    {
        key.key.counter = i;
        if (const std::optional<PieceView> v = pieceViewOf(key)) fn(*v);
    }
    // The placed counters first: a callback may write pieces between steps (a removal erases from the store), so
    // each key is resolved again before its visit (PR review)
    const ChunkPieces* cp = pieceStore->find(chunk);
    if (!cp) return;
    std::vector<uint32_t> counters;
    counters.reserve(cp->placed.size());
    for (const PlacedPiece& p : cp->placed) counters.push_back(p.counter);
    key.key.generatorSlot = kPlacedPieceSlot;
    for (uint32_t counter : counters)
    {
        key.key.counter = counter;
        if (const std::optional<PieceView> v = pieceViewOf(key)) fn(*v);
    }
}

void World::onPiecesChanged(const ChunkId& chunk, PieceChange kind, const Vec3& position)
{
    // S25: the chunk's pieces differ from the newest commit (host; not inside a load: a blob load marks its chunks
    // itself, a directory open starts clean)
    if (isHost() && !installingPieces) store->markDirty(chunk);
    if (kind == PieceChange::State) return;
    pieceRenderSys->piecesChanged(chunk, kind);
    if (kind == PieceChange::Light) return;
    physicsPtr->piecesChanged(chunk, kind, position);
}

}  // namespace Engine
}  // namespace Saiga
