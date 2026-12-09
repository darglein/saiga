/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The terrain colliders of chunks (S28 P11, P13): the height field from the integer heights, the synchronous patches of
// terrain edits (block-aligned, grown by one block; a value beyond the shape's range or a rectangle of more than half
// of the chunk rebuilds the shape), the rebuild.

#include "saiga/engine/physics/internal/JoltIncludes.h"
#ifndef JPH_DOUBLE_PRECISION
#    error "the physics sources need JPH_DOUBLE_PRECISION"
#endif

#include "saiga/core/math/TerrainSurface.h"
#include "saiga/engine/content/ChunkContent.h"
#include "saiga/engine/core/Log.h"
#include "saiga/engine/physics/internal/Convert.h"
#include "saiga/engine/physics/internal/PhysicsWorldImpl.h"
#include "saiga/engine/physics/internal/TerrainCollider.h"
#include "saiga/engine/terrain/TerrainEditStore.h"
#include "saiga/engine/world/World.h"

#include <algorithm>

namespace Saiga
{
namespace Engine
{
namespace PhysicsDetail
{
bool chunkHeights(const ChunkBase& base, const TerrainEditStore::FrozenTerrain& deltas, ChunkHeights& out)
{
    if (!base.heights || base.samplesPerSide <= 1) return false;
    const int32_t n = base.samplesPerSide;
    out.samples     = n;
    out.spacing     = base.baseSpacing;
    out.heights     = *base.heights;
    out.ref         = *std::min_element(out.heights.begin(), out.heights.end());
    if (!deltas.blocks.empty())
    {
        std::vector<int32_t> d;
        deltas.dense(d);
        if (deltas.N == n)
            for (size_t i = 0; i < out.heights.size(); ++i) out.heights[i] = clampTerrainHeight(out.heights[i] + d[i]);
    }
    return true;
}

JPH::Ref<JPH::HeightFieldShape> buildHeightField(const ChunkHeights& h, const PhysicsConfig& config, double margin,
                                                 std::string& error)
{
    const size_t count = size_t(h.samples) * size_t(h.samples);
    std::vector<float> values(count);
    float lo = 0, hi = 0;
    for (size_t i = 0; i < count; ++i)
    {
        // |h - ref| < 2^24 height units with a power-of-two scale: exact in float
        values[i] = float(double(int64_t(h.heights[i]) - h.ref) * kHeightUnit);
        lo        = i == 0 ? values[i] : std::min(lo, values[i]);
        hi        = i == 0 ? values[i] : std::max(hi, values[i]);
    }
    JPH::HeightFieldShapeSettings s(values.data(), JPH::Vec3::sZero(),
                                    JPH::Vec3(float(h.spacing), 1.0f, float(h.spacing)), JPH::uint32(h.samples));
    s.mBlockSize                      = JPH::uint32(config.terrainBlockSize);
    s.mBitsPerSample                  = JPH::uint32(config.terrainBitsPerSample);
    s.mMinHeightValue                 = lo - float(margin);
    s.mMaxHeightValue                 = hi + float(margin);
    JPH::ShapeSettings::ShapeResult r = s.Create();
    if (r.HasError())
    {
        error = r.GetError().c_str();
        return nullptr;
    }
    // A fresh shape owned by this reference: patched in place by SetHeights (main thread)
    return JPH::Ref<JPH::HeightFieldShape>(
        const_cast<JPH::HeightFieldShape*>(static_cast<const JPH::HeightFieldShape*>(r.Get().GetPtr())));
}

}  // namespace PhysicsDetail

using namespace PhysicsDetail;

void PhysicsWorld::Impl::patchTerrain(const ChunkId& chunk, ChunkColliders& c, const SampleRect& box)
{
    if (!c.heightField || c.terrain.IsInvalid()) return;
    SpaceSystem* sys = space(chunk.space);
    if (!sys) return;
    const int64_t S  = c.samples - 1;
    const int64_t i0 = int64_t(chunk.x) * S, k0 = int64_t(chunk.z) * S;
    const int64_t x0 = std::max<int64_t>(0, box.i0 - i0), x1 = std::min<int64_t>(S, box.i1 - i0);
    const int64_t z0 = std::max<int64_t>(0, box.k0 - k0), z1 = std::min<int64_t>(S, box.k1 - k0);
    if (x1 < x0 || z1 < z0) return;
    // Block-aligned, grown by one block on every side, clipped to the padded sample count
    const int64_t B = int64_t(c.heightField->GetBlockSize()), padded = int64_t(c.heightField->GetSampleCount());
    const int64_t ax0 = std::max<int64_t>(0, (x0 / B) * B - B), az0 = std::max<int64_t>(0, (z0 / B) * B - B);
    const int64_t ax1 = std::min<int64_t>(padded, (x1 / B + 1) * B + B);
    const int64_t az1 = std::min<int64_t>(padded, (z1 / B + 1) * B + B);
    const int64_t sx = ax1 - ax0, sz = az1 - az0;
    // A rectangle of more than half of the chunk: one rebuild instead
    if (sx * sz * 2 > padded * padded)
    {
        rebuildTerrain(chunk, c);
        return;
    }
    const float lo = c.heightField->GetMinHeightValue(), hi = c.heightField->GetMaxHeightValue();
    // The ring around the changed samples keeps its values (read back from the shape: Jolt re-quantizes them anyway);
    // at 16 bits only the changed samples are read exactly (S28b: the hook reads of a headless world dominated the
    // patch)
    std::vector<float> values(size_t(sx * sz));
    c.heightField->GetHeights(JPH::uint(ax0), JPH::uint(az0), JPH::uint(sx), JPH::uint(sz), values.data(), sx);
    // Below 16 bits per sample Jolt's re-quantization of the ring drifts with every patch (the S28a measurement:
    // 8 bits, 1.6 cm -> 18 cm after 600 patches), so the whole rectangle is read exactly there (CodeRabbit); at 16 bits
    // the read-back ring stays within its quantization step
    const bool exactRing = cfg.terrainBitsPerSample < 16;
    const int64_t rx0 = exactRing ? ax0 : x0, rz0 = exactRing ? az0 : z0;
    const int64_t rx1 = exactRing ? std::min<int64_t>(S, ax1 - 1) : x1,
                  rz1 = exactRing ? std::min<int64_t>(S, az1 - 1) : z1;
    for (int64_t z = rz0; z <= rz1; ++z)
        for (int64_t x = rx0; x <= rx1; ++x)
        {
            const int32_t h = w.terrainSample(chunk.space, i0 + x, k0 + z);
            const float v   = float(double(int64_t(h) - c.ref) * kHeightUnit);
            // The edit margin is exhausted: the shape's range is fixed at its creation
            if (v < lo || v > hi)
            {
                rebuildTerrain(chunk, c);
                return;
            }
            values[size_t((z - az0) * sx + (x - ax0))] = v;
        }
    const JPH::Vec3 com = c.heightField->GetCenterOfMass();
    c.heightField->SetHeights(JPH::uint(ax0), JPH::uint(az0), JPH::uint(sx), JPH::uint(sz), values.data(), sx,
                              tempAllocator());
    JPH::BodyInterface& bi = sys->system->GetBodyInterfaceNoLock();
    bi.NotifyShapeChanged(c.terrain, com, false, JPH::EActivation::DontActivate);
    // The bodies over the patched area wake (a resting box falls into a crater)
    const JPH::RVec3 origin = heightFieldPosition(chunk, c.ref);
    const double sp         = double(c.spacing);
    JPH::AABox world(JPH::Vec3(float(double(ax0) * sp + origin.GetX()), float(double(lo) + origin.GetY() - 1.0),
                               float(double(az0) * sp + origin.GetZ())),
                     JPH::Vec3(float(double(std::min<int64_t>(ax1, S)) * sp + origin.GetX()),
                               float(double(hi) + origin.GetY() + 1.0),
                               float(double(std::min<int64_t>(az1, S)) * sp + origin.GetZ())));
    bi.ActivateBodiesInAABox(world, {}, {});
    statistics.patches++;
    statistics.patchSamples += uint64_t(sx * sz);
}

void PhysicsWorld::Impl::rebuildTerrain(const ChunkId& chunk, ChunkColliders& c)
{
    SpaceSystem* sys = space(chunk.space);
    if (!sys || c.terrain.IsInvalid()) return;
    ChunkHeights h;
    if (!currentHeights(chunk, h)) return;
    std::string error;
    JPH::Ref<JPH::HeightFieldShape> shape =
        buildHeightField(h, cfg, w.spaceTemplate(chunk.space).terrainEditMargin, error);
    if (!shape)
    {
        SAIGA_LOG("physics", "the terrain collider of chunk (%d, %d, %d) could not be rebuilt: %s", int(chunk.space),
                  chunk.x, chunk.z, error.c_str());
        return;
    }
    JPH::BodyInterface& bi = sys->system->GetBodyInterfaceNoLock();
    // P9: the touching sets of the collider start empty
    eraseContactsOfBody(chunk.space, c.terrain);
    bi.SetShape(c.terrain, shape.GetPtr(), false, JPH::EActivation::DontActivate);
    bi.SetPositionAndRotation(c.terrain, heightFieldPosition(chunk, h.ref), JPH::Quat::sIdentity(),
                              JPH::EActivation::DontActivate);
    c.heightField = shape;
    c.ref         = h.ref;
    // Every body over the chunk wakes
    const double lo = double(c.heightField->GetMinHeightValue()) + double(h.ref) * kHeightUnit;
    const double hi = double(c.heightField->GetMaxHeightValue()) + double(h.ref) * kHeightUnit;
    const double x = double(chunk.x) * chunkSize, z = double(chunk.z) * chunkSize;
    bi.ActivateBodiesInAABox(JPH::AABox(JPH::Vec3(float(x), float(lo - 1), float(z)),
                                        JPH::Vec3(float(x + chunkSize), float(hi + 1), float(z + chunkSize))),
                             {}, {});
    statistics.rebuilds++;
}

}  // namespace Engine
}  // namespace Saiga
