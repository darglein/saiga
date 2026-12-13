/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The fort of game_world (S30a): its piece types, meshes, collision assets, placement and scenario.

#include "games/world/Fort.h"

#include "saiga/engine/pieces/PieceRenderSystem.h"
#include "saiga/engine/pieces/PieceStore.h"
#include "saiga/engine/sync/RecordingRenderSink.h"
#include "saiga/engine/tools/ScenarioWorld.h"

#include "games/common/GameMath.h"
#include "games/common/Mesh.h"
#include "games/common/RenderAssets.h"

#include <algorithm>
#include <cmath>

namespace Saiga
{
namespace Game
{
using namespace Engine;
using namespace MeshBuilder;

namespace
{
constexpr const char* kWallMesh   = "world/fort_wall";
constexpr const char* kPillarMesh = "world/fort_pillar";
constexpr const char* kTorchMesh  = "world/fort_torch";

// The fort's layout: a square of 12 m (walls of 2 m between the pillars at the corners), two rows of walls
constexpr double kHalfSide = 6;
constexpr int kRows        = 2;
constexpr double kWallHigh = 1.5;
constexpr int kSegments    = 5;  // per side; the front leaves out the middle one (the gate)

constexpr PieceTypeId kWall   = PieceTypeId(FortPiece::Wall);
constexpr PieceTypeId kPillar = PieceTypeId(FortPiece::Pillar);
constexpr PieceTypeId kTorch  = PieceTypeId(FortPiece::Torch);

MeshData moved(const MeshData& m, const Vec3& t)
{
    MeshData out;
    out.append(m, transformMatrix(t, Quat::Identity()));
    return out;
}

CollisionMeshData boxAsset(const Vec3& half)
{
    // Standing on its origin (1/1024 m)
    CollisionPart p;
    p.kind    = CollisionPart::Kind::Box;
    p.extents = {int32_t(half.x() * 1024), int32_t(half.y() * 1024), int32_t(half.z() * 1024)};
    p.centre  = {0, int32_t(half.y() * 1024), 0};
    CollisionMeshData d;
    d.parts.push_back(p);
    return d;
}

const Vec3 kWallHalf(1, kWallHigh / 2, 0.25);
const Vec3 kPillarHalf(0.4, 1.5, 0.4);
}  // namespace

void fortPieceTypes(PieceTypeList& list)
{
    PieceTypeInfo wall;
    wall.halfExtents = kWallHalf;
    wall.boxOffset   = Vec3(0, kWallHalf.y(), 0);
    wall.collider    = "world/fort_wall";
    list.add<WallState>(kWall, "world/wall", kWallMesh, wall);
    PieceTypeInfo pillar;
    pillar.halfExtents = kPillarHalf;
    pillar.boxOffset   = Vec3(0, kPillarHalf.y(), 0);
    pillar.collider    = "world/fort_pillar";
    list.add(kPillar, "world/pillar", kPillarMesh, pillar);
    PieceTypeInfo torch;
    torch.halfExtents = Vec3(0.1, 0.65, 0.1);
    torch.boxOffset   = Vec3(0, 0.65, 0);
    LightSource light;
    light.color            = Vec3(1, 0.6, 0.28);
    light.lumen            = 900;
    light.range            = 14;
    light.offset           = Vec3(0, 1.3, 0);
    light.flickerAmplitude = 0.25;
    light.flickerFrequency = 5;
    torch.light            = light;
    list.add(kTorch, "world/torch", kTorchMesh, torch);
}

void fortRenderAssets(World& w)
{
    const Vulkan::MaterialId flat = w.registerMaterial("world/fort_flat", demoMaterial());
    Vulkan::MaterialData glow     = demoMaterial();
    glow.emissive                 = vec3(1.0f, 0.65f, 0.3f);
    const Vulkan::MaterialId fire = w.registerMaterial("world/fort_glow", glow);
    const Vec3 stone(0.46, 0.43, 0.39), dark(0.3, 0.28, 0.26), wood(0.35, 0.22, 0.1);
    registerDemoMesh(w, kWallMesh, [stone]() { return box(kWallHalf, stone, Vec3(0, kWallHalf.y(), 0)); }, flat, 800);
    registerDemoMesh(
        w, kPillarMesh, [dark]() { return box(kPillarHalf, dark, Vec3(0, kPillarHalf.y(), 0)); }, flat, 800);
    // The post and its flame in one mesh with the glowing material (a material is per mesh)
    registerDemoMesh(
        w, kTorchMesh,
        [wood]()
        {
            MeshData out = moved(cylinder(0.05, 0.55, 6, wood), Vec3(0, 0.55, 0));
            out.append(box(Vec3(0.09, 0.13, 0.09), Vec3(1, 0.62, 0.25), Vec3(0, 1.2, 0)));
            return out;
        },
        fire, 600);
}

void fortCollisionAssets(CollisionAssetList& list, const World&)
{
    list.add("world/fort_wall", boxAsset(kWallHalf));
    list.add("world/fort_pillar", boxAsset(kPillarHalf));
}

int fortPieceCount()
{
    // Walls: the back and both sides kSegments each, the front one less, in kRows rows; 4 pillars; 4 + 2 torches
    return (4 * kSegments - 1) * kRows + 4 + 6;
}

int placeFort(World& w, SpaceId space, double cx, double cz, double yaw,
              const std::function<double(double, double)>& ground)
{
    const Quat r    = yawRotation(yaw);
    const Vec3 c    = Vec3(cx, 0, cz);
    auto worldPoint = [&](double lx, double lz) -> Vec3 { return c + r * Vec3(lx, 0, lz); };
    // The base of a piece: the lowest ground under its ends and centre, 0.2 m into it (slopes)
    auto baseUnder = [&](const std::vector<Vec3>& points)
    {
        double y = 1e30;
        for (const Vec3& p : points) y = std::min(y, ground(p.x(), p.z()));
        return y - 0.2;
    };
    int placed = 0;
    auto place = [&](PieceTypeId type, const Vec3& p, const Quat& q)
    {
        if (w.placePiece(space, type, p, q, 0).valid()) placed++;
    };
    // The four sides: front (+z, the gate), back, left, right; segments centred at -4 .. 4 along the side
    struct Side
    {
        double nx, nz;  // the side's centre direction (local)
        bool front;
    };
    const Side sides[] = {{0, 1, true}, {0, -1, false}, {-1, 0, false}, {1, 0, false}};
    for (const Side& s : sides)
    {
        // Along the side: local x for front / back, local z for left / right (the wall rotated 90 degrees)
        const bool alongX = s.nx == 0;
        const Quat q      = alongX ? r : r * yawRotation(1.5707963267948966);
        for (int k = 0; k < kSegments; ++k)
        {
            const double t = -4 + 2 * double(k);
            if (s.front && k == kSegments / 2) continue;
            const double lx = alongX ? t : s.nx * kHalfSide, lz = alongX ? s.nz * kHalfSide : t;
            const Vec3 mid  = worldPoint(lx, lz);
            const Vec3 a    = worldPoint(alongX ? lx - 1 : lx, alongX ? lz : lz - 1);
            const Vec3 b    = worldPoint(alongX ? lx + 1 : lx, alongX ? lz : lz + 1);
            const double y0 = baseUnder({a, mid, b});
            for (int row = 0; row < kRows; ++row) place(kWall, Vec3(mid.x(), y0 + row * kWallHigh, mid.z()), q);
        }
    }
    // The pillars at the corners with a torch on top
    for (int i = 0; i < 4; ++i)
    {
        const double lx = (i & 1) ? kHalfSide : -kHalfSide, lz = (i & 2) ? kHalfSide : -kHalfSide;
        const Vec3 p    = worldPoint(lx, lz);
        const double y0 = baseUnder({worldPoint(lx - 0.4, lz - 0.4), worldPoint(lx + 0.4, lz - 0.4),
                                     worldPoint(lx - 0.4, lz + 0.4), worldPoint(lx + 0.4, lz + 0.4)});
        place(kPillar, Vec3(p.x(), y0, p.z()), r);
        place(kTorch, Vec3(p.x(), y0 + 2 * kPillarHalf.y(), p.z()), r);
    }
    // Two torches beside the gate, outside
    for (double side : {-1.6, 1.6})
    {
        const Vec3 p = worldPoint(side, kHalfSide + 0.8);
        place(kTorch, Vec3(p.x(), ground(p.x(), p.z()) - 0.1, p.z()), r);
    }
    return placed;
}

void fortScenarios(ScenarioList& list)
{
    // The fort on the prototype terrain: every piece placed, the torches' light list near a player, one wall block
    // removed; in the host + client variants (S30b) the clients draw the fort with its lights, before and after the
    // removal
    list.add(
        "fort_is_built",
        [](ScenarioWorld& s)
        {
            const double cx = 16384 + 300, cz = 16384 + 300;
            auto ground = [&s](double x, double z) { return s.world().terrainHeight(0, x, z); };
            const int n = placeFort(s.world(), 0, cx, cz, 0.3, ground);
            s.check(n == fortPieceCount(), "placed " + std::to_string(n) + " pieces");
            s.spawnPlayer(Vec3(cx, ground(cx, cz - 20) + 1, cz - 20));
            s.step(2);
            World& w      = s.world();
            const Vec3 lo = Vec3(cx - 12, -1e4, cz - 12), hi = Vec3(cx + 12, 1e4, cz + 12);
            const auto inBox    = w.piecesInBox(0, lo, hi);
            size_t setInstances = 0;
            for (const auto& [id, set] : s.renderSink().instanceSets())
                if (RecordingRenderSink::isPieceSet(set)) setInstances += set.instances.size();
            s.check(inBox.size() == size_t(n), "every piece in the fort's box (" + std::to_string(inBox.size()) + ")");
            s.check(setInstances == size_t(n), "every piece drawn (" + std::to_string(setInstances) + ")");
            s.check(s.renderSink().lightListLights() == 6,
                    "six torch lights (" + std::to_string(s.renderSink().lightListLights()) + ")");
            // A wall block removed (the first placed: the front's bottom row)
            PieceKey wall;
            for (const PieceKey& k : inBox)
                if (w.piece(k)->type == PieceTypeId(FortPiece::Wall) && !wall.valid()) wall = k;
            s.check(wall.valid(), "a wall block");
            w.removePiece(wall);
            s.step(1);
            size_t after = 0;
            for (const auto& [id, set] : s.renderSink().instanceSets())
                if (RecordingRenderSink::isPieceSet(set)) after += set.instances.size();
            s.check(s.world().piecesInBox(0, lo, hi).size() == size_t(n) - 1, "one piece fewer");
            s.check(after == size_t(n) - 1, "one instance fewer");
            // S30b: every client has the fort's pieces (the snapshot, then the live removal), its set and lights
            for (int peer = 1; peer <= s.clientCount(); ++peer)
            {
                auto drawn = [&s, peer]()
                {
                    size_t k = 0;
                    for (const auto& [id, set] : s.renderSink(peer).instanceSets())
                        if (RecordingRenderSink::isPieceSet(set)) k += set.instances.size();
                    return k;
                };
                const std::string on = " on client " + std::to_string(peer);
                const bool synced    = s.stepUntil(
                    [&]()
                    {
                        return s.client(peer).piecesInBox(0, lo, hi).size() == size_t(n) - 1 &&
                               drawn() == size_t(n) - 1;
                    },
                    100);
                s.check(synced, "the fort without the removed block" + on + " (" +
                                    std::to_string(s.client(peer).piecesInBox(0, lo, hi).size()) + " pieces, " +
                                    std::to_string(drawn()) + " drawn)");
                s.check(s.renderSink(peer).lightListLights() == 6,
                        "six torch lights" + on + " (" + std::to_string(s.renderSink(peer).lightListLights()) + ")");
            }
        });
}

}  // namespace Game
}  // namespace Saiga
