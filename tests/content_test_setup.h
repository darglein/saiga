/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The content test setup (docs/engine_design.md §12.1; S23a, E12): shared by test_engine_content, the content scenarios
// of test_engine_scenarios and S23b's tests. contentTestSetup(maxVersion) gives the WorldSetup with the templates
// (overworld: test_terrain, 128 chunks, 2 m; test_valley: test_terrain, 16 chunks, 1 m; test_dungeon: enclosed, 16
// chunks, AuthoredSpaceGenerator), the generators, the prefabs of data/tests/engine/prefabs/, the test classes
// TestChest (adds Health and its RenderInstance in onSpawn), TestMarker (adds nothing) and TestEntrance, and the test
// meshes (renderAssets). Space IDs: 0 overworld, 1 test_valley (listed), 2 test_dungeon (site 0). Not a generator file
// (not linted).

#pragma once

#include "saiga/engine/components/Health.h"
#include "saiga/engine/components/RenderInstance.h"
#include "saiga/engine/content/ContentCache.h"
#include "saiga/engine/content/GeneratorList.h"
#include "saiga/engine/content/gen/AuthoredSpaceGenerator.h"
#include "saiga/engine/gameplay/Behaviour.h"
#include "saiga/engine/gameplay/GameObject.h"
#include "saiga/engine/physics/CollisionAssets.h"
#include "saiga/engine/pieces/PieceTypeList.h"
#include "saiga/engine/world/World.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>

#include "content_test_generator.h"

namespace ContentTest
{
enum class ContentTestClass : uint16_t
{
    TestChest = Saiga::Engine::kFirstGameClass,
    TestMarker,
    TestEntrance,
    Count
};

// A chest: Health and its mesh, added in onSpawn (a prefab's Health value is merged after onSpawn)
class TestChest final : public GameObject
{
   public:
    static constexpr ClassId id       = ClassId(ContentTestClass::TestChest);
    static constexpr const char* name = "TestChest";
    void onSpawn() override
    {
        if (!has<Health>()) add<Health>();
        if (!has<RenderInstance>()) add<RenderInstance>(RenderInstance("test/chest"));
    }
    void onLoad() override { world().setRenderMesh(entity(), "test/chest"); }
};

// Adds nothing itself (a prefab component is added after onSpawn)
class TestMarker final : public GameObject
{
   public:
    static constexpr ClassId id       = ClassId(ContentTestClass::TestMarker);
    static constexpr const char* name = "TestMarker";
};

// An entrance: its SpaceLink comes from the prefab's space_link at stamping
class TestEntrance final : public GameObject
{
   public:
    static constexpr ClassId id       = ClassId(ContentTestClass::TestEntrance);
    static constexpr const char* name = "TestEntrance";
};

inline void registerContentTestClasses(ClassList& c)
{
    c.add<TestChest>();
    c.add<TestMarker>();
    c.add<TestEntrance>();
}

// Small inline meshes, built once per process; LOD end distances of 4 km
inline std::shared_ptr<const Vulkan::MeshLods> contentTestBox(float sx, float sy, float sz, uint32_t color)
{
    auto lods = std::make_shared<Vulkan::MeshLods>();
    Vulkan::MeshLod lod;
    lod.endDistance = 4000;
    for (int k = 0; k < 8; ++k)
    {
        Vulkan::MeshVertex v;
        v.position = vec3((k & 1) ? sx : -sx, (k & 2) ? 2 * sy : 0, (k & 4) ? sz : -sz);
        v.color    = color;
        lod.vertices.push_back(v);
    }
    lod.indices = {0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 0, 1, 4, 1, 5, 4,
                   2, 6, 3, 3, 6, 7, 0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5};
    lods->lods.push_back(lod);
    lods->sphereCenter = vec3(0, sy, 0);
    lods->sphereRadius = std::sqrt(sx * sx + sy * sy + sz * sz) * 1.5f;
    return lods;
}

inline std::shared_ptr<const Vulkan::MeshLods> contentTestCone(float r, float h, uint32_t color)
{
    auto lods = std::make_shared<Vulkan::MeshLods>();
    Vulkan::MeshLod lod;
    lod.endDistance = 4000;
    Vulkan::MeshVertex top;
    top.position = vec3(0, h, 0);
    top.color    = color;
    lod.vertices.push_back(top);
    for (int k = 0; k < 8; ++k)
    {
        const float a = float(k) * 0.785398163f;
        Vulkan::MeshVertex v;
        v.position = vec3(r * std::cos(a), 0, r * std::sin(a));
        v.color    = color;
        lod.vertices.push_back(v);
    }
    for (uint32_t k = 0; k < 8; ++k) lod.indices.insert(lod.indices.end(), {0, 1 + (k + 1) % 8, 1 + k});
    lods->lods.push_back(lod);
    lods->sphereCenter = vec3(0, h / 2, 0);
    lods->sphereRadius = std::max(r, h);
    return lods;
}

inline void contentTestAssets(World& w)
{
    static const auto treeA  = contentTestCone(1.5f, 6, 0xFF2E7D32u);
    static const auto treeB  = contentTestCone(2.0f, 9, 0xFF1B5E20u);
    static const auto rock   = contentTestBox(0.8f, 0.4f, 0.6f, 0xFF757575u);
    static const auto pillar = contentTestBox(0.5f, 2.0f, 0.5f, 0xFFBCAAA4u);
    static const auto chest  = contentTestBox(0.6f, 0.4f, 0.4f, 0xFF8D6E63u);
    // S30: the test pieces (contentTestBox stands on its origin: y in [0, 2 sy])
    static const auto block    = contentTestBox(0.5f, 0.5f, 0.5f, 0xFF9E9E9Eu);
    static const auto slab     = contentTestBox(1.0f, 0.05f, 0.5f, 0xFF8D6E63u);
    static const auto torch    = contentTestBox(0.1f, 0.5f, 0.1f, 0xFFFFA000u);
    const Vulkan::MaterialId m = w.registerMaterial("test/content_flat", Vulkan::MaterialData());
    w.registerMesh("test/tree_a", treeA, m);
    w.registerMesh("test/tree_b", treeB, m);
    w.registerMesh("test/rock", rock, m);
    w.registerMesh("test/pillar", pillar, m);
    w.registerMesh("test/chest", chest, m);
    w.registerMesh("test/block", block, m);
    w.registerMesh("test/slab", slab, m);
    w.registerMesh("test/torch", torch, m);
}

// ---- S30: the test piece types (test/block: a 1 m cube with BlockState and a box collider; test/slab: 2 x 0.1 x 1 m
// with a box collider, no state; test/torch: no collider, a warm flickering point light), their meshes and the
// collision assets (test/block, test/slab and test/pillar: the static part of test_piece_wall collides)
enum class TestPieceType : uint16_t
{
    Block = 1,
    Slab  = 2,
    Torch = 3,
};

struct BlockState
{
    static constexpr const char* name = "BlockState";
    static constexpr uint32_t version = 1;
    int32_t health                    = 100;
    uint8_t marks                     = 0;
    template <class V>
    void visit(V& v)
    {
        v("health", health);
        v("marks", marks);
    }
};

inline PieceTypeInfo testBlockInfo()
{
    PieceTypeInfo i;
    i.halfExtents = Vec3(0.5, 0.5, 0.5);
    i.boxOffset   = Vec3(0, 0.5, 0);
    i.collider    = "test/block";
    return i;
}

inline PieceTypeInfo testSlabInfo()
{
    PieceTypeInfo i;
    i.halfExtents = Vec3(1, 0.05, 0.5);
    i.boxOffset   = Vec3(0, 0.05, 0);
    i.collider    = "test/slab";
    return i;
}

inline PieceTypeInfo testTorchInfo()
{
    PieceTypeInfo i;
    i.halfExtents = Vec3(0.1, 0.5, 0.1);
    i.boxOffset   = Vec3(0, 0.5, 0);
    LightSource l;
    l.color            = Vec3(1, 0.6, 0.3);
    l.lumen            = 600;
    l.range            = 8;
    l.offset           = Vec3(0, 1.1, 0);
    l.flickerAmplitude = 0.2;
    l.flickerFrequency = 3;
    i.light            = l;
    return i;
}

inline void registerContentTestPieceTypes(PieceTypeList& l)
{
    l.add<BlockState>(PieceTypeId(TestPieceType::Block), "test/block", "test/block", testBlockInfo());
    l.add(PieceTypeId(TestPieceType::Slab), "test/slab", "test/slab", testSlabInfo());
    l.add(PieceTypeId(TestPieceType::Torch), "test/torch", "test/torch", testTorchInfo());
}

inline CollisionMeshData contentTestBoxAsset(int32_t hx, int32_t hy, int32_t hz)
{
    CollisionMeshData d;
    CollisionPart p;
    p.kind    = CollisionPart::Kind::Box;
    p.centre  = {0, hy, 0};
    p.extents = {hx, hy, hz};
    d.parts.push_back(p);
    return d;
}

inline void contentTestCollisionAssets(CollisionAssetList& list, const World&)
{
    // 1/1024 m: the box of each mesh, standing on its origin
    list.add("test/block", contentTestBoxAsset(512, 512, 512));
    list.add("test/slab", contentTestBoxAsset(1024, 51, 512));
    list.add("test/pillar", contentTestBoxAsset(512, 2048, 512));
}

constexpr GeneratorId kTestTerrainGenerator = 1, kTestDungeonGenerator = 2;

template <uint16_t MaxVersion, Variant V>
void registerContentTestGenerators(GeneratorList& l)
{
    l.add(kTestTerrainGenerator, std::make_shared<TestTerrainGenerator>(MaxVersion, V));
    l.add(kTestDungeonGenerator, std::make_shared<AuthoredSpaceGenerator>("test_dungeon", "test_dungeon_rooms", 1));
}

inline std::vector<SpaceTemplate> contentTestTemplates()
{
    SpaceTemplate overworld;
    overworld.name        = "overworld";
    overworld.generator   = kTestTerrainGenerator;
    overworld.sizeChunks  = 128;
    overworld.baseSpacing = 2;
    overworld.seaLevel    = 0;
    SpaceTemplate valley  = overworld;
    valley.name           = "test_valley";
    valley.sizeChunks     = 16;
    valley.baseSpacing    = 1;
    SpaceTemplate dungeon = SpaceTemplate::enclosed("test_dungeon", 16);
    dungeon.generator     = kTestDungeonGenerator;
    return {overworld, valley, dungeon};
}

// The setup of the content tests: maxVersion 1, 2 or 3 (S27a: only the Committed variant) of test_terrain, a variant
// (tests only), the cache (null: a new one per setup)
inline WorldSetup contentTestSetup(uint16_t maxVersion, std::shared_ptr<ContentCache> cache = nullptr,
                                   Variant variant = Variant::Committed)
{
    WorldSetup s;
    s.seed                  = 12345;
    s.profiling             = false;
    s.dataDirectory         = std::string(SAIGA_PROJECT_SOURCE_DIR) + "/data/tests/engine";
    s.config.spaceTemplates = contentTestTemplates();
    s.classes               = registerContentTestClasses;
    s.renderAssets          = contentTestAssets;
    s.sharedContent         = cache ? cache : std::make_shared<ContentCache>();
    const bool v2           = maxVersion >= 2;
    SAIGA_ASSERT(maxVersion <= 2 || variant == Variant::Committed || variant == Variant::FarCurveV3,
                 "contentTestSetup: version 3 has only the FarCurveV3 variant");
    SAIGA_ASSERT(variant != Variant::FarCurveV3 || maxVersion >= 3, "contentTestSetup: FarCurveV3 is a v3 variant");
    // S30: version 4's test_piece_wall needs the test piece types (phase B) and their collision assets
    if (maxVersion >= 4)
    {
        s.pieceTypes      = registerContentTestPieceTypes;
        s.collisionAssets = contentTestCollisionAssets;
    }
    switch (variant)
    {
        case Variant::Committed:
            s.generators = maxVersion >= 4   ? registerContentTestGenerators<4, Variant::Committed>
                           : maxVersion >= 3 ? registerContentTestGenerators<3, Variant::Committed>
                           : v2              ? registerContentTestGenerators<2, Variant::Committed>
                                             : registerContentTestGenerators<1, Variant::Committed>;
            break;
        case Variant::PlanChangeV2:
            s.generators = v2 ? registerContentTestGenerators<2, Variant::PlanChangeV2>
                              : registerContentTestGenerators<1, Variant::PlanChangeV2>;
            break;
        case Variant::TableChangeV2:
            s.generators = v2 ? registerContentTestGenerators<2, Variant::TableChangeV2>
                              : registerContentTestGenerators<1, Variant::TableChangeV2>;
            break;
        case Variant::ReleasedChangeV1:
            s.generators = v2 ? registerContentTestGenerators<2, Variant::ReleasedChangeV1>
                              : registerContentTestGenerators<1, Variant::ReleasedChangeV1>;
            break;
        case Variant::FarCurveV3:
            s.generators = registerContentTestGenerators<3, Variant::FarCurveV3>;
            break;
    }
    return s;
}

}  // namespace ContentTest
