/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The physics core (docs/engine_design.md §11; S28a): the Jolt runtime and the lint.

#include "saiga/engine/physics/CollisionAssets.h"
#include "saiga/engine/physics/CpuCheck.h"
#include "saiga/engine/physics/PhysicsWorld.h"
#include "saiga/engine/world/World.h"
#include "saiga/saiga_buildconfig.h"

#include "gtest/gtest.h"

#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace Saiga;
using namespace Saiga::Engine;

// The Jolt process state is up, Jolt is built with double precision and (x86-64) AVX2, and the CPU check passes on this
// CPU (S28 P2: the CI runners must qualify)
TEST(Jolt, ProcessStateAndDoublePrecision)
{
    const PhysicsBuildInfo info = physicsBuildInfo();
    EXPECT_TRUE(info.processStateUp);
    EXPECT_TRUE(info.doublePrecision);
    EXPECT_EQ(info.joltVersion, "5.6.0");
    EXPECT_TRUE(info.cpuSupported);
    EXPECT_TRUE(physicsCpuSupported());
    checkPhysicsCpu();  // a no-op after the load-time check
#if defined(_M_X64) || defined(__x86_64__)
    EXPECT_TRUE(info.avx2);
#endif
#ifdef SAIGA_ASSERTS
    EXPECT_TRUE(info.joltAsserts);
#else
    EXPECT_FALSE(info.joltAsserts);
#endif
}

// S28 P4: Jolt headers and the private glue (physics/internal/) are included only by the physics sources
TEST(PhysicsLint, JoltOnlyInPhysics)
{
    namespace fs           = std::filesystem;
    const std::string root = SAIGA_PROJECT_SOURCE_DIR;
    ASSERT_FALSE(root.empty()) << "the lint needs SAIGA_WRITE_PROJECT_DIR_TO_HEADER=ON";
    const fs::path base(root);
    ASSERT_TRUE(fs::exists(base / "src/saiga/engine/physics"));
    // Built by concatenation, so this file does not match itself
    const std::string joltInclude     = std::string("#include <") + "Jolt/";
    const std::string joltInclude2    = std::string("#include \"") + "Jolt/";
    const std::string internalInclude = std::string("physics/") + "internal/";
    const fs::path allowed            = fs::weakly_canonical(base / "src/saiga/engine/physics");

    std::vector<std::string> violations;
    int scanned = 0;
    for (const char* dir : {"src", "samples/games", "tests"})
    {
        const fs::path d = base / dir;
        if (!fs::exists(d)) continue;
        for (const auto& e : fs::recursive_directory_iterator(d))
        {
            if (!e.is_regular_file()) continue;
            const std::string ext = e.path().extension().string();
            if (ext != ".h" && ext != ".hpp" && ext != ".cpp" && ext != ".inl") continue;
            const fs::path p     = fs::weakly_canonical(e.path());
            const fs::path rel   = p.lexically_relative(allowed);
            const bool inPhysics = !rel.empty() && rel.native()[0] != '.';
            if (inPhysics) continue;
            scanned++;
            std::ifstream in(p);
            std::string line;
            int n = 0;
            while (std::getline(in, line))
            {
                n++;
                if (line.find("#include") == std::string::npos) continue;
                if (line.find(joltInclude) != std::string::npos || line.find(joltInclude2) != std::string::npos ||
                    line.find(internalInclude) != std::string::npos)
                    violations.push_back(p.string() + ":" + std::to_string(n) + ": " + line);
            }
        }
    }
    EXPECT_GT(scanned, 100);
    std::string list;
    for (const auto& v : violations) list += "  " + v + "\n";
    EXPECT_TRUE(violations.empty()) << "Jolt or physics/internal/ included outside src/saiga/engine/physics/:\n"
                                    << list;
}

namespace
{
CollisionMeshData boxAsset(int32_t half)
{
    CollisionMeshData d;
    CollisionPart p;
    p.kind    = CollisionPart::Kind::Box;
    p.extents = {half, half, half};
    d.parts.push_back(p);
    return d;
}

WorldSetup assetSetup(void (*assets)(CollisionAssetList&, const World&))
{
    WorldSetup s;
    s.collisionAssets = assets;
    return s;
}
}  // namespace

// S28 P15: the collision assets are validated at the World's construction, fatal in every build, naming the asset
TEST(PhysicsAssets, CollisionAssetValidation)
{
    {
        World ok(assetSetup(
            [](CollisionAssetList& l, const World&)
            {
                l.add("crate", boxAsset(512));
                l.addStatic(0, "crate", Vec3(1, 2, 3), Quat::Identity());
            }));
        ASSERT_NE(ok.collisionAssets().find("crate"), nullptr);
        EXPECT_EQ(ok.collisionAssets().statics().size(), 1u);
        EXPECT_EQ(ok.collisionAssets().index("missing"), -1);
    }
    EXPECT_DEATH(World w(assetSetup(
                     [](CollisionAssetList& l, const World&)
                     {
                         l.add("crate", boxAsset(512));
                         l.add("crate", boxAsset(256));
                     })),
                 "'crate' is added twice");
    EXPECT_DEATH(World w(assetSetup([](CollisionAssetList& l, const World&) { l.add("", boxAsset(512)); })),
                 "empty name");
    EXPECT_DEATH(World w(assetSetup([](CollisionAssetList& l, const World&) { l.add("flat", boxAsset(0)); })),
                 "asset 'flat': part 0: the box half extents must be positive");
    EXPECT_DEATH(World w(assetSetup([](CollisionAssetList& l, const World&) { l.add("none", CollisionMeshData()); })),
                 "asset 'none': no parts");
    EXPECT_DEATH(World w(assetSetup(
                     [](CollisionAssetList& l, const World&)
                     {
                         CollisionMeshData d;
                         CollisionPart p;
                         p.kind     = CollisionPart::Kind::TriangleMesh;
                         p.vertices = {{0, 0, 0}, {1024, 0, 0}, {0, 0, 1024}};
                         p.indices  = {0, 1, 3};
                         d.parts.push_back(p);
                         l.add("mesh", d);
                     })),
                 "an index beyond the vertices");
    EXPECT_DEATH(World w(assetSetup([](CollisionAssetList& l, const World&)
                                    { l.addStatic(0, "track", Vec3::Zero(), Quat::Identity()); })),
                 "'track'\\): an unknown asset");
    EXPECT_DEATH(World w(assetSetup(
                     [](CollisionAssetList& l, const World&)
                     {
                         l.add("crate", boxAsset(512));
                         l.addStatic(3, "crate", Vec3::Zero(), Quat::Identity());
                     })),
                 "an unknown space 3");
}
