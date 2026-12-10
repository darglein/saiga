/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// ShaderBlockData (saiga/core/rendering/ShaderBlockData.h): blocks written by member name at the offsets of the
// SPIR-V reflection, against the bytes of the std140 and std430 rules.

#include "saiga/core/rendering/GLSLCompiler.h"
#include "saiga/core/rendering/ShaderBlockData.h"

#include "gtest/gtest.h"

#include <cstring>

using namespace Saiga;

namespace
{
ShaderReflection Reflect(const std::string& source)
{
    auto spirv = GLSL::createFromString(source, GLSLStage::Compute);
    EXPECT_FALSE(spirv.empty());
    ShaderReflection reflection;
    std::string error;
    EXPECT_TRUE(reflectSPIRV(spirv, reflection, &error)) << error;
    return reflection;
}

template <typename T>
T At(const ShaderBlockData& data, size_t offset)
{
    T value;
    EXPECT_LE(offset + sizeof(T), data.size());
    std::memcpy(&value, (const unsigned char*)data.data() + offset, sizeof(T));
    return value;
}

const std::string shader = R"(#version 450
layout(local_size_x = 1) in;
struct Light
{
    vec3 color;
    float intensity;
};
layout(std140, set = 0, binding = 0) uniform Params
{
    float a;            // 0
    vec3 b;             // 16
    float c;            // 28
    vec2 d;             // 32
    mat4 m;             // 48
    float arr[3];       // 112, stride 16
    mat3 n;             // 160, columns 16 apart
    ivec2 e;            // 208
    uint f;             // 216
    bool g;             // 220
    Light lights[2];    // 224, stride 16
    layout(row_major) mat2x3 r;  // 256, rows 16 apart
    uvec4 u;            // 304
};
layout(std430, set = 0, binding = 1) buffer Data
{
    float s[4];         // 0, stride 4
    vec2 v;             // 16
    mat3 k;             // 32, columns 16 apart
    float tail[];       // 80
} data;
layout(std430, set = 0, binding = 2) buffer Lights
{
    Light lamps[2];     // 0, stride 16; reflected as lamps[0].* only
    float only[1];      // 32
    bvec3 flags;        // 48
};
layout(std430, set = 0, binding = 3) buffer Points
{
    vec3 points[];      // 0, stride 16
};
struct Item
{
    vec2 a;
    float b;
};
layout(std430, set = 0, binding = 4) buffer Items
{
    float count;        // 0
    Item items[];       // 8, stride 16; reflected as items[0].* only
};
void main()
{
    float x = a + b.x + c + d.x + m[0][0] + arr[2] + n[0][0] + float(e.x) + float(f) + float(g) +
              lights[1].intensity + lights[0].color.x + r[0][0] + float(u.x);
    data.s[0] = x + data.v.x + data.k[0][0] + data.tail[0] + lamps[1].intensity + only[0] + float(flags.y) +
                points[0].x + count + items[0].a.x + items[0].b;
}
)";

// The block of the test shader (an empty one and a failure if it has none)
ShaderBlock Block(const std::string& name)
{
    static const ShaderReflection reflection = Reflect(shader);
    const ShaderResource* res                = reflection.resource(name);
    if (!res) ADD_FAILURE() << "no block " << name;
    return res ? res->block : ShaderBlock();
}

TEST(ShaderBlockData, Std140)
{
    ShaderBlockData p(Block("Params"));
    EXPECT_EQ(p.size(), 320u);

    EXPECT_TRUE(p.set("a", 1.5f));
    EXPECT_TRUE(p.set("b", vec3(2, 3, 4)));
    EXPECT_TRUE(p.set("c", 5.f));
    EXPECT_TRUE(p.set("d", vec2(6, 7)));
    mat4 m;
    for (int i = 0; i < 16; ++i) m(i % 4, i / 4) = float(i);
    EXPECT_TRUE(p.set("m", m));
    EXPECT_TRUE(p.set("arr", 1, 8.f));
    EXPECT_TRUE(p.set("arr[2]", 9.f));
    EXPECT_TRUE(p.set("arr", 10.f));
    mat3 n;
    for (int i = 0; i < 9; ++i) n(i % 3, i / 3) = float(100 + i);
    EXPECT_TRUE(p.set("n", n));
    EXPECT_TRUE(p.set("e", ivec2(-1, -2)));
    EXPECT_TRUE(p.set("f", 7u));
    EXPECT_TRUE(p.set("g", true));
    EXPECT_TRUE(p.set("lights[1].color", vec3(0.25f, 0.5f, 0.75f)));
    EXPECT_TRUE(p.set("lights[1].intensity", 3.f));
    Matrix<float, 3, 2> r;
    for (int i = 0; i < 6; ++i) r(i / 2, i % 2) = float(i + 1);
    EXPECT_TRUE(p.set("r", r));
    EXPECT_TRUE(p.set("u", uvec4(1, 2, 3, 4)));

    EXPECT_EQ(At<float>(p, 0), 1.5f);
    EXPECT_EQ(At<float>(p, 16), 2.f);
    EXPECT_EQ(At<float>(p, 24), 4.f);
    EXPECT_EQ(At<float>(p, 28), 5.f);
    EXPECT_EQ(At<float>(p, 36), 7.f);
    for (int i = 0; i < 16; ++i) EXPECT_EQ(At<float>(p, 48 + 4 * i), float(i));
    EXPECT_EQ(At<float>(p, 112), 10.f);
    EXPECT_EQ(At<float>(p, 128), 8.f);
    EXPECT_EQ(At<float>(p, 144), 9.f);
    for (int c = 0; c < 3; ++c)
    {
        for (int row = 0; row < 3; ++row) EXPECT_EQ(At<float>(p, 160 + 16 * c + 4 * row), float(100 + 3 * c + row));
        EXPECT_EQ(At<float>(p, 160 + 16 * c + 12), 0.f) << "the padding of a column stays zero";
    }
    EXPECT_EQ(At<int32_t>(p, 208), -1);
    EXPECT_EQ(At<int32_t>(p, 212), -2);
    EXPECT_EQ(At<uint32_t>(p, 216), 7u);
    EXPECT_EQ(At<uint32_t>(p, 220), 1u);
    EXPECT_EQ(At<float>(p, 240), 0.25f);
    EXPECT_EQ(At<float>(p, 248), 0.75f);
    EXPECT_EQ(At<float>(p, 252), 3.f);
    // row_major mat2x3 (2 columns, 3 rows): each of the 3 rows is 2 floats, 16 bytes apart
    for (int row = 0; row < 3; ++row)
        for (int c = 0; c < 2; ++c) EXPECT_EQ(At<float>(p, 256 + 16 * row + 4 * c), r(row, c));
    EXPECT_EQ(At<uint32_t>(p, 316), 4u);
}

TEST(ShaderBlockData, Std430AndRuntimeArray)
{
    ShaderBlockData d(Block("data"));
    EXPECT_EQ(d.size(), 80u);

    // The block has the instance name "data": its members are "Data.member", the plain name works too.
    EXPECT_TRUE(d.set("Data.s[3]", 4.f));
    EXPECT_TRUE(d.set("s", 1, 2.f));
    EXPECT_TRUE(d.set("v", vec2(5, 6)));
    mat3 k  = mat3::Identity();
    k(2, 1) = 7;
    EXPECT_TRUE(d.set("k", k));
    EXPECT_TRUE(d.set("tail", 2, 11.f));
    EXPECT_EQ(d.size(), 92u) << "an element of the runtime sized array grows the data";

    EXPECT_EQ(At<float>(d, 4), 2.f);
    EXPECT_EQ(At<float>(d, 12), 4.f);
    EXPECT_EQ(At<float>(d, 20), 6.f);
    EXPECT_EQ(At<float>(d, 32 + 16 * 1 + 8), 7.f);
    EXPECT_EQ(At<float>(d, 32 + 16 * 2 + 8), 1.f);
    EXPECT_EQ(At<float>(d, 88), 11.f);
}

TEST(ShaderBlockData, Errors)
{
    ShaderBlockData p(Block("Params"));
    std::string error;
    EXPECT_FALSE(p.trySet("missing", 1.f, &error));
    EXPECT_NE(error.find("no member missing"), std::string::npos) << error;
    EXPECT_FALSE(p.trySet("a", 1, &error)) << "an int for a float";
    EXPECT_NE(error.find("(the member float, the value int)"), std::string::npos) << error;
    EXPECT_FALSE(p.trySet("b", vec4(0, 0, 0, 0), &error));
    EXPECT_FALSE(p.trySet("arr[3]", 1.f, &error));
    EXPECT_NE(error.find("past the array"), std::string::npos) << error;
    EXPECT_FALSE(p.trySet("arr[x]", 1.f, &error));
    // An index the array doesn't have
    EXPECT_FALSE(p.trySet("arr[0][1]", 7.f, &error));
    EXPECT_FALSE(p.trySet("f[0]", 7u, &error)) << "a scalar has no index";
    EXPECT_FALSE(p.trySet("n", mat4(mat4::Zero()), &error));

    EXPECT_TRUE(p.has("arr[2]"));
    EXPECT_FALSE(p.has("arr[3]"));
    EXPECT_TRUE(p.has("lights[0].color"));
    EXPECT_FALSE(p.has("lights[2].color"));

    // Nothing was written by the failed calls.
    for (size_t i = 0; i < p.size(); ++i) EXPECT_EQ(((const unsigned char*)p.data())[i], 0) << i;

    ShaderBlockData empty;
    EXPECT_FALSE(empty.trySet("a", 1.f));
    EXPECT_EQ(empty.size(), 0u);
}

TEST(ShaderBlockData, CopiesShareTheLayout)
{
    ShaderBlockData a(Block("Params"));
    ShaderBlockData b = a;
    EXPECT_TRUE(b.set("c", 2.f));
    EXPECT_EQ(At<float>(a, 28), 0.f);
    EXPECT_EQ(At<float>(b, 28), 2.f);
    EXPECT_EQ(&a.block(), &b.block());
    b.clear();
    EXPECT_EQ(At<float>(b, 28), 0.f);
}

}  // namespace

TEST(ShaderBlockData, TopLevelArraysOfStorageBlocks)
{
    ShaderBlockData l(Block("Lights"));
    EXPECT_EQ(l.size(), 60u);
    // A storage block lists the first element of a top-level array of structs; the others are at its stride.
    EXPECT_TRUE(l.set("lamps[1].color", vec3(1, 2, 3)));
    EXPECT_TRUE(l.set("Lights.lamps[1].intensity", 4.f));
    EXPECT_TRUE(l.set("lamps[0].intensity", 5.f));
    EXPECT_EQ(At<float>(l, 16), 1.f);
    EXPECT_EQ(At<float>(l, 24), 3.f);
    EXPECT_EQ(At<float>(l, 28), 4.f);
    EXPECT_EQ(At<float>(l, 12), 5.f);
    std::string error;
    EXPECT_FALSE(l.trySet("lamps[2].color", vec3(0, 0, 0), &error));
    EXPECT_NE(error.find("past the array"), std::string::npos) << error;
    EXPECT_FALSE(l.has("lamps[1].missing"));

    // An array of one element by its name
    EXPECT_TRUE(l.set("only", 6.f));
    EXPECT_TRUE(l.set("only", 0, 7.f));
    EXPECT_FALSE(l.trySet("only[1]", 1.f));
    EXPECT_FALSE(l.trySet("only[0][0]", 1.f));
    EXPECT_EQ(At<float>(l, 32), 7.f);

    // A bvec3: 0 or 1 in 4 byte components
    Vector<bool, 3> flags;
    flags(0) = true;
    flags(1) = false;
    flags(2) = true;
    EXPECT_TRUE(l.set("flags", flags));
    EXPECT_EQ(At<uint32_t>(l, 48), 1u);
    EXPECT_EQ(At<uint32_t>(l, 52), 0u);
    EXPECT_EQ(At<uint32_t>(l, 56), 1u);
}

TEST(ShaderBlockData, RuntimeArraysGrowByTheirStride)
{
    // vec3 points[] with stride 16: the data holds whole elements, so a buffer of size() bytes has their count.
    ShaderBlockData p(Block("Points"));
    EXPECT_EQ(p.size(), 0u);
    EXPECT_TRUE(p.set("points", vec3(1, 2, 3)));
    EXPECT_EQ(p.size(), 16u);
    EXPECT_TRUE(p.set("points", 1, vec3(4, 5, 6)));
    EXPECT_EQ(p.size(), 32u);
    EXPECT_EQ(At<float>(p, 24), 6.f);

    // A runtime sized array of structs, after the members of the block
    ShaderBlockData items(Block("Items"));
    EXPECT_EQ(items.size(), 8u);
    EXPECT_TRUE(items.set("items[0].b", 1.f));
    EXPECT_EQ(items.size(), 24u);
    EXPECT_TRUE(items.set("items[2].a", vec2(2, 3)));
    EXPECT_EQ(items.size(), 56u);
    EXPECT_EQ(At<float>(items, 16), 1.f);
    EXPECT_EQ(At<float>(items, 40), 2.f);
    EXPECT_EQ(At<float>(items, 44), 3.f);
}
