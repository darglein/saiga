/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The reflection of SPIR-V (saiga/core/rendering/ShaderReflection.h): the descriptors and block members of shaders
// compiled with saiga's glslang, against the offsets of the std140 and std430 rules. test_opengl_shader_reflection
// compares them with what an OpenGL driver reports for the same shaders.

#include "saiga/core/framework/framework.h"
#include "saiga/core/rendering/GLSLCompiler.h"
#include "saiga/core/rendering/ShaderReflection.h"

#include "gtest/gtest.h"

#include <filesystem>
#include <iterator>
#include <map>

using namespace Saiga;

namespace
{
ShaderReflection Reflect(const std::string& source, GLSLStage stage)
{
    auto spirv = GLSL::createFromString(source, stage);
    EXPECT_FALSE(spirv.empty());
    ShaderReflection reflection;
    std::string error;
    EXPECT_TRUE(reflectSPIRV(spirv, reflection, &error)) << error;
    return reflection;
}

// A resource or member that must exist; if not, a failure and an empty one, so the test goes on without crashing
const ShaderResource& Res(const ShaderReflection& r, const std::string& name)
{
    static const ShaderResource none;
    const ShaderResource* res = r.resource(name);
    if (!res) ADD_FAILURE() << "no resource " << name;
    return res ? *res : none;
}

const ShaderBlockMember& Member(const ShaderBlock& block, const std::string& name)
{
    static const ShaderBlockMember none;
    const ShaderBlockMember* m = block.member(name);
    if (!m) ADD_FAILURE() << "no member " << name;
    return m ? *m : none;
}

void ExpectMember(const ShaderBlock& block, const std::string& name, uint32_t offset, const std::string& type,
                  uint32_t arraySize = 1, uint32_t arrayStride = 0)
{
    const ShaderBlockMember* m = block.member(name);
    ASSERT_TRUE(m) << "no member " << name;
    EXPECT_EQ(m->offset, offset) << name;
    EXPECT_EQ(m->type.glslName(), type) << name;
    EXPECT_EQ(m->arraySize, arraySize) << name;
    if (arraySize != 1)
    {
        EXPECT_EQ(m->arrayStride, arrayStride) << name;
    }
}

const std::string resources = R"(#version 450
layout(std140, set = 0, binding = 3) uniform Params
{
    float a;
    vec3 b;
    float c;
    vec2 d;
    mat4 m;
    float arr[3];
    mat3 n;
    ivec2 e;
    uint f;
};
struct Light
{
    vec3 color;
    float intensity;
};
layout(std140, set = 1, binding = 0) uniform Lights
{
    Light lights[2];
    layout(row_major) mat2x3 r;
    vec4 grid[2][3];
} lightsBlock;
layout(set = 0, binding = 5) uniform sampler2D tex;
layout(set = 0, binding = 6) uniform texture2D separateTex;
layout(set = 0, binding = 7) uniform sampler smp;
layout(set = 0, binding = 8) uniform sampler2D texArray[4];
layout(set = 2, binding = 1, rgba8) uniform writeonly image2D img;
layout(set = 0, binding = 9) uniform samplerBuffer tbuf;
layout(set = 0, binding = 10, r32f) uniform readonly imageBuffer ibuf;
layout(std430, set = 0, binding = 11) buffer Data
{
    uint count;
    vec3 v;
    float values[];
} data;
layout(push_constant) uniform Push
{
    mat4 model;
    uint id;
} pc;
layout(location = 0) out vec4 color;
void main()
{
    color = vec4(a + b.x + c + d.x + m[0][0] + arr[1] + n[0][0] + e.x + f);
    color += vec4(lightsBlock.lights[1].color, lightsBlock.r[0][0]) + lightsBlock.grid[1][2];
    color += texture(tex, vec2(0)) + texture(sampler2D(separateTex, smp), vec2(0)) + texture(texArray[2], vec2(0));
    color += texelFetch(tbuf, 0) + imageLoad(ibuf, 0) + vec4(data.count + data.values[3] + data.v.x);
    color += pc.model[0] + vec4(pc.id);
    imageStore(img, ivec2(0), color);
}
)";
}  // namespace

TEST(ShaderReflection, Resources)
{
    auto r = Reflect(resources, GLSLStage::Fragment);
    EXPECT_EQ(r.stages, glslStageBit(GLSLStage::Fragment));
    EXPECT_EQ(r.setCount(), 3u);

    struct Expected
    {
        const char* name;
        ShaderResourceKind kind;
        uint32_t set, binding, arraySize;
    };
    const Expected expected[] = {
        {"Params", ShaderResourceKind::UniformBlock, 0, 3, 1},
        {"tex", ShaderResourceKind::CombinedImageSampler, 0, 5, 1},
        {"separateTex", ShaderResourceKind::SampledImage, 0, 6, 1},
        {"smp", ShaderResourceKind::Sampler, 0, 7, 1},
        {"texArray", ShaderResourceKind::CombinedImageSampler, 0, 8, 4},
        {"tbuf", ShaderResourceKind::UniformTexelBuffer, 0, 9, 1},
        {"ibuf", ShaderResourceKind::StorageTexelBuffer, 0, 10, 1},
        {"data", ShaderResourceKind::StorageBlock, 0, 11, 1},
        {"lightsBlock", ShaderResourceKind::UniformBlock, 1, 0, 1},
        {"img", ShaderResourceKind::StorageImage, 2, 1, 1},
    };
    ASSERT_EQ(r.resources.size(), std::size(expected));
    for (size_t i = 0; i < r.resources.size(); ++i)
    {
        const auto& res = r.resources[i];
        // Ordered by set and binding
        EXPECT_EQ(res.name, expected[i].name);
        EXPECT_EQ(res.kind, expected[i].kind) << res.name;
        EXPECT_EQ(res.set, expected[i].set) << res.name;
        EXPECT_EQ(res.binding, expected[i].binding) << res.name;
        EXPECT_EQ(res.arraySize, expected[i].arraySize) << res.name;
        EXPECT_EQ(res.stages, glslStageBit(GLSLStage::Fragment)) << res.name;
    }

    // By the name of the variable, or of the block
    EXPECT_EQ(r.resource("lightsBlock"), r.resource("Lights"));
    EXPECT_EQ(r.resource(2, 1), r.resource("img"));
    EXPECT_EQ(r.resource("nothing"), nullptr);
    EXPECT_EQ(r.resource(0, 4), nullptr);
}

TEST(ShaderReflection, ImageTypes)
{
    auto r           = Reflect(R"(#version 450
#extension GL_EXT_samplerless_texture_functions : require
layout(local_size_x = 1) in;
layout(set = 0, binding = 0) uniform sampler2D color;
layout(set = 0, binding = 1) uniform isampler2DArray layers;
layout(set = 0, binding = 2) uniform usampler3D volume;
layout(set = 0, binding = 3) uniform samplerCube sky;
layout(set = 0, binding = 4) uniform sampler2DShadow shadow;
layout(set = 0, binding = 5, rgba32f) uniform writeonly image2D target;
layout(set = 0, binding = 6) uniform texture2DMS samples;
void main()
{
    imageStore(target, ivec2(0), texture(color, vec2(0)) + vec4(texture(layers, vec3(0)).x) +
               vec4(texture(volume, vec3(0)).x) + texture(sky, vec3(1)) + vec4(texture(shadow, vec3(0))) +
               vec4(textureSize(samples).x));
}
)",
                               GLSLStage::Compute);
    auto expectImage = [&](const std::string& name, ShaderImageDim dim, bool arrayed, ShaderScalarType sampled)
    {
        const ShaderImage& image = Res(r, name).image;
        EXPECT_EQ(image.dim, dim) << name;
        EXPECT_EQ(image.arrayed, arrayed) << name;
        EXPECT_EQ(image.sampledType, sampled) << name;
    };
    expectImage("color", ShaderImageDim::Dim2D, false, ShaderScalarType::Float);
    expectImage("layers", ShaderImageDim::Dim2D, true, ShaderScalarType::Int);
    expectImage("volume", ShaderImageDim::Dim3D, false, ShaderScalarType::UInt);
    expectImage("sky", ShaderImageDim::Cube, false, ShaderScalarType::Float);
    expectImage("shadow", ShaderImageDim::Dim2D, false, ShaderScalarType::Float);
    EXPECT_TRUE(Res(r, "shadow").image.depth);
    EXPECT_FALSE(Res(r, "color").image.depth);
    EXPECT_EQ(Res(r, "target").kind, ShaderResourceKind::StorageImage);
    EXPECT_EQ(Res(r, "target").image.format, 1u) << "rgba32f";
    EXPECT_EQ(Res(r, "color").image.format, 0u);
    EXPECT_TRUE(Res(r, "samples").image.multisampled);
}

TEST(ShaderReflection, Std140)
{
    auto r                   = Reflect(resources, GLSLStage::Fragment);
    const ShaderBlock& block = Res(r, "Params").block;
    EXPECT_EQ(block.blockName, "Params");
    // A block without instance name: the members by their own names
    ExpectMember(block, "a", 0, "float");
    ExpectMember(block, "b", 16, "vec3");
    ExpectMember(block, "c", 28, "float");
    ExpectMember(block, "d", 32, "vec2");
    ExpectMember(block, "m", 48, "mat4");
    EXPECT_EQ(Member(block, "m").matrixStride, 16u);
    EXPECT_FALSE(Member(block, "m").rowMajor);
    ExpectMember(block, "arr[0]", 112, "float", 3, 16);
    ExpectMember(block, "n", 160, "mat3");
    ExpectMember(block, "e", 208, "ivec2");
    ExpectMember(block, "f", 216, "uint");
    EXPECT_EQ(block.members.size(), 9u);
    EXPECT_EQ(block.size, 220u);
}

TEST(ShaderReflection, StructsArraysAndRowMajor)
{
    auto r                   = Reflect(resources, GLSLStage::Fragment);
    const ShaderBlock& block = Res(r, "lightsBlock").block;
    // A block with instance name: the members after the name of the block (as OpenGL names them)
    ExpectMember(block, "Lights.lights[0].color", 0, "vec3");
    ExpectMember(block, "Lights.lights[0].intensity", 12, "float");
    ExpectMember(block, "Lights.lights[1].color", 16, "vec3");
    ExpectMember(block, "Lights.lights[1].intensity", 28, "float");

    ExpectMember(block, "Lights.r", 32, "mat2x3");
    const ShaderBlockMember& rowMajor = Member(block, "Lights.r");
    EXPECT_TRUE(rowMajor.rowMajor);
    EXPECT_EQ(rowMajor.matrixStride, 16u);
    // 3 rows of 2 components
    EXPECT_EQ(rowMajor.byteSize(), 2 * 16u + 8u);

    // An array of arrays: one entry per element of the outer array
    ExpectMember(block, "Lights.grid[0][0]", 80, "vec4", 3, 16);
    ExpectMember(block, "Lights.grid[1][0]", 128, "vec4", 3, 16);
    EXPECT_EQ(block.member("Lights.grid"), nullptr);
    EXPECT_EQ(block.members.size(), 7u);
    EXPECT_EQ(block.size, 176u);
}

TEST(ShaderReflection, Std430AndRuntimeArray)
{
    auto r                   = Reflect(resources, GLSLStage::Fragment);
    const ShaderBlock& block = Res(r, "data").block;
    ExpectMember(block, "Data.count", 0, "uint");
    ExpectMember(block, "Data.v", 16, "vec3");
    ExpectMember(block, "Data.values[0]", 28, "float", 0, 4);
    // The top-level array of a storage block member (OpenGL's TOP_LEVEL_ARRAY_SIZE and STRIDE)
    EXPECT_EQ(Member(block, "Data.values[0]").topLevelArraySize, 0u);
    EXPECT_EQ(Member(block, "Data.values[0]").topLevelArrayStride, 4u);
    EXPECT_EQ(Member(block, "Data.count").topLevelArraySize, 1u);
    EXPECT_EQ(Member(block, "Data.v").path, "v");
    // Without an element of the runtime array
    EXPECT_EQ(block.size, 28u);
}

TEST(ShaderReflection, PushConstants)
{
    auto r = Reflect(resources, GLSLStage::Fragment);
    ASSERT_TRUE(r.pushConstants);
    EXPECT_EQ(r.pushConstants->stages, glslStageBit(GLSLStage::Fragment));
    EXPECT_EQ(r.pushConstants->name, "pc");
    ExpectMember(r.pushConstants->block, "Push.model", 0, "mat4");
    ExpectMember(r.pushConstants->block, "Push.id", 64, "uint");
    EXPECT_EQ(r.pushConstants->block.size, 68u);
    // Not a descriptor
    EXPECT_EQ(r.resource("pc"), nullptr);
}

TEST(ShaderReflection, ArraysOfBlocksAndSpecializationConstants)
{
    auto r = Reflect(R"(#version 450
layout(constant_id = 0) const int count = 5;
layout(set = 0, binding = 0) uniform sampler2D textures[count];
layout(set = 0, binding = 1) uniform Block { vec4 x; } blocks[2];
layout(local_size_x = 8) in;
layout(set = 0, binding = 2) buffer Out { vec4 y; } outBuffer;
void main() { outBuffer.y = textureLod(textures[1], vec2(0), 0) + blocks[1].x; }
)",
                     GLSLStage::Compute);
    EXPECT_EQ(r.stages, glslStageBit(GLSLStage::Compute));
    // The default of the specialization constant
    EXPECT_EQ(Res(r, "textures").arraySize, 5u);
    EXPECT_EQ(Res(r, "blocks").arraySize, 2u);
    EXPECT_EQ(r.resource("Block"), r.resource("blocks"));
    EXPECT_EQ(Res(r, "outBuffer").kind, ShaderResourceKind::StorageBlock);
}

TEST(ShaderReflection, MergeStages)
{
    const std::string vertex = R"(#version 450
layout(set = 0, binding = 0) uniform Camera { mat4 view; mat4 proj; } camera;
layout(set = 0, binding = 1) uniform sampler2D heightMap;
layout(push_constant) uniform Push { mat4 model; } pc;
void main() { gl_Position = camera.proj * camera.view * pc.model * textureLod(heightMap, vec2(0), 0); }
)";
    // Another subset of the camera block and a larger push constant block
    const std::string fragment = R"(#version 450
layout(set = 0, binding = 0) uniform Camera { mat4 view; mat4 proj; vec4 position; } camera;
layout(set = 0, binding = 1) uniform sampler2D heightMap;
layout(set = 0, binding = 2) uniform sampler2D albedo;
layout(push_constant) uniform Push { mat4 model; vec4 tint; } pc;
layout(location = 0) out vec4 color;
void main() { color = texture(albedo, vec2(0)) * texture(heightMap, vec2(0)) * pc.tint + camera.position; }
)";
    ShaderReflection merged;
    std::string error;
    ASSERT_TRUE(mergeShaderReflections({Reflect(vertex, GLSLStage::Vertex), Reflect(fragment, GLSLStage::Fragment)},
                                       merged, &error))
        << error;
    const GLSLStageFlags both = glslStageBit(GLSLStage::Vertex) | glslStageBit(GLSLStage::Fragment);
    EXPECT_EQ(merged.stages, both);
    ASSERT_EQ(merged.resources.size(), 3u);
    EXPECT_EQ(Res(merged, "camera").stages, both);
    EXPECT_EQ(Res(merged, "heightMap").stages, both);
    EXPECT_EQ(Res(merged, "albedo").stages, glslStageBit(GLSLStage::Fragment));

    // The union of the members, the larger size
    const ShaderBlock& camera = Res(merged, "camera").block;
    EXPECT_EQ(camera.members.size(), 3u);
    ExpectMember(camera, "Camera.position", 128, "vec4");
    EXPECT_EQ(camera.size, 144u);

    ASSERT_TRUE(merged.pushConstants);
    EXPECT_EQ(merged.pushConstants->stages, both);
    EXPECT_EQ(merged.pushConstants->block.size, 80u);
}

TEST(ShaderReflection, MergeConflict)
{
    const std::string vertex   = R"(#version 450
layout(set = 0, binding = 1) uniform sampler2D heightMap;
void main() { gl_Position = textureLod(heightMap, vec2(0), 0); }
)";
    const std::string fragment = R"(#version 450
layout(set = 0, binding = 1) uniform Material { vec4 tint; };
layout(location = 0) out vec4 color;
void main() { color = tint; }
)";
    ShaderReflection merged;
    std::string error;
    EXPECT_FALSE(mergeShaderReflections({Reflect(vertex, GLSLStage::Vertex), Reflect(fragment, GLSLStage::Fragment)},
                                        merged, &error));
    EXPECT_NE(error.find("set 0, binding 1"), std::string::npos) << error;
    EXPECT_NE(error.find("heightMap"), std::string::npos) << error;
    EXPECT_NE(error.find("Material"), std::string::npos) << error;
    EXPECT_TRUE(merged.resources.empty());

    // A member at another offset in two stages
    const std::string fragment2 = R"(#version 450
layout(set = 0, binding = 0) uniform Material { vec4 tint; } material;
layout(location = 0) out vec4 color;
void main() { color = material.tint; }
)";
    const std::string fragment3 = R"(#version 450
layout(set = 0, binding = 0) uniform Material { float scale; vec4 tint; } material;
layout(location = 0) out vec4 color;
void main() { color = material.tint * material.scale; }
)";
    EXPECT_FALSE(mergeShaderReflections(
        {Reflect(fragment2, GLSLStage::Fragment), Reflect(fragment3, GLSLStage::Fragment)}, merged, &error));
    EXPECT_NE(error.find("Material.tint"), std::string::npos) << error;

    // The same, one stage without instance name: the members are matched by their path in the block
    const std::string fragment4 = R"(#version 450
layout(set = 0, binding = 0) uniform Material { float scale; vec4 tint; };
layout(location = 0) out vec4 color;
void main() { color = tint * scale; }
)";
    EXPECT_FALSE(mergeShaderReflections(
        {Reflect(fragment2, GLSLStage::Fragment), Reflect(fragment4, GLSLStage::Fragment)}, merged, &error));
    EXPECT_NE(error.find("tint"), std::string::npos) << error;

    // The elements of a runtime array of structs of another size: the same leaf layout, another top-level stride
    const std::string compute1 = R"(#version 450
layout(local_size_x = 1) in;
struct S { vec4 x; };
layout(std430, set = 0, binding = 1) buffer Items { S items[]; } items;
void main() { items.items[1].x = vec4(1); }
)";
    const std::string compute2 = R"(#version 450
layout(local_size_x = 1) in;
struct S { vec4 x; vec4 extra; };
layout(std430, set = 0, binding = 1) buffer Items { S items[]; } items;
void main() { items.items[1].x = items.items[0].extra; }
)";
    EXPECT_FALSE(mergeShaderReflections({Reflect(compute1, GLSLStage::Compute), Reflect(compute2, GLSLStage::Compute)},
                                        merged, &error));
    EXPECT_NE(error.find("Items.items[0].x"), std::string::npos) << error;
}

TEST(ShaderReflection, InvalidSPIRV)
{
    ShaderReflection r;
    std::string error;
    EXPECT_FALSE(reflectSPIRV(std::vector<uint32_t>{}, r, &error));
    EXPECT_FALSE(reflectSPIRV(std::vector<uint32_t>{1, 2, 3, 4, 5, 6}, r, &error));
    EXPECT_NE(error.find("magic"), std::string::npos) << error;

    // An instruction whose word count reaches past the end of the code
    std::vector<uint32_t> truncated = GLSL::createFromString(resources, GLSLStage::Fragment);
    ASSERT_GT(truncated.size(), 5u);
    truncated[5] = (uint32_t(truncated.size()) << 16) | (truncated[5] & 0xffff);
    EXPECT_FALSE(reflectSPIRV(truncated, r, &error));
    EXPECT_NE(error.find("ends after"), std::string::npos) << error;
}

TEST(ShaderReflection, StrippedNames)
{
    // The SPIR-V without OpName and OpMemberName, as an optimizer or glslangValidator -g0 leaves it
    auto spirv = GLSL::createFromString(resources, GLSLStage::Fragment);
    ASSERT_FALSE(spirv.empty());
    std::vector<uint32_t> stripped(spirv.begin(), spirv.begin() + 5);
    for (size_t i = 5; i < spirv.size();)
    {
        const uint32_t count = spirv[i] >> 16, op = spirv[i] & 0xffff;
        if (op != 5 && op != 6) stripped.insert(stripped.end(), spirv.begin() + i, spirv.begin() + i + count);
        i += count;
    }
    ShaderReflection r;
    std::string error;
    EXPECT_FALSE(reflectSPIRV(stripped, r, &error));
    EXPECT_NE(error.find("stripped"), std::string::npos) << error;
}

// Every Vulkan shader of saiga reflects: the real shaders, with their blocks, push constants and arrays.
TEST(ShaderReflection, SaigaVulkanShaders)
{
    SaigaParameters params;
    params.shaderDirectory.push_back(SAIGA_PROJECT_SOURCE_DIR "/shader");
    params.shaderDirectory.push_back(SAIGA_PROJECT_SOURCE_DIR "/shader/include");
    initSaiga(params);

    const std::filesystem::path root              = SAIGA_PROJECT_SOURCE_DIR "/shader";
    const std::map<std::string, GLSLStage> stages = {
        {".vert", GLSLStage::Vertex}, {".frag", GLSLStage::Fragment}, {".comp", GLSLStage::Compute}};
    int reflected = 0, resources = 0;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(root / "vulkan"))
    {
        auto stage = stages.find(entry.path().extension().string());
        if (stage == stages.end()) continue;
        const std::string file = std::filesystem::relative(entry.path(), root).generic_string();
        auto spirv             = GLSL::loadGLSL(file, stage->second);
        ASSERT_FALSE(spirv.empty()) << file;
        ShaderReflection r;
        std::string error;
        EXPECT_TRUE(reflectSPIRV(spirv, r, &error)) << file << ": " << error;
        EXPECT_EQ(r.stages, glslStageBit(stage->second)) << file;
        for (const auto& res : r.resources)
        {
            EXPECT_FALSE(res.name.empty()) << file;
            // A storage block of only a runtime sized array has size 0.
            if (res.kind == ShaderResourceKind::UniformBlock)
            {
                EXPECT_GT(res.block.size, 0u) << file << ": " << res.name;
            }
        }
        resources += (int)r.resources.size();
        reflected++;
    }
    EXPECT_GE(reflected, 60);
    EXPECT_GT(resources, 100);
}

TEST(ShaderReflection, NarrowIntegers)
{
    auto r                   = Reflect(R"(#version 450
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_8bit_storage : require
layout(local_size_x = 1) in;
layout(std430, set = 0, binding = 0) buffer Small { int16_t a; u16vec2 b; uint8_t c; } small;
void main() { small.a = int16_t(1); }
)",
                                       GLSLStage::Compute);
    const ShaderBlock& block = Res(r, "small").block;
    ExpectMember(block, "Small.a", 0, "int16_t");
    ExpectMember(block, "Small.b", 4, "u16vec2");
    ExpectMember(block, "Small.c", 8, "uint8_t");
    EXPECT_EQ(block.size, 9u);
}

namespace
{
// The instructions of the SPIR-V: (word index, op)
std::vector<std::pair<size_t, uint32_t>> Instructions(const std::vector<uint32_t>& spirv)
{
    std::vector<std::pair<size_t, uint32_t>> result;
    for (size_t i = 5; i < spirv.size(); i += spirv[i] >> 16) result.push_back({i, spirv[i] & 0xffff});
    return result;
}
}  // namespace

// Invalid SPIR-V fails with an error instead of crashing, hanging or allocating without bound.
TEST(ShaderReflection, MalformedSPIRV)
{
    const auto spirv = GLSL::createFromString(resources, GLSLStage::Fragment);
    ASSERT_FALSE(spirv.empty());
    ShaderReflection r;
    std::string error;

    // A member name with a huge index fails (without an allocation for it)
    {
        auto code = spirv;
        // OpMemberName %struct 0xffffffff "x"
        const uint32_t structId = [&]
        {
            for (auto [i, op] : Instructions(spirv))
                if (op == 6) return spirv[i + 1];
            return 0u;
        }();
        ASSERT_NE(structId, 0u);
        code.insert(code.begin() + 5, {(4u << 16) | 6u, structId, 0xffffffffu, uint32_t('x')});
        EXPECT_FALSE(reflectSPIRV(code, r, &error));
        EXPECT_NE(error.find("member that does not exist"), std::string::npos) << error;

        // The same for a member decoration (OpMemberDecorate %struct 0xffffffff Offset 0)
        code = spirv;
        code.insert(code.begin() + 5, {(5u << 16) | 72u, structId, 0xffffffffu, 35u, 0u});
        EXPECT_FALSE(reflectSPIRV(code, r, &error));
        EXPECT_NE(error.find("member that does not exist"), std::string::npos) << error;
    }

    // An entry point without its name
    {
        auto code = spirv;
        for (auto [i, op] : Instructions(spirv))
        {
            if (op != 15) continue;
            const uint32_t count = code[i] >> 16;
            code[i]              = (3u << 16) | 15u;
            for (uint32_t k = 3; k < count; ++k) code[i + k] = (1u << 16);  // OpNop
        }
        EXPECT_FALSE(reflectSPIRV(code, r, &error));
        EXPECT_NE(error.find("entry point"), std::string::npos) << error;
    }

    // An array whose element is the array itself
    {
        auto code = spirv;
        for (auto [i, op] : Instructions(spirv))
            if (op == 28) code[i + 2] = code[i + 1];
        EXPECT_FALSE(reflectSPIRV(code, r, &error));
        EXPECT_NE(error.find("cyclic"), std::string::npos) << error;
    }

    // A struct that contains itself
    {
        auto code = spirv;
        for (auto [i, op] : Instructions(spirv))
            if (op == 30 && (code[i] >> 16) > 2) code[i + 2] = code[i + 1];
        EXPECT_FALSE(reflectSPIRV(code, r, &error));
        EXPECT_NE(error.find("cyclic"), std::string::npos) << error;
    }
}
