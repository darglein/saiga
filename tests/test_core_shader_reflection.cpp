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
#include <map>
#include <iterator>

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

TEST(ShaderReflection, Std140)
{
    auto r                   = Reflect(resources, GLSLStage::Fragment);
    const ShaderBlock& block = r.resource("Params")->block;
    EXPECT_EQ(block.blockName, "Params");
    // A block without instance name: the members by their own names
    ExpectMember(block, "a", 0, "float");
    ExpectMember(block, "b", 16, "vec3");
    ExpectMember(block, "c", 28, "float");
    ExpectMember(block, "d", 32, "vec2");
    ExpectMember(block, "m", 48, "mat4");
    EXPECT_EQ(block.member("m")->matrixStride, 16u);
    EXPECT_FALSE(block.member("m")->rowMajor);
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
    const ShaderBlock& block = r.resource("lightsBlock")->block;
    // A block with instance name: the members after the name of the block (as OpenGL names them)
    ExpectMember(block, "Lights.lights[0].color", 0, "vec3");
    ExpectMember(block, "Lights.lights[0].intensity", 12, "float");
    ExpectMember(block, "Lights.lights[1].color", 16, "vec3");
    ExpectMember(block, "Lights.lights[1].intensity", 28, "float");

    ExpectMember(block, "Lights.r", 32, "mat2x3");
    const ShaderBlockMember* rowMajor = block.member("Lights.r");
    EXPECT_TRUE(rowMajor->rowMajor);
    EXPECT_EQ(rowMajor->matrixStride, 16u);
    // 3 rows of 2 components
    EXPECT_EQ(rowMajor->byteSize(), 2 * 16u + 8u);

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
    const ShaderBlock& block = r.resource("data")->block;
    ExpectMember(block, "Data.count", 0, "uint");
    ExpectMember(block, "Data.v", 16, "vec3");
    ExpectMember(block, "Data.values[0]", 28, "float", 0, 4);
    // Without an element of the runtime array
    EXPECT_EQ(block.size, 28u);
}

TEST(ShaderReflection, PushConstants)
{
    auto r = Reflect(resources, GLSLStage::Fragment);
    ASSERT_TRUE(r.pushConstants);
    EXPECT_EQ(r.pushConstants->stages, glslStageBit(GLSLStage::Fragment));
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
    EXPECT_EQ(r.resource("textures")->arraySize, 5u);
    EXPECT_EQ(r.resource("blocks")->arraySize, 2u);
    EXPECT_EQ(r.resource("Block"), r.resource("blocks"));
    EXPECT_EQ(r.resource("outBuffer")->kind, ShaderResourceKind::StorageBlock);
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
    EXPECT_EQ(merged.resource("camera")->stages, both);
    EXPECT_EQ(merged.resource("heightMap")->stages, both);
    EXPECT_EQ(merged.resource("albedo")->stages, glslStageBit(GLSLStage::Fragment));

    // The union of the members, the larger size
    const ShaderBlock& camera = merged.resource("camera")->block;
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
