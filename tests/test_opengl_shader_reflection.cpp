/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The reflection of the SPIR-V of a shader (saiga/core/rendering/ShaderReflection.h) against what an OpenGL driver
// reports for the same single-file shader: every member of a uniform or storage block by its OpenGL name with the
// same offset, type, array size and strides, and every block, sampler and image at the Vulkan binding of its OpenGL
// binding (vulkanBinding). Over a shader with the cases of the layout rules and over all shaders of saiga that compile
// for both backends.
//
// Needs an EGL display; skipped without. To test on Mesa's software renderer, as CI does:
//   export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json LIBGL_ALWAYS_SOFTWARE=1
//   ctest -R test_opengl_shader_reflection

#include "saiga/core/rendering/GLSLCompiler.h"
#include "saiga/core/rendering/ShaderReflection.h"
#include "saiga/core/util/file.h"
#include "saiga/core/util/fileChecker.h"
#include "saiga/opengl/shader/shader.h"

#include <filesystem>
#include <functional>
#include <map>

#include "opengl_test_context.h"

using namespace Saiga;

namespace
{
std::string GLTypeName(GLenum type)
{
    static const std::map<GLenum, std::string> names = {
        {GL_FLOAT, "float"},
        {GL_FLOAT_VEC2, "vec2"},
        {GL_FLOAT_VEC3, "vec3"},
        {GL_FLOAT_VEC4, "vec4"},
        {GL_DOUBLE, "double"},
        {GL_DOUBLE_VEC2, "dvec2"},
        {GL_DOUBLE_VEC3, "dvec3"},
        {GL_DOUBLE_VEC4, "dvec4"},
        {GL_INT, "int"},
        {GL_INT_VEC2, "ivec2"},
        {GL_INT_VEC3, "ivec3"},
        {GL_INT_VEC4, "ivec4"},
        {GL_UNSIGNED_INT, "uint"},
        {GL_UNSIGNED_INT_VEC2, "uvec2"},
        {GL_UNSIGNED_INT_VEC3, "uvec3"},
        {GL_UNSIGNED_INT_VEC4, "uvec4"},
        // SPIR-V has no bool in blocks: glslang makes it an uint
        {GL_BOOL, "uint"},
        {GL_BOOL_VEC2, "uvec2"},
        {GL_BOOL_VEC3, "uvec3"},
        {GL_BOOL_VEC4, "uvec4"},
        {GL_FLOAT_MAT2, "mat2"},
        {GL_FLOAT_MAT3, "mat3"},
        {GL_FLOAT_MAT4, "mat4"},
        {GL_FLOAT_MAT2x3, "mat2x3"},
        {GL_FLOAT_MAT2x4, "mat2x4"},
        {GL_FLOAT_MAT3x2, "mat3x2"},
        {GL_FLOAT_MAT3x4, "mat3x4"},
        {GL_FLOAT_MAT4x2, "mat4x2"},
        {GL_FLOAT_MAT4x3, "mat4x3"},
    };
    auto it = names.find(type);
    return it == names.end() ? "gl type " + std::to_string(static_cast<int>(type)) : it->second;
}

std::string ResourceName(GLuint program, GLenum interface, GLuint index)
{
    char name[512];
    GLsizei length = 0;
    glGetProgramResourceName(program, interface, index, sizeof(name), &length, name);
    return std::string(name, length);
}

std::vector<GLint> ResourceProperties(GLuint program, GLenum interface, GLuint index, std::vector<GLenum> properties)
{
    std::vector<GLint> values(properties.size());
    glGetProgramResourceiv(program, interface, index, (GLsizei)properties.size(), properties.data(),
                           (GLsizei)values.size(), nullptr, values.data());
    return values;
}

GLint ActiveResources(GLuint program, GLenum interface)
{
    GLint count = 0;
    glGetProgramInterfaceiv(program, interface, GL_ACTIVE_RESOURCES, &count);
    return count;
}

// The SPIR-V resource of an OpenGL resource name: the name of the variable without the array index of an element
const ShaderResource* FindResource(const ShaderReflection& r, const std::string& glName)
{
    std::string name = glName.substr(0, glName.find('['));
    return r.resource(name);
}

// The number of compared members and resources
struct Compared
{
    int members = 0, resources = 0;
};

// Compares the OpenGL program with the merged reflection of the Vulkan compiles of its stages.
Compared Compare(GLuint program, const ShaderReflection& reflection, const std::string& name)
{
    Compared compared;
    std::map<std::string, const ShaderBlock*> glBlocksBySpirv;

    for (bool storage : {false, true})
    {
        const GLenum blockInterface    = storage ? GL_SHADER_STORAGE_BLOCK : GL_UNIFORM_BLOCK;
        const GLenum variableInterface = storage ? GL_BUFFER_VARIABLE : GL_UNIFORM;
        const auto kind                = storage ? ShaderResourceKind::StorageBlock : ShaderResourceKind::UniformBlock;
        const auto bindingKind         = storage ? GLSLResource::StorageBlock : GLSLResource::UniformBlock;

        std::vector<const ShaderResource*> blocks;
        for (GLint i = 0; i < ActiveResources(program, blockInterface); ++i)
        {
            const std::string blockName = ResourceName(program, blockInterface, i);
            auto values = ResourceProperties(program, blockInterface, i, {GL_BUFFER_BINDING, GL_BUFFER_DATA_SIZE});
            const ShaderResource* res = FindResource(reflection, blockName);
            blocks.push_back(res);
            if (!res)
            {
                ADD_FAILURE() << name << ": the block " << blockName << " is not in the SPIR-V";
                continue;
            }
            EXPECT_EQ(res->kind, kind) << name << ": " << blockName;
            EXPECT_EQ(res->binding, vulkanBinding(bindingKind, values[0])) << name << ": " << blockName;
            // OpenGL's size is that of the last member, rounded up to the alignment of the block, and with one element
            // of a runtime sized array.
            EXPECT_LE(res->block.size, uint32_t(values[1])) << name << ": " << blockName;
            if (!storage)
            {
                EXPECT_LE(uint32_t(values[1]), (res->block.size + 15) / 16 * 16) << name << ": " << blockName;
            }
            compared.resources++;
        }

        std::map<const ShaderResource*, int> membersPerBlock;
        for (GLint i = 0; i < ActiveResources(program, variableInterface); ++i)
        {
            const std::string memberName = ResourceName(program, variableInterface, i);
            auto v                       = ResourceProperties(program, variableInterface, i,
                                                              {GL_BLOCK_INDEX, GL_OFFSET, GL_TYPE, GL_ARRAY_SIZE, GL_ARRAY_STRIDE,
                                                               GL_MATRIX_STRIDE, GL_IS_ROW_MAJOR});
            if (v[0] < 0) continue;  // not in a block
            std::vector<GLint> topLevel = {1, 0};
            if (storage)
                topLevel = ResourceProperties(program, variableInterface, i,
                                              {GL_TOP_LEVEL_ARRAY_SIZE, GL_TOP_LEVEL_ARRAY_STRIDE});
            const ShaderResource* res = blocks.at(v[0]);
            if (!res) continue;
            const ShaderBlockMember* member = res->block.member(memberName);
            if (!member)
            {
                ADD_FAILURE() << name << ": the member " << memberName << " is not in the SPIR-V";
                continue;
            }
            membersPerBlock[res]++;
            const std::string where = name + ": " + memberName;
            EXPECT_EQ(member->offset, uint32_t(v[1])) << where;
            EXPECT_EQ(member->type.glslName(), GLTypeName(static_cast<GLenum>(v[2]))) << where;
            EXPECT_EQ(member->arraySize, uint32_t(v[3])) << where;
            if (member->arraySize != 1)
            {
                EXPECT_EQ(member->arrayStride, uint32_t(v[4])) << where;
            }
            if (member->type.columns > 1)
            {
                EXPECT_EQ(member->matrixStride, uint32_t(v[5])) << where;
                EXPECT_EQ(member->rowMajor, v[6] != 0) << where;
            }
            EXPECT_EQ(member->topLevelArraySize, uint32_t(topLevel[0])) << where;
            EXPECT_EQ(member->topLevelArrayStride, uint32_t(topLevel[1])) << where;
            compared.members++;
        }
        // All members of an active block are active (std140, std430, shared): none is only in the SPIR-V.
        for (auto& [res, count] : membersPerBlock)
            EXPECT_EQ(size_t(count), res->block.members.size()) << name << ": the members of " << res->name;
    }

    // Samplers and images: their unit is the value of the uniform
    for (GLint i = 0; i < ActiveResources(program, GL_UNIFORM); ++i)
    {
        auto v = ResourceProperties(program, GL_UNIFORM, i, {GL_BLOCK_INDEX, GL_LOCATION, GL_ARRAY_SIZE});
        if (v[0] >= 0 || v[1] < 0) continue;
        const std::string uniformName = ResourceName(program, GL_UNIFORM, i);
        const ShaderResource* res     = FindResource(reflection, uniformName);
        if (!res)
        {
            ADD_FAILURE() << name << ": the uniform " << uniformName << " is not in the SPIR-V";
            continue;
        }
        GLint unit = 0;
        glGetUniformiv(program, v[1], &unit);
        const bool image =
            res->kind == ShaderResourceKind::StorageImage || res->kind == ShaderResourceKind::StorageTexelBuffer;
        EXPECT_EQ(res->binding, vulkanBinding(image ? GLSLResource::Image : GLSLResource::Texture, unit))
            << name << ": " << uniformName;
        EXPECT_EQ(res->arraySize, uint32_t(v[2])) << name << ": " << uniformName;
        compared.resources++;
    }
    return compared;
}

// The reflection of the Vulkan compiles of the stages of a single-file shader.
ShaderReflection ReflectVulkan(const std::string& source,
                               const std::function<std::vector<uint32_t>(GLSLStage)>& compile, const std::string& name)
{
    std::vector<GLSLStage> stages;
    EXPECT_TRUE(GLSL::singleFileStages(source, stages)) << name;
    std::vector<ShaderReflection> reflections;
    for (auto stage : stages)
    {
        auto spirv = compile(stage);
        EXPECT_FALSE(spirv.empty()) << name << " " << GLSL::singleFileStageName(stage);
        ShaderReflection r;
        std::string error;
        EXPECT_TRUE(reflectSPIRV(spirv, r, &error)) << name << ": " << error;
        reflections.push_back(r);
    }
    ShaderReflection merged;
    std::string error;
    EXPECT_TRUE(mergeShaderReflections(reflections, merged, &error)) << name << ": " << error;
    return merged;
}

// The cases of the layout rules, in a shader for both backends.
const std::string layouts = R"(
##GL_VERTEX_SHADER
#version 450
layout(std140, binding = 1) uniform Camera
{
    mat4 view;
    mat4 proj;
    vec4 position;
} camera;
layout(binding = 3) uniform sampler2D heightMap;
void main()
{
    gl_Position = camera.proj * camera.view * textureLod(heightMap, vec2(0), 0);
}

##GL_FRAGMENT_SHADER
#version 450
struct Light
{
    vec3 color;
    float intensity;
    mat3 rotation;
};
layout(std140, binding = 2) uniform Params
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
    bool g;
    Light lights[2];
    layout(row_major) mat2x3 r;
    vec4 grid[2][3];
    dvec2 dbl;
};
layout(std140, binding = 1) uniform Camera
{
    mat4 view;
    mat4 proj;
    vec4 position;
} camera;
layout(std430, binding = 4) buffer Particles
{
    uint count;
    vec3 center;
    Light fixedLights[3];
    float weights[2][2];
    Light particles[];
} particles;
layout(binding = 3) uniform sampler2D heightMap;
layout(binding = 5) uniform sampler2D layers[4];
layout(binding = 9) uniform usamplerBuffer indices;
layout(binding = 2, rgba8) uniform writeonly image2D outputImage;
layout(binding = 3, r32f) uniform readonly imageBuffer values;
layout(location = 0) out vec4 color;
void main()
{
    color = vec4(a + b.x + c + d.x + m[0][0] + arr[2] + n[0][0] + e.x + f + float(g) + float(dbl.x));
    color += vec4(lights[1].color * lights[1].intensity * lights[0].rotation, r[1][2]) + grid[1][2];
    color += camera.position + texture(heightMap, vec2(0)) + texture(layers[3], vec2(0));
    color += vec4(texelFetch(indices, 0)) + imageLoad(values, 0);
    color += vec4(particles.count + particles.center.x + particles.fixedLights[2].intensity + particles.weights[1][1]);
    color += vec4(particles.particles[5].color, 1);
    imageStore(outputImage, ivec2(0), color);
}
)";

class OpenGLShaderReflection : public OpenGLTest
{
};

}  // namespace

TEST_F(OpenGLShaderReflection, LayoutRules)
{
    Shader shader;
    ASSERT_TRUE(shader.init_from_string(layouts));
    auto reflection = ReflectVulkan(
        layouts, [](GLSLStage stage) { return GLSL::compileGLSLStage(layouts, stage, "layouts"); }, "layouts");
    auto compared = Compare(shader.program, reflection, "layouts");
    // Every member and resource of the shader was compared:
    //  - Params: 10 plain members, 3 per light, r, grid[0][0] and grid[1][0], dbl
    //  - Camera: 3
    //  - Particles: count, center, 3 of fixedLights[0], weights[0][0], 3 of particles[0] (OpenGL lists the element
    //    [0] of the top-level arrays of a storage block only)
    EXPECT_EQ(compared.members, (10 + 6 + 1 + 2 + 1) + 3 + (2 + 3 + 1 + 3));
    // 3 blocks, 5 samplers and images
    EXPECT_EQ(compared.resources, 3 + 5);
}

// All shaders of saiga in the single-file format that compile for both backends.
TEST_F(OpenGLShaderReflection, SaigaShaders)
{
    const std::filesystem::path root = SAIGA_PROJECT_SOURCE_DIR "/shader";
    SearchPathes::shader.addSearchPath(root.string());
    int shaders = 0;
    Compared total;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(root))
    {
        if (entry.path().extension() != ".glsl") continue;
        const std::string source = File::loadFileString(entry.path().string());
        if (source.find("##GL_") == std::string::npos) continue;
        const std::string file = std::filesystem::relative(entry.path(), root).generic_string();
        if (!GLSL::crossCompileGLSLFile(file).ok()) continue;

        Shader shader;
        if (!shader.init(entry.path()))
        {
            ADD_FAILURE() << file << " compiles for both backends with glslang, but not with the OpenGL driver";
            continue;
        }
        auto reflection =
            ReflectVulkan(source, [&](GLSLStage stage) { return GLSL::loadGLSLStage(file, stage); }, file);
        auto compared = Compare(shader.program, reflection, file);
        total.members += compared.members;
        total.resources += compared.resources;
        shaders++;
    }
    // Not vacuous: saiga's shaders for both backends have samplers and images (but no blocks yet)
    EXPECT_GE(shaders, 3);
    EXPECT_GT(total.resources, 0);
    std::cout << shaders << " shaders, " << total.members << " block members, " << total.resources
              << " blocks, samplers and images compared" << std::endl;
}
