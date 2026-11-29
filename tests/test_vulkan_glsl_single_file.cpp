/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// Shaders in the single-file format of the OpenGL module compiled for Vulkan (GLSLANG::loadGLSLStage), and the check
// that a shader is valid for both backends (GLSLANG::crossCompileGLSL). The tests without a fixture need no device.

#include "saiga/core/framework/framework.h"
#include "saiga/core/util/fileChecker.h"
#include "saiga/vulkan/Shader/GLSL.h"
#include "saiga/vulkan/Shader/ShaderPipeline.h"

#include <filesystem>
#include <fstream>
#include <map>

#include "vulkan_test_context.h"

using namespace Saiga;
using Vulkan::GLSLANG::GLSLResource;

namespace
{
// A shader for both backends: the vertex index, a per-draw block, a uniform block and a texture.
const std::string both_backends = R"(
##GL_VERTEX_SHADER
#version 450
#include "saiga/backend.glsl"
DRAW_BLOCK(1) Draw
{
    vec4 offset;
    float scale[2];
} draw;
layout(location = 0) out vec2 uv;
void main()
{
    vec2 corner = vec2(VERTEX_ID & 1, VERTEX_ID >> 1);
    uv          = corner;
    gl_Position = vec4((corner * 2 - 1) * draw.scale[0] + draw.offset.xy, 0, 1);
}

##GL_FRAGMENT_SHADER
#version 450
layout(binding = 0, std140) uniform Params
{
    vec4 tint;
} params;
layout(binding = 0) uniform sampler2D tex;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
void main()
{
    color = texture(tex, uv) * params.tint;
}
)";

// A file in a directory of its own, removed at the end of the test
struct TempShaders
{
    std::filesystem::path dir;
    explicit TempShaders(const std::string& name) : dir(std::filesystem::temp_directory_path() / name)
    {
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
    }
    ~TempShaders() { std::filesystem::remove_all(dir); }
    std::string write(const std::string& file, const std::string& content) const
    {
        std::ofstream(dir / file) << content;
        return (dir / file).string();
    }
};

// The Binding decorations of the SPIR-V by the names of the variables
std::map<std::string, uint32_t> SpirvBindings(const std::vector<uint32_t>& spirv)
{
    std::map<uint32_t, std::string> names;
    std::map<uint32_t, uint32_t> bindings;
    for (size_t i = 5; i < spirv.size();)
    {
        const uint32_t op = spirv[i] & 0xffff, words = spirv[i] >> 16;
        if (words == 0) break;
        // OpName
        if (op == 5 && words > 2) names[spirv[i + 1]] = reinterpret_cast<const char*>(&spirv[i + 2]);
        // OpDecorate with Binding
        if (op == 71 && words == 4 && spirv[i + 2] == 33) bindings[spirv[i + 1]] = spirv[i + 3];
        i += words;
    }
    std::map<std::string, uint32_t> result;
    for (auto& [id, binding] : bindings) result[names[id]] = binding;
    return result;
}
}  // namespace

// The tests without a device find saiga's shaders (saiga/backend.glsl) in the source tree.
class GLSLTest : public ::testing::Test
{
   public:
    static void SetUpTestSuite()
    {
        static bool initialized = false;
        if (initialized) return;
        initialized = true;
        SaigaParameters params;
        params.shaderDirectory.push_back(SAIGA_PROJECT_SOURCE_DIR "/shader");
        params.shaderDirectory.push_back(SAIGA_PROJECT_SOURCE_DIR "/shader/include");
        initSaiga(params);
    }
};
class GLSLSingleFile : public GLSLTest
{
};
class GLSLCrossCompile : public GLSLTest
{
};

TEST_F(GLSLSingleFile, FindsTheStagesInTheOrderOfTheFile)
{
    std::vector<vk::ShaderStageFlagBits> stages;
    ASSERT_TRUE(Vulkan::GLSLANG::singleFileStages(both_backends, stages));
    EXPECT_EQ(stages, (std::vector<vk::ShaderStageFlagBits>{vk::ShaderStageFlagBits::eVertex,
                                                            vk::ShaderStageFlagBits::eFragment}));

    EXPECT_FALSE(Vulkan::GLSLANG::singleFileStages("##GL_PIXEL_SHADER\n#version 450\nvoid main() {}\n", stages));
    EXPECT_EQ(Vulkan::GLSLANG::singleFileStageName(vk::ShaderStageFlagBits::eCompute), "GL_COMPUTE_SHADER");
}

TEST_F(GLSLSingleFile, CompilesEachStageOfAFile)
{
    TempShaders temp("saiga_test_glsl_single_file_stages");
    auto file = temp.write("both.glsl", both_backends);
    EXPECT_FALSE(Vulkan::GLSLANG::loadGLSLStage(file, vk::ShaderStageFlagBits::eVertex).empty());
    EXPECT_FALSE(Vulkan::GLSLANG::loadGLSLStage(file, vk::ShaderStageFlagBits::eFragment).empty());
    EXPECT_TRUE(Vulkan::GLSLANG::loadGLSLStage(file, vk::ShaderStageFlagBits::eCompute).empty());

    std::vector<std::string> includes;
    Vulkan::GLSLANG::loadGLSLStage(file, vk::ShaderStageFlagBits::eVertex, {}, &includes);
    ASSERT_EQ(includes.size(), 1u);
    EXPECT_EQ(std::filesystem::path(includes[0]).filename(), "backend.glsl");
}

TEST_F(GLSLSingleFile, MovesTheBindingsOfEachKindToTheirOwnRange)
{
    const std::string source = R"(
##GL_COMPUTE_SHADER
#version 450
layout(local_size_x = 1) in;
layout(binding = 2) uniform sampler2D tex;
layout(binding = 1, rgba8) uniform writeonly image2D img;
layout(binding = 3, std140) uniform Params { vec4 value; } params;
layout(binding = 0, std430) buffer Data { vec4 values[]; } data;
void main()
{
    data.values[0] = texture(tex, vec2(0)) + params.value;
    imageStore(img, ivec2(0), data.values[1]);
}
)";
    auto spirv               = Vulkan::GLSLANG::compileGLSLStage(source, vk::ShaderStageFlagBits::eCompute);
    ASSERT_FALSE(spirv.empty());
    auto bindings = SpirvBindings(spirv);
    EXPECT_EQ(bindings["tex"], Vulkan::GLSLANG::vulkanBinding(GLSLResource::Texture, 2));
    EXPECT_EQ(bindings["img"], Vulkan::GLSLANG::vulkanBinding(GLSLResource::Image, 1));
    EXPECT_EQ(bindings["params"], Vulkan::GLSLANG::vulkanBinding(GLSLResource::UniformBlock, 3));
    EXPECT_EQ(bindings["data"], Vulkan::GLSLANG::vulkanBinding(GLSLResource::StorageBlock, 0));
    EXPECT_EQ(bindings["img"], 129u);
}

TEST_F(GLSLSingleFile, ErrorsNameTheIncludedFileAndItsLine)
{
    TempShaders temp("saiga_test_glsl_single_file_errors");
    temp.write("broken.glsl", "// first line\nfloat broken() { return undefined_name; }\n");
    auto file   = temp.write("main.glsl",
                             "##GL_FRAGMENT_SHADER\n#version 450\n#include \"broken.glsl\"\n"
                               "layout(location = 0) out vec4 color;\nvoid main() { color = vec4(broken()); }\n");
    auto result = Vulkan::GLSLANG::crossCompileGLSLFile(file);
    EXPECT_FALSE(result.vulkan);
    EXPECT_FALSE(result.openGL);
    EXPECT_NE(result.log.find("broken.glsl:2:"), std::string::npos) << result.log;

    // In a file without includes the lines are those of the file, also after the injected lines
    auto main =
        temp.write("main_only.glsl", "##GL_FRAGMENT_SHADER\n#version 450\n\nvoid main() { undefined_call(); }\n");
    result = Vulkan::GLSLANG::crossCompileGLSLFile(main);
    EXPECT_NE(result.log.find("main_only.glsl:4:"), std::string::npos) << result.log;
}

TEST_F(GLSLCrossCompile, AcceptsAShaderForBothBackends)
{
    TempShaders temp("saiga_test_glsl_cross_compile");
    auto result = Vulkan::GLSLANG::crossCompileGLSLFile(temp.write("both.glsl", both_backends));
    EXPECT_TRUE(result.ok()) << result.log;
}

TEST_F(GLSLCrossCompile, FindsAnInputAtAnotherLocationThanItsOutput)
{
    const std::string source = R"(
##GL_VERTEX_SHADER
#version 450
layout(location = 0) out vec2 uv;
void main() { uv = vec2(0); gl_Position = vec4(0); }
##GL_FRAGMENT_SHADER
#version 450
layout(location = 1) in vec2 uv;
layout(location = 0) out vec4 color;
void main() { color = vec4(uv, 0, 1); }
)";
    auto result              = Vulkan::GLSLANG::crossCompileGLSL(source, "moved.glsl");
    EXPECT_TRUE(result.openGL);
    EXPECT_TRUE(result.vulkan);
    EXPECT_FALSE(result.consistent);
    EXPECT_NE(result.log.find("input uv is at location 1"), std::string::npos) << result.log;
}

TEST_F(GLSLCrossCompile, FindsAnInputWithoutAnOutputOfItsName)
{
    const std::string source = R"(
##GL_VERTEX_SHADER
#version 450
layout(location = 0) out vec2 uv;
void main() { uv = vec2(0); gl_Position = vec4(0); }
##GL_FRAGMENT_SHADER
#version 450
layout(location = 0) in vec2 texcoord;
layout(location = 0) out vec4 color;
void main() { color = vec4(texcoord, 0, 1); }
)";
    auto result              = Vulkan::GLSLANG::crossCompileGLSL(source, "renamed.glsl");
    EXPECT_FALSE(result.consistent);
    EXPECT_NE(result.log.find("input texcoord has no output of the same name"), std::string::npos) << result.log;
}

TEST_F(GLSLCrossCompile, FindsAnInputOfAnotherTypeThanItsOutput)
{
    const std::string source = R"(
##GL_VERTEX_SHADER
#version 450
layout(location = 0) out vec2 uv;
void main() { uv = vec2(0); gl_Position = vec4(0); }
##GL_FRAGMENT_SHADER
#version 450
layout(location = 0) in vec3 uv;
layout(location = 0) out vec4 color;
void main() { color = vec4(uv, 1); }
)";
    auto result              = Vulkan::GLSLANG::crossCompileGLSL(source, "retyped.glsl");
    EXPECT_FALSE(result.consistent);
    EXPECT_NE(result.log.find("input uv has another type"), std::string::npos) << result.log;

    const std::string array = R"(
##GL_VERTEX_SHADER
#version 450
layout(location = 0) out vec2 uv;
void main() { uv = vec2(0); gl_Position = vec4(0); }
##GL_FRAGMENT_SHADER
#version 450
layout(location = 0) in vec2 uv[2];
layout(location = 0) out vec4 color;
void main() { color = vec4(uv[0], uv[1]); }
)";
    result                  = Vulkan::GLSLANG::crossCompileGLSL(array, "array.glsl");
    EXPECT_FALSE(result.consistent);
    EXPECT_NE(result.log.find("input uv has another type"), std::string::npos) << result.log;
}

TEST_F(GLSLCrossCompile, MatchesTheStagesInTheOrderOfThePipeline)
{
    const std::string source = R"(
##GL_FRAGMENT_SHADER
#version 450
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
void main() { color = vec4(uv, 0, 1); }
##GL_VERTEX_SHADER
#version 450
layout(location = 0) in vec3 position;
layout(location = 0) out vec2 uv;
void main() { uv = position.xy; gl_Position = vec4(position, 1); }
)";
    auto result              = Vulkan::GLSLANG::crossCompileGLSL(source, "fragment_first.glsl");
    EXPECT_TRUE(result.ok()) << result.log;
}

TEST_F(GLSLCrossCompile, MatchesTheArrayInputsOfAGeometryShader)
{
    const std::string source = R"(
##GL_VERTEX_SHADER
#version 450
layout(location = 2) out vec3 normal;
void main() { normal = vec3(1); gl_Position = vec4(0); }
##GL_GEOMETRY_SHADER
#version 450
layout(triangles) in;
layout(triangle_strip, max_vertices = 3) out;
layout(location = 2) in vec3 normal[];
layout(location = 0) out vec3 faceNormal;
void main()
{
    for (int i = 0; i < 3; ++i)
    {
        faceNormal  = normal[i];
        gl_Position = gl_in[i].gl_Position;
        EmitVertex();
    }
}
##GL_FRAGMENT_SHADER
#version 450
layout(location = 0) in vec3 faceNormal;
layout(location = 0) out vec4 color;
void main() { color = vec4(faceNormal, 1); }
)";
    auto result              = Vulkan::GLSLANG::crossCompileGLSL(source, "geometry.glsl");
    EXPECT_TRUE(result.ok()) << result.log;
}

TEST_F(GLSLCrossCompile, FindsWhatOnlyOpenGLAccepts)
{
    // Uniforms outside of blocks and inputs and outputs without locations
    const std::string source = R"(
##GL_VERTEX_SHADER
#version 450
uniform float scale;
out vec2 uv;
void main() { uv = vec2(scale); gl_Position = vec4(0); }
##GL_FRAGMENT_SHADER
#version 450
in vec2 uv;
layout(location = 0) out vec4 color;
void main() { color = vec4(uv, 0, 1); }
)";
    auto result              = Vulkan::GLSLANG::crossCompileGLSL(source, "opengl_only.glsl");
    EXPECT_TRUE(result.openGL) << result.log;
    EXPECT_FALSE(result.vulkan);
    EXPECT_NE(result.log.find("opengl_only.glsl (GL_VERTEX_SHADER, Vulkan)"), std::string::npos) << result.log;
}

TEST_F(GLSLCrossCompile, FindsABlockWithAnotherLayoutInVulkan)
{
    // Push constants are std430 unless declared otherwise, as DRAW_BLOCK does: the array stride differs from std140.
    const std::string source = R"(
##GL_VERTEX_SHADER
#version 450
#ifdef VULKAN
layout(push_constant) uniform Draw
#else
layout(std140, binding = 0) uniform Draw
#endif
{
    vec3 position;
    float weights[2];
} draw;
void main() { gl_Position = vec4(draw.position, draw.weights[1]); }
)";
    auto result              = Vulkan::GLSLANG::crossCompileGLSL(source, "layout.glsl");
    EXPECT_TRUE(result.openGL) << result.log;
    EXPECT_TRUE(result.vulkan) << result.log;
    EXPECT_FALSE(result.consistent);
    EXPECT_NE(result.log.find("weights"), std::string::npos) << result.log;
}

class VulkanSingleFile : public VulkanTest
{
};

TEST_F(VulkanSingleFile, LoadsOneModulePerStage)
{
    TempShaders temp("saiga_test_vulkan_single_file_pipeline");
    auto file = temp.write("both.glsl", both_backends);

    Vulkan::GraphicsShaderPipeline pipeline;
    ASSERT_TRUE(pipeline.loadGLSLFile(base().device, file));
    EXPECT_TRUE(pipeline.valid());
    ASSERT_NE(pipeline.moduleAt(1), nullptr);
    EXPECT_EQ(pipeline.moduleAt(0)->stage, vk::ShaderStageFlagBits::eVertex);
    EXPECT_EQ(pipeline.moduleAt(1)->stage, vk::ShaderStageFlagBits::eFragment);
    EXPECT_EQ(pipeline.moduleAt(2), nullptr);

    Vulkan::GraphicsShaderPipeline fromSource;
    ASSERT_TRUE(fromSource.loadGLSLSource(base().device, R"(
##GL_FRAGMENT_SHADER
#version 450
layout(location = 0) out vec4 color;
void main() { color = vec4(1); }
)"));
    EXPECT_TRUE(fromSource.valid());
    pipeline.destroy();
    fromSource.destroy();
}

TEST_F(VulkanSingleFile, ReloadsWhenAnIncludeChanges)
{
    TempShaders temp("saiga_test_vulkan_single_file_reload");
    temp.write("color.glsl", "vec4 color() { return vec4(1, 0, 0, 1); }\n");
    auto file = temp.write("main.glsl",
                           "##GL_FRAGMENT_SHADER\n#version 450\n#include \"color.glsl\"\n"
                           "layout(location = 0) out vec4 outColor;\nvoid main() { outColor = color(); }\n");

    Vulkan::ShaderModule module;
    ASSERT_TRUE(module.loadGLSLStage(base().device, vk::ShaderStageFlagBits::eFragment, file));
    module.autoReloadInterval = std::chrono::milliseconds(0);
    EXPECT_FALSE(module.autoReload());

    // A newer write time than the one the module saw
    temp.write("color.glsl", "vec4 color() { return vec4(0, 1, 0, 1); }\n");
    std::filesystem::last_write_time(temp.dir / "color.glsl",
                                     std::filesystem::file_time_type::clock::now() + std::chrono::seconds(1));
    EXPECT_TRUE(module.autoReload());

    // An include missing while an editor saves it: the reload fails and keeps the module, and the include coming back
    // reloads it.
    std::filesystem::remove(temp.dir / "color.glsl");
    std::filesystem::last_write_time(file, std::filesystem::file_time_type::clock::now() + std::chrono::seconds(2));
    EXPECT_FALSE(module.autoReload());
    EXPECT_TRUE(module.valid());
    temp.write("color.glsl", "vec4 color() { return vec4(0, 0, 1, 1); }\n");
    std::filesystem::last_write_time(temp.dir / "color.glsl",
                                     std::filesystem::file_time_type::clock::now() + std::chrono::seconds(3));
    EXPECT_TRUE(module.autoReload());

    // A new include that does not exist yet: the reload fails, and creating it reloads.
    temp.write("main.glsl",
               "##GL_FRAGMENT_SHADER\n#version 450\n#include \"color.glsl\"\n#include \"scale.glsl\"\n"
               "layout(location = 0) out vec4 outColor;\nvoid main() { outColor = color() * scale(); }\n");
    std::filesystem::last_write_time(file, std::filesystem::file_time_type::clock::now() + std::chrono::seconds(4));
    EXPECT_FALSE(module.autoReload());
    EXPECT_TRUE(module.valid());
    temp.write("scale.glsl", "float scale() { return 0.5; }\n");
    std::filesystem::last_write_time(temp.dir / "scale.glsl",
                                     std::filesystem::file_time_type::clock::now() + std::chrono::seconds(5));
    EXPECT_TRUE(module.autoReload());

    // The same for an include that appears in a search path instead of next to the shader
    std::filesystem::create_directories(temp.dir / "lib");
    SearchPathes::shader.addSearchPath(temp.dir / "lib");
    temp.write("main.glsl",
               "##GL_FRAGMENT_SHADER\n#version 450\n#include \"color.glsl\"\n#include \"bias.glsl\"\n"
               "layout(location = 0) out vec4 outColor;\nvoid main() { outColor = color() + bias(); }\n");
    std::filesystem::last_write_time(file, std::filesystem::file_time_type::clock::now() + std::chrono::seconds(6));
    EXPECT_FALSE(module.autoReload());
    temp.write("lib/bias.glsl", "vec4 bias() { return vec4(0.1); }\n");
    std::filesystem::last_write_time(temp.dir / "lib/bias.glsl",
                                     std::filesystem::file_time_type::clock::now() + std::chrono::seconds(7));
    EXPECT_TRUE(module.autoReload());
    module.destroy();
}
