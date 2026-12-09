/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// Shaders in the single-file format of the OpenGL module loaded into Vulkan pipelines and modules. The compiler itself
// (Saiga::GLSL, which GLSLANG wraps with Vulkan's stage flags) is tested by test_core_glsl_compiler.

#include "saiga/core/framework/framework.h"
#include "saiga/core/util/fileChecker.h"
#include "saiga/vulkan/Shader/GLSL.h"
#include "saiga/vulkan/Shader/ShaderPipeline.h"

#include <filesystem>
#include <fstream>

#include "vulkan_test_context.h"

using namespace Saiga;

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

TEST_F(GLSLSingleFile, FindsTheStagesInTheOrderOfTheFile)
{
    std::vector<vk::ShaderStageFlagBits> stages;
    ASSERT_TRUE(Vulkan::GLSLANG::singleFileStages(both_backends, stages));
    EXPECT_EQ(stages, (std::vector<vk::ShaderStageFlagBits>{vk::ShaderStageFlagBits::eVertex,
                                                            vk::ShaderStageFlagBits::eFragment}));

    EXPECT_FALSE(Vulkan::GLSLANG::singleFileStages("##GL_PIXEL_SHADER\n#version 450\nvoid main() {}\n", stages));
    EXPECT_EQ(Vulkan::GLSLANG::singleFileStageName(vk::ShaderStageFlagBits::eCompute), "GL_COMPUTE_SHADER");
}

class VulkanSingleFile : public VulkanDeviceTest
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
