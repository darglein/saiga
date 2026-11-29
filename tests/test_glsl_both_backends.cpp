/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// One shader file in the single-file format drawn by OpenGL (in Vulkan's clip space) and by Vulkan: both images are
// the same. The shader uses what differs between the backends: the bindings of a texture and a uniform block (both 0
// in OpenGL, different in Vulkan), the per-draw block (push constants in Vulkan), the vertex index and the depth
// range of the clip space.
//
// Needs an EGL display and a Vulkan device; skipped without either. To test on Mesa's software renderers, as CI does:
//   export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
//   VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json ctest -R test_glsl_both_backends

#include "saiga/core/framework/framework.h"
#include "saiga/opengl/egl/offscreen_window.h"
#include "saiga/opengl/framebuffer.h"
#include "saiga/opengl/pipeline.h"
#include "saiga/opengl/shader/shader.h"
#include "saiga/opengl/texture/Texture.h"
#include "saiga/vulkan/Shader/GLSL.h"
#include "saiga/vulkan/buffer/UniformBuffer.h"
#include "saiga/vulkan/pipeline/Pipeline.h"
#include "saiga/vulkan/texture/RenderTarget.h"
#include "saiga/vulkan/texture/Sampler.h"
#include "saiga/vulkan/texture/Texture.h"

#include <cstring>
#include <filesystem>
#include <fstream>

#include "vulkan_test_context.h"

using namespace Saiga;
using Vulkan::GLSLANG::GLSLResource;
using Vulkan::GLSLANG::vulkanBinding;

namespace
{
const std::string shader_source = R"(
##GL_VERTEX_SHADER
#version 450
#include "saiga/backend.glsl"
DRAW_BLOCK(1) Draw
{
    vec4 offset;
} draw;
layout(location = 0) out vec2 uv;
void main()
{
    // A quad as a triangle strip of 4 vertices
    vec2 corner = vec2(VERTEX_ID & 1, VERTEX_ID >> 1);
    uv          = corner;
    gl_Position = vec4((corner * 2 - 1) * 0.5 + draw.offset.xy, 0.25, 1);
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
    // The depth: 0.25 in Vulkan's clip space, 0.625 in OpenGL's
    color.a = gl_FragCoord.z;
}
)";

constexpr int size = 32;

// Moves the quad off the center, a quarter of the image to the right and an eighth up (Vulkan's y points down).
const vec4 offset = vec4(0.5f, -0.25f, 0, 0);
const vec4 tint   = vec4(1, 1, 1, 1);

// 4x4 texels, each of another color
TemplatedImage<ucvec4> Texels()
{
    TemplatedImage<ucvec4> img(4, 4);
    for (int y = 0; y < 4; ++y)
    {
        for (int x = 0; x < 4; ++x) img(y, x) = ucvec4(x * 80, y * 80, 255 - (x + y) * 30, 255);
    }
    return img;
}
}  // namespace

class GLSLBothBackends : public VulkanTest
{
   public:
    static void SetUpTestSuite()
    {
        SaigaParameters params;
        params.shaderDirectory.push_back(SAIGA_PROJECT_SOURCE_DIR "/shader");
        params.shaderDirectory.push_back(SAIGA_PROJECT_SOURCE_DIR "/shader/include");
        initSaiga(params);
        VulkanTest::SetUpTestSuite();
    }

   protected:
    void SetUp() override
    {
        VulkanTest::SetUp();
        if (IsSkipped()) return;
        dir = std::filesystem::temp_directory_path() / "saiga_test_glsl_both_backends";
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        file = (dir / "quad.glsl").string();
        std::ofstream(file) << shader_source;
    }
    void TearDown() override
    {
        if (!dir.empty()) std::filesystem::remove_all(dir);
        VulkanTest::TearDown();
    }

    // Row 0 is the first row in memory.
    TemplatedImage<ucvec4> RenderOpenGL()
    {
        TemplatedImage<ucvec4> img(size, size);
        auto texels = Texels();

        auto shader = std::make_shared<Shader>();
        EXPECT_TRUE(shader->init(file));
        auto texture = std::make_shared<Texture>();
        texture->create(4, 4, GL_RGBA, GL_RGBA8, GL_UNSIGNED_BYTE, texels.data());
        texture->setFiltering(GL_NEAREST);
        texture->setWrap(GL_CLAMP_TO_EDGE);
        auto color = std::make_shared<Texture>();
        color->create(size, size, GL_RGBA, GL_RGBA8, GL_UNSIGNED_BYTE);
        Framebuffer fb;
        fb.create();
        fb.attachTexture(color);
        fb.bind();

        GLuint buffers[2];
        glCreateBuffers(2, buffers);
        glNamedBufferData(buffers[0], sizeof(vec4), tint.data(), GL_STATIC_DRAW);
        glNamedBufferData(buffers[1], sizeof(vec4), offset.data(), GL_STATIC_DRAW);
        GLuint vao;
        glGenVertexArrays(1, &vao);

        setClipSpace(ClipSpace::Vulkan);
        glViewport(0, 0, size, size);
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_CULL_FACE);
        glDisable(GL_BLEND);
        glClearColor(0, 0, 0, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        if (shader->bind())
        {
            texture->bind(0);
            glBindBufferBase(GL_UNIFORM_BUFFER, 0, buffers[0]);
            glBindBufferBase(GL_UNIFORM_BUFFER, 1, buffers[1]);
            glBindVertexArray(vao);
            glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
            glBindVertexArray(0);
            shader->unbind();
        }
        glReadBuffer(GL_COLOR_ATTACHMENT0);
        glReadPixels(0, 0, size, size, GL_RGBA, GL_UNSIGNED_BYTE, img.data());
        EXPECT_EQ(glGetError(), GL_NO_ERROR);

        setClipSpace(ClipSpace::OpenGL);
        glDeleteVertexArrays(1, &vao);
        glDeleteBuffers(2, buffers);
        fb.unbind();
        return img;
    }

    TemplatedImage<ucvec4> RenderVulkan()
    {
        TemplatedImage<ucvec4> img(size, size);
        auto texels = Texels();

        Vulkan::RenderTargetParameters targetParams;
        targetParams.depthFormat = vk::Format::eUndefined;
        Vulkan::RenderTarget target;
        target.create(base(), size, size, targetParams);

        Vulkan::Texture2D texture;
        // As OpenGL's upload: the rows in the order of the image (fromImage flips them by default)
        texture.fromImage(base(), texels, vk::ImageUsageFlagBits::eSampled, false);
        Vulkan::SamplerParameters samplerParams;
        samplerParams.setFilter(vk::Filter::eNearest);
        samplerParams.setAddressMode(vk::SamplerAddressMode::eClampToEdge);
        Vulkan::Sampler sampler;
        sampler.create(base(), samplerParams);
        Vulkan::UniformBuffer params;
        params.init(base(), tint.data(), sizeof(vec4));

        const uint32_t textureBinding = vulkanBinding(GLSLResource::Texture, 0);
        const uint32_t paramsBinding  = vulkanBinding(GLSLResource::UniformBlock, 0);
        Vulkan::Pipeline pipeline;
        pipeline.init(base(), 1);
        pipeline.addDescriptorSetLayout(
            {{textureBinding,
              {textureBinding, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment}},
             {paramsBinding,
              {paramsBinding, vk::DescriptorType::eUniformBuffer, 1, vk::ShaderStageFlagBits::eFragment}}});
        pipeline.addPushConstantRange({vk::ShaderStageFlagBits::eVertex, 0, sizeof(vec4)});
        EXPECT_TRUE(pipeline.shaderPipeline.loadGLSLFile(base().device, file));
        Vulkan::PipelineInfo info;
        info.inputAssemblyState.topology        = vk::PrimitiveTopology::eTriangleStrip;
        info.rasterizationState.cullMode        = vk::CullModeFlagBits::eNone;
        info.depthStencilState.depthTestEnable  = VK_FALSE;
        info.depthStencilState.depthWriteEnable = VK_FALSE;
        pipeline.create(target.renderingFormats(), info);

        auto set = pipeline.createDescriptorSet();
        set.assign(textureBinding, &texture, sampler);
        set.assign(paramsBinding, &params);

        bool bound = false;
        Submit(
            [&](vk::CommandBuffer cmd)
            {
                target.begin(cmd);
                bound = pipeline.bind(cmd);
                if (bound)
                {
                    pipeline.bindDescriptorSet(cmd, set);
                    pipeline.pushConstant(cmd, vk::ShaderStageFlagBits::eVertex, sizeof(vec4), offset.data());
                    cmd.draw(4, 1, 0, 0);
                }
                target.end(cmd);
            });
        EXPECT_TRUE(bound);

        auto data = target.colorTexture().download();
        EXPECT_EQ(data.size(), size_t(size * size * 4));
        if (data.size() == size_t(size * size * 4)) std::memcpy(img.data(), data.data(), data.size());

        pipeline.destroy();
        params.destroy();
        texture.destroy();
        target.destroy();
        return img;
    }

    std::filesystem::path dir;
    std::string file;
};

TEST_F(GLSLBothBackends, DrawTheSameImage)
{
    auto result = Vulkan::GLSLANG::crossCompileGLSLFile(file);
    ASSERT_TRUE(result.ok()) << result.log;

    if (!CreateEGLContext()) GTEST_SKIP() << "No EGL display available";
    bool clipControl = getVersionMajor() * 10 + getVersionMinor() >= 45 || hasExtension("GL_ARB_clip_control");
    TemplatedImage<ucvec4> gl;
    if (clipControl) gl = RenderOpenGL();
    TerminateEGLContext();
    if (!clipControl) GTEST_SKIP() << "No OpenGL 4.5 or GL_ARB_clip_control";

    auto vk = RenderVulkan();

    // The quad covers a quarter of the image and holds every texel.
    int covered = 0;
    for (int y = 0; y < size; ++y)
    {
        for (int x = 0; x < size; ++x)
        {
            ASSERT_EQ(gl(y, x), vk(y, x)) << "at " << x << ", " << y;
            covered += vk(y, x) != ucvec4(0, 0, 0, 255);
        }
    }
    EXPECT_EQ(covered, size * size / 4);
    // The top left texel at the top left corner of the quad: x from 16 to 32, y from 4 to 20 (row 0 is the top). The
    // alpha is the depth.
    auto texel = [](int y, int x)
    {
        ucvec4 c = Texels()(y, x);
        c(3)     = 64;
        return c;
    };
    EXPECT_EQ(vk(4, 16), texel(0, 0));
    EXPECT_EQ(vk(19, 31), texel(3, 3));
}
