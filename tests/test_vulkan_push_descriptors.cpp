/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// Drawing the OpenGL way on Vulkan: uniforms written by name (ShaderBlockData) into the frame's uniform memory
// (FrameUniformAllocator) and textures pushed by name to a push descriptor set, several draws per frame with other
// values; the default descriptors of the bindings a draw doesn't set, also in descriptor sets.

#include "saiga/core/util/fileChecker.h"
#include "saiga/vulkan/buffer/FrameUniformAllocator.h"
#include "saiga/vulkan/pipeline/DefaultDescriptors.h"
#include "saiga/vulkan/pipeline/Pipeline.h"
#include "saiga/vulkan/texture/RenderTarget.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>

#include "vulkan_test_context.h"

using namespace Saiga;

namespace
{
// A rectangle (x0, y0, x1, y1 in NDC) of the color times the texture at its center, scaled by the push constant.
const char* vertexShader = R"(#version 450
layout(set = 0, binding = 0) uniform Params
{
    vec4 rect;
    vec4 color;
};
void main()
{
    vec2 corners[6] = vec2[](vec2(0, 0), vec2(1, 0), vec2(0, 1), vec2(0, 1), vec2(1, 0), vec2(1, 1));
    vec2 c          = corners[gl_VertexIndex];
    gl_Position     = vec4(mix(rect.xy, rect.zw, c), 0.5, 1);
}
)";

const char* fragmentShader = R"(#version 450
layout(set = 0, binding = 0) uniform Params
{
    vec4 rect;
    vec4 color;
};
layout(set = 0, binding = 1) uniform sampler2D albedo;
layout(push_constant) uniform Push
{
    float scale;
} pc;
layout(location = 0) out vec4 outColor;
void main()
{
    outColor = color * texture(albedo, vec2(0.5)) * pc.scale;
}
)";

// Resources the draws never set: their default descriptors must be valid (zeros).
const char* unsetResourcesShader = R"(#version 450
layout(set = 0, binding = 0) uniform Params
{
    vec4 rect;
    vec4 color;
};
layout(set = 0, binding = 1) uniform sampler2D albedo;
layout(set = 0, binding = 2) uniform isampler2DArray layers;
layout(set = 0, binding = 3) uniform usampler3D volume;
layout(set = 0, binding = 4) uniform samplerCube sky;
layout(set = 0, binding = 5) uniform sampler2DShadow shadow;
layout(set = 0, binding = 6) uniform Extra
{
    vec4 add;
};
layout(set = 0, binding = 7) readonly buffer Values
{
    vec4 values[];
};
layout(set = 0, binding = 8) uniform sampler2D many[3];
layout(location = 0) out vec4 outColor;
void main()
{
    vec4 unset = texture(albedo, vec2(0.5)) + vec4(texture(layers, vec3(0.5, 0.5, 0)).x) +
                 vec4(texture(volume, vec3(0.5)).x) + texture(sky, vec3(1, 0, 0)) +
                 vec4(texture(shadow, vec3(0.5, 0.5, 1)) * 0) + add + values[0] + texture(many[2], vec2(0.5));
    outColor = color + unset;
}
)";

class VulkanPushDescriptors : public VulkanTest
{
   protected:
    static Vulkan::PipelineInfo Info()
    {
        Vulkan::PipelineInfo info;
        info.rasterizationState.cullMode = vk::CullModeFlagBits::eNone;
        return info;
    }

    static std::unique_ptr<Vulkan::Texture2D> Texture(ucvec4 color)
    {
        TemplatedImage<ucvec4> img(1, 1);
        img(0, 0)    = color;
        auto texture = std::make_unique<Vulkan::Texture2D>();
        texture->fromImage(base(), img);
        return texture;
    }

    // The color channels within 1 (rounding of the conversion to 8 bits). The screenshot's alpha is always 255.
    static void ExpectColor(const ivec4& pixel, int r, int g, int b, const std::string& where = "")
    {
        EXPECT_NEAR(pixel(0), r, 1) << where;
        EXPECT_NEAR(pixel(1), g, 1) << where;
        EXPECT_NEAR(pixel(2), b, 1) << where;
    }

    // As ints, so that a failure prints numbers
    static ivec4 Pixel(const TemplatedImage<ucvec4>& img, int x, int y)
    {
        const ucvec4 p = img(y, x);
        return ivec4(p(0), p(1), p(2), p(3));
    }

    // The NDC rectangle of a quarter of the target: 0 top left, 1 top right, 2 bottom left, 3 bottom right
    static vec4 Quarter(int i)
    {
        const float x = (i % 2) ? 0.f : -1.f, y = (i / 2) ? 0.f : -1.f;
        return vec4(x, y, x + 1, y + 1);
    }
    // A pixel in the center of a quarter
    static ivec4 QuarterPixel(const TemplatedImage<ucvec4>& img, int i)
    {
        return Pixel(img, (i % 2) ? width * 3 / 4 : width / 4, (i / 2) ? height * 3 / 4 : height / 4);
    }

    bool Supported()
    {
        if (!base().pushDescriptors)
        {
            std::cout << "The device has no VK_KHR_push_descriptor" << std::endl;
            return false;
        }
        return true;
    }
};
}  // namespace

TEST_F(VulkanPushDescriptors, SeveralDrawsPerFrame)
{
    if (!Supported()) GTEST_SKIP() << "no VK_KHR_push_descriptor";
    Vulkan::Pipeline pipeline;
    pipeline.init(base());
    pipeline.setPushDescriptorSet(0);
    ASSERT_TRUE(pipeline.shaderPipeline.loadGLSLStrings(
        base().device,
        {{vk::ShaderStageFlagBits::eVertex, vertexShader}, {vk::ShaderStageFlagBits::eFragment, fragmentShader}}));
    pipeline.create(renderer->renderingFormats(), Info());
    EXPECT_TRUE(pipeline.descriptorSetLayout(0).isPushDescriptor());

    auto white = Texture(ucvec4(255, 255, 255, 255));
    auto blue  = Texture(ucvec4(0, 0, 255, 255));

    ShaderBlockData params = pipeline.blockData("Params");
    ShaderBlockData push   = pipeline.blockData("Push");
    ASSERT_TRUE(push.set("scale", 1.f));

    for (int frame = 0; frame < 6; ++frame)
    {
        // The uniforms change from frame to frame, the memory of a frame is used again when it is done.
        const float g = frame % 2 ? 1.f : 0.5f;
        app.onRender  = [&](vk::CommandBuffer cmd)
        {
            if (!pipeline.bind(cmd)) return;
            pipeline.pushConstants(cmd, push);
            // Red with the white texture
            params.set("rect", Quarter(0));
            params.set("color", vec4(1, 0, 0, 1));
            pipeline.pushUniforms(cmd, "Params", params);
            pipeline.pushTexture(cmd, "albedo", white.get());
            cmd.draw(6, 1, 0, 0);
            // Green, the texture of the draw before
            params.set("rect", Quarter(1));
            params.set("color", vec4(0, g, 0, 1));
            pipeline.pushUniforms(cmd, "Params", params);
            cmd.draw(6, 1, 0, 0);
            // White with the blue texture
            params.set("rect", Quarter(2));
            params.set("color", vec4(1, 1, 1, 1));
            pipeline.pushUniforms(cmd, "Params", params);
            pipeline.pushTexture(cmd, "albedo", blue.get());
            cmd.draw(6, 1, 0, 0);
            // Bound again: the texture is the default (zeros)
            if (!pipeline.bind(cmd)) return;
            pipeline.pushConstants(cmd, push);
            params.set("rect", Quarter(3));
            params.set("color", vec4(1, 1, 1, 1));
            pipeline.pushUniforms(cmd, "Params", params);
            cmd.draw(6, 1, 0, 0);
        };
        auto img = RenderFrame();
        ASSERT_EQ(img.w, width);
        ExpectColor(QuarterPixel(img, 0), 255, 0, 0, std::to_string(frame));
        ExpectColor(QuarterPixel(img, 1), 0, frame % 2 ? 255 : 128, 0, std::to_string(frame));
        ExpectColor(QuarterPixel(img, 2), 0, 0, 255, std::to_string(frame));
        ExpectColor(QuarterPixel(img, 3), 0, 0, 0, std::to_string(frame));
    }
    app.onRender = nullptr;
}

TEST_F(VulkanPushDescriptors, DefaultsOfUnsetResources)
{
    if (!Supported()) GTEST_SKIP() << "no VK_KHR_push_descriptor";
    // Validation fails the test if a used descriptor is not valid (see vulkan_test_context.h).
    Vulkan::Pipeline pipeline;
    pipeline.init(base());
    pipeline.setPushDescriptorSet(0);
    ASSERT_TRUE(pipeline.shaderPipeline.loadGLSLStrings(base().device,
                                                        {{vk::ShaderStageFlagBits::eVertex, vertexShader},
                                                         {vk::ShaderStageFlagBits::eFragment, unsetResourcesShader}}));
    pipeline.create(renderer->renderingFormats(), Info());

    ShaderBlockData params = pipeline.blockData("Params");
    params.set("rect", vec4(-1, -1, 1, 1));
    params.set("color", vec4(0.5f, 0.25f, 1, 1));
    app.onRender = [&](vk::CommandBuffer cmd)
    {
        if (!pipeline.bind(cmd)) return;
        pipeline.pushUniforms(cmd, "Params", params);
        cmd.draw(6, 1, 0, 0);
    };
    auto img     = RenderFrame();
    app.onRender = nullptr;
    ExpectColor(Pixel(img, width / 2, height / 2), 128, 64, 255);
}

TEST_F(VulkanPushDescriptors, DefaultsInDescriptorSets)
{
    // The same with a descriptor set that only gets the uniform block
    Vulkan::Pipeline pipeline;
    pipeline.init(base());
    ASSERT_TRUE(pipeline.shaderPipeline.loadGLSLStrings(base().device,
                                                        {{vk::ShaderStageFlagBits::eVertex, vertexShader},
                                                         {vk::ShaderStageFlagBits::eFragment, unsetResourcesShader}}));
    pipeline.create(renderer->renderingFormats(), Info());
    EXPECT_FALSE(pipeline.descriptorSetLayout(0).isPushDescriptor());

    ShaderBlockData params = pipeline.blockData("Params");
    params.set("rect", vec4(-1, -1, 1, 1));
    params.set("color", vec4(0.25f, 0.5f, 0, 1));
    Vulkan::UniformBuffer ubo;
    ubo.init(base(), params.data(), params.size());
    auto set = pipeline.createDescriptorSet();
    set.assign("Params", &ubo);

    app.onRender = [&](vk::CommandBuffer cmd)
    {
        if (!pipeline.bind(cmd)) return;
        pipeline.bindDescriptorSet(cmd, set);
        cmd.draw(6, 1, 0, 0);
    };
    auto img     = RenderFrame();
    app.onRender = nullptr;
    ExpectColor(Pixel(img, width / 2, height / 2), 64, 128, 0);
}

TEST_F(VulkanPushDescriptors, FrameUniformAllocator)
{
    Vulkan::FrameUniformAllocator uniforms;
    uniforms.init(base(), 1024);
    const auto& limits = base().physicalDevice.getProperties().limits;
    const vk::DeviceSize align =
        std::max(limits.minUniformBufferOffsetAlignment, limits.minStorageBufferOffsetAlignment);

    auto a = uniforms.allocate(100);
    auto b = uniforms.allocate(100);
    EXPECT_EQ(a.buffer, b.buffer);
    EXPECT_EQ(b.offset % align, 0u);
    EXPECT_GE(b.offset, a.offset + 100);
    EXPECT_EQ(b.size, 100u);
    // The rest of the block exactly (the bounds are checked without overflow)
    auto rest = uniforms.allocate(1024 - (b.offset + 100 + align - 1) / align * align);
    EXPECT_EQ(rest.buffer, a.buffer);
    EXPECT_EQ(rest.offset + rest.size, 1024u);
#ifdef SAIGA_ASSERTS
    EXPECT_DEATH(uniforms.allocate(std::numeric_limits<vk::DeviceSize>::max()), "more than a uniform or storage");
    EXPECT_DEATH(uniforms.allocate(16, vk::DeviceSize(1) << 63), "an alignment of");
    EXPECT_DEATH(uniforms.allocate(16, 3 * align), "no power of 2");
    // Also below the device's alignment (which it would be a multiple of)
    EXPECT_DEATH(uniforms.allocate(1, 3), "the alignment 3 is no power of 2");
#endif
    // Larger than a block: a block of its own
    auto big = uniforms.allocate(5000);
    EXPECT_NE(big.buffer, a.buffer);
    EXPECT_EQ(big.offset, 0u);
    std::memset(big.mapped, 7, 5000);

    // A ShaderBlockData's bytes
    ShaderBlock block;
    block.blockName = "B";
    block.size      = 16;
    block.members.push_back(ShaderBlockMember{"x", 4, ShaderType{ShaderScalarType::Float, 1, 1}});
    ShaderBlockData data(block);
    data.set("x", 2.5f);
    auto copy = uniforms.upload(data);
    float x;
    std::memcpy(&x, static_cast<char*>(copy.mapped) + 4, 4);
    EXPECT_EQ(x, 2.5f);

    // The frames reuse the memory of the frames that completed.
    for (int frame = 0; frame < 8; ++frame)
    {
        for (int i = 0; i < 3; ++i) uniforms.allocate(600);
        RenderFrame();
    }
    const vk::DeviceSize afterFrames = uniforms.capacity();
    for (int frame = 0; frame < 8; ++frame)
    {
        for (int i = 0; i < 3; ++i) uniforms.allocate(600);
        RenderFrame();
    }
    EXPECT_EQ(uniforms.capacity(), afterFrames) << "the memory does not grow from frame to frame";

    base().device.waitIdle();
    uniforms.reset();
    EXPECT_EQ(uniforms.allocate(16).offset, 0u);
    // A larger alignment than the device's
    const vk::DeviceSize larger = std::max<vk::DeviceSize>(256, align * 2);
    auto aligned                = uniforms.allocate(16, larger);
    EXPECT_EQ(aligned.offset % larger, 0u);
    EXPECT_GT(aligned.offset, 0u);
}

TEST_F(VulkanPushDescriptors, ShadowDefaultsCompare)
{
    // A shadow sampler's default has depth comparison enabled, the others not: another sampler
    ShaderImage color, shadow;
    shadow.depth   = true;
    auto& defaults = base().defaultDescriptors();
    auto c         = defaults.image(vk::DescriptorType::eCombinedImageSampler, color);
    auto d         = defaults.image(vk::DescriptorType::eCombinedImageSampler, shadow);
    ASSERT_TRUE(c && d);
    EXPECT_NE(c->sampler, d->sampler);
    EXPECT_NE(c->imageView, d->imageView);
}

TEST_F(VulkanPushDescriptors, OnePushSetPerPipeline)
{
#ifdef SAIGA_ASSERTS
    Vulkan::Pipeline pipeline;
    pipeline.init(base());
    pipeline.setPushDescriptorSet(1);
    pipeline.setPushDescriptorSet(1);
    EXPECT_DEATH(pipeline.setPushDescriptorSet(0), "only one push descriptor set");
#else
    GTEST_SKIP() << "needs SAIGA_ASSERTS";
#endif
}

// A fragment shader with a texture that no draw assigns
const std::string fragment2D = R"(#version 450
layout(set = 0, binding = 0) uniform Params
{
    vec4 rect;
    vec4 color;
};
layout(set = 0, binding = 1) uniform sampler2D tex;
layout(location = 0) out vec4 outColor;
void main()
{
    outColor = color + texture(tex, vec2(0.5));
}
)";

// The same with a cube map
std::string FragmentCube()
{
    std::string cube = fragment2D;
    cube.replace(cube.find("sampler2D"), 9, "samplerCube");
    cube.replace(cube.find("vec2(0.5)"), 9, "vec3(1, 0, 0)");
    return cube;
}

// A reload that changes the image type of a binding no draw assigns: the descriptor set gets the new default.
TEST_F(VulkanPushDescriptors, ReloadChangesDefaultImageType)
{
    const auto dir = std::filesystem::temp_directory_path() / "saiga_test_vulkan_push_descriptors";
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "default_type.vert") << vertexShader;
    std::ofstream(dir / "default_type.frag") << fragment2D;
    SearchPathes::shader.addSearchPath(dir.string());

    Vulkan::Pipeline pipeline;
    pipeline.init(base());
    ASSERT_TRUE(pipeline.shaderPipeline.load(base().device, {"default_type.vert", "default_type.frag"}));
    pipeline.create(renderer->renderingFormats(), Info());

    ShaderBlockData params = pipeline.blockData("Params");
    params.set("rect", vec4(-1, -1, 1, 1));
    params.set("color", vec4(0, 0.5f, 0, 1));
    Vulkan::UniformBuffer ubo;
    ubo.init(base(), params.data(), params.size());
    auto set = pipeline.createDescriptorSet();
    set.assign("Params", &ubo);
    app.onRender = [&](vk::CommandBuffer cmd)
    {
        if (!pipeline.bind(cmd)) return;
        pipeline.bindDescriptorSet(cmd, set);
        cmd.draw(6, 1, 0, 0);
    };
    ExpectColor(Pixel(RenderFrame(), width / 2, height / 2), 0, 128, 0, "2D");

    // The validation layer fails the test if the set kept the 2D default for the cube.
    const auto generation = pipeline.descriptorSetLayout(0).generation();
    std::ofstream(dir / "default_type.frag") << FragmentCube();
    pipeline.reload();
    EXPECT_NE(pipeline.descriptorSetLayout(0).generation(), generation);
    ExpectColor(Pixel(RenderFrame(), width / 2, height / 2), 0, 128, 0, "cube");
    app.onRender = nullptr;
    renderer->waitIdle();
    std::filesystem::remove_all(dir);
}

// A raw descriptor set can't get the default of another image type: such a reload keeps the previous pipeline.
TEST_F(VulkanPushDescriptors, ReloadKeepsImageTypesOfRawSets)
{
    const auto dir = std::filesystem::temp_directory_path() / "saiga_test_vulkan_push_descriptors_raw";
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "raw_type.vert") << vertexShader;
    std::ofstream(dir / "raw_type.frag") << fragment2D;
    SearchPathes::shader.addSearchPath(dir.string());

    Vulkan::Pipeline pipeline;
    pipeline.init(base());
    ASSERT_TRUE(pipeline.shaderPipeline.load(base().device, {"raw_type.vert", "raw_type.frag"}));
    pipeline.create(renderer->renderingFormats(), Info());
    vk::DescriptorSet raw = pipeline.createRawDescriptorSet();
    ASSERT_TRUE(raw);
    const uint32_t tex    = pipeline.bindingOf("tex");
    const auto generation = pipeline.descriptorSetLayout(0).generation();

    std::ofstream(dir / "raw_type.frag") << FragmentCube();
    pipeline.reload();
    EXPECT_EQ(pipeline.descriptorSetLayout(0).generation(), generation);
    ASSERT_TRUE(pipeline.descriptorSetLayout(0).imageOf(tex));
    EXPECT_EQ(pipeline.descriptorSetLayout(0).imageOf(tex)->dim, ShaderImageDim::Dim2D);
    EXPECT_EQ(pipeline.reflection().resource("tex")->image.dim, ShaderImageDim::Dim2D);

    renderer->waitIdle();
    base().descriptorPool.freeDescriptorSet(raw);
    std::filesystem::remove_all(dir);
}
