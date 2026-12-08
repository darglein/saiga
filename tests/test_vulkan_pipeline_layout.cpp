/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// Pipelines whose layout comes from their shaders (PipelineBase::init(base)): the descriptor set layouts and push
// constant ranges read from the SPIR-V, the resources assigned by name, the check of layouts given by hand, and a
// shader reload that changes the layout.

#include "saiga/core/util/fileChecker.h"
#include "saiga/vulkan/buffer/Buffer.h"
#include "saiga/vulkan/pipeline/ComputePipeline.h"
#include "saiga/vulkan/pipeline/Pipeline.h"
#include "saiga/vulkan/pipeline/ShaderLayout.h"
#include "saiga/vulkan/texture/RenderTarget.h"

#include <cstring>
#include <filesystem>
#include <fstream>

#include "vulkan_test_context.h"

using namespace Saiga;

namespace
{
const char* vertexShader = R"(#version 450
layout(set = 0, binding = 0) uniform Params
{
    vec4 offset;
    vec4 tint;
} params;
layout(push_constant) uniform Push
{
    vec4 scale;
} pc;
void main()
{
    vec2 corners[3] = vec2[](vec2(-1, -1), vec2(3, -1), vec2(-1, 3));
    gl_Position     = vec4(corners[gl_VertexIndex] * pc.scale.xy + params.offset.xy, 0.5, 1);
}
)";

const char* fragmentShader = R"(#version 450
layout(set = 0, binding = 0) uniform Params
{
    vec4 offset;
    vec4 tint;
} params;
layout(set = 0, binding = 1) uniform sampler2D albedo;
layout(push_constant) uniform Push
{
    vec4 scale;
} pc;
layout(location = 0) out vec4 color;
void main()
{
    color = texture(albedo, vec2(0.5)) * params.tint * pc.scale.w;
}
)";

struct Params
{
    float offset[4];
    float tint[4];
};

const vk::ShaderStageFlags vertexAndFragment = vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment;

class VulkanPipelineLayout : public VulkanTest
{
   protected:
    // The triangle of the vertex shader is clockwise.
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

    // Draws a triangle over the 4x4 target with the pipeline and the set and returns the center pixel.
    static ucvec4 Draw(Vulkan::Pipeline& pipeline, Vulkan::DescriptorSet& set, Vulkan::RenderTarget& target)
    {
        Submit(
            [&](vk::CommandBuffer cmd)
            {
                target.begin(cmd, true, vec4(0, 0, 0, 0));
                if (pipeline.bind(cmd))
                {
                    pipeline.bindDescriptorSet(cmd, set);
                    pipeline.pushConstant(cmd, vec4(1, 1, 0, 1));
                    cmd.draw(3, 1, 0, 0);
                }
                target.end(cmd);
            });
        auto data = target.colorTexture().download();
        ucvec4 center;
        std::memcpy(center.data(), data.data() + (2 * 4 + 2) * 4, 4);
        return center;
    }
};
}  // namespace

TEST_F(VulkanPipelineLayout, FromShaders)
{
    Vulkan::RenderTarget target;
    target.create(base(), 4, 4);

    Vulkan::Pipeline pipeline;
    pipeline.init(base());
    ASSERT_TRUE(pipeline.shaderPipeline.loadGLSLStrings(
        base().device,
        {{vk::ShaderStageFlagBits::eVertex, vertexShader}, {vk::ShaderStageFlagBits::eFragment, fragmentShader}}));
    pipeline.create(target.renderingFormats(), Info());

    // The set of the shaders: the block in both stages, the texture in the fragment shader
    ASSERT_EQ(pipeline.descriptorSetLayoutCount(), 1u);
    const auto& bindings = pipeline.descriptorSetLayout(0).getBindings();
    ASSERT_EQ(bindings.size(), 2u);
    EXPECT_EQ(bindings.at(0).binding, 0u);
    EXPECT_EQ(bindings.at(0).descriptorType, vk::DescriptorType::eUniformBuffer);
    EXPECT_EQ(bindings.at(0).stageFlags, vertexAndFragment);
    EXPECT_EQ(bindings.at(1).descriptorType, vk::DescriptorType::eCombinedImageSampler);
    EXPECT_EQ(bindings.at(1).stageFlags, vk::ShaderStageFlags(vk::ShaderStageFlagBits::eFragment));
    EXPECT_EQ(bindings.at(1).descriptorCount, 1u);

    // One push constant range for both stages
    ASSERT_EQ(pipeline.getPushConstantRanges().size(), 1u);
    EXPECT_EQ(pipeline.getPushConstantRanges()[0], vk::PushConstantRange(vertexAndFragment, 0, 16));

    // The block sizes by the name of the variable or the block
    pipeline.checkBlockSize("params", sizeof(Params));
    std::string error;
    EXPECT_TRUE(pipeline.blockSizeMatches("Params", sizeof(Params)));
    EXPECT_FALSE(pipeline.blockSizeMatches("Params", 16, &error));
    EXPECT_NE(error.find("32 bytes"), std::string::npos) << error;
    EXPECT_FALSE(pipeline.blockSizeMatches("Params", 64));
    EXPECT_TRUE(pipeline.blockSizeMatches("Push", 16));
    // Also by the variable of the push constant block
    EXPECT_TRUE(pipeline.blockSizeMatches("pc", 16));
    EXPECT_FALSE(pipeline.blockSizeMatches("nothing", 16, &error));

    // Drawn with the resources assigned by name
    Params params = {{0, 0, 0, 0}, {1, 0.5f, 1, 1}};
    Vulkan::UniformBuffer ubo;
    ubo.init(base(), &params, sizeof(params));
    auto texture = Texture(ucvec4(200, 200, 100, 255));
    auto set     = pipeline.createDescriptorSet();
    set.assign("params", &ubo);
    set.assign("albedo", texture.get());
    EXPECT_EQ(Draw(pipeline, set, target), ucvec4(200, 100, 100, 255));
}

// The layout of a pipeline of saiga that is written by hand (TextureDisplay) comes out the same from its shaders,
// without what the shaders don't use.
TEST_F(VulkanPipelineLayout, SameAsWrittenByHand)
{
    Vulkan::RenderTarget target;
    target.create(base(), 4, 4);
    Vulkan::Pipeline pipeline;
    pipeline.init(base());
    ASSERT_TRUE(pipeline.shaderPipeline.load(base().device, {"vulkan/blit.vert", "vulkan/blit.frag"}));
    Vulkan::PipelineInfo info;
    info.addVertexInfo<VertexNC>();
    pipeline.create(target.renderingFormats(), info);

    const auto& bindings = pipeline.descriptorSetLayout(0).getBindings();
    ASSERT_EQ(bindings.size(), 1u);
    EXPECT_EQ(bindings.at(11), vk::DescriptorSetLayoutBinding(11, vk::DescriptorType::eCombinedImageSampler, 1,
                                                              vk::ShaderStageFlagBits::eFragment));
    // TextureDisplay also declares a push constant range for a mat4, which blit.vert does not have.
    EXPECT_TRUE(pipeline.getPushConstantRanges().empty());
}

TEST_F(VulkanPipelineLayout, Compute)
{
    const char* shader = R"(#version 450
layout(local_size_x = 8) in;
layout(set = 0, binding = 0) buffer Data { uint values[]; } data;
layout(push_constant) uniform Push { uint add; } pc;
void main() { data.values[gl_GlobalInvocationID.x] += pc.add; }
)";
    Vulkan::ComputePipeline pipeline;
    pipeline.init(base());
    ASSERT_TRUE(pipeline.shaderPipeline.loadGLSLStrings(base().device, {{vk::ShaderStageFlagBits::eCompute, shader}}));
    pipeline.create();
    EXPECT_EQ(pipeline.descriptorSetLayout(0).getBindings().at(0).descriptorType, vk::DescriptorType::eStorageBuffer);
    EXPECT_EQ(pipeline.getPushConstantRanges()[0], vk::PushConstantRange(vk::ShaderStageFlagBits::eCompute, 0, 4));

    std::vector<uint32_t> values(8, 1);
    Vulkan::Buffer buffer;
    buffer.createBuffer(base(), values.size() * 4, vk::BufferUsageFlagBits::eStorageBuffer,
                        vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
    buffer.upload(values.data(), values.size() * 4);
    auto set = pipeline.createDescriptorSet();
    set.assign("data", &buffer);
    Submit(
        [&](vk::CommandBuffer cmd)
        {
            if (pipeline.bind(cmd))
            {
                pipeline.bindDescriptorSet(cmd, set);
                pipeline.pushConstant(cmd, uint32_t(41));
                cmd.dispatch(1, 1, 1);
            }
        });
    buffer.download(values.data(), values.size() * 4);
    for (auto v : values) EXPECT_EQ(v, 42u);
}

// A set given by hand (e.g. shared with other pipelines) is kept and checked; the other sets come from the shaders.
TEST_F(VulkanPipelineLayout, GivenSet)
{
    Vulkan::RenderTarget target;
    target.create(base(), 4, 4);
    Vulkan::Pipeline pipeline;
    pipeline.init(base());
    // More bindings and stages than the shaders need
    pipeline.addDescriptorSetLayout({{0, {0, vk::DescriptorType::eUniformBuffer, 1, vk::ShaderStageFlagBits::eAll}},
                                     {1, {1, vk::DescriptorType::eCombinedImageSampler, 1, vertexAndFragment}},
                                     {2, {5, vk::DescriptorType::eStorageBuffer, 1, vertexAndFragment}}},
                                    0);
    ASSERT_TRUE(pipeline.shaderPipeline.loadGLSLStrings(
        base().device,
        {{vk::ShaderStageFlagBits::eVertex, vertexShader}, {vk::ShaderStageFlagBits::eFragment, fragmentShader}}));
    pipeline.create(target.renderingFormats(), Info());
    EXPECT_EQ(pipeline.descriptorSetLayout(0).getBindings().size(), 3u);
    // The names point to the indices of the given layout
    EXPECT_EQ(pipeline.descriptorSetLayout(0).indexOf("albedo"), std::optional<uint32_t>(1));
    EXPECT_EQ(pipeline.descriptorSetLayout(0).indexOf("Params"), std::optional<uint32_t>(0));

    Params params = {{0, 0, 0, 0}, {1, 1, 1, 1}};
    Vulkan::UniformBuffer ubo;
    ubo.init(base(), &params, sizeof(params));
    Vulkan::Buffer unused;
    unused.createBuffer(base(), 16, vk::BufferUsageFlagBits::eStorageBuffer,
                        vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
    auto texture = Texture(ucvec4(10, 20, 30, 255));
    auto set     = pipeline.createDescriptorSet();
    set.assign("params", &ubo);
    set.assign("albedo", texture.get());
    set.assign(2, &unused);
    EXPECT_EQ(Draw(pipeline, set, target), ucvec4(10, 20, 30, 255));
}

// The check of layouts written by hand against the shaders, with the reason of a mismatch.
TEST_F(VulkanPipelineLayout, CheckLayout)
{
    Vulkan::Pipeline pipeline;
    pipeline.init(base());
    ASSERT_TRUE(pipeline.shaderPipeline.loadGLSLStrings(
        base().device,
        {{vk::ShaderStageFlagBits::eVertex, vertexShader}, {vk::ShaderStageFlagBits::eFragment, fragmentShader}}));
    ShaderReflection r;
    ASSERT_TRUE(pipeline.shaderPipeline.reflection(r));

    using Map      = Vulkan::DescriptorSetLayout::BindingMapType;
    const Map good = {{0, {0, vk::DescriptorType::eUniformBuffer, 1, vertexAndFragment}},
                      {1, {1, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment}}};
    std::string error;
    EXPECT_TRUE(Vulkan::checkDescriptorSetLayout(good, r, 0, &error)) << error;

    Map missing = good;
    missing.erase(1);
    EXPECT_FALSE(Vulkan::checkDescriptorSetLayout(missing, r, 0, &error));
    EXPECT_NE(error.find("no binding for albedo"), std::string::npos) << error;

    Map wrongType               = good;
    wrongType[1].descriptorType = vk::DescriptorType::eSampledImage;
    EXPECT_FALSE(Vulkan::checkDescriptorSetLayout(wrongType, r, 0, &error));
    EXPECT_NE(error.find("albedo"), std::string::npos) << error;

    // The block is read in the vertex and the fragment shader
    Map fewStages           = good;
    fewStages[0].stageFlags = vk::ShaderStageFlagBits::eVertex;
    EXPECT_FALSE(Vulkan::checkDescriptorSetLayout(fewStages, r, 0, &error));
    EXPECT_NE(error.find("params"), std::string::npos) << error;

    // Per stage: both stages read the 16 bytes of the push constants
    const ShaderReflection& vertex = pipeline.shaderPipeline.moduleAt(0)->reflection();
    EXPECT_TRUE(Vulkan::checkPushConstantRanges({{vertexAndFragment, 0, 16}}, vertex, &error)) << error;
    EXPECT_FALSE(Vulkan::checkPushConstantRanges({{vertexAndFragment, 0, 8}}, vertex, &error));
    EXPECT_FALSE(Vulkan::checkPushConstantRanges({{vk::ShaderStageFlagBits::eFragment, 0, 16}}, vertex, &error));
    EXPECT_TRUE(Vulkan::checkPushConstantRanges(
        {{vk::ShaderStageFlagBits::eVertex, 0, 8}, {vk::ShaderStageFlagBits::eVertex, 8, 8}}, vertex, &error))
        << error;
}

// A reload that adds a texture rebuilds the layout; the descriptor set is allocated again with what was assigned to it.
TEST_F(VulkanPipelineLayout, ReloadChangesLayout)
{
    const auto dir = std::filesystem::temp_directory_path() / "saiga_test_vulkan_pipeline_layout";
    std::filesystem::create_directories(dir);
    auto write = [&](const std::string& source)
    {
        std::ofstream(dir / "layout_test.frag") << source;
        std::ofstream(dir / "layout_test.vert") << vertexShader;
    };
    write(fragmentShader);
    SearchPathes::shader.addSearchPath(dir.string());

    Vulkan::RenderTarget target;
    target.create(base(), 4, 4);
    Vulkan::Pipeline pipeline;
    pipeline.init(base());
    ASSERT_TRUE(pipeline.shaderPipeline.load(base().device, {"layout_test.vert", "layout_test.frag"}));
    pipeline.create(target.renderingFormats(), Info());

    Params params = {{0, 0, 0, 0}, {1, 1, 1, 1}};
    Vulkan::UniformBuffer ubo;
    ubo.init(base(), &params, sizeof(params));
    auto albedo = Texture(ucvec4(200, 100, 50, 255));
    auto detail = Texture(ucvec4(128, 255, 255, 255));
    auto set    = pipeline.createDescriptorSet();
    set.assign("params", &ubo);
    set.assign("albedo", albedo.get());
    EXPECT_EQ(Draw(pipeline, set, target), ucvec4(200, 100, 50, 255));
    const auto generation = pipeline.descriptorSetLayout(0).generation();

    // A second texture at a new binding
    std::string withDetail = fragmentShader;
    withDetail.replace(withDetail.find("layout(push_constant)"), 0,
                       "layout(set = 0, binding = 2) uniform sampler2D detail;\n");
    withDetail.replace(withDetail.find("color = "), std::string("color = ").size(),
                       "color = texture(detail, vec2(0.5)) * ");
    write(withDetail);
    pipeline.reload();
    EXPECT_EQ(pipeline.descriptorSetLayout(0).getBindings().size(), 3u);
    EXPECT_NE(pipeline.descriptorSetLayout(0).generation(), generation);

    // The set keeps the block and the albedo texture
    set.assign("detail", detail.get());
    EXPECT_EQ(Draw(pipeline, set, target), ucvec4(100, 100, 50, 255));

    // A reload that keeps the layout keeps the set
    const auto generation2 = pipeline.descriptorSetLayout(0).generation();
    withDetail += "\n// a comment\n";
    write(withDetail);
    pipeline.reload();
    EXPECT_EQ(pipeline.descriptorSetLayout(0).generation(), generation2);
    EXPECT_EQ(Draw(pipeline, set, target), ucvec4(100, 100, 50, 255));

    std::filesystem::remove_all(dir);
}

// A reload that doesn't fit a layout written by hand keeps the previous pipeline.
TEST_F(VulkanPipelineLayout, ReloadThatDoesNotFitKeepsPipeline)
{
    const auto dir = std::filesystem::temp_directory_path() / "saiga_test_vulkan_pipeline_layout_given";
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "given_test.frag") << fragmentShader;
    std::ofstream(dir / "given_test.vert") << vertexShader;
    SearchPathes::shader.addSearchPath(dir.string());

    Vulkan::RenderTarget target;
    target.create(base(), 4, 4);
    Vulkan::Pipeline pipeline;
    pipeline.init(base(), 1);
    pipeline.addDescriptorSetLayout(
        {{0, {0, vk::DescriptorType::eUniformBuffer, 1, vertexAndFragment}},
         {1, {1, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment}}});
    pipeline.addPushConstantRange({vertexAndFragment, 0, 16});
    ASSERT_TRUE(pipeline.shaderPipeline.load(base().device, {"given_test.vert", "given_test.frag"}));
    pipeline.create(target.renderingFormats(), Info());

    Params params = {{0, 0, 0, 0}, {1, 1, 1, 1}};
    Vulkan::UniformBuffer ubo;
    ubo.init(base(), &params, sizeof(params));
    auto albedo = Texture(ucvec4(200, 100, 50, 255));
    auto set    = pipeline.createDescriptorSet();
    // By name also with a layout by hand
    set.assign("params", &ubo);
    set.assign("albedo", albedo.get());
    EXPECT_EQ(Draw(pipeline, set, target), ucvec4(200, 100, 50, 255));

    // A texture the given layout doesn't have: the previous pipeline stays
    std::string withDetail = fragmentShader;
    withDetail.replace(withDetail.find("layout(push_constant)"), 0,
                       "layout(set = 0, binding = 2) uniform sampler2D detail;\n");
    withDetail.replace(withDetail.find("color = "), std::string("color = ").size(),
                       "color = texture(detail, vec2(0.5)) * ");
    std::ofstream(dir / "given_test.frag") << withDetail;
    pipeline.reload();
    EXPECT_EQ(pipeline.descriptorSetLayout(0).getBindings().size(), 2u);
    EXPECT_EQ(Draw(pipeline, set, target), ucvec4(200, 100, 50, 255));

    std::filesystem::remove_all(dir);
}

// A raw descriptor set can't follow a layout change: a reload that would change its set keeps the previous pipeline.
TEST_F(VulkanPipelineLayout, ReloadKeepsLayoutOfRawSets)
{
    const auto dir = std::filesystem::temp_directory_path() / "saiga_test_vulkan_pipeline_layout_raw";
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "raw_test.frag") << fragmentShader;
    std::ofstream(dir / "raw_test.vert") << vertexShader;
    SearchPathes::shader.addSearchPath(dir.string());

    Vulkan::RenderTarget target;
    target.create(base(), 4, 4);
    Vulkan::Pipeline pipeline;
    pipeline.init(base());
    ASSERT_TRUE(pipeline.shaderPipeline.load(base().device, {"raw_test.vert", "raw_test.frag"}));
    pipeline.create(target.renderingFormats(), Info());
    vk::DescriptorSet raw = pipeline.createRawDescriptorSet();
    EXPECT_TRUE(raw);
    const auto generation = pipeline.descriptorSetLayout(0).generation();

    std::string withDetail = fragmentShader;
    withDetail.replace(withDetail.find("layout(push_constant)"), 0,
                       "layout(set = 0, binding = 2) uniform sampler2D detail;\n");
    withDetail.replace(withDetail.find("color = "), std::string("color = ").size(),
                       "color = texture(detail, vec2(0.5)) * ");
    std::ofstream(dir / "raw_test.frag") << withDetail;
    pipeline.reload();
    EXPECT_EQ(pipeline.descriptorSetLayout(0).getBindings().size(), 2u);
    EXPECT_EQ(pipeline.descriptorSetLayout(0).generation(), generation);

    std::filesystem::remove_all(dir);
}

// A reload that moves a resource to another binding: the set writes what was assigned by name at the new binding.
TEST_F(VulkanPipelineLayout, ReloadMovesBinding)
{
    const auto dir = std::filesystem::temp_directory_path() / "saiga_test_vulkan_pipeline_layout_move";
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "move_test.frag") << fragmentShader;
    std::ofstream(dir / "move_test.vert") << vertexShader;
    SearchPathes::shader.addSearchPath(dir.string());

    Vulkan::RenderTarget target;
    target.create(base(), 4, 4);
    Vulkan::Pipeline pipeline;
    pipeline.init(base());
    ASSERT_TRUE(pipeline.shaderPipeline.load(base().device, {"move_test.vert", "move_test.frag"}));
    pipeline.create(target.renderingFormats(), Info());

    Params params = {{0, 0, 0, 0}, {1, 1, 1, 1}};
    Vulkan::UniformBuffer ubo;
    ubo.init(base(), &params, sizeof(params));
    auto albedo = Texture(ucvec4(200, 100, 50, 255));
    auto set    = pipeline.createDescriptorSet();
    set.assign("params", &ubo);
    set.assign("albedo", albedo.get());
    EXPECT_EQ(Draw(pipeline, set, target), ucvec4(200, 100, 50, 255));

    // The texture moves from binding 1 to 3
    std::string moved = fragmentShader;
    moved.replace(moved.find("binding = 1"), std::string("binding = 1").size(), "binding = 3");
    std::ofstream(dir / "move_test.frag") << moved;
    pipeline.reload();
    ASSERT_TRUE(pipeline.reflection().resource("albedo"));
    EXPECT_EQ(pipeline.reflection().resource("albedo")->binding, 3u);
    EXPECT_EQ(Draw(pipeline, set, target), ucvec4(200, 100, 50, 255));

    std::filesystem::remove_all(dir);
}

// A reload that swaps two textures of the same type: the Vulkan layout stays, the set maps its resources again.
TEST_F(VulkanPipelineLayout, ReloadSwapsBindings)
{
    const auto dir = std::filesystem::temp_directory_path() / "saiga_test_vulkan_pipeline_layout_swap";
    std::filesystem::create_directories(dir);
    const std::string twoTextures = R"(#version 450
layout(set = 0, binding = 1) uniform sampler2D albedo;
layout(set = 0, binding = 2) uniform sampler2D detail;
layout(location = 0) out vec4 color;
void main() { color = vec4(texture(albedo, vec2(0.5)).r, texture(detail, vec2(0.5)).g, 0, 1); }
)";
    std::ofstream(dir / "swap_test.frag") << twoTextures;
    std::ofstream(dir / "swap_test.vert") << vertexShader;
    SearchPathes::shader.addSearchPath(dir.string());

    Vulkan::RenderTarget target;
    target.create(base(), 4, 4);
    Vulkan::Pipeline pipeline;
    pipeline.init(base());
    ASSERT_TRUE(pipeline.shaderPipeline.load(base().device, {"swap_test.vert", "swap_test.frag"}));
    pipeline.create(target.renderingFormats(), Info());

    Params params = {{0, 0, 0, 0}, {1, 1, 1, 1}};
    Vulkan::UniformBuffer ubo;
    ubo.init(base(), &params, sizeof(params));
    auto red   = Texture(ucvec4(200, 0, 0, 255));
    auto green = Texture(ucvec4(0, 100, 0, 255));
    auto set   = pipeline.createDescriptorSet();
    set.assign("params", &ubo);
    set.assign("albedo", red.get());
    set.assign("detail", green.get());
    EXPECT_EQ(Draw(pipeline, set, target), ucvec4(200, 100, 0, 255));

    std::string swapped = twoTextures;
    swapped.replace(swapped.find("binding = 1"), 11, "binding = 9");
    swapped.replace(swapped.find("binding = 2"), 11, "binding = 1");
    swapped.replace(swapped.find("binding = 9"), 11, "binding = 2");
    std::ofstream(dir / "swap_test.frag") << swapped;
    pipeline.reload();
    ASSERT_TRUE(pipeline.reflection().resource("albedo"));
    EXPECT_EQ(pipeline.reflection().resource("albedo")->binding, 2u);
    EXPECT_EQ(Draw(pipeline, set, target), ucvec4(200, 100, 0, 255));

    std::filesystem::remove_all(dir);
}

// Push constants whose bytes are in the ranges of different stages: each part is pushed with its stages.
TEST_F(VulkanPipelineLayout, PushConstantsOfDifferentStages)
{
    std::string fragment = R"(#version 450
layout(set = 0, binding = 0) uniform Params { vec4 offset; vec4 tint; } params;
layout(set = 0, binding = 1) uniform sampler2D albedo;
layout(push_constant) uniform Push { vec4 scale; vec4 tint; } pc;
layout(location = 0) out vec4 color;
void main() { color = texture(albedo, vec2(0.5)) * pc.tint; }
)";
    Vulkan::RenderTarget target;
    target.create(base(), 4, 4);
    Vulkan::Pipeline pipeline;
    pipeline.init(base());
    // The vertex shader reads the first 16 bytes, the fragment shader 32
    pipeline.addPushConstantRange({vk::ShaderStageFlagBits::eVertex, 0, 16});
    pipeline.addPushConstantRange({vk::ShaderStageFlagBits::eFragment, 0, 32});
    ASSERT_TRUE(pipeline.shaderPipeline.loadGLSLStrings(
        base().device,
        {{vk::ShaderStageFlagBits::eVertex, vertexShader}, {vk::ShaderStageFlagBits::eFragment, fragment}}));
    pipeline.create(target.renderingFormats(), Info());

    Params params = {{0, 0, 0, 0}, {1, 1, 1, 1}};
    Vulkan::UniformBuffer ubo;
    ubo.init(base(), &params, sizeof(params));
    auto texture = Texture(ucvec4(200, 200, 200, 255));
    auto set     = pipeline.createDescriptorSet();
    set.assign("params", &ubo);
    set.assign("albedo", texture.get());
    struct
    {
        float scale[4] = {1, 1, 0, 1};
        float tint[4]  = {1, 0.5f, 0, 1};
    } push;
    Submit(
        [&](vk::CommandBuffer cmd)
        {
            target.begin(cmd, true, vec4(0, 0, 0, 0));
            if (pipeline.bind(cmd))
            {
                pipeline.bindDescriptorSet(cmd, set);
                pipeline.pushConstant(cmd, push);
                cmd.draw(3, 1, 0, 0);
            }
            target.end(cmd);
        });
    auto data = target.colorTexture().download();
    ucvec4 center;
    std::memcpy(center.data(), data.data() + (2 * 4 + 2) * 4, 4);
    EXPECT_EQ(center, ucvec4(200, 100, 0, 255));
}
