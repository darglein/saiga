/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */


#pragma once
#include "saiga/core/rendering/ShaderBlockData.h"
#include "saiga/core/rendering/ShaderReflection.h"
#include "saiga/vulkan/Base.h"
#include "saiga/vulkan/Shader/ShaderPipeline.h"
#include "saiga/vulkan/svulkan.h"

#include "DescriptorSet.h"
#include "DescriptorSetLayout.h"

#include <functional>
#include <string>
#include <vector>

#include <type_traits>
namespace Saiga
{
namespace Vulkan
{
/**
 * Base class for both a graphics and compute pipeline.
 *
 * The layout (descriptor set layouts and push constant ranges) comes from the shaders: init(base) without a set count,
 * load the shaders, create(). The sets and ranges are read from the shaders' SPIR-V (see ShaderReflection), and the
 * descriptor sets take the resources by their names in the shaders:
 *
 *   PipelineBase::init(base);
 *   shaderPipeline.load(device, {"shader.vert", "shader.frag"});
 *   create(formats, info);
 *   checkBlockSize("ubo", sizeof(UBO));
 *   auto set = createDescriptorSet();
 *   set.assign("ubo", &uniformBuffer);
 *   set.assign("albedo", &texture);
 *
 * A set shared with other pipelines is given with addDescriptorSetLayout(layout, set) before create(): it is kept and
 * checked against the shaders. With init(base, n) all sets and ranges are given by hand, and create() checks them too.
 * A shader reload that changes the layout rebuilds it; the descriptor sets follow when they are bound next
 * (DescriptorSet::refresh).
 *
 * A set can instead be a push descriptor set (setPushDescriptorSet, needs VK_KHR_push_descriptor): its resources are
 * pushed by name with the commands, like OpenGL's texture units and binding points, so a draw site sets its uniforms
 * and textures and draws, without descriptor sets to allocate and keep alive:
 *
 *   PipelineBase::init(base);
 *   setPushDescriptorSet(0);
 *   ... create(formats, info);
 *   ShaderBlockData params = blockData("Params");
 *
 *   if (bind(cmd))                                // pushes the default descriptors of the set
 *   {
 *       params.set("color", color);
 *       pushUniforms(cmd, "Params", params);       // a copy in the frame's uniform memory (FrameUniformAllocator)
 *       pushTexture(cmd, "albedo", &texture, sampler);
 *       cmd.draw(3, 1, 0, 0);
 *   }
 *
 * Pushes accumulate until the next bind(): a binding that is not pushed keeps the default descriptor (or what was
 * pushed before for an earlier draw). Descriptor sets start with the default descriptors too (DefaultDescriptors).
 */

class SAIGA_VULKAN_API PipelineBase
{
   public:
    // ==== Initialization ====
    PipelineBase(vk::PipelineBindPoint type);
    virtual ~PipelineBase() { destroy(); }

    // Owns Vulkan objects
    PipelineBase(const PipelineBase&)            = delete;
    PipelineBase& operator=(const PipelineBase&) = delete;

    // The layout from the shaders (see above)
    void init(VulkanBase& base);
    // The layout by hand: numDescriptorSetLayouts sets, each given with addDescriptorSetLayout, and the push constant
    // ranges with addPushConstantRange.
    void init(VulkanBase& base, uint32_t numDescriptorSetLayouts);
    void destroy();

    void addDescriptorSetLayout(const DescriptorSetLayout& layout, uint32_t id = 0);
    void addPushConstantRange(vk::PushConstantRange pcr);
    /**
     * With the layout from the shaders, before create(): set `set` is a push descriptor set (see above). Needs
     * VulkanBase::pushDescriptors (asserted by create()). A given set (addDescriptorSetLayout) is a push set if its
     * layout is (DescriptorSetLayout::setPushDescriptor).
     */
    void setPushDescriptorSet(uint32_t set = 0);

    // ==== Runtime ====
    vk::DescriptorSet createRawDescriptorSet(uint32_t id = 0);
    StaticDescriptorSet createDescriptorSet(uint32_t id = 0);
    DynamicDescriptorSet createDynamicDescriptorSet(uint32_t id = 0);

    // Binds the pipeline and pushes the default descriptors of its push descriptor sets.
    SAIGA_WARN_UNUSED_RESULT bool bind(vk::CommandBuffer cmd);

    /**
     * Pushes a resource of a push descriptor set by its name in the shaders (the variable, or the block without
     * instance name), for the following draws or dispatches (after bind()). arrayElement: the element of an array of
     * textures. Asserts that the resource exists, is in a push set and has the right descriptor type.
     */
    void pushTexture(vk::CommandBuffer cmd, const std::string& name, Texture* texture, uint32_t arrayElement = 0);
    void pushTexture(vk::CommandBuffer cmd, const std::string& name, Texture* texture, const Sampler& sampler,
                     uint32_t arrayElement = 0);
    void pushImage(vk::CommandBuffer cmd, const std::string& name, const vk::DescriptorImageInfo& info,
                   uint32_t arrayElement = 0);
    // A uniform or storage buffer (a range of one, e.g. a FrameUniformAllocation::info())
    void pushBuffer(vk::CommandBuffer cmd, const std::string& name, const vk::DescriptorBufferInfo& info);
    void pushBuffer(vk::CommandBuffer cmd, const std::string& name, Buffer& buffer);
    // A copy of the block's data in the frame's uniform memory (VulkanBase::frameUniforms), pushed for block `name`
    void pushUniforms(vk::CommandBuffer cmd, const std::string& name, const ShaderBlockData& data);
    void pushUniforms(vk::CommandBuffer cmd, const std::string& name, const void* data, size_t size);

    /**
     * The data of a uniform, storage or push constant block of the shaders (by the name of the block or its variable),
     * all zero, to write by member name (see ShaderBlockData). Asserts that the shaders have the block.
     */
    ShaderBlockData blockData(const std::string& name) const;
    // Pushes the push constant block (data from blockData(name of the push constant block))
    void pushConstants(vk::CommandBuffer cmd, const ShaderBlockData& data);

    template <typename SetType>
    void bindDescriptorSet(vk::CommandBuffer cmd, SetType& descriptorSet, uint32_t firstSet = 0,
                           vk::ArrayProxy<const uint32_t> dynamicOffsets = nullptr)
    {
        descriptorSet.refresh();
        descriptorSet.update();
        cmd.bindDescriptorSets(type, pipelineLayout, firstSet, static_cast<vk::DescriptorSet>(descriptorSet),
                               dynamicOffsets);
    }

    void bindRawDescriptorSet(vk::CommandBuffer cmd, vk::DescriptorSet& descriptorSet, uint32_t firstSet = 0,
                              vk::ArrayProxy<const uint32_t> dynamicOffsets = nullptr)
    {
        cmd.bindDescriptorSets(type, pipelineLayout, firstSet, (descriptorSet), dynamicOffsets);
    }


    void pushConstant(vk::CommandBuffer cmd, vk::ShaderStageFlags stage, size_t size, const void* data,
                      size_t offset = 0);
    // With the stages of the ranges that contain the bytes (all stages that declare them). Bytes past the ranges, at
    // most the padding of a struct to 16 bytes, are not pushed.
    void pushConstantBytes(vk::CommandBuffer cmd, const void* data, size_t size, size_t offset = 0);
    template <typename T>
    void pushConstant(vk::CommandBuffer cmd, const T& value, size_t offset = 0)
    {
        static_assert(!std::is_pointer_v<T>, "pushConstant pushes the value: pass the object, not a pointer");
        pushConstantBytes(cmd, &value, sizeof(T), offset);
    }

    // The shaders' reflection of the last create() (or reload), empty if they could not be reflected
    const ShaderReflection& reflection() const { return shaderReflection; }
    const DescriptorSetLayout& descriptorSetLayout(uint32_t id = 0) const;
    uint32_t descriptorSetLayoutCount() const { return uint32_t(descriptorSetLayouts.size()); }
    const std::vector<vk::PushConstantRange>& getPushConstantRanges() const { return pushConstantRanges; }
    // The binding of a resource of the shaders by name (asserts that there is one), e.g. for a raw descriptor write
    uint32_t bindingOf(const std::string& name) const;

    /**
     * Checks that a C++ struct of `bytes` matches the block `name` of the shaders (a uniform, storage or push constant
     * block, by the name of the block or its variable): at least the block's size, at most that rounded up to 16
     * bytes. checkBlockSize asserts, blockSizeMatches returns false and the reason.
     */
    void checkBlockSize(const std::string& name, size_t bytes) const;
    bool blockSizeMatches(const std::string& name, size_t bytes, std::string* error = nullptr) const;

   protected:
    VulkanBase* base = nullptr;
    vk::Device device;
    vk::PipelineBindPoint type;

    vk::PipelineLayout pipelineLayout;
    vk::Pipeline pipeline;
    std::vector<DescriptorSetLayout> descriptorSetLayouts;
    std::vector<vk::PushConstantRange> pushConstantRanges;

    bool isInitialized() { return base; }

    // The layout from the shaders (init(base)), or written by hand (init(base, n))
    bool layoutFromShaders = false;
    // The sets given with addDescriptorSetLayout (kept, only checked)
    std::vector<bool> givenSets;
    // The sets of which raw descriptor sets were created (their layout must not change on a reload)
    std::vector<bool> rawSets;
    bool givenPushConstants = false;
    // The sets of setPushDescriptorSet
    std::vector<bool> pushSets;
    ShaderReflection shaderReflection;

    // The set and layout index of a resource of a push set (asserted)
    std::pair<uint32_t, uint32_t> pushTarget(const std::string& name, vk::DescriptorType& type) const;
    void pushWrite(vk::CommandBuffer cmd, uint32_t set, const vk::WriteDescriptorSet& write);

    /**
     * Reads the reflection of the shaders and builds the layouts that come from them, or checks the given ones. False
     * (and the reason in error) if the shaders don't fit the given layouts or can't be reflected for a layout from the
     * shaders; nothing is changed then. changed: a set layout or the push constant ranges changed, so the pipeline
     * layout must be created again. reloading: the set count can't grow, as the descriptor sets point to the layouts.
     */
    bool updateLayouts(const ShaderPipelineBase& shaders, bool reloading, bool& changed, std::string* error);
    // create(): asserts that the layouts fit the shaders and creates the pipeline layout.
    void prepareLayouts(const ShaderPipelineBase& shaders);
    // After a shader reload: the new pipeline (and pipeline layout if it changed), or the previous one if the new
    // shaders don't fit the given layouts.
    void applyReload(const ShaderPipelineBase& shaders, const std::function<vk::Pipeline(vk::PipelineLayout)>& make);
    void createPipelineLayout();
    // A new layout of descriptorSetLayouts and pushConstantRanges
    vk::PipelineLayout newPipelineLayout() const;

    // Sets the pipeline (the object's own: created with pipelineLayout). The old one is destroyed once the frames in
    // flight, which may still use it, are complete (or returned to the pool if it came from there).
    void replacePipeline(vk::Pipeline newPipeline);

    // Pipeline reuse (VulkanBase::reusePipelines): with a non-empty content key the pipeline of create() comes from the
    // device's pool or is created by make with a layout of its own for the pool (identically defined to pipelineLayout,
    // so binding sets and push constants with pipelineLayout is compatible); an empty key creates it with
    // pipelineLayout. pooledKey / pooledLayout: the current pipeline's key and creation layout (empty: its own)
    void setPipeline(const std::string& key, const std::function<vk::Pipeline(vk::PipelineLayout)>& make);
    // The key part of the layout: the bindings of every set and the push constant ranges
    void writeLayoutKey(std::string& key) const;
    std::string pooledKey;
    vk::PipelineLayout pooledLayout;

    virtual bool checkShader() = 0;
};


}  // namespace Vulkan
}  // namespace Saiga
