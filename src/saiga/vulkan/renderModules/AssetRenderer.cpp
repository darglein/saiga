/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "AssetRenderer.h"

#include "saiga/core/model/model_loader_obj.h"
#include "saiga/vulkan/Shader/all.h"
#include "saiga/vulkan/Vertex.h"

#if defined(SAIGA_OPENGL_INCLUDED)
#    error OpenGL was included somewhere.
#endif

namespace Saiga
{
namespace Vulkan
{
void AssetRenderer::destroy()
{
    Pipeline::destroy();
    shaderPipeline.destroy();
    uniformBufferVS.destroy();
}
bool AssetRenderer::bind(vk::CommandBuffer cmd)
{
    // The pipeline first: binding it applies a shader reload, which may change the layout the set must have.
    if (!Pipeline::bind(cmd)) return false;
    bindDescriptorSet(cmd, descriptorSet);
    return true;
}

void AssetRenderer::pushModel(VkCommandBuffer cmd, mat4 model)
{
    pushConstant(cmd, model);
}


void AssetRenderer::updateUniformBuffers(vk::CommandBuffer cmd, mat4 view, mat4 proj)
{
    uboVS.projection = proj;
    uboVS.modelview  = view;
    uboVS.lightPos   = vec4(5, 5, 5, 0);
    uniformBufferVS.update(cmd, sizeof(uboVS), &uboVS);
}

void AssetRenderer::init(VulkanBase& vulkanDevice, const RenderingFormats& formats)
{
    PipelineBase::init(vulkanDevice);
    shaderPipeline.load(device, {vertexShader, fragmendShader});
    PipelineInfo info;
    info.addVertexInfo<VertexNC>();
    create(formats, info);
    checkBlockSize("ubo", sizeof(UBOVS));

    descriptorSet = createDescriptorSet();
    uniformBufferVS.init(vulkanDevice, &uboVS, sizeof(UBOVS));
    descriptorSet.assign("ubo", &uniformBufferVS);
}



}  // namespace Vulkan
}  // namespace Saiga
