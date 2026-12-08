/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "TexturedAssetRenderer.h"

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
void TexturedAssetRenderer::destroy()
{
    Pipeline::destroy();
    shaderPipeline.destroy();
    uniformBufferVS.destroy();
}

void TexturedAssetRenderer::bindTexture(vk::CommandBuffer cmd, DescriptorSet& ds)
{
    bindDescriptorSet(cmd, ds);
}

void TexturedAssetRenderer::pushModel(vk::CommandBuffer cmd, mat4 model)
{
    pushConstant(cmd, model);
}



void TexturedAssetRenderer::updateUniformBuffers(vk::CommandBuffer cmd, mat4 view, mat4 proj)
{
    uboVS.projection = proj;
    uboVS.modelview  = view;
    uboVS.lightPos   = vec4(5, 5, 5, 0);
    uniformBufferVS.update(cmd, sizeof(UBOVS), &uboVS);
}

void TexturedAssetRenderer::init(VulkanBase& vulkanDevice, const RenderingFormats& formats,
                                 const std::string& vertShader, const std::string& fragShader)
{
    PipelineBase::init(vulkanDevice);
    uniformBufferVS.init(vulkanDevice, &uboVS, sizeof(UBOVS));
    shaderPipeline.load(device, {vertShader, fragShader});
    PipelineInfo info;
    info.addVertexInfo<VertexType>();
    create(formats, info);
    checkBlockSize("ubo", sizeof(UBOVS));
}

StaticDescriptorSet TexturedAssetRenderer::createAndUpdateDescriptorSet(Texture& texture)
{
    auto set = createDescriptorSet();
    set.assign("ubo", &uniformBufferVS);
    set.assign("texSampler", &texture);
    return set;
}



}  // namespace Vulkan
}  // namespace Saiga
