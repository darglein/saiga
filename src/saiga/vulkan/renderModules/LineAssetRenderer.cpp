/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "LineAssetRenderer.h"

#include "saiga/core/model/model_loader_obj.h"
#include "saiga/core/util/easylogging++.h"
#include "saiga/vulkan/Shader/all.h"
#include "saiga/vulkan/Vertex.h"
#if defined(SAIGA_OPENGL_INCLUDED)
#    error OpenGL was included somewhere.
#endif

namespace Saiga
{
namespace Vulkan
{
void LineAssetRenderer::destroy()
{
    Pipeline::destroy();
    shaderPipeline.destroy();
    uniformBufferVS.destroy();
}
bool LineAssetRenderer::bind(vk::CommandBuffer cmd)
{
    // The pipeline first: binding it applies a shader reload, which may change the layout the set must have.
    if (!Pipeline::bind(cmd)) return false;
    bindDescriptorSet(cmd, descriptorSet);
    return true;
}

void LineAssetRenderer::pushModel(VkCommandBuffer cmd, mat4 model, vec4 color)
{
    pc.model = model;
    pc.color = color;
    pushConstant(cmd, pc);
}


void LineAssetRenderer::updateUniformBuffers(vk::CommandBuffer cmd, mat4 view, mat4 proj)
{
    uboVS.projection = proj;
    uboVS.modelview  = view;
    uboVS.lightPos   = vec4(5, 5, 5, 0);
    uniformBufferVS.update(cmd, sizeof(UBOVS), &uboVS);
    //      cmd.updateBuffer(uniformBufferVS.m_memoryLocation.buffer,uniformBufferVS.m_memoryLocation.offset,sizeof(uboVS),&uboVS);
}

void LineAssetRenderer::init(VulkanBase& vulkanDevice, const RenderingFormats& formats, float lineWidth)
{
    PipelineBase::init(vulkanDevice);
    shaderPipeline.load(device, {"vulkan/line.vert", "vulkan/line.frag"});
    PipelineInfo info;
    info.inputAssemblyState.topology = vk::PrimitiveTopology::eLineList;
    if (base->enabledFeatures.wideLines)
    {
        info.rasterizationState.lineWidth = lineWidth;
    }
    else
    {
        if (lineWidth != 1.0f)
        {
            LOG(WARNING) << "Line width " << lineWidth << " requested, wide lines is not enabled or supported";
        }
    }
    info.addVertexInfo<VertexType>();
    create(formats, info);
    checkBlockSize("ubo", sizeof(UBOVS));
    checkBlockSize("PushConstants", sizeof(PC));

    uniformBufferVS.init(vulkanDevice, &uboVS, sizeof(UBOVS));
    descriptorSet = createDescriptorSet();
    descriptorSet.assign("ubo", &uniformBufferVS);
}



}  // namespace Vulkan
}  // namespace Saiga
