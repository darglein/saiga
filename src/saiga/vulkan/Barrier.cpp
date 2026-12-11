/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "Barrier.h"

#include "saiga/core/util/assert.h"

namespace Saiga
{
namespace Vulkan
{
vk::MemoryBarrier2 shaderWriteMemoryBarrier(ShaderWriteUse uses)
{
    SAIGA_ASSERT((uint32_t(uses) & ~uint32_t(ShaderWriteUse::AllUses)) == 0, "shaderWriteMemoryBarrier: unknown use");
    using Stage  = vk::PipelineStageFlagBits2;
    using Access = vk::AccessFlagBits2;
    const vk::PipelineStageFlags2 shaders =
        Stage::eComputeShader | Stage::ePreRasterizationShaders | Stage::eFragmentShader;

    vk::MemoryBarrier2 barrier;
    barrier.srcStageMask  = shaders;
    barrier.srcAccessMask = Access::eShaderStorageWrite;

    auto add = [&](ShaderWriteUse use, vk::PipelineStageFlags2 stages, vk::AccessFlags2 access)
    {
        if ((uses & use) == ShaderWriteUse::None) return;
        barrier.dstStageMask |= stages;
        barrier.dstAccessMask |= access;
    };
    add(ShaderWriteUse::SampledRead, shaders, Access::eShaderSampledRead);
    add(ShaderWriteUse::StorageImage, shaders, Access::eShaderStorageRead | Access::eShaderStorageWrite);
    add(ShaderWriteUse::StorageBuffer, shaders, Access::eShaderStorageRead | Access::eShaderStorageWrite);
    add(ShaderWriteUse::UniformRead, shaders, Access::eUniformRead);
    add(ShaderWriteUse::IndirectArguments, Stage::eDrawIndirect, Access::eIndirectCommandRead);
    add(ShaderWriteUse::VertexInput, Stage::eVertexInput, Access::eVertexAttributeRead | Access::eIndexRead);
    add(ShaderWriteUse::Transfer, Stage::eAllTransfer, Access::eTransferRead | Access::eTransferWrite);
    add(ShaderWriteUse::Attachment,
        Stage::eColorAttachmentOutput | Stage::eEarlyFragmentTests | Stage::eLateFragmentTests,
        Access::eColorAttachmentRead | Access::eColorAttachmentWrite | Access::eDepthStencilAttachmentRead |
            Access::eDepthStencilAttachmentWrite);
    add(ShaderWriteUse::HostRead, Stage::eHost, Access::eHostRead);
    return barrier;
}

void shaderWriteBarrier(vk::CommandBuffer cmd, ShaderWriteUse uses)
{
    if (uses == ShaderWriteUse::None) return;
    const vk::MemoryBarrier2 barrier = shaderWriteMemoryBarrier(uses);
    cmd.pipelineBarrier2(vk::DependencyInfo({}, barrier, nullptr, nullptr));
}

}  // namespace Vulkan
}  // namespace Saiga
