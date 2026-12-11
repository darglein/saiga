/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "saiga/vulkan/svulkan.h"

#include <cstdint>

namespace Saiga
{
namespace Vulkan
{
/**
 * The uses of shader writes for shaderWriteBarrier, as the bits of glMemoryBarrier (in brackets) name them.
 */
enum class ShaderWriteUse : uint32_t
{
    None = 0,
    // texture()/texelFetch() in any shader (GL_TEXTURE_FETCH_BARRIER_BIT)
    SampledRead = 1u << 0,
    // imageLoad/imageStore/image atomics (GL_SHADER_IMAGE_ACCESS_BARRIER_BIT)
    StorageImage = 1u << 1,
    // Storage buffer reads, writes and atomics (GL_SHADER_STORAGE_BARRIER_BIT)
    StorageBuffer = 1u << 2,
    // Uniform buffer reads (GL_UNIFORM_BARRIER_BIT)
    UniformRead = 1u << 3,
    // Arguments of indirect draws and dispatches (GL_COMMAND_BARRIER_BIT)
    IndirectArguments = 1u << 4,
    // Vertex and index buffers (GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT, GL_ELEMENT_ARRAY_BARRIER_BIT)
    VertexInput = 1u << 5,
    // Copies, uploads and downloads (GL_BUFFER_UPDATE_BARRIER_BIT, GL_TEXTURE_UPDATE_BARRIER_BIT,
    // GL_PIXEL_BUFFER_BARRIER_BIT)
    Transfer = 1u << 6,
    // Color and depth attachments (GL_FRAMEBUFFER_BARRIER_BIT)
    Attachment = 1u << 7,
    // Reads of mapped memory on the host after the wait (GL_CLIENT_MAPPED_BUFFER_BARRIER_BIT)
    HostRead = 1u << 8,
    AllUses  = (1u << 9) - 1,
};

inline ShaderWriteUse operator|(ShaderWriteUse a, ShaderWriteUse b)
{
    return ShaderWriteUse(uint32_t(a) | uint32_t(b));
}
inline ShaderWriteUse operator&(ShaderWriteUse a, ShaderWriteUse b)
{
    return ShaderWriteUse(uint32_t(a) & uint32_t(b));
}

/**
 * The barrier of shaderWriteBarrier: from the storage writes (images, buffers, atomics) of earlier compute, vertex
 * and fragment shaders to the uses by later commands.
 */
SAIGA_VULKAN_API vk::MemoryBarrier2 shaderWriteMemoryBarrier(ShaderWriteUse uses);

/**
 * The counterpart of glMemoryBarrier: makes what earlier shaders wrote to storage images and storage buffers visible
 * to the uses by later commands of the command buffer, with one global memory barrier (synchronization2).
 *
 *   glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT)
 *   -> shaderWriteBarrier(cmd, ShaderWriteUse::SampledRead | ShaderWriteUse::StorageImage)
 *
 * Unlike OpenGL, images have a layout: a storage image stays in eGeneral, which sampling allows too, so it needs only
 * this barrier; a change of the layout (e.g. to eShaderReadOnlyOptimal) is an image barrier
 * (Texture::transitionImageLayout) instead.
 */
SAIGA_VULKAN_API void shaderWriteBarrier(vk::CommandBuffer cmd, ShaderWriteUse uses);

}  // namespace Vulkan
}  // namespace Saiga
