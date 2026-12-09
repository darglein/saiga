/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "saiga/config.h"
#include "saiga/core/rendering/GLSLCompiler.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace Saiga
{
// A set of shader stages, one bit per GLSLStage.
using GLSLStageFlags = uint32_t;
constexpr GLSLStageFlags glslStageBit(GLSLStage stage)
{
    return GLSLStageFlags(1) << static_cast<uint32_t>(stage);
}

// The kinds of resources a descriptor set holds (the Vulkan descriptor types).
enum class ShaderResourceKind
{
    // sampler2D, ...
    CombinedImageSampler,
    // texture2D, ...
    SampledImage,
    // sampler
    Sampler,
    // image2D, ...
    StorageImage,
    // samplerBuffer
    UniformTexelBuffer,
    // imageBuffer
    StorageTexelBuffer,
    // subpassInput
    InputAttachment,
    UniformBlock,
    StorageBlock,
};

SAIGA_CORE_API const char* to_string(ShaderResourceKind kind);

enum class ShaderScalarType
{
    Float,
    Double,
    Half,
    Int,
    UInt,
    Int64,
    UInt64,
    // In SPIR-V a bool in a block is an uint (OpenGL reports it as bool).
    Bool,
    // 8 and 16 bit integers (storage blocks with the 8 and 16 bit storage features)
    Int8,
    UInt8,
    Int16,
    UInt16,
};

// The type of a block member that is not a struct: a scalar, vector (rows > 1) or matrix (columns > 1).
struct SAIGA_CORE_API ShaderType
{
    ShaderScalarType scalar = ShaderScalarType::Float;
    uint32_t rows           = 1;
    uint32_t columns        = 1;

    // The GLSL name, e.g. "float", "ivec3", "mat4", "mat2x3"
    std::string glslName() const;
    bool operator==(const ShaderType& other) const
    {
        return scalar == other.scalar && rows == other.rows && columns == other.columns;
    }
    bool operator!=(const ShaderType& other) const { return !(*this == other); }
};

/**
 * A member of a block that is not a struct, named as OpenGL names its uniforms and buffer variables, so that the same
 * name finds it in both backends:
 *  - "member" in a block without instance name, "Block.member" (the name of the block, not of the instance) else
 *  - "s.member" for the members of a struct member, one entry per element of an array of structs: "lights[2].color"
 *  - "array[0]" for an array of scalars, vectors or matrices, with arraySize and arrayStride (one entry per element
 *    of the outer arrays of an array of arrays: "a[1][0]")
 *  - a runtime sized array has arraySize 0; an array of structs of runtime size lists the element [0] only
 */
struct SAIGA_CORE_API ShaderBlockMember
{
    std::string name;
    // In bytes from the start of the block
    uint32_t offset = 0;
    ShaderType type;
    // 1 if the member is not an array
    uint32_t arraySize   = 1;
    uint32_t arrayStride = 0;
    // Matrices: the bytes between the columns (rows if rowMajor)
    uint32_t matrixStride = 0;
    bool rowMajor         = false;
    // The member's name in the block, without the name of the block: the same in all stages
    std::string path;
    // Storage blocks: the array of the top-level member that contains this one (OpenGL's TOP_LEVEL_ARRAY_SIZE and
    // TOP_LEVEL_ARRAY_STRIDE): 1 and 0 if that member is not an array, size 0 for a runtime sized array
    uint32_t topLevelArraySize   = 1;
    uint32_t topLevelArrayStride = 0;

    // The bytes the member covers: all elements, from offset on
    uint32_t byteSize() const;
};

struct SAIGA_CORE_API ShaderBlock
{
    // The name of the block, e.g. "Camera" in "uniform Camera { ... } camera;"
    std::string blockName;
    // The bytes a buffer bound to the block must have at least: the end of its last member. A runtime sized array at
    // the end of a storage block counts with no element.
    uint32_t size = 0;
    std::vector<ShaderBlockMember> members;

    // nullptr if the block has no member of that name
    const ShaderBlockMember* member(const std::string& name) const;
};

// The SPIR-V dimensions of an image (in their order)
enum class ShaderImageDim
{
    Dim1D,
    Dim2D,
    Dim3D,
    Cube,
    Rect,
    Buffer,
    SubpassData,
};

// The image type of a sampler, texture, image, texel buffer or input attachment, e.g. "isampler2DArray"
struct SAIGA_CORE_API ShaderImage
{
    ShaderImageDim dim = ShaderImageDim::Dim2D;
    bool arrayed       = false;
    bool multisampled  = false;
    // A shadow sampler (sampler2DShadow)
    bool depth = false;
    // The type of the components a read returns: Float, Int or UInt (e.g. isampler2D: Int)
    ShaderScalarType sampledType = ShaderScalarType::Float;
    // Images: the SPIR-V image format of the layout qualifier (e.g. 1 for rgba32f), 0 if none
    uint32_t format = 0;
};

struct SAIGA_CORE_API ShaderResource
{
    // The name of the variable: of the instance for a block with instance name, else the name of the block.
    std::string name;
    ShaderResourceKind kind = ShaderResourceKind::CombinedImageSampler;
    uint32_t set            = 0;
    uint32_t binding        = 0;
    // The number of descriptors: 1 if not an array, the product of the sizes of an array of arrays, 0 for a runtime
    // sized array
    uint32_t arraySize    = 1;
    GLSLStageFlags stages = 0;
    // The members of a uniform or storage block
    ShaderBlock block;
    // The image type of the image kinds (not of a Sampler)
    ShaderImage image;

    bool isBlock() const
    {
        return kind == ShaderResourceKind::UniformBlock || kind == ShaderResourceKind::StorageBlock;
    }
};

// The push constant block of a Vulkan shader. Its members start at the offsets of the block (the range of a stage
// may start after 0).
struct SAIGA_CORE_API ShaderPushConstants
{
    // The name of the variable (of the instance, else of the block)
    std::string name;
    ShaderBlock block;
    GLSLStageFlags stages = 0;
};

/**
 * What a shader declares: its descriptors (samplers, images, texel buffers, uniform and storage blocks) with their
 * set, binding and members, and its push constant block. Read from the SPIR-V of a stage by reflectSPIRV, so it also
 * works for SPIR-V that was compiled elsewhere or ahead of time. mergeShaderReflections combines the stages of a
 * pipeline.
 *
 * The SPIR-V must keep its names (glslang and glslangValidator do, unless stripped with -g0 or by an optimizer).
 */
struct SAIGA_CORE_API ShaderReflection
{
    GLSLStageFlags stages = 0;
    // Ordered by set and binding
    std::vector<ShaderResource> resources;
    std::optional<ShaderPushConstants> pushConstants;

    // By name (the name of the variable, or of the block), nullptr if there is none.
    const ShaderResource* resource(const std::string& name) const;
    const ShaderResource* resource(uint32_t set, uint32_t binding) const;
    // The number of sets: the highest set + 1
    uint32_t setCount() const;
};

/**
 * Reads the reflection of one stage from its SPIR-V (the stage is that of its entry point). Returns false (and the
 * reason in error) for invalid SPIR-V, a resource without name, and the declarations Vulkan pipelines can't have
 * (e.g. two resources at the same set and binding).
 */
SAIGA_CORE_API bool reflectSPIRV(const uint32_t* code, size_t words, ShaderReflection& reflection,
                                 std::string* error = nullptr);
SAIGA_CORE_API bool reflectSPIRV(const std::vector<uint32_t>& code, ShaderReflection& reflection,
                                 std::string* error = nullptr);

/**
 * The reflection of a pipeline from that of its stages: a resource used in several stages has the stages of all.
 * Returns false (and the reason in error) if two stages declare the same set and binding differently (another kind or
 * array size, or a member at another offset or of another type). The members of a block are the union of those of the
 * stages, its size the largest. The push constants of all stages are one range from 0 to the largest end.
 */
SAIGA_CORE_API bool mergeShaderReflections(const std::vector<ShaderReflection>& stages, ShaderReflection& merged,
                                           std::string* error = nullptr);

}  // namespace Saiga
