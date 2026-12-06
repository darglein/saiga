/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "saiga/config.h"

#include <cstdint>
#include <string>
#include <vector>

namespace Saiga
{
// The stages of a GLSL program
enum class GLSLStage
{
    Vertex,
    TessControl,
    TessEvaluation,
    Geometry,
    Fragment,
    Compute,
};

/**
 * Shaders in the single-file format of the OpenGL module: all stages in one file, each after a line with its marker
 * (##GL_VERTEX_SHADER, ##GL_FRAGMENT_SHADER, ##GL_COMPUTE_SHADER, ...; see Saiga::ShaderCode). The same file compiles
 * for OpenGL (Saiga::Shader) and for Vulkan with the functions in Saiga::GLSL below:
 *
 *  - Includes are resolved as by the OpenGL module (Saiga::LoadFileAndResolveIncludes), and errors name the included
 *    file and its line.
 *  - OpenGL numbers the bindings of each kind of resource on its own, Vulkan numbers all resources of a descriptor set
 *    together. The bindings of the shader are the OpenGL ones; compiled for Vulkan they are moved to
 *    vulkanBinding(kind, binding) in set 0, so the descriptor set layout uses vulkanBinding as well. An array of
 *    textures takes one binding per element in OpenGL and one binding in Vulkan.
 *  - glslang defines VULKAN when it compiles for Vulkan. "saiga/backend.glsl" has the macros for the few differences
 *    of the two languages (the vertex and instance index, the per-draw block).
 *  - The inputs and outputs between stages need layout(location), as Vulkan matches them by location only.
 */
enum class GLSLResource
{
    // Samplers and textures (sampler2D, texture2D, sampler)
    Texture,
    // Storage images (image2D)
    Image,
    UniformBlock,
    StorageBlock,
};
// The first Vulkan binding of each kind. The ranges are larger than the bindings OpenGL guarantees.
constexpr uint32_t vulkanBindingBase(GLSLResource kind)
{
    switch (kind)
    {
        case GLSLResource::Texture:
            return 0;
        case GLSLResource::Image:
            return 128;
        case GLSLResource::UniformBlock:
            return 192;
        case GLSLResource::StorageBlock:
            return 320;
    }
    return 0;
}
// The Vulkan binding of the resource with the OpenGL binding glBinding in a single-file shader.
constexpr uint32_t vulkanBinding(GLSLResource kind, uint32_t glBinding)
{
    return vulkanBindingBase(kind) + glBinding;
}

/**
 * The result of GLSL::crossCompileGLSL: every stage of a single-file shader compiled for OpenGL (GLSL as an OpenGL
 * driver reads it) and for Vulkan, and the checks of what the compilers of each backend alone don't:
 *  - each input of a stage has the output of the previous stage in the pipeline with the same name (OpenGL's rule) and
 *    type at the same location (Vulkan's rule);
 *  - each uniform and storage block has the same member offsets in both.
 */
struct SAIGA_CORE_API GLSLCrossCompileResult
{
    bool openGL = false;
    bool vulkan = false;
    // Interface and block layout
    bool consistent = false;
    // The errors, each naming the stage and backend
    std::string log;
    bool ok() const { return openGL && vulkan && consistent; }
};

// The GLSL compiler glslang (https://github.com/KhronosGroup/glslang), built from submodules/glslang with the vulkan
// module or with SAIGA_WITH_GLSLANG. It needs no GPU and no graphics API, e.g. for tests that keep an application's
// shaders valid for both backends.
#ifdef SAIGA_USE_GLSLANG
namespace GLSL
{
/**
 * Compiles a GLSL file (one stage) to SPIR-V for Vulkan. Returns an empty vector if the file is not found or does not
 * compile. includedFiles (optional) receives the full names of all files included by the shader.
 *
 * Successful compiles are cached in the process: the same file, stage and injection with an unchanged main file and
 * unchanged includes return the cached SPIR-V without compiling (createFromString caches by the string and stage).
 */
SAIGA_CORE_API std::vector<uint32_t> loadGLSL(const std::string& file, GLSLStage stage,
                                              const std::string& injection            = {},
                                              std::vector<std::string>* includedFiles = nullptr);

// The same for GLSL code in memory, e.g. embedded in a .cpp file. #include is not supported in this mode.
SAIGA_CORE_API std::vector<uint32_t> createFromString(const std::string& source, GLSLStage stage);

// Inserts the injection in a new line after the '#version' line. Returns false if there is no '#version' line.
SAIGA_CORE_API bool addInjectionAfterVersion(std::string& source, const std::string& injection);

// The marker of the stage in the single-file format without the leading ##, e.g. "GL_VERTEX_SHADER".
SAIGA_CORE_API std::string singleFileStageName(GLSLStage stage);
// The stages of the shader in the order of the file. Returns false (and prints the marker) if a marker names no stage.
SAIGA_CORE_API bool singleFileStages(const std::string& source, std::vector<GLSLStage>& stages);

/**
 * One stage of a shader file in the single-file format, compiled to SPIR-V for Vulkan. Returns an empty vector if the
 * file has no such stage or it does not compile, also if an include is missing (unlike the OpenGL module, which
 * asserts; a hot reload keeps the previous module until the include is back). includedFiles (optional) receives the
 * files the shader includes.
 */
SAIGA_CORE_API std::vector<uint32_t> loadGLSLStage(const std::string& file, GLSLStage stage,
                                                   const std::string& injection            = {},
                                                   std::vector<std::string>* includedFiles = nullptr);
// The same for source code in memory whose includes are already resolved, e.g. shaders embedded in an executable.
// name is used in the error messages.
SAIGA_CORE_API std::vector<uint32_t> compileGLSLStage(const std::string& source, GLSLStage stage,
                                                      const std::string& name = "shader");

// Compiles every stage of a single-file shader for both backends and checks them, see GLSLCrossCompileResult.
SAIGA_CORE_API GLSLCrossCompileResult crossCompileGLSL(const std::string& source, const std::string& name = "shader");
// The same for a file; its includes are resolved as by loadGLSLStage.
SAIGA_CORE_API GLSLCrossCompileResult crossCompileGLSLFile(const std::string& file);

// Initializes glslang once per process (later calls do nothing; the compile functions call it too). quit() does
// nothing: glslang stays initialized until the process exits, so its built-in symbol tables are built only once.
SAIGA_CORE_API void init();
SAIGA_CORE_API void quit();
}  // namespace GLSL
#endif

}  // namespace Saiga
