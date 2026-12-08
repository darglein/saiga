/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */


#pragma once

#include "saiga/vulkan/Shader/ShaderModule.h"

namespace Saiga
{
namespace Vulkan
{
class SAIGA_VULKAN_API ShaderPipelineBase
{
   public:
    ShaderPipelineBase() = default;
    ~ShaderPipelineBase() { destroy(); }

    // Owns the shader modules
    ShaderPipelineBase(const ShaderPipelineBase&)                = delete;
    ShaderPipelineBase& operator=(const ShaderPipelineBase&)     = delete;
    ShaderPipelineBase(ShaderPipelineBase&&) noexcept            = default;
    ShaderPipelineBase& operator=(ShaderPipelineBase&&) noexcept = default;

    // The load functions replace the current modules.

    bool load(vk::Device device, std::vector<std::string> shaders);
    bool loadGLSL(vk::Device device,
                  std::vector<std::tuple<std::string, vk::ShaderStageFlagBits, std::string>> shaders);

    bool loadCompute(vk::Device device, std::string shader, std::string injection = {});
    // From GLSL source code in memory (no #include, not reloaded). Returns false if a shader does not compile.
    bool loadGLSLStrings(vk::Device device,
                         const std::vector<std::pair<vk::ShaderStageFlagBits, std::string>>& shaders);
    // A shader in the single-file format of the OpenGL module: one module per stage of the file, in its order. The file
    // is reloaded as the GLSL files are. See GLSLANG::loadGLSLStage for the format.
    bool loadGLSLFile(vk::Device device, const std::string& file, const std::string& injection = {});
    // The same from source code in memory whose includes are already resolved (not reloaded).
    bool loadGLSLSource(vk::Device device, const std::string& source, const std::string& name = "shader");


    // Destroys the shader modules. Pipelines created from them stay valid.
    void destroy();

    // Recompiles all modules loaded from GLSL files (a module that fails to compile keeps its previous version).
    // Returns true if any module was recompiled.
    bool reload();

    // Returns if any of the shader modules was reloaded successfully. Cheap, see ShaderModule::autoReload().
    bool autoReload();

    /**
     * Checks if at least 1 shader module is loaded and
     * all shader modules are valid.
     */
    bool valid();

    // The reflection of all stages (see mergeShaderReflections). False (and the reason in error) if a module could not
    // be reflected or two stages declare a binding differently.
    bool reflection(ShaderReflection& merged, std::string* error = nullptr) const;

    // The i-th loaded module (null if none; the order of the pipeline's stages): its SPIR-V size and hashes key the
    // pipeline reuse
    const ShaderModule* moduleAt(size_t i) const { return i < modules.size() ? &modules[i] : nullptr; }

   protected:
    std::vector<vk::PipelineShaderStageCreateInfo> pipelineInfo;
    std::vector<ShaderModule> modules;

    // createModules false: for the reuse key, without creating the modules (ShaderModule::createPipelineInfo)
    void createPipelineInfo(bool createModules);
};

class SAIGA_VULKAN_API GraphicsShaderPipeline : public ShaderPipelineBase
{
   public:
    void addToPipeline(vk::GraphicsPipelineCreateInfo& pipelineCreateInfo, bool createModules = true);
};

class SAIGA_VULKAN_API ComputeShaderPipeline : public ShaderPipelineBase
{
   public:
    void addToPipeline(vk::ComputePipelineCreateInfo& pipelineCreateInfo, bool createModules = true);
};

}  // namespace Vulkan
}  // namespace Saiga
