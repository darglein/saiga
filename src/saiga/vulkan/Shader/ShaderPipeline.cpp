/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "ShaderPipeline.h"

#include "saiga/core/rendering/ShaderParser.h"
#include "saiga/core/util/fileChecker.h"

#include "GLSL.h"

#include <iostream>

namespace Saiga
{
namespace Vulkan
{
bool ShaderPipelineBase::load(vk::Device device, std::vector<std::string> shaders)
{
    destroy();
    bool valid = true;
    for (auto& p : shaders)
    {
        modules.emplace_back();
        valid &= modules.back().load(device, p);
    }
    return valid;
}


bool ShaderPipelineBase::loadGLSL(vk::Device device,
                                  std::vector<std::tuple<std::string, vk::ShaderStageFlagBits, std::string>> shaders)
{
    destroy();
    bool valid = true;
    for (auto& p : shaders)
    {
        modules.emplace_back();
        valid &= modules.back().loadGLSL(device, std::get<1>(p), std::get<0>(p), std::get<2>(p));
    }
    return valid;
}

bool ShaderPipelineBase::loadGLSLStrings(vk::Device device,
                                         const std::vector<std::pair<vk::ShaderStageFlagBits, std::string>>& shaders)
{
    destroy();
    bool valid = true;
    for (auto& p : shaders)
    {
        auto spirv = GLSLANG::createFromString(p.second, p.first);
        if (spirv.empty())
        {
            valid = false;
            continue;
        }
        modules.emplace_back();
        modules.back().createSPIRV(device, p.first, spirv);
    }
    if (!valid) destroy();
    return valid;
}

bool ShaderPipelineBase::loadGLSLFile(vk::Device device, const std::string& file, const std::string& injection)
{
    destroy();
    auto path = SearchPathes::shader(file);
    if (path.empty())
    {
        std::cout << "Could not find " << file << std::endl;
        return false;
    }
    // The stages after resolving the includes, as the OpenGL module reads them
    std::string source;
    for (auto& line : LoadFileAndResolveIncludes(path, false).code) source += line + "\n";
    std::vector<vk::ShaderStageFlagBits> stages;
    if (!GLSLANG::singleFileStages(source, stages) || stages.empty()) return false;
    bool valid = true;
    for (auto stage : stages)
    {
        modules.emplace_back();
        valid &= modules.back().loadGLSLStage(device, stage, file, injection);
    }
    return valid;
}

bool ShaderPipelineBase::loadGLSLSource(vk::Device device, const std::string& source, const std::string& name)
{
    destroy();
    std::vector<vk::ShaderStageFlagBits> stages;
    if (!GLSLANG::singleFileStages(source, stages) || stages.empty()) return false;
    bool valid = true;
    for (auto stage : stages)
    {
        auto spirv = GLSLANG::compileGLSLStage(source, stage, name);
        if (spirv.empty())
        {
            valid = false;
            continue;
        }
        modules.emplace_back();
        modules.back().createSPIRV(device, stage, spirv);
    }
    if (!valid) destroy();
    return valid;
}

bool ShaderPipelineBase::loadCompute(vk::Device device, std::string shader, std::string injection)
{
    destroy();
    ShaderModule module;
    bool valid = module.load(device, shader, injection);
    if (valid)
    {
        modules.push_back(std::move(module));
    }
    return valid;
}

void ShaderPipelineBase::destroy()
{
    // Vulkan allows destroying shader modules while pipelines created from them are in use, so this does not have
    // to be deferred.
    modules.clear();
    pipelineInfo.clear();
}

bool ShaderPipelineBase::reload()
{
    bool r = false;
    for (auto& s : modules)
    {
        r |= s.reload();
    }
    return r;
}

bool ShaderPipelineBase::autoReload()
{
    bool r = false;
    for (auto& s : modules)
    {
        r |= s.autoReload();
    }
    return r;
}

bool ShaderPipelineBase::valid()
{
    if (modules.empty()) return false;

    for (auto& s : modules)
    {
        if (!s.valid()) return false;
    }
    return true;
}



bool ShaderPipelineBase::reflection(ShaderReflection& merged, std::string* error) const
{
    std::vector<ShaderReflection> stages;
    for (auto& s : modules)
    {
        if (!s.reflectionValid())
        {
            if (error) *error = "a shader module could not be reflected: " + s.reflectionError();
            merged = ShaderReflection();
            return false;
        }
        stages.push_back(s.reflection());
    }
    return mergeShaderReflections(stages, merged, error);
}

void ShaderPipelineBase::createPipelineInfo(bool createModules)
{
    pipelineInfo.clear();
    for (auto& s : modules)
    {
        pipelineInfo.push_back(s.createPipelineInfo(createModules));
    }
}

void GraphicsShaderPipeline::addToPipeline(vk::GraphicsPipelineCreateInfo& pipelineCreateInfo, bool createModules)
{
    createPipelineInfo(createModules);

    pipelineCreateInfo.stageCount = pipelineInfo.size();
    pipelineCreateInfo.pStages    = pipelineInfo.data();
}

void ComputeShaderPipeline::addToPipeline(vk::ComputePipelineCreateInfo& pipelineCreateInfo, bool createModules)
{
    SAIGA_ASSERT(!modules.empty());
    createPipelineInfo(createModules);
    pipelineCreateInfo.stage = pipelineInfo.front();
}



}  // namespace Vulkan
}  // namespace Saiga
