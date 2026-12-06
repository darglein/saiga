/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "GLSL.h"

#include "saiga/core/util/file.h"
#include "saiga/core/util/fileChecker.h"

#include <cstring>
#include <iostream>

namespace Saiga
{
namespace Vulkan
{
namespace GLSLANG
{
// The compiler is saiga_core's (Saiga::GLSL); these functions take Vulkan's stage flags.
static GLSLStage toStage(vk::ShaderStageFlagBits stage)
{
    switch (stage)
    {
        case vk::ShaderStageFlagBits::eVertex:
            return GLSLStage::Vertex;
        case vk::ShaderStageFlagBits::eTessellationControl:
            return GLSLStage::TessControl;
        case vk::ShaderStageFlagBits::eTessellationEvaluation:
            return GLSLStage::TessEvaluation;
        case vk::ShaderStageFlagBits::eGeometry:
            return GLSLStage::Geometry;
        case vk::ShaderStageFlagBits::eFragment:
            return GLSLStage::Fragment;
        case vk::ShaderStageFlagBits::eCompute:
            return GLSLStage::Compute;
        default:
            SAIGA_ASSERT(0);
            return GLSLStage::Vertex;
    }
}

static vk::ShaderStageFlagBits toVulkan(GLSLStage stage)
{
    switch (stage)
    {
        case GLSLStage::Vertex:
            return vk::ShaderStageFlagBits::eVertex;
        case GLSLStage::TessControl:
            return vk::ShaderStageFlagBits::eTessellationControl;
        case GLSLStage::TessEvaluation:
            return vk::ShaderStageFlagBits::eTessellationEvaluation;
        case GLSLStage::Geometry:
            return vk::ShaderStageFlagBits::eGeometry;
        case GLSLStage::Fragment:
            return vk::ShaderStageFlagBits::eFragment;
        case GLSLStage::Compute:
            return vk::ShaderStageFlagBits::eCompute;
    }
    return vk::ShaderStageFlagBits::eVertex;
}

std::vector<uint32_t> loadGLSL(const std::string& file, const vk::ShaderStageFlagBits shader_type,
                               const std::string& injection, std::vector<std::string>* includedFiles)
{
    return GLSL::loadGLSL(file, toStage(shader_type), injection, includedFiles);
}

std::vector<uint32_t> loadSPIRV(const std::string& file)
{
    auto file2 = SearchPathes::shader(file);
    if (file2.empty())
    {
        std::cout << "Could not find " << file << std::endl;
        return {};
    }
    auto data = Saiga::File::loadFileBinary(file2);
    if (data.size() % 4 != 0)
    {
        std::cout << "Invalid SPIR-V file (size not a multiple of 4) " << file << std::endl;
        return {};
    }
    std::vector<uint32_t> spirv(data.size() / 4);
    memcpy(spirv.data(), data.data(), data.size());
    return spirv;
}

bool addInjectionAfterVersion(std::string& shaderString, const std::string& injection)
{
    return GLSL::addInjectionAfterVersion(shaderString, injection);
}

std::vector<uint32_t> createFromString(const std::string& shaderString, const vk::ShaderStageFlagBits shader_type)
{
    return GLSL::createFromString(shaderString, toStage(shader_type));
}

std::string singleFileStageName(vk::ShaderStageFlagBits stage)
{
    return GLSL::singleFileStageName(toStage(stage));
}

bool singleFileStages(const std::string& source, std::vector<vk::ShaderStageFlagBits>& stages)
{
    std::vector<GLSLStage> glslStages;
    bool ok = GLSL::singleFileStages(source, glslStages);
    stages.clear();
    for (auto stage : glslStages) stages.push_back(toVulkan(stage));
    return ok;
}

std::vector<uint32_t> loadGLSLStage(const std::string& file, vk::ShaderStageFlagBits stage,
                                    const std::string& injection, std::vector<std::string>* includedFiles)
{
    return GLSL::loadGLSLStage(file, toStage(stage), injection, includedFiles);
}

std::vector<uint32_t> compileGLSLStage(const std::string& source, vk::ShaderStageFlagBits stage,
                                       const std::string& name)
{
    return GLSL::compileGLSLStage(source, toStage(stage), name);
}

GLSLCrossCompileResult crossCompileGLSL(const std::string& source, const std::string& name)
{
    return GLSL::crossCompileGLSL(source, name);
}

GLSLCrossCompileResult crossCompileGLSLFile(const std::string& file)
{
    return GLSL::crossCompileGLSLFile(file);
}

void init()
{
    GLSL::init();
}

void quit()
{
    GLSL::quit();
}

}  // namespace GLSLANG
}  // namespace Vulkan
}  // namespace Saiga
