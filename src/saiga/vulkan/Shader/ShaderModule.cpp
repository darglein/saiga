/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "ShaderModule.h"

#include "saiga/core/util/file.h"
#include "saiga/core/util/fileChecker.h"

#include "GLSL.h"
#include "ShaderLoaderHelper.h"

#include <algorithm>
#include <iostream>
#include <utility>

#if defined(SAIGA_OPENGL_INCLUDED)
#    error OpenGL was included somewhere.
#endif


namespace Saiga
{
namespace Vulkan
{
ShaderModule::ShaderModule(ShaderModule&& other) noexcept
{
    *this = std::move(other);
}

ShaderModule& ShaderModule::operator=(ShaderModule&& other) noexcept
{
    if (this != &other)
    {
        destroy();
        stage              = other.stage;
        module             = std::exchange(other.module, nullptr);
        code               = std::move(other.code);
        reflected          = std::move(other.reflected);
        reflectionOk       = std::exchange(other.reflectionOk, false);
        reflectionMessage  = std::move(other.reflectionMessage);
        spirvSize          = other.spirvSize;
        spirvHashA         = other.spirvHashA;
        spirvHashB         = other.spirvHashB;
        device             = other.device;
        file               = std::move(other.file);
        injection          = std::move(other.injection);
        isSpirv            = other.isSpirv;
        singleFile         = other.singleFile;
        dependencies       = std::move(other.dependencies);
        lastWrites         = std::move(other.lastWrites);
        lastCheck          = other.lastCheck;
        autoReloadInterval = other.autoReloadInterval;
    }
    return *this;
}

void ShaderModule::createModule(vk::Device _device, vk::ShaderStageFlagBits _stage, const void* data, size_t size)
{
    SAIGA_ASSERT(size % 4 == 0);
    destroy();
    stage  = _stage;
    device = _device;
    if (size == 0)
    {
        // Compilation failed: leave the module invalid (see valid()) instead of creating an empty one.
        return;
    }
    reflectionOk = reflectSPIRV(static_cast<const uint32_t*>(data), size / 4, reflected, &reflectionMessage);
    if (reflectionOk) reflectionMessage.clear();

    // The module itself is created on first use (handle())
    code.assign(static_cast<const uint32_t*>(data), static_cast<const uint32_t*>(data) + size / 4);
    // FNV-1a 64 and a multiply-xorshift hash over the words
    const uint32_t* words = static_cast<const uint32_t*>(data);
    uint64_t a = 14695981039346656037ull, b = 0x9E3779B97F4A7C15ull ^ uint64_t(size);
    for (size_t i = 0; i < size / 4; ++i)
    {
        for (int k = 0; k < 4; ++k) a = (a ^ ((words[i] >> (8 * k)) & 0xFFu)) * 1099511628211ull;
        b = (b ^ words[i]) * 0xBF58476D1CE4E5B9ull;
        b ^= b >> 31;
    }
    spirvSize  = size;
    spirvHashA = a;
    spirvHashB = b;
}

void ShaderModule::createSPIRV(vk::Device device, vk::ShaderStageFlagBits _stage, const void* data, size_t size)
{
    // Not loaded from a file -> no reloading
    file.clear();
    injection.clear();
    dependencies.clear();
    lastWrites.clear();
    isSpirv    = true;
    singleFile = false;
    createModule(device, _stage, data, size);
}

void ShaderModule::createSPIRV(vk::Device device, vk::ShaderStageFlagBits _stage, const std::vector<uint32_t>& data)
{
    createSPIRV(device, _stage, data.data(), data.size() * sizeof(uint32_t));
}

void ShaderModule::createGLSL(vk::Device device, vk::ShaderStageFlagBits _stage, const std::string& data)
{
    auto spirv = GLSLANG::createFromString(data, _stage);
    createSPIRV(device, _stage, spirv);
}

bool ShaderModule::loadSPIRV(vk::Device device, vk::ShaderStageFlagBits _stage, const std::string& file)
{
    auto data = GLSLANG::loadSPIRV(file);
    // SPIR-V files are not reloaded
    createSPIRV(device, _stage, data);
    if (data.empty()) return false;
    std::cout << "Loaded ShaderModule " << file << std::endl;
    return true;
}

bool ShaderModule::loadGLSL(vk::Device _device, vk::ShaderStageFlagBits _stage, const std::string& _file,
                            const std::string& _injection)
{
    return loadFile(_device, _stage, _file, _injection, false);
}

bool ShaderModule::loadGLSLStage(vk::Device _device, vk::ShaderStageFlagBits _stage, const std::string& _file,
                                 const std::string& _injection)
{
    return loadFile(_device, _stage, _file, _injection, true);
}

std::vector<uint32_t> ShaderModule::compileFile(std::vector<std::string>& includes) const
{
    return singleFile ? GLSLANG::loadGLSLStage(file, stage, injection, &includes)
                      : GLSLANG::loadGLSL(file, stage, injection, &includes);
}

bool ShaderModule::loadFile(vk::Device _device, vk::ShaderStageFlagBits _stage, const std::string& _file,
                            const std::string& _injection, bool _singleFile)
{
    destroy();
    device     = _device;
    stage      = _stage;
    isSpirv    = false;
    singleFile = _singleFile;
    injection  = _injection;
    file      = SearchPathes::shader(_file).string();
    if (file.empty())
    {
        std::cout << "Could not find " << _file << std::endl;
        dependencies.clear();
        lastWrites.clear();
        return false;
    }

    // The write times before compiling: a change during the compilation triggers another reload.
    dependencies = {file};
    lastWrites   = getWriteTimes();
    lastCheck    = std::chrono::steady_clock::now();

    std::vector<std::string> includes;
    auto spirv = compileFile(includes);
    dependencies.insert(dependencies.end(), includes.begin(), includes.end());
    lastWrites.resize(1);
    auto includeTimes = getWriteTimes();
    lastWrites.insert(lastWrites.end(), includeTimes.begin() + 1, includeTimes.end());

    if (spirv.empty()) return false;
    createModule(device, _stage, spirv.data(), spirv.size() * sizeof(uint32_t));
    std::cout << "Loaded ShaderModule " << file << std::endl;
    return true;
}

bool ShaderModule::load(vk::Device device, const std::string& file, const std::string& injection)
{
    auto ending = ShaderLoadHelper::getEnding(file);
    SAIGA_ASSERT(std::get<0>(ending) != ShaderLoadHelper::ShaderEnding::UNKN, file);

    if (std::get<0>(ending) == ShaderLoadHelper::ShaderEnding::SPIR)
    {
        ending = ShaderLoadHelper::getEnding(ShaderLoadHelper::stripEnding(file));
        SAIGA_ASSERT(std::get<0>(ending) != ShaderLoadHelper::ShaderEnding::UNKN, file);
        return loadSPIRV(device, std::get<2>(ending), file);
    }
    else
    {
        return loadGLSL(device, std::get<2>(ending), file, injection);
    }
}

vk::ShaderModule ShaderModule::handle()
{
    if (!module && !code.empty())
    {
        vk::ShaderModuleCreateInfo moduleCreateInfo{};
        moduleCreateInfo.codeSize = code.size() * sizeof(uint32_t);
        moduleCreateInfo.pCode    = code.data();
        CHECK_VK(device.createShaderModule(&moduleCreateInfo, nullptr, &module));
        code.clear();
        code.shrink_to_fit();
    }
    return module;
}

void ShaderModule::destroy()
{
    if (module)
    {
        device.destroyShaderModule(module);
        module = nullptr;
    }
    code.clear();
    spirvSize = spirvHashA = spirvHashB = 0;
    reflected                           = ShaderReflection();
    reflectionOk                        = false;
    reflectionMessage.clear();
}

bool ShaderModule::reload()
{
    if (file.empty() || isSpirv || !device) return false;

    // Compile first and keep the current module if it fails, so a pipeline can still be (re)created from it.
    auto previousDependencies = dependencies;
    dependencies.resize(1);
    // The time of the shader file before compiling: a change during the compilation is detected by the next check.
    auto fileWrite = getWriteTimes().front();
    lastCheck      = std::chrono::steady_clock::now();

    std::vector<std::string> includes;
    auto spirv = compileFile(includes);
    dependencies.insert(dependencies.end(), includes.begin(), includes.end());

    if (spirv.empty())
    {
        // An include that could not be found (e.g. missing while an editor saves it) is not in includes. Keep watching
        // the includes of the previous compilation, so the shader is reloaded when such an include appears again.
        for (size_t i = 1; i < previousDependencies.size(); ++i)
        {
            if (std::find(dependencies.begin(), dependencies.end(), previousDependencies[i]) == dependencies.end())
            {
                dependencies.push_back(previousDependencies[i]);
            }
        }
    }
    lastWrites    = getWriteTimes();
    lastWrites[0] = fileWrite;

    if (spirv.empty())
    {
        std::cout << "Reloading " << file << " failed. Keeping the previous shader module." << std::endl;
        return false;
    }
    createModule(device, stage, spirv.data(), spirv.size() * sizeof(uint32_t));
    std::cout << "Reloaded ShaderModule " << file << std::endl;
    return true;
}

bool ShaderModule::valid()
{
    return module || !code.empty();
}

std::vector<std::filesystem::file_time_type> ShaderModule::getWriteTimes() const
{
    std::vector<std::filesystem::file_time_type> times(dependencies.size());
    for (size_t i = 0; i < dependencies.size(); ++i)
    {
        std::error_code ec;
        auto t = std::filesystem::last_write_time(dependencies[i], ec);
        // A missing file gets the time min(), see autoReload().
        times[i] = ec ? std::filesystem::file_time_type::min() : t;
    }
    return times;
}

bool ShaderModule::autoReload()
{
    if (file.empty() || isSpirv || dependencies.empty()) return false;

    // Called on every bind: only look at the file system every autoReloadInterval (0.5 s).
    auto now = std::chrono::steady_clock::now();
    if (now - lastCheck < autoReloadInterval) return false;
    lastCheck = now;

    auto times = getWriteTimes();
    // The shader file itself is missing (e.g. while an editor saves it): try again later. A missing include is a
    // change (e.g. it was renamed and the #include updated): reload() rebuilds the dependency list, also if the
    // compilation fails, so this does not repeat.
    if (times[0] == std::filesystem::file_time_type::min()) return false;
    if (times == lastWrites) return false;

    std::cout << "File Update detected. Reloading " << file << std::endl;
    return reload();
}

vk::PipelineShaderStageCreateInfo ShaderModule::createPipelineInfo(bool createModule)
{
    vk::PipelineShaderStageCreateInfo info;
    info.pSpecializationInfo = NULL;
    info.stage               = stage;
    info.pName               = "main";
    info.module              = createModule ? handle() : module;
    return info;
}



}  // namespace Vulkan
}  // namespace Saiga
