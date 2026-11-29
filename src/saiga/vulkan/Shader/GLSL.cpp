/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "GLSL.h"

#include "saiga/core/rendering/ShaderParser.h"
#include "saiga/core/util/file.h"
#include "saiga/core/util/fileChecker.h"
#include "saiga/core/util/tostring.h"

// From submodules/glslang. Not <glslang/SPIRV/...>, the layout of an installed glslang: that would pick up the headers
// of a system-wide glslang, which do not match the library saiga links.
#include "SPIRV/GlslangToSpv.h"
#include "glslang/Include/Types.h"
#include "glslang/Public/ShaderLang.h"

#include <algorithm>
#include <cstring>
#include <deque>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <tuple>

namespace Saiga
{
namespace Vulkan
{
namespace GLSLANG
{
// The resource limits of the compiled shaders. Filled once, see GetResources() below.
static const TBuiltInResource& GetResources();


static EShLanguage FindLanguage(const vk::ShaderStageFlagBits shader_type)
{
    switch (shader_type)
    {
        case vk::ShaderStageFlagBits::eVertex:
            return EShLangVertex;

        case vk::ShaderStageFlagBits::eTessellationControl:
            return EShLangTessControl;

        case vk::ShaderStageFlagBits::eTessellationEvaluation:
            return EShLangTessEvaluation;

        case vk::ShaderStageFlagBits::eGeometry:
            return EShLangGeometry;

        case vk::ShaderStageFlagBits::eFragment:
            return EShLangFragment;

        case vk::ShaderStageFlagBits::eCompute:
            return EShLangCompute;

        default:
            SAIGA_ASSERT(0);
            return EShLangVertex;
    }
}


// The target of the compiled shaders: Vulkan 1.3, SPIR-V 1.6 (docs/engine_design.md §10.2). With SPIR-V 1.6 glslang
// compiles discard to OpDemoteToHelperInvocation (shaderDemoteToHelperInvocation, enabled in VulkanBase).
static void SetTarget(glslang::TShader& shader, EShLanguage stage)
{
    shader.setEnvInput(glslang::EShSourceGlsl, stage, glslang::EShClientVulkan, 100);
    shader.setEnvClient(glslang::EShClientVulkan, glslang::EShTargetVulkan_1_3);
    shader.setEnvTarget(glslang::EShTargetSpv, glslang::EShTargetSpv_1_6);
}

// Links the (single stage) program, which runs glslang's link-time checks, e.g. a missing main, and generates SPIR-V.
// Returns an empty vector on failure.
static std::vector<uint32_t> LinkToSpirv(glslang::TShader& shader, EShLanguage stage, EShMessages messages)
{
    glslang::TProgram program;
    program.addShader(&shader);
    if (!program.link(messages))
    {
        std::cout << program.getInfoLog() << std::endl;
        std::cout << program.getInfoDebugLog() << std::endl;
        return {};
    }

    std::vector<uint32_t> spirv;
    spv::SpvBuildLogger logger;
    glslang::GlslangToSpv(*program.getIntermediate(stage), spirv, &logger);
    auto messages_str = logger.getAllMessages();
    if (!messages_str.empty()) std::cout << messages_str << std::endl;
    return spirv;
}

struct MyIncluder : public glslang::TShader::Includer
{
    // A deque never moves its elements, so the pointers handed to glslang stay valid when more includes are loaded.
    // (A vector would move the strings, which invalidates the data of short strings stored inline.)
    std::deque<std::string> data;
    std::string baseFile;
    std::vector<IncludeResult*> results;
    // All included files (for the hot reload of a shader when one of its includes changes)
    std::vector<std::string> includedFiles;
    // Every include request (base file, requested name) with the file it resolved to and its content: the input of the
    // compile besides the main file, compared by the SPIR-V cache (see SpirvCache below)
    struct Request
    {
        std::string base, header, resolved, content;
    };
    std::vector<Request> requests;

    virtual ~MyIncluder()
    {
        for (auto r : results) delete r;
    }

    virtual IncludeResult* includeSystem(const char* headerName, const char* includerName,
                                         size_t inclusionDepth) override
    {
        // be save from std::endless loops
        if (inclusionDepth > 100)
        {
            return nullptr;
        }
        std::string base = std::string(includerName).size() > 0 ? std::string(includerName) : baseFile;
        //        std::cout << "include request '" << headerName << "' '" << includerName << "' " << inclusionDepth <<
        //        std::endl; std::cout << "base " << base << std::endl;

        auto includeFileName = SearchPathes::shader.getRelative(base, headerName).string();
        requests.push_back({base, headerName, includeFileName, {}});

        if (includeFileName.empty())
        {
            return nullptr;
        }

        includedFiles.push_back(includeFileName);
        data.push_back(File::loadFileString(includeFileName));
        requests.back().content = data.back();

        IncludeResult* result = new IncludeResult(includeFileName, data.back().data(), data.back().size(), nullptr);
        results.push_back(result);

        return result;
    }

    virtual IncludeResult* includeLocal(const char* headerName, const char* includerName,
                                        size_t inclusionDepth) override
    {
        return includeSystem(headerName, includerName, inclusionDepth);
    }

    virtual void releaseInclude(IncludeResult*) override {}
};

// The SPIR-V of every successful compile in this process. A compile is a pure function of the main file's content, the
// stage, the injection and the included files (each include request resolves to a file through the search paths), so
// a cached result is returned only if the main file and every include request still resolve to the same files with
// the same content; otherwise the shader is compiled again (a hot reload of a changed shader or include). Failed
// compiles are not cached (they print their errors every time). This avoids recompiling the same shaders for every
// device of the process: an app creates its pipelines once, but tests create a device and its renderer per test.
struct SpirvCache
{
    // The SPIR-V of the stages of single-file shaders by (stage source with all includes, stage)
    std::map<std::pair<std::string, int>, std::vector<uint32_t>> singleFile;
    struct Entry
    {
        std::string source;
        std::vector<MyIncluder::Request> requests;
        std::vector<std::string> includedFiles;
        std::vector<uint32_t> spirv;
    };
    std::mutex mutex;
    std::map<std::tuple<std::string, int, std::string>, Entry> files;  // (file, stage, injection)
    std::map<std::pair<std::string, int>, std::vector<uint32_t>> strings;
};
static SpirvCache& spirvCache()
{
    static SpirvCache cache;
    return cache;
}

// Whether the include requests of a cached compile still resolve to the same files with the same content
static bool includesUnchanged(const std::vector<MyIncluder::Request>& requests)
{
    for (const auto& r : requests)
    {
        if (SearchPathes::shader.getRelative(r.base, r.header).string() != r.resolved) return false;
        if (!r.resolved.empty() && File::loadFileString(r.resolved) != r.content) return false;
    }
    return true;
}

std::vector<uint32_t> createFromString(const std::string& shaderString, const vk::ShaderStageFlagBits shader_type)
{
    init();
    auto& cache    = spirvCache();
    const auto key = std::make_pair(shaderString, int(shader_type));
    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        auto it = cache.strings.find(key);
        if (it != cache.strings.end()) return it->second;
    }
    glslang::TShader shader(FindLanguage(shader_type));
    SetTarget(shader, FindLanguage(shader_type));

    const char* shaderStrings[1] = {shaderString.c_str()};
    shader.setStrings(shaderStrings, 1);


    // Enable SPIR-V and Vulkan rules when parsing GLSL
    EShMessages messages = (EShMessages)(EShMsgSpvRules | EShMsgVulkanRules);

    if (!shader.parse(&GetResources(), 100, false, messages))
    {
        std::cout << shader.getInfoLog() << std::endl;
        std::cout << shader.getInfoDebugLog() << std::endl;
        return {};  // something didn't work
    }

    auto spirv = LinkToSpirv(shader, FindLanguage(shader_type), messages);
    if (!spirv.empty())
    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        cache.strings[key] = spirv;
    }
    return spirv;
}

std::vector<uint32_t> loadGLSL(const std::string& _file, const vk::ShaderStageFlagBits shader_type,
                               const std::string& injection, std::vector<std::string>* includedFiles)
{
    if (includedFiles) includedFiles->clear();
    auto file = SearchPathes::shader(_file).string();

    // Not an assert: during a hot reload the file may be missing temporarily (e.g. an editor saving by rename).
    if (file.empty())
    {
        std::cout << "Could not find " << _file << std::endl;
        return {};
    }

    auto shaderString = Saiga::File::loadFileString(file);
    if (shaderString.empty())
    {
        std::cout << "Could not load " << file << std::endl;
        return {};
    }

    init();
    auto& cache    = spirvCache();
    const auto key = std::make_tuple(file, int(shader_type), injection);
    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        auto it = cache.files.find(key);
        if (it != cache.files.end() && it->second.source == shaderString && includesUnchanged(it->second.requests))
        {
            if (includedFiles) *includedFiles = it->second.includedFiles;
            return it->second.spirv;
        }
    }
    const std::string source = shaderString;

    glslang::TShader shader(FindLanguage(shader_type));
    SetTarget(shader, FindLanguage(shader_type));

    MyIncluder includer;
    includer.baseFile = file;

    // Enable SPIR-V and Vulkan rules when parsing GLSL
    EShMessages messages = (EShMessages)(EShMsgSpvRules | EShMsgVulkanRules);

    if (!injection.empty() && !addInjectionAfterVersion(shaderString, injection))
    {
        std::cout << "Error in " << _file << ": no #version line for the injection" << std::endl;
        return {};
    }


    const char* shaderStrings[1] = {shaderString.c_str()};
    shader.setStrings(shaderStrings, 1);

    bool parsed = shader.parse(&GetResources(), 100, false, messages, includer);
    if (includedFiles) *includedFiles = includer.includedFiles;
    if (!parsed)
    {
        std::cout << "Error in " << _file << std::endl;
        std::cout << shader.getInfoLog() << std::endl;
        std::cout << shader.getInfoDebugLog() << std::endl;
        return {};  // something didn't work
    }

    auto spirv = LinkToSpirv(shader, FindLanguage(shader_type), messages);
    if (spirv.empty())
    {
        std::cout << "Error in " << _file << std::endl;
        return spirv;
    }
    std::lock_guard<std::mutex> lock(cache.mutex);
    cache.files[key] = {source, includer.requests, includer.includedFiles, spirv};
    return spirv;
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

bool addInjectionAfterVersion(std::string& shaderString, const std::string& injections)
{
    // search for version line
    size_t pos = shaderString.find("#version");
    if (pos == std::string::npos) return false;
    // go to the end of the line
    pos = shaderString.find('\n', pos);
    if (pos == std::string::npos) return false;
    shaderString.insert(pos, "\n" + injections);
    return true;
}


static void init_resources(TBuiltInResource& Resources)
{
    Resources.maxLights                                   = 32;
    Resources.maxClipPlanes                               = 6;
    Resources.maxTextureUnits                             = 32;
    Resources.maxTextureCoords                            = 32;
    Resources.maxVertexAttribs                            = 64;
    Resources.maxVertexUniformComponents                  = 4096;
    Resources.maxVaryingFloats                            = 64;
    Resources.maxVertexTextureImageUnits                  = 32;
    Resources.maxCombinedTextureImageUnits                = 80;
    Resources.maxTextureImageUnits                        = 32;
    Resources.maxFragmentUniformComponents                = 4096;
    Resources.maxDrawBuffers                              = 32;
    Resources.maxVertexUniformVectors                     = 128;
    Resources.maxVaryingVectors                           = 8;
    Resources.maxFragmentUniformVectors                   = 16;
    Resources.maxVertexOutputVectors                      = 16;
    Resources.maxFragmentInputVectors                     = 15;
    Resources.minProgramTexelOffset                       = -8;
    Resources.maxProgramTexelOffset                       = 7;
    Resources.maxClipDistances                            = 8;
    Resources.maxComputeWorkGroupCountX                   = 65535;
    Resources.maxComputeWorkGroupCountY                   = 65535;
    Resources.maxComputeWorkGroupCountZ                   = 65535;
    Resources.maxComputeWorkGroupSizeX                    = 1024;
    Resources.maxComputeWorkGroupSizeY                    = 1024;
    Resources.maxComputeWorkGroupSizeZ                    = 64;
    Resources.maxComputeUniformComponents                 = 1024;
    Resources.maxComputeTextureImageUnits                 = 16;
    Resources.maxComputeImageUniforms                     = 8;
    Resources.maxComputeAtomicCounters                    = 8;
    Resources.maxComputeAtomicCounterBuffers              = 1;
    Resources.maxVaryingComponents                        = 60;
    Resources.maxVertexOutputComponents                   = 64;
    Resources.maxGeometryInputComponents                  = 64;
    Resources.maxGeometryOutputComponents                 = 128;
    Resources.maxFragmentInputComponents                  = 128;
    Resources.maxImageUnits                               = 8;
    Resources.maxCombinedImageUnitsAndFragmentOutputs     = 8;
    Resources.maxCombinedShaderOutputResources            = 8;
    Resources.maxImageSamples                             = 0;
    Resources.maxVertexImageUniforms                      = 0;
    Resources.maxTessControlImageUniforms                 = 0;
    Resources.maxTessEvaluationImageUniforms              = 0;
    Resources.maxGeometryImageUniforms                    = 0;
    Resources.maxFragmentImageUniforms                    = 8;
    Resources.maxCombinedImageUniforms                    = 8;
    Resources.maxGeometryTextureImageUnits                = 16;
    Resources.maxGeometryOutputVertices                   = 256;
    Resources.maxGeometryTotalOutputComponents            = 1024;
    Resources.maxGeometryUniformComponents                = 1024;
    Resources.maxGeometryVaryingComponents                = 64;
    Resources.maxTessControlInputComponents               = 128;
    Resources.maxTessControlOutputComponents              = 128;
    Resources.maxTessControlTextureImageUnits             = 16;
    Resources.maxTessControlUniformComponents             = 1024;
    Resources.maxTessControlTotalOutputComponents         = 4096;
    Resources.maxTessEvaluationInputComponents            = 128;
    Resources.maxTessEvaluationOutputComponents           = 128;
    Resources.maxTessEvaluationTextureImageUnits          = 16;
    Resources.maxTessEvaluationUniformComponents          = 1024;
    Resources.maxTessPatchComponents                      = 120;
    Resources.maxPatchVertices                            = 32;
    Resources.maxTessGenLevel                             = 64;
    Resources.maxViewports                                = 16;
    Resources.maxVertexAtomicCounters                     = 0;
    Resources.maxTessControlAtomicCounters                = 0;
    Resources.maxTessEvaluationAtomicCounters             = 0;
    Resources.maxGeometryAtomicCounters                   = 0;
    Resources.maxFragmentAtomicCounters                   = 8;
    Resources.maxCombinedAtomicCounters                   = 8;
    Resources.maxAtomicCounterBindings                    = 1;
    Resources.maxVertexAtomicCounterBuffers               = 0;
    Resources.maxTessControlAtomicCounterBuffers          = 0;
    Resources.maxTessEvaluationAtomicCounterBuffers       = 0;
    Resources.maxGeometryAtomicCounterBuffers             = 0;
    Resources.maxFragmentAtomicCounterBuffers             = 1;
    Resources.maxCombinedAtomicCounterBuffers             = 1;
    Resources.maxAtomicCounterBufferSize                  = 16384;
    Resources.maxTransformFeedbackBuffers                 = 4;
    Resources.maxTransformFeedbackInterleavedComponents   = 64;
    Resources.maxCullDistances                            = 8;
    Resources.maxCombinedClipAndCullDistances             = 8;
    Resources.maxSamples                                  = 4;
    Resources.limits.nonInductiveForLoops                 = 1;
    Resources.limits.whileLoops                           = 1;
    Resources.limits.doWhileLoops                         = 1;
    Resources.limits.generalUniformIndexing               = 1;
    Resources.limits.generalAttributeMatrixVectorIndexing = 1;
    Resources.limits.generalVaryingIndexing               = 1;
    Resources.limits.generalSamplerIndexing               = 1;
    Resources.limits.generalVariableIndexing              = 1;
    Resources.limits.generalConstantMatrixVectorIndexing  = 1;

    // The values of glslang's GetDefaultResources(). They are 0 otherwise, which makes e.g. mesh shaders or dual source
    // blending fail to compile.
    Resources.maxMeshOutputVerticesNV     = 256;
    Resources.maxMeshOutputPrimitivesNV   = 512;
    Resources.maxMeshWorkGroupSizeX_NV    = 32;
    Resources.maxMeshWorkGroupSizeY_NV    = 1;
    Resources.maxMeshWorkGroupSizeZ_NV    = 1;
    Resources.maxTaskWorkGroupSizeX_NV    = 32;
    Resources.maxTaskWorkGroupSizeY_NV    = 1;
    Resources.maxTaskWorkGroupSizeZ_NV    = 1;
    Resources.maxMeshViewCountNV          = 4;
    Resources.maxMeshOutputVerticesEXT    = 256;
    Resources.maxMeshOutputPrimitivesEXT  = 256;
    Resources.maxMeshWorkGroupSizeX_EXT   = 128;
    Resources.maxMeshWorkGroupSizeY_EXT   = 128;
    Resources.maxMeshWorkGroupSizeZ_EXT   = 128;
    Resources.maxTaskWorkGroupSizeX_EXT   = 128;
    Resources.maxTaskWorkGroupSizeY_EXT   = 128;
    Resources.maxTaskWorkGroupSizeZ_EXT   = 128;
    Resources.maxMeshViewCountEXT         = 4;
    Resources.maxDualSourceDrawBuffersEXT = 1;
}

static const TBuiltInResource& GetResources()
{
    // Value-initialized: fields unknown to this code stay 0.
    static const TBuiltInResource resources = []()
    {
        TBuiltInResource r = {};
        init_resources(r);
        return r;
    }();
    return resources;
}

// ---------------------------------------------------------------------------------------------------------------------
// The single-file format

static const std::pair<const char*, vk::ShaderStageFlagBits> singleFileStageNames[] = {
    {"GL_COMPUTE_SHADER", vk::ShaderStageFlagBits::eCompute},
    {"GL_VERTEX_SHADER", vk::ShaderStageFlagBits::eVertex},
    {"GL_TESS_CONTROL_SHADER", vk::ShaderStageFlagBits::eTessellationControl},
    {"GL_TESS_EVALUATION_SHADER", vk::ShaderStageFlagBits::eTessellationEvaluation},
    {"GL_GEOMETRY_SHADER", vk::ShaderStageFlagBits::eGeometry},
    {"GL_FRAGMENT_SHADER", vk::ShaderStageFlagBits::eFragment},
};

std::string singleFileStageName(vk::ShaderStageFlagBits stage)
{
    for (auto& [name, s] : singleFileStageNames)
    {
        if (s == stage) return name;
    }
    return {};
}

static std::optional<vk::ShaderStageFlagBits> singleFileStage(std::string marker)
{
    while (!marker.empty() && (marker.back() == ' ' || marker.back() == '\t')) marker.pop_back();
    for (auto& [name, s] : singleFileStageNames)
    {
        if (marker == name) return s;
    }
    return std::nullopt;
}

static ShaderCode parseSingleFile(const std::string& source)
{
    ShaderCode code;
    code.valid = true;
    std::stringstream stream(source);
    std::string line;
    while (std::getline(stream, line))
    {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        code.code.push_back(line);
    }
    code.DetectParts();
    return code;
}

// As the OpenGL module: the part before the first marker and empty parts are skipped.
static bool stagesOf(const ShaderCode& code, std::vector<vk::ShaderStageFlagBits>& stages, std::string* error)
{
    stages.clear();
    for (auto& part : code.parts)
    {
        if (part.type.empty() || part.end == part.start) continue;
        auto stage = singleFileStage(part.type);
        if (!stage)
        {
            if (error) *error = "unknown shader stage ##" + part.type;
            return false;
        }
        stages.push_back(*stage);
    }
    return true;
}

bool singleFileStages(const std::string& source, std::vector<vk::ShaderStageFlagBits>& stages)
{
    std::string error;
    bool ok = stagesOf(parseSingleFile(source), stages, &error);
    if (!ok) std::cout << error << std::endl;
    return ok;
}

// The source of the stage and the line of the source where it starts (1-based); empty if the code has no such stage.
static std::pair<std::string, int> stageSource(const ShaderCode& code, vk::ShaderStageFlagBits stage)
{
    for (auto& part : code.parts)
    {
        if (part.type.empty() || part.end == part.start || singleFileStage(part.type) != stage) continue;
        std::string source;
        for (int i = part.start; i < part.end; ++i) source += code.code[i] + "\n";
        return {source, part.start + 1};
    }
    return {};
}

enum class GLSLTarget
{
    OpenGL,
    Vulkan
};

// One stage compiled into its own program. The program refers to the shader, so it is destroyed first.
struct StageCompile
{
    std::unique_ptr<glslang::TShader> shader;
    std::unique_ptr<glslang::TProgram> program;
    std::string log;
};

static std::string targetName(GLSLTarget target)
{
    return target == GLSLTarget::Vulkan ? "Vulkan" : "OpenGL";
}

// Compiles and links one stage. firstLine is the line of the source where the stage starts, for the error messages.
static bool compileStage(std::string source, int firstLine, vk::ShaderStageFlagBits stage, GLSLTarget target,
                         const std::string& name, const std::string& injection, StageCompile& out)
{
    init();
    const std::string where = name + " (" + singleFileStageName(stage) + ", " + targetName(target) + ")";

    // After the #version line: the line directives with file names (Saiga::LoadFileAndResolveIncludes writes them),
    // the injection, and a line directive that keeps the numbers of the following lines those of the source.
    size_t version = source.find("#version");
    if (version == std::string::npos)
    {
        out.log = where + ": no #version line\n";
        return false;
    }
    const int versionLine = firstLine + int(std::count(source.begin(), source.begin() + version, '\n'));
    std::string after     = "#extension GL_GOOGLE_cpp_style_line_directive : require";
    if (!injection.empty()) after += "\n" + injection;
    after += "\n#line " + std::to_string(versionLine + 1);
    addInjectionAfterVersion(source, after);

    EShLanguage language = FindLanguage(stage);
    out.shader           = std::make_unique<glslang::TShader>(language);
    EShMessages messages = EShMsgDefault;
    if (target == GLSLTarget::Vulkan)
    {
        SetTarget(*out.shader, language);
        out.shader->setShiftBinding(glslang::EResSampler, vulkanBindingBase(GLSLResource::Texture));
        out.shader->setShiftBinding(glslang::EResTexture, vulkanBindingBase(GLSLResource::Texture));
        out.shader->setShiftBinding(glslang::EResCombinedSampler, vulkanBindingBase(GLSLResource::Texture));
        out.shader->setShiftBinding(glslang::EResImage, vulkanBindingBase(GLSLResource::Image));
        out.shader->setShiftBinding(glslang::EResUbo, vulkanBindingBase(GLSLResource::UniformBlock));
        out.shader->setShiftBinding(glslang::EResSsbo, vulkanBindingBase(GLSLResource::StorageBlock));
        messages = (EShMessages)(EShMsgSpvRules | EShMsgVulkanRules);
    }
    else
    {
        // GLSL as an OpenGL driver reads it (not SPIR-V for OpenGL)
        out.shader->setEnvInput(glslang::EShSourceGlsl, language, glslang::EShClientNone, 0);
    }

    const char* strings[1] = {source.c_str()};
    const char* names[1]   = {name.c_str()};
    out.shader->setStringsWithLengthsAndNames(strings, nullptr, names, 1);
    if (!out.shader->parse(&GetResources(), 100, false, messages))
    {
        out.log = where + ":\n" + out.shader->getInfoLog() + out.shader->getInfoDebugLog();
        return false;
    }

    out.program = std::make_unique<glslang::TProgram>();
    out.program->addShader(out.shader.get());
    // mapIO moves the bindings (setShiftBinding)
    if (!out.program->link(messages) || !out.program->mapIO())
    {
        out.log = where + ":\n" + out.program->getInfoLog() + out.program->getInfoDebugLog();
        return false;
    }
    return true;
}

static std::vector<uint32_t> compileSingleFileStage(const ShaderCode& code, vk::ShaderStageFlagBits stage,
                                                    const std::string& injection, const std::string& name)
{
    auto [source, firstLine] = stageSource(code, stage);
    if (source.empty())
    {
        std::cout << name << " has no stage ##" << singleFileStageName(stage) << std::endl;
        return {};
    }

    auto& cache    = spirvCache();
    const auto key = std::make_pair(injection + "\n" + std::to_string(firstLine) + "\n" + source, int(stage));
    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        auto it = cache.singleFile.find(key);
        if (it != cache.singleFile.end()) return it->second;
    }

    StageCompile compiled;
    if (!compileStage(source, firstLine, stage, GLSLTarget::Vulkan, name, injection, compiled))
    {
        std::cout << compiled.log << std::endl;
        return {};
    }
    std::vector<uint32_t> spirv;
    spv::SpvBuildLogger logger;
    glslang::GlslangToSpv(*compiled.program->getIntermediate(FindLanguage(stage)), spirv, &logger);
    auto messages = logger.getAllMessages();
    if (!messages.empty()) std::cout << messages << std::endl;
    if (spirv.empty()) return {};

    std::lock_guard<std::mutex> lock(cache.mutex);
    cache.singleFile[key] = spirv;
    return spirv;
}

std::vector<uint32_t> loadGLSLStage(const std::string& _file, vk::ShaderStageFlagBits stage,
                                    const std::string& injection, std::vector<std::string>* includedFiles)
{
    if (includedFiles) includedFiles->clear();
    auto file = SearchPathes::shader(_file);
    if (file.empty())
    {
        std::cout << "Could not find " << _file << std::endl;
        return {};
    }
    ShaderCode code = LoadFileAndResolveIncludes(file, true, false);
    // Also if an include is missing: a hot reload watches it and tries again when it appears.
    if (includedFiles)
    {
        for (size_t i = 1; i < code.dependent_files.size(); ++i)
        {
            includedFiles->push_back(code.dependent_files[i].string());
        }
    }
    if (!code.valid)
    {
        std::cout << "Could not load " << file.string() << std::endl;
        return {};
    }
    return compileSingleFileStage(code, stage, injection, file.string());
}

std::vector<uint32_t> compileGLSLStage(const std::string& source, vk::ShaderStageFlagBits stage,
                                       const std::string& name)
{
    return compileSingleFileStage(parseSingleFile(source), stage, {}, name);
}

// The base name of an input or output: an array of the inputs of a geometry or tessellation stage has the name of the
// output of the previous stage.
static std::string ioName(const glslang::TObjectReflection& object)
{
    return object.name.substr(0, object.name.find('['));
}

// The position of the stage in a graphics pipeline
static int pipelineOrder(vk::ShaderStageFlagBits stage)
{
    switch (stage)
    {
        case vk::ShaderStageFlagBits::eVertex:
            return 0;
        case vk::ShaderStageFlagBits::eTessellationControl:
            return 1;
        case vk::ShaderStageFlagBits::eTessellationEvaluation:
            return 2;
        case vk::ShaderStageFlagBits::eGeometry:
            return 3;
        case vk::ShaderStageFlagBits::eFragment:
            return 4;
        default:
            return 5;
    }
}

// The array sizes of an input or output, without the outer array of the per-vertex inputs of a geometry or
// tessellation stage and the per-vertex outputs of a tessellation control stage.
static std::vector<int> arraySizes(const glslang::TObjectReflection& object, bool perVertex)
{
    std::vector<int> sizes;
    auto* arrays = object.getType()->getArraySizes();
    if (arrays)
    {
        for (int i = 0; i < arrays->getNumDims(); ++i) sizes.push_back(arrays->getDimSize(i));
    }
    if (perVertex && !object.getType()->getQualifier().patch && !sizes.empty()) sizes.erase(sizes.begin());
    return sizes;
}

static bool perVertexInputs(vk::ShaderStageFlagBits stage)
{
    return stage == vk::ShaderStageFlagBits::eTessellationControl ||
           stage == vk::ShaderStageFlagBits::eTessellationEvaluation || stage == vk::ShaderStageFlagBits::eGeometry;
}

// The inputs of stage to the outputs of previous, in the Vulkan compiles.
static void checkInterface(const StageCompile& previous, vk::ShaderStageFlagBits previousStage,
                           const StageCompile& current, vk::ShaderStageFlagBits stage, const std::string& name,
                           std::string& log)
{
    std::map<std::string, const glslang::TObjectReflection*> outputs;
    for (int i = 0; i < previous.program->getNumPipeOutputs(); ++i)
    {
        auto& output            = previous.program->getPipeOutput(i);
        outputs[ioName(output)] = &output;
    }
    for (int i = 0; i < current.program->getNumPipeInputs(); ++i)
    {
        auto& input             = current.program->getPipeInput(i);
        const std::string iname = ioName(input);
        if (iname.rfind("gl_", 0) == 0) continue;
        const std::string where = name + " (" + singleFileStageName(stage) + "): input " + iname;
        auto it                 = outputs.find(iname);
        if (it == outputs.end())
        {
            log += where + " has no output of the same name in " + singleFileStageName(previousStage) +
                   " (OpenGL matches them by name)\n";
            continue;
        }
        // The type of an element: the inputs of a geometry or tessellation stage are arrays of the outputs.
        if (input.glDefineType != it->second->glDefineType ||
            arraySizes(input, perVertexInputs(stage)) !=
                arraySizes(*it->second, previousStage == vk::ShaderStageFlagBits::eTessellationControl))
        {
            log += where + " has another type than the output of " + singleFileStageName(previousStage) + "\n";
            continue;
        }
        const auto& inQualifier  = input.getType()->getQualifier();
        const auto& outQualifier = it->second->getType()->getQualifier();
        if (inQualifier.layoutLocation != outQualifier.layoutLocation)
        {
            log += where + " is at location " + std::to_string(inQualifier.layoutLocation) + ", the output of " +
                   singleFileStageName(previousStage) + " at " + std::to_string(outQualifier.layoutLocation) +
                   " (Vulkan matches them by location)\n";
        }
    }
}

// The offsets of the members of all uniform and storage blocks by their names
static std::map<std::string, int> blockOffsets(glslang::TProgram& program)
{
    std::map<std::string, int> offsets;
    for (int i = 0; i < program.getNumUniformVariables(); ++i)
    {
        auto& variable = program.getUniform(i);
        if (variable.index >= 0)
            offsets[program.getUniformBlock(variable.index).name + "." + variable.name] = variable.offset;
    }
    for (int i = 0; i < program.getNumBufferVariables(); ++i)
    {
        auto& variable = program.getBufferVariable(i);
        if (variable.index >= 0)
            offsets[program.getBufferBlock(variable.index).name + "." + variable.name] = variable.offset;
    }
    return offsets;
}

static GLSLCrossCompileResult crossCompile(const ShaderCode& code, const std::string& name)
{
    GLSLCrossCompileResult result;
    std::vector<vk::ShaderStageFlagBits> stages;
    std::string error;
    if (!stagesOf(code, stages, &error) || stages.empty())
    {
        result.log = name + ": " + (error.empty() ? "no shader stage" : error) + "\n";
        return result;
    }

    const int reflection = EShReflectionIntermediateIO | EShReflectionAllIOVariables | EShReflectionSeparateBuffers |
                           EShReflectionAllBlockVariables;
    std::vector<StageCompile> openGL(stages.size()), vulkan(stages.size());
    result.openGL = result.vulkan = true;
    for (size_t i = 0; i < stages.size(); ++i)
    {
        auto [source, firstLine] = stageSource(code, stages[i]);
        if (!compileStage(source, firstLine, stages[i], GLSLTarget::OpenGL, name, {}, openGL[i]))
        {
            result.openGL = false;
            result.log += openGL[i].log;
        }
        if (!compileStage(source, firstLine, stages[i], GLSLTarget::Vulkan, name, {}, vulkan[i]))
        {
            result.vulkan = false;
            result.log += vulkan[i].log;
        }
    }
    if (!result.openGL || !result.vulkan) return result;

    std::string consistency;
    for (size_t i = 0; i < stages.size(); ++i)
    {
        openGL[i].program->buildReflection(reflection);
        vulkan[i].program->buildReflection(reflection);
    }
    // The inputs of each stage to the outputs of the previous one in the pipeline, whatever the order in the file
    std::vector<size_t> order(stages.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t a, size_t b) { return pipelineOrder(stages[a]) < pipelineOrder(stages[b]); });
    for (size_t i = 1; i < order.size(); ++i)
    {
        checkInterface(vulkan[order[i - 1]], stages[order[i - 1]], vulkan[order[i]], stages[order[i]], name,
                       consistency);
    }

    for (size_t i = 0; i < stages.size(); ++i)
    {
        auto glOffsets = blockOffsets(*openGL[i].program);
        for (auto& [member, offset] : blockOffsets(*vulkan[i].program))
        {
            auto it = glOffsets.find(member);
            if (it != glOffsets.end() && it->second != offset)
            {
                consistency += name + " (" + singleFileStageName(stages[i]) + "): " + member + " is at offset " +
                               std::to_string(it->second) + " in OpenGL and " + std::to_string(offset) + " in Vulkan\n";
            }
        }
    }
    result.consistent = consistency.empty();
    result.log += consistency;
    return result;
}

GLSLCrossCompileResult crossCompileGLSL(const std::string& source, const std::string& name)
{
    return crossCompile(parseSingleFile(source), name);
}

GLSLCrossCompileResult crossCompileGLSLFile(const std::string& _file)
{
    auto file = SearchPathes::shader(_file);
    if (file.empty())
    {
        GLSLCrossCompileResult result;
        result.log = "Could not find " + _file + "\n";
        return result;
    }
    ShaderCode code = LoadFileAndResolveIncludes(file, true, false);
    if (!code.valid)
    {
        GLSLCrossCompileResult result;
        result.log = "Could not load " + file.string() + " or one of its includes\n";
        return result;
    }
    return crossCompile(code, file.string());
}

void init()
{
    // Once per process: FinalizeProcess would free glslang's built-in symbol tables, which every following
    // InitializeProcess builds again (expensive, e.g. for each test that creates a device). They are freed at exit.
    static std::once_flag once;
    std::call_once(once, []() { glslang::InitializeProcess(); });
}

void quit()
{
    // Nothing: glslang stays initialized for the process (see init).
}



}  // namespace GLSLANG
}  // namespace Vulkan
}  // namespace Saiga
