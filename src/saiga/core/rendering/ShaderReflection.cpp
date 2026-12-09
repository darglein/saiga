/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "ShaderReflection.h"

#include <algorithm>
#include <cstring>
#include <map>

#include <unordered_map>

namespace Saiga
{
// The numbers of the SPIR-V specification (https://registry.khronos.org/SPIR-V/) this file reads.
namespace
{
namespace SpvOp
{
constexpr uint32_t Name               = 5;
constexpr uint32_t MemberName         = 6;
constexpr uint32_t EntryPoint         = 15;
constexpr uint32_t TypeBool           = 20;
constexpr uint32_t TypeInt            = 21;
constexpr uint32_t TypeFloat          = 22;
constexpr uint32_t TypeVector         = 23;
constexpr uint32_t TypeMatrix         = 24;
constexpr uint32_t TypeImage          = 25;
constexpr uint32_t TypeSampler        = 26;
constexpr uint32_t TypeSampledImage   = 27;
constexpr uint32_t TypeArray          = 28;
constexpr uint32_t TypeRuntimeArray   = 29;
constexpr uint32_t TypeStruct         = 30;
constexpr uint32_t TypePointer        = 32;
constexpr uint32_t Constant           = 43;
constexpr uint32_t SpecConstant       = 50;
constexpr uint32_t Variable           = 59;
constexpr uint32_t Decorate           = 71;
constexpr uint32_t MemberDecorate     = 72;
constexpr uint32_t TypeAccelStructKHR = 5341;
}  // namespace SpvOp

namespace SpvDecoration
{
constexpr uint32_t Block         = 2;
constexpr uint32_t BufferBlock   = 3;
constexpr uint32_t RowMajor      = 4;
constexpr uint32_t ArrayStride   = 6;
constexpr uint32_t MatrixStride  = 7;
constexpr uint32_t Binding       = 33;
constexpr uint32_t DescriptorSet = 34;
constexpr uint32_t Offset        = 35;
}  // namespace SpvDecoration

namespace SpvStorage
{
constexpr uint32_t UniformConstant = 0;
constexpr uint32_t Uniform         = 2;
constexpr uint32_t PushConstant    = 9;
constexpr uint32_t StorageBuffer   = 12;
}  // namespace SpvStorage

namespace SpvDim
{
constexpr uint32_t Buffer      = 5;
constexpr uint32_t SubpassData = 6;
}  // namespace SpvDim

constexpr uint32_t SpvMagic = 0x07230203;

struct SpvType
{
    uint32_t op = 0;
    // Int, Float: the width in bits; Int: signedness
    uint32_t width = 0, signedness = 0;
    // Vector: the component type and count; Matrix: the column type and count; Array, RuntimeArray: the element type
    // (and the id of the length constant); Pointer: the pointee and storage class; SampledImage: the image type
    uint32_t elementType = 0, count = 0, lengthId = 0, storage = 0;
    // Image
    uint32_t dim = 0, depth = 0, arrayed = 0, multisampled = 0, sampled = 0, format = 0;
    // Struct
    std::vector<uint32_t> members;
};

struct SpvMemberDecorations
{
    bool hasOffset        = false;
    uint32_t offset       = 0;
    uint32_t matrixStride = 0;
    bool rowMajor         = false;
};

struct SpvModule
{
    std::unordered_map<uint32_t, std::string> names;
    // Per struct and member index; sparse, as the index is checked against the struct only when it is used
    std::unordered_map<uint32_t, std::map<uint32_t, std::string>> memberNames;
    std::unordered_map<uint32_t, SpvType> types;
    std::unordered_map<uint32_t, uint64_t> constants;
    std::unordered_map<uint32_t, std::map<uint32_t, SpvMemberDecorations>> memberDecorations;
    std::unordered_map<uint32_t, uint32_t> bindings, sets, arrayStrides;
    std::unordered_map<uint32_t, bool> block, bufferBlock;
    // The id, pointer type and storage class of each global variable, in the order of the module
    struct Variable
    {
        uint32_t id, type, storage;
    };
    std::vector<Variable> variables;
    bool hasEntryPoint      = false;
    uint32_t executionModel = 0;
};

std::string literalString(const uint32_t* words, size_t count)
{
    const char* begin = reinterpret_cast<const char*>(words);
    return std::string(begin, strnlen(begin, count * 4));
}

bool fail(std::string* error, const std::string& message)
{
    if (error) *error = message;
    return false;
}

bool parse(const uint32_t* code, size_t words, SpvModule& m, std::string* error)
{
    if (!code || words < 5 || code[0] != SpvMagic) return fail(error, "not SPIR-V (no magic number)");
    size_t i = 5;
    while (i < words)
    {
        const uint32_t count = code[i] >> 16;
        const uint32_t op    = code[i] & 0xffff;
        const uint32_t* w    = code + i;
        if (count == 0 || i + count > words) return fail(error, "invalid SPIR-V (an instruction ends after the code)");
        // The operands need at least these words; shorter instructions are invalid SPIR-V.
        auto need = [&](uint32_t n) { return count >= n; };
        switch (op)
        {
            case SpvOp::Name:
                if (need(3)) m.names[w[1]] = literalString(w + 2, count - 2);
                break;
            case SpvOp::MemberName:
                if (need(4)) m.memberNames[w[1]][w[2]] = literalString(w + 3, count - 3);
                break;
            case SpvOp::EntryPoint:
                // The execution model, the function and its name (a string ending with a 0 within the instruction)
                if (!need(4) || strnlen(reinterpret_cast<const char*>(w + 3), (count - 3) * 4) == (count - 3) * 4)
                    return fail(error, "invalid SPIR-V (an entry point without name)");
                if (m.hasEntryPoint) return fail(error, "SPIR-V with several entry points is not supported");
                m.hasEntryPoint  = true;
                m.executionModel = w[1];
                break;
            case SpvOp::Decorate:
                if (need(3))
                {
                    const uint32_t target = w[1], decoration = w[2];
                    if (decoration == SpvDecoration::Binding && need(4)) m.bindings[target] = w[3];
                    if (decoration == SpvDecoration::DescriptorSet && need(4)) m.sets[target] = w[3];
                    if (decoration == SpvDecoration::ArrayStride && need(4)) m.arrayStrides[target] = w[3];
                    if (decoration == SpvDecoration::Block) m.block[target] = true;
                    if (decoration == SpvDecoration::BufferBlock) m.bufferBlock[target] = true;
                }
                break;
            case SpvOp::MemberDecorate:
                if (need(4))
                {
                    auto& d                   = m.memberDecorations[w[1]][w[2]];
                    const uint32_t decoration = w[3];
                    if (decoration == SpvDecoration::Offset && need(5))
                    {
                        d.hasOffset = true;
                        d.offset    = w[4];
                    }
                    if (decoration == SpvDecoration::MatrixStride && need(5)) d.matrixStride = w[4];
                    if (decoration == SpvDecoration::RowMajor) d.rowMajor = true;
                }
                break;
            case SpvOp::TypeBool:
                if (need(2)) m.types[w[1]].op = op;
                break;
            case SpvOp::TypeInt:
                if (need(4)) m.types[w[1]] = {op, w[2], w[3]};
                break;
            case SpvOp::TypeFloat:
                if (need(3)) m.types[w[1]] = {op, w[2]};
                break;
            case SpvOp::TypeVector:
            case SpvOp::TypeMatrix:
                if (need(4))
                {
                    SpvType t;
                    t.op          = op;
                    t.elementType = w[2];
                    t.count       = w[3];
                    m.types[w[1]] = t;
                }
                break;
            case SpvOp::TypeImage:
                if (need(9))
                {
                    SpvType t;
                    t.op          = op;
                    t.elementType = w[2];
                    t.dim          = w[3];
                    t.depth        = w[4];
                    t.arrayed      = w[5];
                    t.multisampled = w[6];
                    t.sampled      = w[7];
                    t.format       = w[8];
                    m.types[w[1]]  = t;
                }
                break;
            case SpvOp::TypeSampler:
            case SpvOp::TypeAccelStructKHR:
                if (need(2)) m.types[w[1]].op = op;
                break;
            case SpvOp::TypeSampledImage:
            case SpvOp::TypeRuntimeArray:
                if (need(3))
                {
                    SpvType t;
                    t.op          = op;
                    t.elementType = w[2];
                    m.types[w[1]] = t;
                }
                break;
            case SpvOp::TypeArray:
                if (need(4))
                {
                    SpvType t;
                    t.op          = op;
                    t.elementType = w[2];
                    t.lengthId    = w[3];
                    m.types[w[1]] = t;
                }
                break;
            case SpvOp::TypeStruct:
                if (need(2))
                {
                    SpvType t;
                    t.op = op;
                    t.members.assign(w + 2, w + count);
                    m.types[w[1]] = t;
                }
                break;
            case SpvOp::TypePointer:
                if (need(4))
                {
                    SpvType t;
                    t.op          = op;
                    t.storage     = w[2];
                    t.elementType = w[3];
                    m.types[w[1]] = t;
                }
                break;
            case SpvOp::Constant:
            case SpvOp::SpecConstant:
                // An array length: an integer of 32 (or 64) bits. A specialization constant counts with its default.
                if (need(4))
                {
                    uint64_t value = w[3];
                    if (count >= 5) value |= uint64_t(w[4]) << 32;
                    m.constants[w[2]] = value;
                }
                break;
            case SpvOp::Variable:
                if (need(4)) m.variables.push_back({w[2], w[1], w[3]});
                break;
            default:
                break;
        }
        i += count;
    }
    if (!m.hasEntryPoint) return fail(error, "SPIR-V without entry point");
    // The member annotations must name members of structs (they come before the types, so checked at the end).
    auto checkMembers = [&](uint32_t target, uint32_t index)
    {
        auto it = m.types.find(target);
        return it != m.types.end() && it->second.op == SpvOp::TypeStruct && index < it->second.members.size();
    };
    for (const auto& [target, names] : m.memberNames)
        for (const auto& entry : names)
            if (!checkMembers(target, entry.first))
                return fail(error, "invalid SPIR-V (a member name of a member that does not exist)");
    for (const auto& [target, decorations] : m.memberDecorations)
        for (const auto& entry : decorations)
            if (!checkMembers(target, entry.first))
                return fail(error, "invalid SPIR-V (a member decoration of a member that does not exist)");
    if (m.executionModel > static_cast<uint32_t>(GLSLStage::Compute))
        return fail(error, "SPIR-V of an unsupported execution model " + std::to_string(m.executionModel));
    return true;
}

// The SPIR-V execution models 0..5 are the stages in the order of GLSLStage.
GLSLStage stageOf(uint32_t executionModel)
{
    return static_cast<GLSLStage>(executionModel);
}

struct Reflector
{
    const SpvModule& m;
    std::string error;

    const SpvType* type(uint32_t id)
    {
        auto it = m.types.find(id);
        if (it != m.types.end()) return &it->second;
        error = "SPIR-V: undefined type %" + std::to_string(id);
        return nullptr;
    }

    std::string name(uint32_t id) const
    {
        auto it = m.names.find(id);
        return it == m.names.end() ? std::string() : it->second;
    }

    std::string memberName(uint32_t structId, size_t member) const
    {
        auto it = m.memberNames.find(structId);
        if (it == m.memberNames.end()) return {};
        auto name = it->second.find(uint32_t(member));
        return name == it->second.end() ? std::string() : name->second;
    }

    SpvMemberDecorations memberDecorations(uint32_t structId, size_t member) const
    {
        auto it = m.memberDecorations.find(structId);
        if (it == m.memberDecorations.end()) return {};
        auto d = it->second.find(uint32_t(member));
        return d == it->second.end() ? SpvMemberDecorations() : d->second;
    }

    // The length of an array type, 0 for a runtime array, nullopt on error
    std::optional<uint32_t> arrayLength(const SpvType& t)
    {
        if (t.op == SpvOp::TypeRuntimeArray) return 0u;
        auto it = m.constants.find(t.lengthId);
        if (it == m.constants.end())
        {
            error = "SPIR-V: an array length that is not a constant";
            return std::nullopt;
        }
        return static_cast<uint32_t>(it->second);
    }

    uint32_t arrayStride(uint32_t arrayType) const
    {
        auto it = m.arrayStrides.find(arrayType);
        return it == m.arrayStrides.end() ? 0 : it->second;
    }

    // A scalar, vector or matrix type. False (and error) for other types.
    bool basicType(const SpvType& t, ShaderType& result)
    {
        const SpvType* s = &t;
        result.rows = result.columns = 1;
        if (s->op == SpvOp::TypeMatrix)
        {
            result.columns = s->count;
            if (!(s = type(s->elementType))) return false;
        }
        if (s->op == SpvOp::TypeVector)
        {
            result.rows = s->count;
            if (!(s = type(s->elementType))) return false;
        }
        switch (s->op)
        {
            case SpvOp::TypeBool:
                result.scalar = ShaderScalarType::Bool;
                return true;
            case SpvOp::TypeFloat:
                result.scalar = s->width == 64   ? ShaderScalarType::Double
                                : s->width == 16 ? ShaderScalarType::Half
                                                 : ShaderScalarType::Float;
                return true;
            case SpvOp::TypeInt:
                if (s->width == 64)
                    result.scalar = s->signedness ? ShaderScalarType::Int64 : ShaderScalarType::UInt64;
                else if (s->width == 16)
                    result.scalar = s->signedness ? ShaderScalarType::Int16 : ShaderScalarType::UInt16;
                else if (s->width == 8)
                    result.scalar = s->signedness ? ShaderScalarType::Int8 : ShaderScalarType::UInt8;
                else
                    result.scalar = s->signedness ? ShaderScalarType::Int : ShaderScalarType::UInt;
                return true;
            default:
                error = "SPIR-V: a block member of an unsupported type";
                return false;
        }
    }

    // The members of the struct at the offset, named after prefix (see ShaderBlockMember). end: the end of the last
    // member. storageTopLevel: the members of a storage block, whose arrays of structs and arrays of arrays OpenGL
    // lists with the element [0] of the outermost dimension only.
    bool flatten(uint32_t structId, uint32_t offset, const std::string& prefix, std::vector<ShaderBlockMember>& out,
                 uint32_t& end, bool storageTopLevel = false)
    {
        const SpvType* s = type(structId);
        if (!s) return false;
        // A struct that contains itself (only in invalid SPIR-V) would never end.
        if (std::find(activeStructs.begin(), activeStructs.end(), structId) != activeStructs.end())
        {
            error = "SPIR-V: a cyclic type";
            return false;
        }
        activeStructs.push_back(structId);
        const bool ok = flattenMembers(*s, structId, offset, prefix, out, end, storageTopLevel);
        activeStructs.pop_back();
        return ok;
    }

    std::vector<uint32_t> activeStructs;

    bool flattenMembers(const SpvType& structType, uint32_t structId, uint32_t offset, const std::string& prefix,
                        std::vector<ShaderBlockMember>& out, uint32_t& end, bool storageTopLevel)
    {
        const SpvType* s = &structType;
        for (size_t i = 0; i < s->members.size(); ++i)
        {
            const size_t first           = out.size();
            const std::string memberName = this->memberName(structId, i);
            const SpvMemberDecorations d = memberDecorations(structId, i);
            if (memberName.empty())
            {
                error = "SPIR-V: a block member without name (stripped SPIR-V?)";
                return false;
            }
            if (!d.hasOffset)
            {
                error = "SPIR-V: the block member " + prefix + memberName + " has no offset";
                return false;
            }

            // The array dimensions from the outermost, with their strides
            std::vector<uint32_t> lengths, strides;
            uint32_t typeId  = s->members[i];
            const SpvType* t = type(typeId);
            if (!t) return false;
            size_t steps = 0;
            while (t->op == SpvOp::TypeArray || t->op == SpvOp::TypeRuntimeArray)
            {
                // A valid module has fewer arrays in a row than types.
                if (++steps > m.types.size())
                {
                    error = "SPIR-V: a cyclic type";
                    return false;
                }
                auto length = arrayLength(*t);
                if (!length) return false;
                lengths.push_back(*length);
                strides.push_back(arrayStride(typeId));
                typeId = t->elementType;
                if (!(t = type(typeId))) return false;
            }

            const uint32_t memberOffset = offset + d.offset;
            const std::string name      = prefix + memberName;
            const bool isStruct         = t->op == SpvOp::TypeStruct;
            // The array of the top-level member of a storage block (OpenGL's TOP_LEVEL_ARRAY_SIZE and STRIDE)
            auto markTopLevel = [&]()
            {
                if (!storageTopLevel) return;
                for (size_t k = first; k < out.size(); ++k)
                {
                    out[k].topLevelArraySize   = lengths.empty() ? 1 : lengths[0];
                    out[k].topLevelArrayStride = lengths.empty() ? 0 : strides[0];
                }
            };
            // Listed with the first element of the outermost dimension only; the others still count for the end.
            uint32_t skippedElements     = 0;
            std::vector<uint32_t> listed = lengths;
            if (storageTopLevel && lengths.size() >= (isStruct ? 1u : 2u) && lengths[0] > 1)
            {
                skippedElements = lengths[0] - 1;
                listed[0]       = 1;
            }
            const uint32_t endBefore = end;
            end                      = 0;
            if (isStruct)
            {
                // One entry per element of all dimensions
                bool ok = true;
                forEachIndex(listed, listed.size(),
                             [&](const std::vector<uint32_t>& index)
                             {
                                 uint32_t elementOffset  = memberOffset;
                                 std::string elementName = name;
                                 for (size_t k = 0; k < index.size(); ++k)
                                 {
                                     elementOffset += index[k] * strides[k];
                                     elementName += "[" + std::to_string(index[k]) + "]";
                                 }
                                 ok = ok && flatten(typeId, elementOffset, elementName + ".", out, end);
                             });
                if (!ok) return false;
                if (!lengths.empty() && lengths[0] == 0)
                    // A runtime array counts with no element.
                    end = memberOffset;
                else
                    end += skippedElements * (strides.empty() ? 0 : strides[0]);
                end = std::max(end, endBefore);
                markTopLevel();
                continue;
            }

            ShaderType basic;
            if (!basicType(*t, basic)) return false;
            ShaderBlockMember member;
            member.type         = basic;
            member.matrixStride = d.matrixStride;
            member.rowMajor     = d.rowMajor;
            if (lengths.empty())
            {
                member.name   = name;
                member.offset = memberOffset;
                out.push_back(member);
                end = std::max(endBefore, member.offset + member.byteSize());
                markTopLevel();
                continue;
            }
            // The innermost dimension is the array of the entry, the outer ones are listed per element.
            member.arraySize   = lengths.back();
            member.arrayStride = strides.back();
            forEachIndex(listed, listed.size() - 1,
                         [&](const std::vector<uint32_t>& index)
                         {
                             ShaderBlockMember element = member;
                             element.offset            = memberOffset;
                             element.name              = name;
                             for (size_t k = 0; k < index.size(); ++k)
                             {
                                 element.offset += index[k] * strides[k];
                                 element.name += "[" + std::to_string(index[k]) + "]";
                             }
                             element.name += "[0]";
                             out.push_back(element);
                             end = std::max(end, element.offset + element.byteSize());
                         });
            // A runtime array (also of arrays) counts with no element.
            if (lengths[0] == 0) end = memberOffset;
            end = std::max(endBefore, end + skippedElements * strides[0]);
            markTopLevel();
        }
        return true;
    }

    // Calls f with every index of the first `dims` dimensions (a runtime sized one only with 0).
    template <typename F>
    static void forEachIndex(const std::vector<uint32_t>& lengths, size_t dims, F f)
    {
        std::vector<uint32_t> index(dims, 0);
        while (true)
        {
            f(index);
            size_t k = dims;
            while (k > 0)
            {
                --k;
                const uint32_t length = std::max(lengths[k], 1u);
                if (++index[k] < length) break;
                index[k] = 0;
                if (k == 0) return;
            }
            if (dims == 0) return;
        }
    }

    bool reflect(ShaderReflection& r)
    {
        const GLSLStageFlags stage = glslStageBit(stageOf(m.executionModel));
        r.stages                   = stage;
        for (const auto& variable : m.variables)
        {
            const uint32_t storage = variable.storage;
            if (storage != SpvStorage::UniformConstant && storage != SpvStorage::Uniform &&
                storage != SpvStorage::StorageBuffer && storage != SpvStorage::PushConstant)
                continue;

            const SpvType* pointer = type(variable.type);
            if (!pointer) return false;
            uint32_t typeId  = pointer->elementType;
            const SpvType* t = type(typeId);
            if (!t) return false;
            uint32_t arraySize = 1;
            size_t steps       = 0;
            while (t->op == SpvOp::TypeArray || t->op == SpvOp::TypeRuntimeArray)
            {
                // A valid module has fewer arrays in a row than types.
                if (++steps > m.types.size())
                {
                    error = "SPIR-V: a cyclic type";
                    return false;
                }
                auto length = arrayLength(*t);
                if (!length) return false;
                arraySize *= *length;
                typeId = t->elementType;
                if (!(t = type(typeId))) return false;
            }

            ShaderResource res;
            res.stages    = stage;
            res.arraySize = arraySize;
            res.name      = name(variable.id);
            if (t->op == SpvOp::TypeStruct)
            {
                res.block.blockName = name(typeId);
                if (res.block.blockName.empty())
                {
                    error = "SPIR-V: a block without name (stripped SPIR-V?)";
                    return false;
                }
                // OpenGL names the members of a block with instance name after the block.
                const std::string prefix = res.name.empty() ? std::string() : res.block.blockName + ".";
                if (res.name.empty()) res.name = res.block.blockName;
                const bool pushConstant = storage == SpvStorage::PushConstant;
                const bool buffer       = !pushConstant && (storage == SpvStorage::StorageBuffer ||
                                                      m.bufferBlock.count(typeId) || !m.block.count(typeId));
                if (!flatten(typeId, 0, prefix, res.block.members, res.block.size, buffer)) return false;
                for (auto& member : res.block.members) member.path = member.name.substr(prefix.size());

                if (pushConstant)
                {
                    if (r.pushConstants)
                    {
                        error = "SPIR-V: two push constant blocks";
                        return false;
                    }
                    r.pushConstants = ShaderPushConstants{res.name, res.block, stage};
                    continue;
                }
                res.kind = buffer ? ShaderResourceKind::StorageBlock : ShaderResourceKind::UniformBlock;
            }
            else
            {
                if (res.name.empty())
                {
                    error = "SPIR-V: a resource without name (stripped SPIR-V?)";
                    return false;
                }
                switch (t->op)
                {
                    case SpvOp::TypeSampledImage:
                        res.kind = ShaderResourceKind::CombinedImageSampler;
                        break;
                    case SpvOp::TypeSampler:
                        res.kind = ShaderResourceKind::Sampler;
                        break;
                    case SpvOp::TypeImage:
                        if (t->dim == SpvDim::SubpassData)
                            res.kind = ShaderResourceKind::InputAttachment;
                        else if (t->dim == SpvDim::Buffer)
                            res.kind = t->sampled == 2 ? ShaderResourceKind::StorageTexelBuffer
                                                       : ShaderResourceKind::UniformTexelBuffer;
                        else
                            res.kind =
                                t->sampled == 2 ? ShaderResourceKind::StorageImage : ShaderResourceKind::SampledImage;
                        break;
                    default:
                        error = "SPIR-V: the resource " + res.name + " is of an unsupported type";
                        return false;
                }
                const SpvType* image = t->op == SpvOp::TypeSampledImage ? type(t->elementType) : t;
                if (t->op != SpvOp::TypeSampler && image && image->op == SpvOp::TypeImage)
                {
                    ShaderType sampledType;
                    const SpvType* scalar = type(image->elementType);
                    // A sampled type basicType doesn't know is no error here: it stays Float.
                    const std::string before = error;
                    if (scalar && basicType(*scalar, sampledType)) res.image.sampledType = sampledType.scalar;
                    error                  = before;
                    res.image.dim          = ShaderImageDim(std::min<uint32_t>(image->dim, 6));
                    res.image.depth        = image->depth == 1;
                    res.image.arrayed      = image->arrayed != 0;
                    res.image.multisampled = image->multisampled != 0;
                    res.image.format       = image->format;
                }
            }

            auto set     = m.sets.find(variable.id);
            auto binding = m.bindings.find(variable.id);
            if (binding == m.bindings.end())
            {
                error = "SPIR-V: the resource " + res.name + " has no binding";
                return false;
            }
            res.set     = set == m.sets.end() ? 0 : set->second;
            res.binding = binding->second;
            if (const ShaderResource* other = r.resource(res.set, res.binding))
            {
                error = "SPIR-V: " + other->name + " and " + res.name + " are both at set " + std::to_string(res.set) +
                        ", binding " + std::to_string(res.binding);
                return false;
            }
            r.resources.push_back(res);
        }
        std::sort(r.resources.begin(), r.resources.end(), [](const ShaderResource& a, const ShaderResource& b)
                  { return a.set != b.set ? a.set < b.set : a.binding < b.binding; });
        return true;
    }
};

// Merges the members of b into a. False (and error) if a member of the same name differs.
bool mergeBlock(ShaderBlock& a, const ShaderBlock& b, const std::string& what, std::string* error)
{
    for (const auto& member : b.members)
    {
        // By the path in the block: the stages may declare the block with and without an instance name.
        const ShaderBlockMember* existing = nullptr;
        for (const auto& m : a.members)
            if (m.path == member.path) existing = &m;
        if (!existing)
        {
            a.members.push_back(member);
            continue;
        }
        if (existing->offset != member.offset || existing->type != member.type ||
            existing->arraySize != member.arraySize || existing->arrayStride != member.arrayStride ||
            existing->matrixStride != member.matrixStride || existing->rowMajor != member.rowMajor ||
            existing->topLevelArraySize != member.topLevelArraySize ||
            existing->topLevelArrayStride != member.topLevelArrayStride)
        {
            return fail(error, what + ": the member " + member.name + " is declared differently in two stages");
        }
    }
    std::stable_sort(a.members.begin(), a.members.end(),
                     [](const ShaderBlockMember& x, const ShaderBlockMember& y) { return x.offset < y.offset; });
    a.size = std::max(a.size, b.size);
    return true;
}

}  // namespace

const char* to_string(ShaderResourceKind kind)
{
    switch (kind)
    {
        case ShaderResourceKind::CombinedImageSampler:
            return "combined image sampler";
        case ShaderResourceKind::SampledImage:
            return "sampled image";
        case ShaderResourceKind::Sampler:
            return "sampler";
        case ShaderResourceKind::StorageImage:
            return "storage image";
        case ShaderResourceKind::UniformTexelBuffer:
            return "uniform texel buffer";
        case ShaderResourceKind::StorageTexelBuffer:
            return "storage texel buffer";
        case ShaderResourceKind::InputAttachment:
            return "input attachment";
        case ShaderResourceKind::UniformBlock:
            return "uniform block";
        case ShaderResourceKind::StorageBlock:
            return "storage block";
    }
    return "unknown";
}

std::string ShaderType::glslName() const
{
    std::string prefix, scalarName;
    switch (scalar)
    {
        case ShaderScalarType::Float:
            scalarName = "float";
            break;
        case ShaderScalarType::Double:
            scalarName = "double";
            prefix     = "d";
            break;
        case ShaderScalarType::Half:
            scalarName = "float16_t";
            prefix     = "f16";
            break;
        case ShaderScalarType::Int:
            scalarName = "int";
            prefix     = "i";
            break;
        case ShaderScalarType::UInt:
            scalarName = "uint";
            prefix     = "u";
            break;
        case ShaderScalarType::Int64:
            scalarName = "int64_t";
            prefix     = "i64";
            break;
        case ShaderScalarType::UInt64:
            scalarName = "uint64_t";
            prefix     = "u64";
            break;
        case ShaderScalarType::Bool:
            scalarName = "bool";
            prefix     = "b";
            break;
        case ShaderScalarType::Int8:
            scalarName = "int8_t";
            prefix     = "i8";
            break;
        case ShaderScalarType::UInt8:
            scalarName = "uint8_t";
            prefix     = "u8";
            break;
        case ShaderScalarType::Int16:
            scalarName = "int16_t";
            prefix     = "i16";
            break;
        case ShaderScalarType::UInt16:
            scalarName = "uint16_t";
            prefix     = "u16";
            break;
    }
    if (columns > 1)
    {
        std::string base = prefix + "mat" + std::to_string(columns);
        return rows == columns ? base : base + "x" + std::to_string(rows);
    }
    if (rows > 1) return prefix + "vec" + std::to_string(rows);
    return scalarName;
}

uint32_t ShaderBlockMember::byteSize() const
{
    uint32_t scalarSize = 4;
    if (type.scalar == ShaderScalarType::Double || type.scalar == ShaderScalarType::Int64 ||
        type.scalar == ShaderScalarType::UInt64)
        scalarSize = 8;
    if (type.scalar == ShaderScalarType::Half || type.scalar == ShaderScalarType::Int16 ||
        type.scalar == ShaderScalarType::UInt16)
        scalarSize = 2;
    if (type.scalar == ShaderScalarType::Int8 || type.scalar == ShaderScalarType::UInt8) scalarSize = 1;

    uint32_t elementSize;
    if (type.columns > 1)
    {
        // The last column (row) has only its own components.
        const uint32_t vectors = rowMajor ? type.rows : type.columns;
        const uint32_t length  = rowMajor ? type.columns : type.rows;
        elementSize            = (vectors - 1) * matrixStride + length * scalarSize;
    }
    else
    {
        elementSize = type.rows * scalarSize;
    }
    if (arraySize <= 1) return arraySize == 0 ? 0 : elementSize;
    return (arraySize - 1) * arrayStride + elementSize;
}

const ShaderBlockMember* ShaderBlock::member(const std::string& name) const
{
    for (const auto& m : members)
        if (m.name == name) return &m;
    return nullptr;
}

const ShaderResource* ShaderReflection::resource(const std::string& name) const
{
    for (const auto& r : resources)
        if (r.name == name || (r.isBlock() && r.block.blockName == name)) return &r;
    return nullptr;
}

const ShaderResource* ShaderReflection::resource(uint32_t set, uint32_t binding) const
{
    for (const auto& r : resources)
        if (r.set == set && r.binding == binding) return &r;
    return nullptr;
}

uint32_t ShaderReflection::setCount() const
{
    uint32_t count = 0;
    for (const auto& r : resources) count = std::max(count, r.set + 1);
    return count;
}

bool reflectSPIRV(const uint32_t* code, size_t words, ShaderReflection& reflection, std::string* error)
{
    reflection = ShaderReflection();
    SpvModule module;
    if (!parse(code, words, module, error)) return false;
    Reflector reflector{module, {}};
    if (!reflector.reflect(reflection))
    {
        reflection = ShaderReflection();
        return fail(error, reflector.error);
    }
    return true;
}

bool reflectSPIRV(const std::vector<uint32_t>& code, ShaderReflection& reflection, std::string* error)
{
    return reflectSPIRV(code.data(), code.size(), reflection, error);
}

bool mergeShaderReflections(const std::vector<ShaderReflection>& stages, ShaderReflection& merged, std::string* error)
{
    merged = ShaderReflection();
    for (const auto& stage : stages)
    {
        merged.stages |= stage.stages;
        for (const auto& res : stage.resources)
        {
            auto it = std::find_if(merged.resources.begin(), merged.resources.end(), [&](const ShaderResource& r)
                                   { return r.set == res.set && r.binding == res.binding; });
            if (it == merged.resources.end())
            {
                merged.resources.push_back(res);
                continue;
            }
            const std::string where = "set " + std::to_string(res.set) + ", binding " + std::to_string(res.binding);
            if (it->kind != res.kind || it->arraySize != res.arraySize)
            {
                const std::string message = where + " is " + it->name + " (" + to_string(it->kind) +
                                            ") in one stage and " + res.name + " (" + to_string(res.kind) +
                                            ") in another";
                merged = ShaderReflection();
                return fail(error, message);
            }
            if (it->isBlock() && !mergeBlock(it->block, res.block, it->name, error))
            {
                merged = ShaderReflection();
                return false;
            }
            it->stages |= res.stages;
        }
        if (stage.pushConstants)
        {
            if (!merged.pushConstants)
            {
                merged.pushConstants = stage.pushConstants;
            }
            else
            {
                if (!mergeBlock(merged.pushConstants->block, stage.pushConstants->block, "the push constants", error))
                {
                    merged = ShaderReflection();
                    return false;
                }
                merged.pushConstants->stages |= stage.pushConstants->stages;
            }
        }
    }
    std::sort(merged.resources.begin(), merged.resources.end(), [](const ShaderResource& a, const ShaderResource& b)
              { return a.set != b.set ? a.set < b.set : a.binding < b.binding; });
    return true;
}

}  // namespace Saiga
