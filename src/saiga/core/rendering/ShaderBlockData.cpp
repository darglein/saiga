/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "ShaderBlockData.h"

#include "saiga/core/util/assert.h"

#include <cstring>

namespace Saiga
{
ShaderBlockData::ShaderBlockData(const ShaderBlock& block)
    : layout(std::make_shared<const ShaderBlock>(block)), bytes(block.size, 0)
{
}

const ShaderBlock& ShaderBlockData::block() const
{
    static const ShaderBlock empty;
    return layout ? *layout : empty;
}

void ShaderBlockData::clear()
{
    std::fill(bytes.begin(), bytes.end(), 0);
}

bool ShaderBlockData::has(const std::string& name) const
{
    const ShaderBlockMember* member;
    size_t offset;
    return find(name, member, offset, nullptr);
}

bool ShaderBlockData::find(const std::string& name, const ShaderBlockMember*& member, size_t& offset,
                           std::string* error) const
{
    const ShaderBlock& b = block();
    // The member by its name, by the name with the block's name before it, and an array by its name without index
    auto lookup = [&](const std::string& n) -> const ShaderBlockMember*
    {
        for (const std::string& candidate : {n, b.blockName + "." + n})
        {
            if (auto m = b.member(candidate)) return m;
            if (auto m = b.member(candidate + "[0]"); m && m->arraySize != 1) return m;
        }
        return nullptr;
    };

    if ((member = lookup(name)))
    {
        offset = member->offset;
        return true;
    }

    // "arr[2]": element 2 of the member "arr[0]"
    const size_t open = name.rfind('[');
    if (open != std::string::npos && open > 0 && name.back() == ']' && open + 2 < name.size())
    {
        const std::string digits = name.substr(open + 1, name.size() - open - 2);
        if (digits.find_first_not_of("0123456789") == std::string::npos && digits.size() < 10)
        {
            const uint32_t index = uint32_t(std::stoul(digits));
            member               = lookup(name.substr(0, open));
            if (member && member->arraySize != 1)
            {
                if (member->arraySize != 0 && index >= member->arraySize)
                {
                    if (error)
                        *error = "the index of " + name + " is past the array of " + std::to_string(member->arraySize) +
                                 " elements in block " + b.blockName;
                    return false;
                }
                offset = member->offset + size_t(index) * member->arrayStride;
                return true;
            }
        }
    }
    member = nullptr;
    if (error) *error = "block " + b.blockName + " has no member " + name;
    return false;
}

bool ShaderBlockData::writeValue(const std::string& name, const Value& value, bool assertOnError, std::string* error)
{
    std::string reason;
    const ShaderBlockMember* member = nullptr;
    size_t offset                   = 0;
    bool ok                         = find(name, member, offset, &reason);
    if (ok)
    {
        ShaderType expected = member->type;
        // SPIR-V has no bool in blocks: a bool member is reflected as uint, and written as 0 or 1.
        ShaderType given = value.type;
        if (given.scalar == ShaderScalarType::Bool && expected.scalar == ShaderScalarType::UInt)
            given.scalar = ShaderScalarType::UInt;
        if (given != expected)
        {
            ok     = false;
            reason = name + " in block " + block().blockName + " has another type (the member " + expected.glslName() +
                     ", the value " + value.type.glslName() + ")";
        }
    }
    if (!ok)
    {
        if (error) *error = reason;
        if (assertOnError) SAIGA_ASSERT(false, "ShaderBlockData::set: " + reason);
        return false;
    }

    const ShaderType& type = member->type;
    const size_t column    = type.rows * value.scalarSize;
    const size_t end =
        type.columns == 1
            ? offset + column
            : offset + (member->rowMajor ? (type.rows - 1) * member->matrixStride + type.columns * value.scalarSize
                                         : (type.columns - 1) * member->matrixStride + column);
    // Elements of a runtime sized array are past the block's size.
    if (end > bytes.size()) bytes.resize(end, 0);

    unsigned char* dst = bytes.data() + offset;
    if (type.columns == 1)
    {
        std::memcpy(dst, value.components, column);
    }
    else if (!member->rowMajor)
    {
        for (uint32_t c = 0; c < type.columns; ++c)
            std::memcpy(dst + c * member->matrixStride, value.components + c * column, column);
    }
    else
    {
        for (uint32_t c = 0; c < type.columns; ++c)
            for (uint32_t r = 0; r < type.rows; ++r)
                std::memcpy(dst + r * member->matrixStride + c * value.scalarSize,
                            value.components + c * column + r * value.scalarSize, value.scalarSize);
    }
    return true;
}

}  // namespace Saiga
