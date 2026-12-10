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
    size_t offset, minSize;
    return find(name, member, offset, minSize, nullptr);
}

// The digits of an index, e.g. "12"
static bool parseIndex(const std::string& digits, uint32_t& index)
{
    if (digits.empty() || digits.size() > 9 || digits.find_first_not_of("0123456789") != std::string::npos)
        return false;
    index = uint32_t(std::stoul(digits));
    return true;
}

bool ShaderBlockData::find(const std::string& name, const ShaderBlockMember*& member, size_t& offset, size_t& minSize,
                           std::string* error) const
{
    const ShaderBlock& b = block();
    minSize              = 0;
    // The member by its name, by the name with the block's name before it, and an array (also of one element) by its
    // name without index
    auto lookup = [&](const std::string& n) -> const ShaderBlockMember*
    {
        for (const std::string& candidate : {n, b.blockName + "." + n})
        {
            if (auto m = b.member(candidate)) return m;
            if (auto m = b.member(candidate + "[0]")) return m;
        }
        return nullptr;
    };
    auto isArray = [](const ShaderBlockMember* m)
    { return m->name.size() > 3 && m->name.compare(m->name.size() - 3, 3, "[0]") == 0; };
    // The data holds element k of a runtime sized array of structs (which starts at the end of the block: its size
    // counts no element) with its padding.
    auto structElementEnd = [&](const ShaderBlockMember* m, uint32_t k) -> size_t
    {
        return m->topLevelArraySize == 0 && m->topLevelArrayStride ? b.size + size_t(k + 1) * m->topLevelArrayStride
                                                                   : 0;
    };
    auto fail = [&](const std::string& reason)
    {
        member = nullptr;
        if (error) *error = reason;
        return false;
    };

    if ((member = lookup(name)))
    {
        offset = member->offset;
        // Element 0 of a runtime sized array: the data holds the whole element
        if (isArray(member) && member->arraySize == 0) minSize = offset + member->arrayStride;
        minSize = std::max(minSize, structElementEnd(member, 0));
        return true;
    }

    // "arr[2]": element 2 of the member "arr[0]"
    const size_t open = name.rfind('[');
    uint32_t index    = 0;
    if (open != std::string::npos && open > 0 && name.back() == ']' &&
        parseIndex(name.substr(open + 1, name.size() - open - 2), index))
    {
        // Only the member "<name before the index>[0]": "arr[0][1]" is no element of "arr[0]"
        const std::string arrayName = name.substr(0, open) + "[0]";
        member                      = b.member(arrayName);
        if (!member) member = b.member(b.blockName + "." + arrayName);
        if (member)
        {
            if (member->arraySize != 0 && index >= member->arraySize)
                return fail("the index of " + name + " is past the array of " + std::to_string(member->arraySize) +
                            " elements in block " + b.blockName);
            offset = member->offset + size_t(index) * member->arrayStride;
            // A runtime sized array: the data holds the elements up to this one, with their padding
            if (member->arraySize == 0) minSize = member->offset + size_t(index + 1) * member->arrayStride;
            minSize = std::max(minSize, structElementEnd(member, 0));
            return true;
        }
    }

    // "lights[1].color" in a storage block, which lists the first element of a top-level array of structs (or of
    // arrays) only: "lights[0].color" at the offset of element 1 (OpenGL's TOP_LEVEL_ARRAY_STRIDE)
    const std::string prefix = b.blockName + ".";
    const std::string path   = name.compare(0, prefix.size(), prefix) == 0 ? name.substr(prefix.size()) : name;
    const size_t first = path.find('['), close = path.find(']', first);
    if (first != std::string::npos && first > 0 && close != std::string::npos &&
        parseIndex(path.substr(first + 1, close - first - 1), index) && index > 0)
    {
        const std::string elementZero = path.substr(0, first) + "[0]" + path.substr(close + 1);
        const ShaderBlockMember* m    = nullptr;
        size_t mOffset = 0, mMinSize = 0;
        if (find(elementZero, m, mOffset, mMinSize, nullptr) && m->topLevelArraySize != 1 && m->topLevelArrayStride)
        {
            if (m->topLevelArraySize != 0 && index >= m->topLevelArraySize)
                return fail("the index of " + name + " is past the array of " + std::to_string(m->topLevelArraySize) +
                            " elements in block " + b.blockName);
            member  = m;
            offset  = mOffset + size_t(index) * m->topLevelArrayStride;
            minSize = std::max(mMinSize + size_t(index) * m->topLevelArrayStride, structElementEnd(m, index));
            return true;
        }
    }
    return fail("block " + b.blockName + " has no member " + name);
}

bool ShaderBlockData::writeValue(const std::string& name, const Value& value, bool assertOnError, std::string* error)
{
    std::string reason;
    const ShaderBlockMember* member = nullptr;
    size_t offset = 0, minSize = 0;
    bool ok = find(name, member, offset, minSize, &reason);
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
    // Elements of a runtime sized array are past the block's size; the data holds them with their padding.
    if (std::max(end, minSize) > bytes.size()) bytes.resize(std::max(end, minSize), 0);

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
