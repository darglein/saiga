/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "saiga/core/math/Types.h"
#include "saiga/core/rendering/ShaderReflection.h"

#include <memory>
#include <string>
#include <vector>

#include <type_traits>

namespace Saiga
{
/**
 * The bytes of a uniform, storage or push constant block, written by member name at the offsets of the shaders'
 * reflection (ShaderReflection), so that no C++ struct has to repeat the block's std140/std430 layout:
 *
 *   ShaderBlockData params(reflection.resource("Params")->block);
 *   params.set("color", vec4(1, 0, 0, 1));
 *   params.set("model", model);        // mat4: columns at the block's matrix stride
 *   params.set("weights", 2, 0.5f);    // element 2 of "float weights[4]", the same as set("weights[2]", 0.5f)
 *   uniformBuffer.update(cmd, params.size(), params.data());
 *
 * Names are those of the reflection (OpenGL's): "member", "Block.member" for a block with instance name (the plain
 * "member" works too), "lights[1].color" and "arr[2]". An array member without index is its element 0.
 *
 * set() writes a value of the member's type: float, double, int32_t, uint32_t, bool (a bool member, which SPIR-V
 * stores as uint) and the Eigen vectors and matrices of those (vec3, ivec2, uvec4, mat3, mat4, ...). A matrix is
 * written at the block's matrix stride and order (a std140 mat3 has 16 bytes per column). A name the block doesn't
 * have, a value of another type or an index past the array assert and return false; trySet() returns false (and the
 * reason in error) without asserting. Elements of a runtime sized array grow the data as needed.
 */
class SAIGA_CORE_API ShaderBlockData
{
   public:
    ShaderBlockData() = default;
    // The data of the block, all bytes zero
    explicit ShaderBlockData(const ShaderBlock& block);

    template <typename T>
    bool set(const std::string& name, const T& value)
    {
        return write(name, value, true, nullptr);
    }
    template <typename T>
    bool set(const std::string& name, uint32_t index, const T& value)
    {
        return write(name + "[" + std::to_string(index) + "]", value, true, nullptr);
    }
    template <typename T>
    bool trySet(const std::string& name, const T& value, std::string* error = nullptr)
    {
        return write(name, value, false, error);
    }

    // True if set(name, ...) finds the member (with an index: also that the index is in the array)
    bool has(const std::string& name) const;

    // Sets all bytes to zero
    void clear();

    const ShaderBlock& block() const;
    const void* data() const { return bytes.data(); }
    void* data() { return bytes.data(); }
    // The block's size (more after elements of a runtime sized array were set)
    size_t size() const { return bytes.size(); }

   private:
    // A value as the components of its type: tightly packed, column by column.
    struct Value
    {
        ShaderType type;
        size_t scalarSize               = 4;
        const unsigned char* components = nullptr;
    };

    template <typename T>
    bool write(const std::string& name, const T& value, bool assertOnError, std::string* error)
    {
        if constexpr (std::is_same_v<T, bool>)
        {
            const uint32_t u = value ? 1 : 0;
            return writeValue(name, {{ShaderScalarType::Bool, 1, 1}, 4, (const unsigned char*)&u}, assertOnError,
                              error);
        }
        else if constexpr (std::is_arithmetic_v<T>)
        {
            return writeValue(name, {{scalarType<T>(), 1, 1}, sizeof(T), (const unsigned char*)&value}, assertOnError,
                              error);
        }
        else if constexpr (std::is_same_v<typename T::Scalar, bool>)
        {
            // bvec: 0 or 1 in 4 byte components (SPIR-V stores bool in blocks as uint)
            static_assert(T::RowsAtCompileTime > 0 && T::ColsAtCompileTime > 0, "a fixed size Eigen type");
            Matrix<uint32_t, T::RowsAtCompileTime, T::ColsAtCompileTime> packed;
            for (int c = 0; c < T::ColsAtCompileTime; ++c)
                for (int r = 0; r < T::RowsAtCompileTime; ++r) packed(r, c) = value(r, c) ? 1 : 0;
            return writeValue(name,
                              {{ShaderScalarType::Bool, uint32_t(T::RowsAtCompileTime), uint32_t(T::ColsAtCompileTime)},
                               4,
                               (const unsigned char*)packed.data()},
                              assertOnError, error);
        }
        else
        {
            using Scalar = typename T::Scalar;
            static_assert(T::RowsAtCompileTime > 0 && T::ColsAtCompileTime > 0, "a fixed size Eigen type");
            // Column-major and without padding, whatever the storage order of the argument
            const Matrix<Scalar, T::RowsAtCompileTime, T::ColsAtCompileTime> packed = value;
            return writeValue(name,
                              {{scalarType<Scalar>(), uint32_t(T::RowsAtCompileTime), uint32_t(T::ColsAtCompileTime)},
                               sizeof(Scalar),
                               (const unsigned char*)packed.data()},
                              assertOnError, error);
        }
    }

    template <typename S>
    static constexpr ShaderScalarType scalarType()
    {
        static_assert(std::is_same_v<S, float> || std::is_same_v<S, double> || std::is_same_v<S, int32_t> ||
                          std::is_same_v<S, uint32_t>,
                      "ShaderBlockData writes float, double, int32_t, uint32_t and bool (and vectors and matrices of "
                      "those)");
        if constexpr (std::is_same_v<S, float>) return ShaderScalarType::Float;
        if constexpr (std::is_same_v<S, double>) return ShaderScalarType::Double;
        if constexpr (std::is_same_v<S, int32_t>) return ShaderScalarType::Int;
        return ShaderScalarType::UInt;
    }

    bool writeValue(const std::string& name, const Value& value, bool assertOnError, std::string* error);

    // The member a name refers to and the offset of the element it names. False and the reason if there is none.
    // minSize: the size the data must have for the element (of a runtime sized array) with its padding, else 0.
    bool find(const std::string& name, const ShaderBlockMember*& member, size_t& offset, size_t& minSize,
              std::string* error) const;

    std::shared_ptr<const ShaderBlock> layout;
    std::vector<unsigned char> bytes;
};

}  // namespace Saiga
