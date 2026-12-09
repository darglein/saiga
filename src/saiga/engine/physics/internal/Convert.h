/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// Conversions between saiga's double math types and Jolt's (positions in double: RVec3 with JPH_DOUBLE_PRECISION;
// directions, rotations and velocities in float). Physics sources only (S28 P4).

#pragma once

#include "saiga/core/math/Quaternion.h"
#include "saiga/core/math/Types.h"
#include "saiga/engine/physics/internal/JoltIncludes.h"

#include <algorithm>
#include <cmath>

namespace Saiga
{
namespace Engine
{
namespace PhysicsDetail
{
inline JPH::RVec3 toR(const Vec3& v)
{
    return JPH::RVec3(v.x(), v.y(), v.z());
}
inline JPH::Vec3 toF(const Vec3& v)
{
    return JPH::Vec3(float(v.x()), float(v.y()), float(v.z()));
}
inline Vec3 fromR(JPH::RVec3Arg v)
{
    return Vec3(double(v.GetX()), double(v.GetY()), double(v.GetZ()));
}
inline Vec3 fromF(JPH::Vec3Arg v)
{
    return Vec3(double(v.GetX()), double(v.GetY()), double(v.GetZ()));
}
// Normalized in double, then narrowed (Jolt requires unit quaternions; CodeRabbit: components near 1e30 overflowed the
// float length and gave a zero quaternion); the identity for a zero or non-finite input
inline JPH::Quat toQ(const Quat& q)
{
    const double m = std::max(std::max(std::abs(q.x()), std::abs(q.y())), std::max(std::abs(q.z()), std::abs(q.w())));
    if (!(m > 0) || !std::isfinite(m)) return JPH::Quat::sIdentity();
    const double x = q.x() / m, y = q.y() / m, z = q.z() / m, w = q.w() / m;
    const double len = std::sqrt(x * x + y * y + z * z + w * w);
    JPH::Quat r(float(x / len), float(y / len), float(z / len), float(w / len));
    const float flen = r.Length();
    return flen > 0 ? r / flen : JPH::Quat::sIdentity();
}
// Widened to double and normalized in double
inline Quat fromQ(JPH::QuatArg q)
{
    Quat r(double(q.GetW()), double(q.GetX()), double(q.GetY()), double(q.GetZ()));
    r.normalize();
    return r;
}

}  // namespace PhysicsDetail
}  // namespace Engine
}  // namespace Saiga
