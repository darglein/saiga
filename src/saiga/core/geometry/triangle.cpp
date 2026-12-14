/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "triangle.h"

#include "saiga/core/math/random.h"

#include "internal/noGraphicsAPI.h"

#include <algorithm>
#include <cmath>
#include <limits>
namespace Saiga
{
void Triangle::ScaleUniform(float f)
{
    auto cen = center().cast<double>();
    a        = ((a.cast<double>() - cen) * f + cen).cast<float>();
    b        = ((b.cast<double>() - cen) * f + cen).cast<float>();
    c        = ((c.cast<double>() - cen) * f + cen).cast<float>();
}



float Triangle::minimalAngle() const
{
    return acos(cosMinimalAngle());
}

float Triangle::cosMinimalAngle() const
{
    return std::max(std::max(cosAngleAtCorner(0), cosAngleAtCorner(1)), cosAngleAtCorner(2));
}

float Triangle::angleAtCorner(int i) const
{
    return acos(cosAngleAtCorner(i));
}

float Triangle::cosAngleAtCorner(int i) const
{
    vec3 center = a;
    vec3 left   = b;
    vec3 right  = c;


    switch (i)
    {
        case 0:
            center = a;
            left   = b;
            right  = c;
            break;
        case 1:
            center = b;
            left   = c;
            right  = a;
            break;
        case 2:
            center = c;
            left   = a;
            right  = b;
            break;
    }

    return dot(normalize(vec3(left - center)), normalize(vec3(right - center)));
}

bool Triangle::isDegenerate() const
{
    for (int i = 0; i < 3; ++i)
    {
        float a = cosAngleAtCorner(i);
        // NaN if two corners are identical
        if (!(a > -1 && a < 1)) return true;
    }
    // Exactly collinear corners can give a cosine slightly below 1 due to rounding.
    if (cross(b - a, c - a).squaredNorm() == 0) return true;
    return false;
    //    return !std::isfinite(angleAtCorner(0)) || !std::isfinite(angleAtCorner(1)) ||
    //    !std::isfinite(angleAtCorner(2));
}



vec3 Triangle::RandomPointOnSurface() const
{
    auto r  = Random::MatrixUniform<vec2>(0, 1);
    auto r1 = sqrt(r(0));
    auto r2 = r(1);

    vec3 bary((1 - r1), (r1 * (1 - r2)), r2 * r1);
    return InterpolateBarycentric(bary);

    return (1 - r1) * a + (r1 * (1 - r2)) * b + r2 * r1 * c;
}

vec3 Triangle::RandomBarycentric() const
{
    auto r  = Random::MatrixUniform<vec2>(0, 1);
    auto r1 = sqrt(r(0));
    auto r2 = r(1);

    vec3 bary((1 - r1), (r1 * (1 - r2)), r2 * r1);
    return bary;
}

float mag2(const vec3& x)
{
    return x.dot(x);
}

vec3 Triangle::BarycentricCoordinates(const vec3& x0) const
{
    auto x1 = a;
    auto x2 = b;
    auto x3 = c;
    // first find barycentric coordinates of closest point on infinite plane
    vec3 x13(x1 - x3), x23(x2 - x3), x03(x0 - x3);
    float m13 = mag2(x13), m23 = mag2(x23), d = dot(x13, x23);
    float invdet = 1.f / std::max(m13 * m23 - d * d, 1e-30f);
    float a = dot(x13, x03), b = dot(x23, x03);
    // the barycentric coordinates themselves
    float w23 = invdet * (m23 * a - d * b);
    float w31 = invdet * (m13 * b - d * a);
    float w12 = 1 - w23 - w31;

    return {w23, w31, w12};
}

vec3 Triangle::InterpolateBarycentric(const vec3& bary) const
{
    return bary(0) * a + bary(1) * b + bary(2) * c;
}

static Vec3 ClosestBarycentricOnEdges(const Vec3 (&corners)[3], const Vec3& x)
{
    Vec3 result(1, 0, 0);
    double best = std::numeric_limits<double>::infinity();
    for (int i = 0; i < 3; ++i)
    {
        int j      = (i + 1) % 3;
        Vec3 e     = corners[j] - corners[i];
        double len = e.squaredNorm();
        double f   = len > 0 ? std::clamp((x - corners[i]).dot(e) / len, 0.0, 1.0) : 0.0;
        double d   = (corners[i] + f * e - x).squaredNorm();
        if (d < best)
        {
            best      = d;
            result    = Vec3(0, 0, 0);
            result(i) = 1 - f;
            result(j) = f;
        }
    }
    return result;
}

// Ericson, Real-Time Collision Detection, 5.1.5: the corner regions, then the edge regions, else the interior. The
// edge tests skip edges of zero length. The tests compare differences of products, which lose float precision on long
// slivers, so they run in double.
vec3 Triangle::ClosestBarycentric(const vec3& x_float) const
{
    const Vec3 corners[3] = {a.cast<double>(), b.cast<double>(), c.cast<double>()};
    const Vec3& A         = corners[0];
    const Vec3& B         = corners[1];
    const Vec3& C         = corners[2];
    const Vec3 x          = x_float.cast<double>();
    Vec3 ab = B - A, ac = C - A;

    Vec3 ap   = x - A;
    double d1 = ab.dot(ap), d2 = ac.dot(ap);
    if (d1 <= 0 && d2 <= 0) return {1, 0, 0};

    Vec3 bp   = x - B;
    double d3 = ab.dot(bp), d4 = ac.dot(bp);
    if (d3 >= 0 && d4 <= d3) return {0, 1, 0};

    double vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0 && d1 > d3)
    {
        double v = d1 / (d1 - d3);
        return vec3(1 - v, v, 0);
    }

    Vec3 cp   = x - C;
    double d5 = ab.dot(cp), d6 = ac.dot(cp);
    if (d6 >= 0 && d5 <= d6) return {0, 0, 1};

    double vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0 && d2 > d6)
    {
        double w = d2 / (d2 - d6);
        return vec3(1 - w, 0, w);
    }

    double va = d3 * d6 - d5 * d4;
    if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0 && (d4 - d3) + (d5 - d6) > 0)
    {
        double w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return vec3(0, 1 - w, w);
    }

    double sum = va + vb + vc;
    double v   = vb / sum;
    double w   = vc / sum;
    Vec3 inside(1 - v - w, v, w);

    // On a sliver too thin even for double, rounding can wrongly reach the interior. Then the nearest point on the
    // edges is at least as close.
    if (va < 0 || vb < 0 || vc < 0 || !(sum > 1e-8 * ab.squaredNorm() * ac.squaredNorm()))
    {
        Vec3 edges = ClosestBarycentricOnEdges(corners, x);
        auto at    = [&](const Vec3& bary) { return bary(0) * A + bary(1) * B + bary(2) * C; };
        if (!(inside.minCoeff() >= 0) || (at(edges) - x).norm() <= (at(inside) - x).norm()) return edges.cast<float>();
    }
    return inside.cast<float>();
}

float Triangle::Distance(const vec3& x0) const
{
    return std::sqrt((x0 - InterpolateBarycentric(ClosestBarycentric(x0))).cast<double>().squaredNorm());
}

std::ostream& operator<<(std::ostream& os, const Triangle& t)
{
    os << "Triangle: " << t.a.transpose() << "," << t.b.transpose() << "," << t.c.transpose();
    return os;
}

}  // namespace Saiga
