/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */
#include "AccelerationStructure.h"

#include "saiga/core/util/assert.h"

#include "algorithm"

#include <numeric>

namespace Saiga
{
namespace AccelerationStructure
{
BruteForce::BruteForce(const std::vector<Saiga::Triangle>& triangles) : triangles(triangles) {}

RayTriangleIntersection BruteForce::getClosest(const Ray& ray) const
{
    Intersection::RayTriangleIntersection result;
    for (size_t i = 0; i < triangles.size(); ++i)
    {
        auto& tri  = triangles[i];
        auto inter = Intersection::RayTriangle(ray, tri, triangle_epsilon);
        if (inter && inter < result)
        {
            inter.triangleIndex = i;
            result              = inter;
        }
    }
    return result;
}

std::vector<RayTriangleIntersection> BruteForce::getAll(const Ray& ray) const
{
    std::vector<RayTriangleIntersection> result;
    for (size_t i = 0; i < triangles.size(); ++i)
    {
        auto& tri  = triangles[i];
        auto inter = Intersection::RayTriangle(ray, tri, triangle_epsilon);
        if (inter)
        {
            inter.triangleIndex = i;
            result.push_back(inter);
        }
    }
    return result;
}


BVH::BVH(const std::vector<Saiga::Triangle>& triangles) : order(triangles.size()), triangles(triangles)
{
    static_assert(sizeof(BVHNode) == 8 * sizeof(float), "Node size broken.");
    std::iota(order.begin(), order.end(), 0);
}

BVH::BVH(ArrayView<const vec3> vertices, ArrayView<const ivec3> faces)
    : order(faces.size()), vertices(vertices), faces(faces)
{
    std::iota(order.begin(), order.end(), 0);
}

Triangle BVH::triangleAt(int position) const
{
    if (!triangles.empty()) return triangles[position];
    return inputTriangle(order[position]);
}

Triangle BVH::inputTriangle(int index) const
{
    if (!triangles.empty()) return triangles[index];
    const ivec3& f = faces[index];
    return Triangle(vertices[f(0)], vertices[f(1)], vertices[f(2)]);
}

void BVH::orderCopies()
{
    if (triangles.empty()) return;
    std::vector<Triangle> ordered(triangles.size());
    for (size_t i = 0; i < order.size(); ++i) ordered[i] = triangles[order[i]];
    triangles = std::move(ordered);
}


RayTriangleIntersection BVH::getClosest(const Ray& ray) const
{
    Intersection::RayTriangleIntersection result;
    if (!nodes.empty()) getClosest(0, ray, result);
    return result;
}

std::vector<Intersection::RayTriangleIntersection> BVH::getAll(const Ray& ray) const
{
    std::vector<RayTriangleIntersection> result;
    if (!nodes.empty()) getAll(0, ray, result);
    return result;
}

std::pair<float, int> BVH::ClosestPoint(const vec3& p) const
{
    auto result = ClosestPoint(p, std::numeric_limits<float>::infinity());
    return {result.distance, result.triangleIndex};
}

PointTriangleQuery BVH::ClosestPoint(const vec3& p, float max_distance) const
{
    PointTriangleQuery result;
    if (!(max_distance >= 0)) return result;
    double distance_squared = double(max_distance) * max_distance;
    if (!nodes.empty()) ClosestPoint(0, p, distance_squared, result);
    if (result.valid) result.distance = sqrt(distance_squared);
    return result;
}

AABB BVH::computeBox(int start, int end) const
{
    AABB box;
    box.makeNegative();
    for (int i = start; i < end; ++i)
    {
        Triangle t = inputTriangle(order[i]);
        box.growBox(t.a);
        box.growBox(t.b);
        box.growBox(t.c);
    }

    box.min -= vec3(bvh_epsilon, bvh_epsilon, bvh_epsilon);
    box.max += vec3(bvh_epsilon, bvh_epsilon, bvh_epsilon);
    return box;
}

void BVH::getClosest(int node, const Ray& ray, Intersection::RayTriangleIntersection& result) const
{
    const BVHNode& n = nodes[node];

    float aabbT;

    // The ray missed the box
    if (!Intersection::RayAABB(ray, n.box, aabbT)) return;

    // The node is further than the closest hit
    if (aabbT > result.t) return;

    if (n._inner)
    {
        getClosest(n._left, ray, result);
        getClosest(n._right, ray, result);
    }
    else
    {
        // Leaf node -> intersect with triangles
        for (uint32_t i = n._left; i < n._right; ++i)
        {
            auto inter = Intersection::RayTriangle(ray, triangleAt(i), triangle_epsilon);
            if (inter && inter < result)
            {
                inter.triangleIndex = order[i];
                result              = inter;
            }
        }
    }
}

void BVH::getAll(int node, const Ray& ray, std::vector<Intersection::RayTriangleIntersection>& result) const
{
    const BVHNode& n = nodes[node];

    float aabbT;

    if (!Intersection::RayAABB(ray, n.box, aabbT))
    {
        // The ray missed the box
        return;
    }

    if (n._inner)
    {
        getAll(n._left, ray, result);
        getAll(n._right, ray, result);
    }
    else
    {
        // Leaf node -> intersect with triangles
        for (uint32_t i = n._left; i < n._right; ++i)
        {
            auto inter = Intersection::RayTriangle(ray, triangleAt(i), triangle_epsilon);
            if (inter)
            {
                inter.triangleIndex = order[i];
                result.push_back(inter);
            }
        }
    }
}

void BVH::ClosestPoint(int node, const vec3& p, double& distance_squared, PointTriangleQuery& result) const
{
    const BVHNode& n = nodes[node];


    if (n._inner)
    {
        auto& l = nodes[n._left];
        auto& r = nodes[n._right];

        auto ld = l.box.DistanceSquared(p);
        auto rd = r.box.DistanceSquared(p);

        // go into closest box first
        if (ld < rd)
        {
            if (ld < distance_squared)
            {
                ClosestPoint(n._left, p, distance_squared, result);
            }
            if (rd < distance_squared)
            {
                ClosestPoint(n._right, p, distance_squared, result);
            }
        }
        else
        {
            if (rd < distance_squared)
            {
                ClosestPoint(n._right, p, distance_squared, result);
            }
            if (ld < distance_squared)
            {
                ClosestPoint(n._left, p, distance_squared, result);
            }
        }
    }
    else
    {
        // Leaf node -> compute triangle distance
        for (uint32_t i = n._left; i < n._right; ++i)
        {
            Triangle tri = triangleAt(i);
            vec3 bary    = tri.ClosestBarycentric(p);
            vec3 point   = tri.InterpolateBarycentric(bary);
            double d     = (p - point).cast<double>().squaredNorm();
            if (d < distance_squared)
            {
                distance_squared     = d;
                result.valid         = true;
                result.triangleIndex = order[i];
                result.barycentric   = bary;
                result.point         = point;
            }
        }
    }
}

void ObjectMedianBVH::construct()
{
    SAIGA_ASSERT(nodes.empty(), "a BVH is built once");
    nodes.reserve(order.size());
    construct(0, order.size());
    orderCopies();
}

int ObjectMedianBVH::construct(int start, int end)
{
    int nodeid = nodes.size();
    nodes.push_back({});
    auto& node = nodes.back();

    node.box = computeBox(start, end);

    if (end - start <= leafTriangles)
    {
        // leaf node
        node._inner = 0;
        node._left  = start;
        node._right = end;
    }
    else
    {
        node._inner = 1;
        int axis    = node.box.maxDimension();
        int mid     = (start + end) / 2;
        std::nth_element(order.begin() + start, order.begin() + mid, order.begin() + end, [&](int a, int b)
                         { return inputTriangle(a).center()[axis] < inputTriangle(b).center()[axis]; });

        int l = construct(start, mid);
        int r = construct(mid, end);

        // reload node, because the reference from above might be broken
        auto& node2  = nodes[nodeid];
        node2._left  = l;
        node2._right = r;
    }

    return nodeid;
}


}  // namespace AccelerationStructure
}  // namespace Saiga
