/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "saiga/config.h"
#include "saiga/core/math/math.h"
#include "saiga/core/util/DataStructures/ArrayView.h"

#include "aabb.h"
#include "intersection.h"
#include "ray.h"
#include "triangle.h"

#include <cstdint>

namespace Saiga
{
namespace AccelerationStructure
{
using Intersection::RayTriangleIntersection;

struct PointTriangleQuery
{
    bool valid        = false;
    float distance    = std::numeric_limits<float>::infinity();
    int triangleIndex = -1;
    // Of the closest point, relative to the triangle's corners in order.
    vec3 barycentric = vec3(0, 0, 0);
    vec3 point       = vec3(0, 0, 0);

    explicit operator bool() const { return valid; }
};

/**
 * Base class for triangle acceleration structures.
 */
class SAIGA_CORE_API Base
{
   public:
    virtual ~Base() {}

    virtual RayTriangleIntersection getClosest(const Ray& ray) const          = 0;
    virtual std::vector<RayTriangleIntersection> getAll(const Ray& ray) const = 0;

    float bvh_epsilon      = 0.0001;
    float triangle_epsilon = 0.00001;
};



class SAIGA_CORE_API BruteForce : public Base
{
   public:
    BruteForce(const std::vector<Triangle>& triangles);
    virtual ~BruteForce() {}

    virtual RayTriangleIntersection getClosest(const Ray& ray) const override;
    virtual std::vector<RayTriangleIntersection> getAll(const Ray& ray) const override;

   private:
    std::vector<Triangle> triangles;
};


struct BVHNode
{
    AABB box;

    struct
    {
        uint32_t _inner : 1;
        uint32_t _left : 31;
    };
    uint32_t _right;
};

class SAIGA_CORE_API BVH : public Base
{
   public:
    BVH() {}
    BVH(const std::vector<Triangle>& triangles);
    // Reads the triangles from the mesh instead of copying them. The mesh must outlive the BVH and stay unchanged.
    BVH(ArrayView<const vec3> vertices, ArrayView<const ivec3> faces);
    virtual ~BVH() {}

    virtual void construct() = 0;


    virtual RayTriangleIntersection getClosest(const Ray& ray) const override;
    virtual std::vector<RayTriangleIntersection> getAll(const Ray& ray) const override;
    virtual std::pair<float, int> ClosestPoint(const vec3& p) const;
    // The closest point of all triangles, if one is closer than the given distance.
    virtual PointTriangleQuery ClosestPoint(const vec3& p, float max_distance) const;

   protected:
    // The index of the triangle at each position of the leaves.
    std::vector<int> order;
    // Copies of the triangles, in the order of the leaves once constructed. Empty when reading from a mesh.
    std::vector<Triangle> triangles;
    ArrayView<const vec3> vertices;
    ArrayView<const ivec3> faces;
    std::vector<BVHNode> nodes;

    Triangle triangleAt(int position) const;
    // By its index, before the copies are put into the order of the leaves.
    Triangle inputTriangle(int index) const;
    void orderCopies();

    AABB computeBox(int start, int end) const;

    // Recursive traversal
    void getClosest(int node, const Ray& ray, RayTriangleIntersection& result) const;
    void getAll(int node, const Ray& ray, std::vector<RayTriangleIntersection>& result) const;
    void ClosestPoint(int node, const vec3& p, double& distance_squared, PointTriangleQuery& result) const;
};

class SAIGA_CORE_API ObjectMedianBVH : public BVH
{
   public:
    ObjectMedianBVH() {}
    ObjectMedianBVH(const std::vector<Triangle>& triangles, int leafTriangles = 5)
        : BVH(triangles), leafTriangles(leafTriangles)
    {
        construct();
    }
    ObjectMedianBVH(ArrayView<const vec3> vertices, ArrayView<const ivec3> faces, int leafTriangles = 5)
        : BVH(vertices, faces), leafTriangles(leafTriangles)
    {
        construct();
    }
    virtual ~ObjectMedianBVH() {}

   protected:
    int leafTriangles;
    void construct() override;
    int construct(int start, int end);
};

}  // namespace AccelerationStructure
}  // namespace Saiga
