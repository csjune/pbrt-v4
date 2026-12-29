// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#ifndef PBRT_UTIL_MESH_H
#define PBRT_UTIL_MESH_H

#include <pbrt/pbrt.h>

#include <pbrt/util/containers.h>
#include <pbrt/util/error.h>
#include <pbrt/util/hash.h>
#include <pbrt/util/parallel.h>
#include <pbrt/util/pstd.h>
#include <pbrt/util/transform.h>
#include <pbrt/util/vecmath.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

namespace pbrt {

// TriangleMesh Definition
class TriangleMesh {
  public:
    // TriangleMesh Public Methods
    TriangleMesh(const Transform &renderFromObject, bool reverseOrientation,
                 std::vector<int> vertexIndices, std::vector<Point3f> p,
                 std::vector<Vector3f> S, std::vector<Normal3f> N,
                 std::vector<Point2f> uv, std::vector<int> faceIndices, Allocator alloc);

    std::string ToString() const;

    bool WritePLY(std::string filename) const;

    static void Init(Allocator alloc);

    // TriangleMesh Public Members
    int nTriangles, nVertices;
    const int *vertexIndices = nullptr;
    const Point3f *p = nullptr;
    const Normal3f *n = nullptr;
    const Vector3f *s = nullptr;
    const Point2f *uv = nullptr;
    const int *faceIndices = nullptr;
    bool reverseOrientation, transformSwapsHandedness;
};

// BilinearPatchMesh Definition
class BilinearPatchMesh {
  public:
    // BilinearPatchMesh Public Methods
    BilinearPatchMesh(const Transform &renderFromObject, bool reverseOrientation,
                      std::vector<int> vertexIndices, std::vector<Point3f> p,
                      std::vector<Normal3f> N, std::vector<Point2f> uv,
                      std::vector<int> faceIndices, PiecewiseConstant2D *imageDist,
                      Allocator alloc);

    std::string ToString() const;

    static void Init(Allocator alloc);

    // BilinearPatchMesh Public Members
    bool reverseOrientation, transformSwapsHandedness;
    int nPatches, nVertices;
    const int *vertexIndices = nullptr;
    const Point3f *p = nullptr;
    const Normal3f *n = nullptr;
    const Point2f *uv = nullptr;
    const int *faceIndices = nullptr;
    PiecewiseConstant2D *imageDistribution;
};

// HashIntPair Definition
struct HashIntPair {
    PBRT_CPU_GPU
    size_t operator()(std::pair<int, int> p) const {
        return MixBits(uint64_t(p.first) << 32 | p.second);
    };
};

struct TriQuadMesh {
    // TriQuadMesh Public Methods
    static TriQuadMesh ReadPLY(const std::string &filename);

    void ConvertToOnlyTriangles();
    void ComputeNormals();

    std::string ToString() const;

    template <typename Disp>
    TriQuadMesh DisplaceInRenderSpace(const Transform &renderFromObject, Float maxDist,
                                      Disp &&displace, const FileLoc *loc = nullptr) const {
        // The split decision uses the same rounded endpoints as the final mesh.
        // Transforming a difference can change both the longest edge and ties.
        auto dist = [&](Point3f a, Point3f b) {
            Vector3f d = renderFromObject(b) - renderFromObject(a);
            Float m = std::max(std::abs(d.x), std::max(std::abs(d.y), std::abs(d.z)));
            if (m == 0 || !std::isfinite(m))
                return m;
            // Avoid underflow or overflow when squaring extreme edge lengths.
            constexpr Float lo = sizeof(Float) == sizeof(double) ? Float(1e-150) : Float(1e-18);
            constexpr Float hi = sizeof(Float) == sizeof(double) ? Float(1e150) : Float(1e18);
            return (m >= lo && m <= hi) ? Length(d) : m * Length(d / m);
        };
        return Displace(dist, maxDist, std::forward<Disp>(displace), loc);
    }

    template <typename Dist, typename Disp>
    TriQuadMesh Displace(Dist &&dist, Float maxDist, Disp &&displace,
                         const FileLoc *loc = nullptr) const {
        if (uv.empty())
            ErrorExit(loc, "Vertex uvs are currently required by Displace(). Sorry.\n");

        // Prepare the output mesh
        TriQuadMesh outputMesh = *this;
        outputMesh.ConvertToOnlyTriangles();
        if (outputMesh.n.empty())
            outputMesh.ComputeNormals();
        std::vector<int> oldTriIndices(outputMesh.triIndices);
        outputMesh.triIndices.clear();
        std::vector<int> oldTriFaceIndices = std::move(outputMesh.triFaceIndices);
        outputMesh.triFaceIndices.clear();

        // Refine
        HashMap<std::pair<int, int>, int, HashIntPair> edgeSplit({});
        for (int i = 0; i < oldTriIndices.size() / 3; ++i) {
            outputMesh.Refine(dist, maxDist, oldTriIndices[3 * i],
                              oldTriIndices[3 * i + 1], oldTriIndices[3 * i + 2],
                              edgeSplit);
            // All triangles generated from this one inherit its face index.
            if (!oldTriFaceIndices.empty())
                outputMesh.triFaceIndices.resize(outputMesh.triIndices.size() / 3,
                                                 oldTriFaceIndices[i]);
        }

        // Displace
        displace(outputMesh.p.data(), outputMesh.n.data(), outputMesh.uv.data(),
                 outputMesh.p.size());

        outputMesh.ComputeNormals();

        return outputMesh;
    }

    std::vector<Point3f> p;
    std::vector<Normal3f> n;
    std::vector<Point2f> uv;
    std::vector<int> triIndices, quadIndices;
    // Per-face indices from the PLY file's optional "face_indices" property,
    // split to match triIndices (one per triangle) and quadIndices (one per
    // quad). Both are empty if the file doesn't provide them.
    std::vector<int> triFaceIndices, quadFaceIndices;

  private:
    // TriQuadMesh Private Methods
    template <typename Dist>
    void Refine(Dist &&distance, Float maxDist, int v0, int v1, int v2,
                HashMap<std::pair<int, int>, int, HashIntPair> &edgeSplit,
                int depth = 0) {
        constexpr int kMaxSubdivDepth = 32;
        Point3f p0 = p[v0], p1 = p[v1], p2 = p[v2];
        Float d01 = distance(p0, p1), d12 = distance(p1, p2), d20 = distance(p2, p0);

        if (depth >= kMaxSubdivDepth || !(maxDist > 0) || !std::isfinite(maxDist) ||
            !std::isfinite(d01) || !std::isfinite(d12) || !std::isfinite(d20) ||
            (d01 < maxDist && d12 < maxDist && d20 < maxDist)) {
            triIndices.push_back(v0);
            triIndices.push_back(v1);
            triIndices.push_back(v2);
            return;
        }

        // order so that the first two vertices have the longest edge
        std::array<int, 3> v;
        Float dMax;
        if (d01 > d12) {
            if (d01 > d20) {
                v = {v0, v1, v2};
                dMax = d01;
            } else {
                v = {v2, v0, v1};
                dMax = d20;
            }
        } else {
            if (d12 > d20) {
                v = {v1, v2, v0};
                dMax = d12;
            } else {
                v = {v2, v0, v1};
                dMax = d20;
            }
        }

        Point3f pMid = (p[v[0]] + p[v[1]]) / 2;
        Float da = distance(p[v[0]], pMid), db = distance(pMid, p[v[1]]);
        if (!(da < dMax && db < dMax)) {
            triIndices.push_back(v0);
            triIndices.push_back(v1);
            triIndices.push_back(v2);
            return;
        }

        // has the edge been spilt before?
        std::pair<int, int> edge(v[0], v[1]);
        if (v[0] > v[1])
            std::swap(edge.first, edge.second);

        int vmid;
        if (edgeSplit.HasKey(edge)) {
            vmid = edgeSplit[edge];
        } else {
            vmid = p.size();
            edgeSplit.Insert(edge, vmid);
            p.push_back(pMid);
            if (!n.empty()) {
                Normal3f nn = n[v[0]] + n[v[1]];
                if (LengthSquared(nn) > 0)
                    nn = Normalize(nn);
                n.push_back(nn);
            }
            if (!uv.empty())
                uv.push_back((uv[v[0]] + uv[v[1]]) / 2);
        }

        Refine(distance, maxDist, v[0], vmid, v[2], edgeSplit, depth + 1);
        Refine(distance, maxDist, vmid, v[1], v[2], edgeSplit, depth + 1);
    }
};

bool WritePLY(std::string filename, pstd::span<const int> triIndices,
              pstd::span<const int> quadIndices, pstd::span<const Point3f> p,
              pstd::span<const Normal3f> n, pstd::span<const Point2f> uv,
              pstd::span<const int> faceIndices);

}  // namespace pbrt

#endif  // PBRT_UTIL_MESH_H
