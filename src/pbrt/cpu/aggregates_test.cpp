// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <pbrt/util/colorspace.h>
#include <pbrt/cpu/aggregates.h>
#include <pbrt/materials.h>
#include <pbrt/paramdict.h>
#include <pbrt/samplers.h>
#include <pbrt/scene.h>
#include <pbrt/shapes.h>
#include <pbrt/textures.h>
#include <pbrt/util/buffercache.h>

using namespace pbrt;

// The positive quadrant only intersects face 17. All other triangles have
// identical x/y bounds but cover the other half of the square.
static void CheckDeepTraversal(bool kd) {
    constexpr int count = 80;
    std::vector<Point3f> points;
    std::vector<int> indices, faces;
    Float z = 1;
    for (int i = 0; i < count; ++i) {
        points.push_back(i == 0 ? Point3f(1, 1, z) : Point3f(-1, -1, z));
        points.push_back({1, -1, z});
        points.push_back({-1, 1, z});
        for (int j = 0; j < 3; ++j)
            indices.push_back(3 * i + j);
        faces.push_back(17 + i);
        // Middle splits isolate a single high-z triangle at each level.
        z = kd ? Float(i + 2) : z * Float(0.4375);
    }
    TriangleMesh mesh(Transform(), false, indices, points, {}, {}, {}, faces, Allocator());
    auto tris = Triangle::CreateTriangles(&mesh, Allocator());
    std::vector<SimplePrimitive> storage;
    std::vector<Primitive> primitives;
    storage.reserve(tris.size());
    for (Shape s : tris) {
        storage.emplace_back(s, nullptr);
        primitives.push_back(&storage.back());
    }
    auto check = [&](const auto &tree) {
        Ray ray({0.5f, 0.5f, kd ? Float(count + 1) : Float(0)},
                {0, 0, kd ? Float(-1) : Float(1)});
        Float t = kd ? count : 1;
        // The root's deferred sibling is the only hit. A lost entry would
        // turn both queries into misses when we unwind the deep branch.
        EXPECT_FALSE(tree.IntersectP(ray, t * Float(0.875)));
        EXPECT_FALSE(bool(tree.Intersect(ray, t * Float(0.875))));
        EXPECT_TRUE(tree.IntersectP(ray, t + 1));
        auto hit = tree.Intersect(ray, t + 1);
        ASSERT_TRUE(bool(hit));
        EXPECT_EQ(t, hit->tHit);
        EXPECT_EQ(17, hit->intr.faceIndex);

        // Reversing the quadrant admits every nearer triangle instead.
        ray.o.x = ray.o.y = -0.5f;
        auto nearHit = tree.Intersect(ray, t + 1);
        ASSERT_TRUE(bool(nearHit));
        EXPECT_EQ(17 + count - 1, nearHit->intr.faceIndex);
        EXPECT_EQ(kd ? 1 : points.back().z, nearHit->tHit);
    };
    if (kd) {
        // Equal split costs select the first interior z plane. Walking
        // down from +z puts one more child on the stack at each split.
        for (int depth : {64, 65, 75})
            check(KdTreeAggregate(primitives, 0, 0, .5f, 1, depth));
    } else
        check(BVHAggregate(primitives, 1, BVHAggregate::SplitMethod::Middle));
}

TEST(BVHAggregate, DeepMiddlePendingHit) {
    CheckDeepTraversal(false);
}

TEST(KdTreeAggregate, DeepPendingHit) {
    CheckDeepTraversal(true);
}

TEST(BVHAggregate, InstanceLeafDistanceLimit) {
    // The wider patch rounds its intersection below z. When the two centroids
    // differ, the first hit at z closes the second leaf in the binary BVH.
    const Float z = Float(1.9);
    Ray ray({0, 0, 0}, {0, 0, 1});
    Transform id;
    for (int count : {2, 17}) {
        for (Float x : {Float(1), Float(3)}) {
            BilinearPatchMesh mesh(
                id, false, {0, 1, 2, 3, 4, 5, 6, 7},
                {{-1, -1, z}, {1, -1, z}, {-1, 1, z}, {1, 1, z},
                 {-1, -3, z}, {x, -3, z}, {-1, 3, z}, {x, 3, z}},
                {}, {}, {13, 19}, nullptr, Allocator());
            auto patches = BilinearPatch::CreatePatches(&mesh, Allocator());
            SimplePrimitive a(patches[0], nullptr), b(patches[1], nullptr);
            BVHAggregate first({&a}), second({&b});
            TransformedPrimitive left(&first, &id), right(&second, &id);
            std::vector<Primitive> instances(count, &right);
            instances.front() = &left;
            // An off-axis instance gives the parent box a nonzero z range.
            Transform move = Translate({-7, 0, -1});
            TransformedPrimitive offAxis(&first, &move);
            instances.push_back(&offAxis);
            BVHAggregate bvh(std::move(instances), 1);
            auto hit = bvh.Intersect(ray, Infinity);
            ASSERT_TRUE(hit.has_value());
            EXPECT_EQ(x == 1 ? 19 : 13, hit->intr.faceIndex);

            // With no previous hit, the initial endpoint remains accessible.
            auto atLimit = bvh.Intersect(ray, z);
            ASSERT_TRUE(atLimit.has_value());
            EXPECT_EQ(19, atLimit->intr.faceIndex);
            EXPECT_LT(atLimit->tHit, z);
            EXPECT_TRUE(bvh.IntersectP(ray, z));
        }
    }
}

TEST(BVHAggregate, IdentityInstancePropagatesPositionError) {
    Transform id;
    auto *mesh = new TriangleMesh(id, false, {0, 1, 2, 1, 3, 2},
                                  {{0, 0, 1}, {1, 0, 1}, {0, 1, 1}, {1, 1, 1}},
                                  {}, {}, {}, {}, Allocator());
    auto triangles = Triangle::CreateTriangles(mesh, Allocator());
    SimplePrimitive a(triangles[0], nullptr), b(triangles[1], nullptr);
    BVHAggregate blas({&a, &b});
    TransformedPrimitive instance(&blas, &id);
    BVHAggregate tlas({&instance});
    Ray ray({.25f, .25f, 2}, {0, 0, -1});
    auto hit = tlas.Intersect(ray, 8);
    ASSERT_TRUE(bool(hit));
    // The identity ray stays fixed but the transformed hit still carries position error.
#ifdef PBRT_FLOAT_AS_DOUBLE
    constexpr Float unit = 0x1p-50;
#else
    constexpr Float unit = 0x1p-21f;
#endif
    EXPECT_EQ(1, hit->tHit);
    EXPECT_EQ(1.6875f * unit, hit->intr.pi.Error().z);
    EXPECT_TRUE(tlas.IntersectP(ray, 8));
    EXPECT_FALSE(tlas.IntersectP(ray, .5f));
}

TEST(BVHAggregate, CoincidentTriangleOrder) {
    // Both triangles overlap the ray at t=4. For sloping faces both child
    // boxes survive and the last hit wins. For planar faces the second
    // child's near distance equals tMax, so its box rejects the ray.
    for (Float slope : {Float(.5), Float(0)}) {
        std::vector<Point3f> p = {
            {-3, -1, 4 - 3 * slope}, {1, -1, 4 + slope},     {0, 2, 4},
            {-1, -1, 4 - slope},     {3, -1, 4 + 3 * slope}, {0, 2, 4}};
        TriangleMesh mesh(Transform(), false, {0, 1, 2, 3, 4, 5}, p, {}, {}, {}, {1, 2},
                          Allocator());
        auto triangles = Triangle::CreateTriangles(&mesh, Allocator());
        SimplePrimitive left(triangles[0], nullptr), right(triangles[1], nullptr);
        FloatConstantTexture alpha(1);
        GeometricPrimitive masked(triangles[0], nullptr, nullptr, {}, &alpha);
        for (Primitive firstPrimitive : {Primitive(&left), Primitive(&masked)}) {
            BVHAggregate bvh({firstPrimitive, &right}, 1);
            for (int sign : {-1, 1}) {
                Ray ray(Point3f(-sign, 0, 0), Vector3f(sign * .25f, 0, 1));
                auto hit = bvh.Intersect(ray, Infinity);
                ASSERT_TRUE(hit.has_value());
                // The initial bound must admit either primitive at the
                // endpoint. Ties after a hit still use the binary leaf order.
                EXPECT_TRUE(bvh.IntersectP(ray, 4));
                auto endpoint = bvh.Intersect(ray, 4);
                ASSERT_TRUE(endpoint.has_value());
                EXPECT_EQ(hit->intr.faceIndex, endpoint->intr.faceIndex);
                EXPECT_FALSE(bvh.IntersectP(ray, Float(3.99)));
                EXPECT_EQ(4, hit->tHit);
                int first = sign < 0 ? 2 : 1;
                EXPECT_EQ(slope ? 3 - first : first, hit->intr.faceIndex)
                    << "slope=" << slope << " sign=" << sign;
            }
        }
    }
}

TEST(BVHAggregate, ParallelPartitionKeepsTieOrder) {
    // Two coincident faces are the only ones in the left child. A single
    // front/back swap moves the last face to index zero, ahead of face 1.
    TriangleMesh mesh(
        Transform(), false, {0, 1, 2, 0, 1, 2, 3, 4, 5},
        {{-1, -1, 4}, {1, -1, 4}, {0, 2, 4}, {9, -1, 4}, {11, -1, 4}, {10, 2, 4}}, {}, {},
        {}, {1, 2, 3}, Allocator());
    auto tris = Triangle::CreateTriangles(&mesh, Allocator());
    SimplePrimitive a(tris[0], nullptr), b(tris[1], nullptr), other(tris[2], nullptr);
    std::vector<Primitive> prims(65536, &other);
    prims[1] = &a;
    prims.back() = &b;
    BVHAggregate bvh(std::move(prims), 1);
    auto hit = bvh.Intersect(Ray(Point3f(0, 0, 0), Vector3f(0, 0, 1)), Infinity);
    ASSERT_TRUE(hit.has_value());
    EXPECT_EQ(1, hit->intr.faceIndex);
}

TEST(BVHAggregate, DegenerateSiblingContributesToLeafBounds) {
    // The line's centroid matches the triangle's. They share a leaf whose
    // near distance is 3 even though the non-degenerate face begins at 4.
    TriangleMesh mesh(
        Transform(), false, {0, 1, 2, 3, 4, 5},
        {{-1, -1, 4}, {1, -1, 4}, {0, 1, 4}, {0, 0, 3}, {0, 0, 4}, {0, 0, 5}}, {}, {}, {},
        {1, 2}, Allocator());
    auto tris = Triangle::CreateTriangles(&mesh, Allocator());
    SimplePrimitive face(tris[0], nullptr), line(tris[1], nullptr);
    BVHAggregate bvh({&face, &line}, 1);
    Ray ray(Point3f(.1f, 0, 0), Vector3f(0, 0, 1));
    EXPECT_TRUE(bvh.IntersectP(ray, 4));
    auto hit = bvh.Intersect(ray, 4);
    ASSERT_TRUE(hit.has_value());
    EXPECT_EQ(1, hit->intr.faceIndex);
}

TEST(BVHAggregate, SubnormalRayCrossesSlab) {
    // The ray reaches x=0 at t=1 and the first face at t=2. Its inverse
    // x direction overflows even though both distances are finite.
    Float dx = std::numeric_limits<Float>::min() / 16;
    Ray ray(Point3f(-dx, 0, 0), Vector3f(dx, 1, 0));
    // Exercise both the leaf-only root and a tree with interior nodes.
    for (int count : {1, 128}) {
        std::vector<Point3f> p;
        std::vector<int> indices;
        for (int i = 0; i < count; ++i) {
            Float y = 2 + 4 * i;
            p.push_back({0, y, -1});
            p.push_back({1, y, 0});
            p.push_back({0, y, 1});
            for (int j = 0; j < 3; ++j)
                indices.push_back(3 * i + j);
        }
        TriangleMesh mesh(Transform(), false, indices, p, {}, {}, {}, {}, Allocator());
        auto tris = Triangle::CreateTriangles(&mesh, Allocator());
        std::vector<SimplePrimitive> storage;
        std::vector<Primitive> prims;
        storage.reserve(count);
        for (Shape shape : tris) {
            storage.emplace_back(shape, nullptr);
            prims.push_back(&storage.back());
        }
        BVHAggregate bvh(std::move(prims), 1);
        EXPECT_TRUE(storage[0].IntersectP(ray, 4));
        EXPECT_FALSE(bvh.IntersectP(ray, 1));
        EXPECT_TRUE(bvh.IntersectP(ray, 4));
        auto hit = bvh.Intersect(ray, 4);
        EXPECT_TRUE(hit.has_value());
        if (hit)
            EXPECT_EQ(2, hit->tHit);
    }
}

TEST(BVHAggregate, BilinearPatchTieOrder) {
    // A patch rejects an equal t, so the first of two overlapping patches wins.
    // Different centroids split on x. Identical centroids keep the input order.
    for (Float offset : {0.f, .5f}) {
        BilinearPatchMesh mesh(Transform(), false, {0, 1, 2, 3, 4, 5, 6, 7},
                               {{-1 - offset, -1, 0}, {1 - offset, -1, 0},
                                {-1 - offset, 1, 0}, {1 - offset, 1, 0},
                                {-1 + offset, -1, 0}, {1 + offset, -1, 0},
                                {-1 + offset, 1, 0}, {1 + offset, 1, 0}},
                               {}, {}, {13, 19}, nullptr, Allocator());
        auto patches = BilinearPatch::CreatePatches(&mesh, Allocator());
        SimplePrimitive left(patches[0], nullptr), right(patches[1], nullptr);
        BVHAggregate bvh({&left, &right});
        for (Float dx : {-.5f, .5f, 0.f, -0.f}) {
            Ray ray({-2 * dx, 0, -2}, {dx, 0, 1});
            auto hit = bvh.Intersect(ray, Infinity);
            ASSERT_TRUE(bool(hit));
            EXPECT_EQ(2, hit->tHit);
            EXPECT_EQ(offset > 0 && std::signbit(dx) ? 19 : 13, hit->intr.faceIndex);
        }
    }
}

TEST(BVHAggregate, CurveTieOrder) {
    // A curve accepts an equal t. Keep the two centerlines in the same
    // ray-normal plane so the second visited curve wins every time.
    Transform id;
    DiffuseMaterial left(nullptr, nullptr, nullptr), right(nullptr, nullptr, nullptr);
    for (Float offset : {0.f, .0625f}) {
        for (Float dx : {-.5f, .5f, 0.f, -0.f}) {
            auto common = [&](Float x) {
                Float z = -dx * x;
                Point3f cp[] = {{x, -1.5f, z}, {x, -.5f, z}, {x, .5f, z}, {x, 1.5f, z}};
                return CurveCommon(cp, .5f, .5f, CurveType::Flat, {}, &id, &id, false);
            };
            CurveCommon a = common(-offset), b = common(offset);
            Curve ca(&a, 0, 1), cb(&b, 0, 1);
            SimplePrimitive pa(&ca, &left), pb(&cb, &right);
            BVHAggregate bvh({&pa, &pb}, 1);
            Ray ray({-2 * dx, 0, -2}, Normalize(Vector3f(dx, 0, 1)));
            auto hit = bvh.Intersect(ray, Infinity);
            ASSERT_TRUE(bool(hit));
            Material expected = offset > 0 && std::signbit(dx) ? &left : &right;
            EXPECT_TRUE(hit->intr.material == expected);
        }
    }
}

TEST(BVHAggregate, MixedCurveTieOrder) {
    // Each mesh expands to two primitives. Their bounds and the flat curve
    // share a centroid, so the last declared shape wins the equal-t hit.
    const std::string header = R"(
Film "rgb" "integer xresolution" 1 "integer yresolution" 1
WorldBegin
MakeNamedMaterial "surface" "string type" "diffuse"
MakeNamedMaterial "strand" "string type" "diffuse"
)";
    const std::string mesh = R"(
NamedMaterial "surface"
Shape "trianglemesh" "integer indices" [0 1 2 0 2 1]
    "point3 P" [-1 -1 2  1 -1 2  0 1 2]
)";
    const std::string curve = R"(
NamedMaterial "strand"
Shape "curve" "string type" "flat" "float width" .5 "integer splitdepth" 0
    "point3 P" [0 -1.5 2  0 -.5 2  0 .5 2  0 1.5 2]
)";
    for (bool curveLast : {false, true}) {
        BasicScene scene;
        BasicSceneBuilder builder(&scene);
        ParseString(&builder, header + (curveLast ? mesh + curve : curve + mesh));
        scene.GetCamera();
        scene.GetSampler();
        NamedTextures textures = scene.CreateTextures();
        std::map<std::string, Material> named;
        std::vector<Material> materials;
        scene.CreateMaterials(textures, &named, &materials);
        Primitive aggregate = scene.CreateAggregate(textures, {}, {}, named, materials);
        auto hit = aggregate.Intersect(Ray({0, 0, 0}, {0, 0, 1}), Infinity);
        ASSERT_TRUE(bool(hit));
        EXPECT_EQ(2, hit->tHit);
        EXPECT_TRUE(hit->intr.material == named.at(curveLast ? "strand" : "surface"));
    }
}

TEST(BVHAggregate, CurveStateAcrossObjectDefinitions) {
    // Each object owns the curve and its subdivision parameters.
    BasicScene scene;
    BasicSceneBuilder builder(&scene);
    const std::string curve = R"(
Shape "curve" "integer splitdepth" 0 "point3 P" [0 -1.5 2  0 -.5 2  0 .5 2  0 1.5 2]
)";
    ParseString(&builder, R"(
Film "rgb" "integer xresolution" 1 "integer yresolution" 1
WorldBegin
ObjectBegin "first"
)" + curve + R"(
ObjectEnd
ObjectBegin "second"
)" + curve + "ObjectEnd\n");
    scene.GetCamera();
    scene.GetSampler();
    ASSERT_EQ(2u, scene.instanceDefinitions.size());
    for (const auto &entry : scene.instanceDefinitions) {
        const auto &definition = *entry.second;
        ASSERT_EQ(1u, definition.shapes.size());
        EXPECT_TRUE(definition.shapes[0].name == "curve");
        EXPECT_EQ(0, definition.shapes[0].parameters.GetOneInt("splitdepth", -1));
    }
}

TEST(BVHAggregate, SmallAdjacentTriangles) {
    // At unit distance the coarse axial error can exceed the projected
    // width, even though an axial ray has exactly zero transverse shear.
    const Float h = sizeof(Float) == 4 ? Float(0x1p-21) : Float(0x1p-51);
    TriangleMesh mesh(Transform(), false, {0, 1, 2, 0, 2, 3},
                      {{-h, -h, 1}, {h, -h, 1}, {h, h, 1}, {-h, h, 1}},
                      {}, {}, {}, {}, Allocator());
    auto tris = Triangle::CreateTriangles(&mesh, Allocator());
    SimplePrimitive a(tris[0], nullptr), b(tris[1], nullptr);
    FloatConstantTexture mask(1);
    GeometricPrimitive ma(tris[0], nullptr, nullptr, {}, &mask);
    GeometricPrimitive mb(tris[1], nullptr, nullptr, {}, &mask);
    BVHAggregate plain({&a, &b}), alpha({&ma, &mb});
    for (Float x : {-h / 2, Float(0), h / 2}) {
        Ray ray({x, 0, 0}, {0, 0, 1});
        EXPECT_EQ(x >= 0, a.IntersectP(ray, 2));
        EXPECT_EQ(x <= 0, b.IntersectP(ray, 2));
        for (const BVHAggregate *bvh : {&plain, &alpha}) {
            EXPECT_TRUE(bvh->IntersectP(ray, 2));
            EXPECT_FALSE(bvh->IntersectP(ray, .5f));
            auto hit = bvh->Intersect(ray, 2);
            ASSERT_TRUE(hit.has_value());
            EXPECT_EQ(1, hit->tHit);
            for (Float z : {Float(-1), Float(1)}) {
                Vector3f d(0, 0, z);
                EXPECT_FALSE(bvh->IntersectP(Ray({x, 0, 1}, d), 2));
                EXPECT_FALSE(bvh->IntersectP(hit->intr.SpawnRay(d), 2));
            }
        }
    }
}

TEST(BVHAggregate, LargeCoincidentLeafKeepsLastFace) {
    // The root swaps the first and last elements. All 65534 faces
    // in the right child then have one centroid and must stay one leaf.
    TriangleMesh mesh(
        Transform(), false, {0, 1, 2, 3, 4, 5, 3, 4, 5},
        {{-1, -1, 4}, {1, -1, 4}, {0, 2, 4}, {9, -1, 4}, {11, -1, 4}, {10, 2, 4}}, {}, {},
        {}, {1, 2, 3}, Allocator());
    auto tris = Triangle::CreateTriangles(&mesh, Allocator());
    SimplePrimitive left(tris[0], nullptr), right(tris[1], nullptr), last(tris[2], nullptr);
    std::vector<Primitive> prims(65536, &right);
    prims[0] = &last;
    prims[1] = prims.back() = &left;
    BVHAggregate bvh(std::move(prims), 1);
    for (int sign : {-1, 1}) {
        Ray ray(Point3f(10 - sign, 0, 0), Vector3f(sign * .25f, 0, 1));
        auto hit = bvh.Intersect(ray, 4);
        ASSERT_TRUE(hit.has_value());
        EXPECT_EQ(3, hit->intr.faceIndex);
    }
}

TEST(BVHAggregate, OverflowingSplitCosts) {
    // Distinct, finite bounds with unrepresentable surface areas. Building
    // the hierarchy must still terminate and retain the ordinary marker.
    const Float s = sizeof(Float) == 4 ? Float(0x1p80) : Float(0x1p560);
    TriangleMesh mesh(Transform(), false, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11},
                      {{-1, -1, 2}, {1, -1, 2}, {0, 1, 2},
                       {s, 0, 2}, {2 * s, 0, 2}, {s, s, 2},
                       {3 * s, 0, 2}, {4 * s, 0, 2}, {3 * s, s, 2},
                       {5 * s, 0, 2}, {6 * s, 0, 2}, {5 * s, s, 2}},
                      {}, {}, {}, {}, Allocator());
    auto tris = Triangle::CreateTriangles(&mesh, Allocator());
    SimplePrimitive a(tris[0], nullptr), b(tris[1], nullptr);
    SimplePrimitive c(tris[2], nullptr), d(tris[3], nullptr);
    Ray ray({0, 0, 0}, {0, 0, 1});
    for (auto method : {BVHAggregate::SplitMethod::SAH, BVHAggregate::SplitMethod::HLBVH}) {
        BVHAggregate bvh({&a, &b, &c, &d}, 1, method);
        auto hit = bvh.Intersect(ray, 3);
        EXPECT_TRUE(bool(hit));
        if (hit)
            EXPECT_EQ(2, hit->tHit);
        EXPECT_TRUE(bvh.IntersectP(ray, 3));
        EXPECT_FALSE(bvh.IntersectP(ray, 1));
    }
}

TEST(BVHAggregate, ExtremeTriangleCoordinates) {
    Float large = sizeof(Float) == 4 ? Float(0x1p80) : Float(0x1p560);
    for (Float s : {Float(1), large, 1 / large}) {
        // Vary the transverse scales together and independently.
        for (Float z : {Float(1), s}) {
            TriangleMesh mesh(Transform(), false, {0, 1, 2},
                              {{-s, 2 * s, -z}, {s, 2 * s, -z}, {0, 2 * s, z}},
                              {}, {}, {}, {}, Allocator());
            auto tris = Triangle::CreateTriangles(&mesh, Allocator());
            SimplePrimitive tri(tris[0], nullptr);
            BVHAggregate bvh({&tri});
            FloatConstantTexture mask(1);
            GeometricPrimitive masked(tris[0], nullptr, nullptr, {}, &mask);
            BVHAggregate alpha({&masked});
            Ray ray({0, 0, 0}, {0, s, 0});
            for (Primitive prim : {Primitive(&tri), Primitive(&bvh), Primitive(&alpha)}) {
                EXPECT_FALSE(prim.IntersectP(ray, 1));
                EXPECT_FALSE(prim.IntersectP(Ray({2 * s, 0, 0}, ray.d), 3));
                EXPECT_TRUE(prim.IntersectP(ray, 3));
                auto hit = prim.Intersect(ray, 3);
                ASSERT_TRUE(hit.has_value());
                EXPECT_EQ(2, hit->tHit);
                EXPECT_EQ(Normal3f(0, -1, 0), hit->intr.n);
                EXPECT_EQ(hit->intr.n, hit->intr.shading.n);
            }
        }
    }
}

TEST(BVHAggregate, TinyObliqueTarget) {
    // Translation erases the transverse width at the two smaller scales.
    int power = sizeof(Float) == 4 ? 22 : 51;
    for (int extra : {0, 4, 32}) {
        Float h = std::ldexp(Float(1), -power - extra);
        Point3f a(-h, -h, 2), b(h, -h, 2), c(0, h, 2);
        Ray ray({0, -1, 0}, {0, 1, 2});
        auto hit = IntersectTriangle(ray, 1, a, b, c);
        ASSERT_TRUE(hit.has_value());
        EXPECT_EQ(1, hit->t);
        EXPECT_EQ(.5f, hit->b2);
        EXPECT_FALSE(IntersectTriangle(ray, 2, Point3f(-h, h, 2), Point3f(h, h, 2),
                                       Point3f(0, 2 * h, 2)));
        TriangleMesh mesh(Transform(), false, {0, 1, 2}, {a, b, c}, {}, {}, {}, {}, Allocator());
        auto triangles = Triangle::CreateTriangles(&mesh, Allocator());
        SimplePrimitive plain(triangles[0], nullptr);
        FloatConstantTexture mask(1);
        GeometricPrimitive alpha(triangles[0], nullptr, nullptr, {}, &mask);
        for (Primitive prim : {Primitive(&plain), Primitive(&alpha)}) {
            BVHAggregate bvh({prim});
            EXPECT_TRUE(bvh.IntersectP(ray, 1));
            EXPECT_FALSE(bvh.IntersectP(ray, NextFloatDown(Float(1))));
            EXPECT_FALSE(bvh.IntersectP(Ray({h, -1, 0}, ray.d), 1));
            auto si = bvh.Intersect(ray, 1);
            ASSERT_TRUE(si.has_value());
            EXPECT_EQ(1, si->tHit);
        }
    }
}

TEST(BVHAggregate, SharedEdgeSplitOrder) {
    // The first two faces share only a diagonal. Off-axis faces force the
    // equal-count split and the kd-tree edge sort past their small ranges.
    std::vector<Point3f> points = {{-1, -1, 4}, {1, -1, 4}, {1, 1, 4}, {-1, 1, 4}};
    std::vector<int> indices = {0, 1, 2, 0, 2, 3};
    for (int x = 4; x <= 10; ++x) {
        for (int d = -1; d <= 1; ++d) {
            indices.push_back(int(points.size()));
            points.emplace_back(x + d, d == 0 ? 1 : -1, 4);
        }
    }
    TriangleMesh mesh(Transform(), false, indices, points, {}, {}, {},
                      {1, 2, 3, 4, 5, 6, 7, 8, 9}, Allocator());
    auto triangles = Triangle::CreateTriangles(&mesh, Allocator());
    std::vector<SimplePrimitive> storage;
    for (Shape s : triangles) storage.emplace_back(s, nullptr);
    std::vector<Primitive> prims;
    for (auto &p : storage) prims.push_back(&p);
    // Both faces intersect the diagonal at t = 4. Equal centroids and
    // equal start edges have no prescribed order in nth_element and sort.
    // Exchanging just these faces leaves all split keys unchanged, so the
    // selected input slot must stay the same and its face ID must change.
    int bvhFace = 0, kdFace = 0;
    for (bool reverse : {false, true}) {
        if (reverse)
            std::swap(prims[0], prims[1]);
        BVHAggregate bvh({prims[0], prims[1], prims[2], prims[3]}, 1,
                         BVHAggregate::SplitMethod::EqualCounts);
        KdTreeAggregate kd(prims);
        auto check = [&](Primitive tree, int &diagonal) {
            for (Float x : {-.25f, 0.f, .25f}) {
                Ray ray({x, 0, 0}, {0, 0, 1});
                EXPECT_FALSE(tree.IntersectP(ray, NextFloatDown(Float(4))));
                EXPECT_TRUE(tree.IntersectP(ray, 4));
                auto hit = tree.Intersect(ray, Infinity);
                ASSERT_TRUE(hit.has_value());
                EXPECT_EQ(4, hit->tHit);
                int face = hit->intr.faceIndex;
                if (x != 0)
                    EXPECT_EQ(x < 0 ? 2 : 1, face);
                else if (reverse)
                    EXPECT_EQ(3 - diagonal, face);
                else {
                    ASSERT_TRUE(face == 1 || face == 2);
                    diagonal = face;
                }
            }
        };
        check(&bvh, bvhFace);
        check(&kd, kdFace);
    }
}

TEST(BVHAggregate, HLBVHUpperSplitOrdersTwoTreelets) {
    // The highest differing Morton bit orders these triangles by y. The
    // treelet centroids span more in x, so the upper SAH must split by x.
    TriangleMesh mesh(Transform(), false, {0, 1, 2, 3, 4, 5},
                      {{-2, -1, 4}, {1, -1, 4}, {-.5f, 1.5f, 4},
                       {-1, -1.5f, 4}, {2, -1.5f, 4}, {.5f, 1, 4}},
                      {}, {}, {}, {31, 41}, Allocator());
    auto faces = Triangle::CreateTriangles(&mesh, Allocator());
    SimplePrimitive left(faces[0], nullptr), right(faces[1], nullptr);
    for (int limit : {1, 255})
        for (bool reverse : {false, true}) {
            std::vector<Primitive> prims = {&left, &right};
            if (reverse)
                std::swap(prims[0], prims[1]);
            BVHAggregate tree(prims, limit, BVHAggregate::SplitMethod::HLBVH);
            for (Float dx : {0.f, 1.f, -1.f}) {
                Ray ray({-dx, 0, 0}, {.25f * dx, 0, 1});
                auto hit = tree.Intersect(ray, Infinity);
                ASSERT_TRUE(hit.has_value());
                EXPECT_EQ(4, hit->tHit);
                EXPECT_EQ(dx < 0 ? 41 : 31, hit->intr.faceIndex);
                EXPECT_FALSE(tree.IntersectP(ray, NextFloatDown(Float(4))));
            }
        }
}

TEST(BVHAggregate, HLBVHUpperSplitComparesNormalizedCosts) {
    // The two raw costs differ by one binary32 ULP. Normalization ties
    // them in binary32 (the first split wins) but keeps them apart in binary64.
    TriangleMesh mesh(Transform(), false, {0, 1, 2, 3, 4, 5, 6, 7, 8},
                      {{-2.375f, -2, 4}, {1.625f, -2, 4}, {-.375f, 2, 4},
                       {-2, -2.625f, 4}, {2, -2.625f, 4}, {0, 1.375f, 4},
                       {-1.625f, -2, 4}, {2.3750005f, -2, 4}, {.375f, 2, 4}},
                      {}, {}, {}, {31, 41, 51}, Allocator());
    auto faces = Triangle::CreateTriangles(&mesh, Allocator());
    SimplePrimitive a(faces[0], nullptr), b(faces[1], nullptr), c(faces[2], nullptr);
    BVHAggregate tree({&a, &b, &c}, 1, BVHAggregate::SplitMethod::HLBVH);
    auto hit = tree.Intersect(Ray({0, 0, 0}, {0, 0, 1}), Infinity);
    ASSERT_TRUE(hit.has_value());
    EXPECT_EQ(4, hit->tHit);
    EXPECT_EQ(sizeof(Float) == 4 ? 31 : 41, hit->intr.faceIndex);
}

TEST(BVHAggregate, LargeShuffledGridPreservesEveryFace) {
    // A permutation of the grid crosses both Morton treelet boundaries
    // and the quantized cells of the lower treelets.
    constexpr int width = 128, count = width * 64;
    std::vector<Point3f> points;
    std::vector<int> indices, faces;
    for (int i = 0; i < count; ++i) {
        int cell = (i * 4051 + 17) % count;
        Float x = cell % width, y = cell / width;
        points.emplace_back(x, y, 4);
        points.emplace_back(x + .5f, y, 4);
        points.emplace_back(x, y + .5f, 4);
        for (int j = 0; j < 3; ++j)
            indices.push_back(3 * i + j);
        faces.push_back(cell + 1);
    }
    TriangleMesh mesh(Transform(), false, indices, points, {}, {}, {}, faces, Allocator());
    auto triangles = Triangle::CreateTriangles(&mesh, Allocator());
    std::vector<SimplePrimitive> storage;
    for (Shape s : triangles)
        storage.emplace_back(s, nullptr);
    std::vector<Primitive> prims;
    for (auto &p : storage)
        prims.push_back(&p);
    for (auto method : {BVHAggregate::SplitMethod::SAH, BVHAggregate::SplitMethod::HLBVH}) {
        BVHAggregate tree(prims, 4, method);
        EXPECT_EQ(Bounds3f({0, 0, 4}, {127.5f, 63.5f, 4}), tree.Bounds());
        for (int i = 0; i < count; ++i) {
            Ray ray({i % width + .125f, i / width + .125f, 0}, {0, 0, 1});
            auto hit = tree.Intersect(ray, 4);
            ASSERT_TRUE(hit.has_value()) << i;
            ASSERT_EQ(i + 1, hit->intr.faceIndex);
            ASSERT_EQ(4, hit->tHit);
            ASSERT_FALSE(tree.IntersectP(ray, NextFloatDown(Float(4))));
        }
    }
}

TEST(Accelerator, FactoriesMatchBruteForce) {
    // Three depths overlap in projection. Vary both the split method and
    // the direction of traversal through the overlapping bounding boxes.
    std::vector<Transform> forward, inverse;
    for (Float z : {7.f, 3.f, 11.f})
        for (Float x : {-4.f, 4.f, 0.f}) {
            forward.push_back(Translate({x, 0, z}));
            inverse.push_back(Inverse(forward.back()));
        }
    std::vector<Sphere> spheres;
    for (size_t i = 0; i < forward.size(); ++i)
        spheres.emplace_back(&forward[i], &inverse[i], false, 1, -1, 1, 360);
    std::vector<SimplePrimitive> storage;
    for (Sphere &s : spheres)
        storage.emplace_back(&s, nullptr);
    std::vector<Primitive> prims;
    for (auto &p : storage)
        prims.push_back(&p);
    for (std::string method : {"sah", "hlbvh", "middle", "equal", "kdtree"}) {
        bool kd = method == "kdtree";
        ParsedParameter split(FileLoc{}), limit(FileLoc{});
        split.type = "string";
        split.name = "splitmethod";
        split.AddString(method);
        limit.type = "integer";
        limit.name = kd ? "maxprims" : "maxnodeprims";
        limit.AddInt(1);
        ParsedParameterVector params;
        if (!kd)
            params.push_back(&split);
        params.push_back(&limit);
        ParameterDictionary dict(params, RGBColorSpace::sRGB);
        Primitive tree = CreateAccelerator(kd ? "kdtree" : "bvh", prims, dict);
        EXPECT_EQ(kd, tree.Is<KdTreeAggregate>());
        EXPECT_EQ(!kd, tree.Is<BVHAggregate>());
        EXPECT_TRUE(limit.lookedUp);
        EXPECT_EQ(!kd, split.lookedUp);
        EXPECT_EQ(Bounds3f({-5, -1, 2}, {5, 1, 12}), tree.Bounds());
        for (Float z : {0.f, 5.f, 14.f})
            for (Float dz : {1.f, -1.f})
                for (int i = -11; i <= 11; ++i) {
                    Ray ray({i * .5f, .25f, z}, {0, 0, dz});
                    Float nearest = Infinity;
                    for (Primitive p : prims)
                        if (auto hit = p.Intersect(ray, Infinity))
                            nearest = std::min(nearest, hit->tHit);
                    for (Float tMax : {Float(1), Float(4), Infinity}) {
                        bool expected = nearest != Infinity && nearest <= tMax;
                        EXPECT_EQ(expected, tree.IntersectP(ray, tMax)) << method;
                        auto hit = tree.Intersect(ray, tMax);
                        EXPECT_EQ(expected, hit.has_value()) << method;
                        if (hit)
                            EXPECT_EQ(nearest, hit->tHit) << method;
                    }
                }
        if (kd)
            delete tree.Cast<KdTreeAggregate>();
        else
            delete tree.Cast<BVHAggregate>();
    }
}

TEST(GeometricPrimitive, NonAdvancingAlphaTerminates) {
    // A triangle at z = denorm_min() hits at t > 0 with barycentrics (0.25, 0.25, 0.5),
    // whose interpolated pHit.z and pError.z round to 0 so SpawnRay returns (0, 0, 0)
    // without advancing along +z.
    const Float eps = std::numeric_limits<Float>::denorm_min();
    TriangleMesh mesh(Transform(), false, {0, 1, 2},
                      {{-1, -1, eps}, {1, -1, eps}, {0, 1, eps}}, {}, {}, {}, {},
                      Allocator());
    auto tris = Triangle::CreateTriangles(&mesh, Allocator());
    FloatConstantTexture zeroAlpha(0);
    GeometricPrimitive prim(tris[0], nullptr, nullptr, {}, &zeroAlpha);
    Ray ray(Point3f(0, 0, -1), Vector3f(0, 0, 1));
    EXPECT_FALSE(prim.Intersect(ray, Infinity).has_value());
    EXPECT_FALSE(prim.IntersectP(ray, Infinity));
}

TEST(GeometricPrimitive, NaNAlphaIsOpaque) {
    // Build 9 triangles so both GeometricPrimitive and SIMD/multi-primitive aggregates
    // evaluate NaN alpha and treat it as opaque (since !(NaN < 1)).
    std::vector<Point3f> points;
    std::vector<int> indices, faces;
    for (int i = 0; i < 9; ++i) {
        Float x = Float(i * 4);
        points.push_back({x - 1, -1, 2});
        points.push_back({x + 1, -1, 2});
        points.push_back({x, 1, 2});
        indices.push_back(3 * i);
        indices.push_back(3 * i + 1);
        indices.push_back(3 * i + 2);
        faces.push_back(i + 1);
    }
    TriangleMesh mesh(Transform(), false, indices, points, {}, {}, {}, faces,
                      Allocator());
    auto tris = Triangle::CreateTriangles(&mesh, Allocator());
    FloatConstantTexture nanAlpha(std::numeric_limits<Float>::quiet_NaN());
    std::vector<GeometricPrimitive> storage;
    std::vector<Primitive> prims;
    storage.reserve(tris.size());
    for (Shape s : tris) {
        storage.emplace_back(s, nullptr, nullptr, MediumInterface(), &nanAlpha);
        prims.push_back(&storage.back());
    }
    BVHAggregate bvh(prims, 1);
    KdTreeAggregate kd(prims);
    for (int i = 0; i < 9; ++i) {
        Ray ray(Point3f(Float(i * 4), 0, 0), Vector3f(0, 0, 1));
        auto h0 = storage[i].Intersect(ray, Infinity);
        ASSERT_TRUE(h0.has_value()) << i;
        EXPECT_EQ(2, h0->tHit);
        EXPECT_TRUE(storage[i].IntersectP(ray, Infinity));

        auto hb = bvh.Intersect(ray, Infinity);
        ASSERT_TRUE(hb.has_value()) << i;
        EXPECT_EQ(2, hb->tHit);
        EXPECT_TRUE(bvh.IntersectP(ray, Infinity));

        auto hk = kd.Intersect(ray, Infinity);
        ASSERT_TRUE(hk.has_value()) << i;
        EXPECT_EQ(2, hk->tHit);
        EXPECT_TRUE(kd.IntersectP(ray, Infinity));
    }
}
