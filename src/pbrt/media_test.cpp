// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#include <gtest/gtest.h>

#include <pbrt/pbrt.h>

#include <pbrt/media.h>
#include <pbrt/util/rng.h>
#include <pbrt/util/sampling.h>
#include <pbrt/util/spectrum.h>
#include <pbrt/util/transform.h>

#include <nanovdb/util/GridBuilder.h>

#include <algorithm>
#include <cmath>
#include <limits>

using namespace pbrt;

TEST(Majorant, TransparentFirstWavelength) {
    // The first wavelength cannot trigger a collision, but the others still
    // attenuate. With both coefficients linear from 0 to 1 over 400-800 nm,
    // the i-th sampled wavelength has extinction 2*i/NSpectrumSamples.
    SampledWavelengths lambda = SampledWavelengths::SampleUniform(0, 400, 800);
    const Float nm[] = {400, 800}, values[] = {0, 1};
    PiecewiseLinearSpectrum coefficient(nm, values);
    ConstantSpectrum black(0);
    Float density[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    SampledGrid<Float> grid(density, 2, 2, 2, Allocator());
    SampledGrid<Float> le({1.f}, 1, 1, 1, Allocator());
    Transform transform = Translate(Vector3f(3, 0, 0)) * Scale(-2, 1, 1);
    GridMedium medium(Bounds3f(Point3f(0, 0, 0), Point3f(1, 1, 1)), transform,
                      &coefficient, &coefficient, 1, 0, std::move(grid), {}, 1, 0,
                      &black, std::move(le), Allocator());

    // The transformed grid occupies x in [1, 3]. Trace from both sides with
    // non-unit directions, stopping before, inside and beyond the grid.
    for (int sign : {-1, 1}) {
        Ray ray(Point3f(2 - 2 * sign, .5f, .5f), Vector3f(4 * sign, 0, 0), 0, &medium);
        auto check = [&](Float tMax, Float distance) {
            RNG rng, initial = rng;
            auto collision = [](Point3f, MediumProperties, SampledSpectrum, SampledSpectrum) {
                ADD_FAILURE() << "Unexpected collision at a transparent wavelength";
                return false;
            };
            SampledSpectrum tr = SampleT_maj(ray, tMax, .25f, rng, lambda, collision);
            EXPECT_EQ(rng - initial, 0);
            EXPECT_EQ(tr[0], 1);
            for (int i = 1; i < NSpectrumSamples; ++i) {
                Float expected = std::exp(-distance * (2 * i) / NSpectrumSamples);
                // Allow the FastExp approximation in each of 16 grid cells.
                EXPECT_NEAR(tr[i], expected, expected * .005f)
                    << "direction=" << sign << " tMax=" << tMax << " wavelength=" << i;
            }
        };
        check(.125f, 0);
        check(.6f, 1.4f);
        check(1, 2);
    }
}

TEST(HenyeyGreenstein, SamplingMatch) {
    RNG rng;
    for (float g = -.75; g <= 0.75; g += 0.25) {
        HGPhaseFunction hg(g);
        for (int i = 0; i < 100; ++i) {
            Vector3f wo =
                SampleUniformSphere({rng.Uniform<Float>(), rng.Uniform<Float>()});
            Point2f u{rng.Uniform<Float>(), rng.Uniform<Float>()};
            auto ps = hg.Sample_p(wo, u);
            EXPECT_TRUE(ps.has_value());
            // Phase function is normalized, and the sampling method should be
            // exact.
            EXPECT_EQ(ps->p, ps->pdf);
            EXPECT_NEAR(ps->p, hg.p(wo, ps->wi), 1e-4f) << "Failure with g = " << g;
        }
    }
}

TEST(HenyeyGreenstein, SamplingOrientationForward) {
    HGPhaseFunction hg(0.95);
    Vector3f wo(-1, 0, 0);
    int nForward = 0, nBackward = 0;
    for (Point2f u : Uniform2D(100)) {
        auto ps = hg.Sample_p(wo, u);
        EXPECT_TRUE(ps.has_value());
        if (ps->wi.x > 0)
            ++nForward;
        else
            ++nBackward;
    }
    // With g = 0.95, almost all of the samples should have wi.x > 0.
    EXPECT_GE(nForward, 10 * nBackward);
}

TEST(HenyeyGreenstein, SamplingOrientationBackward) {
    HGPhaseFunction hg(-0.95);
    Vector3f wo(-1, 0, 0);
    int nForward = 0, nBackward = 0;
    for (Point2f u : Uniform2D(100)) {
        auto ps = hg.Sample_p(wo, u);
        EXPECT_TRUE(ps.has_value());
        if (ps->wi.x > 0)
            ++nForward;
        else
            ++nBackward;
    }
    // With g = -0.95, almost all of the samples should have wi.x < 0.
    EXPECT_GE(nBackward, 10 * nForward);
}

TEST(HenyeyGreenstein, Normalized) {
    RNG rng;
    for (float g = -.75; g <= 0.75; g += 0.25) {
        HGPhaseFunction hg(g);
        Vector3f wo = SampleUniformSphere({rng.Uniform<Float>(), rng.Uniform<Float>()});
        Float sum = 0;
        int sqrtSamples = 64;
        int nSamples = sqrtSamples * sqrtSamples;
        for (Point2f u : Stratified2D(sqrtSamples, sqrtSamples)) {
            Vector3f wi = SampleUniformSphere(u);
            sum += hg.p(wo, wi);
        }
        // Phase function should integrate to 1/4pi.
        EXPECT_NEAR(sum / nSamples, 1. / (4. * Pi), 1e-3f);
    }
}

TEST(HenyeyGreenstein, g) {
    RNG rng;
    for (float g = -.75; g <= 0.75; g += 0.25) {
        HGPhaseFunction hg(g);
        Vector3f wo = SampleUniformSphere({rng.Uniform<Float>(), rng.Uniform<Float>()});
        Float sum = 0;
        int sqrtSamples = 64;
        int nSamples = sqrtSamples * sqrtSamples;
        for (Point2f u : Stratified2D(sqrtSamples, sqrtSamples)) {
            Vector3f wi = SampleUniformSphere(u);
            // Negate dot to match direction convention
            sum += hg.p(wo, wi) * -Dot(wo, wi);
        }
        Float gEst = sum / (nSamples * UniformSpherePDF());
        EXPECT_NEAR(g, gEst, .01);
    }
}

namespace {

void ApplyAffineMapToGrid(nanovdb::GridHandle<NanoVDBBuffer> &handle,
                          const double mat[9], const double invMat[9],
                          const double vec[3]) {
    auto *grid = handle.grid<float>();
    ASSERT_NE(grid, nullptr);
    auto *gd = reinterpret_cast<nanovdb::GridData *>(grid);
    for (int i = 0; i < 9; ++i) {
        gd->mMap.mMatD[i] = mat[i];
        gd->mMap.mMatF[i] = float(mat[i]);
        gd->mMap.mInvMatD[i] = invMat[i];
        gd->mMap.mInvMatF[i] = float(invMat[i]);
    }
    for (int i = 0; i < 3; ++i) {
        gd->mMap.mVecD[i] = vec[i];
        gd->mMap.mVecF[i] = float(vec[i]);
    }
    gd->mMap.mTaperD = 1.0;
    gd->mMap.mTaperF = 1.0f;

    auto ibox = grid->indexBBox();
    const double ix[2] = {double(ibox.min()[0]), double(ibox.max()[0])};
    const double iy[2] = {double(ibox.min()[1]), double(ibox.max()[1])};
    const double iz[2] = {double(ibox.min()[2]), double(ibox.max()[2])};
    nanovdb::Vec3R wMin(std::numeric_limits<double>::infinity());
    nanovdb::Vec3R wMax(-std::numeric_limits<double>::infinity());
    for (int corner = 0; corner < 8; ++corner) {
        nanovdb::Vec3R wp = grid->indexToWorld(
            nanovdb::Vec3R(ix[corner & 1], iy[(corner >> 1) & 1], iz[(corner >> 2) & 1]));
        for (int k = 0; k < 3; ++k) {
            wMin[k] = std::min(wMin[k], wp[k]);
            wMax[k] = std::max(wMax[k], wp[k]);
        }
    }
    gd->mWorldBBox = nanovdb::BBox<nanovdb::Vec3R>(wMin, wMax);
}

void CheckNanoVDBMajorant(const char *label, const double mat[9], const double invMat[9],
                          const double vec[3]) {
    nanovdb::GridBuilder<float> builder(0.f);
    builder.setGridClass(nanovdb::GridClass::FogVolume);
    auto acc = builder.getAccessor();
    acc.setValue(nanovdb::Coord(0, 0, 0), 0.5f);
    acc.setValue(nanovdb::Coord(1, 2, 3), 5.0f);
    acc.setValue(nanovdb::Coord(6, 1, 5), 7.0f);
    acc.setValue(nanovdb::Coord(0, 7, 0), 3.0f);
    acc.setValue(nanovdb::Coord(7, 7, 7), 8.0f);
    auto handle = builder.getHandle<nanovdb::AbsDiff, NanoVDBBuffer>(
        1.0, nanovdb::Vec3d(0, 0, 0), "density");
    ApplyAffineMapToGrid(handle, mat, invMat, vec);

    ConstantSpectrum sa(1.f), ss(1.f);
    NanoVDBMedium nvdb(Transform(), &sa, &ss, 1.f, 0.f, std::move(handle), {}, 0.f, 0.f,
                       1.f, Allocator());
    Bounds3f b;
    for (int corner = 0; corner < 8; ++corner) {
        double ix = (corner & 1) ? 7.0 : 0.0;
        double iy = (corner & 2) ? 7.0 : 0.0;
        double iz = (corner & 4) ? 7.0 : 0.0;
        b = Union(b, Point3f(mat[0] * ix + mat[1] * iy + mat[2] * iz + vec[0],
                             mat[3] * ix + mat[4] * iy + mat[5] * iz + vec[1],
                             mat[6] * ix + mat[7] * iy + mat[8] * iz + vec[2]));
    }
    SampledWavelengths lambda = SampledWavelengths::SampleVisible(.5f);

    Float maxMaj = 0;
    const int nGrid = 7;
    auto checkRay = [&](Point3f o, Vector3f d) {
        Ray ray(o, Normalize(d), 0.f, &nvdb);
        DDAMajorantIterator iter = nvdb.SampleRay(ray, 100.f, lambda);
        while (auto seg = iter.Next()) {
            maxMaj = std::max(maxMaj, seg->sigma_maj[0]);
            for (int s = 0; s <= 12; ++s) {
                Float t = Lerp(Float(s) / 12.f, seg->tMin, seg->tMax);
                Point3f p = ray(t);
                MediumProperties mp = nvdb.SamplePoint(p, lambda);
                Float sigma_t = mp.sigma_a[0] + mp.sigma_s[0];
                EXPECT_LE(sigma_t, seg->sigma_maj[0] * (1.f + 1e-5f) + 1e-6f)
                    << label << " at p=" << p << " sigma_t=" << sigma_t
                    << " sigma_maj=" << seg->sigma_maj[0];
            }
        }
    };

    for (int i = 0; i < nGrid; ++i) {
        Float u = (Float(i) + 0.5f) / nGrid;
        for (int j = 0; j < nGrid; ++j) {
            Float v = (Float(j) + 0.5f) / nGrid;
            checkRay(Point3f(b.pMin.x - 1, Lerp(u, b.pMin.y, b.pMax.y),
                             Lerp(v, b.pMin.z, b.pMax.z)),
                     Vector3f(1, 0, 0));
            checkRay(Point3f(Lerp(u, b.pMin.x, b.pMax.x), b.pMin.y - 1,
                             Lerp(v, b.pMin.z, b.pMax.z)),
                     Vector3f(0, 1, 0));
            checkRay(Point3f(Lerp(u, b.pMin.x, b.pMax.x), Lerp(v, b.pMin.y, b.pMax.y),
                             b.pMin.z - 1),
                     Vector3f(0, 0, 1));
        }
    }
    // Also shoot rays directly through the known peak voxels.
    const nanovdb::Coord peaks[4] = {{1, 2, 3}, {6, 1, 5}, {0, 7, 0}, {7, 7, 7}};
    for (auto c : peaks) {
        Point3f wp(mat[0] * c[0] + mat[1] * c[1] + mat[2] * c[2] + vec[0],
                   mat[3] * c[0] + mat[4] * c[1] + mat[5] * c[2] + vec[1],
                   mat[6] * c[0] + mat[7] * c[1] + mat[8] * c[2] + vec[2]);
        checkRay(wp - Vector3f(5, 3, 2), Vector3f(5, 3, 2));
        checkRay(wp - Vector3f(1, 0, 0), Vector3f(1, 0, 0));
    }
    EXPECT_GE(maxMaj, 15.9f) << label;
}

}  // namespace

TEST(NanoVDBMedium, MajorantGridRotatedAndNegativeScale) {
    // Case A: Negative uniform scale (reflection)
    const double negMat[9] = {-0.5, 0.0, 0.0, 0.0, -0.5, 0.0, 0.0, 0.0, -0.5};
    const double negInv[9] = {-2.0, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, -2.0};
    const double negVec[3] = {4.0, 4.0, 4.0};
    CheckNanoVDBMajorant("negative-scale", negMat, negInv, negVec);

    // Case B: 45-deg Z rotation + negative Z scale
    const double c = std::sqrt(0.5);
    const double s = c;
    const double rotMat[9] = {0.5 * c, -0.5 * s, 0.0, 0.5 * s, 0.5 * c, 0.0, 0.0, 0.0,
                              -0.5};
    const double rotInv[9] = {2.0 * c, 2.0 * s, 0.0, -2.0 * s, 2.0 * c, 0.0, 0.0, 0.0,
                              -2.0};
    const double rotVec[3] = {1.0, -2.0, 5.0};
    CheckNanoVDBMajorant("rotated-neg-z", rotMat, rotInv, rotVec);
}

TEST(Majorant, ExtremeDirectionLengths) {
    const Float step = sizeof(Float) == 4 ? Float(0x1p-80) : Float(0x1p-560);
    ConstantSpectrum zero(0), one(1);
    auto lambda = SampledWavelengths::SampleUniform(.5f);
    // Fix the optical depth at one while the squared length underflows or
    // overflows. The ray length, extinction and collision point stay finite.
    for (Float distance : {step, 1 / step}) {
        HomogeneousMedium medium(&one, &zero, 1 / distance, &zero, 0, 0, Allocator());
        Ray ray(Point3f(0, 0, 0), Vector3f(0, distance, 0), 0, &medium);
        RNG rng(1);
        int samples = 0;
        auto visit = [&](Point3f p, MediumProperties, SampledSpectrum, SampledSpectrum) {
            ++samples;
            EXPECT_EQ(SampleExponential(.5f, Float(1)), p.y / distance);
            return false;
        };
        SampledSpectrum tr = SampleT_maj(ray, 1, .875f, rng, lambda, visit);
        EXPECT_EQ(0, samples);
        EXPECT_EQ(FastExp(Float(-1)), tr[0]);
        SampleT_maj(ray, 1, .5f, rng, lambda, visit);
        EXPECT_EQ(1, samples);
    }
}
