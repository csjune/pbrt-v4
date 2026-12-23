// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#include <gtest/gtest.h>

#include <pbrt/cameras.h>
#include <pbrt/cpu/aggregates.h>
#include <pbrt/cpu/integrators.h>
#include <pbrt/cpu/render.h>
#include <pbrt/filters.h>
#include <pbrt/lights.h>
#include <pbrt/materials.h>
#include <pbrt/options.h>
#include <pbrt/parser.h>
#include <pbrt/pbrt.h>
#include <pbrt/samplers.h>
#include <pbrt/scene.h>
#include <pbrt/shapes.h>
#include <pbrt/textures.h>
#include <pbrt/util/color.h>
#include <pbrt/util/colorspace.h>
#include <pbrt/util/image.h>
#include <pbrt/util/mesh.h>
#include <pbrt/util/spectrum.h>
#include <pbrt/util/vecmath.h>
#include <pbrt/wavefront/wavefront.h>

#include <memory>

using namespace pbrt;

static std::string inTestDir(const std::string &path) {
    return path;
}

struct TestScene {
    Primitive aggregate;
    std::vector<Light> lights;
    std::string description;
    float expected;
};

struct TestIntegrator {
    Integrator *integrator;
    const Film film;
    std::string description;
    TestScene scene;
};

void PrintTo(const TestIntegrator &tr, ::std::ostream *os) {
    *os << tr.description;
}

void CheckSceneAverage(const std::string &filename, float expected) {
    pstd::optional<ImageAndMetadata> im = Image::Read(filename);
    ASSERT_TRUE((bool)im);
    ASSERT_EQ(im->image.NChannels(), 3);

    float delta = .025;
    float sum = 0;

    Image &image = im->image;
    for (int t = 0; t < image.Resolution()[1]; ++t)
        for (int s = 0; s < image.Resolution()[0]; ++s)
            for (int c = 0; c < 3; ++c)
                sum += image.GetChannel(Point2i(s, t), c);
    int nPixels = image.Resolution().x * image.Resolution().y * 3;
    EXPECT_NEAR(expected, sum / nPixels, delta);
}

std::vector<TestScene> GetScenes() {
    std::vector<TestScene> scenes;

    Allocator alloc;
    static Transform identity;
    {
        // Unit sphere, Kd = 0.5, point light I = 3.1415 at center
        // -> With GI, should have radiance of 1.
        Shape sphere = new Sphere(&identity, &identity, true /* reverse orientation */, 1,
                                  -1, 1, 360);

        static ConstantSpectrum cs(0.5);
        SpectrumTexture Kd = alloc.new_object<SpectrumConstantTexture>(&cs);
        // FIXME: here and below, Materials leak...
        Material material = new DiffuseMaterial(Kd, nullptr, nullptr);

        MediumInterface mediumInterface;
        std::vector<Primitive> prims;
        prims.push_back(Primitive(
            new GeometricPrimitive(sphere, material, nullptr, mediumInterface)));
        Primitive bvh(new BVHAggregate(std::move(prims)));

        // We have to do this little dance here to make sure the spectrum is
        // properly normalized (this is usually all handled inside *Light::Create())
        ConstantSpectrum I(1);
        Float scale = Pi / SpectrumToPhotometric(&I);
        std::vector<Light> lights;
        lights.push_back(new PointLight(identity, MediumInterface(), &I, scale));

        scenes.push_back({bvh, lights, "Sphere, 1 light, Kd = 0.5", 1.0});
    }

    {
        // Unit sphere, Kd = 0.5, 4 point lights I = 3.1415/4 at center
        // -> With GI, should have radiance of 1.
        Shape sphere = new Sphere(&identity, &identity, true /* reverse orientation */, 1,
                                  -1, 1, 360);

        static ConstantSpectrum cs(0.5);
        SpectrumTexture Kd = alloc.new_object<SpectrumConstantTexture>(&cs);
        const Material material = new DiffuseMaterial(Kd, nullptr, nullptr);

        MediumInterface mediumInterface;
        std::vector<Primitive> prims;
        prims.push_back(Primitive(
            new GeometricPrimitive(sphere, material, nullptr, mediumInterface)));
        Primitive bvh(new BVHAggregate(std::move(prims)));

        // We have to do this little dance here to make sure the spectrum is
        // properly normalized (this is usually all handled inside *Light::Create())
        ConstantSpectrum I(1);
        Float scale = Pi / (4 * SpectrumToPhotometric(&I));
        std::vector<Light> lights;
        lights.push_back(new PointLight(identity, MediumInterface(), &I, scale));
        lights.push_back(new PointLight(identity, MediumInterface(), &I, scale));
        lights.push_back(new PointLight(identity, MediumInterface(), &I, scale));
        lights.push_back(new PointLight(identity, MediumInterface(), &I, scale));

        scenes.push_back({bvh, lights, "Sphere, 1 light, Kd = 0.5", 1.0});
    }

    {
        // Unit sphere, Kd = 0.5, Le = 0.5
        // -> With GI, should have radiance of 1.
        Shape sphere = new Sphere(&identity, &identity, true /* reverse orientation */, 1,
                                  -1, 1, 360);

        static ConstantSpectrum cs(0.5);
        SpectrumTexture Kd = alloc.new_object<SpectrumConstantTexture>(&cs);
        const Material material = new DiffuseMaterial(Kd, nullptr, nullptr);

        // We have to do this little dance here to make sure the spectrum is
        // properly normalized (this is usually all handled inside *Light::Create())
        ConstantSpectrum Le(1);
        Float scale = 0.5 / SpectrumToPhotometric(&Le);
        Light areaLight = new DiffuseAreaLight(identity, MediumInterface(), &Le, scale,
                                               sphere, nullptr, Image(), nullptr, false);

        std::vector<Light> lights;
        lights.push_back(areaLight);

        MediumInterface mediumInterface;
        std::vector<Primitive> prims;
        prims.push_back(Primitive(
            new GeometricPrimitive(sphere, material, lights.back(), mediumInterface)));
        Primitive bvh(new BVHAggregate(std::move(prims)));

        scenes.push_back({bvh, lights, "Sphere, Kd = 0.5, Le = 0.5", 1.0});
    }

#if 0
    {
        // Unit sphere, Kd = 0.25, Kr = .5, point light I = 7.4 at center
        // -> With GI, should have radiance of ~1.
        Shape sphere = new Sphere(
            &identity, &identity, true /* reverse orientation */, 1, -1, 1, 360);

        static ConstantSpectrum cs5(0.5), cs25(0.25);
        SpectrumTexture Kd =
            alloc.new_object<SpectrumConstantTexture>(&cs25);
        SpectrumTexture Kr =
            alloc.new_object<SpectrumConstantTexture>(&cs5);
        SpectrumTexture black =
            alloc.new_object<SpectrumConstantTexture>(Spectra::Zero());
        SpectrumTexture white =
            alloc.new_object<SpectrumConstantTexture>(Spectra::One());
        FloatTexture zero =
            alloc.new_object<FloatConstantTexture>(0.);
        FloatTexture one =
            alloc.new_object<FloatConstantTexture>(1.);
        const Material material = new UberMaterial(
            Kd, black, Kr, black, zero, zero, one, nullptr, false, nullptr);

        MediumInterface mediumInterface;
        std::vector<Primitive> prims;
        prims.push_back(Primitive(new GeometricPrimitive(
            sphere, material, nullptr, mediumInterface)));
        Primitive bvh(new BVHAggregate(std::move(prims)));

        static ConstantSpectrum I(3. * Pi);
        std::vector<Light> lights;
        lights.push_back(std::make_unique<PointLight>(identity,
                                                      nullptr, &I, Allocator()));

        scenes.push_back({bvh, lights, "Sphere, 1 light, Kd = 0.25 Kr = 0.5", 1.0});
    }
#endif

#if 0
  {
    // Unit sphere, Kd = 0.25, Kr = .5, Le .587
    // -> With GI, should have radiance of ~1.
    Shape sphere = new Sphere(
        &identity, &identity, true /* reverse orientation */, 1, -1, 1, 360);

    static ConstantSpectrum cs5(0.5), cs25(0.25);
    SpectrumTexture Kd =
        alloc.new_object<SpectrumConstantTexture>(&cs25);
    SpectrumTexture Kr =
        alloc.new_object<SpectrumConstantTexture>(&cs5);
    SpectrumTexture black =
        alloc.new_object<SpectrumConstantTexture>(Spectra::Zero());
    SpectrumTexture white =
        alloc.new_object<SpectrumConstantTexture>(Spectra::One());
    FloatTexture zero =
        alloc.new_object<FloatConstantTexture>(0.);
    FloatTexture one =
        alloc.new_object<FloatConstantTexture>(1.);
    std::shared_ptr<Material> material = std::make_shared<UberMaterial>(
        Kd, black, Kr, black, zero, zero, zero, white, one, nullptr, false, nullptr);

    static ConstantSpectrum Le(0.587);
    std::shared_ptr<AreaLight> areaLight = std::make_shared<DiffuseAreaLight>(
        identity, nullptr, &Le, 8, sphere, nullptr, true, false,
        std::make_shared<ParameterDictionary>(std::initializer_list<const NamedValues *>{}, nullptr));

    MediumInterface mediumInterface;
    std::vector<std::shared_ptr<Primitive>> prims;
    prims.push_back(Primitive(new GeometricPrimitive(
        sphere, material, areaLight, mediumInterface)));
    Primitive bvh(new BVHAggregate(std::move(prims)));

    std::vector<std::shared_ptr<Light>> lights;
    lights.push_back(std::move(areaLight));

    scenes.push_back({bvh, lights, "Sphere, Kd = 0.25 Kr = 0.5, Le = 0.587", 1.0});
  }
#endif

    return scenes;
}

std::vector<std::pair<Sampler, std::string>> GetSamplers(const Point2i &resolution) {
    static std::vector<std::pair<Sampler, std::string>> samplers;
    if (!samplers.empty())
        return samplers;

    int sqrtSpp = 16;
    if (NSpectrumSamples < 4)
        sqrtSpp *= 2;
    int spp = sqrtSpp * sqrtSpp;

    samplers.push_back(std::make_pair(new HaltonSampler(spp, resolution), "Halton"));
    samplers.push_back(
        std::make_pair(new PaddedSobolSampler(spp, RandomizeStrategy::PermuteDigits),
                       "Padded Sobolspp"));
    samplers.push_back(std::make_pair(
        new ZSobolSampler(spp, Point2i(16, 16), RandomizeStrategy::PermuteDigits),
        "Z Sobol"));
    samplers.push_back(
        std::make_pair(new SobolSampler(spp, resolution, RandomizeStrategy::None),
                       "Sobol Not Randomized"));
    samplers.push_back(std::make_pair(
        new SobolSampler(spp, resolution, RandomizeStrategy::PermuteDigits),
        "Sobol XOR Scramble"));
    samplers.push_back(
        std::make_pair(new SobolSampler(spp, resolution, RandomizeStrategy::Owen),
                       "Sobol Owen Scramble"));
    samplers.push_back(std::make_pair(new IndependentSampler(spp), "Independent"));
    samplers.push_back(
        std::make_pair(new StratifiedSampler(sqrtSpp,sqrtSpp, true), "Stratified"));
    samplers.push_back(std::make_pair(new PMJ02BNSampler(spp), "PMJ02bn"));

    return samplers;
}

std::vector<TestIntegrator> GetIntegrators() {
    std::vector<TestIntegrator> integrators;

    Point2i resolution(10, 10);
    static Transform id;
    AnimatedTransform identity(id, 0, id, 1);
    for (const auto &scene : GetScenes()) {
        // Path tracing integrators
        for (auto &sampler : GetSamplers(resolution)) {
            Filter filter = new BoxFilter(Vector2f(0.5, 0.5));
            FilmBaseParameters fp(resolution, Bounds2i(Point2i(0, 0), resolution), filter,
                                  1., PixelSensor::CreateDefault(),
                                  inTestDir("test.exr"));
            RGBFilm *film = new RGBFilm(fp, RGBColorSpace::sRGB);
            CameraBaseParameters cbp(CameraTransform(identity), film, nullptr, {},
                                     nullptr);
            PerspectiveCamera *camera = new PerspectiveCamera(
                cbp, 45, Bounds2f(Point2f(-1, -1), Point2f(1, 1)), 0., 10.);

            const Film filmp = camera->GetFilm();
            Integrator *integrator = new PathIntegrator(8, camera, sampler.first,
                                                        scene.aggregate, scene.lights);
            integrators.push_back({integrator, filmp,
                                   "Path, depth 8, Perspective, " + sampler.second +
                                       ", " + scene.description,
                                   scene});
        }

        for (auto &sampler : GetSamplers(resolution)) {
            Filter filter = new BoxFilter(Vector2f(0.5, 0.5));
            FilmBaseParameters fp(resolution, Bounds2i(Point2i(0, 0), resolution), filter,
                                  1., PixelSensor::CreateDefault(),
                                  inTestDir("test.exr"));
            RGBFilm *film = new RGBFilm(fp, RGBColorSpace::sRGB);
            CameraBaseParameters cbp(CameraTransform(identity), film, nullptr, {},
                                     nullptr);
            OrthographicCamera *camera = new OrthographicCamera(
                cbp, Bounds2f(Point2f(-.1, -.1), Point2f(.1, .1)), 0., 10.);
            const Film filmp = camera->GetFilm();

            Integrator *integrator = new PathIntegrator(8, camera, sampler.first,
                                                        scene.aggregate, scene.lights);
            integrators.push_back(
                {integrator, filmp,
                 "Path, depth 8, Ortho, " + sampler.second + ", " + scene.description,
                 scene});
        }

        // Volume path tracing integrators
        for (auto &sampler : GetSamplers(resolution)) {
            Filter filter = new BoxFilter(Vector2f(0.5, 0.5));
            FilmBaseParameters fp(resolution, Bounds2i(Point2i(0, 0), resolution), filter,
                                  1., PixelSensor::CreateDefault(),
                                  inTestDir("test.exr"));
            RGBFilm *film = new RGBFilm(fp, RGBColorSpace::sRGB);
            CameraBaseParameters cbp(CameraTransform(identity), film, nullptr, {},
                                     nullptr);
            PerspectiveCamera *camera = new PerspectiveCamera(
                cbp, 45, Bounds2f(Point2f(-1, -1), Point2f(1, 1)), 0., 10.);
            const Film filmp = camera->GetFilm();

            Integrator *integrator = new VolPathIntegrator(8, camera, sampler.first,
                                                           scene.aggregate, scene.lights);
            integrators.push_back({integrator, filmp,
                                   "VolPath, depth 8, Perspective, " + sampler.second +
                                       ", " + scene.description,
                                   scene});
        }
        for (auto &sampler : GetSamplers(resolution)) {
            Filter filter = new BoxFilter(Vector2f(0.5, 0.5));
            FilmBaseParameters fp(resolution, Bounds2i(Point2i(0, 0), resolution), filter,
                                  1., PixelSensor::CreateDefault(),
                                  inTestDir("test.exr"));
            RGBFilm *film = new RGBFilm(fp, RGBColorSpace::sRGB);
            CameraBaseParameters cbp(CameraTransform(identity), film, nullptr, {},
                                     nullptr);
            OrthographicCamera *camera = new OrthographicCamera(
                cbp, Bounds2f(Point2f(-.1, -.1), Point2f(.1, .1)), 0., 10.);
            const Film filmp = camera->GetFilm();

            Integrator *integrator = new VolPathIntegrator(8, camera, sampler.first,
                                                           scene.aggregate, scene.lights);
            integrators.push_back(
                {integrator, filmp,
                 "VolPath, depth 8, Ortho, " + sampler.second + ", " + scene.description,
                 scene});
        }

        // Simple path (perspective only, still sample light and BSDFs). Yolo
        for (auto &sampler : GetSamplers(resolution)) {
            Filter filter = new BoxFilter(Vector2f(0.5, 0.5));
            FilmBaseParameters fp(resolution, Bounds2i(Point2i(0, 0), resolution), filter,
                                  1., PixelSensor::CreateDefault(),
                                  inTestDir("test.exr"));
            RGBFilm *film = new RGBFilm(fp, RGBColorSpace::sRGB);
            CameraBaseParameters cbp(CameraTransform(identity), film, nullptr, {},
                                     nullptr);
            PerspectiveCamera *camera = new PerspectiveCamera(
                cbp, 45, Bounds2f(Point2f(-1, -1), Point2f(1, 1)), 0., 10.);

            const Film filmp = camera->GetFilm();
            Integrator *integrator = new SimplePathIntegrator(
                8, true, true, camera, sampler.first, scene.aggregate, scene.lights);
            integrators.push_back({integrator, filmp,
                                   "SimplePath, depth 8, Perspective, " + sampler.second +
                                       ", " + scene.description,
                                   scene});
        }

        // BDPT
        for (auto &sampler : GetSamplers(resolution)) {
            Filter filter = new BoxFilter(Vector2f(0.5, 0.5));
            FilmBaseParameters fp(resolution, Bounds2i(Point2i(0, 0), resolution), filter,
                                  1., PixelSensor::CreateDefault(),
                                  inTestDir("test.exr"));
            RGBFilm *film = new RGBFilm(fp, RGBColorSpace::sRGB);
            CameraBaseParameters cbp(CameraTransform(identity), film, nullptr, {},
                                     nullptr);
            PerspectiveCamera *camera = new PerspectiveCamera(
                cbp, 45, Bounds2f(Point2f(-1, -1), Point2f(1, 1)), 0., 10.);
            const Film filmp = camera->GetFilm();

            Integrator *integrator =
                new BDPTIntegrator(camera, sampler.first, scene.aggregate, scene.lights,
                                   6, false, false, false);
            integrators.push_back({integrator, filmp,
                                   "BDPT, depth 8, Perspective, " + sampler.second +
                                       ", " + scene.description,
                                   scene});
        }

        // MLT
        {
            Filter filter = new BoxFilter(Vector2f(0.5, 0.5));
            FilmBaseParameters fp(resolution, Bounds2i(Point2i(0, 0), resolution), filter,
                                  1., PixelSensor::CreateDefault(),
                                  inTestDir("test.exr"));
            RGBFilm *film = new RGBFilm(fp, RGBColorSpace::sRGB);
            CameraBaseParameters cbp(CameraTransform(identity), film, nullptr, {},
                                     nullptr);
            PerspectiveCamera *camera = new PerspectiveCamera(
                cbp, 45, Bounds2f(Point2f(-1, -1), Point2f(1, 1)), 0., 10.);
            const Film filmp = camera->GetFilm();

            Integrator *integrator =
                new MLTIntegrator(camera, scene.aggregate, scene.lights, 8 /* depth */,
                                  100000 /* n bootstrap */, 1000 /* nchains */,
                                  1024 /* mutations per pixel */, 0.01 /* sigma */,
                                  0.3 /* large step prob */, false /* regularize */);
            integrators.push_back({integrator, filmp,
                                   "MLT, depth 8, Perspective, " + scene.description,
                                   scene});
        }
    }

    return integrators;
}

struct RenderTest : public testing::TestWithParam<TestIntegrator> {};

TEST_P(RenderTest, RadianceMatches) {
    const TestIntegrator &tr = GetParam();
    tr.integrator->Render();
    CheckSceneAverage(inTestDir("test.exr"), tr.scene.expected);
    // The SpatialLightSampler class keeps a per-thread cache that
    // must be cleared out between test runs. In turn, this means that we
    // must delete the Integrator here in order to make sure that its
    // destructor runs. (This is ugly and should be fixed in a better way.)
    delete tr.integrator;

    EXPECT_EQ(0, remove(inTestDir("test.exr").c_str()));
}

INSTANTIATE_TEST_CASE_P(AnalyticTestScenes, RenderTest,
                        testing::ValuesIn(GetIntegrators()));

namespace {

Float RenderAndAverage(Integrator *integrator, const std::string &filename) {
    integrator->Render();
    pstd::optional<ImageAndMetadata> im = Image::Read(filename);
    EXPECT_TRUE((bool)im);
    EXPECT_EQ(0, remove(filename.c_str()));
    delete integrator;
    if (!im)
        return 0;
    const Image &image = im->image;
    double sum = 0;
    int n = image.Resolution().x * image.Resolution().y * 3;
    for (int y = 0; y < image.Resolution().y; ++y)
        for (int x = 0; x < image.Resolution().x; ++x)
            for (int c = 0; c < 3; ++c)
                sum += image.GetChannel(Point2i(x, y), c);
    return Float(sum / n);
}

PerspectiveCamera *MakeTestCamera(const CameraTransform &camTransform,
                                  const std::string &filename, Point2i res, Float fov) {
    Filter filter = new BoxFilter(Vector2f(0.5, 0.5));
    FilmBaseParameters fp(res, Bounds2i(Point2i(0, 0), res), filter, 1.,
                          PixelSensor::CreateDefault(), filename);
    RGBFilm *film = new RGBFilm(fp, RGBColorSpace::sRGB);
    CameraBaseParameters cbp(camTransform, film, nullptr, {}, nullptr);
    return new PerspectiveCamera(cbp, fov, Bounds2f(Point2f(-1, -1), Point2f(1, 1)), 0.,
                                 10.);
}

}  // namespace

// Regression test for mmp/pbrt-v4#385: BDPT and LightPath must apply Veach's
// adjoint shading-normal correction so they match PathIntegrator on both
// 1-bounce (t == 1) and 2-bounce (RandomWalk + s >= 2, t >= 2) tilted normals.
TEST(ShadingNormalAdjoint, BDPTAndLightPathMatchPath) {
    Allocator alloc;
    Point2i res(16, 16);
    int spp = 256;

    static ConstantSpectrum refl(0.8f);
    SpectrumTexture kd = alloc.new_object<SpectrumConstantTexture>(&refl);
    Material diffuseMat = new DiffuseMaterial(kd, nullptr, nullptr);

    // 1. Grazing tilted-normal floor (tests t == 1 camera connection)
    {
        Transform worldFromCam =
            Inverse(LookAt(Point3f(0, 0.5f, -3.f), Point3f(0, 0, 0), Vector3f(0, 1, 0)));
        CameraTransform camTransform(AnimatedTransform(worldFromCam, 0, worldFromCam, 1));
        Transform renderFromWorld = camTransform.RenderFromWorld();

        Normal3f ns = Normalize(Normal3f(0, 0.5f, -0.8660254f));
        TriangleMesh *floorMesh = new TriangleMesh(
            renderFromWorld, false, {0, 1, 2, 0, 2, 3},
            {Point3f(-4, 0, -4), Point3f(-4, 0, 4), Point3f(4, 0, 4), Point3f(4, 0, -4)},
            {}, {ns, ns, ns, ns}, {}, {}, alloc);
        pstd::vector<Shape> floorTris = Triangle::CreateTriangles(floorMesh, alloc);
        std::vector<Primitive> prims;
        for (Shape s : floorTris)
            prims.push_back(Primitive(
                new GeometricPrimitive(s, diffuseMat, nullptr, MediumInterface())));
        Primitive bvh(new BVHAggregate(std::move(prims)));

        static ConstantSpectrum I(1.f);
        Float scale = 40.f / SpectrumToPhotometric(&I);
        std::vector<Light> lights;
        lights.push_back(new PointLight(
            renderFromWorld * Translate(Vector3f(0, 4.f, 0.5f)), MediumInterface(), &I,
            scale));

        std::string fn = inTestDir("shading_normal_1b.exr");
        Camera camPath = MakeTestCamera(camTransform, fn, res, 35.f);
        Float pathAvg = RenderAndAverage(
            new PathIntegrator(2, camPath, new IndependentSampler(spp), bvh, lights), fn);

        Camera camBdpt = MakeTestCamera(camTransform, fn, res, 35.f);
        Float bdptAvg = RenderAndAverage(
            new BDPTIntegrator(camBdpt, new IndependentSampler(spp), bvh, lights, 2,
                               false, false, false),
            fn);

        Camera camLp = MakeTestCamera(camTransform, fn, res, 35.f);
        Float lpAvg = RenderAndAverage(
            new LightPathIntegrator(2, camLp, new IndependentSampler(spp), bvh, lights),
            fn);

        ASSERT_GT(pathAvg, 0.01f);
        EXPECT_NEAR(bdptAvg / pathAvg, 1.f, 0.03f)
            << "1-bounce tilted floor: path=" << pathAvg << " bdpt=" << bdptAvg;
        EXPECT_NEAR(lpAvg / pathAvg, 1.f, 0.05f)
            << "1-bounce tilted floor: path=" << pathAvg << " lightpath=" << lpAvg;
    }

    // 2. Pure 2-bounce indirect lighting via tilted-normal wall onto flat floor
    //    (tests RandomWalk Importance bounce and ConnectBDPT s >= 2, t >= 2)
    {
        Transform worldFromCam = Inverse(
            LookAt(Point3f(0, 1.6f, -2.2f), Point3f(0, 0, -0.8f), Vector3f(0, 1, 0)));
        CameraTransform camTransform(AnimatedTransform(worldFromCam, 0, worldFromCam, 1));
        Transform renderFromWorld = camTransform.RenderFromWorld();

        std::vector<Primitive> prims;
        std::vector<Light> lights;

        // Flat diffuse floor behind the one-sided area light (z < 0 -> zero direct light)
        TriangleMesh *floorMesh = new TriangleMesh(
            renderFromWorld, false, {0, 1, 2, 0, 2, 3},
            {Point3f(-1.5f, 0, -1.5f), Point3f(-1.5f, 0, -0.05f),
             Point3f(1.5f, 0, -0.05f), Point3f(1.5f, 0, -1.5f)},
            {}, {}, {}, {}, alloc);
        for (Shape s : Triangle::CreateTriangles(floorMesh, alloc))
            prims.push_back(Primitive(
                new GeometricPrimitive(s, diffuseMat, nullptr, MediumInterface())));

        // Tilted-normal reflector wall at z = 1 (ng = (0, 0, -1), ns tilted 40 deg +x)
        Normal3f wallNs = Normalize(Normal3f(0.642788f, 0, -0.766044f));
        TriangleMesh *wallMesh = new TriangleMesh(
            renderFromWorld, false, {0, 1, 2, 0, 2, 3},
            {Point3f(-1.5f, 0, 1), Point3f(-1.5f, 2.5f, 1), Point3f(2.5f, 2.5f, 1),
             Point3f(2.5f, 0, 1)},
            {}, {wallNs, wallNs, wallNs, wallNs}, {}, {}, alloc);
        for (Shape s : Triangle::CreateTriangles(wallMesh, alloc))
            prims.push_back(Primitive(
                new GeometricPrimitive(s, diffuseMat, nullptr, MediumInterface())));

        // One-sided diffuse area light at z = 0 emitting strictly into +z (toward wall)
        static ConstantSpectrum black(0.f);
        SpectrumTexture kdBlack = alloc.new_object<SpectrumConstantTexture>(&black);
        Material blackMat = new DiffuseMaterial(kdBlack, nullptr, nullptr);
        TriangleMesh *lightMesh = new TriangleMesh(
            renderFromWorld, false, {0, 1, 2, 0, 2, 3},
            {Point3f(0.5f, 0.5f, 0), Point3f(2.f, 0.5f, 0), Point3f(2.f, 2.f, 0),
             Point3f(0.5f, 2.f, 0)},
            {}, {}, {}, {}, alloc);
        static ConstantSpectrum Le(1.f);
        Float lScale = 20.f / SpectrumToPhotometric(&Le);
        for (Shape s : Triangle::CreateTriangles(lightMesh, alloc)) {
            Light areaLight = new DiffuseAreaLight(renderFromWorld, MediumInterface(),
                                                   &Le, lScale, s, nullptr, Image(),
                                                   nullptr, false);
            lights.push_back(areaLight);
            prims.push_back(Primitive(
                new GeometricPrimitive(s, blackMat, areaLight, MediumInterface())));
        }

        Primitive bvh(new BVHAggregate(std::move(prims)));

        std::string fn = inTestDir("shading_normal_2b.exr");
        Camera camPath = MakeTestCamera(camTransform, fn, res, 35.f);
        Float pathAvg = RenderAndAverage(
            new PathIntegrator(2, camPath, new IndependentSampler(spp), bvh, lights), fn);

        Camera camBdpt = MakeTestCamera(camTransform, fn, res, 35.f);
        Float bdptAvg = RenderAndAverage(
            new BDPTIntegrator(camBdpt, new IndependentSampler(spp), bvh, lights, 2,
                               false, false, false),
            fn);

        Camera camLp = MakeTestCamera(camTransform, fn, res, 35.f);
        Float lpAvg = RenderAndAverage(
            new LightPathIntegrator(2, camLp, new IndependentSampler(spp), bvh, lights),
            fn);

        ASSERT_GT(pathAvg, 0.01f);
        EXPECT_NEAR(bdptAvg / pathAvg, 1.f, 0.04f)
            << "2-bounce tilted wall: path=" << pathAvg << " bdpt=" << bdptAvg;
        EXPECT_NEAR(lpAvg / pathAvg, 1.f, 0.06f)
            << "2-bounce tilted wall: path=" << pathAvg << " lightpath=" << lpAvg;
    }
}

namespace {

Image RenderTestScene(const std::string &sceneTemplate, const std::string &filename,
                      bool wavefront) {
    std::string text = sceneTemplate;
    std::string key = "$OUT$";
    size_t pos = text.find(key);
    while (pos != std::string::npos) {
        text.replace(pos, key.size(), filename);
        pos = text.find(key, pos + filename.size());
    }
    BasicScene scene;
    BasicSceneBuilder builder(&scene);
    ParseString(&builder, text);
    if (wavefront)
        RenderWavefront(scene);
    else
        RenderCPU(scene);
    pstd::optional<ImageAndMetadata> im = Image::Read(filename);
    EXPECT_TRUE((bool)im);
    EXPECT_EQ(0, remove(filename.c_str()));
    if (!im)
        return Image();
    const Image &img = im->image;
    for (int y = 0; y < img.Resolution().y; ++y)
        for (int x = 0; x < img.Resolution().x; ++x)
            for (int c = 0; c < img.NChannels(); ++c) {
                float v = img.GetChannel(Point2i(x, y), c);
                EXPECT_FALSE(IsNaN(v)) << "NaN at (" << x << "," << y << ") ch " << c;
                EXPECT_FALSE(IsInf(v)) << "Inf at (" << x << "," << y << ") ch " << c;
            }
    return img;
}

Float AvgAll(const Image &img) {
    double sum = 0;
    int n = img.Resolution().x * img.Resolution().y * 3;
    for (int y = 0; y < img.Resolution().y; ++y)
        for (int x = 0; x < img.Resolution().x; ++x)
            for (int c = 0; c < 3; ++c)
                sum += img.GetChannel(Point2i(x, y), c);
    return n > 0 ? Float(sum / n) : Float(0);
}

Float CenterAvgG(const Image &img, int r = 2) {
    double sum = 0;
    int n = 0;
    int cx = img.Resolution().x / 2, cy = img.Resolution().y / 2;
    for (int y = cy - r; y < cy + r; ++y)
        for (int x = cx - r; x < cx + r; ++x) {
            sum += img.GetChannel(Point2i(x, y), 1);
            ++n;
        }
    return n > 0 ? Float(sum / n) : Float(0);
}

}  // namespace

TEST(Wavefront, NullBoundaryPreservesBounces) {
    const std::string wallScene = R"(
LookAt 0 0 -6  0 0 0  0 1 0
Camera "perspective" "float fov" 30
Sampler "independent" "integer pixelsamples" 64
Integrator "volpath" "integer maxdepth" 2
Film "rgb" "integer xresolution" 8 "integer yresolution" 8 "string filename" "$OUT$"
  "string sensor" "cie1931"
PixelFilter "box"
WorldBegin
LightSource "infinite" "spectrum L" [300 1 800 1]
Material "interface"
Shape "trianglemesh" "integer indices" [0 1 2 0 2 3] "point3 P" [-10 -10 -4  10 -10 -4  10 10 -4  -10 10 -4]
Shape "trianglemesh" "integer indices" [0 1 2 0 2 3] "point3 P" [-10 -10 -3  10 -10 -3  10 10 -3  -10 10 -3]
Shape "trianglemesh" "integer indices" [0 1 2 0 2 3] "point3 P" [-10 -10 -2  10 -10 -2  10 10 -2  -10 10 -2]
Shape "trianglemesh" "integer indices" [0 1 2 0 2 3] "point3 P" [-10 -10 -1  10 -10 -1  10 10 -1  -10 10 -1]
Material "diffuse" "spectrum reflectance" [300 0.8 800 0.8]
Shape "trianglemesh" "integer indices" [0 1 2 0 2 3] "point3 P" [-10 -10 0  10 -10 0  10 10 0  -10 10 0]
)";
    Float refAvg = AvgAll(RenderTestScene(wallScene, inTestDir("iss39_wall.exr"), false));
    Float wfAvg = AvgAll(RenderTestScene(wallScene, inTestDir("iss39_wall.exr"), true));
    ASSERT_GT(refAvg, 0.1f);
    EXPECT_NEAR(wfAvg / refAvg, 1.f, 0.05f);

    const std::string mediaScene = R"(
LookAt 0 0 -8  0 0 0  0 1 0
Camera "perspective" "float fov" 20
Sampler "independent" "integer pixelsamples" 64
Integrator "volpath" "integer maxdepth" 2
Film "rgb" "integer xresolution" 8 "integer yresolution" 8 "string filename" "$OUT$"
  "string sensor" "cie1931"
PixelFilter "box"
WorldBegin
LightSource "infinite" "spectrum L" [300 1 800 1]
Material "interface"
Shape "trianglemesh" "integer indices" [0 1 2 0 2 3] "point3 P" [-10 -10 -6  10 -10 -6  10 10 -6  -10 10 -6]
Shape "trianglemesh" "integer indices" [0 1 2 0 2 3] "point3 P" [-10 -10 -5  10 -10 -5  10 10 -5  -10 10 -5]
Shape "trianglemesh" "integer indices" [0 1 2 0 2 3] "point3 P" [-10 -10 -4  10 -10 -4  10 10 -4  -10 10 -4]
MakeNamedMedium "m" "string type" "homogeneous" "spectrum sigma_a" [300 0 800 0] "spectrum sigma_s" [300 1 800 1]
MediumInterface "m" ""
Shape "sphere" "float radius" 1.5
)";
    Float refMed = AvgAll(RenderTestScene(mediaScene, inTestDir("iss39_med.exr"), false));
    Float wfMed = AvgAll(RenderTestScene(mediaScene, inTestDir("iss39_med.exr"), true));
    ASSERT_GT(refMed, 0.2f);
    EXPECT_NEAR(wfMed / refMed, 1.f, 0.05f);

    const std::string depth1Scene = R"(
LookAt 0 0 -5  0 0 0  0 1 0
Camera "perspective" "float fov" 30
Sampler "independent" "integer pixelsamples" 64
Integrator "volpath" "integer maxdepth" 1
Film "rgb" "integer xresolution" 8 "integer yresolution" 8 "string filename" "$OUT$"
  "string sensor" "cie1931"
PixelFilter "box"
WorldBegin
LightSource "infinite" "spectrum L" [300 1 800 1]
Material "interface"
Shape "trianglemesh" "integer indices" [0 1 2 0 2 3] "point3 P" [-10 -10 -3  10 -10 -3  10 10 -3  -10 10 -3]
Shape "trianglemesh" "integer indices" [0 1 2 0 2 3] "point3 P" [-10 -10 -2  10 -10 -2  10 10 -2  -10 10 -2]
Material "diffuse" "spectrum reflectance" [300 0.8 800 0.8]
Shape "trianglemesh" "integer indices" [0 1 2 0 2 3] "point3 P" [-10 -10 0  10 -10 0  10 10 0  -10 10 0]
)";
    Float refD1 = AvgAll(RenderTestScene(depth1Scene, inTestDir("iss39_d1.exr"), false));
    Float wfD1 = AvgAll(RenderTestScene(depth1Scene, inTestDir("iss39_d1.exr"), true));
    ASSERT_GT(refD1, 0.1f);
    EXPECT_NEAR(wfD1 / refD1, 1.f, 0.05f);
}

TEST(Wavefront, DiffuseTransmissionMatchesVolPath) {
    const std::string pureTrans = R"(
LookAt 0 0 -3  0 0 0  0 1 0
Camera "perspective" "float fov" 40
Sampler "independent" "integer pixelsamples" 64
Integrator "volpath" "string lightsampler" "bvh" "integer maxdepth" 3
Film "rgb" "integer xresolution" 8 "integer yresolution" 8 "string filename" "$OUT$"
  "string sensor" "cie1931"
PixelFilter "box"
WorldBegin
AttributeBegin
  Material "diffuse" "rgb reflectance" [0 0 0]
  AreaLightSource "diffuse" "spectrum L" [300 10 800 10] "bool twosided" true
  Shape "trianglemesh" "integer indices" [0 1 2 0 2 3] "point3 P" [-2 -2 2  2 -2 2  2 2 2  -2 2 2]
AttributeEnd
Material "diffusetransmission" "spectrum reflectance" [300 0 800 0] "spectrum transmittance" [300 0.8 800 0.8]
Shape "trianglemesh" "integer indices" [0 1 2 0 2 3] "point3 P" [-4 -4 0  4 -4 0  4 4 0  -4 4 0]
)";
    Float refT = AvgAll(RenderTestScene(pureTrans, inTestDir("iss39_dt.exr"), false));
    Float wfT = AvgAll(RenderTestScene(pureTrans, inTestDir("iss39_dt.exr"), true));
    ASSERT_GT(refT, 0.1f);
    EXPECT_NEAR(wfT / refT, 1.f, 0.05f);

    const std::string bothRT = R"(
LookAt 0 0 -3  0 0 0  0 1 0
Camera "perspective" "float fov" 40
Sampler "independent" "integer pixelsamples" 64
Integrator "volpath" "string lightsampler" "bvh" "integer maxdepth" 3
Film "rgb" "integer xresolution" 8 "integer yresolution" 8 "string filename" "$OUT$"
  "string sensor" "cie1931"
PixelFilter "box"
WorldBegin
AttributeBegin
  Material "diffuse" "rgb reflectance" [0 0 0]
  AreaLightSource "diffuse" "spectrum L" [300 8 800 8] "bool twosided" true
  Shape "trianglemesh" "integer indices" [0 1 2 0 2 3] "point3 P" [-1.5 -1.5 2  1.5 -1.5 2  1.5 1.5 2  -1.5 1.5 2]
  Shape "trianglemesh" "integer indices" [0 1 2 0 2 3] "point3 P" [-1.5 -1.5 -1.5  1.5 -1.5 -1.5  1.5 1.5 -1.5  -1.5 1.5 -1.5]
AttributeEnd
Material "diffusetransmission" "spectrum reflectance" [300 0.4 800 0.4] "spectrum transmittance" [300 0.4 800 0.4]
Shape "trianglemesh" "integer indices" [0 1 2 0 2 3] "point3 P" [-4 -4 0  4 -4 0  4 4 0  -4 4 0]
)";
    Float refB = AvgAll(RenderTestScene(bothRT, inTestDir("iss39_dtb.exr"), false));
    Float wfB = AvgAll(RenderTestScene(bothRT, inTestDir("iss39_dtb.exr"), true));
    ASSERT_GT(refB, 0.1f);
    EXPECT_NEAR(wfB / refB, 1.f, 0.05f);
}

TEST(VolPath, TransparentAreaLightMIS) {
    for (bool withMedium : {false, true}) {
        std::string medDef =
            withMedium
                ? "MakeNamedMedium \"m\" \"string type\" \"homogeneous\" \"spectrum sigma_a\" [300 0 800 0] \"spectrum sigma_s\" [300 0.01 800 0.01]\nMediumInterface \"m\" \"\"\n"
                : "";
        std::string medSphere = withMedium ? "MediumInterface \"m\" \"m\"\n" : "";
        std::string scene =
            "LookAt 0 0 -1.5  0 0 0  0 1 0\n" + medDef +
            "Camera \"perspective\" \"float fov\" 60\n"
            "Sampler \"independent\" \"integer pixelsamples\" 64\n"
            "Integrator \"volpath\" \"string lightsampler\" \"uniform\" \"integer maxdepth\" 3\n"
            "Film \"rgb\" \"integer xresolution\" 16 \"integer yresolution\" 16 \"string filename\" \"$OUT$\" \"string sensor\" \"cie1931\"\n"
            "PixelFilter \"box\"\n"
            "WorldBegin\n"
            "LightSource \"infinite\" \"spectrum L\" [300 10 800 10]\n"
            "AttributeBegin\n"
            "  ReverseOrientation\n" +
            medSphere +
            "  Material \"interface\"\n"
            "  AreaLightSource \"diffuse\" \"spectrum L\" [300 0.1 800 0.1]\n"
            "  Shape \"sphere\" \"float radius\" 2\n"
            "AttributeEnd\n"
            "AttributeBegin\n" +
            medSphere +
            "  Material \"diffuse\" \"spectrum reflectance\" [300 0.5 800 0.5]\n"
            "  Shape \"sphere\" \"float radius\" 0.5\n"
            "AttributeEnd\n";
        Image img = RenderTestScene(scene, inTestDir("iss40_mis.exr"), false);
        Float background = img.GetChannel(Point2i(0, 0), 1);
        ASSERT_GT(background, 0.5f) << "withMedium=" << withMedium;
        Float ratio = CenterAvgG(img) / background;
        EXPECT_NEAR(ratio, 0.5f, 0.04f) << "withMedium=" << withMedium;
    }
}
