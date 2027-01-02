// nanovdb2pbrt.cpp
// pbrt is Copyright(c) 1998-2023 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#include <pbrt/pbrt.h>

#include <pbrt/media.h>
#include <pbrt/util/args.h>

#include <nanovdb/NanoVDB.h>
#define NANOVDB_USE_ZIP 1
#include <nanovdb/util/IO.h>
#include <nanovdb/util/GridHandle.h>
#include <nanovdb/util/SampleFromVoxels.h>
#include <pbrt/util/nanovdb_validate.h>

#include <stdio.h>
#include <vector>

using namespace pbrt;

static std::string EscapePbrtString(const std::string &s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        if (c < 0x20 || c == 0x7f)
            continue;
        if (c == '\\' || c == '"')
            out.push_back('\\');
        out.push_back(static_cast<char>(c));
    }
    return out;
}

template <typename Buffer>
static nanovdb::GridHandle<Buffer> readGrid(const std::string &filename,
                                            const std::string &gridName,
                                            Allocator alloc) {
    NanoVDBBuffer buf(alloc);
    std::string err;
    nanovdb::GridHandle<Buffer> grid =
        nanovdb_safe::tryReadGrid<Buffer>(filename, gridName, &err, buf);
    if (!err.empty())
        ErrorExit("nanovdb: %s: %s", filename, err);

    if (grid) {
        const char *validErr = nullptr;
        if (!nanovdb_safe::validateGridBuffer<float>(grid.data(), grid.size(), &validErr))
            ErrorExit("%s: \"%s\": invalid NanoVDB float grid (%s)", filename, gridName,
                      validErr ? validErr : "corrupt structure");
        if (!grid.gridMetaData()->isFogVolume() && !grid.gridMetaData()->isUnknown())
            ErrorExit("%s: \"%s\" isn't a FogVolume grid?", filename, gridName);

        LOG_VERBOSE("%s: found %d \"%s\" voxels", filename,
                    grid.gridMetaData()->activeVoxelCount(), gridName);
    }

    return grid;
}

static void usage(const std::string &msg = {}) {
    if (!msg.empty())
        fprintf(stderr, "nanovdb2pbrt: %s\n\n", msg.c_str());

    fprintf(stderr,
            R"(usage: nanovdb2pbrt [<options>] <filename.nvdb>

Options:
  --grid <name>        Name of grid to extract. Default: "density"
  --downsample <n>     Downsample grid by 2^n in each dimension. Default: 0
)");
    exit(msg.empty() ? 0 : 1);
}

static int RunNanoVDB2PBRT(const std::vector<std::string> &args) {
    auto onError = [](const std::string &err) {
        usage(err);
        exit(1);
    };

    std::string filename;
    std::string grid = "density";
    int downsample = 0;
    for (auto iter = args.begin(); iter != args.end(); ++iter) {
        if ((*iter)[0] != '-') {
            if (filename.empty())
                filename = *iter;
            else {
                usage();
                exit(1);
            }
        } else if (ParseArg(&iter, args.end(), "downsample", &downsample, onError) ||
                   ParseArg(&iter, args.end(), "grid", &grid, onError)) {
            // success
        } else {
            usage();
            exit(1);
        }
    }

    if (filename.empty())
        usage("must specify a nanovdb filename");
    if (downsample < 0)
        usage("--downsample must be non-negative");

    Allocator alloc;
    nanovdb::GridHandle<NanoVDBBuffer> nanoGrid =
        readGrid<NanoVDBBuffer>(filename, grid, alloc);
    if (!nanoGrid)
        ErrorExit("%s: didn't find \"%s\" grid.", filename, grid);
    const nanovdb::FloatGrid *floatGrid = nanovdb_safe::safeGetGrid<float>(nanoGrid);
    if (!floatGrid)
        ErrorExit("%s: \"%s\" grid does not contain float values.", filename, grid);

    nanovdb::BBox<nanovdb::Vec3R> bbox = floatGrid->worldBBox();
    Bounds3f bounds(Point3f(bbox.min()[0], bbox.min()[1], bbox.min()[2]),
                    Point3f(bbox.max()[0], bbox.max()[1], bbox.max()[2]));

    std::vector<Float> values;

    int64_t x0 = floatGrid->indexBBox().min()[0];
    int64_t x1 = int64_t(floatGrid->indexBBox().max()[0]) + 1;
    int64_t y0 = floatGrid->indexBBox().min()[1];
    int64_t y1 = int64_t(floatGrid->indexBBox().max()[1]) + 1;
    int64_t z0 = floatGrid->indexBBox().min()[2];
    int64_t z1 = int64_t(floatGrid->indexBBox().max()[2]) + 1;

    int64_t step = (downsample > 0) ? (int64_t(1) << std::min(downsample, 30)) : 1;
    int64_t nx = (1 + x1 - x0 + step - 1) / step;
    int64_t ny = (1 + y1 - y0 + step - 1) / step;
    int64_t nz = (1 + z1 - z0 + step - 1) / step;
    constexpr int64_t kMaxOutputVoxels = int64_t(1) << 28;
    if (nx <= 0 || ny <= 0 || nz <= 0 || nx > kMaxOutputVoxels ||
        ny > kMaxOutputVoxels / nx || nz > kMaxOutputVoxels / (nx * ny))
        ErrorExit("%s: grid dimensions (%lld x %lld x %lld) exceed output limit",
                  filename, (long long)nx, (long long)ny, (long long)nz);

    if (step == 1) {
        for (int64_t z = z0; z <= z1; ++z)
            for (int64_t y = y0; y <= y1; ++y)
                for (int64_t x = x0; x <= x1; ++x)
                    values.push_back(floatGrid->tree().getValue(
                        {int(x), int(y), int(z)}));
    } else {
        for (int64_t z = z0; z <= z1; z += step) {
            int64_t ze = std::min(z + step - 1, z1);
            for (int64_t y = y0; y <= y1; y += step) {
                int64_t ye = std::min(y + step - 1, y1);
                for (int64_t x = x0; x <= x1; x += step) {
                    int64_t xe = std::min(x + step - 1, x1);
                    double acc = 0.0;
                    int64_t nBox = 0;
                    for (int64_t zz = z; zz <= ze; ++zz)
                        for (int64_t yy = y; yy <= ye; ++yy)
                            for (int64_t xx = x; xx <= xe; ++xx) {
                                acc += double(floatGrid->tree().getValue(
                                    {int(xx), int(yy), int(zz)}));
                                ++nBox;
                            }
                    values.push_back(nBox > 0 ? Float(float(acc / double(nBox)))
                                              : Float(0));
                }
            }
        }
    }

    printf("\"integer nx\" %lld \"integer ny\" %lld  \"integer nz\" %lld\n",
           (long long)nx, (long long)ny, (long long)nz);
    printf("\t\"point3 p0\" [ %f %f %f ] \"point3 p1\" [ %f %f %f ]\n",
           bounds.pMin.x, bounds.pMin.y, bounds.pMin.z,
           bounds.pMax.x, bounds.pMax.y, bounds.pMax.z);
    std::string safeGrid = EscapePbrtString(grid);
    if (safeGrid.empty())
        ErrorExit("nanovdb2pbrt: --grid name contains no valid printable characters");
    printf("\t\"float %s\" [\n", safeGrid.c_str());
    for (size_t i = 0; i < values.size(); ++i) {
        Float d = values[i];
        if (d == 0) printf("0 ");
        else printf("%f ", d);
        if ((i % 20) == 19) printf("\n");
    }
    printf("]\n");
    return 0;
}

int main(int argc, char *argv[]) {
    return RunNanoVDB2PBRT(GetCommandLineArguments(argv));
}


