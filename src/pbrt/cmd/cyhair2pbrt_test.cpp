// SPDX-License-Identifier: Apache-2.0

#include <pbrt/cmd/tooltest.h>

// Use the converter itself, leaving process and output setup to the test runner.
#define main PBRTConvertHairMain
#include <pbrt/cmd/cyhair2pbrt.cpp>
#undef main

TEST(CyHair, StrandOffsetsAxisOrderAndThickness) {
    ToolTestFiles files;
    ASSERT_TRUE(files.created);
    std::string src = files.Path("strands.hair");
    cyhair::CyHairHeader header = {};
    std::memcpy(header.magic, "HAIR", 4);
    header.flags = 3;
    header.num_strands = 2;
    header.total_points = 6;
    header.default_thickness = .125f;
    const unsigned short segments[] = {1, 3};
    const float points[][3] = {{1, 2, 3}, {4, 5, 6}, {0, 1, 2},
                               {2, 3, 4}, {4, 5, 6}, {6, 7, 8}};
    std::string data(reinterpret_cast<const char *>(&header), sizeof(header));
    data.append(reinterpret_cast<const char *>(segments), sizeof(segments));
    data.append(reinterpret_cast<const char *>(points), sizeof(points));
    ASSERT_TRUE(pbrt::WriteFileContents(src, data));
    cyhair::CyHair hair;
    bool loaded = false;
    std::string log = files.Capture([&] { loaded = hair.Load(src.c_str()); });
    ASSERT_TRUE(loaded);
    EXPECT_NE(log.find("Has points."), std::string::npos);
    const float scale[] = {2, 3, 4}, translate[] = {10, 20, 30};
    for (bool limit : {false, true}) {
        std::vector<float> vertices, widths;
        bool converted = false;
        files.Capture([&] {
            converted = hair.ToCubicBezierCurves(&vertices, &widths, scale, translate,
                                                  limit ? 1 : -1, limit ? .25f : -1);
        });
        ASSERT_TRUE(converted);
        ASSERT_EQ(vertices.size(), limit ? 12u : 48u);
        ASSERT_EQ(widths.size(), limit ? 4u : 16u);
        for (float w : widths)
            EXPECT_EQ(w, limit ? .25f : .125f);
        // A single segment is elevated to a straight cubic and rotated (x,z,-y).
        for (int i = 0; i < 4; ++i) {
            EXPECT_NEAR(vertices[3 * i], 12 + 2 * i, 1e-6);
            EXPECT_NEAR(vertices[3 * i + 1], 29 + 3 * i, 2e-6);
            EXPECT_NEAR(vertices[3 * i + 2], 22 - 4 * i, 2e-6);
        }
        if (!limit)
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 4; ++j) {
                    int offset = 12 + 12 * i + 3 * j;
                    float t = 2 * (i + j / 3.f);
                    EXPECT_NEAR(vertices[offset], 10 + 2 * t, 4e-6);
                    EXPECT_NEAR(vertices[offset + 1], 26 + 3 * t, 4e-6);
                    EXPECT_NEAR(vertices[offset + 2], 26 - 4 * t, 4e-6);
                }
    }
    ASSERT_TRUE(pbrt::WriteFileContents(src, data.substr(0, data.size() - 1)));
    cyhair::CyHair truncated;
    files.Capture([&] { loaded = truncated.Load(src.c_str()); });
    EXPECT_FALSE(loaded);
}

TEST(CyHair, RejectsHeaderDoSOverflowAndEscapesOutput) {
    ToolTestFiles files;
    ASSERT_TRUE(files.created);

    // 1. Crafted 128B file claiming huge num_strands / total_points must fail before alloc.
    {
        std::string src = files.Path("dos.hair");
        cyhair::CyHairHeader header = {};
        std::memcpy(header.magic, "HAIR", 4);
        header.flags = 2;  // has_points only
        header.num_strands = 100000000u;
        header.total_points = 200000000u;
        header.default_segments = 1;
        std::string data(reinterpret_cast<const char *>(&header), sizeof(header));
        ASSERT_TRUE(pbrt::WriteFileContents(src, data));
        cyhair::CyHair hair;
        bool loaded = true;
        files.Capture([&] { loaded = hair.Load(src.c_str()); });
        EXPECT_FALSE(loaded);
    }

    // 2. INT32_MAX default_segments without segments array must fail (no nseg + 1 UB).
    {
        std::string src = files.Path("intmax_seg.hair");
        cyhair::CyHairHeader header = {};
        std::memcpy(header.magic, "HAIR", 4);
        header.flags = 2;  // !has_segments, has_points
        header.num_strands = 2;
        header.total_points = 4;
        header.default_segments = 0x7FFFFFFFu;
        const float pts[4][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}};
        std::string data(reinterpret_cast<const char *>(&header), sizeof(header));
        data.append(reinterpret_cast<const char *>(pts), sizeof(pts));
        ASSERT_TRUE(pbrt::WriteFileContents(src, data));
        cyhair::CyHair hair;
        bool loaded = true;
        files.Capture([&] { loaded = hair.Load(src.c_str()); });
        EXPECT_FALSE(loaded);
    }

    // 3. Huge num_strands with !has_segments and tiny total_points must not alloc strand_offsets_.
    {
        std::string src = files.Path("huge_strands.hair");
        cyhair::CyHairHeader header = {};
        std::memcpy(header.magic, "HAIR", 4);
        header.flags = 2;
        header.num_strands = 100000000u;
        header.total_points = 2;
        header.default_segments = 1;
        const float pts[2][3] = {{0, 0, 0}, {1, 0, 0}};
        std::string data(reinterpret_cast<const char *>(&header), sizeof(header));
        data.append(reinterpret_cast<const char *>(pts), sizeof(pts));
        ASSERT_TRUE(pbrt::WriteFileContents(src, data));
        cyhair::CyHair hair;
        bool loaded = true;
        files.Capture([&] { loaded = hair.Load(src.c_str()); });
        EXPECT_FALSE(loaded);
    }

    // 4. Emitted .pbrt header must escape quotes/backslashes and strip newlines/control chars.
    {
        std::string badSrc = files.Path("evil\"\\x\nWorldBegin.hair");
        std::string outPath = files.Path("escaped.pbrt");
        cyhair::CyHairHeader header = {};
        std::memcpy(header.magic, "HAIR", 4);
        header.flags = 3;
        header.num_strands = 1;
        header.total_points = 2;
        header.default_thickness = 0.05f;
        const unsigned short seg = 1;
        const float pts[2][3] = {{0, 0, 0}, {1, 0, 0}};
        std::string data(reinterpret_cast<const char *>(&header), sizeof(header));
        data.append(reinterpret_cast<const char *>(&seg), sizeof(seg));
        data.append(reinterpret_cast<const char *>(pts), sizeof(pts));
        if (pbrt::WriteFileContents(badSrc, data)) {
            std::string arg0 = "cyhair2pbrt";
            char *argv[] = {arg0.data(), badSrc.data(), outPath.data(), nullptr};
            int rc = -1;
            files.Capture([&] { rc = PBRTConvertHairMain(3, argv); });
            ASSERT_EQ(rc, EXIT_SUCCESS);
            std::string pbrtOut = pbrt::ReadFileContents(outPath);
            EXPECT_EQ(pbrtOut.find("\nWorldBegin"), std::string::npos);
            EXPECT_NE(pbrtOut.find("evil\\\"\\\\xWorldBegin.hair"), std::string::npos);
            EXPECT_NE(pbrtOut.find("Shape \"curve\""), std::string::npos);
        }
    }
}

#include <nanovdb/util/GridBuilder.h>
#define main PBRTNanoVDB2PBRTMain
#include <pbrt/cmd/nanovdb2pbrt.cpp>
#undef main

TEST(NanoVDBMedium, NanoVDB2PBRTEscapesGridName) {
    ToolTestFiles files;
    ASSERT_TRUE(files.created);
    const std::string badGrid = "dens\"\\x\nWorldBegin";
    nanovdb::GridBuilder<float> builder(0.f);
    builder.setGridClass(nanovdb::GridClass::FogVolume);
    auto edit = builder.getAccessor();
    edit.setValue({0, 0, 0}, 1.f);
    auto handle = builder.getHandle<nanovdb::AbsDiff, NanoVDBBuffer>(
        1.0, nanovdb::Vec3d(0.0), badGrid);
    std::string nvdbPath = files.Path("grid.nvdb");
    nanovdb::io::writeGrid(nvdbPath, handle, nanovdb::io::Codec::NONE);

    std::string arg0 = "nanovdb2pbrt";
    std::string arg1 = "--grid";
    std::string arg2 = badGrid;
    std::string arg3 = nvdbPath;
    char *argv[] = {arg0.data(), arg1.data(), arg2.data(), arg3.data(), nullptr};
    int rc = -1;
    std::string out = files.Capture([&] {
        rc = PBRTNanoVDB2PBRTMain(4, argv);
        fflush(stdout);
    });
    EXPECT_EQ(rc, 0);
    EXPECT_EQ(out.find("\nWorldBegin"), std::string::npos);
    EXPECT_NE(out.find("\"float dens\\\"\\\\xWorldBegin\""), std::string::npos);
}
