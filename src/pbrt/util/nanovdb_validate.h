// pbrt is Copyright(c) 1998-2023 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#ifndef PBRT_UTIL_NANOVDB_VALIDATE_H
#define PBRT_UTIL_NANOVDB_VALIDATE_H

#include <nanovdb/NanoVDB.h>
#ifndef NANOVDB_USE_ZIP
#define NANOVDB_USE_ZIP 1
#endif
#include <nanovdb/util/GridHandle.h>
#include <nanovdb/util/IO.h>

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <istream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace pbrt {
namespace nanovdb_safe {

namespace detail {

static constexpr nanovdb::io::fileSize_t kMaxChunkBytes = 1UL << 30;  // 1 GiB
static constexpr uint64_t kMaxGridBytes = uint64_t(1) << 30;          // 1 GiB per grid
static constexpr uint32_t kMaxNameBytes = 65536u;

struct VisitedOffsetSet {
    uint64_t *keys = nullptr;
    size_t cap = 0;
    size_t count = 0;

    ~VisitedOffsetSet() { std::free(keys); }

    bool grow() {
        size_t ncap = cap ? cap * 2 : 64;
        if (ncap < cap)
            return false;
        uint64_t *nkeys = static_cast<uint64_t *>(std::calloc(ncap, sizeof(uint64_t)));
        if (!nkeys)
            return false;
        size_t mask = ncap - 1;
        for (size_t i = 0; i < cap; ++i) {
            uint64_t k = keys[i];
            if (k == 0)
                continue;
            size_t slot = static_cast<size_t>((k * 11400714819323198485ULL) >> 32) & mask;
            while (nkeys[slot] != 0)
                slot = (slot + 1) & mask;
            nkeys[slot] = k;
        }
        std::free(keys);
        keys = nkeys;
        cap = ncap;
        return true;
    }

    // Returns 1 if inserted, 0 if already present, -1 on OOM.
    int insert(uint64_t off) {
        if (count * 2 >= cap && !grow())
            return -1;
        size_t mask = cap - 1;
        size_t slot = static_cast<size_t>((off * 11400714819323198485ULL) >> 32) & mask;
        while (keys[slot] != 0) {
            if (keys[slot] == off)
                return 0;
            slot = (slot + 1) & mask;
        }
        keys[slot] = off;
        ++count;
        return 1;
    }
};

inline bool checkRelativeOffset(uint64_t parentAbsOff, int64_t relOff,
                                uint64_t minAbsOff, uint64_t gridSize,
                                uint64_t childSize, uint64_t childAlign,
                                uint64_t *childAbsOut) {
    if (relOff == 0)
        return false;
    uint64_t childAbs = 0;
    if (relOff > 0) {
        uint64_t u = static_cast<uint64_t>(relOff);
        if (u > gridSize - parentAbsOff)
            return false;
        childAbs = parentAbsOff + u;
    } else {
        if (relOff == INT64_MIN)
            return false;
        uint64_t u = static_cast<uint64_t>(-relOff);
        if (u > parentAbsOff)
            return false;
        childAbs = parentAbsOff - u;
    }
    if (childAbs < minAbsOff)
        return false;
    if (childAlign > 1 && (childAbs % childAlign) != 0)
        return false;
    if (childSize > gridSize - childAbs)
        return false;
    *childAbsOut = childAbs;
    return true;
}

inline bool hasNulInRange(const char *p, size_t maxLen) {
    for (size_t i = 0; i < maxLen; ++i) {
        if (p[i] == '\0')
            return true;
    }
    return false;
}

inline bool streamRemainingBytes(std::istream &is, uint64_t &remaining) {
    const std::streamoff cur = is.tellg();
    if (cur < 0)
        return false;
    is.seekg(0, std::ios_base::end);
    const std::streamoff end = is.tellg();
    is.seekg(cur, std::ios_base::beg);
    if (!is || end < cur)
        return false;
    remaining = static_cast<uint64_t>(end - cur);
    return true;
}

inline bool safeSkipStream(std::istream &is, uint64_t skipBytes, bool hasRemaining,
                           uint64_t remaining) {
    if (skipBytes == 0)
        return true;
    const uint64_t maxOff =
        static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max());
    if (skipBytes > maxOff)
        return false;
    if (hasRemaining && skipBytes > remaining)
        return false;
    is.seekg(static_cast<std::streamoff>(skipBytes), std::ios_base::cur);
    return bool(is);
}

inline bool validateGridMetaForRead(uint64_t gridSize, uint64_t fileSize,
                                    nanovdb::io::Codec codec, bool hasRemaining,
                                    uint64_t remaining, std::string *err) {
    auto fail = [&](const char *msg) {
        if (err)
            *err = msg;
        return false;
    };
    const uint64_t maxOff =
        static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max());
    if (fileSize == 0 || fileSize > maxOff)
        return fail("Invalid NanoVDB grid fileSize");
    if (hasRemaining && fileSize > remaining)
        return fail("NanoVDB grid fileSize exceeds remaining stream bytes");
    const uint64_t minGridBytes = sizeof(nanovdb::GridData) + sizeof(nanovdb::TreeData<3>);
    if (gridSize < minGridBytes || gridSize > kMaxGridBytes)
        return fail("NanoVDB gridSize out of allowed bounds");
    if (codec == nanovdb::io::Codec::NONE) {
        if (gridSize > fileSize || (hasRemaining && gridSize > remaining))
            return fail("NanoVDB uncompressed gridSize exceeds fileSize");
    } else if (codec == nanovdb::io::Codec::ZIP) {
        if (fileSize < sizeof(nanovdb::io::fileSize_t))
            return fail("NanoVDB ZIP fileSize too small");
        const uint64_t compAvail = fileSize - sizeof(nanovdb::io::fileSize_t);
        // DEFLATE theoretical max expansion ratio is 1032:1.
        if (compAvail <= (kMaxGridBytes / 1032ULL) &&
            gridSize > compAvail * 1032ULL + 65536ULL)
            return fail("NanoVDB ZIP gridSize exceeds maximum compression bound");
    }
    return true;
}

inline bool tryReadGridMetaData(std::istream &is, nanovdb::io::GridMetaData &md,
                                std::string *err) {
    auto fail = [&](const char *msg) {
        if (err)
            *err = msg;
        return false;
    };
    is.read(reinterpret_cast<char *>(static_cast<nanovdb::io::MetaData *>(&md)),
            sizeof(nanovdb::io::MetaData));
    if (!is)
        return fail("Failed reading GridMetaData");
    if (md.nameSize == 0 || md.nameSize > kMaxNameBytes)
        return fail("Invalid NanoVDB GridMetaData nameSize");
    const uint64_t maxOff =
        static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max());
    if (md.fileSize == 0 || md.fileSize > maxOff)
        return fail("Invalid NanoVDB GridMetaData fileSize");
    uint64_t rem = 0;
    if (streamRemainingBytes(is, rem) && uint64_t(md.nameSize) > rem)
        return fail("Truncated NanoVDB GridMetaData name");
    std::unique_ptr<char[]> tmp(new char[md.nameSize]);
    is.read(tmp.get(), static_cast<std::streamsize>(md.nameSize));
    if (!is)
        return fail("Failed reading GridMetaData name");
    size_t actualLen = 0;
    while (actualLen < md.nameSize && tmp[actualLen] != '\0')
        ++actualLen;
    md.gridName.assign(tmp.get(), actualLen);
    return true;
}

inline bool tryReadSegment(std::istream &is, nanovdb::io::Segment &seg, bool *gotSegment,
                           std::string *err) {
    auto fail = [&](const std::string &msg) {
        if (err)
            *err = msg;
        if (gotSegment)
            *gotSegment = false;
        return false;
    };
    const std::streamoff beforePos = is.tellg();
    is.read(reinterpret_cast<char *>(&seg.header), sizeof(nanovdb::io::Header));
    if (is.eof()) {
        is.clear();
        const std::streamoff afterPos = is.tellg();
        if (beforePos >= 0 && afterPos == beforePos) {
            if (gotSegment)
                *gotSegment = false;
            return true;
        }
        return fail("Truncated NanoVDB segment header");
    }
    if (!is || seg.header.magic != NANOVDB_MAGIC_NUMBER) {
        if (is &&
            seg.header.magic == nanovdb::io::reverseEndianness(NANOVDB_MAGIC_NUMBER))
            return fail("This nvdb file has reversed endianness");
        return fail("Magic number error: This is not a valid nvdb file");
    }
    if (seg.header.version.getMajor() != NANOVDB_MAJOR_VERSION_NUMBER) {
        std::stringstream ss;
        ss << "Incompatible NanoVDB file format major version: "
           << seg.header.version.getMajor() << " (expected "
           << NANOVDB_MAJOR_VERSION_NUMBER << ")";
        return fail(ss.str());
    }
    if (seg.header.gridCount == 0 ||
        static_cast<uint16_t>(seg.header.codec) >=
            static_cast<uint16_t>(nanovdb::io::Codec::END))
        return fail("Invalid NanoVDB segment header (gridCount or codec)");

    uint64_t rem = 0;
    if (streamRemainingBytes(is, rem) &&
        uint64_t(seg.header.gridCount) * sizeof(nanovdb::io::MetaData) > rem)
        return fail("Truncated NanoVDB segment metadata");

    seg.meta.resize(seg.header.gridCount);
    for (auto &m : seg.meta) {
        if (!tryReadGridMetaData(is, m, err)) {
            if (gotSegment)
                *gotSegment = false;
            return false;
        }
        m.version = seg.header.version;
    }

    const uint64_t maxOff =
        static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max());
    uint64_t totalFileSize = 0;
    for (const auto &m : seg.meta) {
        if (m.fileSize == 0 || m.fileSize > maxOff - totalFileSize)
            return fail("NanoVDB segment total fileSize overflow or zero");
        totalFileSize += m.fileSize;
    }
    uint64_t payloadRem = 0;
    if (streamRemainingBytes(is, payloadRem) && totalFileSize > payloadRem)
        return fail("NanoVDB segment payload exceeds remaining stream bytes");
    if (gotSegment)
        *gotSegment = true;
    return true;
}

}  // namespace detail

/// Exhaustively validate a NanoVDB grid buffer once at load time:
/// header, blind metadata, TreeData node offsets/counts, RootData tableSize,
/// and every 64-bit relative child pointer across root/upper/lower/leaf nodes.
template <typename ValueT>
inline bool validateGridBuffer(const void *data, uint64_t bufSize,
                               const char **errOut = nullptr) {
    auto fail = [&](const char *msg) {
        if (errOut)
            *errOut = msg;
        return false;
    };

    using GridT = nanovdb::NanoGrid<ValueT>;
    using TreeT = typename GridT::TreeType;
    using RootT = typename TreeT::RootType;
    using RootDataT = typename RootT::DataType;
    using RootTileT = typename RootDataT::Tile;
    using Node2T = typename TreeT::Node2;
    using Node1T = typename TreeT::Node1;
    using Node0T = typename TreeT::Node0;

    constexpr uint64_t kMinHeaderBytes =
        sizeof(nanovdb::GridData) + sizeof(nanovdb::TreeData<3>);
    if (!data || bufSize < kMinHeaderBytes)
        return fail("NanoVDB buffer too small for GridData and TreeData");
    if ((reinterpret_cast<uintptr_t>(data) % NANOVDB_DATA_ALIGNMENT) != 0)
        return fail("NanoVDB buffer is not 32-byte aligned");

    const uint8_t *base = reinterpret_cast<const uint8_t *>(data);
    const nanovdb::GridData *gd = reinterpret_cast<const nanovdb::GridData *>(base);
    if (gd->mMagic != NANOVDB_MAGIC_NUMBER)
        return fail("invalid NanoVDB grid magic number");
    if (gd->mVersion.getMajor() != NANOVDB_MAJOR_VERSION_NUMBER)
        return fail("incompatible NanoVDB grid major version");
    if (gd->mGridType != nanovdb::mapToGridType<ValueT>())
        return fail("NanoVDB grid type mismatch");

    const uint64_t gridSize = gd->mGridSize;
    if (gridSize < kMinHeaderBytes || gridSize > bufSize)
        return fail("invalid NanoVDB mGridSize");
    if (gd->mGridCount == 0 || gd->mGridIndex >= gd->mGridCount)
        return fail("invalid NanoVDB grid index or count");
    if (!detail::hasNulInRange(gd->mGridName, nanovdb::GridData::MaxNameSize))
        return fail("unterminated NanoVDB grid name");

    const bool hasLongName =
        (gd->mFlags & static_cast<uint32_t>(nanovdb::GridFlags::HasLongGridName)) != 0;
    if (hasLongName && gd->mBlindMetadataCount == 0)
        return fail("NanoVDB HasLongGridName set with zero blind metadata");
    if (gd->mBlindMetadataCount > 0) {
        if (gd->mBlindMetadataOffset < 0)
            return fail("negative NanoVDB blind metadata offset");
        const uint64_t bmOff = static_cast<uint64_t>(gd->mBlindMetadataOffset);
        if (bmOff < sizeof(nanovdb::GridData) || bmOff > gridSize ||
            (bmOff % alignof(nanovdb::GridBlindMetaData)) != 0)
            return fail("invalid NanoVDB blind metadata offset or alignment");
        if (uint64_t(gd->mBlindMetadataCount) >
            (gridSize - bmOff) / sizeof(nanovdb::GridBlindMetaData))
            return fail("NanoVDB blind metadata count exceeds buffer");
        for (uint32_t i = 0; i < gd->mBlindMetadataCount; ++i) {
            const uint64_t metaAbs =
                bmOff + uint64_t(i) * sizeof(nanovdb::GridBlindMetaData);
            const nanovdb::GridBlindMetaData *bm =
                reinterpret_cast<const nanovdb::GridBlindMetaData *>(base + metaAbs);
            if (!detail::hasNulInRange(bm->mName,
                                       nanovdb::GridBlindMetaData::MaxNameSize))
                return fail("unterminated NanoVDB blind metadata name");
            if (bm->mDataClass == nanovdb::GridBlindDataClass::GridName) {
                uint64_t nameAbs = 0;
                if (!detail::checkRelativeOffset(metaAbs, bm->mByteOffset,
                                                 sizeof(nanovdb::GridData), gridSize, 1,
                                                 1, &nameAbs))
                    return fail("invalid NanoVDB long grid name offset");
                if (!detail::hasNulInRange(
                        reinterpret_cast<const char *>(base + nameAbs),
                        static_cast<size_t>(gridSize - nameAbs)))
                    return fail("unterminated NanoVDB long grid name");
            }
        }
    }

    const uint64_t treeOff = sizeof(nanovdb::GridData);
    const nanovdb::TreeData<3> *td =
        reinterpret_cast<const nanovdb::TreeData<3> *>(base + treeOff);

    // Validate RootNode offset & alignment.
    const uint64_t rootRel = td->mNodeOffset[3];
    if (rootRel < sizeof(nanovdb::TreeData<3>) || rootRel > gridSize - treeOff)
        return fail("NanoVDB root node offset out of bounds");
    const uint64_t rootAbs = treeOff + rootRel;
    if ((rootAbs % alignof(RootDataT)) != 0 || sizeof(RootDataT) > gridSize - rootAbs)
        return fail("NanoVDB root node misaligned or truncated");

    // Validate TreeData::mNodeOffset[0..2] and mNodeCount[0..2].
    auto checkLevelArray = [&](int lvl, uint64_t nodeSize, uint64_t nodeAlign,
                               bool fixedSize) -> bool {
        const uint64_t rel = td->mNodeOffset[lvl];
        const uint32_t cnt = td->mNodeCount[lvl];
        if (cnt == 0)
            return rel == 0;
        if (rel < sizeof(nanovdb::TreeData<3>) || rel > gridSize - treeOff)
            return false;
        const uint64_t absOff = treeOff + rel;
        if ((absOff % nodeAlign) != 0 || nodeSize > gridSize - absOff)
            return false;
        if (fixedSize && uint64_t(cnt) > (gridSize - absOff) / nodeSize)
            return false;
        return true;
    };
    if (!checkLevelArray(0, sizeof(Node0T), alignof(Node0T), Node0T::FIXED_SIZE))
        return fail("NanoVDB leaf node array offset/count out of bounds");
    if (!checkLevelArray(1, sizeof(Node1T), alignof(Node1T), Node1T::FIXED_SIZE))
        return fail("NanoVDB lower internal node array offset/count out of bounds");
    if (!checkLevelArray(2, sizeof(Node2T), alignof(Node2T), Node2T::FIXED_SIZE))
        return fail("NanoVDB upper internal node array offset/count out of bounds");

    // Validate RootData::mTableSize and tile array bounds.
    const RootDataT *root = reinterpret_cast<const RootDataT *>(base + rootAbs);
    const uint64_t tilesStart = rootAbs + sizeof(RootDataT);
    if (tilesStart > gridSize || (tilesStart % alignof(RootTileT)) != 0)
        return fail("NanoVDB root tile table misaligned or out of bounds");
    if (uint64_t(root->mTableSize) > (gridSize - tilesStart) / sizeof(RootTileT))
        return fail("NanoVDB root mTableSize exceeds buffer");

    // Validate every reachable 64-bit relative child pointer (Root -> Node2 -> Node1 -> Leaf).
    detail::VisitedOffsetSet visited2;
    detail::VisitedOffsetSet visited1;
    for (uint32_t ti = 0; ti < root->mTableSize; ++ti) {
        const RootTileT *tile = root->tile(ti);
        if (!tile->isChild())
            continue;
        uint64_t node2Abs = 0;
        if (!detail::checkRelativeOffset(rootAbs, tile->child, kMinHeaderBytes, gridSize,
                                         sizeof(Node2T), alignof(Node2T), &node2Abs))
            return fail("NanoVDB root tile child offset out of bounds or misaligned");
        int ins2 = visited2.insert(node2Abs);
        if (ins2 < 0)
            return fail("out of memory validating NanoVDB tree");
        if (ins2 == 0)
            continue;

        const typename Node2T::DataType *n2 =
            reinterpret_cast<const typename Node2T::DataType *>(base + node2Abs);
        for (uint32_t w2 = 0, nw2 = n2->mChildMask.wordCount(); w2 < nw2; ++w2) {
            uint64_t bits2 = n2->mChildMask.template getWord<uint64_t>(static_cast<int>(w2));
            while (bits2 != 0) {
                uint32_t b2 = nanovdb::FindLowestOn(bits2);
                bits2 &= bits2 - 1;
                uint32_t idx2 = (w2 << 6) + b2;
                uint64_t node1Abs = 0;
                if (!detail::checkRelativeOffset(node2Abs, n2->mTable[idx2].child,
                                                 kMinHeaderBytes, gridSize,
                                                 sizeof(Node1T), alignof(Node1T),
                                                 &node1Abs))
                    return fail(
                        "NanoVDB upper internal child offset out of bounds or misaligned");
                int ins1 = visited1.insert(node1Abs);
                if (ins1 < 0)
                    return fail("out of memory validating NanoVDB tree");
                if (ins1 == 0)
                    continue;

                const typename Node1T::DataType *n1 =
                    reinterpret_cast<const typename Node1T::DataType *>(base + node1Abs);
                for (uint32_t w1 = 0, nw1 = n1->mChildMask.wordCount(); w1 < nw1; ++w1) {
                    uint64_t bits1 =
                        n1->mChildMask.template getWord<uint64_t>(static_cast<int>(w1));
                    while (bits1 != 0) {
                        uint32_t b1 = nanovdb::FindLowestOn(bits1);
                        bits1 &= bits1 - 1;
                        uint32_t idx1 = (w1 << 6) + b1;
                        uint64_t leafAbs = 0;
                        if (!detail::checkRelativeOffset(
                                node1Abs, n1->mTable[idx1].child, kMinHeaderBytes,
                                gridSize, sizeof(Node0T), alignof(Node0T), &leafAbs))
                            return fail("NanoVDB lower internal child offset out of "
                                        "bounds or misaligned");
                    }
                }
            }
        }
    }

    return true;
}

inline bool validateAnyGridBuffer(const void *data, uint64_t bufSize,
                                  const char **errOut = nullptr) {
    if (!data || bufSize < sizeof(nanovdb::GridData) + sizeof(nanovdb::TreeData<3>)) {
        if (errOut)
            *errOut = "NanoVDB buffer too small";
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(data) % NANOVDB_DATA_ALIGNMENT) != 0) {
        if (errOut)
            *errOut = "NanoVDB buffer is not 32-byte aligned";
        return false;
    }
    const nanovdb::GridData *gd = reinterpret_cast<const nanovdb::GridData *>(data);
    switch (gd->mGridType) {
    case nanovdb::GridType::Float:
        return validateGridBuffer<float>(data, bufSize, errOut);
    case nanovdb::GridType::Double:
        return validateGridBuffer<double>(data, bufSize, errOut);
    case nanovdb::GridType::Int16:
        return validateGridBuffer<int16_t>(data, bufSize, errOut);
    case nanovdb::GridType::Int32:
        return validateGridBuffer<int32_t>(data, bufSize, errOut);
    case nanovdb::GridType::Int64:
        return validateGridBuffer<int64_t>(data, bufSize, errOut);
    case nanovdb::GridType::UInt32:
        return validateGridBuffer<uint32_t>(data, bufSize, errOut);
    case nanovdb::GridType::Vec3f:
        return validateGridBuffer<nanovdb::Vec3f>(data, bufSize, errOut);
    case nanovdb::GridType::Vec3d:
        return validateGridBuffer<nanovdb::Vec3d>(data, bufSize, errOut);
    case nanovdb::GridType::Vec4f:
        return validateGridBuffer<nanovdb::Vec4f>(data, bufSize, errOut);
    case nanovdb::GridType::Vec4d:
        return validateGridBuffer<nanovdb::Vec4d>(data, bufSize, errOut);
    case nanovdb::GridType::RGBA8:
        return validateGridBuffer<nanovdb::Rgba8>(data, bufSize, errOut);
    case nanovdb::GridType::Mask:
        return validateGridBuffer<nanovdb::ValueMask>(data, bufSize, errOut);
    case nanovdb::GridType::Boolean:
        return validateGridBuffer<bool>(data, bufSize, errOut);
    case nanovdb::GridType::Fp4:
        return validateGridBuffer<nanovdb::Fp4>(data, bufSize, errOut);
    case nanovdb::GridType::Fp8:
        return validateGridBuffer<nanovdb::Fp8>(data, bufSize, errOut);
    case nanovdb::GridType::Fp16:
        return validateGridBuffer<nanovdb::Fp16>(data, bufSize, errOut);
    case nanovdb::GridType::FpN:
        return validateGridBuffer<nanovdb::FpN>(data, bufSize, errOut);
    default:
        if (errOut)
            *errOut = "unsupported or invalid NanoVDB GridType";
        return false;
    }
}

/// Bounds-checked equivalent of GridHandle::grid<ValueT>(index).
template <typename ValueT, typename BufferT>
inline const nanovdb::NanoGrid<ValueT> *safeGetGrid(
    const nanovdb::GridHandle<BufferT> &handle, uint32_t index = 0) {
    using GridT = const nanovdb::NanoGrid<ValueT>;
    const uint8_t *data = handle.data();
    const uint64_t totalSize = handle.size();
    if (!data || totalSize < sizeof(nanovdb::GridData))
        return nullptr;
    GridT *grid = reinterpret_cast<GridT *>(data);
    if (index >= grid->gridCount())
        return nullptr;
    uint64_t offset = 0;
    while (index != grid->gridIndex()) {
        const uint64_t step = grid->gridSize();
        if (step < sizeof(nanovdb::GridData) || step > totalSize - offset)
            return nullptr;
        offset += step;
        if (sizeof(nanovdb::GridData) > totalSize - offset)
            return nullptr;
        grid = reinterpret_cast<GridT *>(data + offset);
    }
    if (grid->gridSize() < sizeof(nanovdb::GridData) ||
        grid->gridSize() > totalSize - offset)
        return nullptr;
    return grid->gridType() == nanovdb::mapToGridType<ValueT>() ? grid : nullptr;
}

namespace detail {

template <typename BufferT>
inline bool tryReadPayload(std::istream &is, nanovdb::GridHandle<BufferT> &handle,
                           nanovdb::io::Codec codec, uint64_t maxFileBytes,
                           std::string *err) {
    auto fail = [&](const char *msg) {
        if (err)
            *err = msg;
        handle.reset();
        return false;
    };

    char *data = reinterpret_cast<char *>(handle.buffer().data());
    nanovdb::io::fileSize_t residual = handle.buffer().size();
    if (!data || residual < sizeof(nanovdb::GridData) + sizeof(nanovdb::TreeData<3>))
        return fail("Invalid destination buffer for NanoVDB grid");

    uint64_t remaining = 0;
    const bool hasRemaining = streamRemainingBytes(is, remaining);
    const uint64_t availLimit =
        hasRemaining ? (remaining < maxFileBytes ? remaining : maxFileBytes)
                     : maxFileBytes;

    switch (codec) {
    case nanovdb::io::Codec::ZIP: {
#ifdef NANOVDB_USE_ZIP
        if (availLimit < sizeof(nanovdb::io::fileSize_t))
            return fail("Truncated NanoVDB ZIP size header");
        nanovdb::io::fileSize_t size = 0;
        is.read(reinterpret_cast<char *>(&size), sizeof(nanovdb::io::fileSize_t));
        if (!is)
            return fail("Failed to read NanoVDB ZIP size");
        if (size == 0 || size > kMaxGridBytes ||
            size > availLimit - sizeof(nanovdb::io::fileSize_t))
            return fail("NanoVDB ZIP payload size out of bounds");
        std::unique_ptr<Bytef[]> tmp(new Bytef[size]);
        is.read(reinterpret_cast<char *>(tmp.get()), static_cast<std::streamsize>(size));
        if (!is)
            return fail("Failed to read NanoVDB ZIP payload");
        uLongf numBytes = static_cast<uLongf>(residual);
        int status = uncompress(reinterpret_cast<Bytef *>(data), &numBytes, tmp.get(),
                                static_cast<uLongf>(size));
        if (status != Z_OK)
            return fail("Internal read error in ZIP");
        if (nanovdb::io::fileSize_t(numBytes) != residual)
            return fail("UNZIP failed on byte size");
#else
        return fail("ZIP compression codec was disabled during build");
#endif
        break;
    }
    case nanovdb::io::Codec::BLOSC: {
#ifdef NANOVDB_USE_BLOSC
        uint64_t consumed = 0;
        do {
            if (availLimit - consumed < sizeof(nanovdb::io::fileSize_t))
                return fail("Truncated NanoVDB BLOSC chunk header");
            nanovdb::io::fileSize_t size = 0;
            is.read(reinterpret_cast<char *>(&size), sizeof(nanovdb::io::fileSize_t));
            if (!is)
                return fail("Failed to read NanoVDB BLOSC chunk size");
            consumed += sizeof(nanovdb::io::fileSize_t);
            if (size == 0 || size > kMaxChunkBytes + 65536ULL ||
                size > availLimit - consumed)
                return fail("NanoVDB BLOSC chunk size out of bounds");
            std::unique_ptr<char[]> tmp(new char[size]);
            is.read(tmp.get(), static_cast<std::streamsize>(size));
            if (!is)
                return fail("Failed to read NanoVDB BLOSC chunk");
            consumed += size;
            const nanovdb::io::fileSize_t chunk =
                residual < kMaxChunkBytes ? residual : kMaxChunkBytes;
            const int count = blosc_decompress_ctx(tmp.get(), data, size_t(chunk), 1);
            if (count < 1)
                return fail("Internal read error in BLOSC");
            if (count != int(chunk))
                return fail("BLOSC failed on byte size");
            data += size_t(chunk);
            residual -= chunk;
        } while (residual > 0);
#else
        return fail("BLOSC compression codec was disabled during build");
#endif
        break;
    }
    case nanovdb::io::Codec::NONE:
        if (residual > availLimit)
            return fail("NanoVDB grid truncated in stream");
        is.read(data, static_cast<std::streamsize>(residual));
        if (!is)
            return fail("Failed to read Tree from file");
        break;
    default:
        return fail("Unsupported NanoVDB compression codec");
    }

    const char *validErr = nullptr;
    if (!validateAnyGridBuffer(handle.data(), handle.size(), &validErr))
        return fail(validErr ? validErr : "Invalid NanoVDB grid structure");
    return true;
}

}  // namespace detail

/// Non-throwing, bounds-checked NanoVDB reader (sets *errOut on failure).
template <typename BufferT = nanovdb::HostBuffer>
inline nanovdb::GridHandle<BufferT> tryReadGrid(std::istream &is,
                                                const std::string &gridName,
                                                std::string *errOut,
                                                const BufferT &buffer = BufferT()) {
    if (errOut)
        errOut->clear();
    const auto key = nanovdb::io::stringHash(gridName);
    nanovdb::io::Segment s;
    bool got = false;
    while (true) {
        if (!detail::tryReadSegment(is, s, &got, errOut))
            return nanovdb::GridHandle<BufferT>();
        if (!got)
            break;
        uint64_t rem = 0;
        const bool hasRem = detail::streamRemainingBytes(is, rem);
        uint64_t seek = 0;
        for (auto &m : s.meta) {
            if (m.nameKey == key && m.gridName == gridName) {
                if (!detail::safeSkipStream(is, seek, hasRem, rem)) {
                    if (errOut)
                        *errOut = "Failed to seek to NanoVDB grid";
                    return nanovdb::GridHandle<BufferT>();
                }
                const uint64_t remAfter = hasRem ? (rem - seek) : 0;
                if (!detail::validateGridMetaForRead(m.gridSize, m.fileSize,
                                                     s.header.codec, hasRem, remAfter,
                                                     errOut))
                    return nanovdb::GridHandle<BufferT>();
                nanovdb::GridHandle<BufferT> handle(
                    BufferT::create(m.gridSize, &buffer));
                if (!detail::tryReadPayload(is, handle, s.header.codec, m.fileSize,
                                            errOut))
                    return nanovdb::GridHandle<BufferT>();
                return handle;
            } else {
                seek += m.fileSize;
            }
        }
        if (!detail::safeSkipStream(is, seek, hasRem, rem)) {
            if (errOut)
                *errOut = "Failed to skip NanoVDB segment";
            return nanovdb::GridHandle<BufferT>();
        }
    }
    return nanovdb::GridHandle<BufferT>();  // empty handle (not found, no error)
}

template <typename BufferT = nanovdb::HostBuffer>
inline nanovdb::GridHandle<BufferT> tryReadGrid(const std::string &fileName,
                                                const std::string &gridName,
                                                std::string *errOut,
                                                const BufferT &buffer = BufferT()) {
    if (errOut)
        errOut->clear();
    std::ifstream is(fileName, std::ios::in | std::ios::binary);
    if (!is.is_open()) {
        if (errOut)
            *errOut = "Unable to open file named \"" + fileName + "\" for input";
        return nanovdb::GridHandle<BufferT>();
    }
    return tryReadGrid<BufferT>(is, gridName, errOut, buffer);
}

}  // namespace nanovdb_safe
}  // namespace pbrt

#endif  // PBRT_UTIL_NANOVDB_VALIDATE_H
