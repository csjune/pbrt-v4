// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#include <pbrt/util/pstd.h>

#include <pbrt/util/check.h>
#include <pbrt/util/memory.h>

#include <algorithm>
#include <limits>
#include <memory>

namespace pstd {

namespace pmr {

memory_resource::~memory_resource() {}

class NewDeleteResource : public memory_resource {
    void *do_allocate(size_t size, size_t alignment) {
#if defined(PBRT_HAVE__ALIGNED_MALLOC)
        return _aligned_malloc(size, alignment);
#elif defined(PBRT_HAVE_POSIX_MEMALIGN)
        void *ptr;
        if (alignment < sizeof(void *))
            return malloc(size);
        if (posix_memalign(&ptr, alignment, size) != 0)
            ptr = nullptr;
        return ptr;
#else
        return memalign(alignment, size);
#endif
    }

    void do_deallocate(void *ptr, size_t bytes, size_t alignment) {
        if (!ptr)
            return;
#if defined(PBRT_HAVE__ALIGNED_MALLOC)
        _aligned_free(ptr);
#else
        free(ptr);
#endif
    }

    bool do_is_equal(const memory_resource &other) const noexcept {
        return this == &other;
    }
};

static NewDeleteResource *ndr;

memory_resource *new_delete_resource() noexcept {
    if (!ndr)
        ndr = new NewDeleteResource;
    return ndr;
}

static memory_resource *defaultMemoryResource = new_delete_resource();

memory_resource *set_default_resource(memory_resource *r) noexcept {
    memory_resource *orig = defaultMemoryResource;
    defaultMemoryResource = r;
    return orig;
}

memory_resource *get_default_resource() noexcept {
    return defaultMemoryResource;
}

void *monotonic_buffer_resource::do_allocate(size_t bytes, size_t align) {
#ifndef NDEBUG
    // Ensures that the monotonic_buffer_resource is used in the same
    // thread that originally created it. This is an attempt to catch race
    // conditions, since the class is, by design, not thread safe. Note
    // that this CHECK effectively assumes that these are being allocated
    // via something like ThreadLocal; there are perfectly reasonably ways
    // of allocating these in one thread and using them in another thread,
    // so this is tied to pbrt's current usage of them...
    //
    // (... and commented out since InternCache uses a single
    // monotonic_buffer_resource across multiple threads but protects its
    // use with a mutex.)
    //
    //CHECK(constructTID == std::this_thread::get_id());
#endif

    if (bytes > block_size)
        // We've got a big allocation; let the current block be so that
        // smaller allocations have a chance at using up more of it.
        return upstream->allocate(bytes, align);

    if (align == 0)
        align = 1;

    // The payload follows a block header, so an aligned offset alone
    // doesn't guarantee an aligned address. Account for the actual padding
    // both when checking the remaining space and when advancing the cursor.
    auto tryAllocate = [&]() -> void * {
        size_t remaining = current->size - current_pos;
        void *ptr = static_cast<char *>(current->ptr) + current_pos;
        if (!std::align(align, bytes, ptr, remaining))
            return nullptr;
        current_pos = current->size - remaining + bytes;
        return ptr;
    };
    if (current)
        if (void *ptr = tryAllocate())
            return ptr;

    // Even a full-block request may need padding after the header.
    constexpr size_t maxPayload = std::numeric_limits<size_t>::max() - sizeof(block);
    CHECK_LE(block_size, maxPayload);
    CHECK_LE(align - 1, maxPayload - bytes);
    current = allocate_block(std::max(block_size, bytes + (align - 1)));
    current_pos = 0;
    return tryAllocate();
}

}  // namespace pmr

}  // namespace pstd
