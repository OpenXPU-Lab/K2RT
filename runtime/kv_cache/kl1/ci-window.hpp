// SPDX-License-Identifier: Apache-2.0
// Host-only allocation for the KV contract tests. Real device checks stay intact.
#pragma once
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <sys/mman.h>

namespace test_window {
static_assert(sizeof(uintptr_t) == 8, "the KL1 host test needs 64-bit pointers");
constexpr uintptr_t width = 1ULL << 32;
static size_t before_wrap;
static void *reservation;
static size_t reserved;

static bool acquire(void **p, size_t n) {
    assert(n && n <= (width >> 1) && !reservation);
    if (!before_wrap) {
        // Natural alignment to the next binary size contains every subrange
        // in a single upper word, independently of ASLR and heap history.
        size_t alignment = 256;
        while (alignment < n) alignment <<= 1;
        if (posix_memalign(p, alignment, n)) return false;
        const auto addr = reinterpret_cast<uintptr_t>(*p);
        assert((addr >> 32) == ((addr + n - 1) >> 32));
        return true;
    }
    // Reserve address space without mapping over any existing object. Only
    // the small test arena is touched. The rest stays uncommitted.
    assert(before_wrap <= n && !(before_wrap & 255));
    reserved = width + n;
    reservation = mmap(nullptr, reserved, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    assert(reservation != MAP_FAILED);
    const auto raw = reinterpret_cast<uintptr_t>(reservation);
    const auto offset = (0 - raw - before_wrap) & (width - 1);
    assert(offset + n <= reserved);
    *p = static_cast<unsigned char *>(reservation) + offset;
    before_wrap = 0;
    return true;
}

static void release(void *p) {
    if (!reservation) {
        std::free(p);
        return;
    }
    assert(munmap(reservation, reserved) == 0);
    reservation = nullptr;
    reserved = 0;
}
} // namespace test_window
