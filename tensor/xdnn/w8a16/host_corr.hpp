// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>

static bool k2rt_w8_host_corr_available() {
    return __builtin_cpu_supports("avx") && __builtin_cpu_supports("f16c");
}

// The device result has already rounded to FP16. Preserve the separate
// FP32 multiplication and round-to-nearest FP16 used at the legacy boundary.
__attribute__((target("avx,f16c")))
static void k2rt_w8_host_corr(void *buffer, const float *factor, int m, int n) {
    auto *bytes = static_cast<unsigned char *>(buffer);
    for (int row = 0; row < m; ++row) {
        auto *ptr = bytes + std::size_t(row) * n * sizeof(uint16_t);
        for (int column = 0; column < n; column += 8) {
            auto *at = ptr + column * sizeof(uint16_t);
            __m128i packed;
            std::memcpy(&packed, at, sizeof packed);
            const auto scaled = _mm256_mul_ps(_mm256_cvtph_ps(packed), _mm256_loadu_ps(factor + column));
            packed = _mm256_cvtps_ph(scaled, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            std::memcpy(at, &packed, sizeof packed);
        }
    }
}
#else
static bool k2rt_w8_host_corr_available() { return false; }
static void k2rt_w8_host_corr(void *, const float *, int, int) {}
#endif
