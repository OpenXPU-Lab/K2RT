#pragma once

namespace k2rt_stacked {
constexpr unsigned clusters = 4, cores = 16, workers = clusters * cores;
constexpr unsigned physical_m = 32, planes = 3, scale_words = 16;
constexpr unsigned output_limit = 131072, cache_words = 16, vector_words = 8;
constexpr unsigned abi_words = 11;

#ifdef K2RT_STACKED_DEVICE_SOURCE
#define K2RT_STACKED_INLINE static __device__ __attribute__((always_inline)) inline
#else
#define K2RT_STACKED_INLINE inline
#endif

// Sequence 00, 01, 10, 11, 02, 20, 12, 21, 22.
K2RT_STACKED_INLINE unsigned activation_plane(unsigned t) { return t < 4 ? t / 2 : t == 4 ? 0 : t == 6 ? 1 : 2; }
K2RT_STACKED_INLINE unsigned weight_plane(unsigned t) { return t < 4 ? t % 2 : t == 5 ? 0 : t == 7 ? 1 : 2; }

K2RT_STACKED_INLINE bool valid(unsigned n, unsigned folds, unsigned terms) {
    return (folds == 1 || folds == 3) && n && n % cache_words == 0 &&
           n <= output_limit / (folds == 1 ? 3u : 9u) && (terms == 6 || terms == 9);
}
#undef K2RT_STACKED_INLINE
}
