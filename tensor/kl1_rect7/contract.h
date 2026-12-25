#pragma once

namespace rect {
constexpr unsigned clusters = 4, cores = 16, workers = clusters * cores;
constexpr unsigned physical_m = 32, activation_planes = 3, weight_planes = 2, scale_words = 16;
constexpr unsigned cache_words = 16, vector_words = 8, abi_words = 11, terms = 6;

#ifdef K2RT_RECT_DEVICE
#define K2RT_RECT_INLINE static __device__ __attribute__((always_inline)) inline
#else
#define K2RT_RECT_INLINE inline
#endif

K2RT_RECT_INLINE bool valid(unsigned n, unsigned rows, unsigned folds) {
    return rows && rows <= physical_m && (folds == 1 || (folds == 3 && rows == 1)) &&
           n && n % cache_words == 0 && n <= 131072 / (weight_planes * folds);
}
#undef K2RT_RECT_INLINE
}
