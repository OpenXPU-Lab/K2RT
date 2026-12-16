/* SPDX-License-Identifier: Apache-2.0 */
#pragma once
#include "moe-main41.h"
#include <array>
#include <cstdlib>

namespace k2rt46_hc_graph {

template<class Loras>
inline bool eligible(const Loras * loras, int layer, int64_t rows) {
    const auto * env = std::getenv("K2RT46_HC_SHARED");
    return layer == 1 && rows == 1 && (!loras || loras->empty()) &&
           env && env[0] == '1' && env[1] == 0 && !k2rt_main41::config().library.empty();
}

inline bool weight(const ggml_tensor * t, ggml_type type, int64_t k, int64_t n) {
    return t && t->type == type && t->ne[0] == k && t->ne[1] == n &&
           t->ne[2] == 1 && t->ne[3] == 1;
}

inline void compute(ggml_tensor * dst, int ith, int nth, void * opaque) {
    if (ith) return;
    const auto role = *static_cast<const unsigned *>(opaque);
    auto * src = dst->src[0];
    try {
        k2rt_main41::require(nth > 0 && role < 3 &&
            ggml_is_contiguous(src) && ggml_is_contiguous(dst), "HC/shared tensor layout");
        std::array<float, 8192> x{};
        std::array<float, 2064> y{};
        ggml_backend_tensor_get(src, x.data(), 0, ggml_nbytes(src));
        k2rt_main41::runtime().hc_shared(1, role, x.data(), y.data());
        ggml_backend_tensor_set(dst, y.data(), 0, ggml_nbytes(dst));
    } catch (const std::exception & error) {
        const auto status = k2rt_main41::runtime().finish();
        GGML_ABORT("MAIN46 HC/shared: %s close_status=%d", error.what(), status);
    }
}

inline ggml_tensor * node(ggml_context * ctx, ggml_tensor * x, unsigned role) {
    static unsigned roles[] = {0, 1, 2};
    GGML_ASSERT(role < 3);
    GGML_ASSERT(weight(x, GGML_TYPE_F32, role == 2 ? 2048 : 8192, 1));
    ggml_tensor * args[] = {x};
    return ggml_custom_4d(ctx, GGML_TYPE_F32, role == 2 ? 2048 : 2064,
                         1, 1, 1, args, 1, compute, 1, &roles[role]);
}
} // namespace k2rt46_hc_graph
