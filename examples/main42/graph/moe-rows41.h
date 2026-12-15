#pragma once

#include "moe-main41.h"

namespace k2rt_main41 {

inline bool host_rows(const ggml_tensor * tensor, enum ggml_type type,
                      int64_t first, int64_t second, int64_t third, size_t row_axis,
                      int64_t rows, size_t values) {
    if (!tensor || !tensor->data || tensor->type != type || tensor->ne[0] != first ||
            tensor->ne[1] != second || tensor->ne[2] != third || tensor->ne[3] != 1 ||
            tensor->nb[0] != sizeof(uint32_t) || !tensor->buffer ||
            !ggml_backend_buffer_is_host(tensor->buffer)) {
        return false;
    }
    const size_t row_bytes = sizeof(uint32_t) * values;
    const size_t stride = tensor->nb[row_axis];
    if (stride < row_bytes || stride % alignof(uint32_t) != 0 ||
            reinterpret_cast<uintptr_t>(tensor->data) % alignof(uint32_t) != 0 ||
            static_cast<uint64_t>(rows - 1) > (std::numeric_limits<size_t>::max() - row_bytes) / stride) {
        return false;
    }
    const size_t span = (rows - 1) * stride + row_bytes;
    if (span != ggml_nbytes(tensor)) {
        return false;
    }
    const auto base = reinterpret_cast<uintptr_t>(ggml_backend_buffer_get_base(tensor->buffer));
    const auto data = reinterpret_cast<uintptr_t>(tensor->data);
    const size_t capacity = ggml_backend_buffer_get_size(tensor->buffer);
    return base && data >= base && data - base <= capacity && span <= capacity - (data - base);
}

struct RoutedRow {
    std::array<float, width> x;
    std::array<int32_t, slots> ids;
    std::array<float, slots> coefficients;

    void capture(const ggml_tensor * source, const ggml_tensor * routes, const ggml_tensor * weights,
                 size_t row) {
        ggml_backend_tensor_get(source, x.data(), row * source->nb[1], sizeof(x));
        ggml_backend_tensor_get(routes, ids.data(), row * routes->nb[1], sizeof(ids));
        ggml_backend_tensor_get(weights, coefficients.data(), row * weights->nb[2], sizeof(coefficients));
    }
};

inline void run_rows(ggml_tensor * dst, int ith, int nth, void * userdata) {
    if (ith != 0) {
        return;
    }
    const auto layer = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(userdata) - 1);
    int64_t row = 0;
    try {
        require(nth > 0 && layer < layers && selected(layer) && config().rowwise,
                "invalid rowwise callback arguments");
        require(dst && dst->ne[1] > 1, "rowwise callback requires multiple rows");
        const int64_t rows = dst->ne[1];
        const auto * source = dst->src[0];
        const auto * routes = dst->src[1];
        const auto * weights = dst->src[2];
        require(host_rows(dst, GGML_TYPE_F32, width, rows, 1, 1, rows, width) &&
                host_rows(source, GGML_TYPE_F32, width, rows, 1, 1, rows, width) &&
                host_rows(routes, GGML_TYPE_I32, slots, rows, 1, 1, rows, slots) &&
                host_rows(weights, GGML_TYPE_F32, 1, slots, rows, 2, rows, slots) &&
                weights->nb[1] == sizeof(float), "invalid rowwise host layout, stride or residency");

        // Inputs are immutable for this graph node. Check every row before opening
        // or submitting to the provider, then reread one row at a time.
        RoutedRow input;
        for (row = 0; row < rows; ++row) {
            input.capture(source, routes, weights, row);
            validate_input(input.ids, input.coefficients, input.x, layer);
        }
        std::array<float, width> result;
        for (row = 0; row < rows; ++row) {
            input.capture(source, routes, weights, row);
            result.fill(std::numeric_limits<float>::quiet_NaN());
            runtime().compute(layer, input.ids.data(), input.coefficients.data(), input.x.data(), result.data());
            ggml_backend_tensor_set(dst, result.data(), row * dst->nb[1], sizeof(result));
        }
        std::fprintf(stderr, "K2RT41 event=rowwise layer=%u rows=%lld\n", layer, static_cast<long long>(rows));
    } catch (const std::exception & error) {
        const int close_status = runtime().finish();
        GGML_ABORT("K2RT41 rowwise layer=%u row=%lld close_status=%d: %s",
                   layer, static_cast<long long>(row), close_status, error.what());
    }
}

} // namespace k2rt_main41
