#include "llama.h"
#include "moe-rows41.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"

#include <array>
#include <cstdio>
#include <string_view>

constexpr int rows = 4;
constexpr int width = 2048;
constexpr int padded_x = width + 16;
constexpr int padded_ids = 256;
constexpr int slots = 8;

static void launch(ggml_backend_t backend, int first, int count, std::string_view mode) {
    auto * ctx = ggml_init({1024 * 1024, nullptr, true});
    const bool multi = count != 1;
    const size_t x_width = multi ? padded_x : width;
    const size_t id_width = multi ? padded_ids : slots;
    auto * x_storage = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, x_width, count);
    auto * ids_storage = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, id_width, count);
    auto * weights = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, slots, count);
    auto * x = multi ? ggml_view_2d(ctx, x_storage, width, count, x_storage->nb[1], 0) : x_storage;
    auto * ids = multi ? ggml_view_2d(ctx, ids_storage, slots, count, ids_storage->nb[1], 0) : ids_storage;
    if (mode == "bad-stride") {
        ids->nb[1] = (slots - 1) * sizeof(int32_t);
    }
    ggml_tensor * inputs[] = {x, ids, weights};
    auto * node = ggml_custom_4d(ctx, GGML_TYPE_F32, width, count, 1, 1, inputs, 3,
            multi ? k2rt_main41::run_rows : k2rt_main41::run, 1, k2rt_main41::layer_arg(7));
    ggml_set_name(node, "ffn_moe_out-7");
    auto * consumed = ggml_add(ctx, node, x);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, consumed);
    auto storage = ggml_backend_alloc_ctx_tensors(ctx, backend);
    std::array<float, padded_x> activation;
    std::array<int32_t, padded_ids> selected;
    std::array<float, slots> coefficients;
    for (int i = 0; i < count; ++i) {
        const auto row = first + i;
        activation.fill(-99.0f);
        selected.fill(-99);
        for (int j = 0; j < width; ++j) {
            activation[j] = static_cast<float>(j) / 64.0f + row;
        }
        for (int j = 0; j < slots; ++j) {
            selected[j] = 32 * row + j * 3;
            coefficients[j] = float(1 + (j + row) % 8) / 36.0f;
        }
        if (mode == "bad-row" && i == 1) {
            selected[1] = selected[0];
        }
        ggml_backend_tensor_set(x_storage, activation.data(), i * x_storage->nb[1], x_width * sizeof(float));
        ggml_backend_tensor_set(ids_storage, selected.data(), i * ids_storage->nb[1], id_width * sizeof(int32_t));
        ggml_backend_tensor_set(weights, coefficients.data(), i * weights->nb[2], sizeof(coefficients));
    }
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    std::array<float, width> result;
    for (int i = 0; i < count; ++i) {
        ggml_backend_tensor_get(consumed, result.data(), i * consumed->nb[1], sizeof(result));
        GGML_ASSERT(std::fwrite(result.data(), sizeof(float), result.size(), stdout) == result.size());
    }
    ggml_backend_buffer_free(storage);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        return 2;
    }
    const std::string_view mode(argv[1]);
    llama_backend_init();
    auto backend = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(backend, 4);
    if (mode == "series") {
        for (int row = 0; row < rows; ++row) {
            launch(backend, row, 1, mode);
        }
    } else {
        launch(backend, 0, rows, mode);
    }
    ggml_backend_free(backend);
    llama_backend_free();
    return 0;
}
