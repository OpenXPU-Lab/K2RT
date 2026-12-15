#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "moe-main41.h"
#include <vector>

int main(int argc, char ** argv) {
    const bool wrong_shape = argc == 2 && std::strcmp(argv[1], "shape") == 0;
    const bool no_session = argc == 2 && std::strcmp(argv[1], "session") == 0;
    std::array<float, k2rt_main41::width> x_input{};
    x_input[0] = 4;
    if (!no_session) {
        std::array<int32_t, 8> ids{};
        std::array<float, 8> weights{};
        std::array<float, k2rt_main41::width> routed{};
        k2rt_main41::runtime().compute(7, ids.data(), weights.data(), x_input.data(), routed.data());
    }
    ggml_context * ctx = ggml_init({ 1024 * 1024, nullptr, true });
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 4);
    auto * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, wrong_shape ? 2047 : k2rt_main41::width);
    ggml_tensor * args[] = { x };
    auto * logits = ggml_custom_4d(ctx, GGML_TYPE_F32, k2rt_main41::head_rows, 1, 1, 1,
                                  args, 1, k2rt_main41::run_head, 1, nullptr);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, logits);
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    ggml_backend_tensor_set(x, x_input.data(), 0, ggml_nbytes(x));
    GGML_ASSERT(ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS);
    std::vector<float> result(k2rt_main41::head_rows);
    ggml_backend_tensor_get(logits, result.data(), 0, result.size() * sizeof(float));
    for (size_t row = 0; row < result.size(); ++row) {
        GGML_ASSERT(result[row] == static_cast<float>(row) + x_input[0]);
    }
    ggml_backend_buffer_free(buffer);
    ggml_backend_free(cpu);
    ggml_free(ctx);
    GGML_ASSERT(k2rt_main41::runtime().finish() == 0);
}
