/* SPDX-License-Identifier: Apache-2.0 */
#include <chrono>
#include "shared-async46.h"
#include "ggml-cpu.h"
#include <cassert>

void cpu_route(ggml_tensor * dst, int ith, int, void *) {
    if (ith) return;
    auto & r = k2rt_main41::runtime();
    if (!r.decline) {
        const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (r.phase != 1 && std::chrono::steady_clock::now() < end) std::this_thread::yield();
        assert(r.phase == 1);
        r.phase = 2;
    }
    k2rt46_shared_async::Row input{};
    ggml_backend_tensor_get(dst->src[0], input.data(), 0, sizeof(input));
    for (float & value : input) value += 1;
    ggml_backend_tensor_set(dst, input.data(), 0, sizeof(input));
}
int main() {
    setenv("K2RT46_SHARED_ASYNC", "1", 1);
    auto cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 4);
    ggml_init_params params{ggml_tensor_overhead()*24 + ggml_graph_overhead(), nullptr, true};
    auto * ctx = ggml_init(params);
    auto * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2048);
    auto * launch = k2rt46_shared_async::launch_node(ctx, x, 0);
    auto * view = ggml_view_2d(ctx, launch, 2048, 1, launch->nb[1], 0);
    ggml_tensor * inputs[] = {view};
    auto * routed = ggml_custom_4d(ctx, GGML_TYPE_F32, 2048, 1, 1, 1, inputs, 1, cpu_route, 1, nullptr);
    auto * shared = k2rt46_shared_async::join_node(ctx, launch, routed, 0);
    auto * y1 = ggml_add(ctx, routed, shared);
    auto * launch2 = k2rt46_shared_async::launch_node(ctx, y1, 1);
    auto * view2 = ggml_view_2d(ctx, launch2, 2048, 1, launch2->nb[1], 0);
    ggml_tensor * inputs2[] = {view2};
    auto * routed2 = ggml_custom_4d(ctx, GGML_TYPE_F32, 2048, 1, 1, 1, inputs2, 1, cpu_route, 1, nullptr);
    auto * shared2 = k2rt46_shared_async::join_node(ctx, launch2, routed2, 1);
    auto * y = ggml_add(ctx, routed2, shared2);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    auto sched = ggml_backend_sched_new(&cpu, nullptr, 1, 32, false, false);
    assert(ggml_backend_sched_alloc_graph(sched, graph));
    k2rt46_shared_async::Row input{}, output{};
    for (unsigned run = 0; run < 3; ++run) {
        k2rt_main41::runtime().phase = 0;
        k2rt_main41::runtime().hits = 0;
        k2rt_main41::runtime().decline = run == 2;
        input.fill(static_cast<float>(run));
        ggml_backend_tensor_set(x, input.data(), 0, sizeof(input));
        {
            k2rt46_shared_async::GraphScope scope(sched);
            assert(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS);
        }
        ggml_backend_tensor_get(y, output.data(), 0, sizeof(output));
        for (float value : output) assert(value == static_cast<float>(run*9+4));
    }
    assert(k2rt_main41::runtime().fallback == 2);
    ggml_backend_sched_free(sched);
    ggml_free(ctx);
    ggml_backend_free(cpu);
}
