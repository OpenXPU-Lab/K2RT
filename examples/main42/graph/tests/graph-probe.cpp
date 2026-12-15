// SPDX-License-Identifier: Apache-2.0
#include "ggml-alloc.h"
#include "ggml-cpu.h"

#include <array>
#include <cstdio>

int main() {
    ggml_time_init();
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 4);
    auto * ctx = ggml_init({1 << 20, nullptr, true});

    auto * tokens = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, 2048, 16);
    auto * ple = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, 32, 16);
    auto * rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);
    auto * scores = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 4);
    ggml_set_name(tokens, "token_embd.weight");
    ggml_set_name(ple, "per_layer_token_embd.weight");

    auto * token_embed = ggml_get_rows(ctx, tokens, rows);
    auto * ple_embed = ggml_get_rows(ctx, ple, rows);
    auto * top8 = ggml_argsort_top_k(ctx, scores, 8);
    ggml_set_name(token_embed, "model.input_embed");
    ggml_set_name(ple_embed, "ple_embed");
    ggml_set_name(top8, "ffn_moe_topk-3");
    auto * result = ggml_sqr(ctx, ggml_scale(ctx, token_embed, 0.25f));
    ggml_set_name(result, "probe-3");
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, ple_embed);
    ggml_build_forward_expand(graph, top8);
    ggml_build_forward_expand(graph, result);
    ggml_backend_buffer_t storage = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    std::array<uint16_t, 2048 * 16> tok_table;
    std::array<uint16_t, 32 * 16> ple_table;
    const std::array<int32_t, 4> rid = {0, 3, 7, 12};
    std::array<float, 256 * 4> logits;
    for (size_t r = 0; r < 16; ++r) {
        for (size_t i = 0; i < 2048; ++i) {
            tok_table[r * 2048 + i] = 0x3f80 + 4 * r + i % 4;
        }
        for (size_t i = 0; i < 32; ++i) {
            ple_table[r * 32 + i] = 0x3f80 + 4 * r + i % 4;
        }
    }
    for (size_t r = 0; r < 4; ++r) {
        for (size_t j = 0; j < 256; ++j) {
            logits[r * 256 + j] = float((j + 8 * r) % 256);
        }
    }
    ggml_backend_tensor_set(tokens, tok_table.data(), 0, sizeof(tok_table));
    ggml_backend_tensor_set(ple, ple_table.data(), 0, sizeof(ple_table));
    ggml_backend_tensor_set(rows, rid.data(), 0, sizeof(rid));
    ggml_backend_tensor_set(scores, logits.data(), 0, sizeof(logits));
    GGML_ASSERT(ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS);
    std::array<float, 2048 * 4> computed;
    ggml_backend_tensor_get(result, computed.data(), 0, sizeof(computed));
    GGML_ASSERT(std::fwrite(computed.data(), sizeof(float), computed.size(), stdout) == computed.size());
    std::array<float, 32 * 4> ple_computed;
    ggml_backend_tensor_get(ple_embed, ple_computed.data(), 0, sizeof(ple_computed));
    GGML_ASSERT(std::fwrite(ple_computed.data(), sizeof(float), ple_computed.size(), stdout) == ple_computed.size());
    std::array<int32_t, 8> selected;
    for (size_t r = 0; r < 4; ++r) {
        ggml_backend_tensor_get(top8, selected.data(), r * top8->nb[1], sizeof(selected));
        for (size_t i = 0; i < 8; ++i) {
            GGML_ASSERT(selected[i] == int32_t(255 - i - 8 * r));
        }
    }
    ggml_backend_buffer_free(storage);
    ggml_backend_free(cpu);
    ggml_free(ctx);
}
