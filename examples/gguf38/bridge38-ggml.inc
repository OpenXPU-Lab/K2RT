// SPDX-License-Identifier: Apache-2.0
#include "bridge38-policy.h"
#include <map>
#include <mutex>
#include <string>
#include <tuple>

namespace {

bool bridge38_compute(const ggml_tensor * node) {
    if (!(node->flags & GGML_TENSOR_FLAG_COMPUTE)) return false;
    switch (node->op) {
        case GGML_OP_NONE: case GGML_OP_VIEW: case GGML_OP_RESHAPE:
        case GGML_OP_TRANSPOSE: case GGML_OP_PERMUTE: return false;
        default: return true;
    }
}

bool bridge38_prefix(const char * value, const char * prefix) {
    return std::strncmp(value, prefix, std::strlen(prefix)) == 0;
}

bool bridge38_cpu_allowed(const ggml_tensor * node) {
    const auto * w = node->src[0];
    switch (node->op) {
        case GGML_OP_MUL_MAT:
            if (!w || !node->src[1]) return false;
            if (w->type == GGML_TYPE_Q6_K && std::strcmp(w->name, "output.weight") == 0) return true;
            return (w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_F32) &&
                   (bridge38_prefix(node->name, "kq-") || bridge38_prefix(node->name, "kqv-") ||
                    bridge38_prefix(node->name, "kqv_wo-") || bridge38_prefix(node->name, "kqv_out-") ||
                    bridge38_prefix(node->name, "kqv_merged-"));
        case GGML_OP_GET_ROWS:
            return w && (std::strcmp(w->name, "token_embd.weight") == 0 ||
                         w->type == GGML_TYPE_F32 || w->type == GGML_TYPE_F16);
        case GGML_OP_DUP: case GGML_OP_CPY: case GGML_OP_CONT: case GGML_OP_SET_ROWS:
        case GGML_OP_SOFT_MAX: case GGML_OP_ROPE: case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_ADD: case GGML_OP_MUL: case GGML_OP_RMS_NORM:
        case GGML_OP_SCALE: case GGML_OP_GLU:
            return true;
        case GGML_OP_UNARY:
            return ggml_get_unary_op(node) == GGML_UNARY_OP_SILU;
        default: return false;
    }
}

using Bridge38GraphKey = std::tuple<std::string, std::string, std::string, std::string,
                                    std::int64_t, std::int64_t, std::int64_t>;
struct Bridge38GraphCounts {
    std::mutex mutex;
    std::map<Bridge38GraphKey, std::uint64_t> counts;
    ~Bridge38GraphCounts() {
        for (const auto & item : counts) {
            const auto & [phase, device, op, dtype, m, k, n] = item.first;
            std::fprintf(stderr, "K2RT38_GRAPH phase=%s device=%s op=%s src0=%s m=%lld k=%lld n=%lld count=%llu\n",
                         phase.c_str(), device.c_str(), op.c_str(), dtype.c_str(), (long long) m,
                         (long long) k, (long long) n, (unsigned long long) item.second);
        }
    }
};

void bridge38_graph(ggml_backend_t backend, const ggml_cgraph * graph, bool completed) {
    using namespace k2rt_bridge38;
    const auto run = mode();
    if (run == Mode::off) return;
    const auto dev = ggml_backend_get_device(backend);
    const char * name = dev ? ggml_backend_dev_name(dev) : "unknown";
    const bool cpu = dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU;
    const bool kunlun = std::strcmp(name, "KUNLUN0") == 0 || std::strcmp(name, "KUNLUN1") == 0;
    static Bridge38GraphCounts log;
    for (int i = 0; i < graph->n_nodes; ++i) {
        const auto * node = graph->nodes[i];
        if (!bridge38_compute(node)) continue;
        const auto * w = node->src[0];
        const bool q4 = node->op == GGML_OP_MUL_MAT && w && w->type == GGML_TYPE_Q4_0;
        const char * op = ggml_op_name(node->op);
        const auto k = w ? w->ne[0] : 0;
        const auto m = node->ne[1], n = node->ne[0];
        if (!completed) {
            if (run != Mode::route) continue;
            if ((!cpu && !kunlun) || (cpu && !bridge38_cpu_allowed(node))) {
                std::fprintf(stderr, "K2RT38_NODE device=%s op=%s src0=%s\n", name, op, w ? w->name : "-");
                reject(q4 ? "q4_cpu_or_other_backend" : "undeclared_backend_or_cpu_op", node->name, -1, m, k, n);
            }
            if (q4 && select(m, k, n) == Projection::reject) {
                reject("unlisted_q4_shape", w->name, -1, m, k, n);
            }
        } else {
            std::lock_guard<std::mutex> lock(log.mutex);
            ++log.counts[{phase(), cpu ? "CPU" : name, op, w ? ggml_type_name(w->type) : "none", m, k, n}];
        }
    }
}

} // namespace
