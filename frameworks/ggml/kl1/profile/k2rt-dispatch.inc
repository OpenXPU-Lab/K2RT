// SPDX-License-Identifier: Apache-2.0
// GGML v3 views are relative to an existing normal Kunlun buffer.
static k2rt_dense_span_v1 k2_span(const ggml_tensor * t, uint64_t bytes) {
    GGML_ASSERT(t);
    auto * root = buffer_of(t);
    GGML_ASSERT(t && t->data && root && root->base && root->type &&
                root->type->id == 0 && !root->type->split);
    const auto base = reinterpret_cast<uintptr_t>(root->base);
    const auto address = reinterpret_cast<uintptr_t>(t->data);
    GGML_ASSERT(address >= base && root->size <= UINTPTR_MAX - base &&
                bytes && bytes <= root->size && address-base <= root->size-bytes);
    return k2rt_dense_span_v1{base,root->size,address-base,0,0};
}
static bool k2_matrix(const ggml_tensor * t, int columns, int rows) {
    return t && t->type == GGML_TYPE_F32 && t->ne[0] == columns && t->ne[1] == rows &&
           t->ne[2] == 1 && t->ne[3] == 1 && t->nb[0] == 4 && t->nb[1] == size_t(columns)*4;
}

// No speculative retries. A dispatch error after admission belongs to the owner.
static bool k2_project(backend_context * ctx, int pd, const ggml_tensor * node,
                       const tensor_parts * parts, int k, int n, int m) {
    auto & bridge = ctx->common;
    if (pd || !bridge.handle) return false;
    if (!node || !parts || k < 32 || k > 16384 || k%32 || n < 1 || n > 32000 ||
        m < 1 || m > 4096 || !k2_matrix(node->src[1],k,m) || !k2_matrix(node,n,m)) {
        ++bridge.bypass;
        return false;
    }
    const ggml_tensor * w = node->src[0];
    auto & native = *parts->common_weight[pd];
    GGML_ASSERT(w && w->type == GGML_TYPE_Q4_0 && w->data == native.data() &&
                parts->ptr[pd] == w->data && w->ne[0] == k && w->ne[1] == n &&
                w->ne[2] == 1 && w->ne[3] == 1 && native.info().payload_bytes <= parts->physical[pd]);
    k2rt_dense_weight_ref_v1 ref{};
    ref.common = &native;
    ref.packed = k2_span(w,parts->physical[pd]);
    ref.generation = native.generation();
    ref.common_runtime = &kunlun::runtime_mutex();
    const auto x = k2_span(node->src[1],uint64_t(k)*m*4);
    const auto y = k2_span(node,uint64_t(n)*m*4);
    bridge.allocated_x = std::max(bridge.allocated_x,size_t(x.bytes));
    bridge.allocated_y = std::max(bridge.allocated_y,size_t(y.bytes));
    kunlun::select(pd);
    K2Bridge::require(bridge.api.run_device(bridge.handle,&ref,uint32_t(m),&x,&y),"mul-mat");
    ++bridge.ordinary[m > 1];
    bridge.observe(k,n,m,false);
    return true;
}
