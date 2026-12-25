// SPDX-License-Identifier: Apache-2.0
static k2rt_dense_root_v1 group_token56(K2Bridge& bridge,const ggml_tensor* t) {
    auto b=buffer_of(t);
    auto& r=b->scratch_root;
    if(!b->type->scratch){
        GGML_ASSERT(!r.owner && !r.id);
        return {};
    }
    GGML_ASSERT(b->type->scratch==&bridge && bridge.scratch.capacity && r.owner && r.id);
    return r;
}
