// SPDX-License-Identifier: Apache-2.0
// Revalidate adopted handles before dereferencing their cached aliases.
// Keep the graph's runtime_mutex locked through the entire submission.
static bool group_adopted56(const ggml_tensor* t) {
    const auto* p=static_cast<const tensor_parts*>(t->src[0]->extra);
    return p->common_weight[0].model.id!=0;
}
static void group_weight56(const tensor_parts* p,const ggml_tensor* w) {
    const auto& slot=p->common_weight[0];
    if(!slot.model.id)return;
    GGML_ASSERT(buffer_of(w)==p->model_owner && p->model_owner->model_weights &&
                !slot.original && slot.alias && q4_model_api().borrow_common);
    void* ptr=nullptr;
    q4_model_require(q4_model_api().borrow_common(&slot.model,&kunlun::runtime_mutex(),&ptr),
                     "group-borrow");
    GGML_ASSERT(ptr==slot.alias);
}
