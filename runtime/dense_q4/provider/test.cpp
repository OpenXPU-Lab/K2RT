// SPDX-License-Identifier: Apache-2.0
// C table contract test. No Common, XRE, model or device.
#include "managed.hpp"
#include <cassert>

namespace {
using namespace k2rt::q4;
int owner, object, mutex_id, wrong;
k2rt_model_q4_state model{};
unsigned calls, borrows;
k2rt_status terminal;
constexpr uint32_t K = 2048, N = 6144;
constexpr uint64_t raw = uint64_t(K / 32) * N * 18;
constexpr uint64_t storage = raw + 256;

k2rt_status state(const k2rt_model_q4_token *t, k2rt_model_q4_state *s) {
    if (t->id != 71) return K2RT_OWNER;
    *s = model;
    return K2RT_OK;
}
k2rt_status borrow(const k2rt_model_q4_token *t, const void *mutex, void **out) {
    assert(t->id == 71 && !*out);
    ++borrows;
    if (mutex != &mutex_id) return K2RT_OWNER;
    *out = &object;
    return K2RT_OK;
}
k2rt_status plan(const k2rt_dense_shape_v1 *s, uint32_t m, k2rt_dense_device_plan_v1 *p) {
    if (s->k != K || s->n != N) return K2RT_UNSUPPORTED;
    p->host_plan = {raw, storage, uint64_t(K)*m*4, uint64_t(N)*m*4, 0};
    return K2RT_OK;
}
k2rt_status run(k2rt_dense_q4 *ctx, const k2rt_dense_weight_ref_v1 *ref, uint32_t rows,
                const k2rt_dense_span_v1 *x, const k2rt_dense_span_v1 *y) {
    ++calls;
    assert(ctx == reinterpret_cast<k2rt_dense_q4 *>(&owner));
    assert(ref->common == &object && ref->generation == 3 && ref->packed.offset == 256);
    assert(x->base == 0x2000 && y->base == x->base && x->offset == 8 && rows > 0);
    if (y->offset < x->offset + uint64_t(K)*rows*4) return K2RT_INVALID;
    return terminal;
}
} // namespace

int main() {
    k2rt_dense_q4_api_v11 d{};
    d.base.major = 1;
    d.base.minor = 1;
    d.base.bytes = sizeof d;
    d.plan_device = plan;
    d.run_device = run;
    k2rt_model_q4_api_v1 a{};
    a.major = 1;
    a.bytes = sizeof a;
    a.state = state;
    a.borrow_common = borrow;
    model = {3, 1, storage, raw, 0, K2RT_MODEL_Q4_V7, K2RT_MODEL_Q4_NEOX, 0, 0};
    const k2rt_dense_span_v1 packed{0x80000000, storage+256, 256, 0, 0};
    k2rt_dense_weight_ref_v1 ref{nullptr, &object, packed, 3, &mutex_id};
    k2rt_dense_span_v1 x{0x2000, 64u << 20, 8, 0, 0}, y = x;
    y.offset = 8 + uint64_t(K)*512*4;
    k2rt_model_q4_token token{71};
    auto dispatch = [&](uint32_t m) {
        return k2rt::q4::project(d, reinterpret_cast<k2rt_dense_q4 *>(&owner),
                                  a, token, ref, K, N, m, x, y);
    };
    auto rejected = [&](k2rt::q4::Reason reason) {
        auto r = dispatch(1);
        assert(!r.completed() && !r.entered && r.reason == reason && r.status != K2RT_OK && !calls);
    };
    using k2rt::q4::Reason;
    --d.base.bytes; rejected(Reason::api); ++d.base.bytes;
    --token.id; rejected(Reason::model); ++token.id;
    ++model.generation; rejected(Reason::generation); --model.generation;
    model.failed = K2RT_BACKEND; rejected(Reason::model); model.failed = 0;
    model.route = 7; rejected(Reason::representation); model.route = 1;
    --model.packed_capacity; rejected(Reason::extent); ++model.packed_capacity;
    y.pd = 1; rejected(Reason::domain); y.pd = 0;
    ++x.offset; rejected(Reason::extent); --x.offset;
    x.bytes = UINT64_MAX; rejected(Reason::extent); x.bytes = y.bytes;
    --ref.packed.bytes; rejected(Reason::extent); ++ref.packed.bytes;
    assert(!borrows);
    ref.common = &wrong; rejected(Reason::binding); ref.common = &object;
    ref.common_runtime = &wrong; rejected(Reason::binding); ref.common_runtime = &mutex_id;
    assert(borrows == 2);

    const uint32_t rows[] = {1, 17, 128, 129, 512};
    unsigned expected = 0;
    for (auto m : rows) {
        auto r = dispatch(m);
        assert(r.completed() && r.route == 1 && calls == ++expected);
        d.base.minor = 2;
        d.base.bytes = sizeof(k2rt_dense_q4_api_v12);
    }
    auto saved = y;
    y = x;
    const auto invalid = dispatch(1);
    assert(invalid.entered && !invalid.completed() && invalid.status == K2RT_INVALID && calls == ++expected);
    y = saved;
    terminal = K2RT_BACKEND;
    const auto error = dispatch(1);
    assert(error.entered && error.reason == Reason::execution && error.status == terminal);
    assert(!error.completed() && calls == expected + 1);
}
