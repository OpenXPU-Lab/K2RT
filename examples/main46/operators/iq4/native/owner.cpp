/* SPDX-License-Identifier: Apache-2.0 */
#include "owner.h"
#include <chrono>
#include <cstring>

namespace {
static_assert(K2RT_V04_ARGS == 17, "IQ4_XS W8 requires the MAIN41 provider");
using U = uint64_t;
using Clock = std::chrono::steady_clock;

struct Shape { U k, logical_n, physical_n; };
constexpr Shape shapes[] = {{2048,12288,12288}, {4096,2048,2048}};

struct Spec {
    const char *name, *dtype, *layout;
    uint32_t rank, access;
    U bytes, dims[4], strides[4];
};
bool equal(const char *a, const char *b) { return a && b && !std::strcmp(a, b); }
bool ready(const k2rt_v04_report &r, uint32_t pd) {
    return (r.pd_mask & (1U << pd)) && (r.pinned_mask & (1U << pd)) && !r.pending_mask && !r.ambiguous_mask &&
           !r.failed && !r.closing && !r.status && !r.sdk && !r.release_status && !r.release_sdk;
}
bool matches(const k2rt41_view_v1 &v, const Spec &s, const k2rt_dense_binding_v1 &b) {
    if (v.size != sizeof(v) || v.pd != b.pd || v.pool != K2RT41_HBM || v.access != s.access ||
        v.owner != b.owner || v.generation != b.generation || !v.allocation || !v.write_id ||
        v.alignment < 256 || (v.alignment & (v.alignment - 1)) || v.offset % v.alignment ||
        v.bytes != s.bytes || v.offset > UINT64_MAX - v.bytes || v.rank != s.rank ||
        !v.dims || !v.byte_strides || !equal(v.name, s.name) || !equal(v.dtype, s.dtype) ||
        !equal(v.layout, s.layout)) return false;
    for (uint32_t i = 0; i < s.rank; ++i) {
        if (v.dims[i] != s.dims[i] || v.byte_strides[i] != s.strides[i]) return false;
    }
    return true;
}
k2rt_v04_arg u32(U value) { return {value, 0, 0, K2RT_V04_U32, 0}; }
U ns_since(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}
}  // namespace

extern "C" int32_t k2rt45_iq4xs_w8_m1_v1(void *opaque, const k2rt41_request_v1 *r, k2rt41_stats_v1 *s) {
    if (!s || s->size != sizeof(*s)) return K2RT41_INVALID;
    *s = {};
    s->size = sizeof(*s);
    auto *binding = static_cast<k2rt45_iq4_binding_v1 *>(opaque);
    if (!binding || binding->size != sizeof(*binding) || !r || r->size != sizeof(*r) ||
        !r->views || r->count != K2RT45_IQ4_VIEW_COUNT || r->params || r->params_bytes)
        return K2RT41_INVALID;
    auto &b = binding->ordered;
    if (b.size != sizeof(b) || !b.native || b.pd > 1 || !b.owner || !b.generation ||
        !b.kernel || !binding->encoder || !binding->fold || b.kernel == binding->encoder ||
        b.kernel == binding->fold || binding->encoder == binding->fold || b.retire ||
        !b.acquire || !b.finish || !equal(b.manifest_sha256, K2RT45_IQ4_MANIFEST) ||
        !equal(r->manifest_sha256, K2RT45_IQ4_MANIFEST)) return K2RT41_INVALID;
    if (!equal(r->operation, "dense.m1") || !equal(r->implementation, K2RT45_IQ4_IMPL) ||
        !equal(r->numeric_contract, K2RT45_IQ4_NUMERIC)) return K2RT41_UNSUPPORTED;

    const auto &x = r->views[K2RT45_IQ4_X];
    const auto &y = r->views[K2RT45_IQ4_Y];
    if (x.size != sizeof(x) || x.rank != 2 || !x.dims ||
        y.size != sizeof(y) || y.rank != 2 || !y.dims) return K2RT41_INVALID;
    const Shape *shape = nullptr;
    for (const auto &row : shapes) {
        if (x.dims[1] == row.k / 256 && y.dims[1] == row.logical_n) {
            shape = &row;
            break;
        }
    }
    if (!shape) return K2RT41_UNSUPPORTED;

    const U k = shape->k, n = shape->physical_n, ng = k / 32, nt = n / 32, nb = k / 256;
    const U xb = nb * 320;
    const Spec specs[K2RT45_IQ4_VIEW_COUNT] = {
        {"x", "Q8_K", "k2rt.q8k.pad320.v1", 2, K2RT41_READ, xb, {1, nb}, {xb, 320}},
        {"w", "I8", "k2rt.w8.n32k32.i8.v1", 4, K2RT41_READ, n*k,
         {nt,ng,32,32}, {ng*1024,1024,32,1}},
        {"s", "I8", "iq4xs.n32k32.signed-scale.v1", 3, K2RT41_READ, n*ng,
         {nt,ng,32}, {ng*32,32,1}},
        {"d", "F32", "iq4xs.n32k256.widened-half.v1", 3, K2RT41_READ, n*nb*4,
         {nt,nb,32}, {nb*128,128,4}},
        {"q", "I8", "k2rt.w8.k32.broadcast32.v1", 3, K2RT41_WRITE, ng*1024,
         {ng,32,32}, {1024,32,1}},
        {"gain", "F32", "k2rt.q8k.gain-pad64.v1", 1, K2RT41_WRITE, 64, {nb}, {4}},
        {"p", "F32", "iq4xs.n32k32.integer-dot.v1", 3, K2RT41_WRITE, n*ng*4,
         {nt,ng,32}, {ng*128,128,4}},
        {"y", "F32", "row_major.v1", 2, K2RT41_WRITE, n*4, {1,n}, {n*4,4}},
    };
    k2rt_v04_arg args[K2RT45_IQ4_VIEW_COUNT]{};
    for (unsigned i = 0; i < K2RT45_IQ4_VIEW_COUNT; ++i) {
        const auto &view = r->views[i];
        if (!matches(view, specs[i], b)) return K2RT41_INVALID;
        for (unsigned j = 0; j < i; ++j) {
            const auto &prior = r->views[j];
            if (view.allocation == prior.allocation && view.offset < prior.offset + prior.bytes &&
                prior.offset < view.offset + view.bytes) return K2RT41_INVALID;
        }
        args[i] = {view.allocation, view.offset, view.bytes, K2RT_V04_PTR, 0};
    }

    const k2rt_v04_arg convert[] = {
        args[K2RT45_IQ4_X], args[K2RT45_IQ4_Q], args[K2RT45_IQ4_GAIN], u32(k),
    };
    const k2rt_v04_arg mac[] = {
        args[K2RT45_IQ4_P], args[K2RT45_IQ4_W], args[K2RT45_IQ4_Q], u32(k), u32(n),
    };
    const k2rt_v04_arg fold[] = {
        args[K2RT45_IQ4_P], args[K2RT45_IQ4_S], args[K2RT45_IQ4_D],
        args[K2RT45_IQ4_GAIN], args[K2RT45_IQ4_Y], u32(k), u32(n),
    };
    const struct Command { U handle; const k2rt_v04_arg *args; size_t n; } commands[] = {
        {binding->encoder,convert,4}, {b.kernel,mac,5}, {binding->fold,fold,7},
    };
    k2rt_v04_report pre{}, post{};
    if (k2rt_v04_report_state(b.native, &pre) || !ready(pre, b.pd)) return K2RT41_FAILED;
    if (!b.acquire(b.context, r)) return K2RT41_INVALID;
    const auto fail = [&]() {
        b.retire = 1;
        b.finish(b.context, r, 0);
        return K2RT41_FAILED;
    };
    for (const auto &op : commands)
        if (k2rt_v04_validate_launch(b.native,b.pd,op.handle,op.args,op.n)) return fail();
    auto start = Clock::now();
    for (const auto &op : commands) {
        if (k2rt_v04_launch(b.native,b.pd,op.handle,op.args,op.n)) {
            s->submit_ns = ns_since(start);
            return fail();
        }
        ++s->launches;
    }
    s->submit_ns = ns_since(start);
    start = Clock::now();
    const int rc = k2rt_v04_wait(b.native, b.pd);
    s->wait_ns = ns_since(start);
    s->waits = 1;
    if (rc || k2rt_v04_report_state(b.native, &post) || !ready(post, b.pd)) return fail();
    s->h2d_bytes = post.h2d_bytes - pre.h2d_bytes;
    s->d2h_bytes = post.d2h_bytes - pre.d2h_bytes;
    s->d2d_bytes = post.copy_bytes - pre.copy_bytes;
    if (post.launch_attempts - pre.launch_attempts != 3 || post.launches - pre.launches != 3 ||
        post.waits - pre.waits != 1 || s->h2d_bytes || s->d2h_bytes || s->d2d_bytes ||
        post.allocations != pre.allocations || post.releases != pre.releases ||
        post.bindings != pre.bindings || post.code_h2d_bytes != pre.code_h2d_bytes ||
        post.code_d2h_bytes != pre.code_d2h_bytes || post.pd_mask != pre.pd_mask ||
        post.pinned_mask != pre.pinned_mask) return fail();
    b.finish(b.context, r, 1);
    return K2RT41_OK;
}

