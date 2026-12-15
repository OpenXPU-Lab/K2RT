/* SPDX-License-Identifier: Apache-2.0 */
#include "owner.h"
#include <chrono>
#include <cstring>

namespace {
static_assert(K2RT_V04_ARGS == 17, "W8 stream requires the MAIN41 provider");
using U = uint64_t;
using Clock = std::chrono::steady_clock;

struct Shape { U k, logical_n, physical_n; };
constexpr Shape shapes[] = {
    {8192, 260, 288}, {256, 8192, 8192}, {2048, 1024, 1024},
    {512, 2048, 2048}, {2048, 512, 512},
};
constexpr U align64(U n) { return (n + 63) & ~U(63); }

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

extern "C" int32_t k2rt44_q8_0_w8_stream_m1_v1(void *opaque, const k2rt41_request_v1 *r, k2rt41_stats_v1 *s) {
    if (!s || s->size != sizeof(*s)) return K2RT41_INVALID;
    *s = {};
    s->size = sizeof(*s);
    auto *binding = static_cast<k2rt44_w8stream_binding_v1 *>(opaque);
    if (!binding || binding->size != sizeof(*binding) || !r || r->size != sizeof(*r) ||
        !r->views || r->count != K2RT44_W8STREAM_VIEW_COUNT || r->params || r->params_bytes)
        return K2RT41_INVALID;
    auto &b = binding->ordered;
    if (b.size != sizeof(b) || !b.native || b.pd > 1 || !b.owner || !b.generation ||
        !b.kernel || !binding->encoder || b.kernel == binding->encoder || b.retire ||
        !b.acquire || !b.finish || !equal(b.manifest_sha256, K2RT44_W8STREAM_MANIFEST) ||
        !equal(r->manifest_sha256, K2RT44_W8STREAM_MANIFEST)) return K2RT41_INVALID;
    if (!equal(r->operation, "dense.m1") || !equal(r->implementation, K2RT44_W8STREAM_IMPL) ||
        !equal(r->numeric_contract, K2RT44_W8STREAM_NUMERIC)) return K2RT41_UNSUPPORTED;

    const auto &x = r->views[K2RT44_W8STREAM_X];
    const auto &y = r->views[K2RT44_W8STREAM_Y];
    if (x.size != sizeof(x) || x.rank != 2 || !x.dims ||
        y.size != sizeof(y) || y.rank != 2 || !y.dims) return K2RT41_INVALID;
    const Shape *shape = nullptr;
    for (const auto &row : shapes) {
        if (x.dims[1] == row.k / 32 && y.dims[1] == row.logical_n) {
            shape = &row;
            break;
        }
    }
    if (!shape) return K2RT41_UNSUPPORTED;

    const U k = shape->k, n = shape->physical_n, ng = k / 32, nt = n / 32;
    const U xb = align64(ng * 34);
    const Spec specs[K2RT44_W8STREAM_VIEW_COUNT] = {
        {"x", "Q8_0", "k2rt.q8_0.row-pad64.v1", 2, K2RT41_READ, xb, {1, ng}, {xb, 34}},
        {"w", "I8", "k2rt.w8.n32k32.i8.v1", 4, K2RT41_READ, n * k,
         {nt, ng, 32, 32}, {ng * 1024, 1024, 32, 1}},
        {"d", "F16", "k2rt.w8.n32k32.scales.v1", 3, K2RT41_READ, n * ng * 2,
         {nt, ng, 32}, {ng * 64, 64, 2}},
        {"q", "I8", "k2rt.w8.k32.broadcast32.v1", 3, K2RT41_WRITE, ng * 1024,
         {ng, 32, 32}, {1024, 32, 1}},
        {"as", "F16", "k2rt.w8.k32.gain-expanded-f16.v1", 2, K2RT41_WRITE,
         ng * 64, {ng, 32}, {64, 2}},
        {"y", "F32", "row_major.v1", 2, K2RT41_WRITE, n * 4, {1, shape->logical_n}, {n * 4, 4}},
    };
    k2rt_v04_arg args[K2RT44_W8STREAM_VIEW_COUNT]{};
    for (unsigned i = 0; i < K2RT44_W8STREAM_VIEW_COUNT; ++i) {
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
        args[K2RT44_W8STREAM_X], args[K2RT44_W8STREAM_Q], args[K2RT44_W8STREAM_AS], u32(k),
    };
    const k2rt_v04_arg ordered[] = {
        args[K2RT44_W8STREAM_Y], args[K2RT44_W8STREAM_W], args[K2RT44_W8STREAM_Q], u32(k), u32(n),
        args[K2RT44_W8STREAM_D], args[K2RT44_W8STREAM_AS],
    };
    k2rt_v04_report pre{}, post{};
    if (k2rt_v04_report_state(b.native, &pre) || !ready(pre, b.pd)) return K2RT41_FAILED;
    if (!b.acquire(b.context, r)) return K2RT41_INVALID;
    const auto fail = [&]() {
        b.retire = 1;
        b.finish(b.context, r, 0);
        return K2RT41_FAILED;
    };
    if (k2rt_v04_validate_launch(b.native, b.pd, binding->encoder, convert, 4) ||
        k2rt_v04_validate_launch(b.native, b.pd, b.kernel, ordered, 7)) return fail();

    auto start = Clock::now();
    int rc = k2rt_v04_launch(b.native, b.pd, binding->encoder, convert, 4);
    if (!rc) {
        ++s->launches;
        rc = k2rt_v04_launch(b.native, b.pd, b.kernel, ordered, 7);
    }
    s->submit_ns = ns_since(start);
    if (rc) return fail();
    ++s->launches;
    start = Clock::now();
    rc = k2rt_v04_wait(b.native, b.pd);
    s->wait_ns = ns_since(start);
    s->waits = 1;
    if (rc || k2rt_v04_report_state(b.native, &post) || !ready(post, b.pd)) return fail();
    s->h2d_bytes = post.h2d_bytes - pre.h2d_bytes;
    s->d2h_bytes = post.d2h_bytes - pre.d2h_bytes;
    s->d2d_bytes = post.copy_bytes - pre.copy_bytes;
    if (post.launch_attempts - pre.launch_attempts != 2 || post.launches - pre.launches != 2 ||
        post.waits - pre.waits != 1 || s->h2d_bytes || s->d2h_bytes || s->d2d_bytes ||
        post.allocations != pre.allocations || post.releases != pre.releases ||
        post.bindings != pre.bindings || post.code_h2d_bytes != pre.code_h2d_bytes ||
        post.code_d2h_bytes != pre.code_d2h_bytes || post.pd_mask != pre.pd_mask ||
        post.pinned_mask != pre.pinned_mask) return fail();
    b.finish(b.context, r, 1);
    return K2RT41_OK;
}

