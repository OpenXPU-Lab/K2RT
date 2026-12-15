/* SPDX-License-Identifier: Apache-2.0 */
#include "owner.h"
#include <chrono>
#include <cstring>

namespace {
static_assert(K2RT_V04_ARGS == 17, "original W13 requires the MAIN41 provider");
using U = uint64_t;
using Clock = std::chrono::steady_clock;

constexpr U k = 4096, n = 2048, blocks = k / 256, tiles = n / 32;
constexpr U align64(U n) { return (n + 63) & ~U(63); }

struct Spec {
    const char *name, *dtype, *layout;
    uint32_t rank, access;
    U bytes, dims[4], strides[4];
};
bool equal(const char *a, const char *b) { return a && b && !std::strcmp(a, b); }
bool healthy(const k2rt_v04_report &r, uint32_t pd) {
    const auto mask = 1U << pd;
    return (r.pd_mask & mask) && (r.pinned_mask & mask) && !r.ambiguous_mask && !r.failed &&
           !r.closing && !r.status && !r.sdk && !r.release_status && !r.release_sdk;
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

bool unchanged_resources(const k2rt_v04_report &before, const k2rt_v04_report &after) {
    return after.h2d_bytes == before.h2d_bytes && after.d2h_bytes == before.d2h_bytes &&
           after.copy_bytes == before.copy_bytes && after.allocations == before.allocations &&
           after.releases == before.releases && after.bindings == before.bindings &&
           after.code_h2d_bytes == before.code_h2d_bytes && after.code_d2h_bytes == before.code_d2h_bytes &&
           after.pd_mask == before.pd_mask && after.pinned_mask == before.pinned_mask;
}

int32_t finish(k2rt46_out_binding_v1 &binding, bool success) {
    auto &b = binding.ordered;
    if (!success) b.retire = 1;
    const auto *r = binding.active;
    b.finish(b.context, r, success ? 1 : 0);
    binding.active = nullptr;
    binding.before = {};
    return success ? K2RT41_OK : K2RT41_FAILED;
}

k2rt_v04_arg u32(U value) { return {value, 0, 0, K2RT_V04_U32, 0}; }
}  // namespace

extern "C" int32_t k2rt46_gdn_out_m1_submit_v1(k2rt46_out_binding_v1 *binding,
                                                  const k2rt41_request_v1 *r, k2rt41_stats_v1 *s) {
    if (!s || s->size != sizeof(*s)) return K2RT41_INVALID;
    *s = {};
    s->size = sizeof(*s);
    if (!binding || binding->size != sizeof(*binding) || !r || r->size != sizeof(*r) ||
        !r->views || r->params || r->params_bytes || binding->active ||
        (binding->format != K2RT46_OUT_Q4 && binding->format != K2RT46_OUT_Q6)) return K2RT41_INVALID;
    const bool q4 = binding->format == K2RT46_OUT_Q4;
    const unsigned view_count = q4 ? unsigned(K2RT46_Q4_COUNT) : unsigned(K2RT46_Q6_COUNT);
    auto &b = binding->ordered;
    if (r->count != view_count || b.size != sizeof(b) || !b.native || b.pd > 1 || !b.owner || !b.generation ||
        !b.kernel || !binding->front || b.kernel == binding->front || b.retire || !b.acquire || !b.finish ||
        !equal(b.manifest_sha256, K2RT46_OUT_MANIFEST) || !equal(r->manifest_sha256, K2RT46_OUT_MANIFEST))
        return K2RT41_INVALID;
    if (q4 ? (!binding->w13 || binding->w13 == b.kernel || binding->w13 == binding->front) : binding->w13 != 0)
        return K2RT41_INVALID;
    if (!equal(r->operation, "dense.m1") || !equal(r->implementation, q4 ? K2RT46_OUT_Q4_IMPL : K2RT46_OUT_Q6_IMPL) ||
        !equal(r->numeric_contract, q4 ? K2RT46_OUT_Q4_NUMERIC : K2RT46_OUT_Q6_NUMERIC)) return K2RT41_UNSUPPORTED;

    constexpr U q4_groups = k / 32, q6_groups = k / 16;
    constexpr U xb = align64(blocks * 292), qb = 4 * k + 1024, ab = align64((blocks + q4_groups) * 4);
    const Spec q4_specs[K2RT46_Q4_COUNT] = {
        {"x", "Q8_K", "k2rt.q8k.row-pad64.v1", 2, K2RT41_READ, xb, {1, blocks}, {xb, 292}},
        {"low", "Q4_K", "k2rt.q4k.w13.low.v1", 2, K2RT41_READ, n * k / 2, {tiles, q4_groups}, {512 * q4_groups, 512}},
        {"header", "Q4_K", "k2rt.q4k.headers.v1", 2, K2RT41_READ, n * blocks * 16, {n, blocks}, {blocks * 16, 16}},
        {"unit", "F16", "k2rt.w13.ones.v1", 2, K2RT41_READ, n * q4_groups * 2, {tiles, q4_groups}, {q4_groups * 64, 64}},
        {"params", "F32", "k2rt.w13.unit-params.v1", 2, K2RT41_READ, 64, {1, 16}, {64, 4}},
        {"q", "I8", "k2rt.q8k.w13.tail1024.v1", 2, K2RT41_WRITE, qb, {1, qb}, {qb, 1}},
        {"aux", "Q8_K", "k2rt.q8k.gain-block-sum32-pad64.v1", 2, K2RT41_WRITE, ab, {1, 1}, {ab, ab}},
        {"p", "F32", "k2rt.w13.integer.v1", 2, K2RT41_WRITE, n * q4_groups * 4, {tiles, q4_groups}, {q4_groups * 128, 128}},
        {"y", "F32", "row_major.v1", 2, K2RT41_WRITE, n * 4, {1, n}, {n * 4, 4}},
    };
    const Spec q6_specs[K2RT46_Q6_COUNT] = {
        {"x", "F32", "row_major.v1", 2, K2RT41_READ, k * 4, {1, k}, {k * 4, 4}},
        {"w", "I8", "k2rt.q6k.w8.n32k16.v1", 4, K2RT41_READ, n * k,
         {tiles, q6_groups, 16, 32}, {q6_groups * 512, 512, 32, 1}},
        {"scale", "F32", "k2rt.q6k.w8.n32k16.scales.v1", 3, K2RT41_READ, n * q6_groups * 4,
         {tiles, q6_groups, 32}, {q6_groups * 128, 128, 4}},
        {"q", "I8", "k2rt.q6k.a8.k16.broadcast32.v1", 3, K2RT41_WRITE, q6_groups * 1024,
         {q6_groups, 32, 32}, {1024, 32, 1}},
        {"as", "F32", "k2rt.q6k.a8.k16.gain.v1", 1, K2RT41_WRITE, q6_groups * 4, {q6_groups}, {4}},
        {"y", "F32", "row_major.v1", 2, K2RT41_WRITE, n * 4, {1, n}, {n * 4, 4}},
    };
    const Spec *specs = q4 ? q4_specs : q6_specs;
    k2rt_v04_arg a[K2RT46_Q4_COUNT]{};
    for (unsigned i = 0; i < view_count; ++i) {
        const auto &view = r->views[i];
        if (!matches(view, specs[i], b)) return K2RT41_INVALID;
        for (unsigned j = 0; j < i; ++j) {
            const auto &prior = r->views[j];
            if (view.allocation == prior.allocation && view.offset < prior.offset + prior.bytes &&
                prior.offset < view.offset + view.bytes) return K2RT41_INVALID;
        }
        a[i] = {view.allocation, view.offset, view.bytes, K2RT_V04_PTR, 0};
    }

    const k2rt_v04_arg encode[] = {a[K2RT46_Q4_X], a[K2RT46_Q4_Q], a[K2RT46_Q4_AUX]};
    constexpr auto one = 0x3f800000;
    const k2rt_v04_arg product[] = {a[K2RT46_Q4_P], a[K2RT46_Q4_LOW], a[K2RT46_Q4_Q], u32(k), u32(n),
        u32(1), u32(0), u32(n), u32(2), u32(8), u32(one), u32(one), u32(one), u32(1),
        a[K2RT46_Q4_UNIT], u32(0), a[K2RT46_Q4_PARAMS]};
    const k2rt_v04_arg fold[] = {a[K2RT46_Q4_P], a[K2RT46_Q4_HEADER], a[K2RT46_Q4_AUX], a[K2RT46_Q4_Y]};
    const k2rt_v04_arg quant[] = {a[K2RT46_Q6_Q], a[K2RT46_Q6_AS], a[K2RT46_Q6_X], u32(k), u32(0)};
    const k2rt_v04_arg onchip[] = {a[K2RT46_Q6_Y], a[K2RT46_Q6_W], a[K2RT46_Q6_Q], u32(k), u32(n),
                                  a[K2RT46_Q6_SCALE], a[K2RT46_Q6_AS]};
    struct Stage { U handle; const k2rt_v04_arg *args; size_t count; };
    const Stage q4_stages[] = {{binding->front, encode, 3}, {binding->w13, product, 17}, {b.kernel, fold, 4}};
    const Stage q6_stages[] = {{binding->front, quant, 5}, {b.kernel, onchip, 7}};
    const Stage *stages = q4 ? q4_stages : q6_stages;
    const unsigned stage_count = q4 ? 3 : 2;

    k2rt_v04_report before{};
    if (k2rt_v04_report_state(b.native, &before) || !healthy(before, b.pd) || before.pending_mask)
        return K2RT41_FAILED;
    binding->active = r;
    if (!b.acquire(b.context, r)) {
        binding->active = nullptr;
        return K2RT41_INVALID;
    }
    binding->before = before;
    for (unsigned i = 0; i < stage_count; ++i) {
        const auto &stage = stages[i];
        if (k2rt_v04_validate_launch(b.native, b.pd, stage.handle, stage.args, stage.count))
            return finish(*binding, false);
    }
    const auto start = Clock::now();
    int rc = 0;
    for (unsigned i = 0; i < stage_count; ++i) {
        const auto &stage = stages[i];
        rc = k2rt_v04_launch(b.native, b.pd, stage.handle, stage.args, stage.count);
        if (rc) break;
        ++s->launches;
    }
    s->submit_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
    return rc ? finish(*binding, false) : K2RT46_OUT_SUBMITTED;
}

extern "C" int32_t k2rt46_gdn_out_m1_complete_v1(k2rt46_out_binding_v1 *binding,
                                                    const k2rt41_request_v1 *r, int32_t wait_status) {
    if (!binding || binding->size != sizeof(*binding) || !r || r != binding->active) return K2RT41_INVALID;
    auto &b = binding->ordered;
    if (wait_status) return finish(*binding, false);
    k2rt_v04_report after{};
    const auto &before = binding->before;
    const auto stage_count = binding->format == K2RT46_OUT_Q4 ? 3U : 2U;
    if (k2rt_v04_report_state(b.native, &after) || !healthy(after, b.pd) ||
        !unchanged_resources(before, after) || after.launch_attempts - before.launch_attempts != stage_count ||
        after.launches - before.launches != stage_count) return finish(*binding, false);
    if (after.pending_mask == (1U << b.pd) && after.waits == before.waits) return K2RT46_OUT_SUBMITTED;
    return finish(*binding, !after.pending_mask && after.waits - before.waits == 1);
}
