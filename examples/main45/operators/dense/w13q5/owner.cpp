/* SPDX-License-Identifier: Apache-2.0 */
#include "owner.h"
#include <chrono>
#include <cstring>

namespace {
static_assert(K2RT_V04_ARGS == 17, "original W13 requires the MAIN41 provider");
using U = uint64_t;
using Clock = std::chrono::steady_clock;

struct Shape { U k, n; };
constexpr Shape shapes[] = {{2048, 12288}, {4096, 2048}};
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

int32_t finish(k2rt45_w13q5_binding_v1 &binding, bool success) {
    auto &b = binding.fold;
    if (!success) b.retire = 1;
    const auto *r = binding.active;
    b.finish(b.context, r, success ? 1 : 0);
    binding.active = nullptr;
    binding.before = {};
    return success ? K2RT41_OK : K2RT41_FAILED;
}

k2rt_v04_arg u32(U value) { return {value, 0, 0, K2RT_V04_U32, 0}; }
}  // namespace

extern "C" int32_t k2rt45_q5k_w13_k4_m1_submit_v1(k2rt45_w13q5_binding_v1 *binding,
                                                  const k2rt41_request_v1 *r, k2rt41_stats_v1 *s) {
    if (!s || s->size != sizeof(*s)) return K2RT41_INVALID;
    *s = {};
    s->size = sizeof(*s);
    if (!binding || binding->size != sizeof(*binding) || !r || r->size != sizeof(*r) ||
        !r->views || r->count != K2RT45_W13Q5_VIEW_COUNT || r->params || r->params_bytes ||
        binding->shape < K2RT45_W13Q5_QKVZ || binding->shape > K2RT45_W13Q5_OUT || binding->active)
        return K2RT41_INVALID;
    auto &b = binding->fold;
    if (b.size != sizeof(b) || !b.native || b.pd > 1 || !b.owner || !b.generation || !b.kernel ||
        !binding->encoder || !binding->product || b.kernel == binding->encoder || b.kernel == binding->product ||
        binding->encoder == binding->product || b.retire || !b.acquire || !b.finish ||
        !equal(b.manifest_sha256, K2RT45_W13Q5_MANIFEST) || !equal(r->manifest_sha256, K2RT45_W13Q5_MANIFEST))
        return K2RT41_INVALID;
    if (!equal(r->operation, "dense.m1") || !equal(r->implementation, K2RT45_W13Q5_IMPL) ||
        !equal(r->numeric_contract, K2RT45_W13Q5_NUMERIC)) return K2RT41_UNSUPPORTED;

    const auto shape = shapes[binding->shape - 1];
    const U k = shape.k, n = shape.n, blocks = k / 256, groups = k / 32, tiles = n / 32;
    const U xb = align64(blocks * 292), qb = 4 * k + 1024, ab = align64((blocks + groups) * 4);
    const Spec specs[K2RT45_W13Q5_VIEW_COUNT] = {
        {"x", "Q8_K", "k2rt.q8k.row-pad64.v1", 2, K2RT41_READ, xb, {1, blocks}, {xb, 292}},
        {"low", "Q5_K", "k2rt.q5k.w13.low.v1", 2, K2RT41_READ, n * k / 2, {tiles, groups}, {512 * groups, 512}},
        {"header", "Q5_K", "k2rt.q5k.headers.v1", 2, K2RT41_READ, n * blocks * 16, {n, blocks}, {blocks * 16, 16}},
        {"high", "U8", "k2rt.q5k.w13.high-mask.v1", 4, K2RT41_READ, n * groups * 4,
         {tiles, groups, 4, 32}, {groups * 128, 128, 32, 1}},
        {"unit", "F16", "k2rt.w13.ones.v1", 2, K2RT41_READ, n * groups * 2, {tiles, groups}, {groups * 64, 64}},
        {"params", "F32", "k2rt.w13.unit-params.v1", 2, K2RT41_READ, 64, {1, 16}, {64, 4}},
        {"q", "I8", "k2rt.q8k.w13.tail1024.v1", 2, K2RT41_WRITE, qb, {1, qb}, {qb, 1}},
        {"aux", "Q8_K", "k2rt.q8k.gain-block-sum32-pad64.v1", 2, K2RT41_WRITE, ab, {1, 1}, {ab, ab}},
        {"subset", "I16", "k2rt.q8k.k4.subset-mask.v1", 4, K2RT41_WRITE, groups * 256,
         {blocks, 8, 8, 16}, {2048, 256, 32, 2}},
        {"p", "F32", "k2rt.w13.integer.v1", 2, K2RT41_WRITE, n * groups * 4, {tiles, groups}, {groups * 128, 128}},
        {"y", "F32", "row_major.v1", 2, K2RT41_WRITE, n * 4, {1, n}, {n * 4, 4}},
    };
    constexpr auto X = K2RT45_W13Q5_X, LOW = K2RT45_W13Q5_LOW, HEADER = K2RT45_W13Q5_HEADER;
    constexpr auto HIGH = K2RT45_W13Q5_HIGH, UNIT = K2RT45_W13Q5_UNIT, PARAMS = K2RT45_W13Q5_PARAMS;
    constexpr auto Q = K2RT45_W13Q5_Q, AUX = K2RT45_W13Q5_AUX, SUBSET = K2RT45_W13Q5_SUBSET;
    constexpr auto P = K2RT45_W13Q5_P, Y = K2RT45_W13Q5_Y;
    k2rt_v04_arg a[K2RT45_W13Q5_VIEW_COUNT]{};
    for (unsigned i = 0; i < K2RT45_W13Q5_VIEW_COUNT; ++i) {
        const auto &view = r->views[i];
        if (!matches(view, specs[i], b)) return K2RT41_INVALID;
        for (unsigned j = 0; j < i; ++j) {
            const auto &prior = r->views[j];
            if (view.allocation == prior.allocation && view.offset < prior.offset + prior.bytes &&
                prior.offset < view.offset + view.bytes) return K2RT41_INVALID;
        }
        a[i] = {view.allocation, view.offset, view.bytes, K2RT_V04_PTR, 0};
    }

    const k2rt_v04_arg encode[] = {a[X], a[Q], a[AUX], a[SUBSET]};
    constexpr auto one = 0x3f800000;
    const k2rt_v04_arg product[] = {a[P], a[LOW], a[Q], u32(k), u32(n), u32(1), u32(0), u32(n), u32(2),
                                   u32(8), u32(one), u32(one), u32(one), u32(1), a[UNIT], u32(0), a[PARAMS]};
    const k2rt_v04_arg fold[] = {a[P], a[HEADER], a[AUX], a[HIGH], a[SUBSET], a[Y]};
    struct Stage { U handle; const k2rt_v04_arg *args; size_t count; };
    const Stage stages[] = {{binding->encoder, encode, 4}, {binding->product, product, 17}, {b.kernel, fold, 6}};

    k2rt_v04_report before{};
    if (k2rt_v04_report_state(b.native, &before) || !healthy(before, b.pd) || before.pending_mask)
        return K2RT41_FAILED;
    binding->active = r;
    if (!b.acquire(b.context, r)) {
        binding->active = nullptr;
        return K2RT41_INVALID;
    }
    binding->before = before;
    for (const auto &stage : stages) {
        if (k2rt_v04_validate_launch(b.native, b.pd, stage.handle, stage.args, stage.count))
            return finish(*binding, false);
    }
    const auto start = Clock::now();
    int rc = 0;
    for (const auto &stage : stages) {
        rc = k2rt_v04_launch(b.native, b.pd, stage.handle, stage.args, stage.count);
        if (rc) break;
        ++s->launches;
    }
    s->submit_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
    return rc ? finish(*binding, false) : K2RT45_W13Q5_SUBMITTED;
}

extern "C" int32_t k2rt45_q5k_w13_k4_m1_complete_v1(k2rt45_w13q5_binding_v1 *binding,
                                                    const k2rt41_request_v1 *r, int32_t wait_status) {
    if (!binding || binding->size != sizeof(*binding) || !r || r != binding->active) return K2RT41_INVALID;
    auto &b = binding->fold;
    if (wait_status) return finish(*binding, false);
    k2rt_v04_report after{};
    const auto &before = binding->before;
    if (k2rt_v04_report_state(b.native, &after) || !healthy(after, b.pd) ||
        !unchanged_resources(before, after) || after.launch_attempts - before.launch_attempts != 3 ||
        after.launches - before.launches != 3) return finish(*binding, false);
    if (after.pending_mask == (1U << b.pd) && after.waits == before.waits) return K2RT45_W13Q5_SUBMITTED;
    return finish(*binding, !after.pending_mask && after.waits - before.waits == 1);
}
