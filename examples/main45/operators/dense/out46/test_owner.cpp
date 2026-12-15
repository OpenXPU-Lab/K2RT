/* SPDX-License-Identifier: Apache-2.0 */
#include "owner.h"
#include <cassert>
#include <cstdio>
#include <initializer_list>

namespace {
using U = uint64_t;
constexpr unsigned count = 9;
constexpr U encode = 101, product = 102, fold = 103;

struct Mock {
    uint32_t pd;
    bool q6;
    unsigned view_count() const { return q6 ? 6 : 9; }
    unsigned stage_count() const { return q6 ? 2 : 3; }
    U handle(unsigned stage) const { return q6 && stage == 1 ? fold : encode + stage; }
    k2rt_v04_report counters{};
    unsigned acquisitions = 0, validations = 0, finishes = 0, published = 0, reports = 0;
    unsigned reject_validate = 0, fail_launch = 0;
    bool reject_acquire = false, fail_report = false, fail_wait = false, held = false;

    Mock(uint32_t pd_, bool out) : pd(pd_), q6(out) {
        counters.pd_mask = counters.pinned_mask = 1U << pd;
        counters.allocations = 20;
        counters.releases = 1;
        counters.bindings = 5;
        counters.code_h2d_bytes = counters.code_d2h_bytes = 40960;
        counters.launches = counters.launch_attempts = 200;
        counters.waits = 61;
    }

    k2rt_v04_session *session() { return reinterpret_cast<k2rt_v04_session *>(this); }
    U bytes(unsigned view) const {
        constexpr U q4[] = {4672,4194304,524288,524288,64,17408,576,1048576,8192};
        constexpr U q6_sizes[] = {16384,8388608,2097152,262144,1024,8192};
        return q6 ? q6_sizes[view] : q4[view];
    }
};

Mock &mock(k2rt_v04_session *s) { return *reinterpret_cast<Mock *>(s); }
int acquire(void *ctx, const k2rt41_request_v1 *r) {
    auto &m = *static_cast<Mock *>(ctx);
    assert(!m.held && r->count == m.view_count());
    ++m.acquisitions;
    m.held = !m.reject_acquire;
    return m.held;
}
void finish(void *ctx, const k2rt41_request_v1 *, int ok) {
    auto &m = *static_cast<Mock *>(ctx);
    assert(m.held);
    m.held = false;
    ++m.finishes;
    m.published += bool(ok);
}

struct Request {
    U dims[count][4], strides[count][4];
    k2rt41_view_v1 views[count]{};
    k2rt41_request_v1 request{};
    k2rt46_out_binding_v1 binding{};
    k2rt41_stats_v1 stats{};

    explicit Request(Mock &m) {
        const U q4_dims[count][4] = {{1,16},{64,128},{2048,16},{64,128},{1,16},{1,17408},{1,1},{64,128},{1,2048}};
        const U q4_strides[count][4] = {{4672,292},{65536,512},{256,16},{8192,64},{64,4},
                                       {17408,1},{576,576},{16384,128},{8192,4}};
        const U q6_dims[6][4] = {{1,4096},{64,256,16,32},{64,256,32},{256,32,32},{256},{1,2048}};
        const U q6_strides[6][4] = {{16384,4},{131072,512,32,1},{32768,128,4},{1024,32,1},{4},{8192,4}};
        const char *q4_names[] = {"x","low","header","unit","params","q","aux","p","y"};
        const char *q4_types[] = {"Q8_K","Q4_K","Q4_K","F16","F32","I8","Q8_K","F32","F32"};
        const char *q4_layouts[] = {"k2rt.q8k.row-pad64.v1","k2rt.q4k.w13.low.v1","k2rt.q4k.headers.v1",
            "k2rt.w13.ones.v1","k2rt.w13.unit-params.v1","k2rt.q8k.w13.tail1024.v1",
            "k2rt.q8k.gain-block-sum32-pad64.v1","k2rt.w13.integer.v1","row_major.v1"};
        const char *q6_names[] = {"x","w","scale","q","as","y"};
        const char *q6_types[] = {"F32","I8","F32","I8","F32","F32"};
        const char *q6_layouts[] = {"row_major.v1","k2rt.q6k.w8.n32k16.v1","k2rt.q6k.w8.n32k16.scales.v1",
            "k2rt.q6k.a8.k16.broadcast32.v1","k2rt.q6k.a8.k16.gain.v1","row_major.v1"};
        const uint32_t q6_ranks[] = {2,4,3,3,1,2};
        for (unsigned j = 0; j < m.view_count(); ++j) {
            for (unsigned d = 0; d < 4; ++d) {
                dims[j][d] = m.q6 ? q6_dims[j][d] : q4_dims[j][d];
                strides[j][d] = m.q6 ? q6_strides[j][d] : q4_strides[j][d];
            }
            views[j] = {sizeof(views[j]),m.pd,K2RT41_HBM,j < (m.q6 ? 3U : 5U) ? uint32_t(K2RT41_READ) : uint32_t(K2RT41_WRITE),
                46,7,j+1,9,256,m.bytes(j),m.q6 ? q6_names[j] : q4_names[j],m.q6 ? q6_types[j] : q4_types[j],
                m.q6 ? q6_layouts[j] : q4_layouts[j],m.q6 ? q6_ranks[j] : 2U,256,dims[j],strides[j]};
        }
        request = {sizeof(request),m.view_count(),"dense.m1",m.q6 ? K2RT46_OUT_Q6_IMPL : K2RT46_OUT_Q4_IMPL,
                   m.q6 ? K2RT46_OUT_Q6_NUMERIC : K2RT46_OUT_Q4_NUMERIC,K2RT46_OUT_MANIFEST,views,nullptr,0};
        const k2rt_dense_binding_v1 nested{sizeof(nested),m.pd,46,7,fold,m.session(),
                                          K2RT46_OUT_MANIFEST,&m,acquire,finish,0};
        binding = {sizeof(binding),m.q6 ? uint32_t(K2RT46_OUT_Q6) : uint32_t(K2RT46_OUT_Q4),
                   nested,encode,m.q6 ? 0 : product,nullptr,{}};
        stats.size = sizeof(stats);
    }

    int submit() { return k2rt46_gdn_out_m1_submit_v1(&binding, &request, &stats); }
    int complete(int wait_status = 0) { return k2rt46_gdn_out_m1_complete_v1(&binding, &request, wait_status); }
};

void verify(const Mock &m, U kernel, const k2rt_v04_arg *a, size_t n) {
    constexpr U one = 0x3f800000;
    const U args_encode[] = {1,6,7};
    const U args_product[] = {8,2,6,4096,2048,1,0,2048,2,8,one,one,one,1,4,0,5};
    const U args_fold[] = {8,3,7,9};
    const U args_quant[] = {4,5,1,4096,0};
    const U args_onchip[] = {6,2,4,4096,2048,3,5};
    const U *expected = m.q6 ? (kernel == encode ? args_quant : args_onchip) :
        kernel == encode ? args_encode : kernel == product ? args_product : args_fold;
    if (m.q6) assert((kernel == encode && n == 5) || (kernel == fold && n == 7));
    else assert((kernel == encode && n == 3) || (kernel == product && n == 17) || (kernel == fold && n == 4));
    for (size_t i = 0; i < n; ++i) {
        const bool pointer = m.q6 ? (kernel == encode ? i < 3 : i < 3 || i > 4) :
            kernel != product || i < 3 || i == 14 || i == 16;
        assert(a[i].value == expected[i] && a[i].reserved == 0);
        assert(a[i].kind == (pointer ? K2RT_V04_PTR : K2RT_V04_U32));
        assert(a[i].offset == (pointer ? 256U : 0U));
        assert(a[i].bytes == (pointer ? m.bytes(static_cast<unsigned>(a[i].value - 1)) : 0U));
    }
}
}  // namespace

extern "C" k2rt_status k2rt_v04_report_state(k2rt_v04_session *s, k2rt_v04_report *out) {
    auto &m = mock(s);
    ++m.reports;
    if (m.fail_report) return 1;
    *out = m.counters;
    return 0;
}
extern "C" k2rt_status k2rt_v04_validate_launch(k2rt_v04_session *s, uint32_t pd, U kernel,
                                               const k2rt_v04_arg *a, size_t n) {
    auto &m = mock(s);
    assert(m.held && pd == m.pd && m.counters.launch_attempts == 200 && kernel == m.handle(m.validations));
    verify(m, kernel, a, n);
    return ++m.validations == m.reject_validate;
}
extern "C" k2rt_status k2rt_v04_launch(k2rt_v04_session *s, uint32_t pd, U kernel,
                                      const k2rt_v04_arg *a, size_t n) {
    auto &m = mock(s);
    assert(m.held && pd == m.pd && m.validations == m.stage_count() && m.counters.waits == 61);
    assert(kernel == m.handle(m.counters.launch_attempts - 200));
    verify(m, kernel, a, n);
    if (++m.counters.launch_attempts == 200 + m.fail_launch) return 1;
    ++m.counters.launches;
    m.counters.pending_mask = 1U << pd;
    return 0;
}
extern "C" k2rt_status k2rt_v04_wait(k2rt_v04_session *s, uint32_t pd) {
    auto &m = mock(s);
    assert(m.held && pd == m.pd && m.counters.pending_mask);
    ++m.counters.waits;
    if (m.fail_wait) return 1;
    m.counters.pending_mask = 0;
    return 0;
}

int main() {
    for (bool out : {false, true}) {
        for (uint32_t pd : {0U, 1U}) {
            Mock m(pd, out);
            Request r(m);
            assert(r.submit() == K2RT46_OUT_SUBMITTED);
            assert(r.stats.launches == m.stage_count() && !r.stats.waits && !r.stats.h2d_bytes && !r.stats.d2h_bytes && !r.stats.d2d_bytes);
            assert(m.held && m.counters.waits == 61 && !m.finishes && r.binding.active == &r.request);
            assert(r.submit() == K2RT41_INVALID);
            auto other = r.request;
            assert(k2rt46_gdn_out_m1_complete_v1(&r.binding, &other, 0) == K2RT41_INVALID);
            assert(r.complete() == K2RT46_OUT_SUBMITTED && m.held && !m.finishes);
            assert(r.complete(k2rt_v04_wait(m.session(), pd)) == K2RT41_OK);
            assert(m.finishes == 1 && m.published == 1 && !m.held && !r.binding.active && !r.binding.ordered.retire);
            assert(r.complete() == K2RT41_INVALID && m.finishes == 1);
        }
        for (unsigned stage = 1; stage <= (out ? 2U : 3U); ++stage) {
            Mock validation(0, out);
            validation.reject_validate = stage;
            Request r(validation);
            assert(r.submit() == K2RT41_FAILED && !r.stats.launches && validation.counters.launch_attempts == 200);
            assert(validation.finishes == 1 && !validation.published && r.binding.ordered.retire);
            Mock launch(1, out);
            launch.fail_launch = stage;
            Request t(launch);
            assert(t.submit() == K2RT41_FAILED && t.stats.launches == stage-1 && launch.counters.waits == 61);
            assert(launch.finishes == 1 && !launch.published && t.binding.ordered.retire && !t.binding.active);
        }
        for (unsigned drift = 0; drift < 6; ++drift) {
            Mock m(0, out);
            Request r(m);
            assert(r.submit() == K2RT46_OUT_SUBMITTED);
            m.fail_wait = drift == 0;
            const auto status = k2rt_v04_wait(m.session(), 0);
            if (drift == 1) ++m.counters.copy_bytes;
            if (drift == 2) ++m.counters.waits;
            if (drift == 3) ++m.counters.launch_attempts;
            if (drift == 4) m.fail_report = true;
            if (drift == 5) m.counters.ambiguous_mask = 1;
            assert(r.complete(status) == K2RT41_FAILED && m.finishes == 1 && !m.published && r.binding.ordered.retire);
        }
        Mock rejected(0, out);
        rejected.reject_acquire = true;
        Request r(rejected);
        assert(r.submit() == K2RT41_INVALID && !r.binding.active && !r.binding.ordered.retire && !rejected.finishes);
        Mock metadata(0, out);
        for (unsigned i = 0; i < metadata.view_count(); ++i) {
            Request bad(metadata);
            --bad.views[i].bytes;
            assert(bad.submit() == K2RT41_INVALID);
        }
        Request stale(metadata);
        --stale.views[2].generation;
        assert(stale.submit() == K2RT41_INVALID);
        Request alias(metadata);
        alias.views[metadata.view_count()-1].allocation = alias.views[0].allocation;
        assert(alias.submit() == K2RT41_INVALID);
        Request handle(metadata);
        handle.binding.front = handle.binding.ordered.kernel;
        assert(handle.submit() == K2RT41_INVALID);
        Request shape(metadata);
        shape.binding.format = out ? K2RT46_OUT_Q4 : K2RT46_OUT_Q6;
        assert(shape.submit() == K2RT41_INVALID);
        Request contract(metadata);
        contract.request.numeric_contract = "other";
        assert(contract.submit() == K2RT41_UNSUPPORTED);
        assert(!metadata.reports && !metadata.acquisitions);
        Request busy(metadata);
        metadata.counters.pending_mask = 1;
        assert(busy.submit() == K2RT41_FAILED && !metadata.acquisitions);
    }
    std::puts("PASS Out46 Q4 and Q6 async chains, both PDs, ABI, guards, sticky failures and external completion");
}
