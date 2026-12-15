/* SPDX-License-Identifier: Apache-2.0 */
#include "owner.h"
#include <cassert>
#include <cstdio>
#include <initializer_list>

namespace {
using U = uint64_t;
constexpr auto X = K2RT45_W13Q5_X, LOW = K2RT45_W13Q5_LOW, HEADER = K2RT45_W13Q5_HEADER;
constexpr auto HIGH = K2RT45_W13Q5_HIGH, UNIT = K2RT45_W13Q5_UNIT, PARAMS = K2RT45_W13Q5_PARAMS;
constexpr auto Q = K2RT45_W13Q5_Q, AUX = K2RT45_W13Q5_AUX, SUBSET = K2RT45_W13Q5_SUBSET;
constexpr auto P = K2RT45_W13Q5_P, Y = K2RT45_W13Q5_Y;
constexpr unsigned count = K2RT45_W13Q5_VIEW_COUNT;
constexpr U encode = 101, product = 102, fold = 103;

struct Mock {
    uint32_t pd;
    U k, n;
    k2rt_v04_report counters{};
    unsigned acquisitions = 0, validations = 0, finishes = 0, published = 0, reports = 0;
    unsigned reject_validate = 0, fail_launch = 0;
    bool reject_acquire = false, fail_report = false, fail_wait = false, held = false;

    Mock(uint32_t pd_, bool out) : pd(pd_), k(out ? 4096 : 2048), n(out ? 2048 : 12288) {
        counters.pd_mask = counters.pinned_mask = 1U << pd;
        counters.allocations = 20;
        counters.releases = 1;
        counters.bindings = 5;
        counters.code_h2d_bytes = counters.code_d2h_bytes = 40960;
        counters.launches = counters.launch_attempts = 200;
        counters.waits = 61;
    }

    k2rt_v04_session *session() { return reinterpret_cast<k2rt_v04_session *>(this); }
    U aligned(U size) const { return (size + 63) & ~U(63); }
    U bytes(unsigned view) const {
        const U groups = k / 32, blocks = k / 256;
        const U sizes[] = {aligned(blocks * 292), n*k/2, n*blocks*16, n*groups*4, n*groups*2, 64,
                           k*4+1024, aligned((groups+blocks)*4), groups*256, n*groups*4, n*4};
        return sizes[view];
    }
};

Mock &mock(k2rt_v04_session *s) { return *reinterpret_cast<Mock *>(s); }
int acquire(void *ctx, const k2rt41_request_v1 *r) {
    auto &m = *static_cast<Mock *>(ctx);
    assert(!m.held && r->count == count);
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
    k2rt45_w13q5_binding_v1 binding{};
    k2rt41_stats_v1 stats{};

    explicit Request(Mock &m)
        : dims{{1,m.k/256},{m.n/32,m.k/32},{m.n,m.k/256},{m.n/32,m.k/32,4,32},
               {m.n/32,m.k/32},{1,16},{1,m.bytes(Q)},{1,1},{m.k/256,8,8,16},{m.n/32,m.k/32},{1,m.n}},
          strides{{m.bytes(X),292},{m.k*16,512},{m.k/16,16},{m.k*4,128,32,1},
                  {m.k*2,64},{64,4},{m.bytes(Q),1},{m.bytes(AUX),m.bytes(AUX)},{2048,256,32,2},
                  {m.k*4,128},{m.n*4,4}} {
        const char *names[] = {"x","low","header","high","unit","params","q","aux","subset","p","y"};
        const char *types[] = {"Q8_K","Q5_K","Q5_K","U8","F16","F32","I8","Q8_K","I16","F32","F32"};
        const char *layouts[] = {"k2rt.q8k.row-pad64.v1","k2rt.q5k.w13.low.v1","k2rt.q5k.headers.v1",
            "k2rt.q5k.w13.high-mask.v1","k2rt.w13.ones.v1","k2rt.w13.unit-params.v1","k2rt.q8k.w13.tail1024.v1",
            "k2rt.q8k.gain-block-sum32-pad64.v1","k2rt.q8k.k4.subset-mask.v1","k2rt.w13.integer.v1","row_major.v1"};
        const uint32_t ranks[] = {2,2,2,4,2,2,2,2,4,2,2};
        for (unsigned j = 0; j < count; ++j) {
            views[j] = {sizeof(views[j]),m.pd,K2RT41_HBM,j < Q ? uint32_t(K2RT41_READ) : uint32_t(K2RT41_WRITE),
                        45,7,j+1,9,256,m.bytes(j),names[j],types[j],layouts[j],ranks[j],256,dims[j],strides[j]};
        }
        request = {sizeof(request),count,"dense.m1",K2RT45_W13Q5_IMPL,K2RT45_W13Q5_NUMERIC,K2RT45_W13Q5_MANIFEST,
                   views,nullptr,0};
        const k2rt_dense_binding_v1 nested{sizeof(nested),m.pd,45,7,fold,m.session(),
                                          K2RT45_W13Q5_MANIFEST,&m,acquire,finish,0};
        binding = {sizeof(binding),m.k == 2048 ? uint32_t(K2RT45_W13Q5_QKVZ) : uint32_t(K2RT45_W13Q5_OUT),
                   nested,encode,product,nullptr,{}};
        stats.size = sizeof(stats);
    }
    int submit() { return k2rt45_q5k_w13_k4_m1_submit_v1(&binding, &request, &stats); }
    int complete(int wait_status = 0) { return k2rt45_q5k_w13_k4_m1_complete_v1(&binding, &request, wait_status); }
};

void verify(const Mock &m, U kernel, const k2rt_v04_arg *a, size_t n) {
    constexpr U one = 0x3f800000;
    const U args_encode[] = {X+1,Q+1,AUX+1,SUBSET+1};
    const U args_product[] = {P+1,LOW+1,Q+1,m.k,m.n,1,0,m.n,2,8,one,one,one,1,UNIT+1,0,PARAMS+1};
    const U args_fold[] = {P+1,HEADER+1,AUX+1,HIGH+1,SUBSET+1,Y+1};
    const U *expected = kernel == encode ? args_encode : kernel == product ? args_product : args_fold;
    assert((kernel == encode && n == 4) || (kernel == product && n == 17) || (kernel == fold && n == 6));
    for (size_t i = 0; i < n; ++i) {
        const bool pointer = kernel != product || i < 3 || i == 14 || i == 16;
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
    assert(m.held && pd == m.pd && m.counters.launch_attempts == 200 && kernel == encode + m.validations);
    verify(m, kernel, a, n);
    return ++m.validations == m.reject_validate;
}
extern "C" k2rt_status k2rt_v04_launch(k2rt_v04_session *s, uint32_t pd, U kernel,
                                      const k2rt_v04_arg *a, size_t n) {
    auto &m = mock(s);
    assert(m.held && pd == m.pd && m.validations == 3 && m.counters.waits == 61);
    assert(kernel == encode + (m.counters.launch_attempts - 200));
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
            assert(r.submit() == K2RT45_W13Q5_SUBMITTED);
            assert(r.stats.launches == 3 && !r.stats.waits && !r.stats.h2d_bytes && !r.stats.d2h_bytes && !r.stats.d2d_bytes);
            assert(m.held && m.counters.waits == 61 && !m.finishes && r.binding.active == &r.request);
            assert(r.submit() == K2RT41_INVALID);
            auto other = r.request;
            assert(k2rt45_q5k_w13_k4_m1_complete_v1(&r.binding, &other, 0) == K2RT41_INVALID);
            assert(r.complete() == K2RT45_W13Q5_SUBMITTED && m.held && !m.finishes);
            assert(r.complete(k2rt_v04_wait(m.session(), pd)) == K2RT41_OK);
            assert(m.finishes == 1 && m.published == 1 && !m.held && !r.binding.active && !r.binding.fold.retire);
            assert(r.complete() == K2RT41_INVALID && m.finishes == 1);
        }
        for (unsigned stage = 1; stage <= 3; ++stage) {
            Mock validation(0, out);
            validation.reject_validate = stage;
            Request r(validation);
            assert(r.submit() == K2RT41_FAILED && !r.stats.launches && validation.counters.launch_attempts == 200);
            assert(validation.finishes == 1 && !validation.published && r.binding.fold.retire);
            Mock launch(1, out);
            launch.fail_launch = stage;
            Request t(launch);
            assert(t.submit() == K2RT41_FAILED && t.stats.launches == stage-1 && launch.counters.waits == 61);
            assert(launch.finishes == 1 && !launch.published && t.binding.fold.retire && !t.binding.active);
        }
        for (unsigned drift = 0; drift < 6; ++drift) {
            Mock m(0, out);
            Request r(m);
            assert(r.submit() == K2RT45_W13Q5_SUBMITTED);
            m.fail_wait = drift == 0;
            const auto status = k2rt_v04_wait(m.session(), 0);
            if (drift == 1) ++m.counters.copy_bytes;
            if (drift == 2) ++m.counters.waits;
            if (drift == 3) ++m.counters.launch_attempts;
            if (drift == 4) m.fail_report = true;
            if (drift == 5) m.counters.ambiguous_mask = 1;
            assert(r.complete(status) == K2RT41_FAILED && m.finishes == 1 && !m.published && r.binding.fold.retire);
        }
        Mock rejected(0, out);
        rejected.reject_acquire = true;
        Request r(rejected);
        assert(r.submit() == K2RT41_INVALID && !r.binding.active && !r.binding.fold.retire && !rejected.finishes);
        Mock metadata(0, out);
        for (unsigned i = 0; i < count; ++i) {
            Request bad(metadata);
            --bad.views[i].bytes;
            assert(bad.submit() == K2RT41_INVALID);
        }
        Request stale(metadata);
        --stale.views[HIGH].generation;
        assert(stale.submit() == K2RT41_INVALID);
        Request alias(metadata);
        alias.views[Y].allocation = alias.views[P].allocation;
        assert(alias.submit() == K2RT41_INVALID);
        Request handle(metadata);
        handle.binding.encoder = handle.binding.product;
        assert(handle.submit() == K2RT41_INVALID);
        Request shape(metadata);
        shape.binding.shape = out ? K2RT45_W13Q5_QKVZ : K2RT45_W13Q5_OUT;
        assert(shape.submit() == K2RT41_INVALID);
        Request contract(metadata);
        contract.request.numeric_contract = "other";
        assert(contract.submit() == K2RT41_UNSUPPORTED);
        assert(!metadata.reports && !metadata.acquisitions);
        Request busy(metadata);
        metadata.counters.pending_mask = 1;
        assert(busy.submit() == K2RT41_FAILED && !metadata.acquisitions);
    }
    std::puts("PASS Dense10 two async shapes, both PDs, ABI, guards, sticky failures and external completion");
}
