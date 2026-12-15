/* SPDX-License-Identifier: Apache-2.0 */
#include "owner.h"
#include <cassert>
#include <cstdio>
#include <initializer_list>

namespace {
using U = uint64_t;
constexpr auto X = K2RT44_W13EW_X, LOW = K2RT44_W13EW_LOW, META = K2RT44_W13EW_META;
constexpr auto Q = K2RT44_W13EW_Q, SUMS = K2RT44_W13EW_SUMS, GAIN = K2RT44_W13EW_GAIN, Y = K2RT44_W13EW_Y;
constexpr unsigned count = K2RT44_W13EW_VIEW_COUNT;
constexpr U cl = 100, sdnn = 101;
enum Fault {
    success, acquire_reject, busy_pre, missing_pin, report_pre, validate_cl, validate_sdnn,
    launch_cl, launch_sdnn, wait_failed, report_post, transfer_drift, bind_drift, launch_drift,
    bad_post_health, aperture_shape_drift,
};

struct Mock {
    uint32_t pd;
    Fault fault;
    bool held = false;
    int acquisitions = 0, finishes = 0, successes = 0, reports = 0, validations = 0;
    k2rt_v04_report counters{};
    Mock(uint32_t pd_, Fault f) : pd(pd_), fault(f) {
        counters.pd_mask = counters.pinned_mask = 1U << pd;
        counters.allocations = 20;
        counters.releases = 1;
        counters.bindings = 2;
        counters.code_h2d_bytes = 11904;
        counters.code_d2h_bytes = 11904;
        if (fault == busy_pre) counters.pending_mask = 1U << pd;
        if (fault == missing_pin) counters.pinned_mask = 0;
    }
    k2rt_v04_session *session() { return reinterpret_cast<k2rt_v04_session *>(this); }
};

Mock &get(k2rt_v04_session *s) { return *reinterpret_cast<Mock *>(s); }
int acquire(void *ctx, const k2rt41_request_v1 *r) {
    auto &m = *static_cast<Mock *>(ctx);
    assert(m.reports == 1 && !m.held && !m.acquisitions && r->count == count);
    ++m.acquisitions;
    if (m.fault == acquire_reject) return 0;
    m.held = true;
    return 1;
}
void finish(void *ctx, const k2rt41_request_v1 *, int ok) {
    auto &m = *static_cast<Mock *>(ctx);
    assert(m.held && !m.finishes);
    m.held = false;
    ++m.finishes;
    m.successes += bool(ok);
}
U size(unsigned i) {
    constexpr U sizes[count] = {2368, 12582912, 3538944, 9216, 8192, 64, 49152};
    return sizes[i];
}
void verify(U kernel, const k2rt_v04_arg *a, size_t n) {
    const U cl_args[] = {X + 1, Q + 1, SUMS + 1, GAIN + 1};
    const U sdnn_args[] = {Y + 1, LOW + 1, Q + 1, META + 1, SUMS + 1, GAIN + 1};
    assert((kernel == cl && n == 4) || (kernel == sdnn && n == 6));
    for (size_t i = 0; i < n; ++i) {
        assert(a[i].value == (kernel == cl ? cl_args[i] : sdnn_args[i]));
        assert(a[i].kind == K2RT_V04_PTR && a[i].offset == 256);
        assert(a[i].bytes == size(static_cast<unsigned>(a[i].value - 1)) && !a[i].reserved);
    }
}
struct Request {
    U dims[count][4], strides[count][4];
    k2rt41_view_v1 views[count]{};
    k2rt41_request_v1 r{};
    k2rt44_w13ew_binding_v1 b{};
    explicit Request(Mock &m)
        : dims{{1,8}, {384,64}, {1769472}, {1,9216}, {64,32}, {1,8}, {1,12288}},
          strides{{2368,292}, {32768,512}, {2}, {9216,1}, {128,4}, {64,4}, {49152,4}} {
        const char *names[] = {"x","low","meta","q","sums","gain","y"};
        const char *types[] = {"Q8_K","Q4_K","F16","I8","F32","F32","F32"};
        const char *layouts[] = {"k2rt.q8k.row-pad2368.v1","k2rt.q4k.w13.low.v1",
            "k2rt.q4k.w13.ew-meta.v1","k2rt.q8k.w13.tail1024.v1","k2rt.q8k.w13.ew-sums32.v1",
            "k2rt.q8k.w13.ew-gain-pad64.v1","row_major.v1"};
        const uint32_t ranks[] = {2,2,1,2,2,2,2};
        for (unsigned i = 0; i < count; ++i) {
            views[i] = {sizeof(views[i]), m.pd, K2RT41_HBM, i < 3 ? uint32_t(K2RT41_READ) : uint32_t(K2RT41_WRITE),
                        41,44,i+1,7,256,size(i),names[i],types[i],layouts[i],ranks[i],256,dims[i],strides[i]};
        }
        r = {sizeof(r),count,"dense.m1",K2RT44_W13EW_IMPL,K2RT44_W13EW_NUMERIC,K2RT44_W13EW_MANIFEST,
             views,nullptr,0};
        const k2rt_dense_binding_v1 nested{sizeof(nested),m.pd,41,44,sdnn,m.session(),
                                          K2RT44_W13EW_MANIFEST,&m,acquire,finish,0};
        b = {sizeof(b),nested,cl};
    }
    int run(k2rt41_stats_v1 &s) {
        s = {};
        s.size = sizeof(s);
        return k2rt44_q4k_w13_ew_m1_v1(&b,&r,&s);
    }
};
}  // namespace

extern "C" k2rt_status k2rt_v04_report_state(k2rt_v04_session *p, k2rt_v04_report *r) {
    auto &m = get(p);
    ++m.reports;
    assert(m.reports <= 2);
    if ((m.reports == 1 && m.fault == report_pre) || (m.reports == 2 && m.fault == report_post)) return 1;
    if (m.reports == 2) assert(m.held);
    *r = m.counters;
    return 0;
}
extern "C" k2rt_status k2rt_v04_validate_launch(k2rt_v04_session *p, uint32_t pd, U kernel,
                                                const k2rt_v04_arg *a, size_t n) {
    auto &m = get(p);
    assert(m.held && pd == m.pd && kernel == cl + U(m.validations) && !m.counters.launch_attempts);
    verify(kernel, a, n);
    ++m.validations;
    return (kernel == cl && m.fault == validate_cl) || (kernel == sdnn && m.fault == validate_sdnn);
}
extern "C" k2rt_status k2rt_v04_launch(k2rt_v04_session *p, uint32_t pd, U kernel,
                                       const k2rt_v04_arg *a, size_t n) {
    auto &m = get(p);
    assert(m.held && pd == m.pd && m.validations == 2 && cl + m.counters.launch_attempts == kernel &&
           m.counters.pending_mask == (kernel == cl ? 0U : 1U << pd));
    verify(kernel, a, n);
    ++m.counters.launch_attempts;
    if ((kernel == cl && m.fault == launch_cl) || (kernel == sdnn && m.fault == launch_sdnn)) return 1;
    ++m.counters.launches;
    m.counters.pending_mask = 1U << pd;
    return 0;
}
extern "C" k2rt_status k2rt_v04_wait(k2rt_v04_session *p, uint32_t pd) {
    auto &m = get(p);
    assert(m.held && pd == m.pd && m.counters.launches == 2 && m.counters.pending_mask == (1U << pd));
    ++m.counters.waits;
    if (m.fault == wait_failed) return 1;
    m.counters.pending_mask = 0;
    if (m.fault == transfer_drift) ++m.counters.h2d_bytes;
    if (m.fault == bind_drift) ++m.counters.bindings;
    if (m.fault == launch_drift) ++m.counters.launch_attempts;
    if (m.fault == bad_post_health) m.counters.ambiguous_mask = 1U << pd;
    if (m.fault == aperture_shape_drift) m.counters.pinned_mask |= 1U << (1U - pd);
    return 0;
}

int main() {
    for (unsigned pd : {0, 1}) {
        for (int i = success; i <= aperture_shape_drift; ++i) {
            const auto fault = static_cast<Fault>(i);
            Mock mock(pd,fault);
            Request req(mock);
            k2rt41_stats_v1 s{};
            const int status = req.run(s);
            assert(!mock.held);
            if (fault == success) {
                assert(status == 0 && !req.b.ordered.retire && mock.acquisitions == 1 &&
                       mock.finishes == 1 && mock.successes == 1 && s.launches == 2 && s.waits == 1 &&
                       s.h2d_bytes == 0 && s.d2h_bytes == 0 && s.d2d_bytes == 0);
            } else if (fault < validate_cl) {
                assert(status == (fault == acquire_reject ? K2RT41_INVALID : K2RT41_FAILED));
                assert(!req.b.ordered.retire && !mock.finishes && !mock.successes && !s.launches && !s.waits);
            } else {
                const U launches = fault <= launch_cl ? 0 : fault == launch_sdnn ? 1 : 2;
                const U waits = fault >= wait_failed;
                assert(status == K2RT41_FAILED && req.b.ordered.retire && mock.acquisitions == 1 &&
                       mock.finishes == 1 && !mock.successes && s.launches == launches && s.waits == waits);
                assert(req.run(s) == K2RT41_INVALID && !s.launches && !s.waits);
            }
        }
    }
    for (unsigned i = 0; i < 19; ++i) {
        Mock mock(0,success);
        Request req(mock);
        k2rt41_stats_v1 s{};
        auto &v = req.views[X];
        int expected = K2RT41_INVALID;
        switch (i) {
            case 0: req.b.encoder = req.b.ordered.kernel; break;
            case 1: req.b.ordered.manifest_sha256 = ""; break;
            case 2: req.r.count = count - 1; break;
            case 3: v.rank = 1; break;
            case 4: req.dims[Y][1] = 512; expected = K2RT41_UNSUPPORTED; break;
            case 5: req.dims[Y][1] = 12289; expected = K2RT41_UNSUPPORTED; break;
            case 6: req.r.numeric_contract = ""; expected = K2RT41_UNSUPPORTED; break;
            case 7: v.bytes -= 1; break;
            case 8: v.owner += 1; break;
            case 9: v.generation += 1; break;
            case 10: v.pd = 1; break;
            case 11: v.offset = UINT64_MAX - 255; break;
            case 12: v.write_id = 0; break;
            case 13: v.alignment = 128; break;
            case 14: req.views[Q].access = K2RT41_READ; break;
            case 15: req.views[Y].allocation = v.allocation; break;
            case 16: req.strides[LOW][1] = 32; break;
            case 17: req.views[Y].bytes = 260 * sizeof(float); break;
            case 18: req.views[GAIN].byte_strides = nullptr; break;
        }
        assert(req.run(s) == expected && !mock.reports && !mock.acquisitions &&
               !mock.finishes && !s.launches && !s.waits);
    }
    // Same allocation is legal when the subranges do not overlap. Exercise
    // admission rejection with disjoint offsets without using mock fixed IDs.
    Mock pool(0,acquire_reject);
    Request req(pool);
    k2rt41_stats_v1 s{};
    req.views[Y].allocation = req.views[LOW].allocation;
    req.views[Y].offset = req.views[LOW].offset + req.views[LOW].bytes;
    assert(req.run(s) == K2RT41_INVALID && pool.acquisitions == 1 && pool.validations == 0);
    std::puts("W13 EW owner mock passed both PD values, exact arguments, retirement failures and invalid views");
}
