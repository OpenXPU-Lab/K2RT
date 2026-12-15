/* SPDX-License-Identifier: Apache-2.0 */
#include "owner.h"
#include <cassert>
#include <cstdio>
#include <initializer_list>

namespace {
using U = uint64_t;
constexpr auto X = K2RT44_W8STREAM_X, W = K2RT44_W8STREAM_W, D = K2RT44_W8STREAM_D;
constexpr auto Q = K2RT44_W8STREAM_Q, AS = K2RT44_W8STREAM_AS, Y = K2RT44_W8STREAM_Y;
constexpr unsigned count = K2RT44_W8STREAM_VIEW_COUNT;
constexpr U cl = 100, sdnn = 101;
enum Fault {
    success, acquire_reject, busy_pre, missing_pin, report_pre, validate_cl, validate_sdnn,
    launch_cl, launch_sdnn, wait_failed, report_post, transfer_drift, bind_drift, launch_drift,
    bad_post_health, aperture_shape_drift,
};

struct Mock {
    uint32_t pd;
    U k, logical, n;
    Fault fault;
    bool held = false;
    int acquisitions = 0, finishes = 0, successes = 0, reports = 0, validations = 0;
    k2rt_v04_report counters{};
    Mock(uint32_t pd_, U k_, U logical_, Fault f) : pd(pd_), k(k_), logical(logical_), n((logical + 31) & ~U(31)), fault(f) {
        counters.pd_mask = counters.pinned_mask = 1U << pd;
        counters.allocations = 20;
        counters.releases = 1;
        counters.bindings = 2;
        counters.code_h2d_bytes = 10240;
        counters.code_d2h_bytes = 10240;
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
U rounded(U bytes) { return (bytes + 63U) & ~U(63U); }
U size(const Mock &m, unsigned i) {
    const U groups = m.k / 32;
    const U sizes[count] = {rounded(groups * 34), m.n * m.k, m.n * groups * 2,
                            groups * 1024, groups * 64, m.n * 4};
    return sizes[i];
}
void verify(const Mock &m, U kernel, const k2rt_v04_arg *a, size_t n) {
    const U cl_args[] = {X + 1, Q + 1, AS + 1, m.k};
    const U sdnn_args[] = {Y + 1, W + 1, Q + 1, m.k, m.n, D + 1, AS + 1};
    assert((kernel == cl && n == 4) || (kernel == sdnn && n == 7));
    for (size_t i = 0; i < n; ++i) {
        const bool ptr = kernel == cl ? i < 3 : i < 3 || i > 4;
        assert(a[i].value == (kernel == cl ? cl_args[i] : sdnn_args[i]));
        assert(a[i].kind == (ptr ? K2RT_V04_PTR : K2RT_V04_U32));
        assert(a[i].offset == (ptr ? 256 : 0));
        assert(a[i].bytes == (ptr ? size(m, static_cast<unsigned>(a[i].value - 1)) : 0));
        assert(!a[i].reserved);
    }
}

struct Request {
    U dims[count][4], strides[count][4];
    k2rt41_view_v1 views[count]{};
    k2rt41_request_v1 r{};
    k2rt44_w8stream_binding_v1 b{};
    explicit Request(Mock &m)
        : dims{{1,m.k/32}, {m.n/32,m.k/32,32,32}, {m.n/32,m.k/32,32},
               {m.k/32,32,32}, {m.k/32,32}, {1,m.logical}},
          strides{{size(m,X),34}, {m.k*32,1024,32,1}, {m.k*2,64,2},
                  {1024,32,1}, {64,2}, {m.n*4,4}} {
        const char *names[] = {"x","w","d","q","as","y"};
        const char *types[] = {"Q8_0","I8","F16","I8","F16","F32"};
        const char *layouts[] = {"k2rt.q8_0.row-pad64.v1","k2rt.w8.n32k32.i8.v1",
            "k2rt.w8.n32k32.scales.v1","k2rt.w8.k32.broadcast32.v1",
            "k2rt.w8.k32.gain-expanded-f16.v1","row_major.v1"};
        const uint32_t ranks[] = {2,4,3,3,2,2};
        for (unsigned i = 0; i < count; ++i) {
            views[i] = {sizeof(views[i]), m.pd, K2RT41_HBM, i < 3 ? uint32_t(K2RT41_READ) : uint32_t(K2RT41_WRITE),
                        41,44,i+1,7,256,size(m,i),names[i],types[i],layouts[i],ranks[i],256,dims[i],strides[i]};
        }
        r = {sizeof(r),count,"dense.m1",K2RT44_W8STREAM_IMPL,K2RT44_W8STREAM_NUMERIC,K2RT44_W8STREAM_MANIFEST,
             views,nullptr,0};
        const k2rt_dense_binding_v1 nested{sizeof(nested),m.pd,41,44,sdnn,m.session(),
                                          K2RT44_W8STREAM_MANIFEST,&m,acquire,finish,0};
        b = {sizeof(b),nested,cl};
    }
    int run(k2rt41_stats_v1 &s) {
        s = {};
        s.size = sizeof(s);
        return k2rt44_q8_0_w8_stream_m1_v1(&b,&r,&s);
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
    verify(m, kernel, a, n);
    ++m.validations;
    return (kernel == cl && m.fault == validate_cl) || (kernel == sdnn && m.fault == validate_sdnn);
}
extern "C" k2rt_status k2rt_v04_launch(k2rt_v04_session *p, uint32_t pd, U kernel,
                                       const k2rt_v04_arg *a, size_t n) {
    auto &m = get(p);
    assert(m.held && pd == m.pd && m.validations == 2 && cl + m.counters.launch_attempts == kernel &&
           m.counters.pending_mask == (kernel == cl ? 0U : 1U << pd));
    verify(m, kernel, a, n);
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
    struct Shape { U k,n; };
    for (auto shape : {Shape{8192,260}, Shape{256,8192}, Shape{2048,1024}, Shape{512,2048}, Shape{2048,512}}) {
        for (unsigned pd : {0, 1}) {
            for (int i = success; i <= aperture_shape_drift; ++i) {
                const auto fault = static_cast<Fault>(i);
                Mock mock(pd,shape.k,shape.n,fault);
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
    }
    for (unsigned i = 0; i < 28; ++i) {
        Mock mock(0,8192,260,success);
        Request req(mock);
        k2rt41_stats_v1 s{};
        auto &v = req.views[X];
        int expected = K2RT41_INVALID;
        switch (i) {
            case 0: req.b.encoder = req.b.ordered.kernel; break;
            case 1: req.b.ordered.manifest_sha256 = ""; break;
            case 2: req.r.count = count - 1; break;
            case 3: v.rank = 1; break;
            case 4: req.dims[Y][1] = 288; expected = K2RT41_UNSUPPORTED; break;
            case 5: req.dims[Y][1] = 261; expected = K2RT41_UNSUPPORTED; break;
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
            case 16: req.strides[W][1] = 32; break;
            case 17: req.views[Y].bytes = 260 * sizeof(float); break;
            case 18: req.views[AS].byte_strides = nullptr; break;
            case 19: req.views[AS].dtype = "F32"; break;  // wrong type with the correct byte count
            case 20: req.views[AS].layout = "k2rt.w8.k32.gain-pad64.v1"; break;
            case 21: req.views[AS].rank = 1; break;
            case 22: req.strides[AS][1] = 4; break;
            case 23: req.views[AS].bytes = rounded(256 * 4); break;
            case 24: req.dims[AS][1] = 16; break;
            case 25: req.strides[AS][0] = 32; break;
            case 26: req.r.numeric_contract = "q8_0.w8.k32.f32.ordered.m1.v1";
                     expected = K2RT41_UNSUPPORTED; break;
            case 27: req.b.ordered.manifest_sha256 =
                         "8e838eba6b2d55867c07d1aa720d5d333d232b61700e82c75e0bfc4de09176c4";
                     break;
        }
        assert(req.run(s) == expected && !mock.reports && !mock.acquisitions &&
               !mock.finishes && !s.launches && !s.waits);
    }
    // Same allocation is legal when the subranges do not overlap. Exercise
    // admission rejection with disjoint offsets without using mock fixed IDs.
    Mock pool(0,2048,512,acquire_reject);
    Request req(pool);
    k2rt41_stats_v1 s{};
    req.views[Y].allocation = req.views[W].allocation;
    req.views[Y].offset = req.views[W].offset + req.views[W].bytes;
    assert(req.run(s) == K2RT41_INVALID && pool.acquisitions == 1 && pool.validations == 0);
    std::puts("W8 stream mock passed five shapes, both PD values, expanded F16 AS and old F32 AS rejection");
}
