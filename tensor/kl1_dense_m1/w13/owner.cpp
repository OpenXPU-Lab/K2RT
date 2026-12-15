// SPDX-License-Identifier: Apache-2.0
#include "owner.h"
#include <chrono>
#include <cstring>
namespace {
static_assert(K2RT_V04_ARGS==17,"W13 requires the MAIN41 provider");
using Clock=std::chrono::steady_clock;
bool eq(const char *a,const char *b) { return a && b && !std::strcmp(a,b); }
bool ready(const k2rt_v04_report &r,unsigned pd) {
    return (r.pd_mask&(1u<<pd)) && !r.pending_mask && !r.ambiguous_mask && !r.failed &&
        !r.closing && !r.status && !r.sdk && !r.release_status && !r.release_sdk;
}
struct Spec {
    const char *name,*dtype,*layout;
    uint64_t rows,cols,stride;
    uint32_t access;
};
k2rt_v04_arg u32(uint64_t v) { return {v,0,0,K2RT_V04_U32,0}; }
uint64_t elapsed(Clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-t).count();
}
}
extern "C" int32_t k2rt42_w13_m1_v1(void *opaque,const k2rt41_request_v1 *r,k2rt41_stats_v1 *s) {
    if (!s || s->size!=sizeof(*s)) return K2RT41_INVALID;
    *s={};
    s->size=sizeof(*s);
    auto *binding=static_cast<k2rt42_w13_binding_v1 *>(opaque);
    if (!binding || binding->size!=sizeof(*binding) || !r || r->size!=sizeof(*r) ||
        r->params || r->params_bytes || r->count!=6 || !r->views) return K2RT41_INVALID;
    if (!eq(r->operation,"dense.m1") || !eq(r->implementation,K2RT42_W13_IMPL) ||
        !eq(r->numeric_contract,K2RT42_W13_NUMERIC)) return K2RT41_UNSUPPORTED;
    auto &b=binding->sum;
    if (b.size!=sizeof(b) || !b.native || !b.kernel || !binding->product ||
        b.kernel==binding->product || b.retire || !b.acquire || !b.finish || b.pd>1 ||
        !b.owner || !b.generation || !eq(r->manifest_sha256,K2RT42_W13_MANIFEST) ||
        !eq(b.manifest_sha256,K2RT42_W13_MANIFEST)) return K2RT41_INVALID;
    const auto &w=r->views[0];
    if (w.size!=sizeof(w) || w.rank!=2 || !w.dims) return K2RT41_INVALID;
    const auto nt=w.dims[0],kt=w.dims[1];
    if (!((nt==32 && kt==64) || (nt==64 && kt==16))) return K2RT41_UNSUPPORTED;
    const uint64_t k=32*kt,n=32*nt;
    const Spec specs[]={
        {"w","Q4_0","k2rt.w13.n32k32.signed-pairs.v1",nt,kt,512,K2RT41_READ},
        {"s","F16","k2rt.w13.n32k32.scales.v1",nt,kt,64,K2RT41_READ},
        {"q","I8","k2rt.w13.dual-a8.tail1024.v1",1,4*k+1024,1,K2RT41_READ},
        {"params","F32","k2rt.w13.dual-a8.params.v1",1,16,4,K2RT41_READ},
        {"p","F32","k2rt.w13.n32k32.scaled.v1",nt,kt,128,K2RT41_WRITE},
        {"y","F32","row_major.v1",1,n,4,K2RT41_WRITE}
    };
    k2rt_v04_arg a[6]{};
    for (unsigned i=0;i<6;++i) {
        const auto &v=r->views[i];
        const auto &x=specs[i];
        if (v.size!=sizeof(v) || v.owner!=b.owner || v.generation!=b.generation || v.pd!=b.pd ||
            v.pool!=K2RT41_HBM || !v.allocation || !v.write_id || v.access!=x.access ||
            v.alignment<256 || (v.alignment&(v.alignment-1)) || v.offset%v.alignment ||
            !eq(v.name,x.name) || !eq(v.layout,x.layout) || !eq(v.dtype,x.dtype) ||
            v.rank!=2 || !v.dims || !v.byte_strides || v.dims[0]!=x.rows || v.dims[1]!=x.cols ||
            v.byte_strides[0]!=x.cols*x.stride || v.byte_strides[1]!=x.stride ||
            v.bytes!=x.rows*x.cols*x.stride || v.offset>UINT64_MAX-v.bytes) return K2RT41_INVALID;
        for (unsigned j=0;j<i;++j) {
            const auto &u=r->views[j];
            if (v.allocation==u.allocation && u.offset<v.offset+v.bytes && v.offset<u.offset+u.bytes)
                return K2RT41_INVALID;
        }
        a[i]={v.allocation,v.offset,v.bytes,K2RT_V04_PTR,0};
    }
    constexpr uint32_t one=0x3f800000;
    const k2rt_v04_arg mac[]={a[4],a[0],a[2],u32(k),u32(n),u32(1),u32(0),u32(n),u32(2),
                              u32(8),u32(one),u32(one),u32(one),u32(1),a[1],u32(0),a[3]};
    const k2rt_v04_arg sum[]={a[5],a[4],a[1],u32(k),u32(n),u32(1),u32(0),u32(n),u32(1)};
    k2rt_v04_report pre{},post{};
    if (k2rt_v04_report_state(b.native,&pre) || !ready(pre,b.pd)) return K2RT41_FAILED;
    if (!b.acquire(b.context,r)) return K2RT41_INVALID;
    auto fail=[&]() {
        b.retire=1;
        b.finish(b.context,r,0);
        return K2RT41_FAILED;
    };
    if (k2rt_v04_validate_launch(b.native,b.pd,binding->product,mac,17) ||
        k2rt_v04_validate_launch(b.native,b.pd,b.kernel,sum,9)) return fail();
    auto t=Clock::now();
    int rc=k2rt_v04_launch(b.native,b.pd,binding->product,mac,17);
    if (!rc) {
        ++s->launches;
        rc=k2rt_v04_launch(b.native,b.pd,b.kernel,sum,9);
    }
    s->submit_ns=elapsed(t);
    if (rc) return fail();
    ++s->launches;
    t=Clock::now();
    rc=k2rt_v04_wait(b.native,b.pd);
    s->wait_ns=elapsed(t);
    s->waits=1;
    if (rc || k2rt_v04_report_state(b.native,&post) || !ready(post,b.pd)) return fail();
    s->h2d_bytes=post.h2d_bytes-pre.h2d_bytes;
    s->d2h_bytes=post.d2h_bytes-pre.d2h_bytes;
    s->d2d_bytes=post.copy_bytes-pre.copy_bytes;
    if (post.launch_attempts-pre.launch_attempts!=2 || post.launches-pre.launches!=2 ||
        post.waits-pre.waits!=1 || s->h2d_bytes || s->d2h_bytes || s->d2d_bytes ||
        post.allocations!=pre.allocations || post.releases!=pre.releases || post.bindings!=pre.bindings ||
        post.code_h2d_bytes!=pre.code_h2d_bytes || post.code_d2h_bytes!=pre.code_d2h_bytes) return fail();
    b.finish(b.context,r,1);
    return K2RT41_OK;
}
