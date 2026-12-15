/* SPDX-License-Identifier: Apache-2.0 */
#include "owner.h"
#include <chrono>
#include <cstring>

namespace {
using U = uint64_t;
using Spec = k2rt45_gdn_storage_v1;
using Report = k2rt_v04_report;
using Clock = std::chrono::steady_clock;
static_assert(K2RT_V04_ARGS == 17, "MAIN45 requires Native17");

constexpr Spec specs[K2RT45_GDN_COUNT] = {
    {"history_in", "k2rt.gdn.conv.r3.v1", K2RT41_READ, 2, 98304, {8192,3}, {12,4}},
    {"conv_input", "row_major.v1", K2RT41_READ, 1, 32768, {8192}, {4}},
    {"taps", "k2rt.gdn.conv.tap4.v1", K2RT41_READ, 2, 131072, {8192,4}, {16,4}},
    {"history_out", "k2rt.gdn.conv.r3.v1", K2RT41_WRITE, 2, 98304, {8192,3}, {12,4}},
    {"conv_raw", "row_major.v1", K2RT41_WRITE, 1, 32768, {8192}, {4}},
    {"conv_status", "k2rt.gdn.conv.status64.v1", K2RT41_WRITE, 2, 4096, {64,16}, {64,4}},
    {"state_in", "k2rt.gdn.hji.v1", K2RT41_READ, 2, 2097152, {4096,128}, {512,4}},
    {"input_pack", "k2rt.gdn.qkv_decay_beta.v1", K2RT41_READ, 2, 33024, {1,8256}, {33024,4}},
    {"state_out", "k2rt.gdn.hji.v1", K2RT41_WRITE, 2, 2097152, {4096,128}, {512,4}},
    {"y", "row_major.v1", K2RT41_WRITE, 2, 16384, {32,128}, {512,4}},
};

bool equal(const char *a, const char *b) { return a && b && std::strcmp(a, b)==0; }

bool valid(const k2rt41_view_v1 &v, const Spec &s, unsigned index, const k2rt45_gdn_binding_v1 &b) {
    if (v.size!=sizeof(v) || v.pd!=b.pd || v.pool!=K2RT41_HBM || v.access!=s.access ||
        v.owner!=b.owner || v.generation!=b.generation || !v.allocation || !v.write_id ||
        v.bytes!=s.bytes || v.offset>UINT64_MAX-v.bytes ||
        v.alignment<256 || (v.alignment&(v.alignment-1)) || v.offset%v.alignment ||
        v.rank!=s.rank || !v.dims || !v.byte_strides || !equal(v.name,s.name) ||
        !equal(v.layout,s.layout) || !equal(v.dtype,index==K2RT45_GDN_STATUS?"U32":"F32")) return false;
    for (unsigned i=0; i<s.rank; ++i) {
        if (v.dims[i]!=s.dimensions[i] || v.byte_strides[i]!=s.strides[i]) return false;
    }
    return true;
}

bool overlaps(const k2rt41_view_v1 &a, const k2rt41_view_v1 &b) {
    return a.allocation==b.allocation && a.offset<b.offset+b.bytes && b.offset<a.offset+a.bytes;
}

bool ready(const Report &r, unsigned pd) {
    const unsigned mask=1U<<pd;
    return (r.pd_mask&mask) && (r.pinned_mask&mask) &&
           !r.pending_mask && !r.ambiguous_mask && !r.failed && !r.closing &&
           !r.status && !r.sdk && !r.release_status && !r.release_sdk;
}

bool uniform(const Report &before, const Report &after) {
    return before.allocations==after.allocations && before.releases==after.releases &&
           before.bindings==after.bindings && before.pd_mask==after.pd_mask &&
           before.pinned_mask==after.pinned_mask && before.code_h2d_bytes==after.code_h2d_bytes &&
           before.code_d2h_bytes==after.code_d2h_bytes && before.copy_bytes==after.copy_bytes;
}

bool counts(const Report &before, const Report &after, U n) {
    return after.launches-before.launches==n && after.launch_attempts-before.launch_attempts==n &&
           after.waits-before.waits==n;
}

k2rt_v04_arg u32(U val) { return {val,0,0,K2RT_V04_U32,0}; }
U ns_since(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
}
} // namespace

extern "C" const k2rt45_gdn_storage_v1 *k2rt45_gdn_storage_specs_v1(void) { return specs; }

extern "C" int32_t k2rt45_gdn_stages_m1_v1(void *opaque, const k2rt41_request_v1 *request,
                                          k2rt41_stats_v1 *stats) {
    if (!stats || stats->size!=sizeof(*stats)) return K2RT41_INVALID;
    *stats={};
    stats->size=sizeof(*stats);
    auto *b=static_cast<k2rt45_gdn_binding_v1 *>(opaque);
    if (!b || b->size!=sizeof(*b) || !b->native || b->pd>1 || !b->owner || !b->generation ||
        !b->conv_kernel || !b->recur_kernel || b->conv_kernel==b->recur_kernel ||
        !b->acquire || !b->check_outputs || !b->finish || b->retire || !request ||
        request->size!=sizeof(*request) || !request->views || request->count!=K2RT45_GDN_COUNT ||
        request->params || request->params_bytes ||
        !equal(b->manifest_sha256,K2RT45_GDN_DESIGN) ||
        !equal(request->manifest_sha256,K2RT45_GDN_DESIGN)) return K2RT41_INVALID;
    if (!equal(request->operation,K2RT45_GDN_OPERATION) ||
        !equal(request->implementation,K2RT45_GDN_IMPLEMENTATION) ||
        !equal(request->numeric_contract,K2RT45_GDN_NUMERIC)) return K2RT41_UNSUPPORTED;

    k2rt_v04_arg args[K2RT45_GDN_COUNT]{};
    for (unsigned i=0; i<K2RT45_GDN_COUNT; ++i) {
        const auto &view=request->views[i];
        if (!valid(view,specs[i],i,*b)) return K2RT41_INVALID;
        for (unsigned j=0; j<i; ++j) {
            if (overlaps(view,request->views[j])) return K2RT41_INVALID;
        }
        args[i]={view.allocation,view.offset,view.bytes,K2RT_V04_PTR,0};
    }

    struct Stage {
        U handle;
        size_t n;
        k2rt_v04_arg argv[8];
    };
    const Stage stages[] = {
        {b->conv_kernel,8,{args[K2RT45_GDN_R],args[K2RT45_GDN_ROW],args[K2RT45_GDN_TAPS],
                          args[K2RT45_GDN_NEXT_R],args[K2RT45_GDN_RAW],args[K2RT45_GDN_STATUS],
                          u32(8192),u32(4)}},
        {b->recur_kernel,6,{args[K2RT45_GDN_S],args[K2RT45_GDN_PACKET],args[K2RT45_GDN_NEXT_S],
                           args[K2RT45_GDN_Y],u32(128),u32(32)}},
    };
    Report initial{},reserved{},computed{},done{};
    if (k2rt_v04_report_state(b->native,&initial) || !ready(initial,b->pd)) return K2RT41_FAILED;
    if (!b->acquire(b->context,request)) return K2RT41_INVALID;
    const auto fail=[&]() {
        b->retire=1;
        b->finish(b->context,request,0);
        return K2RT41_FAILED;
    };
    if (k2rt_v04_report_state(b->native,&reserved) || !ready(reserved,b->pd) ||
        !uniform(initial,reserved) || !counts(initial,reserved,0)) return fail();
    for (const auto &stage:stages) {
        if (k2rt_v04_validate_launch(b->native,b->pd,stage.handle,stage.argv,stage.n)) return fail();
    }

    for (const auto &stage:stages) {
        auto start=Clock::now();
        int rc=k2rt_v04_launch(b->native,b->pd,stage.handle,stage.argv,stage.n);
        stats->submit_ns+=ns_since(start);
        if (rc) return fail();
        ++stats->launches;
        start=Clock::now();
        rc=k2rt_v04_wait(b->native,b->pd);
        stats->wait_ns+=ns_since(start);
        ++stats->waits;
        if (rc) return fail();
    }
    if (k2rt_v04_report_state(b->native,&computed) || !ready(computed,b->pd) ||
        !uniform(reserved,computed) || !counts(reserved,computed,2) ||
        reserved.h2d_bytes!=computed.h2d_bytes || reserved.d2h_bytes!=computed.d2h_bytes) return fail();

    if (!b->check_outputs(b->context,request) || k2rt_v04_report_state(b->native,&done) ||
        !ready(done,b->pd) || !uniform(computed,done) || !counts(computed,done,0) ||
        computed.h2d_bytes!=done.h2d_bytes || done.h2d_bytes<initial.h2d_bytes ||
        done.d2h_bytes<computed.d2h_bytes || done.d2h_bytes<initial.d2h_bytes) return fail();
    stats->h2d_bytes=done.h2d_bytes-initial.h2d_bytes;
    stats->d2h_bytes=done.d2h_bytes-initial.d2h_bytes;
    b->finish(b->context,request,1);
    return K2RT41_OK;
}
