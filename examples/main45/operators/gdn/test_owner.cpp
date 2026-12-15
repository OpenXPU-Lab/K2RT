/* SPDX-License-Identifier: Apache-2.0 */
#include "owner.h"
#include <cassert>
#include <cstdint>

struct k2rt_v04_session {
    k2rt_v04_report report{};
    unsigned validated=0, launch_attempt=0, wait_attempt=0;
    unsigned deny_validate=0, deny_launch=0, deny_wait=0;
};

extern "C" k2rt_status k2rt_v04_report_state(k2rt_v04_session *s, k2rt_v04_report *out) {
    *out=s->report;
    return static_cast<k2rt_status>(0);
}

extern "C" k2rt_status k2rt_v04_validate_launch(k2rt_v04_session *s, uint32_t pd, uint64_t id,
                                                const k2rt_v04_arg *args, size_t n) {
    assert(pd==0 && (id==5 || id==9));
    const bool conv=id==5;
    assert(n==(conv?8U:6U));
    for (unsigned i=0; i<n-2; ++i) {
        assert(args[i].kind==K2RT_V04_PTR && args[i].value==(conv?1U:7U)+i &&
               args[i].offset==256 && args[i].bytes==k2rt45_gdn_storage_specs_v1()[(conv?0U:6U)+i].bytes);
    }
    assert(args[n-2].kind==K2RT_V04_U32 && args[n-1].kind==K2RT_V04_U32 &&
           args[n-2].value==(conv?8192U:128U) && args[n-1].value==(conv?4U:32U));
    return static_cast<k2rt_status>(++s->validated==s->deny_validate?-1:0);
}

extern "C" k2rt_status k2rt_v04_launch(k2rt_v04_session *s, uint32_t pd, uint64_t id,
                                      const k2rt_v04_arg *, size_t n) {
    assert(pd==0 && s->validated==2 && (s->launch_attempt==0?(id==5 && n==8):(id==9 && n==6)));
    assert(s->wait_attempt==s->launch_attempt);
    ++s->report.launch_attempts;
    if (++s->launch_attempt==s->deny_launch) return static_cast<k2rt_status>(-1);
    ++s->report.launches;
    s->report.pending_mask=1;
    return static_cast<k2rt_status>(0);
}

extern "C" k2rt_status k2rt_v04_wait(k2rt_v04_session *s,uint32_t pd) {
    assert(pd==0 && s->report.pending_mask==1);
    ++s->report.waits;
    if (++s->wait_attempt==s->deny_wait) return static_cast<k2rt_status>(-1);
    s->report.pending_mask=0;
    return static_cast<k2rt_status>(0);
}

struct Owner {
    k2rt_v04_session native{};
    unsigned acquisition=0, check=0, finish=0, publish=0, epoch=4;
    bool refuse_acquire=false, refuse_output=false, foreign_transfer=false;
};

static int acquire(void *p,const k2rt41_request_v1 *) {
    auto &o=*static_cast<Owner *>(p);
    ++o.acquisition;
    if (o.refuse_acquire) return 0;
    o.native.report.h2d_bytes+=4096;
    return 1;
}

static int check_outputs(void *p,const k2rt41_request_v1 *) {
    auto &o=*static_cast<Owner *>(p);
    ++o.check;
    assert(o.native.report.launches==2 && o.native.report.waits==2);
    o.native.report.d2h_bytes+=4096+2097152+16384;
    if (o.foreign_transfer) o.native.report.h2d_bytes++;
    return !o.refuse_output;
}

static void finish(void *p,const k2rt41_request_v1 *,int commit) {
    auto &o=*static_cast<Owner *>(p);
    ++o.finish;
    if (commit) {
        ++o.publish;
        ++o.epoch;
    }
}

struct Test {
    Owner owner;
    k2rt45_gdn_binding_v1 binding{
        sizeof(binding),0,55,owner.epoch,5,9,&owner.native,K2RT45_GDN_DESIGN,&owner,
        acquire,check_outputs,finish,0,
    };
    k2rt41_view_v1 views[K2RT45_GDN_COUNT]{};
    k2rt41_request_v1 request{sizeof(request),K2RT45_GDN_COUNT,K2RT45_GDN_OPERATION,
        K2RT45_GDN_IMPLEMENTATION,K2RT45_GDN_NUMERIC,K2RT45_GDN_DESIGN,views,nullptr,0};
    k2rt41_stats_v1 stats{};
    Test() {
        stats.size=sizeof(stats);
        owner.native.report.pd_mask=owner.native.report.pinned_mask=1;
        const auto *specs=k2rt45_gdn_storage_specs_v1();
        for (unsigned i=0; i<K2RT45_GDN_COUNT; ++i) {
            const auto &s=specs[i];
            views[i]={sizeof(views[i]),0,K2RT41_HBM,s.access,55,owner.epoch,i+1,17,
                      256,s.bytes,s.name,i==K2RT45_GDN_STATUS?"U32":"F32",s.layout,
                      s.rank,256,s.dimensions,s.strides};
        }
    }
    int run() { return k2rt45_gdn_stages_m1_v1(&binding,&request,&stats); }
    void failed(const unsigned attempts, const unsigned waits, const unsigned checks) {
        assert(run()==K2RT41_FAILED && owner.native.launch_attempt==attempts && owner.native.wait_attempt==waits);
        assert(owner.acquisition==1 && owner.check==checks && owner.finish==1 && !owner.publish &&
               owner.epoch==4 && binding.retire==1);
    }
};

int main() {
    {
        Test t;
        assert(t.run()==K2RT41_OK && t.owner.epoch==5 && t.owner.publish==1 &&
               t.stats.launches==2 && t.stats.waits==2 && t.stats.h2d_bytes==4096 &&
               t.stats.d2h_bytes==4096+2097152+16384);
    }
    { Test t; t.views[K2RT45_GDN_NEXT_S].allocation=t.views[K2RT45_GDN_S].allocation;
      assert(t.run()==K2RT41_INVALID && !t.owner.acquisition); }
    { Test t; t.views[K2RT45_GDN_PACKET].generation++; assert(t.run()==K2RT41_INVALID && !t.owner.acquisition); }
    { Test t; t.views[K2RT45_GDN_Y].offset=UINT64_MAX-255; assert(t.run()==K2RT41_INVALID && !t.owner.acquisition); }
    { Test t; t.request.numeric_contract="other"; assert(t.run()==K2RT41_UNSUPPORTED && !t.owner.acquisition); }
    { Test t; t.owner.refuse_acquire=true; assert(t.run()==K2RT41_INVALID && !t.owner.finish && !t.binding.retire); }
    { Test t; t.owner.native.deny_validate=2; t.failed(0,0,0); }
    { Test t; t.owner.native.deny_launch=2; t.failed(2,1,0); }
    { Test t; t.owner.native.deny_wait=1; t.failed(1,1,0); }
    { Test t; t.owner.refuse_output=true; t.failed(2,2,1); }
    { Test t; t.owner.foreign_transfer=true; t.failed(2,2,1); }
}
