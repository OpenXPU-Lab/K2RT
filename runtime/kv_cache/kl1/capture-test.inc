// SPDX-License-Identifier: Apache-2.0
#include "k2rt_stack.h"
namespace {
using API70=k2rt_stack_api_v1_2;
using Request70=k2rt_stack_capture_v1;
using Report70=k2rt_stack_capture_report_v1;
static_assert(sizeof(API70)==56 && sizeof(Request70)==160 && sizeof(Report70)==336);

static API70 acquire70() {
    API70 api{};
    k2rt_request query{1,2,2,0,sizeof(api)};
    uint32_t n=0;
    assert(!k2rt_stack_get_api(&query,&api,&n) && n==sizeof(api) && api.run_capture);
    assert(api.base.base.minor==2 && api.base.run_program && api.base.base.bytes==sizeof(api));
    API70 probe{};
    query.table_capacity=sizeof(api)-1;
    assert(k2rt_stack_get_api(&query,&probe,&n)==K2RT_VERSION && !n && !probe.run_capture);
    query.minor_min=0;
    assert(!k2rt_stack_get_api(&query,&probe,&n) && n==sizeof(API66) && probe.base.base.minor==1);
    query.table_capacity=sizeof(api);
    query.minor_max=0;
    assert(!k2rt_stack_get_api(&query,&probe,&n) && n==sizeof(probe.base.base) && !probe.base.base.minor);
    query.minor_min=query.minor_max=3;
    assert(k2rt_stack_get_api(&query,&probe,&n)==K2RT_VERSION && !n);
    return api;
}

struct Test70 : ProgramFixture {
    using ProgramFixture::ProgramFixture;
    API70 a=acquire70();
    Report70 out{};
    Request70 make(unsigned m,unsigned mode,unsigned choose,unsigned capture) {
        auto p=program(m,mode,choose);
        return {sizeof(Request70),capture&p.mask,p};
    }
    int submit(const Request70 &r) { return a.run_capture(ctx,&cur,&r,&out); }

    void invalid() {
        // make() seeds the host oracle for rows which will all be rejected.
        decltype(expected) previous{};
        memcpy(previous,expected,sizeof(expected));
        auto p=make(17,K2RT_STACK_LAST,15,15);
        auto before=cur;
        auto old=ew_calls;
        int ran=launches;
        auto bad=[&](const Request70 &x) {
            assert(submit(x)!=K2RT_OK);
            assert(!out.base.progress.started && !out.base.progress.committed &&
                   !out.base.first_group_error && !out.base.failed_stage);
            for(auto v:out.captured) assert(v==0);
            assert(!cur.pending && cur.revision==before.revision && cur.committed==before.committed &&
                   ew_calls==old && launches==ran);
        };
        auto r=p;
        --r.bytes; bad(r);
        r=p; r.capture_mask=16; bad(r);
        r=p; r.capture_mask=p.program.mask|1u; bad(r);
        r=p; ++r.program.generation; bad(r);
        r=p; ++r.program.revision; bad(r);
        r=p; ++r.program.reserved; bad(r);
        r=p; ++r.program.selected[3]; bad(r);
        r=p; r.program.request.y=r.program.request.x; bad(r);
        assert(a.run_capture(ctx,&cur,nullptr,&out)==K2RT_INVALID);
        assert(a.run_capture(ctx,&cur,&r,nullptr)==K2RT_INVALID);
        assert(a.run_capture(nullptr,&cur,&r,&out)==K2RT_OWNER);
        assert(a.run_capture(ctx,nullptr,&r,&out)==K2RT_INVALID);
        memcpy(expected,previous,sizeof(expected));
    }

    void match(unsigned m,unsigned mode,unsigned ask,unsigned cap,bool decline=false) {
        assert(!cur.committed);
        auto regular=setup(m,mode);
        assert(!call(regular) && made.committed);
        auto before=made;
        auto ref=projected_rows;
        auto glus=glu_rows;
        auto y=reinterpret_cast<float*>(base+(2u<<20));
        std::vector<float> copy(y,y+m*2048+1);
        assert(!api.truncate(ctx,&cur,0));
        auto r=make(m,mode,ask,cap);
        auto rev=cur.revision;
        kunlun::decline66=decline;
        int rc=submit(r);
        kunlun::decline66=false;
        assert(!rc && !memcmp(&out.base.progress,&before,sizeof(before)));
        assert(cur.committed==m && cur.revision==rev+cfg.layers+2 && projected_rows==ref && glus==glu_rows);
        assert(!memcmp(y,copy.data(),copy.size()*sizeof(float)));
        for(unsigned i=0;i<4;++i) {
            auto n=r.program.selected[i];
            auto hit=decline?0u:n;
            const auto &d=out.base.lane[i];
            assert(d.attempts==n && d.started==hit && d.declined==n-hit && !d.rejected && !d.failed);
            assert(d.prepared==hit && d.submitted==hit*(i<2?3:2) && d.committed==hit);
            assert(out.captured[i]==((r.capture_mask>>i&1u)?hit:0));
        }
        assert(submit(r) && !out.base.progress.started);
        assert(!api.truncate(ctx,&cur,0));
        assert(submit(r)==K2RT_OWNER && !out.base.progress.started);
    }
};

static void test_capture70(){
    stack_observer=block_observer=observing=true;
    unsigned paired=0,failures=0;
    for(unsigned d:{64u,128u}) for(unsigned layers:{1u,2u}) {
        Test70 s(d,layers);
        s.invalid();
        for(unsigned m:{1u,2u,17u,64u,128u,129u}) for(unsigned mode:{0u,1u,2u}) {
            for(unsigned mask:{0u,3u,12u,15u}) {
                s.match(m,mode,15,mask);
                ++paired;
            }
        }
        for(unsigned pick:{0u,1u,2u,4u,8u,6u,10u,14u}) {
            s.match(pick&1?1u:17u,1,pick,15);
            ++paired;
        }
        s.match(17,1,15,15,true);
        ++paired;
        // Calls on both earlier tables after a capture have the original
        // semantics. They must not inherit its policy or failure counters.
        s.paired(17,1,15);
        s.batch(17,0);
        s.finish_block();
    }
    for(unsigned mask:{3u,12u}) for(unsigned f=1;f<=15;++f) {
        if(mask==12 && f==4) continue;
        Test70 s(128,2);
        s.batch(1,1);
        auto r=s.make(mask==3?17:1,1,mask,mask);
        const auto at=mask==3?1:2;
        int before=launches;
        kunlun::fault66=f;
        int rc=s.submit(r);
        kunlun::fault66=0;
        const auto &b=s.out.base;
        const auto &d=b.lane[at];
        unsigned stage=(f==3||f==15)?3u:f==4?4u:(f==10||f==14)?(mask==3?3u:5u):f==13?5u:2u;
        unsigned returns=(f==1||f==2||f==7||f==11)?0u:
                         (f==4||f==10||f==14)?2u:f==13?(mask==3?3u:2u):1u;
        assert(rc && b.progress.started && !b.progress.committed && !b.progress.output_rows);
        assert(b.failed_stage==stage && b.first_group_error==rc && s.cur.committed==1);
        assert(d.started==1 && d.failed==1 && !d.declined && !d.committed);
        assert(d.submitted==returns && d.prepared==s.out.captured[at] && d.prepared==unsigned(stage>2));
        assert(b.progress.projections==d.submitted+(mask==3?0u:4u));
        if(f==11) assert(launches>before && !d.submitted);
        auto end=launches;
        assert(s.submit(r)==K2RT_FAILED && !s.out.base.progress.started);
        assert(s.invoke(r.program)==K2RT_FAILED && !s.record.progress.started && launches==end);
        assert(s.api.commit(s.ctx,&s.cur)==K2RT_FAILED);
        s.finish_block(rc);
        ++failures;
    }
    for(unsigned off:{13u,14u}) {
        Test70 s(128,2);
        auto r=s.make(1,1,15,15);
        fault_ew=ew_calls+off;
        int rc=s.submit(r);
        fault_ew=0;
        assert(rc && s.out.captured[0]==2 && s.out.captured[2]==2);
        assert(!s.out.base.progress.committed && !s.cur.committed && !s.out.base.progress.output_rows);
        assert(s.submit(r)==K2RT_FAILED);
        s.finish_block(rc);
        ++failures;
    }
    projected_rows.clear();
    stack_observer=block_observer=observing=false;
    std::printf("PASS capture70 %u full-output pairs, %u sticky faults\n",paired,failures);
}
}
