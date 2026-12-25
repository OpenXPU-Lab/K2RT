// SPDX-License-Identifier: Apache-2.0
#include "k2rt_stack.h"
namespace {
using API66=k2rt_stack_api_v1_1;
using Program66=k2rt_stack_program_v1;
using Report66=k2rt_stack_report_v1;
static_assert(sizeof(API66)==48 && sizeof(Program66)==152 && sizeof(Report66)==304);

static API66 acquire66() {
    API66 api{};
    k2rt_request query{1,1,1,0,sizeof(api)};
    uint32_t n=0;
    assert(!k2rt_stack_get_api(&query,&api,&n) && n==sizeof(api) && api.run_program);
    assert(api.base.major==1 && api.base.minor==1 && api.base.bytes==sizeof(api));
    API66 probe{};
    query.table_capacity=sizeof(api.base);
    assert(k2rt_stack_get_api(&query,&probe,&n)==K2RT_VERSION && !n && !probe.run_program);
    query.minor_min=0;
    assert(!k2rt_stack_get_api(&query,&probe,&n) && n==sizeof(api.base) && probe.base.minor==0);
    query.table_capacity=sizeof(api);
    assert(!k2rt_stack_get_api(&query,&probe,&n) && n==sizeof(api) && probe.run_program);
    query.minor_max=0;
    probe={};
    assert(!k2rt_stack_get_api(&query,&probe,&n) && n==sizeof(api.base) && !probe.run_program);
    query.minor_min=query.minor_max=2;
    assert(k2rt_stack_get_api(&query,&probe,&n)==K2RT_VERSION && !n);
    return api;
}

struct ProgramFixture : Stack62 {
    API66 api66=acquire66();
    Report66 record{};
    ProgramFixture(unsigned d,unsigned count) : Stack62(d,count) {open_all();}
    Program66 program(unsigned m,unsigned mode,unsigned ask) {
        if (cur.committed+m>capacity) assert(!api.truncate(ctx,&cur,0));
        Program66 p{sizeof(p),0,cfg.layers,0,cur.generation,cur.session,cur.revision,setup(m,mode),{}};
        for (unsigned i=0;i<p.layers;++i) {
            unsigned q=m==1?0:1;
            unsigned g=m==1 || (mode==K2RT_STACK_LAST && i+1==p.layers)?2:3;
            for (auto bit:{q,g}) if (ask&(1u<<bit)) {
                ++p.selected[bit]; p.mask|=1u<<bit;
            }
        }
        return p;
    }
    int invoke(const Program66 &p) {return api66.run_program(ctx,&cur,&p,&record);}
    void deny() {
        // setup() writes the fixture oracle before the call. No preflight
        // rejection should populate those KV slots.
        decltype(expected) previous{};
        memcpy(previous,expected,sizeof(expected));
        auto p=program(17,K2RT_STACK_LAST,15);
        auto before=cur;
        auto ew=ew_calls;
        auto reject=[&](Program66 bad) {
            assert(invoke(bad)!=K2RT_OK);
            assert(!record.progress.started && !record.progress.committed && !record.failed_stage);
            assert(ew_calls==ew && cur.revision==before.revision && !cur.pending);
            for(const auto &d:record.lane) assert(!d.attempts && !d.committed);
        };
        setenv("KUNLUN_HPC55_EVO","2048x6144x128:stage",1);
        reject(p);
        unsetenv("KUNLUN_HPC55_EVO");
        for(int n:{256,2048,5632,6144}) {
            if ((n==5632 || n==6144) && n!=(cfg.d==64?5632:6144)) continue;
            kunlun::smaller_plan_n68=n;
            reject(p);
            kunlun::smaller_plan_n68=0;
        }
        auto b=p;
        ++b.session; reject(b);
        b=p; ++b.generation; reject(b);
        b=p; ++b.revision; reject(b);
        b=p; ++b.layers; reject(b);
        b=p; ++b.bytes; reject(b);
        b=p; b.mask|=1u; reject(b);
        b=p; b.mask|=16u; reject(b);
        b=p; b.mask=0; reject(b);
        b=p; b.reserved=1; reject(b);
        b=p; ++b.request.model_epoch; reject(b);
        b=p; b.request.selection=K2RT_STACK_ALL; reject(b);
        b=p; b.request.scratch=b.request.x; reject(b);
        for (unsigned i=0;i<4;++i) {b=p; ++b.selected[i]; reject(b);}
        memcpy(expected,previous,sizeof(expected));
    }
    void paired(unsigned m,unsigned mode,unsigned mask,bool decline=false) {
        if (cur.committed+m>capacity) assert(!api.truncate(ctx,&cur,0));
        auto before=cur;
        auto r=setup(m,mode);
        assert(!call(r) && made.committed);
        auto old_progress=made;
        auto ref=projected_rows;
        auto old_glu=glu_rows;
        auto *dest=reinterpret_cast<float*>(base+(2u<<20));
        std::vector<float> y(dest,dest+2048*m+1);
        assert(!api.truncate(ctx,&cur,before.committed));
        Program66 p=program(m,mode,mask);
        auto revision=cur.revision;
        kunlun::decline66=decline;
        assert(!invoke(p));
        kunlun::decline66=false;
        const auto &a=record.progress;
        assert(!record.failed_stage && !record.first_group_error);
        assert(a.started && a.committed && a.layers==p.layers && a.projections==7*p.layers);
        assert(!memcmp(&a,&old_progress,sizeof(a)));
        assert(plane_index==p.layers && ref==projected_rows && old_glu==glu_rows);
        assert(cur.committed==before.committed+m && cur.revision==revision+2+p.layers);
        assert(!memcmp(dest,y.data(),4*y.size()));
        for (unsigned i=0;i<4;++i) {
            const auto &d=record.lane[i];
            auto count=p.selected[i], active=decline?0u:count;
            assert(d.attempts==count && d.declined==count-active && !d.failed && !d.rejected);
            assert(d.started==active && d.committed==active && d.prepared==active);
            assert(d.submitted==active*(i<2?3:2));
        }
        assert(invoke(p)!=K2RT_OK && !record.progress.started);
        assert(!api.truncate(ctx,&cur,before.committed));
        assert(invoke(p)==K2RT_OWNER && !record.progress.started);
    }
};

static void test_groups66() {
    stack_observer=block_observer=observing=true;
    unsigned pairs=0,faults=0;
    for (unsigned d:{64u,128u}) for (unsigned layers:{1u,2u}) {
        ProgramFixture s(d,layers);
        s.deny();
        for(unsigned mode:{0u,1u,2u}) for(unsigned m:{1u,2u,17u,64u,128u,129u}) {
            s.paired(m,mode,15);
            ++pairs;
        }
        for(unsigned ask:{0u,1u,2u,3u,4u,6u,8u,10u,12u}) {
            s.paired(ask%2?1u:17u,1,ask);
            ++pairs;
        }
        s.paired(17,1,15,true);
        ++pairs;
        s.finish_block();
    }
    for(unsigned mask:{3u,12u}) for (unsigned f:{1u,2u,3u,4u,5u,6u,7u,8u,9u,10u}) {
        if (mask==12 && f==4) continue;
        ProgramFixture s(128,2);
        s.batch(1,1);
        auto p=s.program(mask==3?17:1,1,mask);
        kunlun::fault66=f;
        int rc=s.invoke(p);
        kunlun::fault66=0;
        const auto &a=s.record;
        unsigned stage=f==2||f==6?2u:f==3?3u:f==4?4u:f==10?(mask==3?3u:5u):1u;
        assert(rc && a.progress.started && !a.progress.committed && !a.progress.output_rows);
        assert(a.failed_stage==stage && a.first_group_error==rc && s.cur.committed==1);
        const auto &lane=a.lane[mask==3?1:2];
        assert(lane.started==1 && lane.failed==1 && !lane.declined && !lane.committed);
        assert(lane.submitted==(f==6||f==3?1u:f==10||f==4?2u:0u));
        assert(a.progress.projections==lane.submitted+(mask==3?0u:4u));
        assert(s.invoke(p)==K2RT_FAILED && !s.record.progress.started);
        assert(s.api.commit(s.ctx,&s.cur)==K2RT_FAILED);
        s.finish_block(rc);
        ++faults;
    }
    projected_rows.clear();
    stack_observer=block_observer=observing=false;
    std::printf("PASS grouped stack, %u full-output pairs, %u sticky faults\n",pairs,faults);
}
}
