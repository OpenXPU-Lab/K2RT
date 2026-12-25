// SPDX-License-Identifier: Apache-2.0
#include "driver.hpp"
#include <cassert>
#include <cstdio>
using namespace stack_model;
#ifdef NDEBUG
#error Host checks require assertions
#endif
namespace {
struct Mock {
    U fault=0,calls=0;
    k2rt_kv_stats_v1 ledger{};
    std::vector<float> cache=Floats(256);
    Mock(){ledger.cold_bytes=100000;}
};
Mock &mock(k2rt_dense_q4 *c){return *reinterpret_cast<Mock*>(c);}
int stats(k2rt_dense_q4 *c,const k2rt_kv_cursor_v1*,k2rt_kv_stats_v1 *s){
    *s=mock(c).ledger;return 0;
}
int cut(k2rt_dense_q4 *c,k2rt_kv_cursor_v1 *p,U n){
    auto &m=mock(c);
    if(m.fault==6)return 1;
    ++m.ledger.truncations;m.ledger.discarded_rows+=p->committed-n;
    p->committed=n;++p->revision;return 0;
}
int io(k2rt_dense_q4 *c,k2rt_kv_cursor_v1 *p,const k2rt_stack_io_v1 *v,k2rt_stack_io_report_v1 *r){
    auto &m=mock(c);++m.calls;
    auto &pr=v->execution.program;
    auto &t=pr.request;
    const U n=t.selection==K2RT_STACK_ALL?t.rows:U(t.selection==K2RT_STACK_LAST);
    assert(!pr.mask && !v->execution.capture_mask && !v->reserved);
    assert(pr.generation==9 && pr.session==5 && pr.revision==p->revision);
    assert(t.model_epoch==4 && t.position==p->committed && pr.layers==3);
    assert(t.x.root.id==2 && t.scratch.root.id==3 && t.y.root.id==(n?4u:0u));
    assert(v->input && v->input_bytes==t.rows*row && v->output_bytes==n*row);
    assert(n ? v->output!=nullptr : !v->output && !t.y.root.owner);
    r->upload_attempted=1;
    if(m.fault==1)return 1;
    r->uploaded_bytes=t.rows*row;
    auto &u=r->execution.base.progress;
    u.started=1;
    if(m.fault==2)return 1;
    u.layers=pr.layers;u.norms=u.residuals=2*pr.layers;
    u.swiglu=pr.layers;u.projections=7*pr.layers;u.final_norm=n!=0;u.output_rows=n;
    for(U j=0;j<t.rows;++j)m.cache[t.position+j]=v->input[width*j];
    p->revision+=2+pr.layers;p->committed+=t.rows;u.committed=1;
    auto &z=m.ledger;z.appended_rows+=t.rows;++z.committed_batches;
    z.k_writes+=pr.layers;z.v_writes=z.completed_layers=z.k_writes;
    z.written_bytes+=1024*t.rows*pr.layers;
    r->download_attempted=n!=0;
    if(m.fault==3)return 1;
    for(U j=0;j<n;++j){
        float sum=0;
        for(U i=0;i<=p->committed-n+j;++i)sum+=m.cache[i];
        std::fill_n(v->output+j*width,width,sum);
    }
    r->downloaded_bytes=n*row;r->delivered=1;
    if(m.fault==4)++p->revision;
    if(m.fault==5)++z.v_writes;
    if(m.fault==7)++r->execution.base.lane[1].attempts;
    if(m.fault==8)v->output[0]=std::numeric_limits<float>::infinity();
    if(m.fault==9)r->delivered=0;
    return 0;
}
struct Run {
    Mock m{};
    k2rt_stack_api_v1_3 a{};
    k2rt_kv_api_v1 k{};
    k2rt_kv_config_v1 cfg{sizeof(cfg),3,256,64,128,16,2,K2RT_FLASH_F32,1,0,9,this,4};
    k2rt_kv_cursor_v1 p{9,5,1,0,0,0,0};
    Run(){
        a.base.base.base.major=1;a.base.base.base.minor=3;
        a.base.base.base.bytes=sizeof(a);a.run_io=io;k.stats=stats;k.truncate=cut;
    }
    Driver start(B out=4){
        return Driver(reinterpret_cast<k2rt_dense_q4*>(&m),a,k,p,cfg,{1,2},{1,3},{1,out},m.ledger.cold_bytes);
    }
};
template<class F>void reject(F f){
    try{f();}catch(const std::runtime_error&){return;}
    assert(false);
}
void exercise(U selection,bool dirty){
    Run r;
    auto d=r.start();
    U emitted=0;
    float teacher[6]{};
    walk(81,64,256,selection,dirty,93,[&](Stage s,U at,U src,U n,U pick){
        Floats x(width*n);
        for(U j=0;j<n;++j)x[j*width]=float(src+j+1);
        d.append(at,n,pick,x,[&](U first,U count,const Floats &z){
            emitted+=count;
            for(U i=0;i<count;++i){
                const U pos=first+i;
                if(s!=Stage::dirty)assert(z[i*width]==float((pos+1)*(pos+2)/2));
                if(s==Stage::teacher)teacher[pos-81]=z[i*width];
                if(s==Stage::replay||s==Stage::restore)assert(z[i*width]==teacher[pos-81]);
                if(s==Stage::dirty)assert(z[i*width]!=teacher[pos-81]);
            }
        });
    },[&](U keep){d.truncate(keep);});
    assert(r.p.committed==87 && r.m.ledger.truncations==(dirty?3u:1u));
    assert(emitted==(dirty?24u:12u)+(selection==K2RT_STACK_ALL?81u:U(selection==K2RT_STACK_LAST)));
}
}
