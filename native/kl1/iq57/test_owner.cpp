// SPDX-License-Identifier: Apache-2.0
#include "iq_owner.hpp"
#include <cassert>
using namespace k2rt::iq57;
#ifdef IQ57_PLAN_TEST
static std::vector<U> trace;
static unsigned launched;
static int fault;
static k2rt_v04_report stats;
extern "C" int k2rt_v04_report_state(k2rt_v04_session*, k2rt_v04_report* r){*r=stats;return 0;}
extern "C" int k2rt_v04_validate_launch(k2rt_v04_session*,unsigned p,U h,const Arg* a,size_t n){
    trace.insert(trace.end(),{p,h,n});
    for(unsigned i=0;i<n;i++)trace.insert(trace.end(),{a[i].kind,a[i].value,a[i].offset,a[i].bytes});
    return 0;
}
extern "C" int k2rt_v04_launch(k2rt_v04_session*,unsigned,U,const Arg*,size_t){
    ++launched;++stats.launches;++stats.launch_attempts;return fault==11?-1:0;
}
extern "C" int k2rt_v04_wait(k2rt_v04_session*,unsigned){++stats.waits;return 0;}
extern "C" int k2rt_v04_upload(k2rt_v04_session*,unsigned,U,U,const void*,U n){stats.h2d_bytes+=n;return 0;}
extern "C" int k2rt_v04_download(k2rt_v04_session*,unsigned,U,U,void* b,U n){
    if(n%8192 || n<=8192)for(U i=0;i<n/4;i+=64){
        auto q=static_cast<uint32_t*>(b)+i;
        if(fault!=16){std::fill_n(q,16,0);q[0]=1;}
        if(fault==17)q[16]=0;
    }
    stats.d2h_bytes+=n;return 0;
}
#endif
// Host tests only. The caller passes pre-bound handles and body regions.
extern "C" int examine(k2rt_v04_session* session,const unsigned* param,const int32_t* bank,
            const Region* buffers,const U* codes,const int32_t* ids,const float* c,const float* x,float* y,
            U* expected,size_t words,int which) try{
    Spec s{};
    s.lease={session,1,2,3,0};s.layer=param[0];s.experts=param[1];s.gu=param[2];s.down=param[3];
    s.bank.assign(bank,bank+param[4]);
    unsigned rows=param[5];
    for(unsigned i=0;i<NB;i++)s.mem[i]=buffers[i];
    for(unsigned i=0;i<NR;i++)s.code[i]={codes[i],sha[i]};
    auto l=s.lease;
#ifdef IQ57_PLAN_TEST
    trace.clear();launched=0;fault=which;stats={};stats.pd_mask=1;
    switch(which){
        case 1:++l.generation;break;
        case 2:++l.sequence;break;
        case 3:++l.pd;break;
        case 4:s.mem[DY]=s.mem[GY];break;
        case 5:s.mem[GP].bytes-=256;break;
        case 6:s.mem[GW].at++;break;
        case 7:std::swap(s.bank[0],s.bank[1]);break;
        case 8:s.code[ENC].digest=sha[M4];break;
        case 9:++l.reservation;break;
        case 10:s.code[MAC].id=s.code[M4].id;break;
        case 12:rows=1;break;
        case 13:s.bank.pop_back();s.mem[GRAW].bytes-=stride(s.gu,2048,1024);
            s.mem[DRAW].bytes-=stride(s.down,512,2048);break;
        case 14:++s.layer;break;
        case 15:stats.pending_mask=1;break;
    }
#else
    assert(!which && !words && !expected);
#endif
    Owner o(s);
    struct P {
        bool ready=true;k2rt_v04_session* s; U generation=1,expected_launches=0,expected_waits=0;
        U expected_h2d=0,expected_d2h=0,hot_h2d[2]{},hot_d2h[2]{};
    } p{true,session};
    struct Layer {unsigned id;};
    std::array<Layer,1> original{{{which==18?param[0]:999}}};
    auto ticket=l;
    int v=offer(p,original,&o,ticket,param[0],rows,ids,c,x,y);
    if(!v)assert(ticket.sequence==l.sequence+1 && p.expected_waits==1 &&
                 p.expected_h2d==10752*rows && p.hot_h2d[0]==p.expected_h2d &&
                 p.expected_d2h==10496*rows && p.hot_d2h[0]==p.expected_d2h);
    else assert(!p.expected_launches && ticket.sequence==l.sequence);
#ifdef IQ57_PLAN_TEST
    Receipt r{};
    if(which){assert((which==16 || which==17 ? launched>0 : launched==unsigned(which==11)) && !r.launches);return v;}
    assert(trace.size()==words && std::equal(trace.begin(),trace.end(),expected));
    assert(!v && launched==p.expected_launches);
    assert(o.rows(l,param[0],rows,ids,c,x,y,r)==error && launched==stats.launches);
    ++l.sequence;
    assert(o.rows(l,param[0],rows,ids,c,x,y,r)==error);
#endif
    return v;
} catch(...){return -1;}
