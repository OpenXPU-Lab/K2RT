// SPDX-License-Identifier: Apache-2.0
#include "verify.hpp"
#include <cassert>
#include <iostream>
#include <memory>
#include <utility>

namespace v=k2rt::iq61;
using U=v::U;
struct Arg { U value,offset,bytes; unsigned kind,reserved; };
struct Command {
    unsigned kind,pd,dst_pd,arg_count;
    U id,offset,dst_id,dst_offset,bytes;
    Arg args[17];
};
struct Chain {
    Command rows[2]{};
    auto data() const {return rows;}
    std::size_t size() const {return 2;}
};
struct Lease {void* session;U generation,reservation,sequence;unsigned pd;};
struct Spec {
    Lease lease;
    unsigned layer,experts,gu,down;
    struct {U id;} code[8]{};
    struct {U id,at,bytes,capacity;} mem[20]{};
};
struct Core { void (*verify_plan)(const Spec&,const Chain&,bool); };
struct Parent {bool ready;void* s;U generation;};
struct Pool {unsigned pd;U id,size;};
struct Borrow {
    static void stream(const Spec&,const Chain&,bool){++checks;}
    inline static unsigned checks=0;
    std::unique_ptr<Core> core=std::make_unique<Core>(Core{stream});
    Lease lease{};
    U base=256;
    Spec spec{};
    Chain chain{};
    int fault=0;
    unsigned calls=0;
    int run(Parent&,unsigned,unsigned,const std::int32_t*,const float*,const float*,float* y,bool scalar){
        if(fault==1)return 1;
        if(fault!=2)core->verify_plan(spec,chain,scalar);
        if(fault==3)core->verify_plan(spec,chain,scalar);
        ++calls;
        y[0]=9;
        if(fault==4)return -1;
        if(fault==5)throw 5;
        if(fault!=6)++lease.sequence;
        return 0;
    }
};
using Guard=v::Verify<Spec,Chain>;
void test(unsigned f) {
    int session=0;
    Parent p{true,&session,7};
    Pool pool{0,21,65536};
    Borrow a;
    a.lease={&session,7,21,2,0};
    auto& s=a.spec;
    s.lease=a.lease;s.lease.sequence=1;
    s.layer=2;s.experts=16;s.gu=s.down=22;
    for(unsigned i=0;i<6;++i)s.code[i].id=30+i;
    for(unsigned i=0;i<20;++i)s.mem[i]={21,512u+i*1024u,256,65536};
    v::Live b{&p,&session,7,21,256,65536,2,2,4,16,22,22,{30,31,32,33,34,35,0,0},std::this_thread::get_id()};
    U words[]={0,6,1,256,256,1,1280,256,1,2304,256,1,3328,256,2,2048,0,2,1,0};
    v::Reference r{words,20,1,false};
    auto& c=a.chain.rows[0];
    c.kind=1;c.arg_count=6;c.id=30;
    for(unsigned j=0;j<4;++j)c.args[j]={21,512u+j*1024u,256,1,0};
    c.args[4]={2048,0,0,2,0};c.args[5]={1,0,0,2,0};
    auto& w=a.chain.rows[1];w.kind=4;
    if(f<=6)a.fault=int(f);
    switch(f){
        case 7:b.thread={};break;
        case 8:b.session=nullptr;break;
        case 9:b.generation++;break;
        case 10:b.sequence--;break;
        case 11:pool.id++;break;
        case 12:pool.pd++;break;
        case 13:pool.size--;break;
        case 14:b.handles[3]=30;break;
        case 15:b.handles[7]=60;break;
        case 16:b.handles[2]=99;break;
        case 17:s.lease.pd++;break;
        case 18:s.mem[3].at++;break;
        case 19:c.args[0].kind++;break;
        case 20:c.args[4].value+=1ULL<<32;break;
        case 21:c.args[16].value=1;break;
        case 22:c.args[1].value=11;break;
        case 23:c.args[2].offset+=256;break;
        case 24:c.arg_count++;break;
        case 25:c.pd++;break;
        case 26:c.id++;break;
        case 27:w.kind=1;break;
        case 28:w.id=7;break;
        case 29:r.count--;break;
        case 30:words[11]++;break;
        case 31:s.layer++;break;
        case 32:b.parent=nullptr;break;
        case 33:c.args[2].reserved++;break;
    }
    int32_t ids[32]{};
    float coeff[32]{},x[8192]{},y[8192]{};y[0]=-1;
    unsigned claims=0;
    auto run=[&](){return Guard::run(p,a,pool,b,r,ids,coeff,x,f==34?x:y,
        [&](auto const&,auto const&){return ++claims==1 && f!=35;});};
    bool failed=false;
    try{run();}catch(const std::runtime_error&){failed=true;}
    assert(failed==(f!=0) && a.core->verify_plan==Borrow::stream);
    if(!f){
        assert(y[0]==9 && a.calls==1 && a.lease.sequence==3);
        try{run();assert(false);}catch(const std::runtime_error&){}
        assert(a.calls==1 && claims==1);
    }else assert(y[0]==-1 && a.calls==unsigned(f==2 || (f>=4 && f<=6)));
}
int main(){
    for(unsigned i=0;i<=35;++i)test(i);
    test(0);
    std::cout<<"PASS 35 faults + replay + fresh scope\n";
}
