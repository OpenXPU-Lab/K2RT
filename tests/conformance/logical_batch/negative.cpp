#include "k2rt_card_batch.h"
#include "runtime/pool_compute/provider.h"
#include "runtime/admission/gate.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
namespace {
template<class T> void table(T& api,decltype(k2rt_pool_get_api)* get) {
    k2rt_request r{1,0,0,0,sizeof api-1};
    uint32_t n=123;
    assert(get(&r,&api,&n)==K2RT_VERSION && !n && !api.major);
    ++r.table_capacity;
    assert(!get(&r,&api,&n) && n==sizeof api && api.major==1 && !api.minor && !api.reserved);
}
k2rt_buffer_api_v1 buffer{};
k2rt_pool_api_v1 pool{};
k2rt_pool_compute_api_v1 compute{};
k2rt_pool_batch_api_v1 batch{};
k2rt_card_batch_api_v1 card{};
struct Provider {
    k2rt_context *ctx=nullptr;
    k2rt_pool_fc_i8_v1 fc[2]{};
    int pending=0,issued=0,waits=0,freed=0,destroyed=0,fault=0;
    alignas(64) unsigned char mem[1024]{};
    void setup() {
        k2rt_pool_provider_v1 api{1,sizeof api,
            {1,sizeof api.backend,1,0,17,19,this,
             [](void*,uint32_t pd,uint64_t gen,uint64_t stream){assert(pd==1 && gen==17 && stream==19);return 0;},
             [](void *u,uint32_t slot,uint64_t n,uint64_t *out){
                 auto *p=static_cast<Provider*>(u); assert(!slot && n==sizeof p->mem); *out=uintptr_t(p->mem); return 0;},
             [](void *u,uint32_t slot,uint64_t a){
                 auto *p=static_cast<Provider*>(u); assert(!p->pending && !slot && a==uintptr_t(p->mem) && !p->freed++);return 0;},
             [](void*,uint64_t dst,const void *src,uint64_t n){std::memcpy(reinterpret_cast<void*>(dst),src,n);return 0;},
             nullptr,nullptr,
             [](void *u,uint32_t channel){
                 if(channel==K2RT_UPLOAD) return 0;
                 auto *p=static_cast<Provider*>(u);
                 assert(channel==K2RT_STREAM && p->pending && pool.release(p->ctx,&p->fc[0].x)==K2RT_BUSY);
                 ++p->waits;
                 if(p->fault) return 82;
                 p->pending=0;
                 return 0;},
             [](void*,uint64_t src,void *dst,uint64_t n){std::memcpy(dst,reinterpret_cast<void*>(src),n);return 0;},
             [](void *u){auto *p=static_cast<Provider*>(u); assert(p->freed==1 && !p->destroyed++);return 0;}},
            [](void *u,uint64_t stream,uint32_t m,uint32_t n,uint32_t k,const uint64_t *v) {
                auto& p=*static_cast<Provider*>(u);
                assert(stream==19 && m==2 && n==2 && k==2 && p.pending<2);
                assert(buffer.drain(p.ctx)==K2RT_BUSY && compute.fc_i8(p.ctx,p.fc)==K2RT_BUSY);
                assert(*reinterpret_cast<unsigned char*>(v[0])==3+p.issued);
                *reinterpret_cast<unsigned char*>(v[2])=77+p.issued;
                // A call may not reread caller descriptors after a callback.
                if(!p.issued) p.fc[1].n=0;
                p.pending++; p.issued++;
                return p.fault==1 && p.issued==2?81:0;
            }};
        assert(!compute.open(&api,&ctx) && !pool.create(ctx,sizeof mem));
        unsigned char bytes[16]={11};
        auto& a=fc[0]; a.m=a.n=a.k=2;
        assert(!pool.acquire(ctx,4,64,1,bytes,&a.w));
        assert(!pool.acquire(ctx,16,64,2,bytes,&a.w_max));
        assert(!pool.acquire(ctx,16,64,3,bytes,&a.x_max));
        fc[1]=a;
        for(int i=0;i<2;i++) {
            auto& f=fc[i]; bytes[0]=3+i;
            assert(!pool.acquire(ctx,4,64,0,nullptr,&f.x));
            assert(!pool.acquire(ctx,16,64,0,nullptr,&f.y));
            assert(!pool.acquire(ctx,16,64,0,nullptr,&f.y_max));
            k2rt_pool_ticket_v1 ticket{};
            assert(!pool.submit(ctx,&f.x,bytes,4,&ticket) && !pool.wait(ctx,&ticket));
            assert(!pool.submit(ctx,&f.y_max,bytes,16,&ticket) && !pool.wait(ctx,&ticket));
        }
    }
    void stop() {
        k2rt_state_v1 st{};
        assert(!buffer.close(&ctx,&st) && !ctx && freed==1 && destroyed==1 && st.consumed);
        assert(buffer.close(&ctx,&st)==K2RT_INVALID && freed==1 && destroyed==1);
    }
};
void physical(unsigned mode,int fault) {
    Provider p{},other{};
    p.setup(); other.setup();
    p.fault=fault;
    auto *d=p.fc;
    auto c=p.ctx;
    k2rt_batch_metrics_v1 metrics{7,8,9,10};
    auto run=[&](){return batch.fc_i8(c,d,2,mode,&metrics);};
    assert(batch.fc_i8(c,d,0,mode,&metrics)==K2RT_INVALID);
    assert(batch.fc_i8(c,d,3,mode,&metrics)==K2RT_INVALID);
    assert(batch.fc_i8(c,d,2,2,&metrics)==K2RT_INVALID);
    assert(batch.fc_i8(c,d,2,mode,nullptr)==K2RT_INVALID);
    auto good=d[1];
    d[1].x=other.fc[1].x; assert(run()==K2RT_OWNER); d[1]=good;
    d[1].w.owner++; assert(run()==K2RT_OWNER); d[1]=good;
    d[1].x.generation++; assert(run()==K2RT_OWNER); d[1]=good;
    d[1].x.pd=0; assert(run()==K2RT_OWNER); d[1]=good;
    d[1].k=3; assert(run()==K2RT_INVALID); d[1]=good;
    d[1].y=d[0].y; assert(run()==K2RT_INVALID); d[1]=good;
    d[1].x=d[0].x; assert(run()==K2RT_INVALID); d[1]=good;
    d[1].y=d[0].y_max; assert(run()==K2RT_INVALID); d[1]=good;
    d[1].y_max=d[0].y_max; assert(run()==K2RT_INVALID); d[1]=good;
    d[1].w_max=d[0].x_max; assert(run()==K2RT_INVALID); d[1]=good;
    auto stale=d[1].x;
    assert(!pool.release(c,&stale));
    assert(run()==K2RT_INVALID);
    assert(!pool.acquire(c,4,64,0,nullptr,&d[1].x));
    assert(run()==K2RT_INVALID);
    k2rt_pool_ticket_v1 ticket{};
    unsigned char bytes[4]={4};
    assert(!pool.submit(c,&d[1].x,bytes,4,&ticket));
    assert(run()==K2RT_BUSY && !pool.wait(c,&ticket));
    assert(!p.waits && !p.issued && metrics.launches==7);
    std::thread t([&]{assert(run()==K2RT_OWNER);}); t.join();
    if(!fault) {
        assert(!run() && metrics.launches==2 && metrics.waits==1+mode);
        assert(p.issued==2 && !p.pending && p.waits==int(1+mode));
        for(int i=0;i<2;i++) assert(!pool.download(c,&d[i].y,0,bytes,1) && bytes[0]==77+i);
    } else {
        assert(run()==K2RT_BACKEND && metrics.launches==7 && p.issued==2 && p.pending==2);
        k2rt_state_v1 st{};
        assert(!buffer.query(c,&st) && st.channel==K2RT_STREAM && st.failed);
        assert(st.accepted==unsigned(fault) && st.ambiguous==unsigned(fault==1) && st.primary==80+fault);
        assert(pool.release(c,&d[1].x)==K2RT_BUSY && pool.release(c,&d[0].w)==K2RT_BUSY);
        assert(pool.download(c,&d[0].y,0,bytes,1)==K2RT_BUSY);
        assert(buffer.drain(c)==K2RT_BACKEND && buffer.close(&p.ctx,&st)==K2RT_BUSY);
        assert(!p.freed && !p.destroyed && p.ctx==c);
        p.fault=0;
        assert(!buffer.drain(c));
        assert(pool.download(c,&d[0].y,0,bytes,1)!=0 && pool.download(c,&d[1].y,0,bytes,1)!=0);
        assert(run()==K2RT_FAILED);
    }
    p.stop(); other.stop();
}
void collision(const char *fault,bool at_open,int code) {
    assert(!setenv("K2RT_MOCK_PD1_ONLY","1",1) && !setenv("K2RT_MOCK_FAIL",fault,1));
    k2rt_card_api_v1 single{};
    table(single,k2rt_card_get_api);
    k2rt_card *id=nullptr;
    k2rt_card_batch *b=nullptr;
    std::vector<int8_t> w(256*128,1);
    k2rt_card_options_v1 opt{K2RT_CARD_SPLIT_N,K2RT_CARD_ANY_PD,0,K2RT_CARD_DEVICE,{}};
    assert(!single.open(0,&id) && !card.open(0,&b));
    assert(single.load(id,32,256,128,w.data(),w.size(),&opt)==K2RT_BACKEND);
    assert(card.load(b,32,256,128,2,w.data(),w.size(),&opt)==K2RT_BACKEND);
    assert(single.load(id,32,256,128,w.data(),w.size(),&opt)==K2RT_FAILED);
    assert(card.load(b,32,256,128,2,w.data(),w.size(),&opt)==K2RT_FAILED);
    if(at_open) {
        k2rt_card_receipt_v1 r{};
        k2rt_card_batch_receipt_v1 t{};
        assert(!single.receipt(id,&r) && !card.receipt(b,&t));
        assert(r.owners[1].sdk==code && t.card.owners[1].sdk==code);
    }
    assert(!single.close(&id) && !card.close(&b));
}
void logical_case(const char *fault) {
    assert(!setenv("K2RT_MOCK_PD1_ONLY","1",1) && !setenv("K2RT_MOCK_FAIL",fault,1));
    k2rt_card_batch *id=nullptr;
    assert(!card.open(0,&id));
    auto stale=id;
    std::thread t([&]{assert(card.close(&stale)==K2RT_OWNER && stale==id);});
    t.join();
    std::vector<int8_t> w(256*128,1),x(2*32*128,3);
    std::vector<float> y(2*32*256,-1);
    auto bytes=y.size()*4;
    std::fill(x.begin()+32*128,x.end(),4);
    k2rt_card_options_v1 options{K2RT_CARD_SPLIT_N,K2RT_CARD_ANY_PD,256,K2RT_CARD_DEVICE,{}};
    auto load=[&](unsigned b){return card.load(id,32,256,128,b,w.data(),w.size(),&options);};
    k2rt_admission::Gate gate;
    assert(!gate.acquire(k2rt_admission::profile_bdf));
    assert(load(2)==K2RT_BUSY && !gate.release());
    assert(load(0)==K2RT_INVALID && load(3)==K2RT_INVALID);
    options.budgets[1]=60000;
    assert(load(2)==K2RT_NOMEM);
    options.budgets[1]=0;
    assert(!load(2) && load(1)==K2RT_BUSY);
    assert(card.execute(id,0)==K2RT_INVALID);
    x.back()=-128;
    assert(card.prepare_x(id,x.data(),x.size())==K2RT_INVALID);
    assert(card.execute(id,0)==K2RT_INVALID);
    x.back()=4;
    assert(!card.prepare_x(id,x.data(),x.size()));
    assert(card.execute(id,2)==K2RT_INVALID);
    auto rc=card.execute(id,K2RT_BATCH_TAIL);
    bool submit=!std::strcmp(fault,"second") || !std::strcmp(fault,"tail");
    if(submit) assert(rc==K2RT_BACKEND && card.read_y(id,y.data(),bytes)==K2RT_FAILED);
    else {
        assert(!rc && card.execute(id,0)==K2RT_INVALID && card.prepare_x(id,x.data(),x.size())==K2RT_INVALID);
        assert(card.read_y(id,y.data(),bytes-4)==K2RT_INVALID);
        rc=card.read_y(id,y.data(),bytes);
        if(*fault) assert(rc==K2RT_FAILED);
        else {
            assert(!rc && card.read_y(id,y.data(),bytes)==K2RT_INVALID);
            for(unsigned i=0;i<y.size();i++) assert(y[i]==(i<32*256?384:512));
        }
    }
    k2rt_card_batch_receipt_v1 receipt{};
    assert(!card.receipt(id,&receipt));
    if(*fault) {
        assert(!receipt.card.output_ready && receipt.card.owners[1].status);
        assert(std::all_of(y.begin(),y.end(),[](float v){return v==-1;}));
        assert(card.execute(id,0)==K2RT_FAILED);
    }
    assert(card.close(&id)==(submit?K2RT_RELEASE:0) && !id);
    assert(card.close(&stale)==K2RT_OWNER);
}
}
int main() {
    table(buffer,k2rt_buffer_get_api);
    table(pool,k2rt_pool_get_api);
    table(compute,k2rt_pool_compute_get_api);
    table(batch,k2rt_pool_batch_get_api);
    table(card,k2rt_card_batch_get_api);
    physical(0,0); physical(1,0); physical(0,1); physical(0,2);
    std::puts("PASS all descriptors prevalidated, disjoint leases, prefix errors, drain and exactly-once close");
    collision("probe_busy",false,-3); collision("probe_nomem",false,-8);
    collision("open_busy",true,-3); collision("open_nomem",true,-8);
    std::puts("PASS both APIs isolate SDK -3/-8 from admission, preserving native codes");
    for(auto fault:{"","second","tail","guard","weight"}) logical_case(fault);
    std::puts("PASS logical admission, stale handles, late invalid input and PD1 failure isolation");
}
