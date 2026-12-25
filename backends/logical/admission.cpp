/* Run only in the mock directory prepared by negative.sh. */
#include "k2rt_card.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
namespace {
using X=std::vector<int8_t>;
using Y=std::vector<float>;
constexpr uint32_t m=32,n=256,k=128;
static k2rt_card_api_v1 api{};
struct Handle {
    k2rt_card *id=nullptr;
    explicit Handle(const char *pd1_fault="") {
        assert(!setenv("K2RT_PD1_NEGATIVE",pd1_fault,1));
        assert(api.open(0,&id)==0 && id);
    }
    void finish(int code=0) {
        auto stale=id;
        assert(api.close(&id)==code && !id);
        k2rt_card_info_v1 info{};
        assert(api.info(stale,&info)==K2RT_OWNER);
        assert(api.close(&stale)==K2RT_OWNER && stale);
    }
};
void rank_identity() {
    for(const char *fault:{"rank-absent","ids-duplicate","wrong-devid","wrong-onboard"}) {
        assert(!setenv("K2RT_PD1_NEGATIVE",fault,1));
        k2rt_card *id=nullptr;
        assert(api.open(0,&id)==K2RT_OWNER && !id);
    }
    Handle h;
    k2rt_card_info_v1 info{};
    assert(!api.info(h.id,&info) && info.count==2);
    X x(m*k,2),w(n*k,3);
    Y y(m*n,99);
    k2rt_card_options_v1 o{K2RT_CARD_SPLIT_N,K2RT_CARD_ANY_PD,256,K2RT_CARD_DEVICE,{}};
    assert(api.load(h.id,m,n,k,w.data(),w.size(),&o)==K2RT_INVALID);
    o.objective=K2RT_CARD_RESIDENT;
    assert(!api.load(h.id,m,n,k,w.data(),w.size(),&o));
    assert(!api.run(h.id,x.data(),x.size(),y.data(),4*y.size()));
    assert(std::all_of(y.begin(),y.end(),[](float value){return value==6*k;}));
    k2rt_card_receipt_v1 r{};
    assert(!api.receipt(h.id,&r) && r.output_ready && r.owners[0].pd==0 && r.owners[1].pd==1 &&
           r.owners[0].pid!=r.owners[1].pid && r.owners[0].launches==1 && r.owners[1].launches==1);
    h.finish();
    std::puts("PASS scoped PD0/PD1 split FC and four rejected rank identities");
}
void invalid_requests() {
    k2rt_card *id=nullptr;
    assert(api.open(1,&id)==K2RT_INVALID && !id);
    Handle h;
    std::thread wrong_thread([&] {
        k2rt_card_info_v1 info{};
        assert(api.info(h.id,&info)==K2RT_OWNER);
        assert(api.close(&h.id)==K2RT_OWNER);
    });
    wrong_thread.join();
    auto c=h.id;
    X x(m*k,2),w(n*k,3);
    Y y(m*n,99);
    k2rt_card_options_v1 o{K2RT_CARD_SPLIT_N,K2RT_CARD_ANY_PD,0,K2RT_CARD_RESIDENT,{}};
    assert(api.execute(c)==K2RT_INVALID);
    assert(api.load(c,m,n,k,w.data(),w.size()-1,&o)==K2RT_INVALID);
    w.back()=-128;
    assert(api.load(c,m,n,k,w.data(),w.size(),&o)==K2RT_INVALID);
    w.back()=3;
    assert(api.load(c,m-1,n,k,w.data(),w.size(),&o)==K2RT_UNSUPPORTED);
    o.budgets[1]=1;
    assert(api.load(c,m,n,k,w.data(),w.size(),&o)==K2RT_NOMEM);
    o.budgets[1]=0;
    o.pin_pd=1;
    assert(api.load(c,m,n,k,w.data(),w.size(),&o)==K2RT_INVALID);
    o.pin_pd=K2RT_CARD_ANY_PD;
    assert(!api.load(c,m,n,k,w.data(),w.size(),&o));
    assert(api.load(c,m,n,k,w.data(),w.size(),&o)==K2RT_BUSY);
    assert(api.execute(c)==K2RT_INVALID);
    assert(api.audit(c,x.data(),x.size())==K2RT_INVALID);
    assert(api.run(c,x.data(),x.size(),y.data(),4*y.size()-1)==K2RT_INVALID);
    assert(api.read_y(c,y.data(),4*y.size())==K2RT_INVALID);
    assert(std::all_of(y.begin(),y.end(),[](float v){return v==99;}));
    std::fill(w.begin(),w.end(),11);
    assert(!api.run(c,x.data(),x.size(),y.data(),4*y.size()));
    assert(std::all_of(y.begin(),y.end(),[](float v){return v==6*k;}));
    x.back()=-128;
    assert(api.prepare_x(c,x.data(),x.size())==K2RT_INVALID);
    assert(api.read_y(c,y.data(),4*y.size())==K2RT_INVALID);
    assert(api.execute(c)==K2RT_INVALID);
    h.finish();
    std::puts("PASS ownership, shape, pressure, lease lifetime and stale result gates");
}
void magnitude_limits() {
    constexpr unsigned dim=4096;
    Handle h;
    X x(m*dim,-33),w(128*dim,127);
    Y y(m*128,0);
    assert(!api.load(h.id,m,128,dim,w.data(),w.size(),nullptr));
    assert(api.run(h.id,x.data(),x.size(),y.data(),4*y.size())==K2RT_INVALID);
    std::fill(x.begin(),x.end(),-32);
    assert(!api.run(h.id,x.data(),x.size(),y.data(),4*y.size()));
    assert(std::all_of(y.begin(),y.end(),[](float v){return v==-32*127*4096;}));
    h.finish();
    std::puts("PASS K4096 bounded integer admission");
}
void injected(const char *fault,bool during_load,bool release_error) {
    Handle h(fault);
    X x(m*k,11),w(n*k,13);
    Y y(m*n,99);
    k2rt_card_options_v1 o{K2RT_CARD_SPLIT_N,K2RT_CARD_ANY_PD,256,K2RT_CARD_RESIDENT,{}};
    int rc=api.load(h.id,m,n,k,w.data(),w.size(),&o);
    if(!during_load) {
        assert(rc==0);
        rc=api.run(h.id,x.data(),x.size(),y.data(),4*y.size());
    }
    if(!std::strcmp(fault,"free")) assert(!rc);
    else {
        assert(rc);
        assert(std::all_of(y.begin(),y.end(),[](float v){return v==99;}));
        k2rt_card_receipt_v1 r{};
        assert(!api.receipt(h.id,&r) && !r.output_ready);
        assert(!r.owners[0].status && r.owners[1].status);
        assert(api.read_y(h.id,y.data(),4*y.size())==K2RT_FAILED);
        assert(api.run(h.id,x.data(),x.size(),y.data(),4*y.size())==K2RT_FAILED);
    }
    h.finish(release_error?K2RT_RELEASE:K2RT_OK);
    std::printf("PASS one-sided %s failure\n",fault);
}
}
int main() {
    k2rt_request req{1,0,0,0,sizeof api-1};
    uint32_t nbytes=7;
    assert(k2rt_card_get_api(&req,&api,&nbytes)==K2RT_VERSION && !nbytes && !api.open);
    req.table_capacity++;
    assert(!k2rt_card_get_api(&req,&api,&nbytes) && nbytes==sizeof api);
    rank_identity();
    invalid_requests();
    magnitude_limits();
    injected("stream",true,false);
    injected("copy",true,true);
    injected("submit",false,true);
    injected("wait",false,true);
    injected("guard",false,false);
    injected("weight",false,false);
    injected("free",false,true);
}
