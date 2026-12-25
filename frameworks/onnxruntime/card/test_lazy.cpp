// Deterministic host-only race tests. This file defines a fake card ABI and
// is never linked into the plugin or hardware kit.
#include "owner.hpp"
#include <atomic>
#include <cassert>
#include <chrono>
using namespace logical_ort;

struct k2rt_card {
    pid_t tid=gettid();
    unsigned pd=99;
    k2rt_card_receipt_v1 r{};
};
enum Mode { OK, FULL, BUSY, COPY_ERROR, RELEASE_ERROR, DISPATCH_NOMEM, DEFERRED_ERROR };
static Mode mode;
static std::atomic<int> opens,closes,loads,starts,dispatched,finished;
static std::atomic<bool> primary_waiting,release_primary,load_started,release_load;
static std::mutex lane[2];

static void wait_until(std::atomic<bool>& flag) {
    auto end=std::chrono::steady_clock::now()+std::chrono::seconds(5);
    while(!flag) {
        assert(std::chrono::steady_clock::now()<end);
        std::this_thread::yield();
    }
}
static int start(uint32_t ordinal,k2rt_card **out) {
    assert(!ordinal);
    *out=new k2rt_card;
    ++opens;
    return 0;
}
static int info(k2rt_card *c,k2rt_card_info_v1 *out) {
    assert(c->tid==gettid());
    out->count=2;
    for(unsigned i=0;i<2;i++) {
        out->pds[i].pd=i;
        out->pds[i].largest_free=1<<24;
    }
    return 0;
}
static int load(k2rt_card *c,uint32_t m,uint32_t n,uint32_t k,const int8_t *w,
                uint64_t bytes,const k2rt_card_options_v1 *o) {
    assert(c->tid==gettid() && m==32 && n==256 && k==128 && bytes==n*k);
    assert(w[3*k+2]==7 && w[2*k+3]==1); // copied B and transposed exactly once
    ++loads;
    c->pd=o?o->pin_pd:1;
    if(o) {
        assert(o->policy==K2RT_CARD_SINGLE && o->pin_pd==0);
        load_started=true;
        wait_until(release_load);
        if(mode==FULL) return K2RT_NOMEM;
        if(mode==BUSY) return K2RT_BUSY;
        if(mode==COPY_ERROR || mode==DEFERRED_ERROR) return K2RT_BACKEND;
        if(mode==DISPATCH_NOMEM) {
            c->r.operation=K2RT_CARD_LOAD;
            return K2RT_NOMEM;
        }
    }
    c->r.operation=K2RT_CARD_LOAD;
    c->r.max_abs_w=7;
    c->r.plan.count=1;
    c->r.plan.shards[0].pd=c->pd;
    c->r.plan.shards[0].arena_bytes=1<<16;
    return 0;
}
static int run(k2rt_card *c,const int8_t *x,uint64_t xb,float *y,uint64_t yb) {
    assert(c->tid==gettid() && xb==32*128 && yb==32*256*4);
    assert(lane[c->pd].try_lock());
    int count=++dispatched;
    if(count==1 || count==3) {
        primary_waiting=true;
        wait_until(release_primary);
    }
    std::fill_n(y,yb/4,float(x[0]));
    c->r.operation=K2RT_CARD_RUN;
    c->r.output_ready=1;
    lane[c->pd].unlock();
    return 0;
}
static int receipt(k2rt_card *c,k2rt_card_receipt_v1 *out) {
    assert(c->tid==gettid());
    if(!c->r.operation) return K2RT_INVALID;
    *out=c->r;
    return 0;
}
static int finish(k2rt_card **p) {
    assert((*p)->tid==gettid());
    int status=mode==RELEASE_ERROR && !(*p)->pd?K2RT_RELEASE:0;
    delete *p;
    *p=nullptr;
    ++closes;
    return status;
}
extern "C" int k2rt_card_get_api(const k2rt_request*,void *ptr,uint32_t *size) {
    auto& a=*static_cast<k2rt_card_api_v1*>(ptr);
    a.major=1;
    a.bytes=*size=sizeof a;
    a.open=start; a.info=info; a.load=load; a.run=run; a.receipt=receipt; a.close=finish;
    a.audit=[](k2rt_card*,const int8_t*,uint64_t)->int{return K2RT_INVALID;};
    return 0;
}
static void trial(Mode scenario) {
    mode=scenario;
    opens=closes=loads=starts=dispatched=finished=0;
    primary_waiting=release_primary=load_started=release_load=false;
    bool fatal=mode==COPY_ERROR || mode==DISPATCH_NOMEM || mode==DEFERRED_ERROR;
    {
        auto owner=std::make_unique<Service>(0,32,256,128);
        Service& service=*owner;
        {
            std::vector<int8_t> w(128*256,1);
            w[2*256+3]=7;
            service.initialize(w.data());
            std::fill(w.begin(),w.end(),-128);
        }
        assert(opens==1 && loads==1);
        auto task=[&](int tag) {
            std::vector<int8_t> x(32*128,int8_t(tag));
            std::vector<int32_t> y(32*256,-1);
            ++starts;
            try {
                service.run(x.data(),y.data());
                assert(std::all_of(y.begin(),y.end(),[&](int v){return v==tag;}));
                ++finished;
                return std::string();
            } catch(const std::exception& e) {
                assert(std::all_of(y.begin(),y.end(),[](int v){return v==-1;}));
                return std::string(e.what());
            }
        };
        auto initial=std::async(std::launch::async,task,1);
        wait_until(primary_waiting);
        auto overlap=std::async(std::launch::async,task,2);
        while(!service.progress().episodes) std::this_thread::yield();
        release_primary=true;
        assert(initial.get().empty() && overlap.get().empty());
        assert(!load_started && loads==1);
        primary_waiting=release_primary=false;
        auto first=std::async(std::launch::async,task,1);
        wait_until(primary_waiting);
        auto builder=std::async(std::launch::async,task,2);
        wait_until(load_started);
        std::vector<std::future<std::string>> futures;
        for(int i=3;i<=12;i++) futures.emplace_back(std::async(std::launch::async,task,i));
        // Hold the weight upload. All submitters must finish on the original
        // owner, even the one which observed the second congested interval.
        release_primary=true;
        assert(first.get().empty());
        assert(builder.get().empty());
        for(auto& f:futures) assert(f.get().empty());
        assert(finished==14 && loads==2 && opens==2);
        if(scenario==RELEASE_ERROR || scenario==DEFERRED_ERROR) {
            std::atomic<bool> entered{false};
            auto closer=std::async(std::launch::async,[&]{entered=true;owner.reset();});
            wait_until(entered);
            assert(closer.wait_for(std::chrono::milliseconds(20))==std::future_status::timeout);
            assert(closes==0);
            release_load=true;
            closer.get();
        } else {
            release_load=true;
            while(!service.progress().status) std::this_thread::yield();
            if(fatal) {
                auto expected=mode==COPY_ERROR?"load FC status=-6":"load FC status=-8";
                assert(task(13)==expected && task(14)==expected);
            } else {
                assert(task(13).empty());
                assert(service.progress().status==(scenario==OK?1u:2u));
            }
        }
    }
    assert(closes==2 && last[0].closed && last[1].closed);
    assert(completed.episodes==2 && completed.status==(fatal?3u:mode==FULL || mode==BUSY?2u:1u));
    assert(completed.trigger_ns<=completed.begin_ns && completed.begin_ns<completed.end_ns);
    if(mode==RELEASE_ERROR) assert(last[1].release==K2RT_RELEASE && last[1].failed);
    if(mode==DEFERRED_ERROR) assert(last[1].failed && completed.status==3);
    std::printf("PASS race mode=%d completed=%d opens=%d closes=%d\n",
                mode,finished.load(),opens.load(),closes.load());
}
int main() {
    for(auto m:{OK,FULL,BUSY,COPY_ERROR,RELEASE_ERROR,DISPATCH_NOMEM,DEFERRED_ERROR}) trial(m);
}
