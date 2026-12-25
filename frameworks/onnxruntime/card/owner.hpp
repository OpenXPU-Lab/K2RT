#pragma once
#include "k2rt_card.h"
#include "k2rt_card_replicas.hpp"
#include <memory>
#include <algorithm>
#include <charconv>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>
#include <unistd.h>

namespace logical_ort {
inline void check(bool ok,const char *msg) {
    if(!ok) throw std::runtime_error(msg);
}
inline void call(int code,const char *msg) {
    if(code) throw std::runtime_error(std::string(msg)+" status="+std::to_string(code));
}
inline uint64_t setting(const char *key) {
    auto *s=std::getenv(key);
    if(!s) return 0;
    uint64_t value=0;
    auto *end=s+std::strlen(s);
    auto result=std::from_chars(s,end,value);
    check(result.ec==std::errc{} && result.ptr==end,key);
    return value;
}

// A diagnostic slot for one observed operator. Never used to drive execution.
struct Snapshot {
    uint64_t tid,budget,cap,closed,failed;
    int64_t release;
    k2rt_card_info_v1 info;
    k2rt_card_receipt_v1 load,latest;
};
static Snapshot last[2]{};
static Snapshot born[2]{};
static k2rt_replicas::Growth completed{};
static thread_local k2rt_card_receipt_v1 caller{};
static std::mutex diagnostics;
class Owner {
    uint32_t ordinal,m,n,k,pin;
    std::vector<float> y;
    k2rt_card_api_v1 api{};
    k2rt_card *card=nullptr;
    Snapshot state{};
    std::mutex submit,lock;
    std::condition_variable ready;
    bool stopping=false;
    std::packaged_task<void()> job;
    std::thread thread;
    void publish() noexcept {
        std::lock_guard<std::mutex> guard(diagnostics);
        auto index=pin!=K2RT_CARD_ANY_PD;
        if(!state.closed && !state.failed && state.latest.operation!=K2RT_CARD_RUN)
            born[index]=state;
        last[index]=state;
    }
    void loop() {
        state.tid=gettid();
        for(;;) {
            std::unique_lock<std::mutex> holder(lock);
            ready.wait(holder,[this]{return stopping || job.valid();});
            if(stopping) break;
            auto task=std::move(job);
            holder.unlock();
            task();
        }
        if(card) state.release=api.close(&card);
        state.closed=!card;
        if(card || state.release) {
            state.failed=1;
            std::fprintf(stderr,"K2RT card close failed status=%lld\n",(long long)state.release);
        }
        publish();
    }
    template<class F> void invoke(F fn) {
        std::lock_guard<std::mutex> serial(submit);
        std::packaged_task<void()> task([this,fn] {
            check(!state.failed,"K2RT owner retired");
            try { fn(); publish(); }
            catch(...) {state.failed=1; publish(); throw;}
        });
        auto result=task.get_future();
        {
            std::lock_guard<std::mutex> holder(lock);
            job=std::move(task);
        }
        ready.notify_one();
        result.get();
    }
public:
    Owner(uint32_t ordinal,uint32_t m,uint32_t n,uint32_t k,uint32_t pin=K2RT_CARD_ANY_PD):
        ordinal(ordinal),m(m),n(n),k(k),pin(pin),thread([this]{loop();}) {}
    Owner(const Owner&)=delete;
    ~Owner() {
        {
            std::lock_guard<std::mutex> holder(lock);
            stopping=true;
        }
        ready.notify_one();
        thread.join();
    }
    bool initialize(const std::vector<int8_t>& w,uint64_t budget,uint32_t guard) {
        bool accepted=false;
        invoke([&] {
            state.budget=budget;
            uint32_t size=0;
            const k2rt_request req{1,0,0,0,sizeof api};
            call(k2rt_card_get_api(&req,&api,&size),"card API");
            check(size==sizeof api && api.bytes==size && api.major==1 && !api.minor &&
                  !api.reserved && api.open && api.info && api.load && api.run && api.receipt &&
                  api.close && api.audit,"card ABI mismatch");
            call(api.open(ordinal,&card),"open card");
            call(api.info(card,&state.info),"query card");
            auto count=state.info.count;
            check(count && count<=K2RT_CARD_MAX_PDS && state.info.ordinal==ordinal,"bad device");
            // Divide an optional per-operator allowance evenly, rounding down.
            // The adapter / Rust planner alone chooses SINGLE, M or N.
            state.cap=state.budget/count;
            check(!state.budget || state.cap,"FC budget too small");
            k2rt_card_options_v1 o{K2RT_CARD_AUTO,K2RT_CARD_ANY_PD,uint32_t(256*guard),
                                    K2RT_CARD_RESIDENT,{state.cap,state.cap}};
            if(pin!=K2RT_CARD_ANY_PD) {
                o.policy=K2RT_CARD_SINGLE;
                o.pin_pd=pin;
            }
            auto status=api.load(card,m,n,k,w.data(),w.size(),
                                 guard || state.budget || pin!=K2RT_CARD_ANY_PD?&o:nullptr);
            if(pin!=K2RT_CARD_ANY_PD && (status==K2RT_NOMEM || status==K2RT_BUSY)) {
                // Only a refusal before dispatch is eligible for fallback.
                k2rt_card_receipt_v1 probe{};
                if(api.receipt(card,&probe)==K2RT_INVALID) {
                    state.release=api.close(&card);
                    call(state.release,"declined replica close");
                    check(!card,"declined replica retained");
                    return;
                }
            }
            call(status,"load FC");
            call(api.receipt(card,&state.load),"load receipt");
            y.resize(size_t(m)*n);
            state.latest=state.load;
            if(guard) {
                std::vector<int8_t> zeros(m*k);
                call(api.audit(card,zeros.data(),zeros.size()),"guarded audit");
                call(api.receipt(card,&state.latest),"audit receipt");
            }
            accepted=true;
        });
        return accepted;
    }
    uint32_t additional() const {
        return k2rt_replicas::additional(state.info,state.load.plan,state.cap);
    }
    void run(const int8_t *input,int32_t *output) {
        invoke([&] {
            call(api.run(card,input,m*k,y.data(),y.size()*sizeof(float)),"card FC");
            call(api.receipt(card,&state.latest),"FC receipt");
            check(state.latest.output_ready && state.latest.operation==K2RT_CARD_RUN,"no complete FC");
            for(auto v:y)
                check(std::isfinite(v) && std::abs(v)<=float(k*127*state.load.max_abs_w) && std::trunc(v)==v,
                      "FC result outside exact integer domain");
            std::transform(y.begin(),y.end(),output,[](float v){return int32_t(v);});
        });
        caller=state.latest;
    }
};
class Service {
    uint32_t ordinal,m,n,k;
    std::unique_ptr<Owner> owners[2];
    std::vector<int8_t> w;
    uint64_t budget=0;
    uint32_t guard=0,pin=K2RT_CARD_ANY_PD;
    k2rt_replicas::Queue queue;
    bool replicate() {
        auto candidate=std::make_unique<Owner>(ordinal,m,n,k,pin);
        bool accepted=candidate->initialize(w,budget,guard);
        std::vector<int8_t>().swap(w);
        if(accepted) owners[1]=std::move(candidate);
        return accepted;
    }
public:
    Service(uint32_t ordinal,uint32_t m,uint32_t n,uint32_t k):ordinal(ordinal),m(m),n(n),k(k) {}
    k2rt_replicas::Growth progress() {return queue.progress();}
    ~Service() {
        auto state=queue.join();
        if(state.status==3) std::fprintf(stderr,"K2RT background replica failed\n");
        std::lock_guard<std::mutex> hold(diagnostics);
        completed=state;
    }
    void initialize(const int8_t *matrix) {
        auto concurrency=setting("K2RT_ORT_CONCURRENCY"),g=setting("K2RT_ORT_GUARD");
        check(concurrency<=2,"K2RT_ORT_CONCURRENCY");
        check(g<=1,"K2RT_ORT_GUARD");
        guard=uint32_t(g);
        budget=setting("K2RT_ORT_FC_BYTES");
        // The OrtKernelInfo buffer is borrowed only during CreateKernelV2.
        // Keep an immutable transposed copy until the one lazy load completes.
        w.resize(size_t(n)*k);
        int bound=1;
        for(size_t j=0;j<n;j++) for(size_t t=0;t<k;t++) {
            auto v=matrix[t*n+j];
            bound=std::max(bound,std::abs(int(v)));
            w[j*k+t]=v;
        }
        check(bound<=127 && k*127*bound<=(1u<<24),"inexact or invalid weight");
        {
            std::lock_guard<std::mutex> hold(diagnostics);
            born[0]=born[1]=last[0]=last[1]={};
            completed={};
        }
        owners[0]=std::make_unique<Owner>(ordinal,m,n,k);
        check(owners[0]->initialize(w,budget,guard),"primary load");
        pin=owners[0]->additional();
        if(concurrency==1 || pin==K2RT_CARD_ANY_PD) std::vector<int8_t>().swap(w);
        else if(!concurrency) queue.enable_lazy();
        else if(replicate()) queue.enable_second();
    }
    void run(const int8_t *input,int32_t *output) {
        caller={};
        check(std::find(input,input+m*k,-128)==input+m*k,"activation -128 unsupported");
        queue.run([&](unsigned lane){owners[lane]->run(input,output);},[this]{return replicate();});
    }
};
}
extern "C" int k2rt_ort_card_lane(logical_ort::Snapshot *out,size_t size,unsigned lane) {
    using namespace logical_ort;
    std::lock_guard<std::mutex> lock(diagnostics);
    if(!out || lane>3 || size!=sizeof last[0]) return -1;
    const auto& snap=lane<2?last[lane]:born[lane-2];
    if(!snap.tid || !snap.load.operation) return -1;
    *out=snap;
    return 0;
}
extern "C" int k2rt_ort_card_snapshot(logical_ort::Snapshot *out,size_t size) {
    return k2rt_ort_card_lane(out,size,0);
}
extern "C" int k2rt_ort_card_growth(k2rt_replicas::Growth *out,size_t size) {
    using namespace logical_ort;
    std::lock_guard<std::mutex> lock(diagnostics);
    if(!out || size!=sizeof completed) return -1;
    *out=completed;
    return 0;
}
extern "C" int k2rt_ort_card_caller(k2rt_card_receipt_v1 *out,size_t size) {
    using namespace logical_ort;
    if(!out || size!=sizeof caller || !caller.output_ready) return -1;
    *out=caller;
    caller={};
    return 0;
}
