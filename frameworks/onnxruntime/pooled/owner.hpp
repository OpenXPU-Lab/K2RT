#pragma once
#include "k2rt_pool_compute.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <future>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>
#include <unistd.h>

namespace pooled {
using Telemetry=std::array<uint64_t,24>;
static Telemetry last;
static std::mutex diagnostic;
constexpr size_t guard=256;
constexpr uint64_t capacity=4u<<20;
using Lease=k2rt_pool_lease_v1;
using Bytes=std::vector<unsigned char>;
using Clock=std::chrono::steady_clock;

inline void check(bool ok,const char *msg) {
    if(!ok) throw std::runtime_error(msg);
}
inline void call(int status,const char *msg) {
    if(status) throw std::runtime_error(std::string(msg)+" status="+std::to_string(status));
}
template<class T> void get(T& table,decltype(k2rt_pool_compute_get_api) *fn) {
    uint32_t written=0;
    k2rt_request req{1,0,0,0,sizeof table};
    call(fn(&req,&table,&written),"K2RT API");
    check(written==sizeof table && table.major==1 && !table.minor && table.bytes==written,"API mismatch");
}

struct Block {
    Bytes bytes;
    uint64_t key;
    Lease lease{};
    explicit Block(size_t n,uint64_t key=0):bytes(n+2*guard,0xa5),key(key) {
        std::fill(bytes.begin()+guard,bytes.end()-guard,0);
    }
    unsigned char *data() {return bytes.data()+guard;}
    size_t size() const {return bytes.size()-2*guard;}
};

// All Rust and SDK operations, including cleanup, run on this object's worker.
// The submitting thread keeps X and the ORT output alive until future.get().
class Owner {
    uint32_t pd,m,n,k;
    Block x,w,y,mx{16,2},mw{16,3},my{16};
    k2rt_buffer_api_v1 b{};
    k2rt_pool_api_v1 p{};
    k2rt_pool_compute_api_v1 c{};
    k2rt_pool_stats_v1 stats{};
    k2rt_state_v1 state{};
    k2rt_context *ctx=nullptr;
    uint64_t calls=0,ns=0,guards=0;
    bool failed=false;
    std::mutex submit,lock;
    std::condition_variable ready;
    bool stopping=false;
    std::packaged_task<void()> job;
    std::thread thread;

    void loop() {
        for(;;) {
            std::unique_lock<std::mutex> guard_lock(lock);
            ready.wait(guard_lock,[this]{return stopping || job.valid();});
            if(stopping) break;
            auto work=std::move(job);
            guard_lock.unlock();
            work();
        }
        close();
    }
    template<class F> void invoke(F fn) {
        std::lock_guard<std::mutex> serial(submit);
        std::packaged_task<void()> task([this,fn] {
            check(!failed,"K2RT owner retired");
            try { fn(); publish(); }
            catch(...) {failed=true; throw;}
        });
        auto result=task.get_future();
        {
            std::lock_guard<std::mutex> guard_lock(lock);
            job=std::move(task);
        }
        ready.notify_one();
        result.get();
    }
    void publish() {
        if(ctx) {
            call(b.query(ctx,&state),"query");
            call(p.stats(ctx,&stats),"stats");
            check(state.pd==pd && state.stream && stats.generation==state.generation &&
                  stats.stream==state.stream && !state.channel && !state.failed &&
                  stats.backing_allocs==1 && !stats.failed && !stats.deferred_bytes,"invalid owner");
        }
        std::lock_guard<std::mutex> snapshot(diagnostic);
        last={pd,state.generation,state.stream,state.allocated_mask,state.serial,state.failed,
              state.consumed,state.channel,uint64_t(state.primary),uint64_t(state.release_error),
              stats.backing_allocs,stats.requests,stats.granted,stats.reused,stats.resident_hits,
              stats.h2d_bytes,stats.d2h_bytes,stats.pinned_bytes,stats.peak_bytes,calls,ns,
              uint64_t(gettid()),uint64_t(failed),guards};
    }
    void close() noexcept {
        if(!ctx) return;
        int drain=failed ? b.drain(ctx) : 0;
        int status=b.close(&ctx,&state);
        failed=failed || drain || status || ctx || !state.consumed || state.release_error ||
               state.failed || state.channel || state.allocated_mask;
        if(failed) std::fprintf(stderr,"K2RT pool error channel=%u sdk=%d drain=%d close=%d consumed=%u\n",
                                state.channel,state.primary,drain,status,state.consumed);
        if(!ctx) publish();
        else {
            std::lock_guard<std::mutex> snapshot(diagnostic);
            last[22]=1;
        }
    }
    void acquire(Block& r,bool initial=false) {
        call(p.acquire(ctx,r.bytes.size(),64,r.key,initial?r.bytes.data():nullptr,&r.lease),"acquire");
        if(!r.key) {
            k2rt_pool_ticket_v1 ticket{};
            call(p.submit(ctx,&r.lease,r.bytes.data(),r.bytes.size(),&ticket),"upload");
            call(p.wait(ctx,&ticket),"upload wait");
        }
    }
    void readback(Block& r) {
        Bytes read(r.bytes.size());
        call(p.download(ctx,&r.lease,0,read.data(),read.size()),"download");
        check(std::equal(read.begin(),read.begin()+guard,r.bytes.begin()) &&
              std::equal(read.end()-guard,read.end(),r.bytes.end()-guard),"guard corruption");
        guards+=2;
        if(&r==&y) std::memcpy(r.data(),read.data()+guard,r.size());
        else if(&r!=&my) check(read==r.bytes,"immutable operand changed");
        call(p.release(ctx,&r.lease),"release");
    }
public:
    Owner(uint32_t pd,uint32_t m,uint32_t n,uint32_t k):
        pd(pd),m(m),n(n),k(k),x(m*k),w(n*k,1),y(4*m*n),thread([this]{loop();}) {}
    Owner(const Owner&)=delete;
    ~Owner() {
        {
            std::lock_guard<std::mutex> guard_lock(lock);
            stopping=true;
        }
        ready.notify_one();
        thread.join();
    }
    void initialize(const int8_t *matrix) {
        invoke([&] {
            for(unsigned j=0;j<n;j++) for(unsigned t=0;t<k;t++) {
                const auto v=matrix[t*n+j]; // ONNX B[K,N] -> XDNN W[N,K]
                check(v!=-128,"weight -128 unsupported");
                w.data()[j*k+t]=static_cast<unsigned char>(v);
            }
            const float scale=127;
            for(auto *r:{&mx,&mw}) for(int j=0;j<4;j++) std::memcpy(r->data()+j*4,&scale,4);
            get(b,k2rt_buffer_get_api); get(p,k2rt_pool_get_api); get(c,k2rt_pool_compute_get_api);
            call(k2rt_pool_compute_open_kl1(pd,&ctx),"open");
            call(p.create(ctx,capacity),"arena");
            for(auto *r:{&w,&mx,&mw}) {acquire(*r,true);readback(*r);}
        });
    }
    void run(const int8_t *input,int32_t *output) {
        check(std::find(input,input+x.size(),-128)==input+x.size(),"activation -128 unsupported");
        invoke([&] {
            std::memcpy(x.data(),input,x.size());
            std::memset(y.data(),0,y.size());
            for(auto *r:{&x,&w,&y,&mx,&mw,&my}) acquire(*r);
            k2rt_pool_fc_i8_v1 d{m,n,k,guard,x.lease,w.lease,y.lease,mx.lease,mw.lease,my.lease};
            auto start=Clock::now();
            call(c.fc_i8(ctx,&d),"pooled FC");
            ns=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
            ++calls;
            for(auto *r:{&x,&w,&y,&mx,&mw,&my}) readback(*r);
            for(unsigned i=0;i<m*n;i++) {
                float v;
                std::memcpy(&v,y.data()+4*i,4);
                check(std::isfinite(v) && std::abs(v)<=float(k*127*127) && std::trunc(v)==v,
                      "FC result outside exact integer domain");
                output[i]=int32_t(v);
            }
        });
    }
};
} // namespace pooled

// Process-local diagnostics for a single instrumented session. No device handles.
extern "C" int k2rt_ort_pool_snapshot(uint64_t *out,size_t n) {
    std::lock_guard<std::mutex> lock(pooled::diagnostic);
    if(!out || n!=pooled::last.size() || !pooled::last[1]) return -1;
    std::copy(pooled::last.begin(),pooled::last.end(),out);
    return 0;
}
