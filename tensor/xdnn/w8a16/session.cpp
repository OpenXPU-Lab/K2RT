#include "k2rt_w8a16.h"
#include "k2rt_tensor_pool.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <thread>
#include <vector>
#include <unistd.h>

namespace {
using Clock=std::chrono::steady_clock;
uint64_t elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
}
void checked(int rc) { if(rc) throw rc; }
void require(bool ok) { checked(ok ? 0 : K2RT_INVALID); }
template<class T,class F> void api(T& target,F get) {
    uint32_t bytes=0;
    k2rt_request r{1,0,0,0,sizeof(T)};
    checked(get(&r,&target,&bytes));
    require(bytes==sizeof(T) && target.major==1 && target.minor==0);
}
struct Storage {
    k2rt_pool_lease_v1 lease{};
    uint64_t key=0;
};
struct Weight {
    int n=0,k=0;
    Storage data, factors;
};
constexpr uint64_t tile=64;
uint64_t pitch(uint64_t bytes) {return ((bytes+255)&~uint64_t(255))+4096;}
bool dim(int v,int limit) {return v>0 && v<=limit && !(v%64);}
}

struct k2rt_w8_session {
    const pid_t pid=getpid();
    const std::thread::id tid=std::this_thread::get_id();
    k2rt_buffer_api_v1 buffer{};
    k2rt_pool_api_v1 pool{};
    k2rt_tensor_pool_api_v1 tensor{};
    k2rt_context *ctx=nullptr;
    std::map<int,Weight> weights;
    std::map<int,Storage> constants;
    uint64_t key=0;
    k2rt_w8_stats_v1 stats{};
    bool failed=false;
    bool trace=false;
    bool owns() const {return pid==getpid() && tid==std::this_thread::get_id();}
    void resident(Storage& s,const void *data,uint64_t bytes) {
        auto t=Clock::now();
        checked(pool.acquire(ctx,bytes,256,s.key=++key,data,&s.lease));
        stats.upload_ns+=elapsed(t);
        ++stats.upload_calls;
    }
    void remove(Storage& s) {
        checked(pool.release(ctx,&s.lease));
        checked(pool.evict(ctx,s.key));
    }
    void load(int id,const int8_t *w,const float *mx,int n,int k) {
        require(id>0 && w && mx && dim(n,262144) && dim(k,65536) &&
                uint64_t(n)*k<=INT32_MAX && !weights.count(id));
        float g=0.f;
        for(int i=0;i<n;++i) {
            require(std::isfinite(mx[i]) && mx[i]>=0);
            g=std::max(g,mx[i]);
        }
        if(g==0) g=1.f;
        const float inv=1.f/g;
        require(std::isfinite(inv));
        uint64_t bytes=uint64_t(n)*k;
        Weight &obj=weights[id];
        obj.n=n; obj.k=k;
        {
            std::vector<int8_t> padded(bytes+4096);
            std::memcpy(padded.data(),w,bytes);
            require(std::find(padded.begin(),padded.end(),int8_t(-128))==padded.end());
            resident(obj.data,padded.data(),padded.size());
        }
        // Dense prefix tile is reused for all M. No host factor reloads on
        // prefill/decode transitions or a smaller final chunk.
        std::vector<float> factors(1088+tile*n+1024,1.f);
        std::fill_n(factors.data(),4,g);
        for(int j=0;j<n;++j) factors[1088+j]=mx[j]*inv;
        for(uint64_t i=1;i<tile;++i)
            std::copy_n(factors.data()+1088,n,factors.data()+1088+i*n);
        resident(obj.factors,factors.data(),4*factors.size());
        ++stats.uploads;
        stats.weight_bytes+=bytes;
    }
    void run(int first,int second,const void *x,void *y,int m,int n,int k) {
        const bool chain=second!=0;
        require(first>0 && second>=0 && first!=second && x && y && m>0 &&
                m<=(chain ? 64 : 512) && dim(n,chain ? 65536 : 262144) && dim(k,65536));
        const auto &a=weights.at(first);
        require(a.n==(chain ? 2*n : n) && a.k==k);
        k2rt_tensor_pool_op_v1 d{};
        d.op=chain ? K2RT_TENSOR_MLP_W8A16 : K2RT_TENSOR_FC_W8A16;
        d.shape[0]=m; d.shape[1]=n; d.shape[2]=k; d.shape[3]=tile;
        auto *l=d.leases;
        l[1]=a.data.lease;
        l[2]=a.factors.lease;
        uint64_t space=4352;
        if(chain) {
            const auto &b=weights.at(second);
            require(b.n==k && b.k==n);
            l[3]=b.data.lease;
            l[4]=b.factors.lease;
            auto &c=constants[n];
            if(!c.key) {
                size_t count=pitch(4*tile*n)/4;
                std::vector<float> values(count*2,1.f);
                std::fill_n(values.data()+count,count,-1.f);
                resident(c,values.data(),values.size()*4);
            }
            l[5]=c.lease;
            const uint64_t span=uint64_t(m)*std::max(2*n,k);
            space+=4*pitch(4*span)+2*pitch(2*span);
        } else space+=2*pitch(4*std::min<uint64_t>(m,tile)*n);
        const uint64_t in=2ull*m*k, out=2ull*m*(chain ? k : n);
        checked(pool.acquire(ctx,in,256,0,nullptr,&l[0]));
        checked(pool.acquire(ctx,space,256,0,nullptr,&l[6]));
        checked(pool.acquire(ctx,out,256,0,nullptr,&l[7]));
        auto t=Clock::now();
        checked(tensor.upload(ctx,&l[0],0,x,in));
        stats.upload_ns+=elapsed(t);
        ++stats.upload_calls;
        k2rt_batch_metrics_v1 metric{};
        checked(tensor.run(ctx,&d,1,&metric));
        require(metric.launches==1 && metric.waits==1);
        stats.waits+=metric.waits;
        stats.submit_ns+=metric.submit_ns;
        stats.wait_ns+=metric.wait_ns;
        t=Clock::now();
        checked(pool.download(ctx,&l[7],0,y,out));
        stats.download_ns+=elapsed(t);
        ++stats.download_calls;
        for(int i:{7,6,0}) checked(pool.release(ctx,&l[i]));
        if(chain) ++stats.gated; else ++stats.linear;
        if(trace) {
            checked(pool.stats(ctx,&stats.pool));
            std::fprintf(stderr,"K2RT_W8 pid=%d pd=%u op=%u w=%d,%d mnk=%d,%d,%d "
                "uploads=%lu linear=%lu gated=%lu h2d=%lu d2h=%lu peak=%lu submit_ns=%lu wait_ns=%lu\n",
                int(pid),stats.pool.pd,d.op,first,second,m,n,k,stats.uploads,stats.linear,
                stats.gated,stats.pool.h2d_bytes,stats.pool.d2h_bytes,stats.pool.peak_bytes,
                metric.submit_ns,metric.wait_ns);
        }
    }
};
template<class F> static int call(k2rt_w8_session *s,F f) noexcept {
    if(!s || !s->owns()) return K2RT_OWNER;
    if(s->failed) return K2RT_FAILED;
    try { f(); return 0; }
    catch(int rc) { s->failed=true; return rc; }
    catch(const std::bad_alloc&) { s->failed=true; return K2RT_NOMEM; }
    catch(...) { s->failed=true; return K2RT_INVALID; }
}
extern "C" int k2rt_w8_open_v1(k2rt_w8_session **out,uint32_t ordinal,uint32_t pd,uint64_t bytes) {
    if(!out || ordinal || pd>1 || !bytes || bytes%256) return K2RT_INVALID;
    auto *s=new(std::nothrow) k2rt_w8_session;
    if(!s) return K2RT_NOMEM;
    int rc=call(s,[&] {
        api(s->pool,k2rt_pool_get_api);
        api(s->tensor,k2rt_tensor_pool_get_api);
        api(s->buffer,k2rt_buffer_get_api);
        checked(k2rt_pool_compute_open_kl1(pd,&s->ctx));
        checked(s->pool.create(s->ctx,bytes));
        const char *v=std::getenv("K2RT_W8_TRACE");
        s->trace=v && !std::strcmp(v,"1");
    });
    if(rc) {
        if(s->ctx) {
            int close=k2rt_w8_close_v1(&s);
            if(close) return close;
        } else delete s;
        return rc;
    }
    *out=s;
    return 0;
}
extern "C" int k2rt_w8_weight_v1(k2rt_w8_session *s,int id,const int8_t *w,const float *mx,int n,int k) {
    return call(s,[&]{s->load(id,w,mx,n,k);});
}
extern "C" int k2rt_w8_evict_v1(k2rt_w8_session *s,int id) {
    return call(s,[&] {
        auto &w=s->weights.at(id);
        s->remove(w.data);
        s->remove(w.factors);
        s->weights.erase(id);
    });
}
extern "C" int k2rt_w8_linear_v1(k2rt_w8_session *s,int id,const void *x,void *y,int m,int n,int k) {
    return call(s,[&]{s->run(id,0,x,y,m,n,k);});
}
extern "C" int k2rt_w8_gated_v1(k2rt_w8_session *s,int a,int b,const void *x,void *y,int m,int k,int n) {
    return call(s,[&]{require(b>0);s->run(a,b,x,y,m,n,k);});
}
extern "C" int k2rt_w8_stats_get_v1(k2rt_w8_session *s,k2rt_w8_stats_v1 *out) {
    if(!s || !out || !s->owns()) return K2RT_OWNER;
    int rc=s->pool.stats(s->ctx,&s->stats.pool);
    if(!rc) *out=s->stats;
    return rc;
}
extern "C" int k2rt_w8_close_v1(k2rt_w8_session **handle) {
    if(!handle || !*handle || !(*handle)->owns()) return K2RT_OWNER;
    auto *s=*handle;
    k2rt_state_v1 st{};
    int rc=s->buffer.query(s->ctx,&st);
    if(rc) return rc;
    if(st.channel && s->buffer.drain(s->ctx)) return K2RT_BUSY;
    rc=s->buffer.close(&s->ctx,&st);
    if(!s->ctx) {
        *handle=nullptr;
        delete s;
    }
    return rc;
}
