#include "k2rt_w8a16.h"
#include "k2rt_tensor_pool.h"
#include "host_corr.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fcntl.h>
#include <cstdlib>
#include <cstring>
#include <list>
#include <map>
#include <memory>
#include <thread>
#include <vector>
#include <unistd.h>
#include <sys/mman.h>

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
    uint64_t key=0, bytes=0;
};
struct Weight {
    int n=0,k=0;
    Storage data, factors, global_scale;
    std::vector<float> host_factors;
    float global=0;
    uint64_t factor_tile=0;
};
struct ScratchSet {
    std::array<uint64_t,3> bytes;
    std::array<k2rt_pool_lease_v1,3> leases{};
    uint64_t size() const {return bytes[0]+bytes[1]+bytes[2];}
};
struct Constants {
    Storage storage;
    uint64_t rows=0;
};
constexpr uint64_t tile=64;
constexpr uint64_t scratch_limit=24ull<<20;
constexpr size_t scratch_sets=8;
constexpr uint64_t scratch_stats_magic=0x4b32525457385331ull;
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
    std::map<int,Constants> constants;
    std::list<ScratchSet> scratch;
    uint64_t scratch_bytes=0, scratch_hits=0, scratch_misses=0, peak_scratch_bytes=0;
    uint64_t scale_bytes=0, peak_scale_bytes=0, scale_h2d_bytes=0;
    void *scratch_stats=nullptr;
    uint64_t key=0;
    k2rt_w8_stats_v1 stats{};
    bool failed=false;
    bool trace=false;
    bool host_corr=false;
    bool reuse_scratch=false;
    bool lazy_factors=false;
    ~k2rt_w8_session() {if(scratch_stats) munmap(scratch_stats,5*sizeof(uint64_t));}
    bool owns() const {return pid==getpid() && tid==std::this_thread::get_id();}
    void write_scratch_stats(bool closed=false) {
        if(!scratch_stats) return;
        const uint64_t fields[]{scratch_stats_magic,scratch_hits,scratch_misses,peak_scratch_bytes,closed};
        std::memcpy(scratch_stats,fields,sizeof fields);
    }
    void open_scratch_stats(const char *path) {
        const size_t bytes=5*sizeof(uint64_t);
        const int fd=open(path,O_RDWR|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC,0600);
        require(fd>=0);
        const int resize=ftruncate(fd,bytes);
        void *mapping=resize ? MAP_FAILED : mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
        const int dispose=close(fd);
        if(mapping!=MAP_FAILED) scratch_stats=mapping;
        require(scratch_stats && !dispose);
        write_scratch_stats();
    }
    void resident(Storage& s,const void *data,uint64_t bytes) {
        auto t=Clock::now();
        checked(pool.acquire(ctx,bytes,256,s.key=++key,data,&s.lease));
        s.bytes=bytes;
        stats.upload_ns+=elapsed(t);
        ++stats.upload_calls;
    }
    void remove(Storage& s) {
        checked(pool.release(ctx,&s.lease));
        checked(pool.evict(ctx,s.key));
    }
    void remove_scale(Storage& storage) {
        if(!storage.key) return;
        remove(storage);
        scale_bytes-=storage.bytes;
        storage={};
    }
    void resident_scale(Storage& storage,const std::vector<float>& values) {
        resident(storage,values.data(),values.size()*sizeof(float));
        scale_bytes+=storage.bytes;
        scale_h2d_bytes+=storage.bytes;
        peak_scale_bytes=std::max(peak_scale_bytes,scale_bytes);
    }
    void build_dense_factors(Weight& weight,uint64_t rows) {
        std::vector<float> values(1088+rows*weight.n+1024,1.f);
        std::fill_n(values.data(),4,weight.global);
        for(uint64_t row=0;row<rows;++row)
            std::copy_n(weight.host_factors.data(),weight.n,values.data()+1088+row*weight.n);
        remove_scale(weight.factors);
        resident_scale(weight.factors,values);
        weight.factor_tile=rows;
    }
    void forget_scratch() {
        auto &old=scratch.front();
        for(auto &lease:old.leases) checked(pool.release(ctx,&lease));
        scratch_bytes-=old.size();
        scratch.pop_front();
    }
    void clear_scratch() {
        while(!scratch.empty()) forget_scratch();
    }
    int acquire_scratch(ScratchSet &set) {
        for(size_t i=0;i<set.leases.size();++i) {
            const int rc=pool.acquire(ctx,set.bytes[i],256,0,nullptr,&set.leases[i]);
            if(rc) {
                while(i) checked(pool.release(ctx,&set.leases[--i]));
                return rc;
            }
        }
        return 0;
    }
    ScratchSet find_scratch(std::array<uint64_t,3> bytes,bool &retained) {
        ScratchSet set{bytes};
        retained=set.size()<=scratch_limit;
        if(retained) {
            const auto hit=std::find_if(scratch.begin(),scratch.end(),[&](const ScratchSet &s) {return s.bytes==bytes;});
            if(hit!=scratch.end()) {
                set=*hit;
                scratch.splice(scratch.end(),scratch,hit);
                ++scratch_hits;
                return set;
            }
            while(scratch.size()>=scratch_sets || scratch_bytes>scratch_limit-set.size()) forget_scratch();
        }
        int rc=acquire_scratch(set);
        if(rc==K2RT_NOMEM && !scratch.empty()) {
            clear_scratch();
            rc=acquire_scratch(set);
        }
        checked(rc);
        ++scratch_misses;
        if(retained) {
            scratch.push_back(set);
            scratch_bytes+=set.size();
            peak_scratch_bytes=std::max(peak_scratch_bytes,scratch_bytes);
        }
        return set;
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
        if(reuse_scratch) clear_scratch();
        uint64_t bytes=uint64_t(n)*k;
        Weight &obj=weights[id];
        obj.n=n; obj.k=k; obj.global=g;
        {
            std::vector<int8_t> padded(bytes+4096);
            std::memcpy(padded.data(),w,bytes);
            require(std::find(padded.begin(),padded.end(),int8_t(-128))==padded.end());
            resident(obj.data,padded.data(),padded.size());
        }
        if(host_corr) {
            obj.host_factors.resize(n);
            for(int j=0;j<n;++j) obj.host_factors[j]=mx[j]*inv;
            // The zero-tile Rust role accepts exactly the padded global-scale
            // lease. Gate/up and down still need their separate factor tiles.
            std::vector<float> global(1088+1024,1.f);
            std::fill_n(global.data(),4,g);
            resident_scale(obj.global_scale,global);
            if(!lazy_factors) build_dense_factors(obj,tile);
        } else {
            std::vector<float> factors(1088+tile*n+1024,1.f);
            std::fill_n(factors.data(),4,g);
            for(int j=0;j<n;++j) factors[1088+j]=mx[j]*inv;
            for(uint64_t i=1;i<tile;++i)
                std::copy_n(factors.data()+1088,n,factors.data()+1088+i*n);
            resident_scale(obj.factors,factors);
            obj.factor_tile=tile;
        }
        ++stats.uploads;
        stats.weight_bytes+=bytes;
    }
    void run(int first,int second,const void *x,void *y,int m,int n,int k) {
        const bool chain=second!=0;
        const bool correct_on_host=host_corr && !chain;
        require(first>0 && second>=0 && first!=second && x && y && m>0 &&
                m<=(chain ? 64 : 512) && dim(n,chain ? 65536 : 262144) && dim(k,65536));
        auto &a=weights.at(first);
        require(a.n==(chain ? 2*n : n) && a.k==k);
        k2rt_tensor_pool_op_v1 d{};
        d.op=chain ? K2RT_TENSOR_MLP_W8A16 : K2RT_TENSOR_FC_W8A16;
        d.shape[0]=m; d.shape[1]=n; d.shape[2]=k; d.shape[3]=correct_on_host ? 0 : tile;
        auto *l=d.leases;
        l[1]=a.data.lease;
        l[2]=correct_on_host ? a.global_scale.lease : a.factors.lease;
        uint64_t space=4352;
        if(chain) {
            auto &b=weights.at(second);
            require(b.n==k && b.k==n);
            auto &c=constants[n];
            uint64_t rows=tile;
            if(lazy_factors) {
                rows=std::max<uint64_t>({8,a.factor_tile,b.factor_tile,c.rows});
                while(rows<uint64_t(m)) rows*=2;
                if(a.factor_tile!=rows || b.factor_tile!=rows) {
                    if(reuse_scratch) clear_scratch();
                    if(a.factor_tile!=rows) build_dense_factors(a,rows);
                    if(b.factor_tile!=rows) build_dense_factors(b,rows);
                }
            }
            d.shape[3]=rows;
            l[2]=a.factors.lease;
            l[3]=b.data.lease;
            l[4]=b.factors.lease;
            if(c.rows!=rows) {
                if(reuse_scratch) clear_scratch();
                size_t count=pitch(4*rows*n)/4;
                std::vector<float> values(count*2,1.f);
                std::fill_n(values.data()+count,count,-1.f);
                if(c.storage.key) remove(c.storage);
                resident(c.storage,values.data(),values.size()*4);
                c.rows=rows;
            }
            l[5]=c.storage.lease;
            const uint64_t span=uint64_t(m)*std::max(2*n,k);
            space+=4*pitch(4*span)+2*pitch(2*span);
        } else if(!correct_on_host) space+=2*pitch(4*std::min<uint64_t>(m,tile)*n);
        const uint64_t in=2ull*m*k, out=2ull*m*(chain ? k : n);
        bool retained=false;
        if(reuse_scratch) {
            const auto buffers=find_scratch({in,space,out},retained);
            l[0]=buffers.leases[0];
            l[6]=buffers.leases[1];
            l[7]=buffers.leases[2];
        } else {
            checked(pool.acquire(ctx,in,256,0,nullptr,&l[0]));
            checked(pool.acquire(ctx,space,256,0,nullptr,&l[6]));
            checked(pool.acquire(ctx,out,256,0,nullptr,&l[7]));
        }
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
        if(correct_on_host) k2rt_w8_host_corr(y,a.host_factors.data(),m,n);
        if(!retained) for(int i:{7,6,0}) checked(pool.release(ctx,&l[i]));
        if(chain) ++stats.gated; else ++stats.linear;
        if(reuse_scratch) write_scratch_stats();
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
        const char *mode=std::getenv("K2RT_W8_HOST_CORR");
        s->host_corr=mode && !std::strcmp(mode,"1");
        const char *reuse=std::getenv("K2RT_W8_REUSE_SCRATCH");
        s->reuse_scratch=reuse && !std::strcmp(reuse,"1");
        const char *lazy=std::getenv("K2RT_W8_LAZY_FACTORS");
        s->lazy_factors=lazy && !std::strcmp(lazy,"1");
        require(!s->lazy_factors || s->host_corr);
        if(const char *metrics=std::getenv("K2RT_W8_SCRATCH_STATS"); s->reuse_scratch && metrics) {
            s->open_scratch_stats(metrics);
        }
        require(!s->host_corr || k2rt_w8_host_corr_available());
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
    if(s->host_corr) std::fprintf(stderr,"K2RT_W8 host_correction=avx_f16c\n");
    if(s->reuse_scratch) std::fprintf(stderr,"K2RT_W8 scratch_reuse=1\n");
    if(s->lazy_factors) std::fprintf(stderr,"K2RT_W8 lazy_factors=1\n");
    return 0;
}
extern "C" int k2rt_w8_weight_v1(k2rt_w8_session *s,int id,const int8_t *w,const float *mx,int n,int k) {
    return call(s,[&]{s->load(id,w,mx,n,k);});
}
extern "C" int k2rt_w8_evict_v1(k2rt_w8_session *s,int id) {
    return call(s,[&] {
        auto &w=s->weights.at(id);
        s->remove(w.data);
        s->remove_scale(w.factors);
        s->remove_scale(w.global_scale);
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
        if(!rc) s->write_scratch_stats(true);
        if(!rc && s->lazy_factors)
            std::fprintf(stderr,"K2RT_W8 scale_retired pid=%d h2d=%lu peak=%lu live_at_close=%lu\n",
                         int(s->pid),s->scale_h2d_bytes,s->peak_scale_bytes,s->scale_bytes);
        *handle=nullptr;
        delete s;
    }
    return rc;
}
