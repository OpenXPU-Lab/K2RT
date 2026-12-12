#pragma once
#include "k2rt_native_arena.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>

// Replaces the scratch allocator of the imported U-Net and VAE. All kernel
// launches, weights, precision, timestep and image code remain in the client.
struct Arena {
    k2rt_native_arena *pool=nullptr;
    k2rt_native_arena_api_v1 api{};
    std::map<void*,k2rt_native_range_v1> live;
    size_t in_use=0,peak_live=0,peak_reserved=0,allocated=0;
#ifdef K2RT_SD_SCRATCH_BYTES
    static constexpr uint64_t capacity=K2RT_SD_SCRATCH_BYTES;
#else
    static constexpr uint64_t capacity=512ull*1024*1024;
#endif

    static void checked(int rc,const char *where) {
        if(rc)throw std::runtime_error(std::string("K2RT scratch ")+where+" rc="+std::to_string(rc));
    }
    void *take(size_t n) {
        if(!pool){
            k2rt_request r{1,0,0,0,sizeof api};uint32_t written=0;
            checked(k2rt_native_arena_get_api(&r,&api,&written),"table");
            if(written!=sizeof api)throw std::runtime_error("K2RT scratch ABI size");
            checked(k2rt_native_arena_open_kl1(capacity,&pool),"open");
            peak_reserved=allocated=capacity;
        }
        k2rt_native_range_v1 range{};
        checked(api.take(pool,n,256,&range),"take");
        void *p=reinterpret_cast<void*>(range.address);
        try{
            if(!live.emplace(p,range).second)throw std::runtime_error("K2RT scratch duplicate address");
        }catch(...){
            api.retire(pool,&range);
            throw;
        }
        in_use+=n;
        peak_live=std::max(peak_live,in_use);
        return p;
    }
    void put(void *ptr,size_t n) noexcept {
        auto it=live.find(ptr);
        if(it==live.end() || it->second.bytes!=n || api.retire(pool,&it->second)){
            std::fprintf(stderr,"K2RT invalid scratch retirement\n"); std::abort();
        }
        live.erase(it);in_use-=n;
    }
    void clear() {
        if(!pool)return;
        if(!live.empty() || in_use)throw std::runtime_error("K2RT scratch still in use");
        checked(api.fence(pool),"external completion");
        k2rt_native_stats_v1 s{};
        checked(api.stats(pool,&s),"stats");
        std::printf("k2rt_scratch capacity=%llu peak_live=%llu granted=%llu reused=%llu backing=%llu fences=%llu pressure=%llu live=%llu retired=%llu\n",
            (unsigned long long)s.capacity,(unsigned long long)s.peak_live,(unsigned long long)s.granted,
            (unsigned long long)s.reused,(unsigned long long)s.physical_allocs,(unsigned long long)s.fences,
            (unsigned long long)s.pressure_fences,(unsigned long long)s.live,(unsigned long long)s.retired);
        checked(api.close(&pool),"close");
        allocated=0;
    }
};
static Arena scratch;
