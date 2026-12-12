// Freestanding host harness built with the generated query_tile.xpu.
#define K2RT_HOST_TRANSPORT
#define __global__
#define __device__
#define _global_ptr_
#define __local__
using size_t=decltype(sizeof(1));
static unsigned cluster,core;
static unsigned cluster_id() { return cluster; }
static unsigned core_id() { return core; }
static unsigned core_num() { return 16; }
static unsigned request_begin,request_end,arena_begin,arena_end,out_begin,out_end,table_end;
static unsigned counters[5];
static unsigned short published[128*24*1024/64];

static void copy(const void *src,void *dst,size_t n,bool store) {
    const unsigned s=reinterpret_cast<unsigned>(src),d=reinterpret_cast<unsigned>(dst);
    if((s|d|n)&63) __builtin_trap();
    if(store) {
        if(d<out_begin || d>out_end || n>out_end-d) __builtin_trap();
        for(unsigned offset=d-out_begin;offset<d-out_begin+n;offset+=64)
            ++published[offset/64];
        counters[4]+=n;
    } else if(s>=request_begin && s<=request_end && n<=request_end-s) {
        counters[0]+=n;
    } else if(s>=arena_begin && s<=arena_end && n<=arena_end-s) {
        if(s<table_end && n>table_end-s) __builtin_trap();
        counters[s<table_end?1:2]+=n;
    } else if(s>=out_begin && s<=out_end && n<=out_end-s) {
        for(unsigned offset=s-out_begin;offset<s-out_begin+n;offset+=64)
            if(!published[offset/64]) __builtin_trap();
        counters[3]+=n;
    } else __builtin_trap();
    auto input=static_cast<const unsigned *>(src);
    auto output=static_cast<unsigned *>(dst);
    for(unsigned i=0;i<n/4;++i) output[i]=input[i];
}
#define GM2LM(a,b,n) copy(a,b,n,false)
#define LM2GM(a,b,n) copy(a,b,n,true)
#include "query_tile.xpu"

extern "C" void run(const unsigned *req,unsigned req_bytes,const unsigned *arena,unsigned arena_bytes,
                    float *out,unsigned out_bytes,unsigned table_bytes) {
    if(out_bytes>sizeof(published)/sizeof(published[0])*64) __builtin_trap();
    request_begin=reinterpret_cast<unsigned>(req);
    request_end=request_begin+req_bytes;
    arena_begin=reinterpret_cast<unsigned>(arena);
    arena_end=arena_begin+arena_bytes;
    out_begin=reinterpret_cast<unsigned>(out);
    out_end=out_begin+out_bytes;
    table_end=arena_begin+table_bytes;
    for(unsigned &n:counters) n=0;
    for(unsigned i=0;i<out_bytes/64;++i) published[i]=0;
    for(cluster=0;cluster<4;++cluster) for(core=0;core<16;++core)
        k2rt_paged_q8_query_tile(req,arena,out);
    const unsigned lines=req[2]*req[3]*32;
    for(unsigned t=0;t<req[1];++t) {
        const unsigned pages=(req[0]+t)/req[4]+1;
        for(unsigned i=t*lines;i<(t+1)*lines;++i)
            if(published[i]!=pages) __builtin_trap();
    }
}
extern "C" unsigned count(unsigned i) {
    if(i>=5) __builtin_trap();
    return counters[i];
}
