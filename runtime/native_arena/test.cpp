#include "k2rt_native_arena.h"
#include <cassert>
#include <cstdio>
#include <thread>

struct Host {
    alignas(256) unsigned char memory[1024]{};
    unsigned allocations=0,frees=0,destroyed=0,waits=0;
    int fail=0;
};
int owner(void*,uint32_t p,uint64_t gen,uint64_t stream){return p==0 && gen==17 && stream==3 ? 0:-6;}
int alloc(void *p,uint32_t,uint64_t n,uint64_t *out){
    auto *h=static_cast<Host*>(p);++h->allocations;
    if(n>sizeof h->memory)return -1;
    *out=uintptr_t(h->memory);return 0;
}
int dispose(void *p,uint32_t,uint64_t){++static_cast<Host*>(p)->frees;return 0;}
int up(void*,uint64_t,const void*,uint64_t){return K2RT_UNSUPPORTED;}
int down(void*,uint64_t,void*,uint64_t){return K2RT_UNSUPPORTED;}
int sync(void*,uint32_t){return 0;}
int done(void *p){auto *h=static_cast<Host*>(p);++h->waits;return h->fail;}
int destroy(void *p){++static_cast<Host*>(p)->destroyed;return 0;}

int main(){
    k2rt_native_arena_api_v1 a{}; k2rt_request q{1,0,0,0,sizeof a};uint32_t n{};
    assert(!k2rt_native_arena_get_api(&q,&a,&n) && n==sizeof a);
    Host h{};k2rt_native_provider_v1 provider{{1,sizeof(k2rt_backend_v1),0,0,17,3,&h,
        owner,alloc,dispose,up,nullptr,nullptr,sync,down,destroy},done};
    k2rt_native_arena *pool=nullptr;
    assert(!a.open(&provider,1024,&pool) && pool);
    k2rt_native_range_v1 x{},y{},z{};
    assert(!a.take(pool,512,256,&x) && !a.take(pool,512,256,&y) && x.address!=y.address);
    auto stale=x;
    std::thread enemy([&]{assert(a.retire(pool,&x)==K2RT_OWNER);});enemy.join();
    assert(a.close(&pool)==K2RT_BUSY && pool && !h.frees);
    auto wrong=x;wrong.bytes--;assert(a.retire(pool,&wrong)==K2RT_INVALID);
    assert(!a.retire(pool,&x) && !x.address && !h.waits);
    assert(!a.take(pool,512,256,&z) && z.address==stale.address && z.id!=stale.id && h.waits==1);
    assert(a.retire(pool,&stale)==K2RT_INVALID);
    assert(!a.retire(pool,&y) && !a.retire(pool,&z));
    h.fail=-8;assert(a.fence(pool)==K2RT_BACKEND);
    k2rt_native_stats_v1 s{};assert(!a.stats(pool,&s));
    assert(s.peak_live==1024 && s.live==0 && s.retired==1024 && s.physical_allocs==1 && s.reused==1);
    assert(s.last_sdk==-8 && s.failed==K2RT_BACKEND && s.pressure_fences==1);
    assert(a.close(&pool)==K2RT_BACKEND && pool && !h.frees && !h.destroyed);
    h.fail=0;assert(a.close(&pool)==K2RT_BACKEND && !pool && h.frees==1 && h.destroyed==1);
    std::puts("PASS mixed lifetimes, pressure fence, stale/foreign ranges, failed wait and one final free");
}
