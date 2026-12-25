#include "k2rt_native_arena.h"
#include "k2rt_core.h"
#if defined(__ELF__) && defined(__GNUC__)
// Older libk2rt.so exposes the two original v1 getters without a directory.
// Both remain strong references, so the loader always pulls in the runtime.
#pragma weak k2rt_core_get_api
#endif
#include <algorithm>
#include <cstring>
#include <map>
#include <memory>
#include <new>
#include <thread>
#include <unistd.h>

struct Entry {
    k2rt_pool_lease_v1 lease{};
    uint64_t size=0;
    bool retired=false;
};

struct k2rt_native_arena {
    k2rt_buffer_api_v1 buffers{};
    k2rt_pool_api_v1 pool{};
    k2rt_context *ctx=nullptr;
    pid_t pid=getpid();
    std::thread::id thread=std::this_thread::get_id();
    k2rt_native_provider_v1 provider{};
    k2rt_native_stats_v1 state{};
    std::map<uint64_t,Entry> entries;
};

namespace {
using Arena=k2rt_native_arena;
bool owner(Arena *a) {return a && getpid()==a->pid && a->thread==std::this_thread::get_id();}

int bind_memory(Arena &a) {
    uint32_t n=0;
    k2rt_core_api_v1 core{};
    k2rt_request req{1,0,0,0,sizeof core};
#if defined(__ELF__) && defined(__GNUC__)
    if(!k2rt_core_get_api) {
        req.table_capacity=sizeof a.buffers;
        if(k2rt_buffer_get_api(&req,&a.buffers,&n) || n!=req.table_capacity)return K2RT_VERSION;
        req.table_capacity=sizeof a.pool;
        if(k2rt_pool_get_api(&req,&a.pool,&n) || n!=req.table_capacity)return K2RT_VERSION;
        return K2RT_OK;
    }
#endif
    // A failed lookup must never mix providers or fall through to legacy.
    constexpr uint64_t memory=K2RT_CORE_BUFFER|K2RT_CORE_POOL;
    if(k2rt_core_get_api(&req,&core,&n) || n!=sizeof core || core.bytes!=n ||
       core.major!=1 || core.minor || core.reserved || !core.query ||
       (core.capabilities&memory)!=memory)return K2RT_VERSION;
    req.table_capacity=sizeof a.buffers;
    if(core.query(K2RT_CORE_BUFFER,&req,&a.buffers,&n) || n!=req.table_capacity)return K2RT_VERSION;
    req.table_capacity=sizeof a.pool;
    if(core.query(K2RT_CORE_POOL,&req,&a.pool,&n) || n!=req.table_capacity)return K2RT_VERSION;
    return K2RT_OK;
}

int open_arena(const k2rt_native_provider_v1 *p,uint64_t capacity,Arena **out) {
    if(!out || *out || !p || !p->complete_external || !capacity || (capacity & 255))return K2RT_INVALID;
    std::unique_ptr<Arena> a(new(std::nothrow) Arena);
    if(!a)return K2RT_NOMEM;
    if(bind_memory(*a)!=K2RT_OK)return K2RT_VERSION;
    a->provider=*p;
    int rc=a->buffers.open(&p->backend,&a->ctx);
    if(rc)return rc;
    // From this point Rust owns the provider. Publish a closable handle if
    // creating the backing fails, so callers can always account for it.
    rc=a->pool.create(a->ctx,capacity);
    a->state.capacity=capacity;
    a->state.failed=rc;
    *out=a.release();
    return rc;
}

int fence(Arena *a) {
    if(!owner(a))return K2RT_OWNER;
    const auto &p=a->provider;
    int rc=p.backend.check(p.backend.user,p.backend.pd,p.backend.generation,p.backend.stream);
    if(!rc)rc=p.complete_external(p.backend.user);
    if(rc){a->state.last_sdk=rc; a->state.failed=K2RT_BACKEND;return K2RT_BACKEND;}
    ++a->state.fences;
    for(auto it=a->entries.begin();it!=a->entries.end();){
        Entry &e=it->second;
        if(!e.retired){++it;continue;}
        rc=a->pool.release(a->ctx,&e.lease);
        if(rc){a->state.failed=rc;return rc;}
        a->state.retired-=e.size;
        it=a->entries.erase(it);
    }
    return K2RT_OK;
}

int take(Arena *a,uint64_t length,uint64_t alignment,k2rt_native_range_v1 *out) {
    if(!owner(a))return K2RT_OWNER;
    if(!out || !length)return K2RT_INVALID;
    if(a->state.failed)return a->state.failed;
    Entry e{};
    e.size=length;
    auto acquire=[&]{return a->pool.acquire(a->ctx,length,alignment,0,nullptr,&e.lease);};
    int rc=acquire();
    if(rc==K2RT_NOMEM && a->state.retired){
        ++a->state.pressure_fences;
        rc=fence(a);
        if(!rc)rc=acquire();
    }
    if(rc)return rc;
    uint64_t ptr=0;
    rc=a->pool.view(a->ctx,&e.lease,0,length,&ptr);
    if(!rc){
        try {if(!a->entries.emplace(ptr,e).second)rc=K2RT_OWNER;}
        catch(const std::bad_alloc&){rc=K2RT_NOMEM;}
    }
    if(rc){
        if(a->pool.release(a->ctx,&e.lease))a->state.failed=K2RT_RELEASE;
        return a->state.failed ? a->state.failed : rc;
    }
    a->state.live+=length;
    a->state.peak_live=std::max(a->state.peak_live,a->state.live);
    *out={ptr,length,e.lease.owner,e.lease.id};
    return K2RT_OK;
}

int retire(Arena *a,k2rt_native_range_v1 *range) {
    if(!owner(a))return K2RT_OWNER;
    if(!range)return K2RT_INVALID;
    auto it=a->entries.find(range->address);
    if(it==a->entries.end() || it->second.retired || it->second.size!=range->bytes ||
       it->second.lease.owner!=range->owner || it->second.lease.id!=range->id)return K2RT_INVALID;
    it->second.retired=true;
    a->state.live-=range->bytes;
    a->state.retired+=range->bytes;
    *range={};
    return K2RT_OK;
}

int stats(Arena *a,k2rt_native_stats_v1 *out) {
    if(!owner(a))return K2RT_OWNER;
    if(!out)return K2RT_INVALID;
    k2rt_pool_stats_v1 actual{};
    int rc=a->pool.stats(a->ctx,&actual);
    if(rc)return rc;
    *out=a->state;
    out->granted=actual.granted;
    out->reused=actual.reused;
    out->physical_allocs=actual.backing_allocs;
    out->largest_free=actual.largest_free;
    return K2RT_OK;
}

int close_arena(Arena **slot) {
    if(!slot || !*slot)return K2RT_INVALID;
    auto *a=*slot;
    if(!owner(a))return K2RT_OWNER;
    if(a->state.live)return K2RT_BUSY;
    int rc=fence(a);
    if(rc)return rc;
    k2rt_state_v1 state{};
    int primary=a->state.failed;
    rc=a->buffers.close(&a->ctx,&state);
    if(!a->ctx){delete a;*slot=nullptr;}
    return rc?rc:primary;
}
}

extern "C" k2rt_status k2rt_native_arena_get_api(const k2rt_request *r,void *out,uint32_t *written) {
    if(!written)return K2RT_INVALID;
    *written=0;
    if(!r || !out || r->reserved || r->minor_min>r->minor_max)return K2RT_INVALID;
    if(r->major!=1 || r->minor_min || r->table_capacity<sizeof(k2rt_native_arena_api_v1))return K2RT_VERSION;
    const k2rt_native_arena_api_v1 api{1,0,sizeof(api),0,open_arena,take,retire,fence,stats,close_arena};
    std::memcpy(out,&api,sizeof api);
    *written=sizeof api;
    return K2RT_OK;
}
