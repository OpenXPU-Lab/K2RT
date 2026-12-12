#define _POSIX_C_SOURCE 200809L
#include "k2rt_pool.h"
#include <assert.h>
#include <inttypes.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

typedef struct { uint32_t pd, alloc, free, wait, fault; unsigned char mem[4096]; } fake;
static int check(void *u,uint32_t pd,uint64_t gen,uint64_t stream) {
    return pd==((fake*)u)->pd && gen==9 && stream==7 ? 0 : 1;
}
static int alloc(void *u,uint32_t slot,uint64_t n,uint64_t *base) {
    fake *f=u;
    if (slot==1 && f->fault==5) { assert(n==64); *base=0x10000; return 0; }
    assert(!slot && !f->alloc++ && n==4096);
    *base=0x8040; /* same VA on both PDs, deliberately not 256 aligned */
    return 0;
}
static int release(void *u,uint32_t slot,uint64_t addr) {
    fake *f=u;
    if (slot==1 && f->fault==5) { assert(addr==0x10000); return 0; }
    assert(!slot && addr==0x8040 && !f->free++);
    return f->fault==3 ? 33 : 0;
}
static int upload(void *u,uint64_t addr,const void *p,uint64_t n) {
    fake *f=u;
    if (addr==0x10000 && f->fault==5) return 0;
    assert(addr>=0x8040 && n<=4096 && addr-0x8040<=4096-n);
    memcpy(f->mem+(addr-0x8040),p,n);
    return f->fault==1 ? 11 : 0;
}
static int wait_for(void *u,uint32_t ch) {
    fake *f=u;
    if (ch==K2RT_DOWNLOAD && f->fault==4) return 0;
    assert(ch==K2RT_UPLOAD);
    f->wait++;
    return f->fault==2 ? 22 : 0;
}
static int download(void *u,uint64_t addr,void *p,uint64_t n) {
    fake *f=u;
    if (f->fault==4) return 44;
    assert(addr>=0x8040 && n<=4096 && addr-0x8040<=4096-n);
    memcpy(p,f->mem+(addr-0x8040),n);
    return 0;
}
static int destroy(void *u) { assert(((fake*)u)->free==1); return 0; }
static k2rt_buffer_api_v1 b;
static k2rt_pool_api_v1 a;
static k2rt_context *start(fake *f) {
    k2rt_backend_v1 sdk={1,sizeof sdk,f->pd,0,9,7,f,check,alloc,release,upload,NULL,NULL,wait_for,download,destroy};
    k2rt_context *c=NULL;
    assert(!b.open(&sdk,&c));
    assert(a.create(c,4095)==K2RT_INVALID && !f->alloc);
    assert(!a.create(c,4096) && a.create(c,4096)==K2RT_ALREADY_OWNED);
    return c;
}
static uint64_t now(void) {
    struct timespec t;
    assert(!clock_gettime(CLOCK_MONOTONIC,&t));
    return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;
}
int main(void) {
    uint32_t written=42;
    k2rt_request r={1,0,0,0,sizeof b};
    assert(!k2rt_buffer_get_api(&r,&b,&written) && written==sizeof b);
    r.table_capacity=sizeof a-1;
    assert(k2rt_pool_get_api(&r,&a,&written)==K2RT_VERSION && written==0 && !a.major);
    r.table_capacity++;
    assert(!k2rt_pool_get_api(&r,&a,&written) && written==sizeof a && a.major==1 && !a.minor);
    fake f={0},g={.pd=1};
    k2rt_context *c=start(&f),*d=start(&g);
    k2rt_pool_lease_v1 x,y,w,z,old;
    k2rt_pool_ticket_v1 t,bad;
    k2rt_pool_stats_v1 s,before;
    k2rt_state_v1 state;
    unsigned char data[1024]={17},out[1024];
    uint64_t va=0,other=0;
    assert(a.acquire(c,0,64,0,NULL,&x)==K2RT_INVALID);
    assert(a.acquire(c,64,96,0,NULL,&x)==K2RT_INVALID);
    assert(a.acquire(c,UINT64_MAX,64,0,NULL,&x)==K2RT_INVALID);
    assert(!a.acquire(c,63,256,0,NULL,&x) && !a.acquire(d,63,256,0,NULL,&y));
    assert(!a.view(c,&x,0,63,&va) && !a.view(d,&y,0,63,&other) && va==other && va==0x8100);
    assert(a.view(c,&x,0,64,&va)==K2RT_INVALID && a.view(d,&x,0,1,&va)==K2RT_OWNER);
    old=x; old.generation++;
    assert(a.release(c,&old)==K2RT_OWNER && old.id);
    assert(!a.release(d,&y) && !b.close(&d,&state));
    assert(a.download(c,&x,0,out,1)==K2RT_INVALID);
    assert(!a.submit(c,&x,data,63,&t));
    old=x;
    assert(!a.release(c,&x) && !x.id && a.release(c,&old)==K2RT_INVALID);
    assert(!a.stats(c,&s) && s.deferred_bytes==64 && s.free_bytes==4032);
    assert(b.close(&c,&state)==K2RT_BUSY && c && !f.free);
    bad=t; bad.serial++;
    assert(a.wait(c,&bad)==K2RT_INVALID && !f.wait);
    assert(!a.wait(c,&t) && a.wait(c,&t)==K2RT_INVALID);
    assert(!a.stats(c,&s) && !s.deferred_bytes && s.largest_free==4096);
    assert(!a.acquire(c,1024,64,100,data,&w));
    assert(a.submit(c,&w,data,1024,&t)==K2RT_INVALID);
    assert(a.evict(c,100)==K2RT_BUSY && !a.release(c,&w));
    assert(a.acquire(c,1024,64,100,data,&w)==K2RT_INVALID);
    assert(a.acquire(c,64,64,100,NULL,&w)==K2RT_INVALID);
    assert(!a.acquire(c,1024,64,100,NULL,&w) && !a.download(c,&w,0,out,1024));
    assert(!memcmp(data,out,1024) && !a.release(c,&w));
    assert(!a.acquire(c,1024,64,0,NULL,&x) && !a.acquire(c,1024,64,0,NULL,&y));
    assert(!a.acquire(c,1024,64,0,NULL,&z));
    old=x;
    assert(!a.release(c,&x) && !a.release(c,&z));
    assert(!a.stats(c,&s) && s.free_bytes==2048 && s.largest_free==1024 && s.pinned_bytes==1024);
    assert(a.acquire(c,2048,64,0,NULL,&x)==K2RT_NOMEM);
    assert(!a.release(c,&y) && !a.evict(c,100));
    assert(!a.acquire(c,4096,64,0,NULL,&x) && x.id!=old.id && a.view(c,&old,0,1,&va)==K2RT_INVALID);
    assert(!a.release(c,&x) && !a.stats(c,&before));
    const unsigned n=1000000;
    uint64_t start_ns=now();
    for(unsigned i=0;i<n;i++) {
        assert(!a.acquire(c,1024,64,0,NULL,&x));
        assert(!a.release(c,&x));
    }
    uint64_t elapsed=now()-start_ns;
    assert(!a.stats(c,&s) && s.requests-before.requests==n && s.reused-before.reused==n);
    assert(s.largest_free==4096 && s.free_bytes==4096 && s.backing_allocs==1 && f.alloc==1 && !f.free);
    assert(!b.close(&c,&state) && state.consumed && f.free==1);
    printf("mock_pairs=%u elapsed_ns=%" PRIu64 " ns_per_acquire_release=%.2f\n",n,elapsed,(double)elapsed/n);
    for(unsigned fault=1;fault<=3;fault++) {
        fake h={.fault=fault};
        c=start(&h);
        assert(!a.acquire(c,1024,64,0,NULL,&x));
        if(fault==3) {
            assert(b.close(&c,&state)==K2RT_RELEASE && !c && state.release_error==33 && h.free==1);
            continue;
        }
        if(fault==1) assert(a.submit(c,&x,data,1024,&t)==K2RT_BACKEND);
        else assert(!a.submit(c,&x,data,1024,&t) && a.wait(c,&t)==K2RT_BACKEND);
        assert(!a.release(c,&x) && a.acquire(c,64,64,0,NULL,&y)==K2RT_FAILED);
        assert(b.close(&c,&state)==K2RT_BUSY && !h.free);
        h.fault=2;
        assert(b.drain(c)==K2RT_BACKEND && !a.stats(c,&s) && s.deferred_bytes==1024);
        h.fault=0;
        assert(!b.drain(c) && !a.stats(c,&s) && !s.deferred_bytes && s.free_bytes==4096);
        assert(!b.close(&c,&state) && state.failed && state.primary==(fault==1?11:22) && h.free==1);
    }
    fake mixed={.fault=5};
    c=start(&mixed);
    uint64_t plain=0;
    assert(!b.alloc(c,64,&plain));
    assert(!a.acquire(c,64,64,0,NULL,&x));
    assert(!a.submit(c,&x,data,64,&t));
    int interleaved=b.upload(c,plain,0,data,64);
    if (interleaved==K2RT_BUSY) assert(!a.wait(c,&t));
    assert(!b.close(&c,&state));
    fake failed_read={.fault=4};
    c=start(&failed_read);
    assert(!a.acquire(c,64,64,0,NULL,&x));
    assert(!a.submit(c,&x,data,64,&t) && !a.wait(c,&t));
    assert(a.download(c,&x,0,out,64)==K2RT_BACKEND);
    assert(!a.release(c,&x) && !a.stats(c,&s));
    fprintf(stderr,"interleaved=%d deferred_after_failed_read=%" PRIu64 "\n",interleaved,s.deferred_bytes);
    assert(interleaved==K2RT_BUSY && s.deferred_bytes==64 && s.free_bytes==4032);
    assert(!b.drain(c) && !a.stats(c,&s) && !s.deferred_bytes && s.free_bytes==4096);
    assert(!b.close(&c,&state));
    puts("pool C ABI PASS");
}
