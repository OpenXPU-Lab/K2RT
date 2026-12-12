#define _POSIX_C_SOURCE 200809L
#include "k2rt_pool.h"
#include "kl1.h"
#include <inttypes.h>
#include <signal.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <xpu/runtime.h>

int rank_trace_open(void);
int rank_trace_close(void);
enum { CAP=4<<20, W=1<<20, X=1<<16, N=32 };
static unsigned char weight[W],scratch[X],back[W];
static uint64_t check_ns,checks;
static uint64_t now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC,&t)) _exit(3);
    return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;
}
extern __typeof__(xpu_current_device) __real_xpu_current_device;
int __wrap_xpu_current_device(int *pd) {
    uint64_t t=now();
    int rc=__real_xpu_current_device(pd);
    check_ns+=now()-t;
    checks++;
    return rc;
}
#define TRY(expr) do { if ((rc=(expr))) { line=__LINE__; goto done; } } while (0)
#define CHECK(expr) do { if (!(expr)) { rc=K2RT_INVALID; line=__LINE__; goto done; } } while (0)
#define MEASURE(expr) do { uint64_t d=check_ns,count=checks,t=now(); TRY(expr); \
    if (round) { api_ns+=now()-t; driver_ns+=check_ns-d; calls++; CHECK(checks==count+1); } } while (0)

int main(int argc,char **argv) {
    if (argc!=2 || (strcmp(argv[1],"0") && strcmp(argv[1],"1"))) return 2;
    if (signal(SIGPIPE,SIG_IGN)==SIG_ERR || rank_trace_open()) return 2;
    uint32_t pd=argv[1][0]-'0',written=0,calls=0;
    uint64_t key=101+pd,addr=0,first=0,last=0,api_ns=0,driver_ns=0,cold_ns=0,warm_ns=0;
    k2rt_context *c=NULL;
    k2rt_state_v1 state={0};
    k2rt_pool_stats_v1 cold={0},hot={0},end={0};
    k2rt_pool_lease_v1 w={0},x={0};
    k2rt_pool_ticket_v1 ticket={0};
    k2rt_buffer_api_v1 buf={0};
    k2rt_pool_api_v1 pool={0};
    k2rt_request r={1,0,0,0,sizeof buf};
    int rc=0,line=0,drain=0,close_rc=0;
    TRY(k2rt_buffer_get_api(&r,&buf,&written));
    CHECK(written==sizeof buf && buf.major==1 && !buf.minor);
    r.table_capacity=sizeof pool;
    TRY(k2rt_pool_get_api(&r,&pool,&written));
    CHECK(written==sizeof pool && pool.major==1 && !pool.minor);
    for(unsigned i=0;i<W;i++) weight[i]=(unsigned char)(i*31+(i>>8)+pd*113);
    TRY(k2rt_kl1_open_buffers_for_pd(pd,&c));
    TRY(buf.query(c,&state));
    CHECK(state.pd==pd && state.generation && state.stream);
    uint64_t t0=now();
    TRY(pool.create(c,CAP));
    for(unsigned round=0;round<=N;round++) {
        if (round==1) {
            CHECK(printf("{\"pci\":256,\"pd\":%u,\"pid\":%ld,\"owner\":%" PRIu64
                         ",\"generation\":%" PRIu64 ",\"stream\":%" PRIu64 ",\"capacity\":%" PRIu64
                         ",\"free_bytes\":%" PRIu64 ",\"largest_free\":%" PRIu64
                         ",\"pinned_bytes\":%" PRIu64 ",\"failed\":%u}\n",
                         cold.pd,(long)getpid(),cold.owner,cold.generation,cold.stream,cold.capacity,
                         cold.free_bytes,cold.largest_free,cold.pinned_bytes,cold.failed)>0 && !fflush(stdout));
            CHECK(fgetc(stdin)=='G' && fgetc(stdin)==EOF && !ferror(stdin));
            t0=now();
        }
        MEASURE(pool.acquire(c,W,64,key,round?NULL:weight,&w));
        CHECK(w.pd==pd && w.generation==state.generation && w.owner==(uintptr_t)c && w.id>last);
        if (!round || round==N) {
            TRY(pool.download(c,&w,0,back,W));
            CHECK(!memcmp(weight,back,W));
        }
        MEASURE(pool.acquire(c,X,256,0,NULL,&x));
        CHECK(x.id>w.id && x.owner==w.owner && x.generation==w.generation && x.pd==pd);
        last=x.id;
        TRY(pool.view(c,&x,0,X,&addr));
        if (!round) first=addr;
        CHECK(addr && !(addr%256) && addr==first);
        for(unsigned i=0;i<X;i++) scratch[i]=(unsigned char)(i*17+(i>>8)+round*53+pd*101);
        TRY(pool.submit(c,&x,scratch,X,&ticket));
        TRY(pool.wait(c,&ticket));
        TRY(pool.download(c,&x,0,back,X));
        CHECK(!memcmp(scratch,back,X));
        MEASURE(pool.release(c,&x));
        MEASURE(pool.release(c,&w));
        if (!round) {
            cold_ns=now()-t0;
            TRY(pool.stats(c,&cold));
            CHECK(cold.requests==2 && cold.granted==2 && !cold.reused && !cold.resident_hits &&
                  cold.h2d_bytes==W+X && cold.d2h_bytes==W+X);
        }
    }
    warm_ns=now()-t0;
    TRY(pool.stats(c,&hot));
    CHECK(hot.owner==(uintptr_t)c && hot.generation==state.generation && hot.stream==state.stream &&
          hot.pd==pd && !hot.failed && hot.requests==2*(N+1) && hot.granted==hot.requests &&
          hot.reused==2*N && hot.resident_hits==N && hot.backing_allocs==1 &&
          hot.capacity==CAP && hot.pinned_bytes==W && !hot.deferred_bytes &&
          hot.free_bytes==CAP-W && hot.largest_free==hot.free_bytes &&
          hot.peak_bytes==W+X && hot.h2d_bytes==W+(1+N)*X &&
          hot.d2h_bytes==hot.h2d_bytes+W && calls==4*N && api_ns>=driver_ns);
    TRY(pool.evict(c,key));
    TRY(pool.stats(c,&end));
    CHECK(end.free_bytes==CAP && end.largest_free==CAP && !end.pinned_bytes);
done:
    if (c) {
        if (rc) drain=buf.drain(c);
        close_rc=buf.close(&c,&state);
    }
    int trace=rank_trace_close();
    if (rc || drain || close_rc || c || !state.consumed || state.failed || state.allocated_mask ||
        state.release_error || trace) {
        fprintf(stderr,"POOL_ERROR pd=%u line=%d rc=%d sdk=%d op=%u channel=%u drain=%d close=%d "
                "consumed=%u release=%d mask=%u trace=%d\n",pd,line,rc,state.primary,state.operation,
                state.channel,drain,close_rc,state.consumed,state.release_error,state.release_mask,trace);
        return 1;
    }
#define F(name) ",\"" #name "\":%" PRIu64
    printf("{\"pd\":%u,\"pid\":%ld" F(owner) F(generation) F(stream) F(capacity)
           F(free_bytes) F(largest_free) F(pinned_bytes) F(peak_bytes) F(backing_allocs)
           F(cold_requests) F(cold_reused) F(warm_requests) F(warm_reused) F(resident_hits)
           F(h2d_bytes) F(d2h_bytes) F(cold_ns) F(warm_ns) F(api_ns) F(driver_ns)
           ",\"api_calls\":%u,\"consumed\":1,\"release\":0,\"verified_rounds\":%u}\n",
           pd,(long)getpid(),hot.owner,hot.generation,hot.stream,hot.capacity,hot.free_bytes,
           hot.largest_free,hot.pinned_bytes,hot.peak_bytes,hot.backing_allocs,
           cold.requests,cold.reused,hot.requests-cold.requests,hot.reused-cold.reused,
           hot.resident_hits,hot.h2d_bytes,hot.d2h_bytes,cold_ns,warm_ns,api_ns,driver_ns,calls,N+1);
    return fflush(stdout)!=0 || ferror(stdout);
}
