/* One long-lived KL1 owner. Only a slot number and host bytes cross the pipe. */
#define _POSIX_C_SOURCE 200809L
#include "kl1.h"
#include "k2rt_pool.h"
#include <inttypes.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

int rank_trace_open(void);
int rank_trace_close(void);
enum { BLOCK=256<<10, SLOTS=16, CAP=BLOCK*SLOTS };
static unsigned char data[BLOCK];
static int send_bytes(const void *p,size_t n) {
    return fwrite(p,1,n,stdout)==n && !fflush(stdout);
}
#define TRY(expr) do { if ((rc=(expr))) { line=__LINE__; goto done; } } while (0)
#define CHECK(expr) do { if (!(expr)) { rc=K2RT_INVALID; line=__LINE__; goto done; } } while (0)

int main(int argc,char **argv) {
    if (argc!=2 || (strcmp(argv[1],"0") && strcmp(argv[1],"1"))) return 2;
    if (signal(SIGPIPE,SIG_IGN)==SIG_ERR || rank_trace_open()) return 2;
    uint32_t pd=argv[1][0]-'0',written=0;
    k2rt_request req={1,0,0,0,sizeof(k2rt_buffer_api_v1)};
    k2rt_buffer_api_v1 buf={0};
    k2rt_pool_api_v1 pool={0};
    k2rt_pool_lease_v1 slots[SLOTS]={0};
    k2rt_context *ctx=NULL;
    k2rt_state_v1 state={0};
    k2rt_pool_stats_v1 s={0};
    int rc=0,line=0,drain=0,close_rc=0;
    unsigned reads=0,writes=0;
    TRY(k2rt_buffer_get_api(&req,&buf,&written));
    CHECK(written==sizeof buf && buf.major==1 && !buf.minor);
    req.table_capacity=sizeof pool;
    TRY(k2rt_pool_get_api(&req,&pool,&written));
    CHECK(written==sizeof pool && pool.major==1 && !pool.minor);
    TRY(k2rt_kl1_open_buffers_for_pd(pd,&ctx));
    TRY(buf.query(ctx,&state));
    CHECK(state.pd==pd && state.generation && state.stream);
    TRY(pool.create(ctx,CAP));
    for (unsigned i=0;i<SLOTS;i++) {
        TRY(pool.acquire(ctx,BLOCK,64,0,NULL,&slots[i]));
        CHECK(slots[i].pd==pd && slots[i].owner==(uintptr_t)ctx &&
              slots[i].generation==state.generation && slots[i].id &&
              (!i || slots[i-1].id<slots[i].id));
    }
    TRY(pool.stats(ctx,&s));
    CHECK(!s.failed && s.capacity==CAP && s.free_bytes==0 && s.backing_allocs==1);
    CHECK(printf("{\"pd\":%u,\"pid\":%ld,\"pci\":256,\"capacity\":%d,\"generation\":%" PRIu64
                 ",\"stream\":%" PRIu64 ",\"owner\":%" PRIu64 "}\n",
                 pd,(long)getpid(),CAP,s.generation,s.stream,s.owner)>0 && !fflush(stdout));
    for (;;) {
        unsigned char cmd[2];
        CHECK(fread(cmd,1,2,stdin)==2 && cmd[1]<SLOTS);
        k2rt_pool_lease_v1 *lease=&slots[cmd[1]];
        if (cmd[0]=='Q') {
            CHECK(!cmd[1] && fgetc(stdin)==EOF && !ferror(stdin));
            break;
        }
        CHECK(reads+writes<65536);
        if (cmd[0]=='W') {
            k2rt_pool_ticket_v1 ticket={0};
            CHECK(fread(data,1,BLOCK,stdin)==BLOCK);
            TRY(pool.submit(ctx,lease,data,BLOCK,&ticket));
            TRY(pool.wait(ctx,&ticket));
            ++writes;
            CHECK(send_bytes("K",1));
        } else {
            CHECK(cmd[0]=='R');
            TRY(pool.download(ctx,lease,0,data,BLOCK));
            ++reads;
            CHECK(send_bytes(data,BLOCK));
        }
    }
    for (unsigned i=0;i<SLOTS;i++) TRY(pool.release(ctx,&slots[i]));
    TRY(pool.stats(ctx,&s));
    CHECK(!s.failed && s.free_bytes==CAP && s.largest_free==CAP && !s.deferred_bytes &&
          !s.pinned_bytes && s.peak_bytes==CAP && s.granted==SLOTS && s.backing_allocs==1 &&
          s.h2d_bytes==(uint64_t)writes*BLOCK && s.d2h_bytes==(uint64_t)reads*BLOCK);
done:
    if (ctx) {
        if (rc) drain=buf.drain(ctx);
        close_rc=buf.close(&ctx,&state);
    }
    int trace=rank_trace_close();
    if (rc || drain || close_rc || ctx || !state.consumed || state.failed ||
        state.allocated_mask || state.release_error || trace) {
        fprintf(stderr,"TRANSFER_ERROR pd=%u line=%d rc=%d sdk=%d op=%u channel=%u drain=%d close=%d "
                "consumed=%u release=%d mask=%u trace=%d\n",pd,line,rc,state.primary,state.operation,
                state.channel,drain,close_rc,state.consumed,state.release_error,state.release_mask,trace);
        return 1;
    }
    printf("{\"pd\":%u,\"pid\":%ld,\"generation\":%" PRIu64 ",\"stream\":%" PRIu64
           ",\"owner\":%" PRIu64 ",\"h2d\":%" PRIu64 ",\"d2h\":%" PRIu64
           ",\"free_bytes\":%" PRIu64 ",\"consumed\":1,\"release\":0}\n",
           pd,(long)getpid(),s.generation,s.stream,s.owner,s.h2d_bytes,s.d2h_bytes,s.free_bytes);
    return fflush(stdout)!=0 || ferror(stdout);
}
