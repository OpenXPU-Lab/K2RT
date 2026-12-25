/* Queue 1.0, two fixed audited kernels, one thread, resident graph operands.
 * No kernel generation, descriptor changes or stream synchronization in submit. */
#define _POSIX_C_SOURCE 200809L
#include "internal.h"
#include "k2rt_queue.h"
#include "probe.h"
#include "qimages.h"
#include "fixture.h"
#include <inttypes.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#if !defined(K2RT_CODE_AUDIT) || K2RT_FIXED_PD!=1 || defined(K2RT_ROWS16)
#error "fixed PD1 native profile required"
#endif
_Static_assert(sizeof(q1_image)==500 && sizeof(q2_image)==340,"unapproved images");
enum { G=64, MAX=4160+2*G, STEPS=128, CAL=256 };
static kl1_graph g;
static submit_row rows[STEPS];
static uint8_t output[STEPS][192];
static uint64_t calibration[CAL];
static const unsigned sizes[]={64,4160,64,2048,128};
static uint8_t host[5][MAX];

static int audit(unsigned round, int compute) {
    uint8_t actual[MAX];
    for (unsigned i=0;i<5;++i) {
        unsigned n=sizes[i];
        int rc=g.api.download(g.owner,i,0,actual,n+2*G);
        if (rc) return rc;
        if (memcmp(actual,host[i],G) || memcmp(actual+G+n,host[i]+G+n,G)) return K2RT_FAILED;
        if (compute && (i==2 || i==4)) {
            if (memcmp(actual+G,i==2?tmp_expected:y_expected,n)) return K2RT_FAILED;
            memcpy(output[round]+(i==2?0:64),actual+G,n);
        } else if (memcmp(actual+G,host[i]+G,n)) return K2RT_FAILED;
    }
    return 0;
}

#define U "%" PRIu64
static int publish(unsigned n, const k2rt_state_v1 *s, const kl1_counters *t) {
    FILE *f=fopen("outputs.bin","wbx");
    if (!f) return 2;
    int ok=fwrite(output,sizeof(output[0]),n,f)==n;
    if (fclose(f) || !ok) return 2;
    f=fopen("receipt.json","wx");
    if (!f) return 2;
    fprintf(f,"{\"clock\":\"CLOCK_MONOTONIC\",\"pid\":%ld,\"pd\":%u,\"generation\":" U
            ",\"stream\":" U ",\"serial\":" U ",\"consumed\":%u,\"failed\":%u,\"channel\":%u,"
            "\"release_mask\":%u,\"allocated_mask\":%u,\"uploaded_mask\":%u,\"primary\":%d,"
            "\"allocations\":%u,\"frees\":%u,\"launches\":%u,\"waits\":%u,\"upload_waits\":%u,"
            "\"h2d_bytes\":" U ",\"d2h_bytes\":" U ",\"guards\":%u,\"calibration\":[",
            (long)getpid(),s->pd,s->generation,s->stream,s->serial,s->consumed,s->failed,s->channel,
            s->release_mask,s->allocated_mask,s->uploaded_mask,s->primary,t->allocations,t->frees,
            t->launches,t->stream_waits,t->upload_waits,t->h2d_bytes,t->d2h_bytes,10*(n?n:1));
    for (unsigned i=0;i<CAL;i++) fprintf(f,"%s" U,i?",":"",calibration[i]);
    fputs("],\"rows\":[",f);
    for (unsigned i=0;i<n;++i) {
        const submit_row *r=&rows[i];
        fprintf(f,"%s{\"index\":%u,\"serial\":" U ",\"through\":%u,\"start\":" U
                ",\"end\":" U ",\"waited\":" U ",\"done\":" U ",\"setup_launch\":" U
                ",\"sdk_wait\":" U ",\"sdk\":[",i?",":"",i,r->serial,r->through,r->start,
                r->end,r->waited,r->done,r->setup_launch,r->sdk_wait);
        for (unsigned j=0;j<r->count;++j) {
            const sdk_span *x=&r->sdk[j];
            fprintf(f,"%s[%u," U "," U "]",j?",":"",x->kind,x->begin,x->end);
        }
        fputs("]}",f);
    }
    fputs("]}\n",f);
    ok=!ferror(f);
    if (fclose(f) || !ok) return 2;
    printf("PASS submit pd=1 graphs=%u launches=%u waits=%u allocations=7 frees=7\n",n,2*n,n);
    return fflush(stdout)?2:0;
}

#define TRY(call) do { if ((rc=(call))!=0) { line=__LINE__; goto done; } } while (0)
#define CHECK(test) do { if (!(test)) { rc=K2RT_FAILED; line=__LINE__; goto done; } } while (0)
int main(int argc,char **argv) {
    if (argc!=2) return 2;
    unsigned n;
    if (!strcmp(argv[1],"audit")) n=0;
    else if (!strcmp(argv[1],"single")) n=1;
    else if (!strcmp(argv[1],"full")) n=STEPS;
    else return 2;
    for (unsigned i=0;i<CAL;++i) {
        uint64_t a=kl1_now();
        calibration[i]=kl1_now()-a;
    }
    const uint64_t extents[2]={512,384};
    uint8_t code[2][512]={{0}},actual[512];
    memcpy(code[0],q1_image,sizeof(q1_image));
    memcpy(code[1],q2_image,sizeof(q2_image));
    for (unsigned i=0;i<5;i++) memset(host[i],0xa1+i,MAX);
    memcpy(host[0]+G,x_bin,64);
    memcpy(host[1]+G,w1_bin,4096);
    memcpy(host[1]+G+4096,shifts_bin,64);
    memcpy(host[3]+G,w2_bin,2048);
    k2rt_queue_api_v1 queue={0};
    k2rt_request req={1,0,0,0,sizeof(queue)};
    k2rt_backend_v1 b={0};
    k2rt_state_v1 state={0};
    kl1_counters totals={0};
    uint32_t written=0;
    unsigned completed=0;
    int rc=0,line=0,close_rc=0;
    TRY(k2rt_queue_get_api(&req,&queue,&written));
    CHECK(written==sizeof(queue) && queue.bytes==written && queue.major==1 && !queue.minor);
    req.table_capacity=sizeof(g.api);
    TRY(k2rt_q_get_api(&req,&g.api,&written));
    CHECK(written==sizeof(g.api) && g.api.bytes==written && g.api.major==1 && !g.api.minor);
    TRY(kl1_open_xre(&b));
    rc=g.api.open(&b,&g.owner);
    if (rc) {
        if (rc!=K2RT_ALREADY_OWNED) close_rc=b.destroy(b.user);
        line=__LINE__;
        goto done;
    }
    CHECK(b.pd==1);
    for (unsigned i=0;i<2;i++) {
        TRY(g.api.alloc(g.owner,5+i,extents[i],&g.code[i]));
        TRY(g.api.upload(g.owner,5+i,code[i],extents[i]));
    }
    for (unsigned i=0;i<5;i++) TRY(g.api.alloc(g.owner,i,sizes[i],&g.data[i]));
    for (unsigned i=0;i<5;i++) TRY(g.api.upload(g.owner,i,host[i],sizes[i]+2*G));
    TRY(g.api.wait(g.owner));
    for (unsigned i=0;i<2;i++) {
        TRY(g.api.download(g.owner,5+i,0,actual,extents[i]));
        CHECK(!memcmp(actual,code[i],extents[i]));
        fprintf(stderr,"KL1 code stage=%u address=0x%"PRIx64" payload=%u extent=" U
                       " readback=pass\n",i,g.code[i],i?340u:500u,extents[i]);
    }
    rc=kl1_bind(&b,g.code,extents);
    if (rc) { g.api.fail(g.owner,rc); line=__LINE__; goto done; }
    k2rt_queue_command_v1 cmd={.owner=g.owner,.kind=K2RT_QUEUE_GRAPH};
    memcpy(cmd.operands,g.data,sizeof(g.data));
    if (!n) TRY(audit(0,0));
    for (unsigned i=0;i<n;++i) {
        submit_row *r=&rows[i];
        k2rt_queue_ticket_v1 ticket={0};
        int traced=n==1 || i%4==1 || i%4==2;
        kl1_counters before=kl1_counts(&b);
        capture=traced?r:NULL;
        r->start=kl1_now();
        rc=queue.submit(g.owner,&cmd,1,&ticket);
        r->end=kl1_now();
        capture=NULL;
        if (rc) {line=__LINE__;goto done;}
        rc=queue.wait(g.owner,&ticket);
        r->waited=kl1_now();
        if (rc) {line=__LINE__;goto done;}
        kl1_counters after=kl1_counts(&b);
        CHECK(after.launches==before.launches+2 && after.stream_waits==before.stream_waits+1 &&
              ticket.pd==1 && ticket.through==2 && ticket.stream==b.stream &&
              ticket.generation==b.generation && ticket.owner_token==(uintptr_t)g.owner &&
              ticket.serial==4+6*i && r->count==(traced?12u:0u));
        r->serial=ticket.serial;
        r->through=ticket.through;
        r->setup_launch=after.submit_ns-before.submit_ns;
        r->sdk_wait=after.wait_ns-before.wait_ns;
        TRY(audit(i,1));
        r->done=kl1_now();
        ++completed;
    }
done:
    if (g.owner) close_rc=kl1_close_owner(&g,&b,&state,&totals);
    if (rc || close_rc || !state.consumed || state.failed || state.channel || state.ambiguous ||
        state.release_error || state.drain_error || totals.allocations!=7 || totals.frees!=7 ||
        totals.upload_waits!=1 || totals.stream_waits!=n || totals.launches!=2*n || completed!=n) {
        fprintf(stderr,"FAIL submit line=%d completed=%u rc=%d sdk=%d op=%u accepted=%u ambiguous=%u "
                "channel=%u close=%d consumed=%u frees=%u release=%d\n",line,completed,rc,
                state.primary,state.operation,state.accepted,state.ambiguous,state.channel,
                close_rc,state.consumed,totals.frees,state.release_error);
        return 1;
    }
    return publish(n,&state,&totals);
}
