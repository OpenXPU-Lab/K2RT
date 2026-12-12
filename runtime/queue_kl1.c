/* Diagnostic caller. Link the host owner and the reviewed KL1 XRE backend.
 * No SDK calls, device allocation, address ownership or arithmetic here. */
#include "internal.h"
#include "k2rt_queue.h"
#include <stdio.h>
#include <string.h>

enum { G=64, MAX=4160+2*G };
static const size_t sizes[5]={64,4160,64,2048,128};
static kl1_graph g;

static int read_exact(const char *dir,const char *name,void *dst,size_t n) {
    char path[4096];
    int len=snprintf(path,sizeof(path),"%s/%s",dir,name);
    if (len<0 || (size_t)len>=sizeof(path)) return -1;
    FILE *fp=fopen(path,"rb");
    if (!fp) return -1;
    int ok=fread(dst,1,n,fp)==n && fgetc(fp)==EOF && !ferror(fp);
    return fclose(fp)==0 && ok ? 0 : -1;
}
static int write_new(const char *path,const void *src,size_t n) {
    FILE *fp=fopen(path,"wbx");
    if (!fp) return -1;
    int ok=fwrite(src,1,n,fp)==n;
    return fclose(fp)==0 && ok ? 0 : -1;
}
#define TRY(call) do { if ((rc=(call))!=0) { line=__LINE__; goto done; } } while (0)
#define CHECK(test) do { if (!(test)) { rc=K2RT_FAILED; line=__LINE__; goto done; } } while (0)

int main(int argc,char **argv) {
    int audit=argc>1 && !strcmp(argv[1],"--audit-only");
    if (argc!=4+audit) {
        fprintf(stderr,"usage: %s [--audit-only] FIXTURE_DIR NEW_TMP_BIN NEW_Y_BIN\n",argv[0]);
        return 2;
    }
    const char *dir=argv[1+audit];
    uint8_t host[5][MAX], actual[MAX], tmp[64], y[128], code[2][512]={{0}};
    const uint64_t extents[2]={512,384};
    for (unsigned i=0;i<5;i++) memset(host[i],0xa1+i,MAX);
    if (read_exact(dir,"x.bin",host[0]+G,64) || read_exact(dir,"w1.bin",host[1]+G,4096) ||
        read_exact(dir,"shifts.bin",host[1]+G+4096,64) || read_exact(dir,"w2.bin",host[3]+G,2048))
        return 2;
    for (unsigned i=0;i<64;i++) if (host[1][G+4096+i]<4 || host[1][G+4096+i]>12) return 2;
    k2rt_queue_api_v1 q={0};
    k2rt_request req={1,0,0,0,sizeof(q)};
    k2rt_backend_v1 b={0};
    k2rt_state_v1 state={0};
    kl1_counters totals={0};
    uint32_t written=0;
    int rc=0,line=0,close_rc=0,early=0,wrong=0,stale=0,guards=0;
    unsigned verified=0;
    TRY(k2rt_queue_get_api(&req,&q,&written));
    CHECK(written==sizeof(q) && q.bytes==sizeof(q) && q.major==1 && !q.minor);
    req.table_capacity=sizeof(g.api);
    TRY(k2rt_q_get_api(&req,&g.api,&written));
    CHECK(written==sizeof(g.api) && g.api.major==1 && !g.api.minor);
    for (unsigned i=0;i<2;i++) {
        const uint8_t *src=NULL;
        uint64_t n=0;
        TRY(kl1_image(i,&src,&n));
        CHECK(src && n==(i?340u:500u));
        memcpy(code[i],src,n);
    }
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
        ++verified;
    }
    rc=kl1_bind(&b,g.code,extents);
    if (rc) { g.api.fail(g.owner,rc); line=__LINE__; goto done; }
    if (!audit) {
        k2rt_queue_command_v1 cmd={.owner=g.owner,.kind=K2RT_QUEUE_GRAPH};
        memcpy(cmd.operands,g.data,sizeof(g.data));
        k2rt_queue_ticket_v1 first={0},tail={0};
        TRY(q.submit(g.owner,&cmd,1,&first));
        TRY(q.submit(g.owner,&cmd,1,&tail));
        CHECK(first.through==2 && tail.through==4 && first.serial==tail.serial);
        k2rt_queue_ticket_v1 invalid=tail;
        ++invalid.generation;
        wrong=q.wait(g.owner,&invalid);
        stale=q.wait(g.owner,&first);
        early=g.api.close(&g.owner,&state);
        CHECK(wrong==K2RT_INVALID && stale==K2RT_INVALID && early==K2RT_BUSY && g.owner &&
              state.channel==K2RT_STREAM && state.accepted==4 && !state.ambiguous && !state.failed);
        TRY(q.wait(g.owner,&tail));
        TRY(q.query(g.owner,&state));
        CHECK(state.channel==K2RT_IDLE && state.accepted==4 && !state.failed);
        for (unsigned i=0;i<5;i++) {
            size_t n=sizes[i];
            TRY(g.api.download(g.owner,i,0,actual,n+2*G));
            CHECK(!memcmp(actual,host[i],G) && !memcmp(actual+G+n,host[i]+G+n,G));
            if (i==2) memcpy(tmp,actual+G,n);
            else if (i==4) memcpy(y,actual+G,n);
            else CHECK(!memcmp(actual+G,host[i]+G,n));
        }
        guards=1;
    }
done:
    if (g.owner) close_rc=kl1_close_owner(&g,&b,&state,&totals);
    if (rc || close_rc || !state.consumed || state.failed || verified!=2 ||
        totals.allocations!=7 || totals.frees!=7 || totals.upload_waits!=1 ||
        totals.stream_waits!=(audit?0u:1u) || totals.launches!=(audit?0u:4u)) {
        fprintf(stderr,"queue failure line=%d rc=%d sdk=%d op=%u accepted=%u ambiguous=%u channel=%u "
                "close=%d consumed=%u frees=%u release=%d\n",line,rc,state.primary,state.operation,
                state.accepted,state.ambiguous,state.channel,close_rc,state.consumed,totals.frees,state.release_error);
        return 1;
    }
    if (!audit && (write_new(argv[2],tmp,sizeof(tmp)) || write_new(argv[3],y,sizeof(y)))) return 2;
    printf("K2RT_QUEUE mode=%s pd=%u code=512/384 verified=%u binds=2 graphs=%u launches=%u "
           "stream_waits=%u upload_waits=%u alloc=%u free=%u consumed=%u guards=%d "
           "wrong_generation=%d stale_tail=%d early_close=%d\n",audit?"audit":"batch",state.pd,verified,
           totals.launches/2,totals.launches,totals.stream_waits,totals.upload_waits,totals.allocations,
           totals.frees,state.consumed,guards,wrong,stale,early);
    return 0;
}
