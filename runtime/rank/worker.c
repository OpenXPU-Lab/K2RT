/* One rank owns both HBM buffers until it has checked the whole result.
 * stdin/stdout carry only host bytes. No device address is an input. */
#include "kl1.h"
#include "k2rt_buffer.h"
#include <inttypes.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

int rank_trace_open(void);
int rank_trace_close(void);

static int send_bytes(const void *p,size_t n) {
    return fwrite(p,1,n,stdout)==n && !fflush(stdout);
}
#define TRY(expr) do { if ((rc=(expr))) { line=__LINE__; goto done; } } while (0)
#define CHECK(expr) do { if (!(expr)) { rc=K2RT_INVALID; line=__LINE__; goto done; } } while (0)
int main(int argc,char **argv) {
    if (argc!=2 || (strcmp(argv[1],"0") && strcmp(argv[1],"1"))) return 2;
    if (signal(SIGPIPE,SIG_IGN)==SIG_ERR) return 2;
    uint32_t pd=(uint32_t)(argv[1][0]-'0');
    unsigned char input[64],local[64],all[128],back[128];
    if (fread(input,1,64,stdin)!=64 || rank_trace_open()) return 2;
    k2rt_buffer_api_v1 api={0};
    k2rt_request request={1,0,0,0,sizeof(api)};
    k2rt_context *ctx=NULL;
    k2rt_state_v1 state={0};
    uint32_t written=0;
    uint64_t in=0,out=0,addr=0,dst=0;
    int rc=0,drain=0,close_rc=0,line=0;
    TRY(k2rt_buffer_get_api(&request,&api,&written));
    CHECK(written==sizeof(api) && api.major==1 && !api.minor);
    TRY(k2rt_kl1_open_buffers_for_pd(pd,&ctx));
    TRY(api.query(ctx,&state));
    CHECK(state.pd==pd && state.generation && state.stream);
    TRY(api.alloc(ctx,64,&in));
    TRY(api.alloc(ctx,128,&out));
    TRY(api.view(ctx,in,0,64,&addr));
    TRY(api.view(ctx,out,0,128,&dst));
    CHECK(addr && dst && !(addr%64) && !(dst%64) && (addr+64<=dst || dst+128<=addr));
    TRY(api.upload(ctx,in,0,input,64));
    TRY(api.download(ctx,in,0,local,64));
    CHECK(!memcmp(input,local,64) && send_bytes(local,64));
    /* Rendezvous. A truncated peer exchange must still close this owner. */
    CHECK(fread(all,1,128,stdin)==128 && fgetc(stdin)==EOF && !ferror(stdin));
    CHECK(!memcmp(all+pd*64,local,64));
    TRY(api.upload(ctx,out,0,all,128));
    TRY(api.download(ctx,out,0,back,128));
    CHECK(!memcmp(back,all,128));
done:
    if (ctx) {
        if (rc) drain=api.drain(ctx);
        close_rc=api.close(&ctx,&state);
    }
    int log_error=rank_trace_close();
    if (rc || drain || close_rc || ctx || !state.consumed || state.failed ||
        state.allocated_mask || state.release_error || log_error) {
        fprintf(stderr,"K2RT_RANK_ERROR pd=%u line=%d rc=%d sdk=%d op=%u channel=%u "
                "drain=%d close=%d consumed=%u release=%d mask=%u trace=%d\n",pd,line,rc,
                state.primary,state.operation,state.channel,drain,close_rc,state.consumed,
                state.release_error,state.release_mask,log_error);
        return 1;
    }
    if (!send_bytes(back,128)) return 2;
    fprintf(stderr,"K2RT_RANK pd=%u pid=%ld generation=%" PRIu64 " input=0x%" PRIx64
            " output=0x%" PRIx64 " alloc=2 free=2 H2D=192 D2H=192 upload_waits=2 consumed=1 release=0\n",
            pd,(long)getpid(),state.generation,addr,dst);
    return 0;
}
