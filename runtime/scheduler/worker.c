/* One process and owner thread per PD. Only host bytes cross the pipes. */
#define _POSIX_C_SOURCE 200809L
#include "internal.h"
#include <inttypes.h>
#include <signal.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <xpu/runtime.h>

#if !defined(K2RT_FIXED_PD) || !defined(K2RT_CODE_AUDIT) || defined(K2RT_ROWS16)
#error "scheduler requires the fixed, audited native profile"
#endif
_Static_assert(K2RT_FIXED_PD==0 || K2RT_FIXED_PD==1, "unexpected PD");

static void hex(const uint8_t *data, size_t size) {
    for (size_t i=0; i<size; ++i) printf("%02x",data[i]);
}

static int identify(void) {
    int current=-1, rc=xpu_set_device(K2RT_FIXED_PD);
    uint64_t pci=0,model=UINT64_MAX;
    if (!rc) rc=xpu_current_device(&current);
    if (!rc && current!=K2RT_FIXED_PD) rc=K2RT_OWNER;
    if (!rc) rc=xpu_device_get_attr(&pci,XPUATTR_PCI_ADDRESS,current);
    if (!rc) rc=xpu_device_get_attr(&model,XPUATTR_MODEL,current);
    if (!rc && (pci!=256 || model!=0)) rc=K2RT_OWNER;
    printf("{\"event\":\"ready\",\"pid\":%ld,\"pd\":%d,\"pci\":%"PRIu64
           ",\"model\":%"PRIu64",\"status\":%d}\n",(long)getpid(),current,pci,model,rc);
    return fflush(stdout) || rc;
}

static void result(unsigned index, int rc, const kl1_report *r, uint64_t start, uint64_t end) {
    const k2rt_state_v1 *s=&r->state;
    const kl1_counters *c=&r->counts;
    printf("{\"event\":\"result\",\"job\":%u,\"pd\":%u,\"pid\":%ld,\"status\":%d,"
           "\"start_ns\":%"PRIu64",\"end_ns\":%"PRIu64",\"generation\":%"PRIu64","
           "\"stream\":%"PRIu64",\"close_status\":%d,\"code_verified\":%d,\"guards\":%d,"
           "\"allocations\":%u,\"frees\":%u,\"launches\":%u,\"stream_waits\":%u,"
           "\"upload_waits\":%u,\"h2d_bytes\":%"PRIu64",\"d2h_bytes\":%"PRIu64","
           "\"consumed\":%u,\"primary\":%d,\"failed\":%u,\"channel\":%u,\"accepted\":%u,"
           "\"ambiguous\":%u,\"operation\":%u,\"index\":%u,\"drain_error\":%d,"
           "\"release_error\":%d,\"release_mask\":%u,\"allocated_mask\":%u,\"uploaded_mask\":%u,"
           "\"setup_ns\":%"PRIu64",\"run_ns\":%"PRIu64",\"d2h_ns\":%"PRIu64","
           "\"audit_ns\":%"PRIu64",\"teardown_ns\":%"PRIu64",\"tmp\":\"",
           index,s->pd,(long)getpid(),rc,start,end,s->generation,s->stream,
           r->close_rc,r->code_verified,r->guards,c->allocations,c->frees,c->launches,
           c->stream_waits,c->upload_waits,c->h2d_bytes,c->d2h_bytes,
           s->consumed,s->primary,s->failed,s->channel,s->accepted,s->ambiguous,s->operation,
           s->index,s->drain_error,s->release_error,s->release_mask,s->allocated_mask,s->uploaded_mask,
           r->setup,r->rows[0].run,r->rows[0].d2h,r->audit,r->teardown);
    if (!rc && r->guards) hex(r->tmp,64);
    printf("\",\"y\":\"");
    if (!rc && r->guards) hex(r->rows[0].y,128);
    puts("\"}");
}

int main(int argc,char **argv) {
    if (argc!=2 || (strcmp(argv[1],"audit") && strcmp(argv[1],"compute"))) return 2;
    if (signal(SIGPIPE,SIG_IGN)==SIG_ERR) return 2;
    unsigned n=!strcmp(argv[1],"compute");
    int8_t w1[4096],w2[2048],x[64];
    uint8_t shifts[64],seen[1797]={0};
    if (fread(w1,1,4096,stdin)!=4096 || fread(shifts,1,64,stdin)!=64 ||
        fread(w2,1,2048,stdin)!=2048 || identify()) return 3;
    for (unsigned step=0;;++step) {
        int low=fgetc(stdin);
        if (low==EOF) return ferror(stdin) || !step ? 4 : 0;
        int high=fgetc(stdin);
        unsigned index=(unsigned)low+256u*(unsigned)high;
        if (high==EOF || index>=1797 || seen[index] || (!n && step) || fread(x,1,64,stdin)!=64)
            return 4;
        seen[index]=1;
        kl1_report r={0};
        uint64_t start=kl1_now();
        int rc=kl1_execute(0,x,w1,shifts,w2,&r,n);
        uint64_t end=kl1_now();
        result(index,rc,&r,start,end);
        if (fflush(stdout) || rc || r.state.pd!=K2RT_FIXED_PD || !r.state.consumed ||
            !r.code_verified || r.guards!=(int)n) return 5;
    }
}
