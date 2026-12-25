/* Test-only executable interposition. No patching, no LD_PRELOAD, no modified SDK.
 * Reuse the single-thread trace recorder. Only this executable exports xpu_*.
 * Refuse any unexpected launch before it can enter the SDK. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include "internal.h"
#include "../trace.c"

static unsigned target, rejected, setters, launches, unexpected;
static XPUFunc first_function;
static XPUStream configured_stream;
static bool running;
#define CHECK(expr) do { if (!(expr)) { fprintf(stderr,"rejected test invariant at line %d: %s\n",__LINE__,#expr); return 2; } } while(0)
#define RESOLVE(name) do { \
    next_##name=(__typeof__(next_##name))dlsym(RTLD_NEXT,"xpu_" #name); \
    Dl_info info={0}; \
    CHECK(next_##name && dladdr((void*)next_##name,&info) && info.dli_fname); \
    fprintf(stderr,"next xpu_" #name " %s\n",info.dli_fname); \
} while(0)
#define FORWARD(name,params,args) \
    extern __typeof__(xpu_##name) xpu_##name __attribute__((alias("__wrap_xpu_" #name))); \
    static __typeof__(xpu_##name) *next_##name; \
    int __real_xpu_##name params {return next_##name args;}
FORWARD(malloc,(void **p,uint64_t n,XPUMemoryKind kind),(p,n,kind))
FORWARD(free,(void *p),(p))
FORWARD(set_device,(int pd),(pd))
FORWARD(memcpy,(void *dst,const void *src,uint64_t n,XPUMemcpyKind kind),(dst,src,n,kind))
FORWARD(stream_create,(XPUStream *p),(p))
FORWARD(stream_destroy,(XPUStream s),(s))
FORWARD(wait,(XPUStream s),(s))
#define PROBE(name) \
    extern __typeof__(xpu_##name) xpu_##name __attribute__((alias("__wrap_xpu_" #name))); \
    static __typeof__(xpu_##name) *next_##name
PROBE(create_cl_func);
PROBE(launch_config);
PROBE(launch_argument_set);
PROBE(launch_async);
int __real_xpu_create_cl_func(XPUFunc *p,uint64_t code,uint32_t bytes,uint32_t pc,
                              uint32_t words,uint64_t hash,const char *name,bool on) {
    if (!running || !code || code%64 || bytes!=(first_function?KL1_SECOND_EXTENT:KL1_FIRST_EXTENT) || pc ||
        words!=6 || hash || !on || strcmp(name,first_function?KL1_SECOND_NAME:KL1_FIRST_NAME)) {
        ++unexpected; return 93;
    }
    int rc=next_create_cl_func(p,code,bytes,pc,words,hash,name,on);
    if (!rc && !first_function) first_function=*p;
    return rc;
}
int __real_xpu_launch_config(int clusters,int cores,XPUStream s) {
    if (!running || clusters!=4 || cores!=16 || !s || (configured_stream && configured_stream!=s)) {
        ++unexpected; return 94;
    }
    configured_stream=s;
    return next_launch_config(clusters,cores,s);
}
int __real_xpu_launch_argument_set(const void *arg,size_t n,size_t offset) {
    if (!running || !arg || rejected || n!=8 || offset!=(setters%3)*8 || launches!=setters/3) {
        ++unexpected; return 95;
    }
    if (setters==3*target) {
        ++rejected;
        return 79+(int)target;  /* host return only; never pass the rejected call to XRE */
    }
    ++setters;
    return next_launch_argument_set(arg,n,offset);
}
int __real_xpu_launch_async(XPUFunc f) {
    if (!running || !target || rejected || launches || setters!=3 || !configured_stream ||
        !first_function || f!=first_function) {
        ++unexpected; return 96;
    }
    ++launches;
    return next_launch_async(f);
}
static int validate(void) {
    const uint64_t expected[]={KL1_FIRST_EXTENT,KL1_SECOND_EXTENT,192,4288,KL1_T_BYTES+128,2176,KL1_Y_BYTES+128};
    uint64_t addr[7]={0};
    unsigned allocated=0,freed=0,uploaded=0,bound=0,waits=0,syncs=0,started=0,ended=0,denied=0,issued=0;
    for (size_t i=0;i<used;i++) {
        const record *r=events+i;
        if (r->rc) {
            CHECK(!strcmp(r->op,"arg") && r->rc==79+(int)target && r->a==8 && !r->b);
            denied++;
        } else if (!strcmp(r->op,"alloc")) {
            CHECK(allocated<7 && r->a==expected[allocated] && r->b && !(r->b%64));
            for (unsigned j=0;j<allocated;j++) CHECK(addr[j]!=r->b);
            addr[allocated++]=r->b;
        } else if (!strcmp(r->op,"H2D")) {
            CHECK(uploaded<allocated && r->a==expected[uploaded] && r->b==addr[uploaded]);
            ++uploaded;
        } else if (!strcmp(r->op,"bind")) {
            CHECK(bound<2 && waits==1 && r->a==addr[bound] && r->b==expected[bound] && r->c);
            ++bound;
        } else if (!strcmp(r->op,"launch")) {
            CHECK(bound==2 && !denied && r->a==(uintptr_t)first_function);
            issued++;
        } else if (!strcmp(r->op,"wait")) {
            if (r->a) {
                CHECK(issued==1 && denied==1 && !freed && r->a==(uintptr_t)configured_stream);
                syncs++;
            } else {
                CHECK(uploaded==7 && !bound);
                waits++;
            }
        } else if (!strcmp(r->op,"free")) {
            CHECK(syncs==target && denied==1);
            unsigned j=0;
            while (j<7 && addr[j]!=r->a) ++j;
            CHECK(j<7 && !(freed&(1u<<j)));
            freed|=1u<<j;
        } else if (!strcmp(r->op,"create")) {
            CHECK(r->a==(uintptr_t)configured_stream);
            started++;
        } else if (!strcmp(r->op,"destroy")) {
            CHECK(freed==127 && r->a==(uintptr_t)configured_stream);
            ended++;
        } else CHECK(strcmp(r->op,"D2H"));
    }
    CHECK(started==1 && ended==1 && allocated==7 && freed==127 && uploaded==7 && bound==2);
    CHECK(denied==1 && issued==target && waits==1 && syncs==target);
    return 0;
}
int main(int argc,char **argv) {
    CHECK(argc==3 && (!strcmp(argv[1],"native") || !strcmp(argv[1],"hal")) &&
        (!strcmp(argv[2],"first") || !strcmp(argv[2],"second")));
    int hal=!strcmp(argv[1],"hal");
    target=!strcmp(argv[2],"second");
    RESOLVE(malloc); RESOLVE(free); RESOLVE(set_device); RESOLVE(memcpy);
    RESOLVE(stream_create); RESOLVE(stream_destroy); RESOLVE(wait); RESOLVE(create_cl_func);
    RESOLVE(launch_config); RESOLVE(launch_argument_set); RESOLVE(launch_async);
    int8_t x[64]={1},w1[4096]={16},w2[2048]={7};
    uint8_t shifts[64];
    int32_t y[32],saved[32];
    memset(shifts,4,sizeof(shifts));
    memset(y,0x5a,sizeof(y)); memcpy(saved,y,sizeof(y));
    k2rt_state_v1 state={0};
    running=true;
    int rc=k2rt_kl1_run_one(hal,x,w1,shifts,w2,y);
    running=false;
    size_t before=used;
    int busy=0,drained=K2RT_INVALID;
    if (target) {
        busy=k2rt_kl1_run_one(!hal,x,w1,shifts,w2,y);
        size_t after_busy=used;
        drained=k2rt_kl1_drain_last(&state);
        CHECK(busy==K2RT_BUSY && before==after_busy && !drained);
        CHECK(state.operation==K2RT_OP_SETUP && state.primary==80 && state.accepted==1 &&
              state.failed && !state.ambiguous && state.consumed && !state.channel &&
              !state.drain_error && !state.release_error && !state.release_mask &&
              !state.allocated_mask && !state.uploaded_mask);
    }
    before=used;
    int again=k2rt_kl1_drain_last(&state);
    CHECK(again==K2RT_INVALID && before==used && !unexpected && rc==K2RT_BACKEND);
    CHECK(!memcmp(y,saved,sizeof(y)) && rejected==1 && setters==target*3 && launches==target);
    CHECK(!validate());
    printf("PASS route=%s reject=%s tasks=%u freed=7 replay=0 forwarded_setters=%u"
           " busy=%d drain=%d again=%d calls_after_again=0 untouched=1\n",
           argv[1],argv[2],target,setters,busy,drained,again);
    return 0;
}
