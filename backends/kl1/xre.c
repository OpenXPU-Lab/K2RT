#define _POSIX_C_SOURCE 200809L
#include "internal.h"
#include "k2rt_buffer.h"
#include <inttypes.h>
#include <pthread.h>
#include <stdbool.h>
#include <xpu/runtime.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <stdio.h>
#include <time.h>
#ifdef K2RT_RANK_BUFFERS
#include "xre_rank.h"
#endif

_Static_assert(sizeof(uintptr_t)==8, "KL1 requires 64-bit host pointers");
#ifndef K2RT_FIXED_PD
#define K2RT_FIXED_PD 1
#endif
_Static_assert(K2RT_FIXED_PD==0 || K2RT_FIXED_PD==1,"unsupported fixed PD");
enum { PD=K2RT_FIXED_PD };
#if defined(K2RT_RANK_BUFFERS) && !defined(K2RT_COPY_ONLY)
#error "The two-rank buffer factory must be built without dispatch callbacks"
#endif
typedef struct {
    pthread_t thread;
#ifdef K2RT_RANK_BUFFERS
    uint32_t selected_pd;
    int selected_slot;
#endif
    uint64_t generation;
    XPUStream stream;
    XPUFunc funcs[2];
    kl1_counters counts;
    kl1_counters *closing;
    uint64_t start;
    bool copy_error;
} device;

uint64_t kl1_now(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC,&ts)) abort();
    return (uint64_t)ts.tv_sec*UINT64_C(1000000000)+ts.tv_nsec;
}

static int32_t check(void *user,uint32_t pd,uint64_t generation,uint64_t stream) {
    device *d=user;
    int current=-1;
    if (!d || !pthread_equal(d->thread,pthread_self()) ||
#ifdef K2RT_RANK_BUFFERS
        pd!=d->selected_pd ||
#else
        pd!=PD ||
#endif
        generation!=d->generation || stream!=(uintptr_t)d->stream) return K2RT_OWNER;
    int rc=xpu_current_device(&current);
#ifdef K2RT_RANK_BUFFERS
    return rc ? rc : current==d->selected_slot ? 0 : K2RT_OWNER;
#else
    return rc ? rc : current==(int)pd ? 0 : K2RT_OWNER;
#endif
}
static int32_t allocate(void *user,uint32_t slot,uint64_t bytes,uint64_t *base) {
    (void)slot;
    void *ptr=NULL;
    int rc=xpu_malloc(&ptr,bytes,XPU_MEM_MAIN);
    if (!rc) {
        ++((device*)user)->counts.allocations;
        *base=(uintptr_t)ptr;
    }
    return rc;
}
static int32_t release(void *user,uint32_t slot,uint64_t base) {
    (void)slot;
    int rc=xpu_free((void*)(uintptr_t)base);
    if (!rc) ++((device*)user)->counts.frees;
    return rc;
}
static int32_t upload(void *user,uint64_t base,const void *src,uint64_t bytes) {
    device *d=user;
    int rc=xpu_memcpy((void*)(uintptr_t)base,src,bytes,XPU_HOST_TO_DEVICE);
    if (rc) d->copy_error=true;
    else d->counts.h2d_bytes+=bytes;
    return rc;
}
static int32_t download(void *user,uint64_t src,void *dst,uint64_t bytes) {
    device *d=user;
    int rc=xpu_memcpy(dst,(void*)(uintptr_t)src,bytes,XPU_DEVICE_TO_HOST);
    if (rc) d->copy_error=true;
    else d->counts.d2h_bytes+=bytes;
    return rc;
}
#ifndef K2RT_COPY_ONLY
static int32_t setup(void *user,uint32_t stage,uint64_t x,uint64_t w,uint64_t y) {
    device *d=user;
    if (stage>1 || !d->funcs[stage]) return K2RT_INVALID;
    const uint64_t args[]={x,w,y};
    d->start=kl1_now();
    int rc=xpu_launch_config(4,16,d->stream);
    for (unsigned i=0;!rc && i<3;i++) rc=xpu_launch_argument_set(&args[i],8,i*8);
    return rc;
}
static int32_t launch(void *user,uint32_t stage) {
    device *d=user;
    if (stage>1 || !d->funcs[stage]) return K2RT_INVALID;
    int rc=xpu_launch_async(d->funcs[stage]);
    d->counts.submit_ns+=kl1_now()-d->start;
    if (!rc) ++d->counts.launches;
    return rc;
}
#endif
static int32_t wait_for(void *user,uint32_t channel) {
    device *d=user;
    // The SDK does not prove failed-copy quiescence via a generic default wait.
    if (d->copy_error) return K2RT_BUSY;
    if (channel==K2RT_UPLOAD) {
        int rc=xpu_wait(NULL);
        if (!rc) ++d->counts.upload_waits;
        return rc;
    }
    if (channel!=K2RT_STREAM) return K2RT_INVALID;
    uint64_t start=kl1_now();
    int rc=xpu_wait(d->stream);
    d->counts.wait_ns+=kl1_now()-start;
    if (!rc) ++d->counts.stream_waits;
    return rc;
}
static int32_t destroy(void *user) {
    device *d=user;
    int rc=xpu_stream_destroy(d->stream);
    // This SDK exposes no verified matching destructor for XPUFunc.
    if (d->closing) *d->closing=d->counts;
    free(d);
    return rc;
}
#ifdef K2RT_RANK_BUFFERS
static int open_selected_xre(k2rt_backend_v1 *backend,uint32_t pd) {
    if (pd>1) return K2RT_INVALID;
    k2rt_xre_rank rank=k2rt_xre_select_rank(pd);
    if (rank.slot<0) return rank.sdk ? rank.sdk : K2RT_OWNER;
    int rc;
#else
int kl1_open_xre(k2rt_backend_v1 *backend) {
    const uint32_t pd=PD;
    const int slot=(int)pd;
    int rc=xpu_set_device(slot), current=-1;
    if (!rc) rc=xpu_current_device(&current);
    if (rc || current!=slot) return rc ? rc : K2RT_OWNER;
    uint64_t pci=0,model=0;
    rc=xpu_device_get_attr(&pci,XPUATTR_PCI_ADDRESS,slot);
    if (!rc) rc=xpu_device_get_attr(&model,XPUATTR_MODEL,slot);
    if (rc || pci!=0x100 || model!=0) return rc ? rc : K2RT_OWNER;
#endif
    static atomic_uint_fast64_t seq=1;
    device *d=calloc(1,sizeof(*d));
    if (!d) return K2RT_NOMEM;
#ifdef K2RT_RANK_BUFFERS
    d->selected_pd=pd;
    d->selected_slot=rank.slot;
#endif
    d->generation=atomic_fetch_add(&seq,1);
    d->thread=pthread_self();
    rc=xpu_stream_create(&d->stream);
    if (rc || !d->stream) {free(d); return rc ? rc : K2RT_BACKEND;}
    *backend=(k2rt_backend_v1){
        .major=1,.bytes=sizeof(*backend),.pd=pd,.generation=d->generation,
        .stream=(uintptr_t)d->stream,.user=d,.check=check,.alloc=allocate,.release=release,
#ifdef K2RT_COPY_ONLY
        .upload=upload,.wait=wait_for,.download=download,.destroy=destroy
#else
        .upload=upload,.setup=setup,.launch=launch,.wait=wait_for,.download=download,.destroy=destroy
#endif
    };
    return 0;
}
#ifdef K2RT_RANK_BUFFERS
int kl1_open_xre(k2rt_backend_v1 *backend) {
    return open_selected_xre(backend,PD);
}
#endif
#ifndef K2RT_COPY_ONLY
int kl1_bind(const k2rt_backend_v1 *b,const uint64_t code[2],const uint64_t sizes[2]) {
    device *d=b->user;
    int rc=check(d,b->pd,b->generation,b->stream);
    if (rc) return rc;
    for (unsigned s=0;s<2;s++) {
        if (!code[s] || code[s]%64 || sizes[s]!=(s?KL1_SECOND_EXTENT:KL1_FIRST_EXTENT)) return K2RT_INVALID;
        rc=xpu_create_cl_func(&d->funcs[s],code[s],(uint32_t)sizes[s],0,6,0,
                              s?KL1_SECOND_NAME:KL1_FIRST_NAME,true);
#ifdef K2RT_CODE_AUDIT
        fprintf(stderr,"KL1 bind stage=%u address=0x%" PRIx64 " bytes=%" PRIu64
                       " pc=0 words=6 hash=0 on_xpu=1 handle=%p status=%d\n",
                       s,code[s],sizes[s],(void*)d->funcs[s],rc);
#endif
        if (rc || !d->funcs[s]) return rc ? rc : K2RT_BACKEND;
    }
    return d->funcs[0]!=d->funcs[1] ? 0 : K2RT_BACKEND;
}
#endif
kl1_counters kl1_counts(const k2rt_backend_v1 *b) {
    return ((device*)b->user)->counts;
}
int kl1_close_owner(kl1_graph *g,const k2rt_backend_v1 *b,k2rt_state_v1 *state,kl1_counters *out) {
    device *d=b->user;
    d->closing=out;
    int rc=g->api.close(&g->owner,state);
    if (g->owner) {
        d->closing=NULL;
        *out=d->counts;
    }
    return rc;
}
#ifdef K2RT_RANK_BUFFERS
static int32_t open_buffers_on(uint32_t pd,k2rt_context **out) {
#else
int32_t k2rt_kl1_open_buffers(k2rt_context **out) {
#endif
    if (!out) return K2RT_INVALID;
    *out=NULL;
    k2rt_buffer_api_v1 api={0};
    k2rt_request req={1,0,0,0,sizeof(api)};
    uint32_t written=0;
    int rc=k2rt_buffer_get_api(&req,&api,&written);
    if (rc || written!=sizeof(api) || api.major!=1 || api.minor) return K2RT_VERSION;
    k2rt_backend_v1 b;
#ifdef K2RT_RANK_BUFFERS
    if ((rc=open_selected_xre(&b,pd))) return rc;
#else
    if ((rc=kl1_open_xre(&b))) return rc;
#endif
    b.setup=NULL;
    b.launch=NULL;
    rc=api.open(&b,out);
    if (rc && rc!=K2RT_ALREADY_OWNED && b.destroy(b.user)) return K2RT_RELEASE;
    return rc;
}
#ifdef K2RT_RANK_BUFFERS
int32_t k2rt_kl1_open_buffers(k2rt_context **out) {
    return open_buffers_on(PD,out);
}
int32_t k2rt_kl1_open_buffers_for_pd(uint32_t pd,k2rt_context **out) {
    return open_buffers_on(pd,out);
}
#endif
