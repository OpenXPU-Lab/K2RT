/* Private SDNN bridge. Memory, completion and consumption belong to Rust. */
#include "mac.h"
#include "internal.h"
#include "mac_image.h"
#include <string.h>
#include <stdbool.h>
#include <xpu/runtime.h>

enum { M=128, N=64, K=64 };
static const uint64_t lengths[4]={M*K*2,K*N*2,M*N*4,sizeof(mac_image)};
typedef struct {
    k2rt_context *owner;
    k2rt_backend_v1 backend;
    k2rt_buffer_api_v1 buffers;
    k2rt_dispatch_api_v1 dispatch;
    XPUFunc fn;
    uint64_t ids[4],address[4];
} Session;
static _Thread_local Session job;

static int32_t setup(void *user,uint32_t stage,uint64_t x,uint64_t w,uint64_t y) {
    if (stage || user!=job.backend.user || !job.fn || x!=job.address[0] ||
        w!=job.address[1] || y!=job.address[2]) return K2RT_INVALID;
    const uint64_t ptrs[]={y,x,w};
    const int32_t shape[]={M,N,K,32,64,K,1};
    int rc=xpu_launch_config(4,8,(XPUStream)(uintptr_t)job.backend.stream);
    for (unsigned i=0;!rc && i<3;i++) rc=xpu_launch_argument_set(ptrs+i,8,8*i);
    for (unsigned i=0;!rc && i<7;i++) rc=xpu_launch_argument_set(shape+i,4,24+4*i);
    return rc;
}
static int32_t launch(void *user,uint32_t stage) {
    if (user!=job.backend.user || stage || !job.fn) return K2RT_INVALID;
    return xpu_launch_async(job.fn);
}
static int32_t open_session(void) {
    k2rt_request req={1,0,0,0,sizeof(job.buffers)};
    uint32_t written=0;
    int rc=k2rt_buffer_get_api(&req,&job.buffers,&written);
    if (rc || written!=sizeof(job.buffers)) return K2RT_VERSION;
    req.table_capacity=sizeof(job.dispatch);
    rc=k2rt_dispatch_get_api(&req,&job.dispatch,&written);
    if (rc || written!=sizeof(job.dispatch)) return K2RT_VERSION;
    rc=kl1_open_xre(&job.backend);
    if (rc) return rc;
    job.backend.setup=setup;
    job.backend.launch=launch;
    rc=job.buffers.open(&job.backend,&job.owner);
    if (rc && rc!=K2RT_ALREADY_OWNED && job.backend.destroy(job.backend.user)) return K2RT_RELEASE;
    return rc;
}
static int32_t execute(const int16_t *a,const int16_t *b,float *c) {
    k2rt_buffer_api_v1 *api=&job.buffers;
    k2rt_context *o=job.owner;
    uint64_t *id=job.ids;
    for (int i=0;i<4;i++) {
        int rc=api->alloc(o,lengths[i],id+i);
        if (!rc) rc=api->view(o,id[i],0,lengths[i],job.address+i);
        if (rc) return rc;
        // Reject a low-32 DMA wrap even when the allocation fits in uint64.
        if ((job.address[i]&UINT32_MAX)+lengths[i] > (UINT64_C(1)<<32)) return K2RT_UNSUPPORTED;
    }
    int rc=api->upload(o,id[3],0,mac_image,sizeof(mac_image));
    uint8_t actual[sizeof(mac_image)];
    if (!rc) rc=api->download(o,id[3],0,actual,sizeof(actual));
    if (rc) return rc;
    if (memcmp(mac_image,actual,sizeof(actual))) return K2RT_FAILED;
    if ((rc=api->upload(o,id[0],0,a,lengths[0]))) return rc;
    if ((rc=api->upload(o,id[1],0,b,lengths[1]))) return rc;
    const k2rt_binding_v1 binding={lengths[0],lengths[1],lengths[2],lengths[3],job.address[3]};
    rc=xpu_create_sd_func(&job.fn,binding.code_address,sizeof(mac_image),0,0,0,mac_entry,true);
    if (rc || !job.fn) return rc ? rc : K2RT_BACKEND;
    rc=job.dispatch.bind(o,id[0],id[1],id[2],id[3],&binding);
    if (!rc) rc=job.dispatch.run(o,id[0],id[1],id[2],id[3]);
    if (!rc) rc=api->download(o,id[2],0,c,lengths[2]);
    return rc;
}
int32_t k2rt_mac_drain(k2rt_state_v1 *state) {
    if (!state || !job.owner) return K2RT_INVALID;
    int rc=job.buffers.drain(job.owner);
    if (rc) { job.buffers.query(job.owner,state); return rc; }
    return job.buffers.close(&job.owner,state);
}
int32_t k2rt_mac_i16(const int16_t *a,uint64_t an,const int16_t *b,uint64_t bn,
                     float *c,uint64_t cn,k2rt_state_v1 *state) {
    if (!state || !a || !b || !c || an!=lengths[0] || bn!=lengths[1] || cn!=lengths[2])
        return K2RT_INVALID;
    if (job.owner) return K2RT_BUSY;
    memset(state,0,sizeof(*state));
    for (uint64_t i=0;i<an/2;i++) if (a[i]<-127 || a[i]>127) return K2RT_UNSUPPORTED;
    for (uint64_t i=0;i<bn/2;i++) if (b[i]<-127 || b[i]>127) return K2RT_UNSUPPORTED;
    memset(&job,0,sizeof(job));
    int rc=open_session();
    if (rc) return rc;
    rc=execute(a,b,c);
    int closing=job.buffers.close(&job.owner,state);
    return rc ? rc : closing;
}
