/* No SDK. Two simulated PDs deliberately reuse all device virtual addresses
 * and the stream value. Pending launches write results only during wait. */
#include "k2rt_dispatch.h"
#include "k2rt_queue.h"
#include "k2rt_core.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

_Static_assert(sizeof(k2rt_queue_api_v1)==48,"queue table 1.0");
_Static_assert(sizeof(k2rt_queue_command_v1)==56,"queue command 1.0");
_Static_assert(sizeof(k2rt_queue_ticket_v1)==40,"queue ticket 1.0");
static k2rt_buffer_api_v1 buffers;
static k2rt_dispatch_api_v1 dispatch;
static k2rt_queue_api_v1 queue;
static unsigned current;

typedef struct {
    unsigned pd, generation, pending, waits, frees, destroyed, fail_at, blocked;
    unsigned char bytes[4][64];
    k2rt_queue_command_v1 cmd;
} device;
static int32_t check(void *p,uint32_t pd,uint64_t gen,uint64_t stream) {
    device *d=p;
    return pd==current && pd==d->pd && gen==d->generation && stream==17 ? 0 : -45;
}
static int32_t allocate(void *p,uint32_t i,uint64_t n,uint64_t *addr) {
    assert(((device*)p)->pd==current && n==64 && i<4);
    *addr=(i+1)*64;
    return 0;
}
static int32_t release(void *p,uint32_t i,uint64_t base) {
    device *d=p;
    assert(d->pd==current && !d->pending && i==3-d->frees && base==(i+1)*64);
    ++d->frees;
    return 0;
}
static int32_t upload(void *p,uint64_t dst,const void *src,uint64_t n) {
    device *d=p;
    assert(!d->pending && d->pd==current && n==64);
    memcpy(d->bytes[dst/64-1],src,n);
    return 0;
}
static int32_t download(void *p,uint64_t src,void *dst,uint64_t n) {
    device *d=p;
    assert(!d->pending && d->pd==current && src==192 && n==64);
    memcpy(dst,d->bytes[2],n);
    return 0;
}
static int32_t setup(void *p,uint32_t stage,uint64_t x,uint64_t w,uint64_t y) {
    assert(((device*)p)->pd==current && !stage && x==64 && w==128 && y==192);
    return 0;
}
static int32_t launch(void *p,uint32_t stage) {
    device *d=p;
    assert(!stage && d->pd==current);
    return ++d->pending==d->fail_at ? -77 : 0;
}
static int32_t wait_for(void *p,uint32_t channel) {
    device *d=p;
    assert(current==d->pd);
    if (channel==K2RT_UPLOAD) return 0;
    assert(channel==K2RT_STREAM && d->pending);
    ++d->waits;
    if (d->blocked) return -78;
    memset(d->bytes[2],d->bytes[0][0]+d->pending,64);
    d->pending=0;
    return 0;
}
static int32_t destroy(void *p) {
    device *d=p;
    assert(d->pd==current && d->frees==4 && !d->destroyed++);
    return 0;
}
static k2rt_context *prepare(device *d) {
    current=d->pd;
    k2rt_backend_v1 b={1,sizeof(b),d->pd,0,d->generation,17,d,check,allocate,release,
        upload,setup,launch,wait_for,download,destroy};
    k2rt_context *c=NULL;
    assert(!buffers.open(&b,&c));
    d->cmd.kind=K2RT_QUEUE_REGISTERED;
    d->cmd.owner=c;
    uint64_t *ids=d->cmd.operands;
    for (unsigned i=0;i<4;i++) {
        unsigned char input[64];
        memset(input,10*d->pd+i,64);
        assert(!buffers.alloc(c,64,ids+i));
        if (i!=2) assert(!buffers.upload(c,ids[i],0,input,64));
    }
    k2rt_binding_v1 spec={64,64,64,64,256};
    assert(!dispatch.bind(c,ids[0],ids[1],ids[2],ids[3],&spec));
    return c;
}
int main(void) {
    k2rt_request req={1,0,0,0,sizeof(buffers)};
    uint32_t n=0;
    k2rt_core_api_v1 core;
    req.table_capacity=sizeof(core);
    assert(!k2rt_core_get_api(&req,&core,&n) && n==sizeof(core));
    req.table_capacity=sizeof(buffers);
    assert(!core.query(K2RT_CORE_BUFFER,&req,&buffers,&n) && n==sizeof(buffers));
    req.table_capacity=sizeof(dispatch);
    assert(!core.query(K2RT_CORE_DISPATCH,&req,&dispatch,&n) && n==sizeof(dispatch));
    req.table_capacity=sizeof(queue)-1;
    assert(k2rt_queue_get_api(&req,&queue,&n)==K2RT_VERSION && !n && !queue.submit);
    req.table_capacity++;
    req.major=2;
    assert(k2rt_queue_get_api(&req,&queue,&n)==K2RT_VERSION && !n && !queue.wait);
    req.major=1;
    assert(!core.query(K2RT_CORE_QUEUE,&req,&queue,&n) && n==sizeof(queue) && queue.major==1 && !queue.minor);

    device a={.pd=0,.generation=2},b={.pd=1,.generation=3};
    k2rt_context *ca=prepare(&a), *cb=prepare(&b);
    k2rt_queue_ticket_v1 ta={0},tb={0};
    k2rt_state_v1 state={0};
    k2rt_queue_command_v1 both[]={b.cmd,b.cmd};
    both[1].operands[0]=a.cmd.operands[0];
    assert(queue.submit(cb,both,2,&tb)==K2RT_INVALID && !b.pending);
    both[1]=b.cmd;
    assert(!queue.submit(cb,both,2,&tb));
    current=0;
    assert(!queue.submit(ca,&a.cmd,1,&ta));
    assert(queue.wait(ca,&tb)==K2RT_INVALID && !a.waits);
    assert(queue.submit(ca,&b.cmd,1,&ta)==K2RT_INVALID);
    assert(queue.wait(cb,&tb)==K2RT_BACKEND && !b.waits);
    assert(queue.drain(cb)==K2RT_BACKEND && !b.waits);
    assert(buffers.close(&cb,&state)==K2RT_BUSY && !b.frees && !b.destroyed);
    assert(!queue.wait(ca,&ta) && a.waits==1 && !a.pending);
    unsigned char out[64];
    assert(!buffers.download(ca,a.cmd.operands[2],0,out,64));
    for (unsigned i=0;i<64;i++) assert(out[i]==1);
    assert(!buffers.close(&ca,&state) && !ca && state.consumed && a.destroyed);
    current=1;
    ++b.generation;
    assert(queue.drain(cb)==K2RT_BACKEND && !b.waits && !b.frees);
    --b.generation;
    assert(!queue.drain(cb) && b.waits==1 && !b.pending);
    assert(queue.submit(cb,both,2,&tb)==K2RT_FAILED);
    assert(!buffers.close(&cb,&state) && state.primary==-45 && state.consumed && b.destroyed);

    device d={.pd=1,.generation=4,.fail_at=3,.blocked=1};
    k2rt_context *c=prepare(&d);
    k2rt_queue_command_v1 batch[]={d.cmd,d.cmd,d.cmd,d.cmd};
    assert(queue.submit(c,batch,4,&tb)==K2RT_BACKEND && d.pending==3);
    assert(!queue.query(c,&state) && state.accepted==2 && state.ambiguous && state.primary==-77);
    assert(queue.drain(c)==K2RT_BACKEND && !d.frees);
    assert(buffers.close(&c,&state)==K2RT_BUSY && c && state.drain_error==-78);
    d.blocked=0;
    assert(!queue.drain(c) && !d.pending && d.waits==2);
    assert(!buffers.close(&c,&state) && !c && d.destroyed && state.primary==-77);
    puts("C queue v1.0 negotiation, two PDs, reused addresses, wrong generation, partial issue and drain PASS");
    return 0;
}
