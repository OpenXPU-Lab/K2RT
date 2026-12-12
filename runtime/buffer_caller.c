#include "k2rt_dispatch.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

typedef struct { unsigned char bytes[4][64]; unsigned launches,waits,frees; } fixture;
static int32_t check(void *p,uint32_t pd,uint64_t gen,uint64_t stream) {
    return p && pd==1 && gen==11 && stream==5 ? 0 : -1;
}
static int32_t allocate(void *p,uint32_t slot,uint64_t n,uint64_t *addr) {
    assert(p && slot<4 && n==64);
    *addr=(slot+1)*64;
    return 0;
}
static int32_t release(void *p,uint32_t slot,uint64_t addr) {
    assert(addr==(slot+1)*64);
    ((fixture*)p)->frees++;
    return 0;
}
static int32_t upload(void *p,uint64_t addr,const void *src,uint64_t n) {
    memcpy(((fixture*)p)->bytes[addr/64-1]+addr%64,src,n);
    return 0;
}
static int32_t download(void *p,uint64_t addr,void *dst,uint64_t n) {
    memcpy(dst,((fixture*)p)->bytes[addr/64-1]+addr%64,n);
    return 0;
}
static int32_t setup(void *p,uint32_t stage,uint64_t x,uint64_t w,uint64_t y) {
    assert(p && !stage && x==64 && w==128 && y==192);
    return 0;
}
static int32_t launch(void *p,uint32_t stage) {
    fixture *f=p;
    assert(!stage);
    f->launches++;
    return 0;
}
static int32_t wait_for(void *p,uint32_t ch) {
    fixture *f=p;
    if(ch==K2RT_STREAM) {
        assert(f->launches==1);
        memcpy(f->bytes[2],f->bytes[0],64);
    } else assert(ch==K2RT_UPLOAD);
    f->waits++;
    return 0;
}
static int32_t destroy(void *p) { assert(((fixture*)p)->frees==5); return 0; }

int main(void) {
    _Static_assert(sizeof(k2rt_buffer_api_v1)==96,"buffer API");
    _Static_assert(sizeof(k2rt_dispatch_api_v1)==32,"dispatch API");
    k2rt_buffer_api_v1 a;
    k2rt_dispatch_api_v1 d;
    k2rt_request req={1,0,0,0,sizeof(a)};
    uint32_t written=0;
    assert(!k2rt_buffer_get_api(&req,&a,&written) && written==sizeof(a));
    req.table_capacity=sizeof(d);
    assert(!k2rt_dispatch_get_api(&req,&d,&written) && written==sizeof(d));
    fixture f={0};
    k2rt_backend_v1 b={1,sizeof(b),1,0,11,5,&f,check,allocate,release,
        upload,setup,launch,wait_for,download,destroy};
    k2rt_context *c=NULL;
    assert(!a.open(&b,&c));
    uint64_t id[4],view;
    for(unsigned i=0;i<4;i++) assert(!a.alloc(c,64,id+i));
    uint64_t copy=id[0],stale=id[0];
    assert(!a.retain(c,id[0]) && !a.release(c,&copy) && !copy && !f.frees);
    assert(!a.release(c,id) && f.frees==1);
    assert(!a.alloc(c,64,id) && id[0]!=stale);
    assert(a.view(c,stale,0,64,&view)==K2RT_INVALID);
    assert(!a.view(c,id[0],7,4,&view) && view==71);
    unsigned char data[64]={0},out[4]={0};
    data[7]=42;
    assert(a.upload(c,id[0],63,data,2)==K2RT_INVALID);
    for(unsigned i=0;i<4;i++) if(i!=2) assert(!a.upload(c,id[i],0,data,64));
    k2rt_binding_v1 descriptor={64,64,64,64,256};
    assert(!d.bind(c,id[0],id[1],id[2],id[3],&descriptor));
    assert(!d.run(c,id[0],id[1],id[2],id[3]) && f.waits==4);
    assert(!a.download(c,id[2],7,out,4) && out[0]==42);
    k2rt_state_v1 s;
    assert(!a.close(&c,&s) && !c && s.consumed && !s.allocated_mask);
    puts("C ABI buffer id reuse, bounds, transfer, single dispatch and release PASS");
}
