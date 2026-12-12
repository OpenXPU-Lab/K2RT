#include "k2rt.h"
#include <assert.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

_Static_assert(sizeof(k2rt_api_v1)==96, "64-bit v1 ABI");
_Static_assert(sizeof(k2rt_state_v1)==80, "v1 report");
_Static_assert(sizeof(k2rt_backend_v1)==112, "v1 backend");

typedef struct {
    unsigned count, waits, launches, setups, frees, destroys;
    const unsigned char *saved[7];
    uint64_t base[7];
    int fault;
} fixture;

static int32_t check(void *p, uint32_t pd, uint64_t gen, uint64_t stream) {
    assert(p && pd==1 && gen==42 && stream==123);
    return 0;
}
static int32_t allocate(void *p, uint32_t i, uint64_t n, uint64_t *b) {
    fixture *f=p;
    assert(i==f->count++ && n<=4288);
    *b=f->base[i]=8192*(i+1);
    return 0;
}
static int32_t release(void *p, uint32_t i, uint64_t base) {
    fixture *f=p;
    assert(f->base[i] && base==f->base[i]);
    f->base[i]=0;
    f->frees++;
    return f->fault==1 && i==2 ? -66 : 0;
}
static int32_t upload(void *p, uint64_t base, const void *src, uint64_t n) {
    fixture *f=p;
    assert(n && base%8192==0);
    f->saved[base/8192-1]=src;
    return 0;
}
static int32_t setup(void *p, uint32_t i, uint64_t x, uint64_t w, uint64_t y) {
    fixture *f=p;
    assert(x==f->base[i*2]+64 && w==x+8192 && y==w+8192);
    assert(i==f->setups++);
    return f->fault==1 ? -22 : 0;
}
static int32_t launch(void *p, uint32_t i) {
    fixture *f=p;
    assert(f->launches++==i);
    return f->fault==2 && i==1 ? -33 : 0;
}
static int32_t wait_for(void *p, uint32_t channel) {
    fixture *f=p;
    assert(channel==(f->waits++ ? K2RT_STREAM : K2RT_UPLOAD));
    if(channel==K2RT_UPLOAD)
        for(unsigned i=0;i<7;i++) assert(*f->saved[i]==i+1);
    return 0;
}
static int32_t download(void *p, uint64_t base, void *dst, uint64_t n) {
    fixture *f=p;
    assert(base==f->base[4]+64 && n==128 && f->waits==2);
    memset(dst,0xa5,n);
    return 0;
}
static int32_t destroy(void *p) {
    fixture *f=p;
    assert(f->frees==7 && !f->destroys++);
    return 0;
}
int main(void) {
    struct { k2rt_api_v1 api; uint64_t tail; } out;
    memset(&out,0x55,sizeof(out));
    uint32_t written=99;
    k2rt_request req={2,0,0,0,sizeof(out)};
    assert(k2rt_get_api(&req,&out,&written)==K2RT_VERSION && !written);
    req.major=1; req.minor_min=1; req.minor_max=1;
    assert(k2rt_get_api(&req,&out,&written)==K2RT_VERSION && !written);
    req.minor_min=0; req.table_capacity=sizeof(out.api)-1;
    assert(k2rt_get_api(&req,&out,&written)==K2RT_VERSION && !written);
    assert(out.api.major==0x55555555);
    req.table_capacity=sizeof(out);
    assert(!k2rt_get_api(&req,&out,&written));
    k2rt_api_v1 a=out.api;
    assert(written==sizeof(a) && a.bytes==written && a.major==1 && !a.minor);
    assert(out.tail==UINT64_C(0x5555555555555555));
    for(int fault=0;fault<=2;fault++) {
        fixture f={.fault=fault};
        k2rt_backend_v1 b={1,sizeof(b),1,0,42,123,&f,check,allocate,release,
            upload,setup,launch,wait_for,download,destroy};
        k2rt_context *c=NULL;
        k2rt_state_v1 s;
        b.bytes--;
        assert(a.open(&b,&c)==K2RT_INVALID && !c);
        b.bytes++; b.wait=NULL;
        assert(a.open(&b,&c)==K2RT_INVALID && !c);
        b.wait=wait_for;
        assert(!a.open(&b,&c) && c);
        uint64_t addr[7], sizes[]={64,4160,64,2048,128,512,512};
        for(unsigned i=0;i<7;i++) assert(!a.alloc(c,i,sizes[i],addr+i));
        unsigned char src[4288];
        for(unsigned i=0;i<7;i++) {
            memset(src,i+1,sizeof(src));
            assert(!a.upload(c,i,src,sizes[i]+(i<5?128:0)));
        }
        memset(src,0,sizeof(src));
        assert(!a.wait(c));
        int rc=a.launch(c,0,addr[0],addr[1],addr[2]);
        if(fault==1) {
            assert(rc==K2RT_BACKEND && f.launches==0);
            assert(a.close(&c,&s)==K2RT_RELEASE && !c && s.consumed);
            assert(s.primary==-22 && s.operation==K2RT_OP_SETUP);
            assert(s.release_error==-66 && s.release_mask==4);
        } else {
            assert(!rc);
            rc=a.launch(c,1,addr[2],addr[3],addr[4]);
            if(fault==2) {
                assert(rc==K2RT_BACKEND);
                assert(a.close(&c,&s)==K2RT_BUSY && c && !f.frees);
                assert(s.accepted==1 && s.ambiguous && s.primary==-33);
                assert(!a.drain(c));
                assert(a.launch(c,0,addr[0],addr[1],addr[2])==K2RT_FAILED);
            } else {
                assert(!rc && !a.wait(c));
                assert(!a.download(c,4,64,src,128));
                assert(src[0]==0xa5 && src[127]==0xa5);
            }
            assert(!a.close(&c,&s) && !c && s.consumed && f.waits==2);
        }
        assert(f.destroys==1 && f.frees==7 && a.close(&c,&s)==K2RT_INVALID);
    }
    puts("C ABI v1.0 negotiation, staging, two launches, drain and consumed release PASS");
    return 0;
}
