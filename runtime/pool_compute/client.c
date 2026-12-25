#include "provider.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static k2rt_buffer_api_v1 b;
static k2rt_pool_api_v1 p;
static k2rt_pool_compute_api_v1 a;
static k2rt_context *c;
static k2rt_pool_fc_i8_v1 d;
typedef struct {
    int launches, waits, release, destroy, fault, pending;
    unsigned char mem[1024];
} Fake;
static int check(void *u,uint32_t pd,uint64_t g,uint64_t s) {
    Fake *f=u;
    if(f->fault==3 && f->pending) return 93;
    return pd!=1 || g!=81 || s!=42;
}
static int alloc(void *u,uint32_t slot,uint64_t n,uint64_t *out) {
    (void)u; assert(slot==0 && n==1024); *out=4096; return 0;
}
static int release(void *u,uint32_t slot,uint64_t base) {
    Fake *f=u; assert(!slot && base==4096 && !f->pending && !f->release++);
    return f->fault==4 ? 94 : 0;
}
static int destroy(void *u) {
    Fake *f=u; assert(f->release==1 && !f->destroy++); return 0;
}
static int upload(void *u,uint64_t addr,const void *src,uint64_t n) {
    Fake *f=u; assert(addr>=4096 && addr+n<=5120);
    memcpy(f->mem+(addr-4096),src,n); return 0;
}
static int download(void *u,uint64_t addr,void *dst,uint64_t n) {
    Fake *f=u; assert(!f->pending && addr>=4096 && addr+n<=5120);
    memcpy(dst,f->mem+(addr-4096),n); return 0;
}
static int submit(void *u,uint64_t stream,uint32_t m,uint32_t n,uint32_t k,const uint64_t *v) {
    Fake *f=u; assert(!f->pending && stream==42 && m==2 && n==2 && k==2);
    for(int i=0;i<6;i++) assert(v[i]==4096+64u*i);
    assert(f->mem[0]==3 && f->mem[64]==7);
    k2rt_state_v1 s;
    assert(p.release(c,&d.x)==K2RT_BUSY && b.close(&c,&s)==K2RT_BUSY);
    assert(a.fc_i8(c,&d)==K2RT_BUSY && b.drain(c)==K2RT_BUSY);
    f->launches++; f->pending=1;
    return f->fault==1 ? 91 : 0;
}
static int wait_for(void *u,uint32_t ch) {
    Fake *f=u;
    if(ch==K2RT_UPLOAD) return 0;
    assert(ch==K2RT_STREAM && f->pending);
    assert(p.release(c,&d.w)==K2RT_BUSY);
    ++f->waits;
    if(f->fault) return 92;
    memset(f->mem+128,21,16); f->pending=0; return 0;
}
static void init(Fake *f) {
    k2rt_pool_provider_v1 pr={1,sizeof pr,
        {1,sizeof pr.backend,1,0,81,42,f,check,alloc,release,upload,NULL,NULL,wait_for,download,destroy},submit};
    pr.bytes--; assert(a.open(&pr,&c)==K2RT_INVALID && !c); pr.bytes++;
    assert(!a.open(&pr,&c) && c && !p.create(c,1024));
    assert(a.open(&pr,&c)==K2RT_ALREADY_OWNED);
    d=(k2rt_pool_fc_i8_v1){.m=2,.n=2,.k=2};
    unsigned char data[16]={7};
    assert(!p.acquire(c,4,64,0,NULL,&d.x));
    assert(!p.acquire(c,4,64,1,data,&d.w));
    assert(!p.acquire(c,16,64,0,NULL,&d.y));
    assert(!p.acquire(c,16,64,2,data,&d.x_max));
    assert(!p.acquire(c,16,64,3,data,&d.w_max));
    assert(!p.acquire(c,16,64,0,NULL,&d.y_max));
    uint64_t addr=0;
    assert(p.view(c,&d.w,0,4,&addr)==K2RT_UNSUPPORTED && !addr);
    assert(a.fc_i8(c,&d)==K2RT_INVALID);
    k2rt_pool_ticket_v1 ticket;
    assert(!p.submit(c,&d.y_max,data,16,&ticket) && !p.wait(c,&ticket));
    assert(a.fc_i8(c,&d)==K2RT_INVALID);
    data[0]=3;
    assert(!p.submit(c,&d.x,data,4,&ticket));
    assert(a.fc_i8(c,&d)==K2RT_BUSY);
    assert(!p.wait(c,&ticket));
    assert(p.download(c,&d.y,0,data,16)==K2RT_INVALID);
    k2rt_pool_fc_i8_v1 bad=d;
    bad.w_max=bad.x_max; assert(a.fc_i8(c,&bad)==K2RT_INVALID);
    bad=d; bad.y=bad.x_max; bad.x_max=d.y_max; bad.y_max=d.y;
    assert(a.fc_i8(c,&bad)==K2RT_INVALID);
    bad=d; bad.x.pd=0; assert(a.fc_i8(c,&bad)==K2RT_OWNER);
    bad=d; bad.x.id=0; assert(a.fc_i8(c,&bad)==K2RT_INVALID);
    bad=d; bad.n=UINT32_MAX; assert(a.fc_i8(c,&bad)==K2RT_INVALID);
    bad=d; bad.guard_bytes=256; assert(a.fc_i8(c,&bad)==K2RT_INVALID);
    bad=d; bad.k=1; assert(a.fc_i8(c,&bad)==K2RT_INVALID);
    bad=d; bad.w=d.x; bad.x=d.w; assert(a.fc_i8(c,&bad)==K2RT_INVALID);
    assert(!f->launches && !f->waits);
}
int main(void) {
    uint32_t written=0;
    k2rt_request req={1,0,0,0,sizeof b};
    assert(!k2rt_buffer_get_api(&req,&b,&written) && written==sizeof b);
    req.table_capacity=sizeof p; assert(!k2rt_pool_get_api(&req,&p,&written));
    req.table_capacity=sizeof a-1;
    assert(k2rt_pool_compute_get_api(&req,&a,&written)==K2RT_VERSION && !written && !a.major);
    ++req.table_capacity;
    assert(!k2rt_pool_compute_get_api(&req,&a,&written) && written==sizeof a && a.major==1 && !a.minor);
    for(int mode=0;mode<=4;++mode) {
        Fake f={0}; init(&f);
        k2rt_state_v1 st;
        unsigned char out[16]={0};
        if(mode==0 || mode==4) {
            assert(!a.fc_i8(c,&d) && f.launches==1 && f.waits==1 && !f.pending);
            assert(!p.download(c,&d.y,0,out,16) && out[0]==21);
            k2rt_pool_fc_i8_v1 old=d;
            assert(!p.release(c,&d.w) && !p.acquire(c,4,64,1,NULL,&d.w));
            assert(a.fc_i8(c,&old)==K2RT_INVALID);
            assert(!a.fc_i8(c,&d) && f.launches==2 && f.waits==2);
            f.fault=mode;
        } else {
            f.fault=mode;
            assert(a.fc_i8(c,&d)==K2RT_BACKEND && f.pending && f.launches==1);
            assert(!b.query(c,&st) && st.failed && st.channel==K2RT_STREAM);
            assert(st.primary==90+mode && st.ambiguous==(mode==1) && st.accepted==(mode!=1));
            assert(p.release(c,&d.x)==K2RT_BUSY && p.release(c,&d.w)==K2RT_BUSY);
            assert(p.release(c,&d.y)==K2RT_BUSY && p.download(c,&d.y,0,out,16)==K2RT_BUSY);
            assert(b.close(&c,&st)==K2RT_BUSY && c && !f.release);
            assert(b.drain(c)==K2RT_BACKEND && f.pending && !f.release);
            assert(b.close(&c,&st)==K2RT_BUSY && st.primary==90+mode && !f.destroy);
            f.fault=0; assert(!b.drain(c) && !f.pending && f.launches==1);
            assert(a.fc_i8(c,&d)==K2RT_FAILED && p.download(c,&d.y,0,out,16)!=0);
        }
        assert(b.close(&c,&st)==(mode==4?K2RT_RELEASE:0));
        assert(!c && st.consumed && !st.allocated_mask && f.release==1 && f.destroy==1);
        if(mode==4) assert(st.release_error==94 && st.release_mask==1);
    }
    puts("PASS pool_compute v1.0 leases, residency, extent, reentry, stream, quarantine, drain, release");
}
