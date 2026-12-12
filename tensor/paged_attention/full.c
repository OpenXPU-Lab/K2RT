/* Adapted from tensor/packed/host. Fixed 16+4 full-model PD0 harness. Rust owns every whole allocation.
 * The SDK sees only checked interior views for code and the three arguments. */
#define _XOPEN_SOURCE 700
#include "internal.h"
#include "k2rt_dispatch.h"
#include <stdbool.h>
#include <xpu/runtime.h>
#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

extern unsigned char *SHA256(const unsigned char *,size_t,unsigned char *);
_Static_assert(sizeof(uintptr_t)==8 && sizeof(float)==4 && __BYTE_ORDER__==__ORDER_LITTLE_ENDIAN__,"ABI");
enum { G=64, X=55360, Y=196608, A=55360, STRIDE=A+128, W=16*STRIDE, MAX=W };
static struct {
    k2rt_backend_v1 sdk;
    k2rt_context *ctx;
    k2rt_buffer_api_v1 buf;
    k2rt_dispatch_api_v1 op;
    uint64_t id[4],base[4],ptr[4],len[4];
    XPUFunc fn;
    unsigned submissions;
    bool execute, stopped;
    unsigned index, writes;
    const char *entry;
} j;
#include "full.h"
#include "image.inc"
static _Alignas(64) unsigned char data[4][MAX], got[MAX];
static const unsigned start[]={0,8,16,17,18,8,16,17,18};
static const unsigned count[]={8,8,1,1,1,8,1,1,1};

static int hash_ok(const unsigned char *p,size_t n,const char *hex) {
    unsigned char digest[32];
    char buf[65];
    if (!SHA256(p,n,digest)) return 0;
    for (unsigned i=0;i<32;i++) snprintf(buf+2*i,3,"%02x",digest[i]);
    return !strcmp(buf,hex);
}

static int prepare(void) {
    if (j.entry || sizeof(image)!=4812) return K2RT_INVALID;
    j.entry="k2rt_paged_q8";
    j.len[0]=4864+2*G;
    j.len[1]=X+2*G;
    j.len[2]=W;
    j.len[3]=Y+2*G;
    for(unsigned i=0;i<4;++i) {
        memset(data[i],0xcc,j.len[i]);
        for(unsigned l=0;l<(i==2?16u:1u);++l) {
            memset(data[i]+l*STRIDE,0x80+i+l,G);
            memset(data[i]+(i==2?(l+1)*STRIDE:j.len[i])-G,0x20+i+l,G);
        }
    }
    memset(data[0]+G,0,4864);
    memcpy(data[0]+G,image,sizeof(image));
    return hash_ok(data[0]+G,4864,"84de7f5c0ed1660ed9743db8563407711746796e6149fb5034ce9e82a0fcca40")?0:K2RT_INVALID;
}
static int identity(void) {
    return j.sdk.check(j.sdk.user,0,j.sdk.generation,j.sdk.stream);
}
static int setup(void *user,uint32_t stage,uint64_t x,uint64_t w,uint64_t y) {
    if (stage || user!=j.sdk.user || !j.fn || !j.execute || j.submissions!=j.index || j.index>=144 ||
        x!=j.base[1] || w!=j.base[2] || y!=j.base[3] || identity()) return K2RT_INVALID;
    int rc=xpu_launch_config(4,16,(XPUStream)(uintptr_t)j.sdk.stream);
    for (unsigned i=0;i<3 && !rc;i++) rc=xpu_launch_argument_set(&j.ptr[i+1],8,8*i);
    return rc;
}
static int launch(void *user,uint32_t stage) {
    if (stage || user!=j.sdk.user || !j.fn || !j.execute || j.submissions!=j.index || j.index>=144 || identity()) return K2RT_INVALID;
    ++j.submissions;
    return xpu_launch_async(j.fn);
}
static int open_owner(void) {
    k2rt_request req={1,0,0,0,sizeof(j.buf)};
    uint32_t n=0;
    if (k2rt_buffer_get_api(&req,&j.buf,&n) || n!=sizeof(j.buf) ||
        j.buf.major!=1 || j.buf.minor || j.buf.bytes!=n || j.buf.reserved) return K2RT_VERSION;
    req.table_capacity=sizeof(j.op);
    if (k2rt_dispatch_get_api(&req,&j.op,&n) || n!=sizeof(j.op) ||
        j.op.major!=1 || j.op.minor || j.op.bytes!=n || j.op.reserved) return K2RT_VERSION;
    int rc=kl1_open_xre(&j.sdk);
    if (rc) return rc;
    if (j.execute) { j.sdk.setup=setup; j.sdk.launch=launch; }
    rc=j.buf.open(&j.sdk,&j.ctx);
    if (rc && rc!=K2RT_ALREADY_OWNED && j.sdk.destroy(j.sdk.user)) return K2RT_RELEASE;
    return rc;
}
#define TRY(expr) do {int rc_=(expr); if (rc_) return rc_;} while (0)

static int verify(unsigned first,unsigned last) {
    for(unsigned i=first;i<=last;++i) {
        for(size_t k=0;k<j.len[i];++k) got[k]=(unsigned char)~data[i][k];
        TRY(j.buf.download(j.ctx,j.id[i],0,got,j.len[i]));
        if(memcmp(data[i],got,j.len[i])) return K2RT_FAILED;
    }
    return 0;
}
static int process(void) {
    for (unsigned i=0;i<4;i++) {
        uint64_t n=j.len[i];
        TRY(j.buf.alloc(j.ctx,n,&j.id[i]));
        TRY(j.buf.view(j.ctx,j.id[i],0,n,&j.base[i]));
        TRY(j.buf.view(j.ctx,j.id[i],G,n-2*G,&j.ptr[i]));
        uint64_t a=j.base[i];
        if (!a || a%64 || a>UINT64_MAX-n || a+G!=j.ptr[i] ||
            (a>>32)!=((a+n-1)>>32)) return K2RT_INVALID;
        for (unsigned k=0;k<i;k++)
            if (a<j.base[k]+j.len[k] && j.base[k]<a+n) return K2RT_INVALID;
    }
    for (unsigned i=0;i<4;i++) TRY(j.buf.upload(j.ctx,j.id[i],0,data[i],j.len[i]));
    TRY(verify(0,3));
    TRY(identity());
    TRY(xpu_create_cl_func(&j.fn,j.ptr[0],j.len[0]-2*G,0,6,0,j.entry,true));
    if (!j.fn) return K2RT_BACKEND;
    TRY(identity());
    if (!j.execute) return 0;
    /* dispatch.v1 validates whole allocations. setup rechecks each base
       and substitutes only its immutable, previously validated +64 view. */
    const k2rt_binding_v1 b={j.len[1],j.len[2],j.len[3],j.len[0],j.base[0]};
    TRY(j.op.bind(j.ctx,j.id[1],j.id[2],j.id[3],j.id[0],&b));

    return 0;
}
static int close_owner(int rc) {
    if (!j.ctx) return K2RT_INVALID;
    k2rt_state_v1 s={0};
    int drain=0;
    if (rc && !j.buf.query(j.ctx,&s) && s.channel) drain=j.buf.drain(j.ctx);
    int close=j.buf.close(&j.ctx,&s);
    if(rc || drain || close || j.ctx || !s.consumed || s.failed || s.primary ||
       s.channel || s.ambiguous || s.drain_error || s.release_error || s.release_mask ||
       s.pd!=0 || s.stream!=j.sdk.stream || s.generation!=j.sdk.generation ||
       j.submissions!=(j.execute?144u:0u) || j.index!=j.submissions || j.writes) {
        fprintf(stderr,"PA_FAIL rc=%d drain=%d close=%d primary=%d consumed=%u channel=%u index=%u submissions=%u\n",
                rc,drain,close,s.primary,s.consumed,s.channel,j.index,j.submissions);
        return K2RT_FAILED;
    }
    FILE *f=fopen("pa.json","wx");
    if (!f) return K2RT_FAILED;
    fprintf(f,"{\"pd\":0,\"entry\":\"%s\",\"generation\":%" PRIu64 ",\"stream\":%" PRIu64
              ",\"handle\":%" PRIuPTR ",\"submissions\":%u,\"consumed\":1,\"bases\":[",
              j.entry,j.sdk.generation,j.sdk.stream,(uintptr_t)j.fn,j.submissions);
    for (unsigned i=0;i<4;++i) fprintf(f,"%s%" PRIu64,i?",":"",j.base[i]);
    fprintf(f,"],\"physical\":[4992,55488,887808,196736]}\n");
    int ok=!ferror(f);
    return (!fclose(f) && ok)?0:K2RT_FAILED;
}

int pa_full_open(int run) {
    if ((run!=0 && run!=1) || prepare()) return K2RT_INVALID;
    j.execute=run!=0;
    int rc=open_owner();
    if (rc || !j.ctx) return K2RT_FAILED;
    rc=process();
    return rc?close_owner(rc):0;
}
int pa_full_close(int failed) {
    return close_owner(failed || j.stopped?K2RT_FAILED:0);
}
static bool valid(unsigned l) {
    return j.execute && j.ctx && !j.stopped && j.index<144 && j.index%16==l && j.index==j.submissions;
}
static bool packed(const unsigned char *p,unsigned bytes) {
    for(unsigned i=0;i<bytes;i+=576) {
        for(unsigned g=0;g<544;g+=34) {
            const unsigned char *b=p+i+g;
            unsigned h=b[0]+256u*b[1];
            if(h>=0x7c00 && h!=0x8000) return false;
            for(unsigned k=2;k<34;++k) if(b[k]==128) return false;
        }
        for(unsigned k=544;k<576;++k) if(p[i+k]) return false;
    }
    return true;
}
static const uint32_t map[16]={1,0,2};
int pa_full_write(unsigned layer,unsigned offset,const unsigned char *src,unsigned n) {
    if(!valid(layer) || !src || j.writes>=4u+(j.index<16)) return K2RT_INVALID;
    j.stopped=true;
    const unsigned e=j.index/16, pos=start[e];
    if(!e && !j.writes) {
        if(offset || n!=64 || memcmp(map,src,n)) return K2RT_INVALID;
    } else {
        unsigned h=j.writes-(!e);
        unsigned wanted=64+((map[pos/8]*4+h)*8+pos%8)*576;
        if(offset!=wanted || n!=count[e]*576 || !packed(src,n)) return K2RT_INVALID;
    }
    const unsigned loc=layer*STRIDE+G+offset;
    memcpy(data[2]+loc,src,n);
    TRY(j.buf.upload(j.ctx,j.id[2],loc,data[2]+loc,n));
    ++j.writes;
    j.stopped=false;
    return 0;
}
int pa_full_run(unsigned layer,const unsigned char *req,unsigned bytes,float *dst,unsigned words) {
    if(!valid(layer) || !req || !dst || j.writes!=4u+(j.index<16)) return K2RT_INVALID;
    j.stopped=true;
    const unsigned e=j.index/16;
    const uint32_t header[16]={start[e],count[e],4,3,8,3};
    if(bytes!=64+count[e]*6912 || words!=count[e]*6144 || memcmp(req,header,64) ||
       !packed(req+64,bytes-64)) return K2RT_INVALID;
    const unsigned offset=layer*STRIDE+G;
    TRY(j.buf.view(j.ctx,j.id[2],offset,A,&j.ptr[2]));
    if(j.ptr[2]!=j.base[2]+offset || memcmp(map,data[2]+offset,64)) return K2RT_INVALID;
    memcpy(data[1]+G,req,bytes);
    memset(data[3]+G,0xcc,Y);
    TRY(j.buf.upload(j.ctx,j.id[1],G,data[1]+G,bytes));
    TRY(j.buf.upload(j.ctx,j.id[3],G,data[3]+G,Y));
    TRY(verify(0,3));
    TRY(j.op.run(j.ctx,j.id[1],j.id[2],j.id[3],j.id[0]));
    TRY(verify(0,2));
    for(size_t k=0;k<j.len[3];++k) got[k]=(unsigned char)~data[3][k];
    TRY(j.buf.download(j.ctx,j.id[3],0,got,j.len[3]));
    if(memcmp(got,data[3],G) || memcmp(got+G+words*4,data[3]+G+words*4,Y-words*4+G))
        return K2RT_FAILED;
    memcpy(dst,got+G,words*4);
    memcpy(data[3]+G,got+G,words*4);
    ++j.index;
    j.writes=0;
    j.stopped=false;
    return 0;
}
