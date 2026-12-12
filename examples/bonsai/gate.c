/* Fixed Bonsai gate. Same four owned views and checked KL1 ABI as packed/host.
 * No dense matrix is materialized. Only the validation oracle touches trits on CPU. */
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

#include <math.h>
#include "pins.h"
enum { G=64, X=5120, Y=1024, W=35840, TILES=544, HEADER=11120992, OFFSET=605245792 };
static struct {
    k2rt_backend_v1 sdk;
    k2rt_context *ctx;
    k2rt_buffer_api_v1 buf;
    k2rt_dispatch_api_v1 op;
    uint64_t id[4],base[4],ptr[4],len[4];
    XPUFunc fn;
    unsigned submissions,tile,limit;
    uint64_t prepare_ns,oracle_ns,open_ns,bind_ns,close_ns;
    kl1_counters counts;
} j;
static unsigned char data[4][W+2*G],got[W+2*G],weights[TILES*W],gold[TILES][Y],result[TILES][128];
static struct sample { uint64_t begin,ready,issued,done,checked; } times[TILES];
static int hash_ok(const unsigned char *p,size_t n,const char *hex) {
    unsigned char digest[32];
    char buf[65];
    if (!SHA256(p,n,digest)) return 0;
    for (unsigned i=0;i<32;i++) snprintf(buf+2*i,3,"%02x",digest[i]);
    return !strcmp(buf,hex);
}
static int load(const char *dir,const char *name,unsigned char *dst,size_t n,const char *sha) {
    char path[PATH_MAX];
    int k=snprintf(path,sizeof(path),"%s/%s",dir,name);
    if (k<=0 || k>=(int)sizeof(path)) return 0;
    FILE *f=fopen(path,"rb");
    if (!f) return 0;
    int ok=fread(dst,1,n,f)==n && fgetc(f)==EOF && !ferror(f);
    return !fclose(f) && ok && hash_ok(dst,n,sha);
}

static int prepare(const char *exe,const char *path) {
    char dir[PATH_MAX];
    if (!realpath(exe,dir)) return 0;
    char *slash=strrchr(dir,'/');
    if (!slash) return 0;
    *slash=0;
    j.len[0]=1664+2*G;
    j.len[1]=X+2*G;
    j.len[2]=W+2*G;
    j.len[3]=Y+2*G;
    for (unsigned i=0;i<4;i++) {
        memset(data[i],0x80+i,G);
        memset(data[i]+j.len[i]-G,0x20+i,G);
    }
    if (!load(dir,"ptq.bin",data[0]+G,1660,"be567cd5b1a6352d6f7269ff0bc1d45f5d0396fd6ef9a932d9ffa01afc5af844") ||
        !hash_ok(data[0]+G,1664,"5beee1b9bdf77fac6058836915d0236aca4cde9b00b8f23b0c7cf4ee8e363965") ||
        !load(dir,"x.bin",data[1]+G,X,"8462e4d9f8e7ce213469a25767868e14974daab6cd88e7d776ead10f820edd37")) return 0;
    FILE *f=fopen(path,"rb");
    if (!f) return 0;
    struct stat s;
    /* The pinned header includes the entire GGUF directory and alignment.
       Only the gate is retained and submitted, using this same checked copy. */
    int ok=!fstat(fileno(f),&s) && S_ISREG(s.st_mode) && s.st_size==5993834848LL &&
        fread(weights,1,HEADER,f)==HEADER && hash_ok(weights,HEADER,HEADER_SHA) &&
        !fseeko(f,OFFSET,SEEK_SET) && fread(weights,1,sizeof(weights),f)==sizeof(weights) &&
        !ferror(f) && hash_ok(weights,sizeof(weights),WEIGHT_SHA) &&
        hash_ok(weights,W,"f5625703470a1e217ca7786c6ef752d7828e1e589b2b17dd40e2b10bdac0fcd4");
    return !fclose(f) && ok;
}
/* Digit-major independent decoder, 16x5 then 8x5 then 2x4.
   Each floating operation rounds to binary32 separately; no fused multiply-add. */
static int oracle(void) {
    const int8_t *x=(const int8_t *)(data[1]+G);
    for (unsigned t=0;t<(j.limit?j.limit:1);t++) {
        for (unsigned r=0;r<32;r++) {
            float sum=0;
            for (unsigned group=0;group<40;group++) {
                const unsigned char *b=weights+t*W+(r*40+group)*28;
                unsigned h=b[26]+256u*b[27], k=128*group;
                if (h>=0x7c00) return 0;
                float scale=h<1024 ? ldexpf((float)h,-24) : ldexpf((float)(1024+(h&1023)),(int)(h>>10)-25);
                int dot=0;
                for (unsigned start=0;start<26;) {
                    unsigned width=start==0?16:start==16?8:2;
                    for (unsigned power=1;power<=(width==2?27u:81u);power*=3)
                        for (unsigned u=0;u<width;u++) {
                            int trit=(int)(((b[start+u]*power)&255)*3/256)-1;
                            dot+=trit*x[k++];
                        }
                    start+=width;
                }
                volatile float product=(float)dot*scale;
                sum+=product;
            }
            if (!isfinite(sum)) return 0;
            memcpy(gold[t]+64*(r/2)+4*(r%2),&sum,4);
        }
    }
    return hash_ok(gold[0],Y,"2e7c0926c8a373fe11d176f2314fb2098e444ee6361e52567d8aeae55c460b83");
}
static int identity(void) {
    return j.sdk.check(j.sdk.user,1,j.sdk.generation,j.sdk.stream);
}
static int setup(void *user,uint32_t stage,uint64_t x,uint64_t w,uint64_t y) {
    if (stage || user!=j.sdk.user || !j.fn || j.tile>=j.limit || j.submissions!=j.tile ||
        x!=j.base[1] || w!=j.base[2] || y!=j.base[3] || identity()) return K2RT_INVALID;
    int rc=xpu_launch_config(4,16,(XPUStream)(uintptr_t)j.sdk.stream);
    for (unsigned i=0;i<3 && !rc;i++) rc=xpu_launch_argument_set(&j.ptr[i+1],8,8*i);
    return rc;
}
static int launch(void *user,uint32_t stage) {
    if (stage || user!=j.sdk.user || !j.fn || j.tile>=j.limit || j.submissions!=j.tile || identity()) return K2RT_INVALID;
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
    j.sdk.setup=setup; j.sdk.launch=launch;
    rc=j.buf.open(&j.sdk,&j.ctx);
    if (rc && rc!=K2RT_ALREADY_OWNED && j.sdk.destroy(j.sdk.user)) return K2RT_RELEASE;
    return rc;
}
#define TRY(expr) do {int rc_=(expr); if (rc_) return rc_;} while (0)

static int readback(bool after) {
    for (unsigned i=0;i<4;i++) {
        uint64_t n=j.len[i];
        for (unsigned k=0;k<n;k++) got[k]=(unsigned char)~data[i][k];
        TRY(j.buf.download(j.ctx,j.id[i],0,got,n));
        if (memcmp(data[i],got,n)) {
            fprintf(stderr,"tile=%u slot=%u after=%d mismatch\n",j.tile,i,after);
            return K2RT_FAILED;
        }
        if (i==3 && after) for (unsigned pair=0;pair<16;pair++)
            memcpy(result[j.tile]+8*pair,got+G+64*pair,8);
    }
    return 0;
}
static int bind(void) {
    TRY(identity());
    TRY(xpu_create_cl_func(&j.fn,j.ptr[0],1664,0,6,0,"k2rt_ptq32",true));
    if (!j.fn) return K2RT_BACKEND;
    TRY(identity());
    const k2rt_binding_v1 b={j.len[1],j.len[2],j.len[3],j.len[0],j.base[0]};
    return j.op.bind(j.ctx,j.id[1],j.id[2],j.id[3],j.id[0],&b);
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

    for (unsigned i=0;i<2;i++) TRY(j.buf.upload(j.ctx,j.id[i],0,data[i],j.len[i]));
    for (j.tile=0;j.tile<(j.limit?j.limit:1);j.tile++) {
        struct sample *s=times+j.tile;
        s->begin=kl1_now();
        memcpy(data[2]+G,weights+j.tile*W,W);
        for (unsigned k=0;k<Y;k+=4) {
            uint32_t poison=0x7fc00000u|(j.tile<<8)|(k/4);
            memcpy(data[3]+G+k,&poison,4);
        }
        for (unsigned i=2;i<4;i++) TRY(j.buf.upload(j.ctx,j.id[i],0,data[i],j.len[i]));
        TRY(readback(false));
        s->ready=kl1_now();
        if (!j.tile) { TRY(bind()); j.bind_ns=kl1_now()-s->ready; }
        if (!j.limit) break;
        s->issued=kl1_now();
        TRY(j.op.run(j.ctx,j.id[1],j.id[2],j.id[3],j.id[0]));
        s->done=kl1_now();
        memcpy(data[3]+G,gold[j.tile],Y);
        TRY(readback(true));
        s->checked=kl1_now();
    }
    k2rt_state_v1 state={0};
    TRY(j.buf.query(j.ctx,&state));
    j.counts=kl1_counts(&j.sdk);
    unsigned tiles=j.limit?j.limit:1;
    if (state.allocated_mask!=15 || state.uploaded_mask!=15 || state.channel || state.failed ||
        state.serial!=2+6*tiles+5*j.limit || j.counts.allocations!=4 || j.counts.frees ||
        j.counts.stream_waits!=j.limit || j.counts.upload_waits!=2+2*tiles ||
        j.counts.h2d_bytes!=7040+37120*tiles || j.counts.d2h_bytes!=44160*(tiles+j.limit))
        return K2RT_FAILED;
    return identity();
}
static int report(void) {
    unsigned n=j.limit;
    FILE *f=fopen("y.bin","wbx");
    if (!f) return 1;
    int ok=fwrite(result,128,n?n:1,f)==(n?n:1);
    if (fclose(f) || !ok) return 1;
    f=fopen("timings.csv","wx");
    if (!f) return 1;
    fprintf(f,"tile,begin_ns,ready_ns,dispatch_ns,complete_ns,checked_ns\n");
    for (unsigned i=0;i<n;i++) {
        struct sample s=times[i];
        fprintf(f,"%u,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "\n",
                i,s.begin,s.ready,s.issued,s.done,s.checked);
    }
    ok=!ferror(f);
    if (fclose(f) || !ok) return 1;
    f=fopen("receipt.json","wx");
    if (!f) return 1;
    fprintf(f,"{\"pd\":1,\"generation\":%" PRIu64 ",\"stream\":%" PRIu64 ",\"handle\":%" PRIuPTR
        ",\"submissions\":%u,\"consumed\":1,\"header_sha256\":\"%s\",\"weight_sha256\":\"%s\","
        "\"h2d\":%" PRIu64 ",\"d2h\":%" PRIu64 ",\"stream_waits\":%u,\"upload_waits\":%u,"
        "\"prepare_ns\":%" PRIu64 ",\"oracle_ns\":%" PRIu64 ",\"open_ns\":%" PRIu64
        ",\"bind_ns\":%" PRIu64 ",\"close_ns\":%" PRIu64 ",\"bases\":[",
        j.sdk.generation,j.sdk.stream,(uintptr_t)j.fn,j.submissions,HEADER_SHA,WEIGHT_SHA,
        j.counts.h2d_bytes,j.counts.d2h_bytes,j.counts.stream_waits,j.counts.upload_waits,
        j.prepare_ns,j.oracle_ns,j.open_ns,j.bind_ns,j.close_ns);
    for (unsigned i=0;i<4;i++) fprintf(f,"%s%" PRIu64,i?",":"",j.base[i]);
    fprintf(f,"]}\n");
    ok=!ferror(f);
    if (fclose(f) || !ok) return 1;
    printf("PASS pd=1 tiles=%u binds=1 launches=%u allocations=4 frees=4 guards=8\n",n,j.submissions);
    return 0;
}
int main(int argc,char **argv) {
    umask(077);
    if (argc!=3) return 2;
    if (!strcmp(argv[1],"1")) j.limit=1;
    else if (!strcmp(argv[1],"8")) j.limit=8;
    else if (!strcmp(argv[1],"544")) j.limit=TILES;
    else if (strcmp(argv[1],"0")) return 2;
    uint64_t start=kl1_now();
    if (!prepare(argv[0],argv[2])) return 3;
    j.prepare_ns=kl1_now()-start;
    start=kl1_now();
    if (!oracle()) return 3;
    j.oracle_ns=kl1_now()-start;
    start=kl1_now();
    int rc=open_owner();
    j.open_ns=kl1_now()-start;
    if (rc || !j.ctx) {fprintf(stderr,"open=%d\n",rc);return 4;}
    rc=process();
    start=kl1_now();
    k2rt_state_v1 s={0};
    int drain=0;
    if (rc && !j.buf.query(j.ctx,&s) && s.channel) drain=j.buf.drain(j.ctx);
    int close=j.buf.close(&j.ctx,&s);
    j.close_ns=kl1_now()-start;
    if (rc || drain || close || j.ctx || !s.consumed || s.failed || s.primary ||
        s.channel || s.ambiguous || s.drain_error || s.release_error || s.release_mask ||
        s.allocated_mask || s.uploaded_mask || s.pd!=1 || s.stream!=j.sdk.stream ||
        s.generation!=j.sdk.generation || j.submissions!=j.limit) {
        fprintf(stderr,"rc=%d drain=%d close=%d consumed=%u channel=%u ambiguous=%u primary=%d release=%d mask=%u\n",
                rc,drain,close,s.consumed,s.channel,s.ambiguous,s.primary,s.release_error,s.release_mask);
        return 5;
    }
    return report();
}
