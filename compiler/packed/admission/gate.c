/* Fixed-shape gate comparison PD1 harness. Rust owns every whole allocation.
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
enum { G=64, X=5120, GROUPS=32*40, MAX=35968, WARM=6 };
static struct {
    k2rt_backend_v1 sdk;
    k2rt_context *ctx;
    k2rt_buffer_api_v1 buf;
    k2rt_dispatch_api_v1 op;
    uint64_t id[4],base[4],ptr[4],len[4];
    XPUFunc fn;
    unsigned submissions,limit,iteration,ybytes;
    bool llvm;
    const char *mode;
    const char *entry;
} j;
static unsigned char data[4][MAX], got[MAX], gold[2048], result[WARM][2048];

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
static int prepare(const char *exe) {
    char dir[PATH_MAX];
    if (!realpath(exe,dir)) return 0;
    char *slash=strrchr(dir,'/');
    if (!slash) return 0;
    *slash=0;
    unsigned raw=j.llvm?1808:1660;
    j.ybytes=j.llvm?2048:1024;
    j.entry=j.llvm?"k2rt_packed":"k2rt_ptq32";
    j.len[0]=((raw+63)&~63u)+2*G;
    j.len[1]=X+2*G;
    j.len[2]=28*GROUPS+2*G;
    j.len[3]=j.ybytes+2*G;
    for (unsigned i=0;i<4;i++) {
        memset(data[i],0x80+i,G);
        memset(data[i]+j.len[i]-G,0x20+i,G);
    }
    memset(data[3]+G,0xcc,j.ybytes);
    if (!load(dir,j.llvm?"llvm.bin":"ptq.bin",data[0]+G,raw,j.llvm?
        "4182de6f692efa3b9dd9baa4372b791187545b6b87ad0f3b0cd6033299855e25":
        "be567cd5b1a6352d6f7269ff0bc1d45f5d0396fd6ef9a932d9ffa01afc5af844") ||
        !hash_ok(data[0]+G,j.len[0]-2*G,j.llvm?
        "d0d65b1692ae0c2a0ead0bc7ed884eec7aa51998656d605d84ea80876e18a277":
        "5beee1b9bdf77fac6058836915d0236aca4cde9b00b8f23b0c7cf4ee8e363965") ||
        !load(dir,"x.bin",data[1]+G,X,"8462e4d9f8e7ce213469a25767868e14974daab6cd88e7d776ead10f820edd37") ||
        !load(dir,"bonsai.ptq",data[2]+G,GROUPS*28,
        "f5625703470a1e217ca7786c6ef752d7828e1e589b2b17dd40e2b10bdac0fcd4") ||
        !load(dir,"expected.bin",gold,1024,"2e7c0926c8a373fe11d176f2314fb2098e444ee6361e52567d8aeae55c460b83")) return 0;
    for (unsigned i=0;i<GROUPS;i++)
        if (data[2][G+28*i+27]>=0x7c) return 0;
    if (j.llvm) {
        unsigned char pairs[1024];
        memcpy(pairs,gold,sizeof(pairs));
        memset(gold,0,sizeof(gold));
        for (unsigned r=0;r<32;r++) memcpy(gold+64*r,pairs+64*(r/2)+4*(r%2),4);
        if (!hash_ok(gold,2048,"d448876e7eb78150be40ede6679b3c9c659675f8d7e6784bcb957f00925cf15d")) return 0;
    }
    return 1;
}
static int identity(void) {
    return j.sdk.check(j.sdk.user,1,j.sdk.generation,j.sdk.stream);
}
static int setup(void *user,uint32_t stage,uint64_t x,uint64_t w,uint64_t y) {
    if (stage || user!=j.sdk.user || !j.fn || j.iteration>=j.limit || j.submissions!=j.iteration ||
        x!=j.base[1] || w!=j.base[2] || y!=j.base[3] || identity()) return K2RT_INVALID;
    int rc=xpu_launch_config(4,16,(XPUStream)(uintptr_t)j.sdk.stream);
    for (unsigned i=0;i<3 && !rc;i++) rc=xpu_launch_argument_set(&j.ptr[i+1],8,8*i);
    return rc;
}
static int launch(void *user,uint32_t stage) {
    if (stage || user!=j.sdk.user || !j.fn || j.iteration>=j.limit || j.submissions!=j.iteration || identity()) return K2RT_INVALID;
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
    if (j.limit) { j.sdk.setup=setup; j.sdk.launch=launch; }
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
        if (i==3) memcpy(result[j.iteration],got+G,j.ybytes);
        if (memcmp(data[i],got,n)) {
            fprintf(stderr,"mismatch slot=%u after=%d\n",i,after);
            return K2RT_FAILED;
        }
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
    TRY(readback(false));
    TRY(identity());
    TRY(xpu_create_cl_func(&j.fn,j.ptr[0],j.len[0]-2*G,0,6,0,j.entry,true));
    if (!j.fn) return K2RT_BACKEND;
    TRY(identity());
    if (!j.limit) return 0;
    /* dispatch.v1 validates whole allocations. setup rechecks each base
       and substitutes only its immutable, previously validated +64 view. */
    const k2rt_binding_v1 b={j.len[1],j.len[2],j.len[3],j.len[0],j.base[0]};
    TRY(j.op.bind(j.ctx,j.id[1],j.id[2],j.id[3],j.id[0],&b));
    for (j.iteration=0;j.iteration<j.limit;j.iteration++) {
        if (j.iteration) {
            memset(data[3]+G,0xcc+j.iteration,j.ybytes);
            TRY(j.buf.upload(j.ctx,j.id[3],0,data[3],j.len[3]));
            TRY(readback(false));
        }
        TRY(j.op.run(j.ctx,j.id[1],j.id[2],j.id[3],j.id[0]));
        memcpy(data[3]+G,gold,j.ybytes);
        TRY(readback(true));
    }
    return identity();
}
static int report(void) {
    FILE *f=fopen("y.bin","wbx");
    if (!f) return 1;
    int ok=1;
    for (unsigned i=0;i<(j.limit?j.limit:1);i++)
        if (fwrite(result[i],1,j.ybytes,f)!=j.ybytes) ok=0;
    if (fclose(f) || !ok) return 1;
    f=fopen("receipt.json","wx");
    if (!f) return 1;
    fprintf(f,"{\"mode\":\"%s\",\"kind\":\"%s\",\"entry\":\"%s\",\"pd\":1,"
              "\"generation\":%" PRIu64 ",\"stream\":%" PRIu64 ",\"handle\":%" PRIuPTR ","
              "\"submissions\":%u,\"consumed\":1,\"readback_passes\":%u,"
              "\"bases\":[",j.mode,j.llvm?"llvm":"ptq",j.entry,
              j.sdk.generation,j.sdk.stream,(uintptr_t)j.fn,j.submissions,j.limit?2*j.limit:1);
    for (unsigned i=0;i<4;i++) fprintf(f,"%s%" PRIu64,i?",":"",j.base[i]);
    fprintf(f,"],\"payloads\":[");
    for (unsigned i=0;i<4;i++) fprintf(f,"%s%" PRIu64,i?",":"",j.ptr[i]);
    fprintf(f,"],\"physical\":[");
    for (unsigned i=0;i<4;i++) fprintf(f,"%s%" PRIu64,i?",":"",j.len[i]);
    fprintf(f,"]}\n");
    ok=!ferror(f);
    if (fclose(f) || !ok) return 1;
    if (j.limit) for (unsigned r=0;r<32;r++) {
        float a,b;
        unsigned offset=j.llvm?64*r:64*(r/2)+4*(r%2);
        memcpy(&a,result[j.limit-1]+offset,4);
        memcpy(&b,gold+offset,4);
        printf("row=%u actual=%.9g reference=%.9g\n",r,a,b);
    }
    printf("PASS pd=1 kind=%s binds=1 launches=%u allocations=4 frees=4 guards=8\n",
           j.llvm?"llvm":"ptq",j.submissions);
    return 0;
}
int main(int argc,char **argv) {
    umask(077);
    if (argc!=3 || (strcmp(argv[1],"audit") && strcmp(argv[1],"run") && strcmp(argv[1],"warm")) ||
        (strcmp(argv[2],"ptq") && strcmp(argv[2],"llvm"))) return 2;
    j.llvm=!strcmp(argv[2],"llvm");
    j.mode=argv[1];
    j.limit=!strcmp(j.mode,"warm")?WARM:!strcmp(j.mode,"run");
    if (!prepare(argv[0])) return 3;
    int rc=open_owner();
    if (rc || !j.ctx) {fprintf(stderr,"open=%d\n",rc);return 4;}
    rc=process();
    k2rt_state_v1 s={0};
    int drain=0;
    if (rc && !j.buf.query(j.ctx,&s) && s.channel) drain=j.buf.drain(j.ctx);
    int close=j.buf.close(&j.ctx,&s);
    if (rc || drain || close || j.ctx || !s.consumed || s.failed || s.primary ||
        s.channel || s.ambiguous || s.drain_error || s.release_error || s.release_mask ||
        s.pd!=1 || s.stream!=j.sdk.stream || s.generation!=j.sdk.generation ||
        j.submissions!=j.limit) {
        fprintf(stderr,"rc=%d drain=%d close=%d consumed=%u channel=%u ambiguous=%u primary=%d release=%d mask=%u\n",
                rc,drain,close,s.consumed,s.channel,s.ambiguous,s.primary,s.release_error,s.release_mask);
        return 5;
    }
    return report();
}
