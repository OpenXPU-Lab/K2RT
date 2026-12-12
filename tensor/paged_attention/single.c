/* Adapted from tensor/packed/host. Single-shot PD0 harness. Rust owns every whole allocation.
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
enum { G=64, X=55360, W=36928, Y=196608, MAX=Y+128 };
static struct {
    k2rt_backend_v1 sdk;
    k2rt_context *ctx;
    k2rt_buffer_api_v1 buf;
    k2rt_dispatch_api_v1 op;
    uint64_t id[4],base[4],ptr[4],len[4];
    XPUFunc fn;
    unsigned submissions;
    bool execute;
    const char *entry;
} j;
static unsigned char data[4][MAX], got[MAX], gold[Y], result[Y];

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
    unsigned raw=4812;
    j.entry="k2rt_paged_q8";
    j.len[0]=((raw+63)&~63u)+2*G;
    j.len[1]=X+2*G;
    j.len[2]=W+2*G;
    j.len[3]=Y+2*G;
    for (unsigned i=0;i<4;i++) {
        memset(data[i],0x80+i,G);
        memset(data[i]+j.len[i]-G,0x20+i,G);
    }
    memset(data[3]+G,0xcc,Y);
    return load(dir,"attention.bin",data[0]+G,raw,"f5991f0ef68da6ee699562cfcee13e9db82c7985972af575bb50b8975c827428") &&
           hash_ok(data[0]+G,j.len[0]-2*G,"84de7f5c0ed1660ed9743db8563407711746796e6149fb5034ce9e82a0fcca40") &&
           load(dir,"request.bin",data[1]+G,X,"03518a108998f4d4efb6db7a532eb117b1c8d22b1ef882d05067cf37da987dc7") &&
           load(dir,"arena.bin",data[2]+G,W,"4723678fc955d4ba71cb4a89a0996d025235762f4ca01a74e908f72a7fa68d3f") &&
           load(dir,"result.bin",gold,Y,"c04ecbdb474f0374b1d60c611c9b649056e9380b337fc7266ddd12551844094c");
}
static int identity(void) {
    return j.sdk.check(j.sdk.user,0,j.sdk.generation,j.sdk.stream);
}
static int setup(void *user,uint32_t stage,uint64_t x,uint64_t w,uint64_t y) {
    if (stage || user!=j.sdk.user || !j.fn || !j.execute || j.submissions ||
        x!=j.base[1] || w!=j.base[2] || y!=j.base[3] || identity()) return K2RT_INVALID;
    int rc=xpu_launch_config(4,16,(XPUStream)(uintptr_t)j.sdk.stream);
    for (unsigned i=0;i<3 && !rc;i++) rc=xpu_launch_argument_set(&j.ptr[i+1],8,8*i);
    return rc;
}
static int launch(void *user,uint32_t stage) {
    if (stage || user!=j.sdk.user || !j.fn || !j.execute || j.submissions || identity()) return K2RT_INVALID;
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
static int readback(bool after) {
    for (unsigned i=0;i<4;i++) {
        uint64_t n=j.len[i];
        for (unsigned k=0;k<n;k++) got[k]=(unsigned char)~data[i][k];
        TRY(j.buf.download(j.ctx,j.id[i],0,got,n));
        if (i==3) memcpy(result,got+G,Y);
        if (memcmp(data[i],got,n)) {
            if (i==3 && after) {
                FILE *failed=fopen("mismatch.bin","wbx");
                if (failed) { fwrite(result,1,Y,failed); fclose(failed); }
            }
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
    if (!j.execute) return 0;
    /* dispatch.v1 validates whole allocations. setup rechecks each base
       and substitutes only its immutable, previously validated +64 view. */
    const k2rt_binding_v1 b={j.len[1],j.len[2],j.len[3],j.len[0],j.base[0]};
    TRY(j.op.bind(j.ctx,j.id[1],j.id[2],j.id[3],j.id[0],&b));
    TRY(j.op.run(j.ctx,j.id[1],j.id[2],j.id[3],j.id[0]));
    memcpy(data[3]+G,gold,Y);
    return readback(true);
}
static int report(void) {
    FILE *f=fopen("y.bin","wbx");
    if (!f) return 1;
    int ok=fwrite(result,1,Y,f)==Y;
    if (fclose(f) || !ok) return 1;
    f=fopen("receipt.json","wx");
    if (!f) return 1;
    fprintf(f,"{\"mode\":\"%s\",\"kind\":\"%s\",\"entry\":\"%s\",\"pd\":0,"
              "\"generation\":%" PRIu64 ",\"stream\":%" PRIu64 ",\"handle\":%" PRIuPTR ","
              "\"submissions\":%u,\"consumed\":1,\"readback_passes\":%u,"
              "\"bases\":[",j.execute?"run":"audit","q8",j.entry,
              j.sdk.generation,j.sdk.stream,(uintptr_t)j.fn,j.submissions,1+j.execute);
    for (unsigned i=0;i<4;i++) fprintf(f,"%s%" PRIu64,i?",":"",j.base[i]);
    fprintf(f,"],\"payloads\":[");
    for (unsigned i=0;i<4;i++) fprintf(f,"%s%" PRIu64,i?",":"",j.ptr[i]);
    fprintf(f,"],\"physical\":[");
    for (unsigned i=0;i<4;i++) fprintf(f,"%s%" PRIu64,i?",":"",j.len[i]);
    fprintf(f,"]}\n");
    ok=!ferror(f);
    if (fclose(f) || !ok) return 1;
    printf("PASS pd=0 kind=%s binds=1 launches=%u allocations=4 frees=4 guards=8\n",
           "q8",j.submissions);
    return 0;
}
int main(int argc,char **argv) {
    umask(077);
    if (argc!=3 || (strcmp(argv[1],"audit") && strcmp(argv[1],"run")) ||
        strcmp(argv[2],"q8")) return 2;
    j.execute=!strcmp(argv[1],"run");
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
        s.pd!=0 || s.stream!=j.sdk.stream || s.generation!=j.sdk.generation ||
        j.submissions!=(unsigned)j.execute) {
        fprintf(stderr,"rc=%d drain=%d close=%d consumed=%u channel=%u ambiguous=%u primary=%d release=%d mask=%u\n",
                rc,drain,close,s.consumed,s.channel,s.ambiguous,s.primary,s.release_error,s.release_mask);
        return 5;
    }
    return report();
}
