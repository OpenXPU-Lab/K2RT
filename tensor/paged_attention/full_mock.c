/* Test SDK only. Exercise actual kernel bodies using checked CPU transport. */
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <xpu/runtime.h>
extern void emulate_q8(const unsigned *,const unsigned *,float *);
static int token,fn,pending,launched;
static unsigned next,slots,curr;
static void *ptr[4];
static uint64_t size[4],arg[3];
static bool bad(const char *name) { return getenv("PA_FAULT") && !strcmp(getenv("PA_FAULT"),name); }
int xpu_set_device(int pd) { assert(pd==0); return 0; }
int xpu_current_device(int *pd) { *pd=bad("owner") && curr>1 ? 1:0; ++curr; return 0; }
int xpu_device_get_attr(uint64_t *v,XPUDeviceAttr a,int pd) {
    assert(pd==0 && (a==XPUATTR_PCI_ADDRESS || a==XPUATTR_MODEL));
    *v=a==XPUATTR_PCI_ADDRESS ? (bad("pci")?0:0x100):bad("model");
    return 0;
}
int xpu_stream_create(XPUStream *s) { *s=bad("stream")?NULL:&token;return 0; }
int xpu_stream_destroy(XPUStream s) { assert(s==&token && !pending);return bad("destroy"); }
int xpu_malloc(void **out,uint64_t n,XPUMemoryKind k) {
    assert(k==XPU_MEM_MAIN && slots<4 && !(n%64));
    if (bad("alloc") && slots==2) return -31;
    if (!slots && bad("overflow")) *out=(void*)(uintptr_t)(UINT64_MAX-63);
    else if (!slots && bad("misalign")) *out=(void*)(uintptr_t)65;
    else if (!slots && bad("wrap")) *out=(void*)(uintptr_t)0x6ffffffc0ULL;
    else if (slots==1 && bad("overlap")) *out=ptr[0];
    else *out=aligned_alloc(64,n);
    assert(*out);
    ptr[slots]=*out;
    size[slots++]=n;
    return 0;
}
int xpu_free(void *p) {
    assert(!pending);
    if (!bad("overflow") && !bad("misalign") && !bad("wrap")) free(p);
    return bad("free");
}
int xpu_memcpy(void *d,const void *s,uint64_t n,XPUMemcpyKind k) {
    assert(!pending && slots==4);
    int i=0;
    uintptr_t a=(uintptr_t)(k==XPU_HOST_TO_DEVICE?d:s);
    while(i<4 && (a<(uintptr_t)ptr[i] || n>size[i] || a-(uintptr_t)ptr[i]>size[i]-n)) ++i;
    assert(i<4 && !(a%64 || n%64));
    if (k==XPU_HOST_TO_DEVICE && bad("upload")) return -1;
    if (k==XPU_DEVICE_TO_HOST && bad("download")) return -2;
    memcpy(d,s,n);
    if (k==XPU_HOST_TO_DEVICE) {
        unsigned char *p=d;
        if (!i && bad("tail")) p[n-65]^=1;
        if (!i && bad("code")) p[64]^=1;
        if (i==1 && bad("prefix")) p[0]^=1;
        if (i==1 && bad("input")) p[65]^=1;
        if (i==2 && bad("suffix")) p[n-1]^=1;
        if (i==2 && bad("weight")) p[70]^=1;
        if (i==3 && bad("sentinel")) p[64]^=1;
    }
    return 0;
}
int xpu_wait(XPUStream stream) {
    if (!stream) return bad("upload_wait");
    assert(stream==&token && pending);
    if (bad("wait")) return -50;
    pending=0;
    return 0;
}
int xpu_create_cl_func(XPUFunc *f,uint64_t addr,uint32_t n,uint32_t pc,uint32_t words,
                       uint64_t hash,const char *name,bool live) {
    assert(addr==(uintptr_t)ptr[0]+64 && n==size[0]-128 && !pc && words==6 && !hash && live);
    assert(n==4864 && !strcmp(name,"k2rt_paged_q8"));
    assert(size[1]==55488 && size[2]==887808 && size[3]==196736);
    *f=bad("null")?NULL:&fn;
    return bad("bind");
}
int xpu_launch_config(int c,int n,XPUStream s) {
    assert(c==4 && n==16 && s==&token && !next);
    return bad("config");
}
int xpu_launch_argument_set(const void *p,size_t n,size_t off) {
    assert(next<3 && off==next*8 && n==8);
    memcpy(&arg[next],p,n);
    assert(arg[next]==(uintptr_t)ptr[next+1]+64+(next==1?(launched%16)*55488:0));
    next++;
    return bad("arg") && next==2;
}
int xpu_launch_async(XPUFunc f) {
    assert(f==&fn && next==3 && launched<144);
    pending=1;next=0; ++launched;
    if ((bad("late") && launched==83) || bad("launch")) return -51;
    emulate_q8((const unsigned*)arg[0],(const unsigned*)arg[1],(float*)arg[2]);
    if (bad("result")) ((unsigned char*)ptr[3])[64]^=1;
    if (bad("pad")) ((unsigned char*)ptr[3])[127]^=1;
    if (bad("guard")) ((unsigned char*)ptr[3])[0]^=1;
    if (bad("readonly")) ((unsigned char*)ptr[2])[64]^=1;
    return 0;
}
