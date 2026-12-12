/* Test-only SDK substitute. The production adapter never links this file. */
#include "mac.h"
#include <assert.h>
#include <stdbool.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <xpu/runtime.h>

static int token, pending, failures, launches, allocations, frees, bad_wait, sdk_calls;
static uint64_t ptrs[3];
static int32_t shape[7];
static int next;
int xpu_current_device(int *v) { *v=1; return 0; }
int xpu_set_device(int v) { assert(v==1); ++sdk_calls; return 0; }
int xpu_device_get_attr(uint64_t *out,XPUDeviceAttr attr,int pd) {
    assert(pd==1);
    *out=attr==XPUATTR_PCI_ADDRESS ? 0x100 : 0;
    return 0;
}
int xpu_stream_create(XPUStream *s) { *s=&token; return 0; }
int xpu_stream_destroy(XPUStream s) { assert(s==&token && !pending); return 0; }
int xpu_malloc(void **p,uint64_t n,XPUMemoryKind k) {
    assert(k==XPU_MEM_MAIN && !(n%64));
    *p=aligned_alloc(64,n);
    ++allocations;
    return *p ? 0 : -1;
}
int xpu_free(void *p) { assert(!pending); free(p); ++frees; return 0; }
int xpu_memcpy(void *d,const void *s,uint64_t n,XPUMemcpyKind k) {
    assert(!pending);
    memcpy(d,s,n);
    if (failures==1 && n==4096 && k==XPU_HOST_TO_DEVICE) ((uint8_t*)d)[4095]=1;
    return 0;
}
int xpu_create_cl_func(XPUFunc *p,uint64_t a,uint32_t n,uint32_t pc,uint32_t w,
        uint64_t h,const char *name,bool live) {
    (void)p; (void)a; (void)n; (void)pc; (void)w; (void)h; (void)name; (void)live;
    abort();
}
int xpu_create_sd_func(XPUFunc *p,uint64_t a,uint32_t n,uint32_t pc,uint32_t w,
        uint64_t h,const char *name,bool live) {
    assert(n==4096 && !pc && !w && !h && live);
    assert(!strcmp(name,"_Z20cdnn_mac_int16_pipe2PfPKsS1_iiiiiii"));
    for (int i=4056;i<4096;i++) assert(!((const uint8_t*)(uintptr_t)a)[i]);
    *p=&token;
    return 0;
}
int xpu_launch_config(int c,int n,XPUStream s) {
    assert(c==4 && n==8 && s==&token);
    next=0;
    return 0;
}
int xpu_launch_argument_set(const void *p,size_t n,size_t off) {
    if (next<3) {
        assert(off==8u*next && n==8);
        memcpy(ptrs+next,p,8);
    } else {
        assert(next<10 && off==24u+4u*(next-3) && n==4);
        memcpy(shape+next-3,p,4);
    }
    ++next;
    return failures==2 ? -25 : 0;
}
int xpu_launch_async(XPUFunc fn) {
    const int32_t expected[]={128,64,64,32,64,64,1};
    assert(fn==&token && next==10 && !memcmp(shape,expected,sizeof(shape)));
    ++launches;
    pending=1;
    if (failures==3) return -35;
    float *y=(float*)(uintptr_t)ptrs[0];
    const int16_t *x=(const int16_t*)(uintptr_t)ptrs[1], *w=(const int16_t*)(uintptr_t)ptrs[2];
    for (int i=0;i<128;i++) for (int j=0;j<64;j++) {
        float v=0;
        for (int k=0;k<64;k++) v+=x[i*64+k]*w[k*64+j];
        y[i*64+j]=v;
    }
    return 0;
}
int xpu_wait(XPUStream s) {
    if (s) {
        assert(s==&token && pending);
        if (bad_wait) return -45;
        pending=0;
    }
    return 0;
}
int main(void) {
    int16_t a[128*64],b[64*64];
    float c[128*64];
    for (unsigned i=0;i<128*64;i++) a[i]=(int)(i*31%255)-127;
    for (unsigned i=0;i<64*64;i++) b[i]=(int)((i*91+i/17)%255)-127;
    k2rt_state_v1 s={0};
#define RUN() k2rt_mac_i16(a,sizeof(a),b,sizeof(b),c,sizeof(c),&s)
    assert(k2rt_mac_i16(a,64,b,sizeof(b),c,sizeof(c),&s)==K2RT_INVALID);
    a[0]=128;
    assert(RUN()==K2RT_UNSUPPORTED && sdk_calls==0);
    a[0]=-127;
    assert(!RUN() && launches==1 && s.consumed && allocations==frees);
    for (int j=0;j<64;j++) for (int i=0;i<128;i++) {
        int64_t sum=0;
        for (int k=63;k>=0;k--) sum+=(int64_t)a[64*i+k]*b[64*k+j];
        assert(c[64*i+j]==(float)sum);
    }
    failures=1;
    assert(RUN()!=0 && launches==1 && s.consumed && allocations==frees);
    failures=2;
    assert(RUN()!=0 && launches==1 && s.consumed && s.primary==-25 && allocations==frees);
    failures=3; bad_wait=1;
    assert(RUN()!=0 && launches==2 && !s.consumed && s.ambiguous && pending);
    assert(k2rt_mac_drain(&s)!=0 && allocations-frees==4);
    assert(RUN()==K2RT_BUSY);
    bad_wait=0;
    assert(!k2rt_mac_drain(&s) && s.consumed && s.primary==-35 && allocations==frees);
    puts("host-only SDNN bridge: 8192/8192 control words, exact ABI, range, tail corruption, setup, launch and drain PASS");
}
