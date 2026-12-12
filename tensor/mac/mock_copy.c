/* Host-only substitute for the isolated transfer test. */
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <xpu/runtime.h>
static int token,live;
static int fault(const char *s) {const char *f=getenv("COPY_FAULT");return f && !strcmp(s,f);}
int xpu_set_device(int p) {assert(p==1);return 0;}
int xpu_current_device(int *p) {*p=1;return 0;}
int xpu_device_get_attr(uint64_t *v,XPUDeviceAttr a,int pd) {
    assert(pd==1); *v=a==XPUATTR_PCI_ADDRESS?0x100:0; return 0;
}
int xpu_stream_create(XPUStream *p) {*p=&token;return 0;}
int xpu_stream_destroy(XPUStream p) {assert(p==&token && live==0);return 0;}
int xpu_malloc(void **p,uint64_t n,XPUMemoryKind k) {
    static const unsigned sizes[]={4224,16512,8320,32896};
    assert(k==XPU_MEM_MAIN && live<4 && n==sizes[live]);
    if (live==1 && fault("alloc")) return 83;
    *p=aligned_alloc(64,n);
    if (!*p) return 1;
    ++live; return 0;
}
int xpu_free(void *p) {assert(live>0);--live;free(p);return fault("release")?87:0;}
int xpu_wait(XPUStream p) {assert(!p);return fault("wait")?84:0;}
int xpu_memcpy(void *dst,const void *src,uint64_t n,XPUMemcpyKind k) {
    assert(k==XPU_HOST_TO_DEVICE || k==XPU_DEVICE_TO_HOST);
    if ((fault("upload") && k==XPU_HOST_TO_DEVICE) || (fault("download") && k==XPU_DEVICE_TO_HOST)) return 85;
    memcpy(dst,src,n);
    if (k==XPU_DEVICE_TO_HOST) {
        uint8_t *d=dst;
        if (fault("guard")) d[n-1]^=1;
        if (fault("tail") && live==1) d[64+4056]^=1;
        if (fault("payload") && live==3) d[64]^=1;
    }
    return 0;
}
