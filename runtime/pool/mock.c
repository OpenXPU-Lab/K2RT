/* Offline single-PD XRE double. No SDK launches or peer operations. */
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <xpu/runtime.h>
static int current=-1,token,created,allocs,frees,pending,waits,uploaded;
static void *base;
enum { CAP=4<<20 };
static int fault(const char *name) {
    const char *s=getenv("K2RT_POOL_FAULT");
    return s && !strcmp(s,name);
}
int xpu_set_device(int pd) { assert(pd==0 || pd==1); current=pd; return 0; }
int xpu_current_device(int *p) { *p=fault("switch") && uploaded ? 1-current : current; return 0; }
int xpu_device_get_attr(uint64_t *v,XPUDeviceAttr attr,int pd) {
    assert(pd==current);
    *v=attr==XPUATTR_PCI_ADDRESS ? (fault("pci")?0x200:0x100) : 0;
    return 0;
}
int xpu_stream_create(XPUStream *s) { assert(!created); created=1; *s=&token; return 0; }
int xpu_stream_destroy(XPUStream s) {
    assert(created && s==&token && !pending && frees==allocs);
    created=0; return fault("destroy")?71:0;
}
int xpu_malloc(void **p,uint64_t n,XPUMemoryKind k) {
    assert(created && !allocs && n==CAP && k==XPU_MEM_MAIN);
    if (fault("alloc")) return 72;
    *p=base=aligned_alloc(64,n);
    allocs++;
    assert(*p);
    memset(*p,0xa5,n);
    return 0;
}
int xpu_memcpy(void *dst,const void *src,uint64_t n,XPUMemcpyKind k) {
    assert(created && !pending && allocs==1 && !frees && n<=CAP);
    uintptr_t a=(uintptr_t)(k==XPU_HOST_TO_DEVICE?dst:src);
    assert(a>=(uintptr_t)base && a-(uintptr_t)base<=CAP-n);
    if (k==XPU_HOST_TO_DEVICE) {
        pending=1;
        uploaded++;
        if (fault("upload")) return 73;
    } else {
        assert(k==XPU_DEVICE_TO_HOST);
        if (fault("download")) {pending=1; return 74;}
    }
    memcpy(dst,src,n);
    if (k==XPU_DEVICE_TO_HOST && fault("corrupt")) ((unsigned char*)dst)[0]^=1;
    return 0;
}
int xpu_wait(XPUStream s) {
    assert(!s && pending);
    if (++waits==1 && fault("transient")) return 75;
    if (fault("wait")) return 75;
    pending=0;
    return 0;
}
int xpu_free(void *p) {
    assert(!pending && !frees && p==base);
    ++frees;
    if (fault("free")) return 76;
    free(p);
    return 0;
}
__attribute__((destructor)) static void verify(void) {
    if (fault("wait") || fault("upload") || fault("download") || fault("switch"))
        assert(created && pending && !frees);
    else assert(!created && frees==allocs && !pending);
}
