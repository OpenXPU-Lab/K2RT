/* Host-only SDK double for a single rank. No launch symbols. */
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <xpu/runtime.h>

static int current=-1,token,nalloc,nfree,uploads,downloads,waits,pending,created;
static void *base[2];
static int fault(const char *key) {
    const char *s=getenv("K2RT_RANK_FAULT");
    return s && !strcmp(s,key);
}
int xpu_set_device(int pd) { assert(pd==0 || pd==1); current=pd; return 0; }
int xpu_current_device(int *p) {
    *p=(fault("switch") && uploads==1) ? 1-current : current;
    return 0;
}
int xpu_device_get_attr(uint64_t *v,XPUDeviceAttr attr,int pd) {
    assert(pd==current);
    *v=attr==XPUATTR_PCI_ADDRESS ? (fault("pci")?0x200:0x100) : 0;
    return 0;
}
int xpu_stream_create(XPUStream *s) {
    assert(!created); created=1; *s=&token; return 0;
}
int xpu_stream_destroy(XPUStream s) {
    assert(created && s==&token && !pending && nfree==nalloc);
    created=0; return fault("destroy")?71:0;
}
int xpu_malloc(void **p,uint64_t n,XPUMemoryKind k) {
    assert(created && nalloc<2 && n==(64u<<nalloc) && k==XPU_MEM_MAIN);
    if (nalloc==1 && fault("alloc")) return 72;
    *p=base[nalloc++]=aligned_alloc(64,n);
    assert(*p);
    memset(*p,0xa5,n);
    return 0;
}
int xpu_memcpy(void *dst,const void *src,uint64_t n,XPUMemcpyKind k) {
    assert(created && !pending && nalloc==2 && !nfree);
    if (k==XPU_HOST_TO_DEVICE) {
        assert(uploads<2 && dst==base[uploads] && n==(64u<<uploads));
        pending=1;
        if (++uploads==2 && fault("upload")) return 73;
    } else {
        assert(k==XPU_DEVICE_TO_HOST && downloads<2 && src==base[downloads] && n==(64u<<downloads));
        if (++downloads==2 && fault("download")) {pending=1; return 74;}
    }
    memcpy(dst,src,n);
    if (k==XPU_DEVICE_TO_HOST && fault("corrupt")) ((unsigned char*)dst)[0]^=1;
    return 0;
}
int xpu_wait(XPUStream s) {
    assert(!s && pending);
    ++waits;
    if (fault("wait") || (fault("transient") && waits==1)) return 75;
    pending=0;
    return 0;
}
int xpu_free(void *p) {
    assert(!pending && nfree<nalloc && p==base[nalloc-1-nfree]);
    ++nfree;
    if (fault("free") && nfree==1) return 76;
    free(p);
    return 0;
}
__attribute__((destructor)) static void verify(void) {
    if (fault("wait") || fault("upload") || fault("download") || fault("switch"))
        assert(created && pending && !nfree);
    else assert(!created && nfree==nalloc && !pending);
}
