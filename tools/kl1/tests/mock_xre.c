/* CPU-only substitute loaded with LD_LIBRARY_PATH by host.sh. Never stage on a device. */
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <xpu/runtime.h>
#include "qimages.h"
/* Independent test expectations. This file is also compiled by the ORT runner. */
#ifdef K2RT_ROWS16
#define KL1_FIRST_EXTENT 896u
#define KL1_SECOND_EXTENT 832u
#define KL1_FIRST_NAME "k2rt_rows16_q1"
#define KL1_SECOND_NAME "k2rt_rows16_q2"
#else
#define KL1_FIRST_EXTENT 512u
#define KL1_SECOND_EXTENT 384u
#define KL1_FIRST_NAME "k2rt_q1"
#define KL1_SECOND_NAME "k2rt_q2"
#endif

extern void q1(void*,void*,void*);
extern void q2(void*,void*,void*);
static void *args[3],*intermediate;
static int current,token,stage,live,pending,free_error,launched,first_arg,waits;
static bool fault(const char *name) {
    const char *mode=getenv("K2RT_TEST_FAULT");
    return mode && !strcmp(mode,name);
}
int xpu_current_device(int *p) { *p=current; return 0; }
int xpu_set_device(int p) { assert(p==1); current=p; return 0; }
int xpu_device_get_attr(uint64_t *v,XPUDeviceAttr a,int p) {
    assert(p==1); *v=a==XPUATTR_PCI_ADDRESS?0x100:0; return 0;
}
int xpu_stream_create(XPUStream *s) { *s=&token; return 0; }
int xpu_stream_destroy(XPUStream s) { assert(s==&token && !pending); return 0; }
int xpu_malloc(void **dst,uint64_t bytes,XPUMemoryKind k) {
    assert(k==XPU_MEM_MAIN);
    *dst=aligned_alloc(64,(bytes+63)&~UINT64_C(63));
    if (!*dst) return -1;
    memset(*dst,0xa5,(bytes+63)&~UINT64_C(63));
    ++live;
    return 0;
}
int xpu_free(void *dst) {
    assert(!pending && live>0);
    if (fault("free") && !free_error++) return 82;
    --live; free(dst); return 0;
}
int xpu_memcpy(void *dst,const void *src,uint64_t n,XPUMemcpyKind k) {
    assert(!pending && (k==XPU_DEVICE_TO_HOST || k==XPU_HOST_TO_DEVICE));
    if (fault("upload") && k==XPU_HOST_TO_DEVICE) return 83;
    if (fault("download") && k==XPU_DEVICE_TO_HOST) return 84;
    memcpy(dst,src,n);
    if (k==XPU_HOST_TO_DEVICE && n==KL1_SECOND_EXTENT && fault("tail")) ((uint8_t*)dst)[n-1]=1;
    return 0;
}
int xpu_create_cl_func(XPUFunc *p,uint64_t code,uint32_t n,uint32_t pc,uint32_t words,
                       uint64_t hash,const char *name,bool on) {
    assert(code && !pc && words==6 && !hash && on);
    if (fault("bind")) return 81;
    bool first=!strcmp(name,KL1_FIRST_NAME);
    assert(first || !strcmp(name,KL1_SECOND_NAME));
    assert(n==(first?KL1_FIRST_EXTENT:KL1_SECOND_EXTENT) && !(code%64));
    const uint8_t *bytes=(const uint8_t*)(uintptr_t)code;
    unsigned raw=first?sizeof(q1_image):sizeof(q2_image);
    assert(!memcmp(bytes,first?q1_image:q2_image,raw));
    for (unsigned i=raw;i<n;i++) assert(bytes[i]==0);
    *p=(void*)(uintptr_t)(first?1:2); return 0;
}
int xpu_launch_config(int clusters,int cores,XPUStream s) {
    assert(s==&token && clusters==4 && cores==16);
    memset(args,0,sizeof(args)); return 0;
}
int xpu_launch_argument_set(const void *arg,size_t size,size_t offset) {
    assert(size==8 && offset%8==0 && offset<24);
    if (!offset && !stage && fault("first-arg")) {++first_arg; return 79;}
    if (!offset && stage==1 && fault("second-arg")) return 80;
    memcpy(&args[offset/8],arg,8); return 0;
}
int xpu_launch_async(XPUFunc f) {
    assert((uintptr_t)f==(uintptr_t)(stage+1) && args[0] && args[1] && args[2]);
    pending=1; ++launched;
    if (fault("launch")) return 77;
    if (!stage) intermediate=args[2];
    else assert(intermediate==args[0]);
    (stage==0?q1:q2)(args[0],args[1],args[2]);
#ifdef K2RT_ROWS16
    if ((!stage && fault("tmp-padding")) || (stage && fault("y-padding"))) ((uint8_t*)args[2])[1023]=1;
#endif
    if (fault("guard")) ((uint8_t*)args[2])[-1]=0;
    ++stage; return 0;
}
int xpu_wait(XPUStream s) {
    if (!s) { assert(!pending); return 0; }
    assert(s==&token && pending && (stage==2 || fault("second-arg") ||
                                    (stage==1 && fault("allow-partial-wait"))));
    ++waits;
    if (fault("wait")) return 78;
    pending=stage=0;
    return 0;
}
__attribute__((destructor)) static void check(void) {
    if (fault("first-arg")) assert(first_arg==1 && !launched && !waits && !live);
    if (fault("upload")) assert(live==1);
    else if (fault("download")) assert(live==7);
    else if (fault("free")) assert(live==1);
    else if (fault("wait") || fault("launch") || fault("second-arg")) assert(pending && live==7);
    else assert(!pending && !live);
}
