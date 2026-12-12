/* GNU ld --wrap diagnostics for a single copy-only process. */
#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>
#include <xpu/runtime.h>

static FILE *trace;
static int failed;
int rank_trace_open(void) {
    trace=fopen("xre.csv","wx");
    return !trace || fprintf(trace,"op,rc,a,b,c\n")<0;
}
int rank_trace_close(void) { return fclose(trace) || failed; }
static int log_event(const char *name,int rc,uint64_t a,uint64_t b,uint64_t c) {
    if (fprintf(trace,"%s,%d,%" PRIu64 ",%" PRIu64 ",%" PRIu64 "\n",name,rc,a,b,c)<0) failed=1;
    return rc;
}
#define REAL(name) extern __typeof__(xpu_##name) __real_xpu_##name
REAL(set_device); REAL(stream_create); REAL(malloc); REAL(memcpy);
REAL(wait); REAL(free); REAL(stream_destroy);
int __wrap_xpu_set_device(int pd) {
    return log_event("device",__real_xpu_set_device(pd),pd,0,0);
}
int __wrap_xpu_stream_create(XPUStream *s) {
    int rc=__real_xpu_stream_create(s);
    return log_event("create",rc,rc?0:(uintptr_t)*s,0,0);
}
int __wrap_xpu_malloc(void **p,uint64_t n,XPUMemoryKind k) {
    int rc=__real_xpu_malloc(p,n,k);
    return log_event("alloc",rc,n,rc?0:(uintptr_t)*p,k);
}
int __wrap_xpu_memcpy(void *dst,const void *src,uint64_t n,XPUMemcpyKind k) {
    int rc=__real_xpu_memcpy(dst,src,n,k);
    return log_event(k==XPU_HOST_TO_DEVICE?"H2D":k==XPU_DEVICE_TO_HOST?"D2H":"other",
                     rc,n,(uintptr_t)(k==XPU_HOST_TO_DEVICE?dst:src),0);
}
int __wrap_xpu_wait(XPUStream s) { return log_event("wait",__real_xpu_wait(s),(uintptr_t)s,0,0); }
int __wrap_xpu_free(void *p) {
    uintptr_t a=(uintptr_t)p;
    return log_event("free",__real_xpu_free(p),a,0,0);
}
int __wrap_xpu_stream_destroy(XPUStream s) {
    uintptr_t a=(uintptr_t)s;
    return log_event("destroy",__real_xpu_stream_destroy(s),a,0,0);
}
