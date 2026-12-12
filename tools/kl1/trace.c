/* Diagnostic-only GNU ld --wrap probes, for a single caller thread. */
#define _POSIX_C_SOURCE 200809L
#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <xpu/runtime.h>
typedef struct { const char *op; uint64_t start, finish, a, b, c; int rc; } record;
static record events[1024];
static size_t used;
static uint64_t now_ns(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) return 0;
    return (uint64_t)t.tv_sec * 1000000000 + (uint64_t)t.tv_nsec;
}
static int log_call(const char *op, uint64_t start, int rc, uint64_t a, uint64_t b, uint64_t c) {
    uint64_t finish = now_ns();
    if (used < sizeof(events)/sizeof(events[0])) events[used++] = (record){op,start,finish,a,b,c,rc};
    return rc;
}
__attribute__((destructor)) static void commit(void) {
    FILE *f = fopen("xre.csv", "wx");
    if (!f) return;
    fprintf(f, "op,start_ns,end_ns,rc,a,b,c\n");
    for (size_t i = 0; i < used; ++i) {
        const record *r = &events[i];
        fprintf(f, "%s,%" PRIu64 ",%" PRIu64 ",%d,%" PRIu64 ",%" PRIu64 ",%" PRIu64 "\n",
                r->op,r->start,r->finish,r->rc,r->a,r->b,r->c);
    }
    fclose(f);
}
#define REAL(name) extern __typeof__(xpu_##name) __real_xpu_##name
REAL(memcpy); REAL(launch_config); REAL(launch_argument_set); REAL(launch_async); REAL(wait);
REAL(malloc); REAL(free); REAL(set_device); REAL(stream_create); REAL(stream_destroy);
REAL(create_cl_func);
int __wrap_xpu_create_cl_func(XPUFunc *p, uint64_t code, uint32_t n, uint32_t pc,
                              uint32_t words, uint64_t hash, const char *name, bool on) {
    uint64_t start = now_ns();
    int rc = __real_xpu_create_cl_func(p,code,n,pc,words,hash,name,on);
    return log_call("bind",start,rc,code,n,rc ? 0 : (uintptr_t)*p);
}
int __wrap_xpu_memcpy(void *dst, const void *src, uint64_t bytes, XPUMemcpyKind kind) {
    uint64_t start = now_ns();
    int rc = __real_xpu_memcpy(dst, src, bytes, kind);
    return log_call(kind == XPU_HOST_TO_DEVICE ? "H2D" : kind == XPU_DEVICE_TO_HOST ? "D2H" : "other",
                    start, rc, bytes, (uintptr_t)(kind == XPU_HOST_TO_DEVICE ? dst : src), 0);
}
int __wrap_xpu_malloc(void **ptr, uint64_t bytes, XPUMemoryKind kind) {
    uint64_t start = now_ns();
    int rc = __real_xpu_malloc(ptr, bytes, kind);
    return log_call("alloc", start, rc, bytes, rc ? 0 : (uintptr_t)*ptr, kind);
}
int __wrap_xpu_free(void *ptr) {
    uint64_t start = now_ns();
    return log_call("free", start, __real_xpu_free(ptr), (uintptr_t)ptr, 0, 0);
}
int __wrap_xpu_set_device(int pd) {
    uint64_t start = now_ns();
    return log_call("device", start, __real_xpu_set_device(pd), pd, 0, 0);
}
int __wrap_xpu_stream_create(XPUStream *s) {
    uint64_t start = now_ns();
    int rc = __real_xpu_stream_create(s);
    return log_call("create", start, rc, rc ? 0 : (uintptr_t)*s, 0, 0);
}
int __wrap_xpu_stream_destroy(XPUStream s) {
    uint64_t start = now_ns();
    return log_call("destroy", start, __real_xpu_stream_destroy(s), (uintptr_t)s, 0, 0);
}
int __wrap_xpu_launch_config(int clusters, int cores, XPUStream stream) {
    uint64_t start = now_ns();
    return log_call("config", start, __real_xpu_launch_config(clusters, cores, stream),
                    clusters, cores, (uintptr_t)stream);
}
int __wrap_xpu_launch_argument_set(const void *arg, size_t size, size_t offset) {
    uint64_t value = 0;
    if (size == sizeof(value)) memcpy(&value, arg, size);
    uint64_t start = now_ns();
    return log_call("arg", start, __real_xpu_launch_argument_set(arg, size, offset), size, offset, value);
}
int __wrap_xpu_launch_async(XPUFunc function) {
    uint64_t start = now_ns();
    return log_call("launch", start, __real_xpu_launch_async(function), (uintptr_t)function, 0, 0);
}
int __wrap_xpu_wait(XPUStream stream) {
    uint64_t start = now_ns();
    return log_call("wait", start, __real_xpu_wait(stream), (uintptr_t)stream, 0, 0);
}
