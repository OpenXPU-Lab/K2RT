/* CPU fixture for host-check.sh. This file never enters a device build. */
#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <xpu/runtime.h>
#include <stdlib.h>
#include <string.h>

struct mock_stream { int pd; };
struct mock_func { int pd; const char *name; const void *code; bool sdnn; };
static _Thread_local int device;
static _Thread_local struct mock_stream *selected;
static _Thread_local unsigned char arguments[20];
static _Thread_local int selected_cores;
static struct mock_func *programs[128];
static unsigned created, freed, destroyed, registered, allocated, invalid_frees;
static unsigned uploads, downloads, launch_calls, stream_waits, premature_downloads, pending_compute;
static int injected;
static uintptr_t transfer_host_address;

unsigned mock_count(unsigned i) {
    const unsigned counts[] = {created, freed, destroyed, registered, allocated, invalid_frees,
                               uploads, downloads, launch_calls, stream_waits, premature_downloads};
    return i < sizeof(counts) / sizeof(*counts) ? counts[i] : 0;
}
void mock_fault(int i) { injected = i; }
uintptr_t mock_transfer_host_address(void) { return transfer_host_address; }

int xpu_current_device(int *out) { *out = device; return 0; }
int xpu_set_device(int pd) { device = pd; return 0; }
int xpu_device_get_attr(uint64_t *out, XPUDeviceAttr attr, int pd) {
    if (pd < 0 || pd > 1) return 901;
    if (attr == XPUATTR_PCI_ADDRESS) *out = 0x100;
    else if (attr == XPUATTR_MODEL) *out = 0;
    else return 902;
    return 0;
}
int xpu_stream_create(XPUStream *out) {
    struct mock_stream *s = malloc(sizeof(*s));
    if (!s) return 903;
    s->pd = device;
    *out = s;
    ++created;
    return injected == 4 ? 990 : 0;
}
int xpu_stream_destroy(XPUStream stream) {
    struct mock_stream *s = stream;
    if (s->pd != device) return 904;
    ++destroyed;
    free(s);
    return injected == 5 ? 991 : 0;
}
int xpu_malloc(void **out, uint64_t bytes, XPUMemoryKind kind) {
    const int rc = kind == XPU_MEM_MAIN ? posix_memalign(out, 4096, (size_t)bytes) : 905;
    if (!rc) ++allocated;
    return rc;
}
int xpu_free(void *base) {
    for (unsigned i = 0; i < registered; ++i) {
        if (programs[i]->code != base) continue;
        ++invalid_frees;
        return 995;
    }
    ++freed;
    free(base);
    return injected == 8 ? 996 : 0;
}
int xpu_memcpy(void *dst, const void *src, uint64_t bytes, XPUMemcpyKind kind) {
    if (kind != XPU_HOST_TO_DEVICE && kind != XPU_DEVICE_TO_HOST) return 906;
    transfer_host_address = (uintptr_t)(kind == XPU_HOST_TO_DEVICE ? src : dst);
    if (kind == XPU_HOST_TO_DEVICE) {
        ++uploads;
    } else {
        ++downloads;
        if (pending_compute) ++premature_downloads;
    }
    if (injected == 2 || (injected == 9 && device == 1 && kind == XPU_DEVICE_TO_HOST) ||
        (injected == 10 && device == 1 && kind == XPU_HOST_TO_DEVICE)) return 992;
    memcpy(dst, src, (size_t)bytes);
    return 0;
}
int xpu_memcpy_peer(int dst, void *destination, int src, const void *source, uint64_t bytes) {
    if (device != src || src == dst || !bytes || bytes % 4096) return 907;
    memcpy(destination, source, (size_t)bytes);
    if (getenv("MOCK_CORRUPT_GUARD")) ((unsigned char *)destination)[-1] ^= 1;
    return 0;
}
static int create_function(XPUFunc *out, uint64_t addr, uint32_t bytes, uint32_t pc,
                           uint32_t words, uint64_t hash, const char *name, bool on_xpu, bool sdnn) {
    if (memcmp((void *)(uintptr_t)addr, sdnn ? "sd!!" : "add!", 4) || bytes != 64 || pc || words != 5 || hash || !on_xpu)
        return 908;
    if (registered == sizeof(programs) / sizeof(*programs)) return 909;
    struct mock_func *f = malloc(sizeof(*f));
    if (!f) return 909;
    *f = (struct mock_func){device, name, (const void *)(uintptr_t)addr, sdnn};
    programs[registered++] = f;
    *out = f;
    return injected == 7 ? 997 : 0;
}
int xpu_create_cl_func(XPUFunc *out, uint64_t addr, uint32_t bytes, uint32_t pc,
                       uint32_t words, uint64_t hash, const char *name, bool on_xpu) {
    return create_function(out, addr, bytes, pc, words, hash, name, on_xpu, false);
}
#ifdef K2RT_TEST_SDNN
int xpu_create_sd_func(XPUFunc *out, uint64_t addr, uint32_t bytes, uint32_t pc,
                       uint32_t words, uint64_t hash, const char *name, bool on_xpu) {
    return create_function(out, addr, bytes, pc, words, hash, name, on_xpu, true);
}
#endif
int xpu_launch_config(int clusters, int cores, XPUStream stream) {
    selected = stream;
    selected_cores = cores;
#ifdef K2RT_TEST_SDNN
    const bool valid_cores = cores == 16 || cores == 1;
#else
    const bool valid_cores = cores == 16;
#endif
    return !selected || selected->pd != device || clusters != 4 || !valid_cores ? 910 : 0;
}
int xpu_launch_argument_set(const void *arg, size_t bytes, size_t offset) {
    if (!selected || offset > sizeof(arguments) || bytes > sizeof(arguments) - offset) return 911;
    memcpy(arguments + offset, arg, bytes);
    return 0;
}
int xpu_launch_async(XPUFunc func) {
    const struct mock_func *f = func;
    if (!selected || selected->pd != device || f->pd != device || selected_cores != (f->sdnn ? 1 : 16) ||
        strcmp(f->name, f->sdnn ? "sd_word" : "add_word") || memcmp(f->code, f->sdnn ? "sd!!" : "add!", 4)) return 912;
    uint64_t src, dst;
    uint32_t value, add;
    memcpy(&src, arguments, 8);
    memcpy(&dst, arguments + 8, 8);
    memcpy(&add, arguments + 16, 4);
    memcpy(&value, (void *)(uintptr_t)src, 4);
    value += add;
    memcpy((void *)(uintptr_t)dst, &value, 4);
    ++launch_calls;
    pending_compute |= 1u << device;
    return injected == 1 ? 993 : 0;
}
int xpu_wait(XPUStream stream) {
    const struct mock_stream *s = stream;
    if (s && s->pd != device) return 913;
    const bool failed = (s && injected == 6) || (!s && injected == 3);
    if (s) {
        ++stream_waits;
        if (!failed) pending_compute &= ~(1u << device);
    }
    return failed ? 994 : 0;
}
