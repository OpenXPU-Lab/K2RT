/* CPU fixture for host-check.sh. This file never enters a device build. */
#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <xpu/runtime.h>
#include <stdlib.h>
#include <string.h>

struct mock_command { uint64_t src, dst; uint32_t operand; bool multiply; };
struct mock_stream { int pd; unsigned pending; bool unfinished; struct mock_command commands[64]; };
struct mock_func { int pd; const char *name; const void *code; bool sdnn; };
static _Thread_local int device;
static _Thread_local struct mock_stream *selected;
static _Thread_local unsigned char arguments[88];
static _Thread_local int selected_cores;
static struct mock_func *programs[128];
static unsigned created, freed, destroyed, registered, allocated, invalid_frees;
static unsigned uploads, downloads, launch_calls, stream_waits, premature_downloads;
static unsigned pending_streams[2], most_pending, fail_wait_call, fail_launch_call;
static int injected;
static uintptr_t transfer_host_address;
static bool mixed_fifo;

unsigned mock_count(unsigned i) {
    const unsigned counts[] = {created, freed, destroyed, registered, allocated, invalid_frees,
                               uploads, downloads, launch_calls, stream_waits, premature_downloads,
                               most_pending, pending_streams[0], pending_streams[1]};
    return i < sizeof(counts) / sizeof(*counts) ? counts[i] : 0;
}
void mock_fault(int i) { injected = i; }
void mock_fail_wait_at(unsigned call) { fail_wait_call = call; }
void mock_fail_launch_at(unsigned call) { fail_launch_call = call; }
void mock_mixed_fifo(void) { mixed_fifo = true; }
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
    if (injected == 13 && selected) {
        *out = selected;
        return 0;
    }
    struct mock_stream *s = malloc(sizeof(*s));
    if (!s) return 903;
    s->pd = device;
    s->pending = 0;
    s->unfinished = false;
    *out = s;
    ++created;
    return injected == 4 ? 990 : 0;
}
int xpu_stream_destroy(XPUStream stream) {
    struct mock_stream *s = stream;
    if (s->pd != device || s->pending || s->unfinished) return 904;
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
    if (pending_streams[device]) {
        ++invalid_frees;
        return 995;
    }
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
        if (pending_streams[0] || pending_streams[1]) ++premature_downloads;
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
    if (memcmp((void *)(uintptr_t)addr, sdnn ? "sd!!" : "add!", 4) || bytes != 64 || pc || words != (!strcmp(name, "q414_last_ptr") ? 22u : 5u) || hash || !on_xpu)
        return 908;
    if (injected == 11 && registered) {
        *out = programs[0];
        return 0;
    }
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
    const bool valid_cores = cores == 16 || cores == 1 || cores == 8;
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
static void run_command(const struct mock_command *command) {
    uint32_t value;
    memcpy(&value, (void *)(uintptr_t)command->src, 4);
    value = command->multiply ? value * command->operand : value + command->operand;
    memcpy((void *)(uintptr_t)command->dst, &value, 4);
}
int xpu_launch_async(XPUFunc func) {
    const struct mock_func *f = func;

    if (!strcmp(f->name, "q414_last_ptr")) {
        if (!selected || selected->pd != device || f->pd != device || !f->sdnn || selected_cores != 8) return 915;
        uint64_t src, dst;
        memcpy(&src, arguments, 8); memcpy(&dst, arguments + 80, 8);
        for (unsigned j = 0; j < 11; ++j) {
            uint32_t value;
            memcpy(&value, arguments + 24 + j * 4, 4);
            if (value != j) return 916;
        }
        const struct mock_command command = {.src = src, .dst = dst, .operand = 1};
        run_command(&command);
        ++launch_calls;
        return 0;
    }
    if (!selected || selected->pd != device || f->pd != device || selected_cores != (f->sdnn ? 1 : 16) ||
        (strcmp(f->name, f->sdnn ? "sd_word" : "add_word") && strncmp(f->name, "cap64_", 6)) || memcmp(f->code, f->sdnn ? "sd!!" : "add!", 4)) return 912;
    struct mock_command command = {.multiply = mixed_fifo && f->sdnn};
    memcpy(&command.src, arguments, 8);
    memcpy(&command.dst, arguments + 8, 8);
    memcpy(&command.operand, arguments + 16, 4);
    if (mixed_fifo) {
        if (selected->pending == sizeof(selected->commands) / sizeof(*selected->commands)) return 914;
        selected->commands[selected->pending++] = command;
    } else {
        run_command(&command);
    }
    ++launch_calls;
    if (!selected->unfinished) {
        selected->unfinished = true;
        ++pending_streams[device];
        if (pending_streams[device] > most_pending) most_pending = pending_streams[device];
    }
    return injected == 1 || (injected == 12 && !f->sdnn) || launch_calls == fail_launch_call ? 993 : 0;
}
int xpu_wait(XPUStream stream) {
    struct mock_stream *s = stream;
    if (s && s->pd != device) return 913;
    bool failed = (s && injected == 6) || (!s && injected == 3);
    if (s) {
        ++stream_waits;
        failed |= stream_waits == fail_wait_call;
        if (!failed) {
            for (unsigned i = 0; i < s->pending; ++i) run_command(&s->commands[i]);
            s->pending = 0;
            if (s->unfinished) {
                s->unfinished = false;
                --pending_streams[device];
            }
        }
    }
    return failed ? 994 : 0;
}
