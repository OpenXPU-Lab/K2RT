#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <xpu/runtime.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#ifndef KL1_PARAMETER_ROOT
#define KL1_PARAMETER_ROOT "/sys/module/kunlun/parameters/"
#endif

enum { GUARD_BYTES = 4096, FIELDS = 2 };
typedef struct {
    int ordinal;
    uint64_t pci, model;
    void *address;
    unsigned char *initial, *observed;
} endpoint;

static bool number(const char *text, uint64_t *out) {
    if (!text[0] || text[0] == '-') return false;
    errno = 0;
    char *tail = NULL;
    uintmax_t n = strtoumax(text, &tail, 0);
    if (errno || *tail || n > UINT64_MAX) return false;
    *out = (uint64_t)n;
    return true;
}

static bool parameter(const char *path, int expected) {
    FILE *f = fopen(path, "r");
    if (!f) return false;
    const int digit = fgetc(f), newline = fgetc(f), end = fgetc(f);
    const bool ok = !ferror(f) && digit == '0' + expected && newline == '\n' && end == EOF;
    return fclose(f) == 0 && ok;
}

static bool route_is(int direct) {
    return parameter(KL1_PARAMETER_ROOT "kl1_p2p_direct", direct) &&
           parameter(KL1_PARAMETER_ROOT "kl1_p2p_stub", 0);
}

static int select_endpoint(const endpoint *e) {
    uint64_t pci = 0, model = 0;
    int current = -1;
    int rc = xpu_device_get_attr(&pci, XPUATTR_PCI_ADDRESS, e->ordinal);
    if (!rc) rc = xpu_device_get_attr(&model, XPUATTR_MODEL, e->ordinal);
    if (rc) return rc;
    if (pci != e->pci || model != e->model) return -1;
    rc = xpu_set_device(e->ordinal);
    if (!rc) rc = xpu_current_device(&current);
    return rc ? rc : (current == e->ordinal ? 0 : -1);
}

static uint64_t stamp(clockid_t clock) {
    struct timespec t;
    if (clock_gettime(clock, &t)) return 0;
    return (uint64_t)t.tv_sec * UINT64_C(1000000000) + (uint64_t)t.tv_nsec;
}

static _Noreturn void hold(const char *stage, int sdk) {
    printf("{\"event\":\"hold\",\"stage\":\"%s\",\"sdk\":%d,\"owner\":%ld}\n",
           stage, sdk, (long)getpid());
    /* Unknown completion leaves every device and host allocation live. */
    for (;;) pause();
}

static int free_endpoint(endpoint *e) {
    if (!e->address) return 0;
    int rc = select_endpoint(e);
    if (rc) return rc;
    void *address = e->address;
    e->address = NULL;
    return xpu_free(address);
}

static void pattern(endpoint *src, endpoint *dst, size_t bytes) {
    memset(src->initial, 0x41, GUARD_BYTES);
    memset(src->initial + GUARD_BYTES + bytes, 0xb2, GUARD_BYTES);
    memset(dst->initial, 0x69, GUARD_BYTES);
    memset(dst->initial + GUARD_BYTES + bytes, 0xd8, GUARD_BYTES);
    uint32_t state = UINT32_C(0x314155f3) ^ (uint32_t)bytes ^ (uint32_t)src->ordinal;
    for (size_t i = 0; i < bytes; ++i) {
        state = state * UINT32_C(1664525) + UINT32_C(1013904223);
        src->initial[GUARD_BYTES + i] = (unsigned char)(state >> 24);
        dst->initial[GUARD_BYTES + i] = (unsigned char)~(state >> 24);
    }
}

static void copy_on(endpoint *e, size_t total, bool upload) {
    int rc = select_endpoint(e);
    if (rc) hold("identity", rc);
    if (upload) rc = xpu_memcpy(e->address, e->initial, total, XPU_HOST_TO_DEVICE);
    else rc = xpu_memcpy(e->observed, e->address, total, XPU_DEVICE_TO_HOST);
    if (rc) hold(upload ? "upload" : "readback", rc);
    rc = xpu_wait(NULL);
    if (rc) hold(upload ? "upload_wait" : "readback_wait", rc);
}

static int run(endpoint eps[FIELDS], unsigned source_pd, size_t bytes, int direct, uint64_t generation) {
    const unsigned destination_pd = 1u - source_pd;
    endpoint *src = &eps[source_pd], *dst = &eps[destination_pd];
    const size_t total = bytes + 2 * GUARD_BYTES;
    int rc = 0;
    for (size_t i = 0; i < FIELDS; ++i) {
        eps[i].initial = malloc(total);
        eps[i].observed = malloc(total);
        if (!eps[i].initial || !eps[i].observed) { rc = 1; goto cleanup; }
    }
    if (!route_is(direct)) { rc = 2; goto cleanup; }
    for (size_t i = 0; i < FIELDS; ++i) {
        if (select_endpoint(&eps[i])) { rc = 3; goto cleanup; }
    }
    for (size_t i = 0; i < FIELDS; ++i) {
        endpoint *e = &eps[i];
        if (select_endpoint(e)) { rc = 3; goto cleanup; }
        const int sdk = xpu_malloc(&e->address, total, XPU_MEM_MAIN);
        if (sdk) {
            if (e->address) hold("allocation_uncertain", sdk);
            printf("{\"event\":\"alloc_failure\",\"pd\":%zu,\"sdk\":%d}\n", i, sdk);
            rc = 4;
            goto cleanup;
        }
        if (!e->address) hold("allocation_null", 0);
        const uintptr_t base = (uintptr_t)e->address;
        if (base % GUARD_BYTES || base > UINTPTR_MAX - total) { rc = 5; goto cleanup; }
    }
    pattern(src, dst, bytes);
    for (size_t i = 0; i < FIELDS; ++i) {
        copy_on(&eps[i], total, true);
        copy_on(&eps[i], total, false);
        if (memcmp(eps[i].observed, eps[i].initial, total)) { rc = 6; goto cleanup; }
    }
    /* A source-scoped request and both default queues are fenced. */
    if (select_endpoint(src) || !route_is(direct)) { rc = 7; goto cleanup; }
    const uint64_t src_address = (uintptr_t)src->address + GUARD_BYTES;
    const uint64_t dst_address = (uintptr_t)dst->address + GUARD_BYTES;
    printf("{\"event\":\"peer_start\",\"owner\":%ld,\"source_ordinal\":%d,\"destination_ordinal\":%d,"
           "\"source_addr\":\"0x%" PRIx64 "\",\"destination_addr\":\"0x%" PRIx64 "\","
           "\"bytes\":%zu,\"direct_requested\":%d}\n", (long)getpid(), src->ordinal, dst->ordinal,
           src_address, dst_address, bytes, direct);
    const uint64_t start_ns = stamp(CLOCK_MONOTONIC);
    const uint64_t timed_start = stamp(CLOCK_MONOTONIC_RAW);
    if (!start_ns || !timed_start) { rc = 8; goto cleanup; }
    const int sdk = xpu_memcpy_peer(dst->ordinal, (void *)(uintptr_t)dst_address,
                                   src->ordinal, (void *)(uintptr_t)src_address, bytes);
    const uint64_t submitted_ns = stamp(CLOCK_MONOTONIC);
    const uint64_t timed_end = stamp(CLOCK_MONOTONIC_RAW);
    printf("{\"event\":\"peer_return\",\"owner\":%ld,\"generation\":%" PRIu64
           ",\"direct_requested\":%d,\"source_pd\":%u,\"destination_pd\":%u,"
           "\"source_ordinal\":%d,\"destination_ordinal\":%d,\"source_addr\":\"0x%" PRIx64
           "\",\"destination_addr\":\"0x%" PRIx64 "\",\"bytes\":%zu,\"sdk\":%d,"
           "\"start_monotonic_ns\":%" PRIu64 ",\"api_return_monotonic_ns\":%" PRIu64
           ",\"peer_api_ns\":%" PRIu64 "}\n", (long)getpid(), generation, direct, source_pd,
           destination_pd, src->ordinal, dst->ordinal, src_address, dst_address, bytes, sdk,
           start_ns, submitted_ns, timed_end > timed_start ? timed_end - timed_start : 0);
    if (sdk || !submitted_ns || timed_end <= timed_start || !route_is(direct)) hold("peer_completion", sdk);
    if (direct) {
        char instruction[32];
        if (!fgets(instruction, sizeof(instruction), stdin) || strcmp(instruction, "release\n"))
            hold("driver_route_unproven", 0);
    }
    for (size_t i = 0; i < FIELDS; ++i) {
        const int identity = select_endpoint(&eps[i]);
        if (identity) hold("post_peer_identity", identity);
        const int wait = xpu_wait(NULL);
        if (wait) hold("post_peer_wait", wait);
    }
    const uint64_t completed_ns = stamp(CLOCK_MONOTONIC);
    if (!completed_ns || completed_ns < submitted_ns || !route_is(direct)) hold("post_peer_route", 0);
    copy_on(src, total, false);
    copy_on(dst, total, false);
    const bool src_valid = !memcmp(src->initial, src->observed, total);
    const bool dst_payload = !memcmp(src->initial + GUARD_BYTES, dst->observed + GUARD_BYTES, bytes);
    const bool dst_guards = !memcmp(dst->initial, dst->observed, GUARD_BYTES) &&
        !memcmp(dst->initial + GUARD_BYTES + bytes, dst->observed + GUARD_BYTES + bytes, GUARD_BYTES);
    printf("{\"event\":\"verified\",\"owner\":%ld,\"source_all_bytes\":%s,\"destination_payload\":%s,"
           "\"destination_guards\":%s,\"guard_bytes_each\":%u,\"completed_monotonic_ns\":%" PRIu64 "}\n",
           (long)getpid(), src_valid ? "true" : "false", dst_payload ? "true" : "false",
           dst_guards ? "true" : "false", GUARD_BYTES, completed_ns);
    if (!src_valid || !dst_payload || !dst_guards) hold("guard_or_payload", 0);
cleanup:
    for (size_t i = 0; i < FIELDS; ++i) {
        const int release = free_endpoint(&eps[i]);
        if (release) hold("release_uncertain", release);
        free(eps[i].initial);
        free(eps[i].observed);
    }
    printf("{\"event\":\"exit\",\"owner\":%ld,\"status\":%d}\n", (long)getpid(), rc);
    return rc;
}

int main(int argc, char **argv) {
    if (setvbuf(stdout, NULL, _IOLBF, 0)) return 2;
    uint64_t arg[10] = {0};
    if (argc == 11) {
        for (size_t i = 0; i < sizeof(arg) / sizeof(arg[0]); ++i) {
            if (!number(argv[i + 1], &arg[i])) return 2;
        }
        if (arg[0] <= 1 && arg[1] <= 1 && arg[2] &&
            (arg[3] == 4096 || arg[3] == 65536 || arg[3] == 1048576 || arg[3] == 8388608) &&
            arg[4] <= INT_MAX && arg[7] <= INT_MAX && arg[4] != arg[7] && arg[5] <= UINT32_MAX &&
            arg[5] == arg[8] && arg[6] == arg[9]) {
            endpoint eps[FIELDS] = {
                {.ordinal = (int)arg[4], .pci = arg[5], .model = arg[6]},
                {.ordinal = (int)arg[7], .pci = arg[8], .model = arg[9]}
            };
            return run(eps, (unsigned)arg[1], (size_t)arg[3], (int)arg[0], arg[2]);
        }
    }
    fprintf(stderr, "usage: peer-case DIRECT SRC_PD GENERATION BYTES PD0_ORD PD0_PCI PD0_MODEL PD1_ORD PD1_PCI PD1_MODEL\n");
    return 2;
}
