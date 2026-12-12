/* CPU-only callbacks for the existing Rust queue ABI. No device loader is linked. */
#include "k2rt_queue.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { GUARD = 64, SLOTS = 7 };
static const size_t lengths[SLOTS] = {64, 4160, 64, 2048, 128, 512, 384};
void q1(void *, void *, void *);
void q2(void *, void *, void *);

struct cpu {
    unsigned char *buffers[SLOTS];
    uint64_t sizes[SLOTS], live, peak, upload_bytes, download_bytes;
    uint64_t arguments[3];
    unsigned launches, waits, upload_waits, frees, destroys;
};

static int32_t identity(void *ptr, uint32_t pd, uint64_t gen, uint64_t stream) {
    return ptr && pd == 1 && gen == 17 && stream == 23 ? 0 : 1;
}

static int32_t allocate(void *ptr, uint32_t slot, uint64_t bytes, uint64_t *base) {
    struct cpu *m = ptr;
    if (slot >= SLOTS || m->buffers[slot] || bytes != lengths[slot] + (slot < 5 ? 2 * GUARD : 0))
        return 1;
    unsigned char *p = aligned_alloc(GUARD, (bytes + GUARD - 1) / GUARD * GUARD);
    if (!p) return 1;
    m->buffers[slot] = p;
    m->sizes[slot] = bytes;
    m->live += bytes;
    if (m->live > m->peak) m->peak = m->live;
    *base = (uintptr_t)p;
    return 0;
}

static int32_t release(void *ptr, uint32_t slot, uint64_t base) {
    struct cpu *m = ptr;
    if (slot >= SLOTS || !m->buffers[slot] || (uintptr_t)m->buffers[slot] != base) return 1;
    free(m->buffers[slot]);
    m->buffers[slot] = NULL;
    m->live -= m->sizes[slot];
    m->sizes[slot] = 0;
    ++m->frees;
    return 0;
}

static int contains(struct cpu *m, uint64_t address, uint64_t bytes) {
    for (unsigned slot = 0; slot < SLOTS; ++slot) {
        uintptr_t start = (uintptr_t)m->buffers[slot];
        if (start && address >= start && bytes <= m->sizes[slot] && address - start <= m->sizes[slot] - bytes)
            return 1;
    }
    return 0;
}

static int32_t upload(void *ptr, uint64_t address, const void *host, uint64_t bytes) {
    struct cpu *m = ptr;
    if (!contains(m, address, bytes)) return 1;
    memcpy((void *)(uintptr_t)address, host, bytes);
    m->upload_bytes += bytes;
    return 0;
}

static int32_t download(void *ptr, uint64_t address, void *host, uint64_t bytes) {
    struct cpu *m = ptr;
    if (!contains(m, address, bytes)) return 1;
    memcpy(host, (const void *)(uintptr_t)address, bytes);
    m->download_bytes += bytes;
    return 0;
}

static int32_t setup(void *ptr, uint32_t stage, uint64_t x, uint64_t w, uint64_t y) {
    struct cpu *m = ptr;
    if (stage > 1 || m->launches != stage ||
        x != (uintptr_t)m->buffers[2 * stage] + GUARD ||
        w != (uintptr_t)m->buffers[2 * stage + 1] + GUARD ||
        y != (uintptr_t)m->buffers[2 * stage + 2] + GUARD) return 1;
    m->arguments[0] = x;
    m->arguments[1] = w;
    m->arguments[2] = y;
    return 0;
}

static int32_t launch(void *ptr, uint32_t stage) {
    struct cpu *m = ptr;
    if (stage > 1 || m->launches != stage) return 1;
    (stage ? q2 : q1)((void *)(uintptr_t)m->arguments[0], (void *)(uintptr_t)m->arguments[1],
                      (void *)(uintptr_t)m->arguments[2]);
    ++m->launches;
    return 0;
}

static int32_t wait_for(void *ptr, uint32_t channel) {
    struct cpu *m = ptr;
    if (channel == K2RT_UPLOAD && !m->launches) {
        ++m->upload_waits;
    } else if (channel == K2RT_STREAM && m->launches == 2) {
        ++m->waits;
    } else {
        return 1;
    }
    return 0;
}

static int32_t destroy(void *ptr) {
    struct cpu *m = ptr;
    ++m->destroys;
    return m->live ? 1 : 0;
}

static int read_blob(const char *path, void *dst, size_t n) {
    FILE *f = fopen(path, "rb");
    if (!f) return 1;
    int bad = fread(dst, 1, n, f) != n || fgetc(f) != EOF || ferror(f);
    return fclose(f) || bad;
}

static int write_blob(const char *path, const void *src, size_t n) {
    FILE *f = fopen(path, "wbx");
    if (!f) return 1;
    int bad = fwrite(src, 1, n, f) != n;
    return fclose(f) || bad;
}

int main(int argc, char **argv) {
    if (argc != 7) return 2;
    unsigned char data[SLOTS][4288];
    memset(data, 0xa5, sizeof(data));
    memset(data[5], 0, lengths[5]);  /* ABI-only placeholder, never interpreted as machine code. */
    memset(data[6], 0, lengths[6]);
    if (read_blob(argv[1], data[0]+GUARD, 64) || read_blob(argv[2], data[1]+GUARD, 4096) ||
        read_blob(argv[3], data[1]+GUARD+4096, 64) || read_blob(argv[4], data[3]+GUARD, 2048))
        return 2;
    for (unsigned i = 0; i < 64; ++i)
        if (data[1][GUARD+4096+i] < 4 || data[1][GUARD+4096+i] > 12) return 2;
    struct cpu m = {0};
    k2rt_backend_v1 backend = {1,sizeof(backend),1,0,17,23,&m,identity,allocate,release,upload,
                                setup,launch,wait_for,download,destroy};
    k2rt_api_v1 api = {0};
    k2rt_queue_api_v1 queue = {0};
    const k2rt_request request = {1,0,0,0,sizeof(api)}, queue_request = {1,0,0,0,sizeof(queue)};
    uint32_t written = 0;
    if (k2rt_q_get_api(&request, &api, &written) || written != sizeof(api) ||
        k2rt_queue_get_api(&queue_request, &queue, &written) || written != sizeof(queue)) return 3;
    k2rt_context *ctx = NULL;
    k2rt_state_v1 state = {0};
    if (api.open(&backend, &ctx)) return 3;
    uint64_t slots[SLOTS] = {0};
    int status = 0;
    for (unsigned i = 0; i < SLOTS && !status; ++i) {
        status = api.alloc(ctx, i, lengths[i], &slots[i]);
        if (!status) status = api.upload(ctx, i, data[i], lengths[i] + (i < 5 ? 2 * GUARD : 0));
    }
    if (!status) status = api.wait(ctx);
    k2rt_queue_command_v1 command = {ctx,K2RT_QUEUE_GRAPH,0,{slots[0],slots[1],slots[2],slots[3],slots[4]}};
    k2rt_queue_ticket_v1 ticket = {0};
    if (!status) status = queue.submit(ctx, &command, 1, &ticket);
    if (!status) status = queue.wait(ctx, &ticket);
    unsigned char hidden[192], scores[256];
    if (!status) status = api.download(ctx, 2, 0, hidden, sizeof(hidden));
    if (!status) status = api.download(ctx, 4, 0, scores, sizeof(scores));
    if (status) (void)api.drain(ctx);
    int closed = api.close(&ctx, &state);
    if (status || closed || ctx || ticket.through != 2 || state.consumed != 1 || state.release_mask ||
        m.live || m.launches != 2 || m.waits != 1 || m.upload_waits != 1 || m.frees != SLOTS || m.destroys != 1)
        return 4;
    if (memcmp(hidden, data[2], GUARD) || memcmp(hidden+128, data[2]+128, GUARD) ||
        memcmp(scores, data[4], GUARD) || memcmp(scores+192, data[4]+192, GUARD))
        return 5;
    if (write_blob(argv[5], hidden+GUARD, 64) || write_blob(argv[6], scores+GUARD, 128)) return 5;
    printf("{\"execution\":\"Rust queue v1 and CPU-only callbacks\",\"simulated_launches\":%u,"
           "\"simulated_compute_waits\":%u,\"simulated_upload_waits\":%u,\"simulated_alloc_peak_bytes\":%" PRIu64
           ",\"simulated_upload_bytes\":%" PRIu64 ",\"simulated_readback_with_guards_bytes\":%" PRIu64
           ",\"frees\":%u,\"destroys\":%u,\"ticket_launches\":%u}\n",
           m.launches,m.waits,m.upload_waits,m.peak,m.upload_bytes,m.download_bytes,m.frees,m.destroys,ticket.through);
    return 0;
}
