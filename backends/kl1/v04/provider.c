#define _GNU_SOURCE
#include "provider.h"
#ifdef K2RT_ENABLE_XDNN_MATRIX
#include "../../../tensor/kl1_matrix/matrix_c.h"
#endif
#include "../v03/archived_owner.h"
#include "../../../runtime/admission/image_admission.h"
#include <dlfcn.h>
#include <limits.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

#if defined(K2RT_ENABLE_DIRECT15) && defined(K2RT_ENABLE_DIRECT16)
#error Select one experimental Direct transport protocol
#endif

_Static_assert(sizeof(uintptr_t) == 8 && sizeof(int) == 4, "XRE host ABI");
_Static_assert((int)K2RT_V04_PDS == (int)K2RT_V03_PDS, "archived owner domain ABI");
#if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error KL1 argument scalars require a little-endian host
#endif

enum { BUFFER_SLOTS = 32, COPY_CHUNK = 1024 * 1024, CODE_ALIGN = 64 };
enum { RESIDENT_BYTES = 16 * 1024 * 1024, RESIDENT_NAME = 255 };

typedef struct { uint64_t id, base, bytes; } buffer;
typedef struct {
    uint64_t id;
    XPUFunc function;
    char *symbol;
    uint32_t clusters, cores, arg_count;
    uint8_t kinds[K2RT_V04_ARGS];
} kernel;
typedef struct {
    XPUFunc function;
    char *symbol;
    char sha256[65];
    size_t bytes;
    bool sdnn;
    uint32_t pc, clusters, cores, arg_count;
    uint8_t kinds[K2RT_V04_ARGS];
} resident_image;
typedef struct {
    k2rt_v03_archived_owner adapter;
    k2rt_context *image_owner;
    XPUStream stream;
    size_t count, bytes;
    resident_image images[BUFFER_SLOTS];
} resident_domain;
typedef struct {
    k2rt_v04_grant grant;
    k2rt_context *owner;
    k2rt_backend_v1 backend;
    XPUStream stream, aux_stream;
    bool registered, uncertain, pending, ambiguous, aux_pending, aux_ambiguous, image_pending;
#ifdef K2RT_ENABLE_XDNN_MATRIX
    void *matrix;
#endif
#ifdef K2RT_ENABLE_TIER9
    bool workspace_issued;
#endif
    buffer data[BUFFER_SLOTS];
    kernel programs[BUFFER_SLOTS];
} domain;

struct k2rt_v04_session {
    k2rt_v03_archived_owner adapter;
    k2rt_v03_domains domains;
    k2rt_buffer_api_v1 buffers;
    k2rt_v04_report report;
    domain pd[K2RT_V04_PDS];
    pthread_t thread;
    pid_t process;
    uint64_t next_kernel;
    struct replay_graph *graphs;
#if defined(K2RT_ENABLE_DIRECT15) || defined(K2RT_ENABLE_DIRECT16)
    int direct_socket;
    uint64_t direct_calls, direct_bytes, direct_api_ns, bridge_calls, bridge_bytes;
    bool direct_requested;
#endif
#ifdef K2RT_ENABLE_DIRECT16
    bool direct16_pending;
    uint64_t direct16_batch;
    uint64_t direct16_completed[K2RT_V04_PDS], direct16_bytes[K2RT_V04_PDS];
    uint64_t direct16_digest[K2RT_V04_PDS];
#endif
    bool resident, resident_trace, sdnn, mixed;
};

static void clear_graphs(k2rt_v04_session *s);

#include "provider_resident.inc"

static uint64_t now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts)) return 0;
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

static void record_time(uint64_t *total, uint64_t start) {
    const uint64_t end = now_ns();
    if (start && end >= start) *total += end - start;
}

static int check_session(const k2rt_v04_session *s, bool active) {
    if (!s) return K2RT_INVALID;
    if (s->process != getpid() || !pthread_equal(s->thread, pthread_self()) ||
        (s->resident && !opening_thread)) return K2RT_OWNER;
    if (active && (s->report.failed || s->report.closing)) return K2RT_FAILED;
    return 0;
}

static int fault(k2rt_v04_session *s, uint32_t pd, uint32_t operation, int rc, int sdk) {
    if (s->resident) atomic_store(&resident_pool.poisoned, true);
    if (!s->report.failed) {
        s->report.failed = 1;
        s->report.status = rc;
        s->report.sdk = sdk;
        s->report.pd = pd;
        s->report.operation = operation;
    }
    return rc;
}

static int check_pd(const k2rt_v04_session *s, uint32_t pd, bool active, bool idle) {
    int rc = check_session(s, active);
    if (rc) return rc;
    if (pd >= K2RT_V04_PDS || !s->pd[pd].owner) return K2RT_OWNER;
    if (idle && (s->report.pending_mask & (1u << pd))) return K2RT_BUSY;
    return 0;
}

static int select_grant(const k2rt_v04_grant *grant) {
    int current = -1;
    uint64_t pci = 0, model = 0;
    int rc = xpu_device_get_attr(&pci, XPUATTR_PCI_ADDRESS, grant->ordinal);
    if (!rc) rc = xpu_device_get_attr(&model, XPUATTR_MODEL, grant->ordinal);
    if (rc) return rc;
    if (pci != grant->pci || model != grant->model) return K2RT_OWNER;
    rc = xpu_current_device(&current);
    if (!rc && current != grant->ordinal) rc = xpu_set_device(grant->ordinal);
    if (!rc) rc = xpu_current_device(&current);
    return rc ? rc : (current == grant->ordinal ? 0 : K2RT_OWNER);
}

static int select_owner(k2rt_v04_session *s, uint32_t pd) {
    const k2rt_backend_v1 *b = &s->pd[pd].backend;
    int rc = s->domains.select(s->domains.user, pd);
    if (!rc) rc = b->check(b->user, pd, b->generation, b->stream);
    return rc ? fault(s, pd, K2RT_V04_CHECK, K2RT_OWNER, rc) : 0;
}

static void refresh(k2rt_v04_session *s, uint32_t pd, const k2rt_state_v1 *state, bool image_owner) {
    domain *d = &s->pd[pd];
    const uint32_t bit = 1u << pd;
    const k2rt_v03_archived_pd *adapter = image_owner ? &resident_pool.pd[pd].adapter.pd[pd] : &s->adapter.pd[pd];
    if (image_owner) d->image_pending = state->channel != K2RT_IDLE;
    if (d->pending || d->aux_pending || d->image_pending || state->channel != K2RT_IDLE) s->report.pending_mask |= bit;
    else s->report.pending_mask &= ~bit;
    if (d->ambiguous || d->aux_ambiguous || state->ambiguous) s->report.ambiguous_mask |= bit;
    else s->report.ambiguous_mask &= ~bit;
    if (adapter->copy_uncertain || adapter->allocation_uncertain ||
        (state->operation == K2RT_OP_ALLOC && state->primary == K2RT_INVALID))
        d->uncertain = true;
    if (d->uncertain || d->registered) s->report.pinned_mask |= bit;
}

static int release_fault(k2rt_v04_session *s, uint32_t pd, int rc, int sdk) {
    domain *d = &s->pd[pd];
    d->uncertain = true;
    s->report.pinned_mask |= 1u << pd;
    if (!s->report.release_status) {
        s->report.release_status = rc;
        s->report.release_sdk = sdk;
    }
    return fault(s, pd, K2RT_V04_RELEASE, rc, sdk);
}

static int owner_result(k2rt_v04_session *s, uint32_t pd, uint32_t op, int rc, bool code) {
    if (!rc) return 0;
    k2rt_state_v1 state = {0};
    if (s->buffers.query(transfer_owner(s, pd, code), &state))
        return fault(s, pd, op, rc, 0);
    refresh(s, pd, &state, s->resident && code);
    if (rc == K2RT_RELEASE) return release_fault(s, pd, rc, state.release_error);
    if (state.failed || rc == K2RT_BACKEND) return fault(s, pd, op, rc, state.primary);
    return rc;
}

static int buffer_result(k2rt_v04_session *s, uint32_t pd, uint32_t op, int rc) {
    return owner_result(s, pd, op, rc, false);
}

k2rt_status k2rt_v04_open(const k2rt_v04_grant *grants, size_t count, k2rt_v04_session **out) {
    if (!grants || !count || count > K2RT_V04_PDS || !out || *out) return K2RT_INVALID;
    for (size_t i = 0; i < count; ++i) {
        const k2rt_v04_grant *g = &grants[i];
        if (g->pd >= K2RT_V04_PDS || g->ordinal < 0 || !g->generation || g->pci > UINT32_MAX)
            return K2RT_INVALID;
        for (size_t j = 0; j < i; ++j)
            if (g->pd == grants[j].pd || g->ordinal == grants[j].ordinal)
                return K2RT_INVALID;
    }
    k2rt_v04_session *s = calloc(1, sizeof(*s));
    if (!s) return K2RT_NOMEM;
    s->thread = pthread_self();
    s->process = getpid();
#if defined(K2RT_ENABLE_DIRECT15) || defined(K2RT_ENABLE_DIRECT16)
    s->direct_socket = -1;
    s->direct_requested = getenv("K2RT_V04_DIRECT_SOCKET") != NULL;
#endif
    s->report.pd = UINT32_MAX;
    const k2rt_request request = {1, 0, 0, 0, sizeof(s->buffers)};
    uint32_t written = 0;
    int rc = k2rt_buffer_get_api(&request, &s->buffers, &written);
    if (rc || written != sizeof(s->buffers) || s->buffers.bytes != sizeof(s->buffers) ||
        s->buffers.major != 1 || s->buffers.minor || s->buffers.reserved) {
        free(s);
        return rc ? rc : K2RT_VERSION;
    }
    rc = configure_lifetime(s, grants, count);
    if (rc) {
        free(s);
        return rc;
    }
    *out = s;
    for (size_t i = 0; i < count; ++i) {
        s->pd[grants[i].pd].grant = grants[i];
        rc = select_grant(&grants[i]);
        if (rc) return fault(s, grants[i].pd, K2RT_V04_CHECK, K2RT_OWNER, rc);
    }
    k2rt_v03_archived_grant saved[K2RT_V04_PDS] = {0};
    for (size_t i = 0; i < count; ++i) {
        const k2rt_v04_grant *g = &grants[i];
        domain *d = &s->pd[g->pd];
        rc = select_grant(g);
        if (rc) return fault(s, g->pd, K2RT_V04_CHECK, K2RT_OWNER, rc);
        if (s->resident && resident_pool.pd[g->pd].stream) {
            d->stream = resident_pool.pd[g->pd].stream;
            d->registered = true;
            s->report.pinned_mask |= 1u << g->pd;
        } else {
            rc = xpu_stream_create(&d->stream);
        }
        if (rc || !d->stream) {
            if (d->stream || !rc) {
                d->uncertain = true;
                s->report.pinned_mask |= 1u << g->pd;
            }
            return fault(s, g->pd, K2RT_V04_STREAM, K2RT_BACKEND, rc);
        }
        for (size_t j = 0; j < i; ++j) {
            if (d->stream != saved[j].stream) continue;
            d->uncertain = true;
            s->pd[saved[j].pd].uncertain = true;
            s->report.pinned_mask |= (1u << g->pd) | (1u << saved[j].pd);
            return fault(s, g->pd, K2RT_V04_STREAM, K2RT_BACKEND, 0);
        }
        saved[i] = (k2rt_v03_archived_grant){g->pd, g->ordinal, g->generation, g->pci, g->model, d->stream};
    }
    rc = k2rt_v03_archived_owner_init(&s->adapter, saved, count, &s->domains);
    if (rc) return fault(s, UINT32_MAX, K2RT_V04_STREAM, rc, 0);
    for (size_t i = 0; i < count; ++i) {
        const uint32_t pd = saved[i].pd;
        domain *d = &s->pd[pd];
        rc = k2rt_v03_archived_owner_backend(&s->adapter, pd, &d->backend);
        if (rc) return fault(s, pd, K2RT_V04_CHECK, rc, 0);
        if (s->resident) {
            resident_pool.destroy_stream = d->backend.destroy;
            d->backend.destroy = close_model_stream;
        }
        rc = select_owner(s, pd);
        if (rc) return rc;
        rc = s->buffers.open(&d->backend, &d->owner);
        if (rc) {
            if (rc == K2RT_ALREADY_OWNED) {
                d->uncertain = true;
                s->report.pinned_mask |= 1u << pd;
            }
            return fault(s, pd, K2RT_V04_CHECK, rc, 0);
        }
        s->report.pd_mask |= 1u << pd;
    }
    return 0;
}

static buffer *find_buffer(domain *d, uint64_t id, uint64_t offset, uint64_t bytes) {
    if (!id || !bytes) return NULL;
    for (size_t i = 0; i < BUFFER_SLOTS; ++i) {
        buffer *a = &d->data[i];
        if (a->id == id && bytes <= a->bytes && offset <= a->bytes - bytes) return a;
    }
    return NULL;
}

static int allocate(k2rt_v04_session *s, uint32_t pd, uint64_t bytes, buffer *a, bool code) {
    const uint64_t start = now_ns();
    k2rt_context *owner = transfer_owner(s, pd, code);
    int rc = s->buffers.alloc(owner, bytes, &a->id);
    if (!rc) {
        s->report.allocations++;
        rc = s->buffers.view(owner, a->id, 0, bytes, &a->base);
    }
    record_time(&s->report.alloc_ns, start);
    if (!rc) a->bytes = bytes;
    return owner_result(s, pd, K2RT_V04_ALLOC, rc, code);
}

k2rt_status k2rt_v04_alloc(k2rt_v04_session *s, uint32_t pd, uint64_t bytes, uint64_t *id) {
    int rc = check_pd(s, pd, true, true);
    if (rc) return rc;
    if (!id || *id || !bytes) return K2RT_INVALID;
    domain *d = &s->pd[pd];
    size_t i = 0;
    while (i < BUFFER_SLOTS && d->data[i].id) ++i;
    if (i == BUFFER_SLOTS) return K2RT_NOMEM;
    rc = select_owner(s, pd);
    if (!rc) rc = allocate(s, pd, bytes, &d->data[i], false);
    if (!rc) *id = d->data[i].id;
    return rc;
}

#ifdef K2RT_ENABLE_TIER9
k2rt_status k2rt_v04_workspace_budget(k2rt_v04_session *s,uint32_t pd,uint64_t *bytes) {
    int rc=check_pd(s,pd,true,true);
    if (rc) return rc;
    if (!bytes) return K2RT_INVALID;
    *bytes=0;
    if (s->pd[pd].workspace_issued) return 0;
    rc=select_owner(s,pd);
    if (rc) return rc;
    uint64_t raw=0;
    rc=xpu_device_get_attr(&raw,XPUATTR_MEM_L3_CAPACITY,s->pd[pd].grant.ordinal);
    if (rc) return fault(s,pd,K2RT_V04_CHECK,K2RT_BACKEND,rc);
    /* An experimental reservation, not a claim about free bytes. */
    uint64_t limit=(raw/16)&~UINT64_C(63);
    *bytes=limit>UINT64_C(1048576) ? UINT64_C(1048576) : limit;
    return 0;
}

k2rt_status k2rt_v04_workspace_alloc(k2rt_v04_session *s,uint32_t pd,uint64_t bytes,uint64_t *id) {
    if (!id || *id || !bytes || bytes%64) return K2RT_INVALID;
    uint64_t budget=0;
    int rc=k2rt_v04_workspace_budget(s,pd,&budget);
    if (rc) return rc;
    if (bytes>budget) return K2RT_NOMEM;
    k2rt_v03_archived_pd *target=&s->adapter.pd[pd];
    if (target->allocating_workspace) return K2RT_BUSY;
    target->allocating_workspace=true;
    rc=k2rt_v04_alloc(s,pd,bytes,id);
    target->allocating_workspace=false;
    if (rc) return rc;
    s->pd[pd].workspace_issued=true;
    buffer *a=find_buffer(&s->pd[pd],*id,0,bytes);
    if (!a || !a->base || (a->base%64) || (a->base>>32)!=(uint64_t)s->pd[pd].grant.ordinal*4 ||
        (a->base & UINT32_MAX)>UINT32_MAX-(bytes-1))
        return fault(s,pd,K2RT_V04_ALLOC,K2RT_BACKEND,0);
    return 0;
}
#endif

static int release_buffer(k2rt_v04_session *s, uint32_t pd, buffer *a, bool code) {
    int rc = s->buffers.release(transfer_owner(s, pd, code), &a->id);
    if (!a->id) *a = (buffer){0};
    if (!rc) s->report.releases++;
    return owner_result(s, pd, K2RT_V04_RELEASE, rc, code);
}

static int release_data(k2rt_v04_session *s, uint32_t pd, buffer *a) {
    return release_buffer(s, pd, a, false);
}

k2rt_status k2rt_v04_release(k2rt_v04_session *s, uint32_t pd, uint64_t *id) {
    int rc = check_pd(s, pd, false, true);
    if (rc) return rc;
    if (!id) return K2RT_INVALID;
    buffer *a = find_buffer(&s->pd[pd], *id, 0, 1);
    if (!a) return K2RT_INVALID;
    if (s->pd[pd].uncertain) return K2RT_BUSY;
    rc = select_owner(s, pd);
    if (!rc) rc = release_data(s, pd, a);
    if (!a->id) {
        *id = 0;
        clear_graphs(s);
    }
    return rc;
}

static int transfer(k2rt_v04_session *s, uint32_t pd, uint64_t id, uint64_t offset,
                    const void *src, void *dst, uint64_t bytes, bool code) {
    const uint64_t start = now_ns();
    k2rt_context *owner = transfer_owner(s, pd, code);
    int rc;
    if (src) {
        rc = s->buffers.upload(owner, id, offset, src, bytes);
        record_time(&s->report.upload_ns, start);
        if (!rc) *(code ? &s->report.code_h2d_bytes : &s->report.h2d_bytes) += bytes;
    } else {
        rc = s->buffers.download(owner, id, offset, dst, bytes);
        record_time(&s->report.download_ns, start);
        if (!rc) *(code ? &s->report.code_d2h_bytes : &s->report.d2h_bytes) += bytes;
    }
    return owner_result(s, pd, src ? K2RT_V04_UPLOAD : K2RT_V04_DOWNLOAD, rc, code);
}

static int transfer_data(k2rt_v04_session *s, uint32_t pd, uint64_t id, uint64_t offset,
                         const void *src, void *dst, uint64_t bytes) {
    int rc = check_pd(s, pd, true, true);
    if (rc) return rc;
    if ((!src && !dst) || !find_buffer(&s->pd[pd], id, offset, bytes)) return K2RT_INVALID;
    rc = select_owner(s, pd);
    return rc ? rc : transfer(s, pd, id, offset, src, dst, bytes, false);
}

k2rt_status k2rt_v04_upload(k2rt_v04_session *s, uint32_t pd, uint64_t id, uint64_t offset,
                            const void *src, uint64_t bytes) {
    return transfer_data(s, pd, id, offset, src, NULL, bytes);
}

k2rt_status k2rt_v04_download(k2rt_v04_session *s, uint32_t pd, uint64_t id, uint64_t offset,
                              void *dst, uint64_t bytes) {
    return transfer_data(s, pd, id, offset, NULL, dst, bytes);
}

static int check_copy(k2rt_v04_session *s, uint32_t src_pd, uint64_t src_id, uint64_t src_offset,
                      uint32_t dst_pd, uint64_t dst_id, uint64_t dst_offset, uint64_t bytes, bool idle) {
    int rc = check_pd(s, src_pd, true, idle);
    if (!rc) rc = check_pd(s, dst_pd, true, idle);
    if (rc) return rc;
    if (!find_buffer(&s->pd[src_pd], src_id, src_offset, bytes) ||
        !find_buffer(&s->pd[dst_pd], dst_id, dst_offset, bytes)) return K2RT_INVALID;
    if (src_pd == dst_pd && src_id == dst_id && src_offset < dst_offset + bytes &&
        dst_offset < src_offset + bytes) return K2RT_INVALID;
    return 0;
}

static int copy_prepared(k2rt_v04_session *s, uint32_t src_pd, uint64_t src_id, uint64_t src_offset,
                         uint32_t dst_pd, uint64_t dst_id, uint64_t dst_offset, uint64_t bytes) {
    int rc = 0;
    const size_t capacity = bytes > COPY_CHUNK ? COPY_CHUNK : (size_t)bytes;
    void *staging = malloc(capacity);
    if (!staging) return K2RT_NOMEM;
    for (uint64_t pos = 0; pos < bytes;) {
        const uint64_t size = bytes - pos > capacity ? capacity : bytes - pos;
        rc = select_owner(s, src_pd);
        if (!rc) rc = transfer(s, src_pd, src_id, src_offset + pos, NULL, staging, size, false);
        if (!rc) rc = select_owner(s, dst_pd);
        if (!rc) rc = transfer(s, dst_pd, dst_id, dst_offset + pos, staging, NULL, size, false);
        if (rc) break;
        s->report.copy_bytes += size;
        pos += size;
    }
    free(staging);
    return rc;
}

#if defined(K2RT_ENABLE_DIRECT15) || defined(K2RT_ENABLE_DIRECT16)
#include "provider_direct.inc"
#endif

k2rt_status k2rt_v04_copy(k2rt_v04_session *s, uint32_t src_pd, uint64_t src_id, uint64_t src_offset,
                          uint32_t dst_pd, uint64_t dst_id, uint64_t dst_offset, uint64_t bytes) {
    const int rc = check_copy(s, src_pd, src_id, src_offset, dst_pd, dst_id, dst_offset, bytes, true);
    return rc ? rc : copy_prepared(s, src_pd, src_id, src_offset, dst_pd, dst_id, dst_offset, bytes);
}

static bool aperture(uint64_t base, uint64_t bytes) {
    return base && bytes && bytes <= (UINT64_C(1) << 32) - (base & UINT32_MAX) && bytes <= UINT64_MAX - base;
}

static uint32_t image_words(const k2rt_v04_image *image) {
    uint32_t words = 0;
    for (uint32_t i = 0; i < image->arg_count; ++i) {
        switch (image->kinds[i]) {
        case K2RT_V04_PTR: case K2RT_V04_U64: words += 2; break;
        case K2RT_V04_U32: ++words; break;
        default: return UINT32_MAX;
        }
    }
    return words;
}

static void bind_kernel(k2rt_v04_session *s, kernel *k, const k2rt_v04_image *image, uint64_t *id) {
    k->id = s->resident ? ++resident_pool.next_kernel : ++s->next_kernel;
    k->clusters = image->clusters;
    k->cores = image->cores;
    k->arg_count = image->arg_count;
    memcpy(k->kinds, image->kinds, image->arg_count);
    s->report.bindings++;
    *id = k->id;
}

static k2rt_status bind_image(k2rt_v04_session *s, uint32_t pd, const k2rt_v04_image *image,
                              const void *payload, size_t bytes, uint64_t *id, bool sdnn) {
    int rc = check_pd(s, pd, true, true);
    if (rc) return rc;
    if (!s->mixed && s->sdnn != sdnn) return K2RT_UNSUPPORTED;
    if (!image || !payload || !id || *id || !bytes || bytes > UINT32_MAX - (CODE_ALIGN - 1) ||
        bytes % 4 || image->pc % 4 || image->pc >= bytes || !image->symbol || !image->symbol[0] ||
        !image->clusters || image->clusters > 4 || !image->cores || image->cores > 16 ||
        image->arg_count > K2RT_V04_ARGS) return K2RT_INVALID;
    const uint32_t words = image_words(image);
    if (words == UINT32_MAX) return K2RT_INVALID;
    domain *d = &s->pd[pd];
    resident_domain *r = s->resident ? &resident_pool.pd[pd] : NULL;
    const uint32_t extent = (uint32_t)((bytes + CODE_ALIGN - 1) & ~(size_t)(CODE_ALIGN - 1));
    /* Bound the submitted image, independently of the resident pool size.
     * The KL1 queue reports an oversize task as a domain-wide SSE fault. */
    if (extent > 16u * 1024u) return K2RT_UNSUPPORTED;
    if (r && (extent > RESIDENT_BYTES || strnlen(image->symbol, RESIDENT_NAME + 1) > RESIDENT_NAME))
        return K2RT_UNSUPPORTED;
    if (!image_hash_matches_with(payload, bytes, image->sha256, SHA256)) return K2RT_FAILED;
    size_t i = 0;
    while (i < BUFFER_SLOTS && d->programs[i].id) ++i;
    if (s->mixed) {
        /* Do not infer a separate XRE symbol namespace for the other engine
         * or assume different images may safely share a name across PDs. */
        const resident_domain *other = &resident_pool.pd[1u - pd];
        for (size_t j = 0; j < other->count; ++j) {
            const resident_image *known = &other->images[j];
            if (!strcmp(known->symbol, image->symbol) && !image_matches(known, image, bytes, sdnn))
                return K2RT_UNSUPPORTED;
        }
    }
    if (r) {
        for (size_t j = 0; j < r->count; ++j) {
            const resident_image *known = &r->images[j];
            if (strcmp(known->symbol, image->symbol)) continue;
            /* SDK registration has no proved same-name replacement contract. */
            if (!image_matches(known, image, bytes, sdnn)) return K2RT_UNSUPPORTED;
            rc = select_owner(s, pd);
            if (rc) return rc;
            for (size_t j = 0; j < i; ++j) {
                if (d->programs[j].function != known->function) continue;
                *id = d->programs[j].id;
                return 0;
            }
            if (i == BUFFER_SLOTS || resident_pool.next_kernel == UINT64_MAX) return K2RT_NOMEM;
            d->programs[i].function = known->function;
            bind_kernel(s, &d->programs[i], image, id);
            return 0;
        }
        if (r->count == BUFFER_SLOTS || extent > RESIDENT_BYTES - r->bytes ||
            resident_pool.next_kernel == UINT64_MAX) return K2RT_NOMEM;
    }
    if (i == BUFFER_SLOTS) return K2RT_NOMEM;
    unsigned char *padded = calloc(1, extent), *readback = malloc(extent);
    char *symbol = strdup(image->symbol);
    if (!padded || !readback || !symbol) {
        free(padded);
        free(readback);
        free(symbol);
        return K2RT_NOMEM;
    }
    memcpy(padded, payload, bytes);
    /* Hash the exact staging copy used for upload if the caller's data changes. */
    rc = image_hash_matches_with(padded, bytes, image->sha256, SHA256) ? 0 : K2RT_FAILED;
    if (!rc) rc = select_owner(s, pd);
    if (!rc && r) {
        rc = open_image_owner(s, pd);
        if (rc) rc = fault(s, pd, K2RT_V04_BIND, rc, 0);
    }
    buffer code = {0};
    if (!rc) rc = allocate(s, pd, extent, &code, true);
    if (!rc && !aperture(code.base, extent)) rc = K2RT_UNSUPPORTED;
    if (!rc) rc = transfer(s, pd, code.id, 0, padded, NULL, extent, true);
    if (!rc) rc = transfer(s, pd, code.id, 0, NULL, readback, extent, true);
    if (!rc && memcmp(readback, padded, extent)) rc = fault(s, pd, K2RT_V04_BIND, K2RT_FAILED, 0);
    free(padded);
    free(readback);
    if (rc) {
        free(symbol);
        if (code.id && !(s->report.pending_mask & (1u << pd)) && !d->uncertain) {
            int released = release_buffer(s, pd, &code, true);
            if (released) return fault(s, pd, K2RT_V04_BIND, rc, 0);
        }
        return rc;
    }
    /* The archived XRE stores the name pointer and has no retirement API. */
    kernel *k = &d->programs[i];
    resident_image *entry = r ? &r->images[r->count] : NULL;
    if (r) retain_image(r, entry, d->stream, symbol, image, bytes, extent, sdnn);
    else k->symbol = symbol;
    d->registered = true;
    s->report.pinned_mask |= 1u << pd;
    const uint64_t start = now_ns();
    int sdk;
#ifdef K2RT_ENABLE_SDNN_BIND
    if (sdnn) sdk = xpu_create_sd_func(&k->function, code.base, extent, image->pc, words, 0, symbol, true);
    else
#endif
        sdk = xpu_create_cl_func(&k->function, code.base, extent, image->pc, words, 0, symbol, true);
    record_time(&s->report.bind_ns, start);
    if (sdk || !k->function) return fault(s, pd, K2RT_V04_BIND, K2RT_BACKEND, sdk);
    if (r) {
        for (size_t j = 0; j + 1 < r->count; ++j)
            if (k->function == r->images[j].function) return fault(s, pd, K2RT_V04_BIND, K2RT_BACKEND, 0);
        if (s->mixed) {
            const resident_domain *other = &resident_pool.pd[1u - pd];
            for (size_t j = 0; j < other->count; ++j)
                if (k->function == other->images[j].function) return fault(s, pd, K2RT_V04_BIND, K2RT_BACKEND, 0);
        }
        entry->function = k->function;
    } else {
        for (size_t j = 0; j < i; ++j)
            if (k->function == d->programs[j].function) return fault(s, pd, K2RT_V04_BIND, K2RT_BACKEND, 0);
    }
    bind_kernel(s, k, image, id);
    return 0;
}

k2rt_status k2rt_v04_bind(k2rt_v04_session *s, uint32_t pd, const k2rt_v04_image *image,
                          const void *payload, size_t bytes, uint64_t *id) {
    return bind_image(s, pd, image, payload, bytes, id, false);
}

#ifdef K2RT_ENABLE_SDNN_BIND
k2rt_status k2rt_v04_bind_sd(k2rt_v04_session *s, uint32_t pd, const k2rt_v04_image *image,
                             const void *payload, size_t bytes, uint64_t *id) {
    return bind_image(s, pd, image, payload, bytes, id, true);
}
#endif

static int prepare_launch(k2rt_v04_session *s, uint32_t pd, uint64_t id, const k2rt_v04_arg *args,
                           size_t count, const kernel **out, uint64_t packed[K2RT_V04_ARGS]) {
    int rc = check_pd(s, pd, true, false);
    if (rc) return rc;
    if (!id || (count && !args)) return K2RT_INVALID;
    domain *d = &s->pd[pd];
    size_t slot = 0;
    while (slot < BUFFER_SLOTS && d->programs[slot].id != id) ++slot;
    if (slot == BUFFER_SLOTS || count != d->programs[slot].arg_count) return K2RT_INVALID;
    const kernel *k = &d->programs[slot];
    for (size_t i = 0; i < count; ++i) {
        const k2rt_v04_arg *a = &args[i];
        if (a->reserved || a->kind != k->kinds[i]) return K2RT_INVALID;
        if (a->kind == K2RT_V04_PTR) {
            const buffer *b = find_buffer(d, a->value, a->offset, a->bytes);
            if (!b) return K2RT_INVALID;
            packed[i] = b->base + a->offset;
            if (!aperture(packed[i], a->bytes)) return K2RT_UNSUPPORTED;
        } else {
            if (a->offset || a->bytes || (a->kind == K2RT_V04_U32 && a->value > UINT32_MAX)) return K2RT_INVALID;
            packed[i] = a->value;
        }
    }
    *out = k;
    return 0;
}

k2rt_status k2rt_v04_validate_launch(k2rt_v04_session *s, uint32_t pd, uint64_t id,
                                     const k2rt_v04_arg *args, size_t count) {
    const kernel *k = NULL;
    uint64_t packed[K2RT_V04_ARGS];
    return prepare_launch(s, pd, id, args, count, &k, packed);
}

static int ensure_aux_stream(k2rt_v04_session *s, uint32_t pd) {
    domain *d = &s->pd[pd];
    if (d->aux_stream) return 0;
    const int rc = select_owner(s, pd);
    if (rc) return rc;
    const int sdk = xpu_stream_create(&d->aux_stream);
    if (d->aux_stream) {
        for (uint32_t other = 0; other < K2RT_V04_PDS; ++other) {
            domain *owner = &s->pd[other];
            if (d->aux_stream != owner->stream && (other == pd || d->aux_stream != owner->aux_stream)) continue;
            owner->uncertain = true;
            d->uncertain = true;
            s->report.pinned_mask |= (1u << pd) | (1u << other);
            return fault(s, pd, K2RT_V04_STREAM, K2RT_BACKEND, sdk);
        }
    }
    if (sdk || !d->aux_stream) {
        if (d->aux_stream || !sdk) {
            d->uncertain = true;
            s->report.pinned_mask |= 1u << pd;
        }
        return fault(s, pd, K2RT_V04_STREAM, K2RT_BACKEND, sdk);
    }
    return 0;
}

static int launch_on_stream(k2rt_v04_session *s, uint32_t pd, XPUStream stream, const kernel *k,
                           const uint64_t packed[K2RT_V04_ARGS]) {
    domain *d = &s->pd[pd];
    const int rc = select_owner(s, pd);
    if (rc) return rc;
    const uint64_t start = now_ns();
    uint32_t operation = K2RT_V04_CONFIG;
    int sdk = xpu_launch_config((int)k->clusters, (int)k->cores, stream);
    if (!sdk) {
        operation = K2RT_V04_SET_ARG;
        size_t offset = 0;
        for (size_t j = 0; j < k->arg_count && !sdk; ++j) {
            const size_t bytes = k->kinds[j] == K2RT_V04_U32 ? 4 : 8;
            sdk = xpu_launch_argument_set(&packed[j], bytes, offset);
            offset += bytes;
        }
    }
    if (!sdk) {
        operation = K2RT_V04_LAUNCH;
        const uint32_t bit = 1u << pd;
        const bool auxiliary = stream == d->aux_stream;
        if (auxiliary) d->aux_pending = true;
        else d->pending = true;
        s->report.pending_mask |= bit;
        s->report.launch_attempts++;
        sdk = xpu_launch_async(k->function);
        if (sdk) {
            if (auxiliary) d->aux_ambiguous = true;
            else d->ambiguous = true;
            s->report.ambiguous_mask |= bit;
        } else {
            s->report.launches++;
        }
    }
    record_time(&s->report.launch_ns, start);
    return sdk ? fault(s, pd, operation, K2RT_BACKEND, sdk) : 0;
}

static int launch_prepared(k2rt_v04_session *s, uint32_t pd, const kernel *k,
                           const uint64_t packed[K2RT_V04_ARGS]) {
    return launch_on_stream(s, pd, s->pd[pd].stream, k, packed);
}

k2rt_status k2rt_v04_launch(k2rt_v04_session *s, uint32_t pd, uint64_t id,
                            const k2rt_v04_arg *args, size_t count) {
    const kernel *k = NULL;
    uint64_t packed[K2RT_V04_ARGS];
    const int rc = prepare_launch(s, pd, id, args, count, &k, packed);
    return rc ? rc : launch_prepared(s, pd, k, packed);
}

static int wait_compute(k2rt_v04_session *s, uint32_t pd, XPUStream stream, bool *pending, bool *ambiguous) {
    if (!*pending) return 0;
    const uint64_t start = now_ns();
    const int sdk = xpu_wait(stream);
    record_time(&s->report.wait_ns, start);
    if (sdk) return fault(s, pd, K2RT_V04_WAIT, K2RT_BACKEND, sdk);
    *pending = false;
    *ambiguous = false;
    s->report.waits++;
    return 0;
}

k2rt_status k2rt_v04_wait(k2rt_v04_session *s, uint32_t pd) {
    int rc = check_pd(s, pd, false, false);
    if (rc) return rc;
    if (!(s->report.pending_mask & (1u << pd))) return 0;
    domain *d = &s->pd[pd];
    const bool image_owner = d->image_pending;
    k2rt_context *owner = transfer_owner(s, pd, image_owner);
    rc = select_owner(s, pd);
    if (rc) return rc;
    k2rt_state_v1 state = {0};
    const bool aux_pending = d->aux_pending;
    rc = wait_compute(s, pd, d->stream, &d->pending, &d->ambiguous);
    const int aux_rc = wait_compute(s, pd, d->aux_stream, &d->aux_pending, &d->aux_ambiguous);
    if (rc || aux_rc) {
        if (aux_pending && !s->buffers.query(owner, &state)) refresh(s, pd, &state, image_owner);
        return rc ? rc : aux_rc;
    }
    rc = s->buffers.query(owner, &state);
    if (rc) return fault(s, pd, K2RT_V04_WAIT, rc, 0);
    if (state.channel != K2RT_IDLE) {
        const uint64_t start = now_ns();
        rc = s->buffers.drain(owner);
        record_time(&s->report.wait_ns, start);
        if (rc) return owner_result(s, pd, K2RT_V04_WAIT, rc, image_owner);
        s->report.waits++;
        rc = s->buffers.query(owner, &state);
        if (rc) return fault(s, pd, K2RT_V04_WAIT, rc, 0);
    }
    refresh(s, pd, &state, image_owner);
    return 0;
}

k2rt_status k2rt_v04_report_state(k2rt_v04_session *s, k2rt_v04_report *out) {
    int rc = check_session(s, false);
    if (rc) return rc;
    if (!out) return K2RT_INVALID;
    *out = s->report;
    return 0;
}

static int close_domain(k2rt_v04_session *s, uint32_t pd) {
    domain *d = &s->pd[pd];
    if (!d->stream && !d->uncertain) return 0;
    if (d->uncertain || (s->report.pending_mask & (1u << pd))) return K2RT_BUSY;
    if (!d->owner) {
        if (s->resident && d->registered) {
            d->stream = NULL;
            return 0;
        }
        int sdk = select_grant(&d->grant);
        if (sdk) return fault(s, pd, K2RT_V04_CHECK, K2RT_OWNER, sdk);
        XPUStream stream = d->stream;
        d->stream = NULL;
        sdk = xpu_stream_destroy(stream);
        return sdk ? release_fault(s, pd, K2RT_RELEASE, sdk) : 0;
    }
    int rc = select_owner(s, pd);
    if (rc) return rc;
    if (d->aux_stream) {
        const int sdk = xpu_stream_destroy(d->aux_stream);
        if (sdk) return release_fault(s, pd, K2RT_RELEASE, sdk);
        d->aux_stream = NULL;
    }
#ifdef K2RT_ENABLE_XDNN_MATRIX
    if (d->matrix) {
        const int sdk = kl1m_destroy(d->matrix);
        d->matrix = NULL;
        if (sdk) {
            d->uncertain = true;
            return release_fault(s,pd,K2RT_RELEASE,sdk);
        }
    }
#endif
    for (size_t i = 0; i < BUFFER_SLOTS; ++i) {
        if (!d->data[i].id) continue;
        rc = release_data(s, pd, &d->data[i]);
        if (rc) return rc;
    }
    if (!s->resident && d->registered) return K2RT_BUSY;
    k2rt_state_v1 state = {0};
    if (s->resident && !d->registered) {
        resident_domain *r = &resident_pool.pd[pd];
        if (r->image_owner) {
            rc = s->buffers.close(&r->image_owner, &state);
            if (rc == K2RT_RELEASE) return release_fault(s, pd, rc, state.release_error);
            if (rc) return fault(s, pd, K2RT_V04_RELEASE, rc, state.primary);
        }
    }
    rc = s->buffers.close(&d->owner, &state);
    if (!d->owner) d->stream = NULL;
    if (rc == K2RT_RELEASE) return release_fault(s, pd, rc, state.release_error);
    return rc ? buffer_result(s, pd, K2RT_V04_RELEASE, rc) : 0;
}

k2rt_status k2rt_v04_close(k2rt_v04_session **out) {
    if (!out) return K2RT_INVALID;
    k2rt_v04_session *s = *out;
    int rc = check_session(s, false);
    if (rc) return rc;
    s->report.closing = 1;
    clear_graphs(s);
    for (uint32_t pd = 0; pd < K2RT_V04_PDS; ++pd) {
        const int next = close_domain(s, pd);
        if (next && (!rc || rc == K2RT_BUSY)) rc = next;
    }
    if (!rc && s->resident && s->report.failed) rc = s->report.status;
    if (s->resident_trace) {
        fprintf(stderr, "{\"event\":\"v04_resident_close\",\"pid\":%ld,\"rc\":%d,"
                "\"pending_mask\":%u,\"ambiguous_mask\":%u,\"pinned_mask\":%u,"
                "\"status\":%d,\"sdk\":%d,\"release_status\":%d,\"release_sdk\":%d,"
                "\"allocations\":%llu,\"releases\":%llu,\"images\":[%zu,%zu],\"image_bytes\":[%zu,%zu]}\n",
                (long)s->process, rc, s->report.pending_mask, s->report.ambiguous_mask, s->report.pinned_mask,
                s->report.status, s->report.sdk, s->report.release_status, s->report.release_sdk,
                (unsigned long long)s->report.allocations, (unsigned long long)s->report.releases,
                resident_pool.pd[0].count, resident_pool.pd[1].count,
                resident_pool.pd[0].bytes, resident_pool.pd[1].bytes);
    }
    if (rc) return rc;
#if defined(K2RT_ENABLE_DIRECT15) || defined(K2RT_ENABLE_DIRECT16)
    direct_close(s);
#endif
    if (s->resident) leave_resident();
    *out = NULL;
    free(s);
    return 0;
}

#ifdef K2RT_ENABLE_XDNN_MATRIX
#include "provider_matrix.inc"
#endif
#include "provider_graph.inc"
#include "provider_cycle.inc"
