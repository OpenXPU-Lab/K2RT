#ifndef K2RT_KL1_V03_H
#define K2RT_KL1_V03_H

#include "k2rt_buffer.h"
#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    K2RT_V03_MAJOR=1, K2RT_V03_PDS=2, K2RT_V03_ARENAS=4,
    K2RT_V03_MAX_ARGS=6, K2RT_V03_IMAGE_ALIGN=64,
    K2RT_V03_CLUSTERS=4, K2RT_V03_CORES=16,
};
enum {
    K2RT_V03_RMS, K2RT_V03_ADD, K2RT_V03_SILU_MUL, K2RT_V03_ROPE_Q,
    K2RT_V03_ROPE_K_APPEND, K2RT_V03_CACHE_APPEND, K2RT_V03_ATTENTION_SCORES,
    K2RT_V03_CAUSAL_SOFTMAX, K2RT_V03_ATTENTION_VALUES, K2RT_V03_EMBED_Q8,
    K2RT_V03_GEMV_Q8, K2RT_V03_GEMM_Q8, K2RT_V03_ENTRIES
};
enum { K2RT_V03_KERNEL=1, K2RT_V03_COPY, K2RT_V03_FENCE };
enum { K2RT_V03_CONST, K2RT_V03_HISTORY, K2RT_V03_SCRATCH, K2RT_V03_IO };
enum { K2RT_V03_CHECK=1, K2RT_V03_ALLOC, K2RT_V03_BIND, K2RT_V03_CONFIG,
       K2RT_V03_SET_ARG, K2RT_V03_LAUNCH, K2RT_V03_WAIT, K2RT_V03_TRANSFER,
       K2RT_V03_RETIRE };

typedef struct { uint64_t offset, bytes; uint32_t arena; } k2rt_v03_range;
typedef struct {
    uint32_t kind, pd;
    union {
        struct {
            uint32_t entry;
            k2rt_v03_range ptrs[4];
            uint32_t scalars[3];
        } kernel;
        struct { k2rt_v03_range src, dst; uint32_t dst_pd; } copy;
    };
} k2rt_v03_command;
typedef uint64_t k2rt_v03_arenas[K2RT_V03_PDS][K2RT_V03_ARENAS];
typedef struct k2rt_v03_plan k2rt_v03_plan;
typedef struct k2rt_v03_session k2rt_v03_session;

typedef struct {
    const char *symbol;
    uint32_t pointers, scalars, words;
} k2rt_v03_entry;
const k2rt_v03_entry *k2rt_v03_entry_info(uint32_t entry);
/* expected_sha is a 64-character lowercase digest from an independent manifest. */
k2rt_status k2rt_v03_plan_decode(const char *tsv,size_t bytes,const char *expected_sha,
                               k2rt_v03_plan **out);
k2rt_status k2rt_v03_plan_check(const k2rt_v03_arenas arenas,
                              const k2rt_v03_command *cmds,uint32_t count,uint32_t *bad);
const k2rt_v03_command *k2rt_v03_plan_commands(const k2rt_v03_plan*,uint32_t *count);
const k2rt_v03_arenas *k2rt_v03_plan_arenas(const k2rt_v03_plan*);
void k2rt_v03_plan_free(k2rt_v03_plan*);

/* SDK v1 C prototypes for the first five XRE calls. An out-of-tree provider
 * supplies functions on an already-identified installation. The adapter never
 * resolves names, selects a card, loads a driver, or opens a native device.
 * The PD selector and mandatory private backend check together must prove the
 * already-admitted physical identity, thread, generation, and stream. */
typedef struct {
    uint32_t major, bytes;
    int (*create_cl_func)(void **,uint64_t,uint32_t,uint32_t,uint32_t,uint64_t,
                          const char*,bool);
    int (*launch_config)(int,int,void*);
    int (*launch_argument_set)(const void*,size_t,size_t);
    int (*launch_async)(void*);
    int (*wait)(void*);
    /* Optional, only with separately proven SDK lifetime semantics. Failure
     * may have freed the handle and makes further retirement unsafe. */
    int (*retire_func)(void*);
} k2rt_v03_xre;
typedef struct {
    uint32_t major, bytes;
    void *user;
    int32_t (*select)(void*,uint32_t pd);
} k2rt_v03_domains;
typedef struct {
    uint32_t pd, entry, payload_bytes, pc;
    uint64_t generation, stream;
    const char *payload_sha;
} k2rt_v03_image_policy;

typedef struct {
    uint64_t accepted, launches_attempted, waits, h2d_bytes, d2h_bytes, copy_bytes;
    uint32_t index, operation, pd, pending_pd_mask, launch_ambiguous, failed, closing;
    int32_t first_status, sdk, drain_status, release_status;
} k2rt_v03_report;

/* One private Rust buffer context per PD. take_domain transfers the backend
 * exactly as k2rt_buffer_api_v1.open does. No other owner may use these streams.
 * This session and all callbacks must remain alive on its opening thread. */
k2rt_status k2rt_v03_session_create(const k2rt_v03_xre*,const k2rt_v03_domains*,
                                  k2rt_v03_session**);
k2rt_status k2rt_v03_take_domain(k2rt_v03_session*,const k2rt_backend_v1*);
k2rt_status k2rt_v03_alloc(k2rt_v03_session*,const k2rt_v03_arenas);
/* Each successful bind uploads, reads back, and binds a 64B-padded code extent.
 * policy is separately admitted, bound to this PD and stream; payload is raw. */
k2rt_status k2rt_v03_bind(k2rt_v03_session*,const k2rt_v03_image_policy*,
                        const unsigned char *payload,size_t bytes);
k2rt_status k2rt_v03_upload(k2rt_v03_session*,uint32_t pd,k2rt_v03_range,const void*);
k2rt_status k2rt_v03_download(k2rt_v03_session*,uint32_t pd,k2rt_v03_range,void*);
/* Full-array admission before any launch. Runs of same-PD kernels queue on
 * one stream, with completion before switching PD or transferring and at tail. */
k2rt_status k2rt_v03_submit(k2rt_v03_session*,const k2rt_v03_plan*);
k2rt_status k2rt_v03_report_state(k2rt_v03_session*,k2rt_v03_report*);
/* Drain never replays or clears the failure. A failed or abandoned wait pins
 * every allocation, including code, across both domains. */
k2rt_status k2rt_v03_drain(k2rt_v03_session*);
k2rt_status k2rt_v03_close(k2rt_v03_session**);

#ifdef __cplusplus
}
#endif
#endif
