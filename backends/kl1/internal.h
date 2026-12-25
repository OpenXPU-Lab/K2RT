#ifndef K2RT_KL1_INTERNAL_H
#define K2RT_KL1_INTERNAL_H
#include "kl1.h"
#include <stdint.h>
#ifdef K2RT_ROWS16
#define KL1_T_BYTES 1024
#define KL1_Y_BYTES 1024
#define KL1_FIRST_EXTENT 896
#define KL1_SECOND_EXTENT 832
#define KL1_FIRST_NAME "k2rt_rows16_q1"
#define KL1_SECOND_NAME "k2rt_rows16_q2"
extern uint32_t k2rt_rows16_profile_v1(void);
#else
#define KL1_T_BYTES 64
#define KL1_Y_BYTES 128
#define KL1_FIRST_EXTENT 512
#define KL1_SECOND_EXTENT 384
#define KL1_FIRST_NAME "k2rt_q1"
#define KL1_SECOND_NAME "k2rt_q2"
#endif

typedef struct {
    unsigned allocations, frees, launches, stream_waits, upload_waits;
    uint64_t h2d_bytes, d2h_bytes, submit_ns, wait_ns;
} kl1_counters;

enum { KL1_MAX_BATCH=128 };
typedef struct {
    uint64_t submit, wait, run, d2h, wall;
    unsigned launches, waits;
    uint8_t y[128];
} kl1_sample;
typedef struct {
    kl1_sample rows[KL1_MAX_BATCH];
    uint8_t tmp[64];
#ifdef K2RT_ROWS16
    uint8_t tiled_tmp[1024], tiled_y[1024];
#endif
    uint64_t setup, upload, audit, teardown, queues;
    int guards, close_rc, code_verified;
    unsigned views_released;
    k2rt_state_v1 state;
    kl1_counters counts;
} kl1_report;
int kl1_execute(int hal,const int8_t *x,const int8_t *w1,const uint8_t *shifts,
                const int8_t *w2,kl1_report *r,unsigned n);

typedef struct {
    k2rt_api_v1 api;
    k2rt_context *owner;
    uint64_t data[5], code[2];
    unsigned views_released;
    uint64_t queues;
} kl1_graph;

uint64_t kl1_now(void);
int kl1_open_xre(k2rt_backend_v1 *backend);
int kl1_bind(const k2rt_backend_v1 *backend, const uint64_t code[2], const uint64_t sizes[2]);
kl1_counters kl1_counts(const k2rt_backend_v1 *backend);
int kl1_close_owner(kl1_graph *g,const k2rt_backend_v1 *backend,k2rt_state_v1 *state,kl1_counters *out);
int kl1_image(uint32_t stage,const uint8_t **bytes,uint64_t *length);
int kl1_hal_open(void **ctx, kl1_graph *bindings);
int kl1_hal_run(void *ctx);
int kl1_hal_close(void *ctx);
#endif
