#ifndef K2RT_CARD_H
#define K2RT_CARD_H
#include "k2rt_card_plan.h"
#ifdef __cplusplus
extern "C" {
#endif
/* One synchronous FC per handle. Call on opening thread, same process, using
 * a trusted installation. Supply aligned, disjoint storage of the given size.
 * No device address or SDK context crosses process boundaries. */
typedef struct k2rt_card k2rt_card;
typedef struct {
    uint32_t policy, pin_pd, guard_bytes, objective;
    uint64_t budgets[2]; /* 0 = no additional cap, indexed by physical pd */
} k2rt_card_options_v1;
enum {
    K2RT_CARD_LOAD=1, K2RT_CARD_RUN=2, K2RT_CARD_AUDIT=3,
    K2RT_CARD_PREPARE=4, K2RT_CARD_EXECUTE=5, K2RT_CARD_READ=6
};
/* CLOCK_MONOTONIC nanoseconds, zero for absent stages. streams, generations
 * and serials are local to worker pid. byte counts are per operation, peaks
 * and completed FCs are cumulative since load. */
typedef struct {
    uint32_t pd, pid;
    int32_t status, sdk;
    uint64_t generation, stream, serial, launches, h2d_bytes, d2h_bytes;
    uint64_t capacity, peak_bytes, pinned_bytes, backing_allocs;
    uint64_t upload_begin, upload_end, compute_begin, compute_end;
    uint64_t download_begin, download_end, guard_checks;
} k2rt_card_owner_v1;
typedef struct {
    k2rt_card_plan_v1 plan;
    k2rt_card_owner_v1 owners[2]; /* same order as plan.shards */
    uint32_t operation, output_ready, max_abs_x, max_abs_w;
    uint64_t sequence, begin_ns, dispatch_ns, gather_ns, end_ns;
} k2rt_card_receipt_v1;
typedef struct {
    uint32_t major, minor, bytes, reserved;
    k2rt_status (*open)(uint32_t ordinal, k2rt_card **out);
    k2rt_status (*info)(k2rt_card*, k2rt_card_info_v1 *out);
    /* Signed bytes in [-127,127]. K * max|X| * max|W| <= 2^24.
     * NULL opts = AUTO, ANY_PD, no guards, RESIDENT (W), no extra cap.
     * Non-SINGLE policies require pin_pd=K2RT_CARD_ANY_PD.
     * W[n,k] is copied once per applicable shard, X[m,k] varies per run. */
    k2rt_status (*load)(k2rt_card*, uint32_t m, uint32_t n, uint32_t k,
                        const int8_t *w, uint64_t w_bytes, const k2rt_card_options_v1 *opts);
    k2rt_status (*run)(k2rt_card*, const int8_t *x, uint64_t x_bytes, float *y, uint64_t y_bytes);
    k2rt_status (*receipt)(k2rt_card*, k2rt_card_receipt_v1 *out);
    /* Consumes a valid handle. Any error means the run cannot be accepted. */
    k2rt_status (*close)(k2rt_card**);
    /* Guarded input and output round trip with zero launches. */
    k2rt_status (*audit)(k2rt_card*, const int8_t *x, uint64_t x_bytes);
    /* Unguarded mode only. Prepare once, execute repeatedly without transfer.
     * read_y publishes only the most recent complete result. */
    k2rt_status (*prepare_x)(k2rt_card*, const int8_t *x, uint64_t x_bytes);
    k2rt_status (*execute)(k2rt_card*);
    k2rt_status (*read_y)(k2rt_card*, float *y, uint64_t y_bytes);
} k2rt_card_api_v1;
k2rt_status k2rt_card_get_api(const k2rt_request*, void*, uint32_t*);
#ifdef __cplusplus
}
#endif
#endif
