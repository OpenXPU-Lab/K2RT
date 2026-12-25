#ifndef K2RT_CARD_PLAN_H
#define K2RT_CARD_PLAN_H
#include "k2rt.h"
#ifdef __cplusplus
extern "C" {
#endif
enum {
    K2RT_CARD_AUTO=0, K2RT_CARD_SINGLE=1, K2RT_CARD_SPLIT_N=2, K2RT_CARD_SPLIT_M=3,
    K2RT_CARD_COLD=0, K2RT_CARD_RESIDENT=1, K2RT_CARD_DEVICE=2,
    K2RT_CARD_HOST=0, K2RT_CARD_P2P=1,
    K2RT_CARD_K200=200, K2RT_CARD_MAX_PDS=2, K2RT_CARD_MAX_DESCRIPTORS=64
};
#define K2RT_CARD_ANY_PD UINT32_MAX
/* One snapshot from a trusted adapter. PCI address is canonical lower-case
 * dddd:bb:dd.f including NUL. generation is a nonzero snapshot identity.
 * free_bytes excludes external reservations. largest_free bounds one arena.
 * Use a conservative cap if the driver does not report fragmentation.
 * A zero cost tuple requests the built-in K200 estimate. Rates are decimal
 * GMAC/s (one signed multiply-accumulate) and MB/s, times in nanoseconds. */
typedef struct {
    char bdf[13];
    uint8_t reserved[3];
    uint32_t pd, sku;
    uint64_t generation, total_bytes, free_bytes, largest_free;
    uint64_t gmac_s, h2d_mb_s, d2h_mb_s, launch_ns;
} k2rt_card_pd_v1;
typedef struct {
    uint32_t ordinal, count, card_count, reserved;
    uint64_t free_bytes, shardable_bytes, largest_free;
    k2rt_card_pd_v1 pds[K2RT_CARD_MAX_PDS];
} k2rt_card_info_v1;
/* Row-major signed i8 X[m,k] times W[n,k]^T, f32 Y[m,n].
 * mode AUTO, SINGLE, SPLIT_N or SPLIT_M. pin_pd ANY_PD unless diagnostic.
 * transport HOST only. workspace_bytes reserves additional room per active PD.
 * objective COLD includes first W upload, RESIDENT assumes weights retained.
 * DEVICE estimates FC through wait with all buffers resident. Host upload
 * and final retrieval are excluded only from that objective.
 * max_abs_x and max_abs_w each 0 (default 127) or 1..127. Verify actual
 * magnitudes at execution. K*max_abs_x*max_abs_w must be <= 2^24. */
typedef struct {
    uint32_t m, n, k, guard_bytes;
    uint32_t mode, pin_pd, transport, objective;
    uint64_t workspace_bytes;
    uint32_t max_abs_x, max_abs_w;
} k2rt_card_fc_v1;
typedef struct {
    uint32_t pd, m0, n0, m, n, reserved;
    uint64_t x_bytes, w_bytes, y_bytes, arena_bytes;
    uint64_t cold_h2d_bytes, hot_h2d_bytes, d2h_bytes, compute_ns;
} k2rt_card_shard_v1;
typedef struct {
    uint32_t m, n, k, guard_bytes, axis, count, ordinal, sku;
    uint64_t generation, workspace_bytes, replicated_bytes, gather_bytes;
    uint64_t cold_ns, resident_ns, compute_ns, merge_ns;
    k2rt_card_shard_v1 shards[K2RT_CARD_MAX_PDS];
    char bdf[13];
    uint8_t reserved[3];
} k2rt_card_plan_v1;
/* A logical row partition may require multiple physical chunks. The last
 * chunk on each domain can be shorter. Each allocation includes overhead
 * (e.g. two guards) and is rounded up to 256 B. reserve_bytes per active
 * PD excludes that much free space for outputs and other workspace.
 * budget_bytes caps total charged bytes including reservations.
 * mode AUTO prefers one domain if feasible. SPLIT_M requires two. */
typedef struct {
    uint64_t budget_bytes, rows, row_bytes, tile_rows;
    uint64_t reserve_bytes, max_chunk_bytes, overhead_bytes;
    uint32_t mode, reserved;
} k2rt_card_rows_v1;
typedef struct {
    uint32_t pd, reserved;
    uint64_t row0, rows, chunk_rows, chunks, chunk_bytes, charged_bytes;
} k2rt_card_row_shard_v1;
typedef struct {
    uint32_t ordinal, count;
    uint64_t generation, payload_bytes, charged_bytes;
    k2rt_card_row_shard_v1 shards[K2RT_CARD_MAX_PDS];
    char bdf[13];
    uint8_t reserved[3];
} k2rt_card_row_plan_v1;
typedef struct {
    uint32_t major, minor, bytes, reserved;
    /* Group up to 64 descriptors by BDF. PD IDs 0 and 1 are local to a
     * physical card. Logical ordinals start at 0 in sorted
     * BDF order. Members are sorted by PD. No ownership or reservation. */
    k2rt_status (*discover)(const k2rt_card_pd_v1 *pds, uint32_t count,
                            uint32_t ordinal, k2rt_card_info_v1 *out);
    k2rt_status (*plan)(const k2rt_card_info_v1*, const k2rt_card_fc_v1*,
                        k2rt_card_plan_v1 *out);
    /* Rediscover immediately before reservation, then compare the plan
     * against the fresh snapshot and original request. */
    k2rt_status (*validate)(const k2rt_card_info_v1*, const k2rt_card_fc_v1*,
                            const k2rt_card_plan_v1*);
    k2rt_status (*plan_rows)(const k2rt_card_info_v1*, const k2rt_card_rows_v1*,
                             k2rt_card_row_plan_v1*);
} k2rt_card_plan_api_v1;
k2rt_status k2rt_card_plan_get_api(const k2rt_request*, void*, uint32_t*);
static inline k2rt_status k2rt_card_planner_v1(k2rt_card_plan_api_v1 *api) {
    const k2rt_request r = {1,0,0,0,sizeof(*api)};
    uint32_t written = 0;
    k2rt_status rc = k2rt_card_plan_get_api(&r,api,&written);
    if (rc != K2RT_OK) return rc;
    if (written != sizeof(*api) || api->major != 1 || api->minor || api->reserved ||
        api->bytes != written || !api->discover || !api->plan || !api->validate ||
        !api->plan_rows)
        return K2RT_VERSION;
    return K2RT_OK;
}
#ifdef __cplusplus
}
#endif
#endif
