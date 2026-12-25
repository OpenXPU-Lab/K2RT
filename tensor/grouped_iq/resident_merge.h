#ifndef K2RT_RESIDENT_EXPERT_MERGE_H
#define K2RT_RESIDENT_EXPERT_MERGE_H

#include "k2rt_native_arena.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
    K2RT_EXPERT_MERGE_MAGIC = 0x314d5845u,
    K2RT_EXPERT_MERGE_VERSION = 1,
    K2RT_EXPERT_MERGE_EXPERTS = 256,
    K2RT_EXPERT_MERGE_SLOTS = 8,
    K2RT_EXPERT_MERGE_WIDTH = 2048,
    K2RT_EXPERT_MERGE_WORKERS = 16,
    K2RT_EXPERT_MERGE_ROUTE_BYTES = 128,
    K2RT_EXPERT_MERGE_PLANE_BYTES = K2RT_EXPERT_MERGE_WIDTH * 4,
    K2RT_EXPERT_MERGE_DOWN_BYTES = K2RT_EXPERT_MERGE_SLOTS * K2RT_EXPERT_MERGE_PLANE_BYTES,
    K2RT_EXPERT_MERGE_RECEIPT_BYTES = K2RT_EXPERT_MERGE_WORKERS * 64,
    K2RT_EXPERT_MERGE_RESULT_BYTES = K2RT_EXPERT_MERGE_PLANE_BYTES + K2RT_EXPERT_MERGE_RECEIPT_BYTES,
    K2RT_EXPERT_MERGE_COMPLETE = 1,
    K2RT_EXPERT_MERGE_BAD_ROUTE = 2,
    K2RT_EXPERT_MERGE_NONFINITE = 3
};

/* Little-endian GM record. Router slots and their scores are in graph order.
 * Physical IDs label each of the eight compact planes independently. */
typedef struct {
    uint32_t magic, version, generation_lo, generation_hi;
    uint32_t router_ids[K2RT_EXPERT_MERGE_SLOTS];
    uint32_t physical_ids[K2RT_EXPERT_MERGE_SLOTS];
    uint32_t weight_bits[K2RT_EXPERT_MERGE_SLOTS];
    uint32_t reserved[4];
} k2rt_expert_merge_route_v1;

typedef struct {
    uint32_t magic, version, generation_lo, generation_hi, worker, status;
    uint32_t reserved[10];
} k2rt_expert_merge_receipt_v1;

/* Optional host ingress. A device-side router can write the same wire record.
 * The caller assigns a fresh nonzero generation for every submission. */
k2rt_status k2rt_expert_merge_prepare_v1(uint64_t generation,
    const uint32_t router_ids[8], const uint32_t physical_ids[8], const float weights[8],
    k2rt_expert_merge_route_v1 *out);

/* Plan an external-queue submission using three live native ranges. Submit
 * the verified entry with arguments [route, down, result] on that owner's PD.
 * The caller holds all ranges through the external completion fence. */
k2rt_status k2rt_expert_merge_args_v1(const k2rt_native_range_v1 ranges[3], uint64_t args[3]);

/* Check all completion lines after the queue fence before publishing any
 * result. Receipt lines start at byte K2RT_EXPERT_MERGE_PLANE_BYTES. */
k2rt_status k2rt_expert_merge_check_v1(uint64_t generation, const void *receipts,
    uint32_t receipt_bytes);

#ifdef __cplusplus
}
#endif
#endif
