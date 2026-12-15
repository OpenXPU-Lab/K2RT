/* SPDX-License-Identifier: Apache-2.0 */
#ifndef K2RT41_OP_H
#define K2RT41_OP_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
enum { K2RT41_READ=1, K2RT41_WRITE=2, K2RT41_HBM=1, K2RT41_L3=2 };
enum { K2RT41_OK=0, K2RT41_UNSUPPORTED=1, K2RT41_INVALID=-1, K2RT41_FAILED=-2 };
/* All names point to immutable strings valid until completion. No physical addresses here. */
typedef struct {
    uint32_t size, pd, pool, access;
    uint64_t owner, generation, allocation, write_id, offset, bytes;
    const char *name, *dtype, *layout;
    uint32_t rank, alignment;
    const uint64_t *dims, *byte_strides; /* block dimensions for packed axes */
} k2rt41_view_v1;
typedef struct {
    uint32_t size, count;
    const char *operation, *implementation, *numeric_contract, *manifest_sha256;
    const k2rt41_view_v1 *views; /* includes caller-owned workspace and tables */
    const void *params;
    uint64_t params_bytes;
} k2rt41_request_v1;
typedef struct {
    uint32_t size, launches, waits, reserved;
    uint64_t h2d_bytes, d2h_bytes, d2d_bytes, peer_bytes, submit_ns, wait_ns;
} k2rt41_stats_v1;
/* A trusted in-process operator borrows the runtime session. Never free its views.
   Unsupported is permitted only before submission. OK means outputs are complete. */
typedef int32_t (*k2rt41_operator_v1)(void *session, const k2rt41_request_v1 *, k2rt41_stats_v1 *);
#ifdef __cplusplus
}
#endif
#endif
