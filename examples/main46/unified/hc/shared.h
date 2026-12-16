/* SPDX-License-Identifier: Apache-2.0 */
#ifndef K2RT46_SHARED_H
#define K2RT46_SHARED_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct k2rt_v04_session k2rt_v04_session;
typedef struct { uint64_t id, offset, bytes; } Shared46View;
enum Shared46Slot {
    S46_WGU, S46_DGU, S46_WDOWN, S46_DDOWN, S46_GATE, S46_X,
    S46_QGU, S46_ASGU, S46_GU, S46_H, S46_QDOWN, S46_ASDOWN, S46_DOWN, S46_Y, S46_COUNT
};
typedef struct {
    uint64_t submit_ns, wait_ns;
    uint32_t attempts, launches, waits, retire;
    int32_t status, drain;
} Shared46Result;
/* The session owner lends validated current-generation HBM views in enum order
 * and SHA-bound encode/ordered/epi handles. Hold exclusive ownership through
 * completion. Publish only Y on return 0. Retire on retire=1, never retry. */
int32_t k2rt46_shared_v1(k2rt_v04_session *, uint32_t pd, const uint64_t handles[3],
                         const Shared46View views[S46_COUNT], Shared46Result *);
#ifdef __cplusplus
}
#endif
#endif
