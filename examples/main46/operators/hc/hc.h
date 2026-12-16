/* SPDX-License-Identifier: Apache-2.0 */
#ifndef K2RT46_HC_H
#define K2RT46_HC_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct k2rt_v04_session k2rt_v04_session;
typedef struct { uint64_t id, offset, bytes; } Hc46View;
enum Hc46Slot {
    HC46_WHD, HC46_DHD, HC46_WHU, HC46_DHU, HC46_X,
    HC46_QHD, HC46_ASHD, HC46_HD, HC46_LO, HC46_INJECT, HC46_QHU, HC46_ASHU, HC46_HU, HC46_Y, HC46_COUNT
};
typedef struct {
    uint64_t submit_ns, wait_ns;
    uint32_t attempts, launches, waits, retire;
    int32_t status, drain;
} Hc46Result;
/* The session owner lends validated current-generation HBM views in enum order
 * and SHA-bound encode/ordered/epi/HD handles (HD = ordered or P16). Hold exclusive ownership through
 * completion. Publish only Y and INJECT on return 0. Retire on retire=1, never retry. */
int32_t k2rt46_hc_v1(k2rt_v04_session *, uint32_t pd, const uint64_t handles[4],
                         const Hc46View views[HC46_COUNT], Hc46Result *);
#ifdef __cplusplus
}
#endif
#endif
