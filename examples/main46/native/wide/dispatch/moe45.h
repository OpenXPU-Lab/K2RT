// SPDX-License-Identifier: Apache-2.0
#ifndef K2RT_MOE45_NATIVE_H
#define K2RT_MOE45_NATIVE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#define K2RT_MOE45_NOEXCEPT noexcept
#else
#define K2RT_MOE45_NOEXCEPT
#endif

typedef struct k2rt_v04_session k2rt_v04_session;

enum {
    K2RT_MOE45_ABI = 2,
    K2RT_MOE45_HANDLE_COUNT = 16,
    K2RT_MOE45_A = 0,
    K2RT_MOE45_B = 1,
    K2RT_MOE45_VIEW_COUNT = 20,
    K2RT_MOE45_EXPERT_COUNT = 8,
    K2RT_MOE45_WIDTH = 2048,
};

enum k2rt_moe45_status {
    K2RT_MOE45_OK = 0,
    K2RT_MOE45_INVALID = 1,
    K2RT_MOE45_PREFLIGHT = 2,
    K2RT_MOE45_DISPATCH = 3,
    K2RT_MOE45_POSTFLIGHT = 4,
};

typedef struct {
    uint64_t id, offset, bytes;
} Moe45View;

typedef struct {
    uint64_t submit_wait_ns, launch_ns, wait_ns, launches, waits;
} Moe45Phase;

typedef struct {
    Moe45Phase phase[4]; /* GU encode, GU project, Down encode, Down project. */
    uint64_t abi_elapsed_ns, dispatch_elapsed_ns, validation_ns, h2d_bytes, d2h_bytes;
    uint64_t upload_ns, download_ns, compressed_weight_bytes, launch_attempts, launches, waits;
    uint64_t h_repair_h2d_bytes;
    uint32_t x_zero_words, h_zero_words, wsd_hits, invalid_h_rows, pending_mask, ambiguous_mask;
    uint32_t owner_must_retire;
    int32_t native_status, drain_status, precheck_status, postcheck_status, dispatch_status;
} Moe45Result;

/* Native17 opening thread only. Caller admits owner, binding identities, bytes,
 * layer and generation. Arrays are contiguous, row major, outputs disjoint.
 * handles[16]: encode,0,W13,fold11,combine,group13,Fold43E,gather,MAC43,
 * FoldM4,scatter,append,MAC8,Fold8,MAC16,Fold16. Pointer signature unchanged,
 * ABI 2 requires a 16-entry table on every call, including arm A.
 * views[rows][20] follow dispatch.h Slot; indices 12,14 must be zero.
 * experts[rows][8][2] = resident {GU,Down} WSD for ids[rows][8].
 * Read-only slots 2..5 may share exact views across rows. Repeated expert IDs
 * require identical weights. No other overlaps. All view offsets aligned 256 B.
 * scratch[capacity][2][4] in job order, GU then Down, {X,AR,P,Y}.
 * Per job of M rows, GU extents are {65536,320*M,262144*M,4096*M}
 * and Down extents are {16384,128*M,131072*M,8192*M}.
 * A uses only M1. B picks the largest of 16/8/4 that fits the unassigned
 * occurrences of the expert at the current position in row-major scan.
 * Jobs are ordered by first occurrence. Capacity equals job count.
 * rows 1..16, capacity 0..32. Scratch may be NULL for zero capacity.
 * x,y [rows][2048], coeff[rows][8]. Only success commits host y. The caller
 * discards device outputs on error. owner_must_retire forbids further reuse.
 * invalid_h_rows ORs the invalid expert slot masks. Counters cover all rows.
 */
#if defined(__GNUC__)
__attribute__((visibility("default")))
#endif
int32_t k2rt_moe45_run(k2rt_v04_session* session, uint32_t pd, uint32_t layer, uint32_t arm,
                       uint32_t rows, uint32_t capacity, const uint64_t* handles,
                       const Moe45View* views, const Moe45View* experts, const uint32_t* ids,
                       const Moe45View* scratch, const float* x, const float* coeff,
                       float* y, Moe45Result* out) K2RT_MOE45_NOEXCEPT;

#undef K2RT_MOE45_NOEXCEPT
#ifdef __cplusplus
}
#endif

#endif
