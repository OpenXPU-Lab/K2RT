/* SPDX-License-Identifier: Apache-2.0 */
#ifndef K2RT41_IQ2S_OPERATOR_H
#define K2RT41_IQ2S_OPERATOR_H

#include "k2rt41_op.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Both formats share the original plan ABI and sparse MAC17 intermediates.
   Compressed banks, lookup ROM, decoder and arithmetic contract are format-specific. */
#define K2RT41_IQ3XXS_IMPLEMENTATION "iq3_xxs.tile98.mac17.fold21.v1"
#define K2RT41_IQ3XXS_NUMERIC "iq3_xxs.q8_k.ordered.divide4last.fold21.combine13.v1"
#define K2RT41_IQ3XXS_ROM_SHA256 "fe08b927bf876f829c9afb0796d3ee725f7dd1de0442283e4f0e344a1d89ffb2"
#define K2RT41_IQ2S_OPERATION "moe.top8"
#define K2RT41_IQ2S_IMPLEMENTATION "iq2_s.id18r.mac17.v1"
#define K2RT41_IQ2S_FAST_IMPLEMENTATION "iq2_s.id18r.mac17.fold21.v1"
#define K2RT41_IQ2S_FAST_NUMERIC "iq2_s.q8_k.ordered.int32-k256-fp32-rne-gradual.combine13.v1.halfbound-verified"
#define K2RT41_IQ2S_SIMD_IMPLEMENTATION "iq2_s.id18r.mac17.fold20.v1"
#define K2RT41_IQ2S_SIMD_NUMERIC "iq2_s.q8_k.ordered.int32-k256-fp32-rne-gradual.combine13.v1"
#define K2RT41_IQ2S_NUMERIC "iq2_s.q8_k.ordered.fold17.combine13.v1"
#define K2RT41_IQ2S_ROM_SHA256 "4630c44a2b612b6fa1db2b9766a493f2dcb5d4effe35b21bd3313420653797f3"
#define K2RT41_IQ2S_MIN_NONZERO_BITS UINT32_C(0x2b800000)
#define K2RT41_IQ2S_MAX_MAGNITUDE_BITS UINT32_C(0x5f800000)

enum {
    K2RT41_IQ2S_X, K2RT41_IQ2S_COEFF, K2RT41_IQ2S_ROM, K2RT41_IQ2S_GU_BANK, K2RT41_IQ2S_DOWN_BANK,
    K2RT41_IQ2S_GU_Q, K2RT41_IQ2S_GU_DA, K2RT41_IQ2S_GU_STATUS, K2RT41_IQ2S_GU_W, K2RT41_IQ2S_GU_P,
    K2RT41_IQ2S_PAIRS, K2RT41_IQ2S_H,
    K2RT41_IQ2S_DOWN_Q, K2RT41_IQ2S_DOWN_DA, K2RT41_IQ2S_DOWN_STATUS, K2RT41_IQ2S_DOWN_W, K2RT41_IQ2S_DOWN_P,
    K2RT41_IQ2S_DOWN, K2RT41_IQ2S_Y, K2RT41_IQ2S_VIEWS,
    K2RT41_IQ2S_TOP = 8, K2RT41_IQ2S_EXPERT_COUNT = 256, K2RT41_IQ2S_COMMANDS = 52,
    K2RT41_IQ2S_MAX_ARGS = 6, K2RT41_IQ2S_CL = 1, K2RT41_IQ2S_SDNN = 2,
};

enum {
    K2RT41_IQ2S_ENCODE, K2RT41_IQ2S_DECODE, K2RT41_IQ2S_MAC, K2RT41_IQ2S_FOLD, K2RT41_IQ2S_COMBINE,
    K2RT41_IQ2S_KERNELS,
};

enum {
    K2RT41_IQ2S_VIEW_ARG = 1, K2RT41_IQ2S_U32_ARG = 2,
};
#define K2RT41_IQ2S_NO_DEPENDENCY UINT32_MAX

enum {
    K2RT41_IQ2S_CAP_ORDERED_CL_SDNN = 1u << 0,
    K2RT41_IQ2S_CAP_BORROW_CHECKS = 1u << 1,
    K2RT41_IQ2S_CAP_WRITE_RESERVATIONS = 1u << 2,
    K2RT41_IQ2S_CAP_NUMERIC_VALIDATION = 1u << 3,
    K2RT41_IQ2S_CAP_ALL = 15u,
    /* Trusted owner only. During preflight and reservation verify both immutable banks
       were scanned for Fold21, the pinned ROM and bounded encoder are used, and
       ordered MAC17 is the only source of P. Never infer this from the request. */
    K2RT41_IQ2S_CAP_HALFBOUND = 1u << 5,
    K2RT41_IQ2S_CAP_STATUS_READBACK = 1u << 4,
    K2RT41_IQ2S_GU_STATUS_BYTES = 64,
    K2RT41_IQ2S_DOWN_STATUS_BYTES = 512,
    K2RT41_IQ2S_COMPLETE_RETIRED = 1u << 0,
    K2RT41_IQ2S_COMPLETE_NUMERIC_VALID = 1u << 1,
    K2RT41_IQ2S_COMPLETE_WRITE_IDS_VALID = 1u << 2,
    K2RT41_IQ2S_COMPLETE_ALL = 7u,
};

typedef struct {
    const char *name, *dtype, *layout;
    uint32_t access, rank;
    uint64_t bytes, dims[5], strides[5];
} k2rt41_iq2s_view_spec_v1;

typedef struct {
    uint64_t binding; /* Owner capability, never an address. */
    const char *symbol, *raw_sha256, *elf_sha256, *loader_sha256;
    uint32_t engine, clusters, cores, pc, raw_bytes, loader_bytes, scale_row_bytes;
} k2rt41_iq2s_kernel_v1;

typedef struct {
    uint32_t kind, role, access, u32;
    uint64_t offset, bytes; /* Relative to the borrowed view range. */
} k2rt41_iq2s_arg_v1;

typedef struct {
    uint32_t kernel, argc, dependency, expert; /* Expert index or UINT32_MAX. */
    k2rt41_iq2s_arg_v1 args[K2RT41_IQ2S_MAX_ARGS];
} k2rt41_iq2s_command_v1;

typedef struct {
    uint32_t size, pd, count, status_d2h_bytes;
    uint64_t owner, generation, stream;
    const char *manifest_sha256;
    const k2rt41_view_v1 *views;
    const k2rt41_iq2s_kernel_v1 *kernels;
    uint32_t experts[K2RT41_IQ2S_TOP];
    k2rt41_iq2s_command_v1 commands[K2RT41_IQ2S_COMMANDS];
} k2rt41_iq2s_plan_v1;

typedef struct {
    uint32_t size, flags, gu_status_mask, down_status_mask;
    uint32_t gu_status_d2h_bytes, down_status_d2h_bytes;
    uint64_t write_id;
    k2rt41_stats_v1 stats;
} k2rt41_iq2s_completion_v1;

/* Preflight is read-only. Resolve every view and command against live allocation, write-ID,
   access, alias, alignment, aperture, and same-stream bounds. Verify pinned image identities,
   packed ROM, expert bank slot identity, X input provenance, and finite normalized coefficients
   in the declared order. Verify that H activation bounds and later arithmetic predicates will
   be independently enforced in the same stream. Return UNSUPPORTED before submit
   if those capabilities are absent. No kernel, copy, host readback, or write reservation here. */
typedef int32_t (*k2rt41_iq2s_preflight_v1)(void *, const k2rt41_iq2s_plan_v1 *);

/* Submit atomically rechecks preflight and reserves all write IDs before enqueue. A nonzero
   ticket identifies a submitted or possibly submitted batch, including a partial failure.
   No address escapes the owner. Every queued command depends on its predecessor. */
typedef int32_t (*k2rt41_iq2s_submit_v1)(void *, const k2rt41_iq2s_plan_v1 *, uint64_t *ticket);

/* Called once after every submit attempt. A zero ticket also permits failed-submit cleanup.
   Drain or quarantine incomplete work and invalidate reserved writes on failure. A successful
   return with COMPLETE_ALL attests retirement and verified numeric output/write IDs. GU/Down
   status masks attest the successful encoder rows, each bit independently verified. The caller
   may opt into owner readback of exactly the GU and Down status records via CAP_STATUS_READBACK.
   Account those copies in their separate completion fields and the shared D2H byte total.
   The caller publishes Y after operator OK. Descriptors are borrowed until complete returns. On quarantine
   the owner keeps its own descriptors, blocks affected writes, and does not release live storage. */
typedef int32_t (*k2rt41_iq2s_complete_v1)(void *, uint64_t ticket, int32_t submit_status,
                                         k2rt41_iq2s_completion_v1 *);

typedef struct {
    uint32_t size, pd, capabilities, kernel_count;
    uint64_t owner, generation, stream;
    const char *manifest_sha256;
    const k2rt41_iq2s_kernel_v1 *kernels;
    void *owner_context;
    k2rt41_iq2s_preflight_v1 preflight;
    k2rt41_iq2s_submit_v1 submit;
    k2rt41_iq2s_complete_v1 complete;
} k2rt41_iq2s_borrow_v1;

const k2rt41_iq2s_view_spec_v1 *k2rt41_iq3xxs_view_specs_v1(void);
const k2rt41_iq2s_kernel_v1 *k2rt41_iq3xxs_kernel_specs_v1(void);
const k2rt41_iq2s_view_spec_v1 *k2rt41_iq2s_view_specs_v1(void);
const k2rt41_iq2s_kernel_v1 *k2rt41_iq2s_fast_specs_v1(void);
const k2rt41_iq2s_kernel_v1 *k2rt41_iq2s_simd_specs_v1(void);
const k2rt41_iq2s_kernel_v1 *k2rt41_iq2s_kernel_specs_v1(void); /* Identity templates with zero bindings. */
int32_t k2rt41_iq2s_prepare_v1(const k2rt41_iq2s_borrow_v1 *, const k2rt41_request_v1 *, k2rt41_iq2s_plan_v1 *);
int32_t k2rt41_iq2s_top8_v1(void *session, const k2rt41_request_v1 *, k2rt41_stats_v1 *);

#ifdef __cplusplus
}
#endif
#endif
