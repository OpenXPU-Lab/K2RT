/* SPDX-License-Identifier: Apache-2.0 */
#ifndef K2RT_MODEL_Q4_H
#define K2RT_MODEL_Q4_H
#include "k2rt_dense_q4.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct { uint64_t id; } k2rt_model_q4_token;
enum { K2RT_MODEL_Q4_NEOX = 1 };
enum { K2RT_MODEL_Q4_V7 = 1, K2RT_MODEL_Q4_WAVE102 = 2, K2RT_MODEL_Q4_WAVE60 = 4 };

typedef struct {
    uint64_t expected_pci;
    const void *common_runtime; /* Address of the same Common runtime mutex. */
    uint32_t flags, reserved;
} k2rt_model_q4_config;

typedef struct {
    uint64_t generation, uploads, packed_capacity, written_primary_bytes, readbacks;
    uint32_t route, flags;
    int32_t failed, last_sdk;
} k2rt_model_q4_state;

typedef struct {
    uint32_t major, minor, bytes, reserved;
    /* existing may be an exclusively owned, still-unuploaded CommonQ4Weight.
     * Ownership of that object transfers only on success, never the storage.
     * A null existing constructs a Common object in the caller's packed span. */
    k2rt_status (*attach)(const k2rt_dense_shape_v1 *, const k2rt_model_q4_config *,
                          const k2rt_dense_span_v1 *packed, uint64_t packed_capacity,
                          void *existing, k2rt_model_q4_token *);
    k2rt_status (*upload)(const k2rt_model_q4_token *, const void *raw, uint64_t bytes);
    /* Share the stable Common object under runtime_mutex; caller retains the
     * model lifetime for all graph use. The snapshot generation changes on repack. */
    k2rt_status (*borrow_common)(const k2rt_model_q4_token *, const void *common_runtime, void **out);
    k2rt_status (*state)(const k2rt_model_q4_token *, k2rt_model_q4_state *);
    /* Explicit diagnostic D2H, restricted to the current uploaded prefix. */
    k2rt_status (*read_packed)(const k2rt_model_q4_token *, uint64_t generation, uint64_t offset,
                               void *out, uint64_t bytes);
    /* The caller keeps the borrowed root until the token clears. */
    k2rt_status (*detach)(k2rt_model_q4_token *);
} k2rt_model_q4_api_v1;

k2rt_status k2rt_dense_model_q4_get_api(const k2rt_request *, void *, uint32_t *written);
#ifdef __cplusplus
}
#endif
#endif
