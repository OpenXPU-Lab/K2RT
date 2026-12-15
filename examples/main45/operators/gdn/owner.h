/* SPDX-License-Identifier: Apache-2.0 */
#ifndef K2RT45_GDN_OWNER_H
#define K2RT45_GDN_OWNER_H
#include "k2rt41_op.h"
#include "provider.h"

#ifdef __cplusplus
extern "C" {
#endif

#define K2RT45_GDN_OPERATION "gdn.stages.m1"
#define K2RT45_GDN_IMPLEMENTATION "k2rt45_gdn_stages_m1"
#define K2RT45_GDN_NUMERIC "gdn-conv4-plus-tree32-f32-ftz-no-fma-v1"
#define K2RT45_GDN_DESIGN "734b18d15e90763c32fc185098bdd07f051e81e85d05dd4564a0ea3fd2d51bd7"
#define K2RT45_GDN_CONV_ELF "57ae94d7eebe2289b0f7729c18afdacdf689546937ea0571a6135b48f62f5f16"
#define K2RT45_GDN_CONV_IMAGE "59000892cad64cfd2e6c93c55e83086f702f575861eb4e954ce00f2e22c4cbda"
#define K2RT45_GDN_RECUR_ELF "54cccae798a2d453e3b7b8e97b924486a4798b82e2ef88024540a749045850c1"
#define K2RT45_GDN_RECUR_IMAGE "eb7f2602a3357ac98519bf1430b49c848a66439840162c93b81f5ea3a5e96ad9"

enum k2rt45_gdn_role {
    K2RT45_GDN_R, K2RT45_GDN_ROW, K2RT45_GDN_TAPS, K2RT45_GDN_NEXT_R,
    K2RT45_GDN_RAW, K2RT45_GDN_STATUS, K2RT45_GDN_S, K2RT45_GDN_PACKET,
    K2RT45_GDN_NEXT_S, K2RT45_GDN_Y, K2RT45_GDN_COUNT
};

typedef struct {
    const char *name, *layout;
    uint32_t access, rank;
    uint64_t bytes, dimensions[2], strides[2];
} k2rt45_gdn_storage_v1;

/* Called on the session opening thread. The binding lives for the full owner
 * generation and holds admitted CL handles for the two image SHA pairs above.
 *
 * acquire checks physical apertures and non-aliasing, image identity, PD,
 * owner, generation and current write IDs, sequence cell and step identity,
 * tensor value domains, and reserves all writes atomically. Status must be
 * cleared before acquire returns true. Returning false leaves no reservations.
 *
 * check_outputs must read all status records and require 1 followed by fifteen
 * 0 words in each. It also validates all returned state and Y for the operator's
 * nonfinite failure encoding. It may read back, but must not write or submit.
 * The adapter counts such transfers separately from native launch/wait times.
 *
 * finish atomically commits R, S, raw and Y on success, dropping the private
 * status. On failure it withdraws staged writes and must leave old R/S current.
 * The owner retires the session if retire is set. Hooks must not throw or
 * reinvoke this entry. The same request must remain stable through completion.
 */
typedef struct {
    uint32_t size, pd;
    uint64_t owner, generation, conv_kernel, recur_kernel;
    k2rt_v04_session *native;
    const char *manifest_sha256;
    void *context;
    int (*acquire)(void *, const k2rt41_request_v1 *);
    int (*check_outputs)(void *, const k2rt41_request_v1 *);
    void (*finish)(void *, const k2rt41_request_v1 *, int);
    uint32_t retire;
} k2rt45_gdn_binding_v1;

const k2rt45_gdn_storage_v1 *k2rt45_gdn_storage_specs_v1(void);
int32_t k2rt45_gdn_stages_m1_v1(void *, const k2rt41_request_v1 *, k2rt41_stats_v1 *);

#ifdef __cplusplus
}
#endif
#endif
