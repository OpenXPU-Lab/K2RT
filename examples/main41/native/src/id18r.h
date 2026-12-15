/* SPDX-License-Identifier: Apache-2.0 */
#ifndef K2RT_ID18R_H
#define K2RT_ID18R_H
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Host load time only. GGUF IQ2_S type 22, little-endian contiguous rows.
   Caller pins tensor identity before use. Exact disjoint destination extent.
   Return zero on success, -1 on invalid shape/size/alias/nonfinite scale.
   ID18-R keeps 82 bytes per 256 weights, including signed zero and subnormals. */
int k2rt_iq2s_id18r_pack(const uint8_t *src, size_t bytes, uint32_t k, uint32_t n,
                         uint8_t *dst, size_t capacity);
/* Two disjoint-from-destination K2048 N512 sources, one K2048 N1024 panel.
   Do not concatenate independently packed panels. */
int k2rt_iq2s_id18r_pair(const uint8_t *gate, size_t ng, const uint8_t *up, size_t nu,
                         uint8_t *dst, size_t capacity);
/* Caller verifies the compact grid SHA and the resulting 8256-byte ROM before binding. */
int k2rt_iq2s_id18r_rom(const uint8_t *grid, size_t bytes, uint8_t *dst, size_t capacity);
#ifdef __cplusplus
}
#endif
#endif
