/* SPDX-License-Identifier: Apache-2.0 */
#ifndef K2RT_IQ3XXS_TILE_H
#define K2RT_IQ3XXS_TILE_H
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Host load time only. GGUF IQ3_XXS type 18, little-endian contiguous rows.
   Caller pins tensor identity before use. Exact disjoint destination extent.
   Return zero on success, -1 on invalid shape/size/alias/nonfinite scale.
   IQ3_XXS keeps 98 bytes per 256 weights, including signed zero and subnormals. */
int k2rt_iq3xxs_tile_pack(const uint8_t *src, size_t bytes, uint32_t k, uint32_t n,
                         uint8_t *dst, size_t capacity);
/* Two disjoint-from-destination K2048 N512 sources, one K2048 N1024 panel.
   Do not concatenate independently packed panels. */
int k2rt_iq3xxs_tile_pair(const uint8_t *gate, size_t ng, const uint8_t *up, size_t nu,
                         uint8_t *dst, size_t capacity);
/* Caller verifies the 1152-byte GGML grid/sign SHA and the resulting 1216-byte ROM before binding. */
int k2rt_iq3xxs_tile_rom(const uint8_t *grid, size_t bytes, uint8_t *dst, size_t capacity);
#ifdef __cplusplus
}
#endif
#endif
