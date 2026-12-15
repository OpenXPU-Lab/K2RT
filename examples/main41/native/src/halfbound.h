// SPDX-License-Identifier: Apache-2.0
#ifndef K2RT_IQ2S_HALFBOUND_H
#define K2RT_IQ2S_HALFBOUND_H
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Load time only. One paired GU or Down expert, exact extent.
   The owner verifies K2RT41_IQ2S_ROM_SHA256 and binds this result to immutable
   panel content, slots, generation, write IDs and the ordered MAC17 producer.
   Returns 0 for an admitted panel, -1 for invalid data, 1 for a bound miss. */
int k2rt_iq2s_halfbound(const uint8_t *panel, size_t bytes, const uint8_t *rom, size_t rom_bytes);

#ifdef __cplusplus
}
#endif
#endif
