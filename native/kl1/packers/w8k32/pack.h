/* SPDX-License-Identifier: Apache-2.0 */
#pragma once
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Pack contiguous GGUF Q8_0 rows. Complete tiles may be streamed. A short
 * final N32 tile is zero-filled. Callers own all buffers. No write on error. */
int k2rt44_pack_w8_k32(unsigned k, unsigned n, const void *raw, size_t bytes,
                       void *w, size_t nw, void *d, size_t nd);
#ifdef __cplusplus
}
#endif
