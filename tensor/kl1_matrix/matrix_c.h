#ifndef K2RT_KL1_MATRIX_C_H
#define K2RT_KL1_MATRIX_C_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The caller owns an explicit stream and has already selected its PD.
 * Open and all context operations use the stream's owning thread and PD.
 * Open publishes the handle only on success. The owner must successfully
 * complete the stream before destroy, then may release the stream itself. */
int kl1m_open(void *stream, void **context);
int kl1m_destroy(void *context);

/* Submit 1, 3 or 4 products on the borrowed stream, in order HH, HL, LH, LL.
 * m is the physical row count, and m/n/k are positive multiples of 32.
 * The caller zero-pads activation rows and keeps all buffers until completion.
 * Pointers are disjoint, 64 B aligned device views, each within one 4 GiB
 * aperture. Ah, Al are row-major m*k bytes. Wh, Wl are row-major n*k bytes.
 * P0..P3 are independent row-major m*n arrays of fp32. Every scale pointer
 * occupies its own 64 B slot. Input slots begin with 4 copies of max(abs)
 * and the first 4 floats of an output slot are writable by the SDK.
 * Pass NULL for unused pointers. The caller initializes output scale slots
 * with zero before first use, and owns the final device reduction and wait.
 * A nonzero return may leave submitted work in flight. */
int kl1m_run(void *context, void *stream, uint32_t m, uint32_t n, uint32_t k,
             uint32_t terms, void *const ptrs[16]);

/* Cold host encoding. raw is n*k/32 consecutive Q8_0 blocks of 34 bytes.
 * Output is [Wh][Wl if planes=2][maxWh 64 B][maxWl 64 B if planes=2].
 * out_bytes must cover planes*(n*k+64). Source and output must not overlap.
 * Scale slots hold 16 copies of max(abs). Each code plane uses [-127,127]. */
int kl1m_pack(const void *raw, size_t raw_bytes, uint32_t n, uint32_t k,
              uint32_t planes, void *out, size_t out_bytes);

#ifdef __cplusplus
}
#endif
#endif
