// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "kl1_encoder/host.h"

// Extra vector operations for the CPU-only rows12 host tests.
inline void _x256_svadd_ls(float a, const float* b, float* out) {
    for (unsigned i = 0; i < 8; ++i) out[i] = a + b[i];
}
inline void _x256_svmul_ls(float a, const float* b, float* out) {
    for (unsigned i = 0; i < 8; ++i) out[i] = a * b[i];
}
inline void _x256_vvmul_ls(const float* a, const float* b, float* out) {
    for (unsigned i = 0; i < 8; ++i) out[i] = a[i] * b[i];
}
