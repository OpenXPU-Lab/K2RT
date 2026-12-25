/* SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include <cstddef>

#define __global__
#define __device__
#define __local__
#define _global_ptr_

unsigned cluster_id();
unsigned core_id();
unsigned cluster_num();
unsigned core_num();
void GM2LM(const void *, void *, std::size_t);
void LM2GM(const void *, void *, std::size_t);
