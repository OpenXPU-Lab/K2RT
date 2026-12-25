#pragma once

#include <cstddef>

#define K2RT_OFFLINE_MOCK
#define __device__
#define __global__
#define __local__
#define _global_ptr_

unsigned cluster_id();
unsigned core_id();
unsigned core_num();
void GM2LM(const void *source, void *dest, std::size_t bytes);
void LM2GM(const void *source, void *dest, std::size_t bytes);
