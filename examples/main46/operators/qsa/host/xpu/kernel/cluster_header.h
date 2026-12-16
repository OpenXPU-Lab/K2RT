/* SPDX-License-Identifier: Apache-2.0 */
#pragma once
#include <cstddef>
#include <cstring>
#define __device__
#define __global__
#define __local__
#define _global_ptr_
extern int host_core, host_cluster;
inline int core_id() { return host_core; }
inline int cluster_id() { return host_cluster; }
inline int core_num() { return 16; }
inline int cluster_num() { return 4; }
inline void GM2LM(const void *src, void *dst, std::size_t n) { std::memcpy(dst,src,n); }
inline void LM2GM(const void *src, void *dst, std::size_t n) { std::memcpy(dst,src,n); }
