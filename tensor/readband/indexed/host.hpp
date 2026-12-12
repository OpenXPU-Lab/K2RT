#include <cstddef>
#define K2RT_INDEX_HOST
#define __global__
#define __local__
#define _global_ptr_
unsigned cluster_id();
unsigned core_id();
unsigned core_num();
void GM2LM(const unsigned*,unsigned*,size_t);
void LM2GM(const unsigned*,unsigned*,size_t);
