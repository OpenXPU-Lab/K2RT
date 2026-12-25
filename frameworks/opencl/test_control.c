/* Test-only x86 execution of the actual Clang-compiled OpenCL work item. */
#include <stddef.h>
#include <stdint.h>
#include <assert.h>
extern void mm(const int8_t *,const int8_t *,int32_t *);
static size_t gid[2];
size_t _Z13get_global_idj(unsigned i) { assert(i<2); return gid[i]; }
void cpu_oracle(const int8_t *a,const int8_t *b,int32_t *y) {
    for (gid[1]=0;gid[1]<M;++gid[1])
        for (gid[0]=0;gid[0]<N;++gid[0]) mm(a,b,y);
}
