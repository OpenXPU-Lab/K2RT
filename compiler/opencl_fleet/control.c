/* Test-only. No SDK or driver linkage. */
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include "kl1.h"
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
extern void ENTRY(const int8_t *,const int8_t *,int32_t *);
static size_t gid[2];
size_t _Z13get_global_idj(unsigned i) { return gid[i]; }
EXPORT void oracle(const int8_t *a,const int8_t *b,int32_t *y) {
    for (gid[1]=0;gid[1]<M;gid[1]++)
        for (gid[0]=0;gid[0]<N;gid[0]++)
            ENTRY(a,b,y);
}
extern void q1(void *,void *,void *);
extern void q2(void *,void *,void *);
static uint32_t calls, fail_at;
static int expected_route;
EXPORT void reset(int route,uint32_t fail) { calls=0; fail_at=fail; expected_route=route; }
EXPORT uint32_t count(void) { return calls; }
int k2rt_kl1_run_one(int hal,const int8_t *x,const int8_t *w1,
                     const uint8_t *shifts,const int8_t *w2,int32_t *y) {
    if (hal!=expected_route) return K2RT_INVALID;
    if (++calls==fail_at) return K2RT_BACKEND;
    int32_t in[16], a[1040], b[512], t[16];
    memcpy(in,x,64);
    memcpy(a,w1,4096);
    memcpy(a+1024,shifts,64);
    memcpy(b,w2,2048);
    q1(in,a,t);
    q2(t,b,y);
    return 0;
}
EXPORT int32_t k2rt_opencl_affine(int32_t,const uint64_t *,const int8_t *,uint64_t,
                                  const int8_t *,uint64_t,int32_t *,uint64_t,uint32_t *);
