#include <cstring>
#define __device__
#define __global__
#define __local__
#define _global_ptr_
#define GM2LM(a,b,n) std::memcpy(b,a,n)
#define LM2GM(a,b,n) std::memcpy(b,a,n)
static unsigned cl,k;
static unsigned cluster_id() {return cl;}
static unsigned core_id() {return k;}
static unsigned core_num() {return 16;}
#include "../project.xpu"

#if PACKED_BITS==4
#define MOCK emulate_i4
#else
#define MOCK emulate_ptq
#endif
extern "C" void MOCK(const unsigned *x,const unsigned *w,unsigned *y) {
    for(cl=0;cl<4;cl++) for(k=0;k<16;k++) ENTRY(x,w,y);
}
