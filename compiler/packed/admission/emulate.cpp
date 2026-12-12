// Test-only. Run the pinned LLVM arithmetic with the generated transport.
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
enum { TILE_GROUPS=40, DMA_WORDS=288, TILES=1, BLOCK_WORDS=7 };
#include "../transport.xpu"
extern "C" void emulate_llvm(const unsigned *x,const unsigned *w,unsigned *y) {
    for(cl=0;cl<4;cl++) for(k=0;k<16;k++) k2rt_packed(x,w,y);
}
