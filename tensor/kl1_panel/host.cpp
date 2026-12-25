#include <cstdint>
#include <cstdlib>
#include <cstring>
#define K2RT_PANEL_HOST
#define __global__
#define __device__
#define __local__
#define _global_ptr_
static thread_local unsigned lane;
static thread_local uint64_t input_bytes, weight_bytes, output_bytes;
static thread_local const unsigned char *wbase;
static thread_local const float *xbase;
static thread_local float *ybase;
static thread_local size_t wlen, xlen, ylen;

static bool contained(const void *p, const void *base, size_t size, size_t bytes) {
    auto a=reinterpret_cast<uintptr_t>(p), b=reinterpret_cast<uintptr_t>(base);
    return !(a%64 || bytes%64) && a>=b && bytes<=size && a-b<=size-bytes;
}
static void GM2LM(const void *p,void *target,size_t bytes) {
    if (contained(p,wbase,wlen,bytes)) weight_bytes+=bytes;
    else if (contained(p,xbase,xlen,bytes)) input_bytes+=bytes;
    else std::abort();
    std::memcpy(target,p,bytes);
}
static void LM2GM(const void *p,void *target,size_t bytes) {
    if (!contained(target,ybase,ylen,bytes)) std::abort();
    output_bytes+=bytes;
    std::memcpy(target,p,bytes);
}
static unsigned cluster_num() {return 4;}
static unsigned core_num() {return 16;}
static unsigned cluster_id() {return lane/4;}
static unsigned core_id() {return lane%4;}

#define ENTRY panel_prefill
#define PANEL_DECODE 0
#include "panel.xpu"
#undef ENTRY
#undef PANEL_DECODE
#define ENTRY panel_decode
#define PANEL_DECODE 1
#include "panel.xpu"

extern "C" void k2rt_v03_panel(const unsigned char *w, const float *x, float *y,
                                unsigned n, unsigned k, unsigned t, uint64_t *ledger) {
    uint64_t read_x=0,read_w=0,written=0;
#pragma omp parallel for schedule(static) reduction(+:read_x,read_w,written)
    for (int i=0;i<16;++i) {
        lane=i;
        wbase=w;
        xbase=x;
        ybase=y;
        wlen=n*(k/32)*34;
        xlen=t*k*4;
        ylen=t*n*4;
        input_bytes=weight_bytes=output_bytes=0;
        if (t==1) panel_decode(w,x,y,n,k,t);
        else panel_prefill(w,x,y,n,k,t);
        read_x+=input_bytes;
        read_w+=weight_bytes;
        written+=output_bytes;
    }
    ledger[0]=read_x;
    ledger[1]=read_w;
    ledger[2]=written;
}
