// Compile the real transport, substituting only the device identity and DMA intrinsics.
// Visit all 64 logical identities in permutation order, including the 48 guarded lanes.
#include <cassert>
#include <cstdint>
#include <cstring>
#define K2RT_HOST_TRANSPORT 1
#define __device__
#define __global__
#define __local__
#define _global_ptr_
static unsigned cl, id, copies, stores;
static const unsigned *in_base,*w_base;
static unsigned *out_base;
static unsigned cluster_id() { return cl; }
static unsigned core_id() { return id; }
static unsigned core_num() { return 16; }
static void GM2LM(const unsigned *src,unsigned *dst,unsigned n) {
    assert(id<4 && !(reinterpret_cast<uintptr_t>(dst)%64));
    const unsigned k=4*cl+id;
    if (!copies) { assert(src==in_base && n==(STAGE==1?64:1024)); }
    else if (copies==1) {
        const unsigned bytes=STAGE==1?256:128;
        assert(src==w_base+bytes/4*k && n==bytes);
    } else {assert(copies==2 && STAGE==1 && src==w_base+1024 && n==64);}
    ++copies;
    std::memcpy(dst,src,n);
}
static void LM2GM(const unsigned *src,unsigned *dst,unsigned n) {
    assert(id<4 && !stores && !(reinterpret_cast<uintptr_t>(src)%64));
    assert(dst==out_base+16*(4*cl+id) && n==64);
    for (unsigned i=STAGE;i<16;i++) assert(!src[i]);
    ++stores;
    std::memcpy(dst,src,n);
}
#include "../rows16.xpu"
#if STAGE==1
#define HOST_NAME q1
#else
#define HOST_NAME q2
#endif
extern "C" void HOST_NAME(void *x,void *w,void *out) {
    in_base=(const unsigned*)x; w_base=(const unsigned*)w; out_base=(unsigned*)out;
    unsigned seen=0;
    for (unsigned i=0;i<64;i++) {
        const unsigned lane=(i*29+7)%64;
        cl=lane/16; id=lane%16; copies=stores=0;
        ENTRY(in_base,w_base,out_base);
        if (id<4) {
            assert(stores==1 && copies==(STAGE==1?3u:2u));
            seen|=1u<<(4*cl+id);
        } else assert(!stores && !copies);
    }
    assert(seen==65535);
}
