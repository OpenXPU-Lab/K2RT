#include <cassert>
#include <cstdint>
#include <cstring>
#define __device__
#define __global__
#define __local__
#define _global_ptr_
static unsigned cl,core,count=16;
static unsigned cluster_id(){return cl;}
static unsigned core_id(){return core;}
static unsigned core_num(){return count;}
static void move_line(const void *src,void *dst,size_t len){
    assert(!(uintptr_t(src)%64 || uintptr_t(dst)%64 || len%64));
    std::memcpy(dst,src,len);
}
#define GM2LM(a,b,n) move_line(a,b,n)
#define LM2GM(a,b,n) move_line(a,b,n)
#include "attention.xpu"
extern "C" void emulate_q8(const unsigned *req,const unsigned *pages,float *out){
    for(cl=0;cl<4;++cl) for(core=0;core<16;++core) k2rt_paged_q8(req,pages,out);
}
