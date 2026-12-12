// Host test double only. The device build includes the manufacturer's headers.
#pragma once
#include <cassert>
#include <cstdint>
#include <cstring>
#define __device__
#define __global__
#define __local__
#define _global_ptr_
extern unsigned sim_cluster,sim_core,sim_copies,sim_vectors;
inline unsigned cluster_id(){return sim_cluster;}
inline unsigned core_id(){return sim_core;}
inline unsigned core_num(){return 16;}
inline void sim_copy(const void *from,void *to,unsigned n){
    assert(n==64 && !(reinterpret_cast<uintptr_t>(from)%64) && !(reinterpret_cast<uintptr_t>(to)%64));
    std::memcpy(to,from,n);
    ++sim_copies;
}
#define GM2LM(src,dst,n) sim_copy(src,dst,n)
#define LM2GM(src,dst,n) sim_copy(src,dst,n)
inline void _x256_vvadd_ls(float *x,float *y,float *z){
    for (unsigned i=0;i<8;++i){
        float a,b,sum;
        std::memcpy(&a,x+i,4);std::memcpy(&b,y+i,4);
        sum=a+b;
        std::memcpy(z+i,&sum,4);
    }
    ++sim_vectors;
}
