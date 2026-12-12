#pragma once
#include "graph.hpp"
#include <vector>
#include <cstring>
#include <new>

namespace k2rt::w8_resident {
// Format the immutable [N,K] int8 matrix and N original channel maxima.
// No rescaling or re-quantization of the matrix. The input spans are owned
// by the caller and must remain readable while formatting the two blobs.
struct Packed {
    std::vector<int8_t> matrix;
    std::vector<float> factors;
};

inline int pack(uint32_t n,uint32_t k,const int8_t *w,uint64_t count,
                const float *mx,uint64_t channels,Packed &out) noexcept {
    if(!n || n>262144 || n%64 || !k || k>65536 || k%64 || !w || !mx ||
       count!=uint64_t(n)*k || count>INT32_MAX || channels!=n)return K2RT_INVALID;
    float g=0;
    for(unsigned i=0;i<n;++i){
        if(!std::isfinite(mx[i]) || mx[i]<0)return K2RT_INVALID;
        g=std::max(g,mx[i]);
    }
    if(!g)g=1;
    const float inv=1.f/g;
    if(!std::isfinite(inv) || std::find(w,w+count,int8_t(-128))!=w+count)return K2RT_INVALID;
    try {
        Packed p;
        p.matrix.resize(count+4096);
        std::memcpy(p.matrix.data(),w,count);
        p.factors.resize(1088+tile*n+1024,1.f);
        std::fill_n(p.factors.data(),4,g);
        auto *row=p.factors.data()+1088;
        for(unsigned j=0;j<n;++j)row[j]=mx[j]*inv;
        for(unsigned i=1;i<tile;++i)std::copy_n(row,n,row+i*n);
        out=std::move(p);
        return K2RT_OK;
    } catch(const std::bad_alloc&){return K2RT_NOMEM;}
      catch(...){return K2RT_INVALID;}
}

inline std::vector<float> mlp_constants(const Shape &s) {
    Sizes bytes{};
    if(sizes(s,bytes))return {};
    std::vector<float> c(bytes[constants]/4,1.f);
    std::fill(c.begin()+c.size()/2,c.end(),-1.f);
    return c;
}
}
