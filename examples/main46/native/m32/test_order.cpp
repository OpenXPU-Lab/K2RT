// SPDX-License-Identifier: Apache-2.0
#include "regroup53.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <cmath>
template<typename T> std::vector<T> get(size_t n){
    std::vector<T> a(n);
    assert(std::fread(a.data(),sizeof(T),n,stdin)==n);
    return a;
}
template<typename T> void equal(const std::vector<T>& v,const std::vector<T>& w){
    assert(v.size()==w.size() && !std::memcmp(v.data(),w.data(),v.size()*sizeof(T)));
}
template<typename T> void must_fail(T f){
    try { f(); } catch(const std::logic_error&){return;}
    assert(false);
}
int main(){
    for(size_t n=1;n<=64;++n){
        std::vector<int32_t> ids;
        for(size_t i=0;i<n;i++) for(int j=0;j<8;++j) ids.push_back(j+8*(i%2));
        auto order=k53::permutation(ids);
        k53::pack(ids,8,order);
        if(n>=63) for(size_t i=0;i<32;++i) assert(order[i]==2*i);
        if(n<=62) for(size_t i=0;i<n;++i) assert(order[i]==i);
        std::vector<float> values(n*2048), coefs(n*8);
        for(size_t i=0;i<n;++i){
           std::fill_n(values.data()+i*2048,2048,float(i));
           for(size_t z=0;z<8;++z) coefs[8*i+z]=float(i*8+z);
        }
        k53::pack(values,2048,order);
        k53::pack(coefs,8,order);
        auto restored=values;
        for(size_t i=0;i<n;++i){
            for(size_t z=0;z<8;++z) assert(coefs[i*8+z]==float(8*order[i]+z));
            std::copy_n(values.data()+i*2048,2048,restored.data()+order[i]*2048);
        }
        for(size_t k=0;k<restored.size();++k) assert(restored[k]==float(k/2048));
        ids[0]=ids[1];
        must_fail([&]{k53::permutation(ids);});
        ids[0]=-1;
        must_fail([&]{k53::permutation(ids);});
        order[0]=n;
        must_fail([&]{k53::pack(ids,8,order);});
    }
    must_fail([]{k53::permutation(std::vector<int32_t>(65*8));});
    std::puts("PASS widths 1..64 and 193 negative controls");
}
