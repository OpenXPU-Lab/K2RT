#pragma once
// CPU test double. Deliberately emulates the reference eight-lane reduction,
// not the unspecified SDK reduction algorithm.
#include "../w8a16/mock.hpp"
#include <algorithm>
namespace baidu::xpu::api {
using Dims=std::vector<int64_t>;
template<class T> int reduce_sum(Context* ctx,const T* x,T* y,const Dims &d,const Dims &axes) {
    assert(ctx->get_stream()==&token && d.size()==2 && axes==Dims{1} && d[1]%8==0);
    span(x,d[0]*d[1]);span(y,d[0]);
    if(fault("reduce"))return 97;
    // The shared mock tracks work via FC submissions. Count a reduction
    // too, so an RMS-only batch still has pending stream work at wait.
    ++pending;
    for(int i=0;i<d[0];++i){
        T lane[8]{};
        for(int j=0;j<d[1];++j)lane[j%8]+=x[i*d[1]+j];
        y[i]=0;
        for(T v:lane)y[i]+=v;
    }
    return 0;
}
template<class T> int scale(Context*,const T* x,T* y,int64_t n,bool after,float a,float b) {
    span(x,n);span(y,n);assert(after);
    for(int64_t i=0;i<n;++i)y[i]=x[i]*a+b;
    return 0;
}
template<class T> int sqrt(Context*,const T* x,T* y,int64_t n) {
    span(x,n);span(y,n);
    for(int64_t i=0;i<n;++i)y[i]=std::sqrt(x[i]);
    return 0;
}
template<class T> int constant(Context*,T* x,int64_t n,T value) {
    span(x,n);std::fill_n(x,n,value);return 0;
}
template<class T> int broadcast_mul(Context*,const T* x,const T* y,T* z,const Dims& a,const Dims& b) {
    assert(a.size()==2 && b.size()==2 && ((b[0]==a[0] && b[1]==1) || (b[0]==1 && b[1]==a[1])));
    span(x,a[0]*a[1]);span(y,b[0]*b[1]);span(z,a[0]*a[1]);
    for(int64_t i=0;i<a[0]*a[1];++i)z[i]=x[i]*y[(b[1]==1) ? i/a[1] : i%a[1]];
    return 0;
}
}
