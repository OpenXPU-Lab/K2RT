#pragma once
// Build-tree only mock. The release worker includes the vendor header.
// Emulate the queue via the shared XRE fault-injection fixture and verify
// every accessed device extent against the actual backing allocation.
#include "../../../pool_compute/mock/xpu/xdnn.h"
#include <algorithm>
#include <cmath>
#include <vector>
namespace baidu::xpu::api {
using Dims=std::vector<int64_t>;
inline void check_span(const float *p,int64_t n) {
    auto a=uintptr_t(p);
    assert(n>0 && a>=uintptr_t(base) && a+4*n<=uintptr_t(base)+size_bytes);
}
inline int submit(Context *ctx,const float *x,int64_t count,float *out,int64_t n) {
    assert(ctx->get_stream()==&token && pending<64);
    check_span(x,count);
    check_span(out,n);
    ++pending;
    if(fault("submit")) return 84;
    if(pending==2 && fault("second")) return 83;
    return 0;
}
template<class F> int unary(Context *c,const float *x,float *y,int64_t n,F f) {
    int rc=submit(c,x,n,y,n);
    if(!rc) std::transform(x,x+n,y,f);
    return rc;
}
inline int relu(Context *c,const float *x,float *y,int64_t n) {
    return unary(c,x,y,n,[](float a){return std::max(a,0.f);});
}
inline int swish(Context *c,const float *x,float *y,int64_t n) {
    return unary(c,x,y,n,[](float a){return a/(1+std::exp(-a));});
}
inline int gelu(Context *c,const float *x,float *y,int64_t n) {
    return unary(c,x,y,n,[](float a){return .5f*a*(1+std::erf(a/std::sqrt(2.f)));});
}
inline int scale(Context *c,const float *x,float *y,int64_t n,bool after,float a,float b) {
    assert(after);
    return unary(c,x,y,n,[&](float t){return a*t+b;});
}
inline int copy(Context *c,const float *x,float *y,int64_t n) {
    return unary(c,x,y,n,[](float a){return a;});
}
inline int copy2d(Context *c,const float *x,float *y,int64_t m,int64_t ldx,int64_t ldy,int64_t n) {
    assert(m>0 && n>0 && ldx>=n && ldy>=n);
    int rc=submit(c,x,(m-1)*ldx+n,y,(m-1)*ldy+n);
    if(!rc)for(int64_t i=0;i<m;++i)std::copy_n(x+i*ldx,n,y+i*ldy);
    return rc;
}
inline int add(Context *c,const float *x,const float *w,float *y,int64_t n) {
    check_span(w,n);
    int rc=submit(c,x,n,y,n);
    if(!rc) for(int64_t i=0;i<n;i++) y[i]=x[i]+w[i];
    return rc;
}
inline int mul(Context *c,const float *x,const float *w,float *y,int64_t n) {
    check_span(w,n);
    int rc=submit(c,x,n,y,n);
    if(!rc) for(int64_t i=0;i<n;i++) y[i]=x[i]*w[i];
    return rc;
}
inline int broadcast_add(Context *c,const float *x,const float *w,float *y,Dims s,Dims t) {
    assert(t[0]==1 && t[1]==s[1]);
    check_span(w,t[1]);
    int64_t n=s[0]*s[1];
    int rc=submit(c,x,n,y,n);
    if(!rc) for(int64_t i=0;i<n;i++) y[i]=x[i]+w[i%s[1]];
    return rc;
}
inline int reduce_sum(Context *c,const float *x,float *y,Dims s,Dims axes) {
    assert(axes==Dims{1});
    int rc=submit(c,x,s[0]*s[1],y,s[0]);
    if(!rc) for(int64_t i=0;i<s[0];i++) {
        y[i]=0;
        for(int64_t j=0;j<s[1];j++) y[i]+=x[i*s[1]+j];
    }
    return rc;
}
inline int softmax(Context *c,const float *x,float *y,Dims s,int axis) {
    assert(axis==1);
    int rc=submit(c,x,s[0]*s[1],y,s[0]*s[1]);
    if(!rc) for(int64_t i=0;i<s[0];i++) {
        float mx=*std::max_element(x,x+s[1]),sum=0;
        for(int64_t j=0;j<s[1];j++) sum+=(y[j]=std::exp(x[j]-mx));
        for(int64_t j=0;j<s[1];j++) y[j]/=sum;
        x+=s[1]; y+=s[1];
    }
    return rc;
}
inline int as_strided(Context *c,const float *x,float *y,Dims s,Dims stride,int64_t off) {
    assert(!off);
    int rc=submit(c,x,(s[0]-1)*stride[0]+(s[1]-1)*stride[1]+1,y,s[0]*s[1]);
    if(!rc) for(int64_t i=0;i<s[0];i++) for(int64_t j=0;j<s[1];j++)
        y[i*s[1]+j]=x[i*stride[0]+j*stride[1]];
    return rc;
}
inline int transpose(Context *c,const float *x,float *y,Dims s,Dims axes) {
    assert((axes==Dims{1,0}));
    return as_strided(c,x,y,{s[1],s[0]},{1,s[1]},0);
}
template<class TX,class TW,class TY,class T>
int fc(Context *c,const TX *x,const TW *w,TY *y,int64_t m,int64_t n,int64_t k,
       bool tx,bool tw,const float *mx,const float *mw,float *my) {
    assert(!tx && !mx && !mw && !my);
    check_span(w,n*k);
    int rc=submit(c,x,m*k,y,m*n);
    if(!rc) for(int64_t i=0;i<m;i++) for(int64_t j=0;j<n;j++) {
        T acc=0;
        for(int64_t h=0;h<k;h++) acc+=x[i*k+h]*w[tw?j*k+h:h*n+j];
        y[i*n+j]=acc;
    }
    return rc;
}
}
