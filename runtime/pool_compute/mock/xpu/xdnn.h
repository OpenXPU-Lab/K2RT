#pragma once
#include <xpu/runtime.h>
namespace baidu::xpu::api {
enum { kXPU1=1 };
struct Context {
    XPUStream s=nullptr;
    int cluster=0, sdnn=0;
    void set_stream(XPUStream v,bool own) {assert(!own && v==&token); s=v;}
    XPUStream get_stream() {return fault("stream")?nullptr:s;}
    Context &dev() {return *this;}
    int type() {return kXPU1;}
    int max_ptr_size() {return 4;}
    int set_ncluster(int n) {cluster=n; return 0;}
    int set_nsdnn(int n) {sdnn=n; return 0;}
    int ncluster() {return cluster;}
    int nsdnn() {return sdnn;}
};
inline Context *create_context() {return new Context;}
inline void destroy_context(Context *ctx) {assert(!pending); delete ctx;}
struct Activation_t {enum {LINEAR}; explicit Activation_t(int) {}};
template<class A,class W,class Y,class T>
int fc_fusion(Context *ctx,const A *x,const W *w,Y *y,int m,int n,int k,
              bool tx,bool tw,const float *mx,const float *mw,float *my,
              int dx,int dw,int dy,float alpha,float beta,void*,Activation_t) {
    assert(ctx->get_stream()==&token && pending<2 && !tx && tw && dx==k && dw==k && dy==n);
    assert(alpha==1 && beta==0 && *mx==127 && *mw==127 && *my==0);
    ++pending;
    if(pending==2 && fault("second")) return 83;
    if(fault("submit")) return 84;
    for(int i=0;i<m;i++) for(int j=0;j<n;j++) {
        int sum=0;
        for(int t=0;t<k;t++) sum+=x[i*k+t]*w[j*k+t];
        y[i*n+j]=float(sum);
    }
    if(fault("guard")) reinterpret_cast<unsigned char*>(y)[m*n*4]=0;
    if(fault("output")) y[0]+=1;
    if(fault("weight") && pending==1) const_cast<W*>(w)[0]^=1;
    return 0;
}
}
