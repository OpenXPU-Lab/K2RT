#pragma once
#include <xpu/runtime.h>
#include <vector>
namespace baidu::xpu::api {
enum { kXPU1=1 };
struct Context {
    XPUStream s=nullptr;
    int c=0,n=0;
    void set_stream(XPUStream v,bool own) {assert(v && !own); s=v;}
    XPUStream get_stream() {return s;}
    Context& dev() {return *this;}
    int type() {return kXPU1;}
    int set_ncluster(int x) {c=x; return 0;}
    int ncluster() {return c;}
    int set_nsdnn(int x) {n=x; return 0;}
    int nsdnn() {return n;}
};
inline Context *create_context(){return new Context;}
inline void destroy_context(Context *p){assert(!pending); delete p;}
template<class T>
int reduce_sum(Context *ctx,const T *x,T *y,const std::vector<int64_t> &shape,
               const std::vector<int64_t> &axis) {
    assert(!pending && ctx->s && ctx->c==1 && ctx->n==4);
    assert(shape.size()==2 && shape[0]==4096 && shape[1]==4096 && axis.size()==1 && axis[0]==1);
    auto n=live.at(uintptr_t(y)-256);
    assert(live.at(uintptr_t(x)-256)==67109376 && (n==16896 || n==33792));
    assert(!edge_address);
    if(n==33792) edge_address=uintptr_t(y);
    pending=ctx->s;
    std::fprintf(stderr,"compute[%d]\n",current);
    if(fault("submit")) return 86;
    for(unsigned i=0;i<4096;i++) {
        float sum=0;
        for(unsigned j=0;j<4096;j++) sum+=x[i*4096+j];
        y[i]=sum;
    }
    auto *px=reinterpret_cast<unsigned char*>(const_cast<T*>(x));
    auto *py=reinterpret_cast<unsigned char*>(y);
    if(fault("output")) y[4095]+=1;
    if(fault("payload")) px[67108863]^=1;
    if(fault("xleft")) px[-256]^=1;
    if(fault("xright")) px[67108864+255]^=1;
    if(fault("yleft")) py[-1]^=1;
    if(fault("yright")) py[16384]^=1;
    return 0;
}
template<class T>
int scale(Context *ctx,const T *x,T *z,int64_t len,bool after,float a,float b) {
    assert(!pending && edge_address==uintptr_t(x) && uintptr_t(z)==edge_address+16896);
    assert(len==4096 && after && live.at(edge_address-256)==33792);
    std::fprintf(stderr,"scale[%d]\n",current);
    pending=ctx->s;
    second_node=true;
    if(fault("scale_submit")) return 84;
    for(int j=0;j<len;j++) z[j]=x[j]*a+b;
    if(fault("zleft")) reinterpret_cast<unsigned char*>(z)[-1]^=1;
    if(fault("zright")) reinterpret_cast<unsigned char*>(z)[16384+255]^=1;
    if(fault("final")) z[4095]+=1;
    if(fault("middle")) const_cast<T*>(x)[17]+=1;
    return 0;
}
}
