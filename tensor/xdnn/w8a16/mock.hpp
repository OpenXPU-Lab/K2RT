// CPU test double. Never linked in the hardware DSO.
#include <xpu/xdnn.h>
#include <cmath>
#include <vector>
#include <immintrin.h>
extern "C" __attribute__((used)) inline void k2rt_mock_only() {}
struct float16 {
    uint16_t bits;
    operator float() const { return _cvtsh_ss(bits); }
    float16& operator=(float f) { bits=_cvtss_sh(f,0); return *this; }
};
namespace baidu::xpu::api {
template<class T> void span(T *v,int64_t n) {
    assert(uintptr_t(v)>=uintptr_t(base) && n>0 &&
           uintptr_t(v)+n*sizeof(T)<=uintptr_t(base)+size_bytes);
}
template<> inline int fc_fusion<float16,int8_t,float16,int8_t>(Context *ctx,const float16 *x,
    const int8_t *w,float16 *y,int m,int n,int k,bool tx,bool tw,const float *mx,const float *mw,
    float *my,int dx,int dw,int dy,float alpha,float beta,void*,Activation_t) {
    assert(ctx->get_stream()==&token && !tx && tw && !mx && dw==k && dx==k && dy==n);
    assert(alpha==1 && beta==0 && *mw>0);
    span(x,m*k); span(y,m*n); span(w,n*k); span(my,4); span(mw,4);
    ++pending;
    if(fault("submit")) return 84;
    for(int i=0;i<m;++i) for(int j=0;j<n;++j) {
        float v=0;
        for(int z=0;z<k;++z) v+=float(x[i*k+z])*w[j*k+z];
        y[i*n+j]=v*(*mw/127);
    }
    return 0;
}
template<class A,class B> int cast(Context*,const A *x,B *y,int64_t n) {
    span(x,n); span(y,n);
    for(int64_t i=0;i<n;++i) y[i]=float(x[i]);
    return 0;
}
template<class A> int slice(Context*,const A *x,A *y,const std::vector<int64_t>& shape,
                          const std::vector<int64_t>& start,const std::vector<int64_t>& end) {
    int64_t n=end[1]-start[1];
    span(x,shape[0]*shape[1]); span(y,n*shape[0]);
    for(int64_t i=0;i<shape[0];++i)
        std::memcpy(y+i*n,x+shape[1]*i+start[1],sizeof(A)*n);
    return 0;
}
template<class A> int exp(Context*,const A *x,A *y,int64_t n) {
    span(x,n); span(y,n);
    for(int64_t i=0;i<n;++i) y[i]=std::exp(x[i]);
    return 0;
}
#define W8_MOCK_BINARY(name,op) \
 template<class A> int name(Context*,const A *x,const A *y,A *z,int64_t n) { \
    span(x,n); span(y,n); span(z,n); \
    for(int64_t i=0;i<n;++i) z[i]=x[i] op y[i]; \
    return 0; \
 }
W8_MOCK_BINARY(mul,*)
W8_MOCK_BINARY(add,+)
W8_MOCK_BINARY(div,/)
#undef W8_MOCK_BINARY
}
