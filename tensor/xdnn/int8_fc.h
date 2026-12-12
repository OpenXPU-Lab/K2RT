#pragma once
#include <cstdint>
#include <xpu/xdnn.h>

// Row-major A[M,K], W[N,K], Y[M,N]. All storage and the context are borrowed.
// XRE selects the device before creating ctx. Caller retains resources through
// a successful wait, and supplies device scale arrays of ctx->max_ptr_size().
inline int k2rt_xdnn_fc_i8(baidu::xpu::api::Context *ctx, int m, int n, int k,
                          const int8_t *a, const int8_t *w, float *y,
                          const float *amax, const float *wmax, float *ymax) {
    namespace api = baidu::xpu::api;
    const api::Activation_t linear(api::Activation_t::LINEAR);
    return api::fc_fusion<int8_t,int8_t,float,int8_t>(
        ctx,a,w,y,m,n,k,false,true,amax,wmax,ymax,k,k,n,1.0f,0.0f,nullptr,linear);
}
