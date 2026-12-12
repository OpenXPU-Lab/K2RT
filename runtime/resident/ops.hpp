#pragma once
#include "k2rt_tensor_pool.h"
#include <xpu/xdnn.h>
#include <vector>
// Every extent, lease and access mode was validated by the Rust owner.
// All submissions stay on the owning stream. A strided pack may need a
// pitched device copy per row or column, with one completion for the graph.
static int k2rt_submit_fp32(baidu::xpu::api::Context *ctx,const k2rt_tensor_pool_op_v1& d,
                            const uint64_t *v) {
    namespace op=baidu::xpu::api;
    using Dims=std::vector<int64_t>;
    auto *x=reinterpret_cast<const float*>(v[0]);
    auto *w=reinterpret_cast<const float*>(v[1]);
    auto *y=reinterpret_cast<float*>(v[2]);
    int64_t m=d.shape[0],k=d.shape[1],n=d.shape[2];
    switch(d.op) {
    case K2RT_TENSOR_RELU: return op::relu(ctx,x,y,m*k);
    case K2RT_TENSOR_ADD: return op::add(ctx,x,w,y,m*k);
    case K2RT_TENSOR_MUL: return op::mul(ctx,x,w,y,m*k);
    case K2RT_TENSOR_SCALE: return op::scale(ctx,x,y,m*k,true,d.params[0],d.params[1]);
    case K2RT_TENSOR_SUM_LAST: return op::reduce_sum(ctx,x,y,Dims{m,k},Dims{1});
    case K2RT_TENSOR_SOFTMAX_LAST: return op::softmax(ctx,x,y,Dims{m,k},1);
    case K2RT_TENSOR_TRANSPOSE: return op::transpose(ctx,x,y,Dims{m,k},Dims{1,0});
    case K2RT_TENSOR_MM: case K2RT_TENSOR_LINEAR:
        return op::fc<float,float,float,float>(ctx,x,w,y,m,n,k,false,d.op==K2RT_TENSOR_LINEAR,
                                                nullptr,nullptr,nullptr);
    case K2RT_TENSOR_PACK:
        if(d.shape[3]==1 && d.shape[4]==uint64_t(m))
            return op::transpose(ctx,x,y,Dims{k,m},Dims{1,0});
        if(d.shape[3]==uint64_t(k) && d.shape[4]==1) return op::copy(ctx,x,y,m*k);
        if(d.shape[4]==1 && d.shape[3]>=uint64_t(k))
            return op::copy2d(ctx,x,y,m,d.shape[3],k,k);
        if(d.shape[3] && d.shape[4]) {
            const auto rs=d.shape[3],cs=d.shape[4];
            if(k<=m) {
                for(int64_t j=0;j<k;++j) {
                    const int rc=op::copy2d(ctx,x+j*cs,y+j,m,rs,k,1);
                    if(rc)return rc;
                }
            }else{
                for(int64_t i=0;i<m;++i) {
                    const int rc=op::copy2d(ctx,x+i*rs,y+i*k,k,cs,1,1);
                    if(rc)return rc;
                }
            }
            return 0;
        }
        return op::as_strided(ctx,x,y,Dims{m,k},Dims{int64_t(d.shape[3]),int64_t(d.shape[4])},0);
    case K2RT_TENSOR_SILU: return op::swish(ctx,x,y,m*k);
    case K2RT_TENSOR_GELU: return op::gelu(ctx,x,y,m*k);
    case K2RT_TENSOR_BIAS: return op::broadcast_add(ctx,x,w,y,Dims{m,k},Dims{1,k});
    default: return K2RT_UNSUPPORTED;
    }
}
