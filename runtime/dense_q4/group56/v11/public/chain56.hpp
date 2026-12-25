// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "k2rt_dense_q4.h"
#include "qkv56.hpp"
#include <new>

namespace k2rt::chain56 {
namespace f=::k2rt::ffn56;
namespace q=::k2rt::qkv56;
using API=k2rt_dense_q4_api_v11;
using Span=k2rt_dense_span_v1;
using Ref=k2rt_dense_weight_ref_v1;
enum class Op : unsigned { ffn=1, qkv=2 };

// The caller resolves GGML view_src to its real root, accepts only a single
// contiguous F32 matrix (ne2==ne3==1), and pins it through completion.
struct Matrix {
    Span allocation{};
    uint64_t columns=0,rows=0,element_bytes=0,row_bytes=0;
};
struct Group {
    Op op{};
    f::Mode mode=f::Mode::original;
    uint64_t generation=0;
    Ref weights[3]{}; // G,U,D or Q,K,V. Same-build borrowed Common handle only.
    Matrix x{},out[4]{}; // G,U,H,Y or Q,K,V,empty
};
struct Evidence {
    size_t projections=0,prepares=0,shared=0,rejected=0;
    int inner=-1; // index in op-specific Status, -1 before execution
};

namespace detail {
inline int address(Span s,uint64_t need,unsigned align,void*& p){
    if(s.pd!=0)return K2RT_OWNER;
    if(s.reserved || !s.base || !need || s.bytes>UINTPTR_MAX-s.base ||
       s.offset>s.bytes || need>s.bytes-s.offset || (s.base+s.offset)%align)return K2RT_INVALID;
    p=reinterpret_cast<void*>(uintptr_t(s.base+s.offset));return K2RT_OK;
}
inline int matrix(const Matrix& a,uint64_t n,uint64_t m,f::Output& out){
    if(a.columns!=n || a.rows!=m || a.element_bytes!=4 || a.row_bytes!=n*4)
        return K2RT_UNSUPPORTED;
    out.bytes=n*m*4;
    return address(a.allocation,out.bytes,64,out.data);
}
inline bool absent(const Matrix& x) {
    const auto a=x.allocation;
    return !(x.columns|x.rows|x.element_bytes|x.row_bytes|a.pd|a.reserved|a.base|a.bytes|a.offset);
}
inline int bind(const Ref& r,f::WeightRef& out){
    if(r.owned || !r.common || !r.generation)return K2RT_INVALID;
    if(r.common_runtime!=&kunlun::runtime_mutex() || r.packed.pd)return K2RT_OWNER;
    auto w=static_cast<const kunlun::CommonQ4Weight*>(r.common);
    if(w->generation()!=r.generation || w->info().device!=0)return K2RT_OWNER;
    void* p=nullptr;
    const int rc=address(r.packed,w->info().payload_bytes,256,p);
    if(rc)return rc;
    if(p!=w->data())return K2RT_OWNER;
    out={w,r.generation};return K2RT_OK;
}
} // namespace detail

// Use only an open_device PD0 session with arena_bytes=0. No opaque owned
// weight or activation lease is accepted. glukernel is required only for FFN.
inline k2rt_status run(const API& api,k2rt_dense_q4* ctx,kunlun::Kernel* glukernel,
                       const Group& group,Evidence* audit=nullptr) noexcept try {
    if(audit)*audit={};
    if(api.base.major!=1 || api.base.minor!=1 || api.base.bytes!=sizeof(API) ||
       api.base.reserved || !api.base.stats || !api.borrow_workspace)return K2RT_VERSION;
    if(!ctx || !group.generation || (group.mode!=f::Mode::original && group.mode!=f::Mode::shared))
        return K2RT_INVALID;
    const bool ffn=group.op==Op::ffn;
    if(!ffn && group.op!=Op::qkv)return K2RT_UNSUPPORTED;
    if((ffn && !glukernel) || (!ffn && !detail::absent(group.out[3])))return K2RT_INVALID;
    if(group.x.rows<1 || group.x.rows>512 || !f::detail::policy())return K2RT_UNSUPPORTED;
    const int m=int(group.x.rows);
    std::lock_guard<std::recursive_mutex> lock(kunlun::runtime_mutex());
    void* ws=nullptr;
    int rc=api.borrow_workspace(ctx,&kunlun::runtime_mutex(),&ws);
    if(rc)return rc;
    if(!ws)return K2RT_OWNER;
    k2rt_dense_stats_v1 st{};
    rc=api.base.stats(ctx,&st);
    if(rc)return rc;
    if(st.failed)return K2RT_FAILED;
    if(st.arena_bytes || st.weights)return K2RT_UNSUPPORTED;
    auto& work=*static_cast<kunlun::CommonQ4Workspace*>(ws);
    f::WeightRef w[3]{};
    for(int i=0;i<3;i++){
        rc=detail::bind(group.weights[i],w[i]);
        if(rc)return rc;
    }
    const int width=w[0].ptr->info().n;
    if(ffn && !f::sizes(m,width).io)return K2RT_UNSUPPORTED;
    f::Output x{},y[4]{};
    rc=detail::matrix(group.x,2048,m,x);
    if(rc)return rc;
    for(int i=0;i<(ffn?4:3);i++){
        const int n=ffn?(i==3?2048:width):(i?256:2048);
        rc=detail::matrix(group.out[i],n,m,y[i]);
        if(rc)return rc;
    }
    const f::Input input{x.data,x.bytes};
    const auto before=audit?work.activation_statistics():kunlun::CommonQ4ActivationStatistics{};
    size_t calls=audit?work.statistics().calls:0;
    int status;
    if(ffn){
        status=int(f::run(work,*glukernel,{w[0],w[1],w[2]},
                          {0,m,group.generation,input,y[3],y[0],y[1],y[2],group.mode}));
    }else{
        status=int(q::run(work,{w[0],w[1],w[2]},{0,m,group.generation,input,y[0],y[1],y[2],group.mode}));
    }
    if(audit)audit->inner=status;
    // Both status enums reserve 1..4 for refusals before launch.
    if(status>=1 && status<=3)return K2RT_UNSUPPORTED;
    if(status==4)return K2RT_INVALID;
    if(status)return K2RT_BACKEND;
    if(audit){
        const auto now=work.activation_statistics();
        audit->prepares=now.prepare_calls-before.prepare_calls;
        audit->shared=now.prepared_matmuls-before.prepared_matmuls;
        audit->rejected=now.rejected_calls-before.rejected_calls;
        audit->projections=work.statistics().calls-calls;
        const bool share=group.mode==f::Mode::shared;
        if(audit->projections!=3 || audit->prepares!=size_t(share) || audit->rejected ||
           audit->shared!=size_t(share)*(ffn?2u:3u))return K2RT_FAILED;
    }
    return K2RT_OK;
} catch(...) {return K2RT_BACKEND;}
} // namespace k2rt::chain56
