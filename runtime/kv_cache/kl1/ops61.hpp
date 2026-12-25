// SPDX-License-Identifier: MIT
#pragma once
#include <kunlun/k200.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

namespace k2rt61 {
namespace ops_detail {
static_assert(sizeof(float)==4, "F32 required");
struct Span { const void *p; std::uintptr_t n; };
inline bool separate(std::initializer_list<Span> spans) {
    for (auto i=spans.begin(); i!=spans.end(); ++i) {
        const auto a=reinterpret_cast<std::uintptr_t>(i->p);
        if (!a || (a&3u) || !i->n || i->n>UINTPTR_MAX-a) return false;
        for (auto j=spans.begin(); j!=i; ++j) {
            const auto b=reinterpret_cast<std::uintptr_t>(j->p);
            if (a<b+j->n && b<a+i->n) return false;
        }
    }
    return true;
}
inline std::uint32_t bits(float x) {
    std::uint32_t u;
    std::memcpy(&u,&x,sizeof u);
    return u;
}
inline bool enabled(const char *name) {
    const char *p=std::getenv(name);
    return !p || std::strcmp(p,"1")==0;
}
inline bool rows(unsigned m) { return m>=1 && m<=129; }
inline bool scaled(float s) { return (bits(s)&0x7fffffffu)!=0; }
} // namespace ops_detail

// Freeze these settings at session admission. No concurrent environment changes.
inline bool ops_policy() {
    return !std::getenv("KUNLUN_RMS_NORM") &&
           ops_detail::enabled("KUNLUN_BROADCAST_VECTOR") &&
           ops_detail::enabled("KUNLUN_XDNN_SWIGLU") &&
           ops_detail::enabled("GGML_KUNLUN_SWIGLU");
}

// Borrowed, packed PD0 F32 views. The owner validates all extents, generations,
// other live ranges and graph qualifications before the first block submission.
inline bool can_norm(void *out,void *tmp,const void *x,const void *weight,
                     unsigned width,unsigned m,float eps) {
    const auto e=ops_detail::bits(eps);
    if (width!=2048 || !ops_detail::rows(m) || !e || e>=0x7f800000u) return false;
    const auto n=4u*width*m;
    return ops_policy() && ops_detail::separate({{out,n},{tmp,n},{x,n},{weight,4u*width}});
}
inline bool can_residual(void *out,void *tmp,const void *x,const void *skip,
                         unsigned width,unsigned m,float scale) {
    if (width!=2048 || !ops_detail::rows(m) ||
        (ops_detail::bits(scale)&0x7fffffffu)>=0x7f800000u) return false;
    const auto n=4u*width*m;
    if (!ops_policy()) return false;
    if (!ops_detail::scaled(scale)) return ops_detail::separate({{out,n},{x,n},{skip,n}});
    return ops_detail::separate({{out,n},{tmp,n},{x,n},{skip,n}});
}
inline bool can_activate(void *out,const void *gate,const void *up,unsigned f,unsigned m) {
    if ((f!=5632 && f!=6144) || !ops_detail::rows(m)) return false;
    const auto n=4u*f*m;
    return ops_policy() && ops_detail::separate({{out,n},{gate,n},{up,n}});
}

// After the first block submission, false or exception is fatal to the request.
// Do not retry via the old graph. Use the synchronous Common entry points.
inline bool norm(kunlun::Kernel &k,void *out,void *tmp,const void *x,const void *weight,
                 unsigned width,unsigned m,float eps) {
    if (!can_norm(out,tmp,x,weight,width,m,eps)) return false;
    const int w=int(width), n=w*int(m);
    using Op=kunlun::ElementwiseOp;
    kunlun::elementwise(k,0,tmp,x,x,n,w,n,Op::rms_norm,eps);
    kunlun::elementwise(k,0,out,tmp,weight,n,w,w,Op::multiply,0.f);
    return true;
}
inline bool residual(kunlun::Kernel &k,void *out,void *tmp,const void *x,const void *skip,
                     unsigned width,unsigned m,float scale) {
    if (!can_residual(out,tmp,x,skip,width,m,scale)) return false;
    const int w=int(width), n=w*int(m);
    using Op=kunlun::ElementwiseOp;
    if (ops_detail::scaled(scale)) {
        kunlun::elementwise(k,0,tmp,x,x,n,w,n,Op::scale,scale);
        x=tmp;
    }
    kunlun::elementwise(k,0,out,x,skip,n,w,n,Op::add,0.f);
    return true;
}
inline bool activate(kunlun::Kernel &k,void *out,const void *gate,const void *up,
                     unsigned f,unsigned m) {
    if (!can_activate(out,gate,up,f,m)) return false;
    const int stride=int(4u*f);
    const kunlun::SwiGLULayout p{int(f),int(m),stride,stride,stride,kunlun::InputType::f32};
    const auto bytes=4u*f*m;
    return kunlun::swiglu(k,0,out,bytes,gate,bytes,up,bytes,p);
}
} // namespace k2rt61
