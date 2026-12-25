// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <kunlun/k200.h>
#include <cmath>
#include <cstddef>
namespace k2rt::gqa56 {
// Descriptor only; no implementation selection and no kernel launch.
// Query is already rotated. External K/V are contiguous F16 caches with the
// full physical S, including masked stale slots. The mask encodes absolute pos.
enum class Storage { token_major,head_major };
struct Plan {
    kunlun::Flash4Layout op;
    size_t q_bytes,kv_bytes,mask_bytes,y_bytes;
};
inline bool make(int m,int s,float scale,Storage storage,Plan& result) {
    result={};
    if(m<1 || m>512 || m>s || s>16384 || s%32 || !std::isfinite(scale) || scale<=0 ||
       (storage!=Storage::token_major && storage!=Storage::head_major))return false;
    using T=kunlun::InputType;
    auto& p=result.op;
    p.q={{128,m,16,1},{4,8192,512,8192*m},T::f32};
    p.y={{128,16,m,1},{4,512,8192,8192*m},T::f32};
    const bool tok=storage==Storage::token_major;
    p.k={{128,s,2,1},{2,tok?512:256,tok?256:256*s,512*s},T::f16};
    p.v=p.k;
    p.has_mask=true;
    p.mask={{s,m,1,1},{4,4*s,4*s*m,4*s*m},T::f32};
    p.scale=scale;
    p.max_bias=0;
    if(*kunlun::flash_attention_reason(p)){result={};return false;}
    result.q_bytes=result.y_bytes=size_t(m)*8192;
    result.kv_bytes=size_t(s)*512;
    result.mask_bytes=size_t(s)*m*4;
    return true;
}
} // namespace k2rt::gqa56
