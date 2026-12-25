// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <kunlun/k200.h>
#include "k2rt_gqa.h"
#include <cmath>

namespace k2rt60 {
// Only ordinary adjacent-pair RoPE, no offsets, learned factors or YaRN.
// Both layouts below refer to exactly the same tight physical storage.
using Rotation=k2rt_gqa_rotation_v1;
struct RopePair {
    kunlun::Rope4Layout p[2]{};
    uint32_t bytes[2]{}, rows{}, first{};
};
inline bool projection_view(const k2rt_flash_view_v1 &v, uint32_t d, uint32_t h,
                            uint32_t m, bool y) {
    return v.storage==K2RT_FLASH_MANAGED && v.dtype==K2RT_FLASH_F32 &&
           v.ne[0]==d && v.ne[1]==(y?h:m) && v.ne[2]==(y?m:h) && v.ne[3]==1 &&
           v.nb[0]==4 && v.nb[1]==(y?4*d:4*d*h) && v.nb[2]==(y?4*d*h:4*d) &&
           v.nb[3]==4*d*h*m && v.span_bytes==4*d*h*m;
}
inline bool supported(const k2rt_kv_config_v1 &c, const Rotation &r) {
    return c.write_dtype==K2RT_FLASH_F32 && r.mode==0 && r.n_dims==c.d && !r.n_offs &&
           r.ext_factor==0.f && std::isfinite(r.freq_scale) && r.freq_scale>0 &&
           std::isfinite(r.freq_base) && r.freq_base>1 &&
           std::isfinite(r.attn_factor) && r.attn_factor>0 &&
           double(c.capacity-1)*r.freq_scale<=32768.0;
}
inline bool rope_plan(const k2rt_kv_config_v1 &c, const k2rt_kv_step_v1 &s,
                      const Rotation &r, RopePair &out) {
    if (!k2rt_flash_row58_shape_v1(c.d,c.heads,c.kv_heads,s.rows,c.capacity) ||
        c.write_dtype!=K2RT_FLASH_F32 || s.rows>c.max_rows ||
        s.position>c.capacity || s.rows>c.capacity-s.position ||
        !supported(c,r) ||
        !projection_view(s.q,c.d,c.heads,s.rows,false) ||
        !projection_view(s.k_new,c.d,c.kv_heads,s.rows,false) ||
        !projection_view(s.v_new,c.d,c.kv_heads,s.rows,false) ||
        !projection_view(s.y,c.d,c.heads,s.rows,true)) return false;
    RopePair z{};
    z.first=s.position;
    z.rows=s.rows;
    for (int i=0;i<2;++i) {
        auto &p=z.p[i];
        auto &x=p.x;
        x.type=kunlun::InputType::f32;
        x.ne[0]=c.d; x.ne[1]=i?c.kv_heads:c.heads; x.ne[2]=s.rows; x.ne[3]=1;
        x.nb[0]=4;
        for (int j=1;j<=3;++j) x.nb[j]=x.nb[j-1]*x.ne[j-1];
        z.bytes[i]=x.nb[3];
        p.y=x; p.n_dims=r.n_dims; p.mode=0; p.n_offs=0;
        p.freq_base=r.freq_base; p.freq_scale=r.freq_scale; p.attn_factor=r.attn_factor;
        if (*kunlun::attention_rope_reason(p)) return false;
    }
    out=z;
    return true;
}
// Internal call after managed-root, identity, overlap and epoch checks.
// The index base is the start of the immutable table, not the current slice.
inline bool rotate_pair(kunlun::Kernel &kernel, const RopePair &z, uintptr_t identity,
                        uintptr_t q, uintptr_t k, uint32_t &completed) {
    completed=0;
    const auto *pos=reinterpret_cast<const int32_t*>(identity+4ull*z.first);
    for (int i=0;i<2;++i) {
        void *ptr=reinterpret_cast<void*>(i?k:q);
        if (!kunlun::attention_rope(kernel,0,ptr,z.bytes[i],ptr,z.bytes[i],pos,4*z.rows,z.p[i]))
            return false;
        ++completed;
    }
    return true;
}
} // namespace k2rt60
