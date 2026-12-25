#pragma once
#include "k2rt_tensor_pool.h"
#include <vector>
#ifdef K2RT_WITH_W8A16
#include "../../tensor/xdnn/w8a16/submit.inc"
#endif
#ifdef K2RT_WITH_W8_RESIDENT
#ifndef K2RT_WITH_W8A16
#error K2RT_WITH_W8_RESIDENT requires K2RT_WITH_W8A16
#endif
#include "../../tensor/xdnn/w8_resident/submit.inc"
#endif
#ifdef K2RT_WITH_TENSOR
#include "ops.hpp"
#endif

struct k2rt_tensor_provider_v1 {
    uint32_t major, bytes;
    k2rt_backend_v1 backend;
    decltype(k2rt_pool_provider_v1::submit) fc_i8;
    uint64_t caps;
    int32_t (*issue)(void*,uint64_t,const k2rt_tensor_pool_op_v1*,const uint64_t*);
};
static constexpr uint64_t k2rt_caps = 0
#ifdef K2RT_WITH_W8_RESIDENT
    | (3ull<<34)
#endif
#ifdef K2RT_WITH_W8A16
    | (3ull<<32)
#endif
#ifdef K2RT_WITH_TENSOR
    | ((1ull<<14)-2)
#endif
    ;
static int k2rt_issue_tensor(baidu::xpu::api::Context *ctx,const k2rt_tensor_pool_op_v1& d,
                             const uint64_t *v) {
#ifdef K2RT_WITH_W8_RESIDENT
    if(d.op==34 || d.op==35) return k2rt_submit_residual(ctx,d,v);
#endif
#ifdef K2RT_WITH_W8A16
    if(d.op==32 || d.op==33) return k2rt_submit_w8a16(ctx,d,v);
#endif
#ifdef K2RT_WITH_TENSOR
    if(d.op<32) return k2rt_submit_fp32(ctx,d,v);
#endif
    return K2RT_UNSUPPORTED;
}
