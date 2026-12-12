#include "k2rt_pointwise.h"
#include <xpu/xdnn.h>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>

namespace {
namespace sdk=baidu::xpu::api;
constexpr uint32_t max_slots=64, max_ops=4096;
k2rt_status validate(uint64_t n,const k2rt_pw_slot_v1 *slots,uint32_t count,
                     const k2rt_pw_op_v1 *ops,uint32_t length) {
    if(!slots || !ops || !n || n>uint64_t(INT32_MAX) || !count || count>max_slots ||
       !length || length>max_ops) return K2RT_INVALID;
    std::array<bool,max_slots> ready{};
    for(uint32_t i=0;i<count;++i) {
        const auto &v=slots[i];
        if(v.dtype!=K2RT_PW_F16 && v.dtype!=K2RT_PW_F32) return K2RT_UNSUPPORTED;
        uint64_t width=v.dtype==K2RT_PW_F16 ? 2 : 4;
        if(!v.device_address || v.device_address%width || v.bytes!=n*width ||
           v.device_address>UINTPTR_MAX-v.bytes || v.initialized>1) return K2RT_INVALID;
        for(uint32_t j=0;j<i;++j) {
            if(v.device_address<slots[j].device_address+slots[j].bytes &&
               slots[j].device_address<v.device_address+v.bytes) return K2RT_INVALID;
        }
        ready[i]=v.initialized;
    }
    for(uint32_t i=0;i<length;++i) {
        const auto &op=ops[i];
        if(op.dst>=count || op.reserved || !std::isfinite(op.scalar)) return K2RT_INVALID;
        if(op.opcode<K2RT_PW_SCALE || op.opcode>K2RT_PW_CAST) return K2RT_UNSUPPORTED;
        const bool fill=op.opcode==K2RT_PW_FILL, binary=op.opcode>=K2RT_PW_ADD && op.opcode<=K2RT_PW_DIV;
        if(!fill && (op.x>=count || !ready[op.x] || op.dst==op.x)) return K2RT_INVALID;
        if(binary && (op.y>=count || !ready[op.y] || op.dst==op.y)) return K2RT_INVALID;
        if((fill && op.x) || (!binary && op.y) || (!fill && op.opcode!=K2RT_PW_SCALE && op.scalar))
            return K2RT_INVALID;
        if(op.opcode==K2RT_PW_CAST) {
            if(slots[op.dst].dtype==slots[op.x].dtype) return K2RT_UNSUPPORTED;
        } else if(slots[op.dst].dtype!=K2RT_PW_F32 || (!fill && slots[op.x].dtype!=K2RT_PW_F32) ||
                  (binary && slots[op.y].dtype!=K2RT_PW_F32)) return K2RT_UNSUPPORTED;
        ready[op.dst]=true;
    }
    return K2RT_OK;
}
k2rt_status submit(void *opaque,uint64_t n,const k2rt_pw_slot_v1 *slots,uint32_t count,
                   const k2rt_pw_op_v1 *ops,uint32_t length,k2rt_pw_result_v1 *result) {
    if(!result) return K2RT_INVALID;
    *result={};
    if(!opaque) return K2RT_INVALID;
    const auto status=validate(n,slots,count,ops,length);
    if(status) return status;
    auto *ctx=static_cast<sdk::Context*>(opaque);
    for(uint32_t i=0;i<length;++i) {
        const auto &o=ops[i];
        auto ptr=[&](uint32_t j){return reinterpret_cast<float*>(slots[j].device_address);};
        auto *z=ptr(o.dst);
        int rc=0;
        result->ambiguous=1;
        try {
            switch(o.opcode) {
            case K2RT_PW_SCALE: rc=sdk::scale<float>(ctx,ptr(o.x),z,n,true,o.scalar,0); break;
            case K2RT_PW_FILL: rc=sdk::constant<float>(ctx,z,n,o.scalar); break;
            case K2RT_PW_ADD: rc=sdk::add<float>(ctx,ptr(o.x),ptr(o.y),z,n); break;
            case K2RT_PW_SUB: rc=sdk::sub<float>(ctx,ptr(o.x),ptr(o.y),z,n); break;
            case K2RT_PW_MUL: rc=sdk::mul<float>(ctx,ptr(o.x),ptr(o.y),z,n); break;
            case K2RT_PW_DIV: rc=sdk::div<float>(ctx,ptr(o.x),ptr(o.y),z,n); break;
            case K2RT_PW_CAST:
                if(slots[o.dst].dtype==K2RT_PW_F16)
                    rc=sdk::cast<float,float16>(ctx,ptr(o.x),reinterpret_cast<float16*>(z),n);
                else rc=sdk::cast<float16,float>(ctx,reinterpret_cast<float16*>(ptr(o.x)),z,n);
                break;
            }
        } catch(...) { return K2RT_BACKEND; }
        if(rc) { result->sdk_status=rc; return K2RT_BACKEND; }
        ++result->accepted; result->ambiguous=0;
    }
    return K2RT_OK;
}
}
extern "C" k2rt_status k2rt_pointwise_get_api(const k2rt_request *r,void *dst,uint32_t *bytes) {
    if(!bytes) return K2RT_INVALID;
    *bytes=0;
    if(!r || !dst) return K2RT_INVALID;
    const k2rt_pointwise_api_v1 api{1,0,sizeof api,0,validate,submit};
    if(r->major!=1 || r->minor_min || r->reserved || r->table_capacity<sizeof api) return K2RT_VERSION;
    std::memcpy(dst,&api,sizeof api); *bytes=sizeof api; return K2RT_OK;
}
