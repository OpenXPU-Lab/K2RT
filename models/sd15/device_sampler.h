#pragma once
#include "k2rt_pointwise.h"
#include <array>

// Uses the exact operation order of the pinned Euler reference; each source
// arithmetic operation is a distinct FP32 dispatch. The fixture compares all
// twenty FP32 latents, including the input-model FP16 rounding boundary.
class DeviceSampler {
    static constexpr uint32_t n=4*64*64;
    Buf state{n},next_state{n},tmp0{n},tmp1{n},tmp2{n},tmp3{n},tmp4{n};
    Buffer<uint16_t> half{n};
    k2rt_pointwise_api_v1 api{};
    sdk::Context *ctx;
    uint64_t accepted=0, downloads=0;

    static k2rt_pw_slot_v1 f32(const void *p,bool initialized=false) {
        return {reinterpret_cast<uintptr_t>(p),n*4,K2RT_PW_F32,initialized};
    }
    template<size_t S,size_t P> void run(const std::array<k2rt_pw_slot_v1,S>& slots,
                                        const std::array<k2rt_pw_op_v1,P>& program) {
        k2rt_pw_result_v1 r{};
        const auto status=api.submit(ctx,n,slots.data(),S,program.data(),P,&r);
        accepted+=r.accepted;
        if(status) {
            std::fprintf(stderr,"pointwise submission status=%d accepted=%u ambiguous=%u vendor=%d\n",
                         status,r.accepted,r.ambiguous,r.sdk_status);
            check(status,"K2RT pointwise submission");
        }
    }
public:
    DeviceSampler(sdk::Context *c,const std::vector<float>& initial):ctx(c) {
        uint32_t written=0; k2rt_request r{1,0,0,0,sizeof api};
        check(k2rt_pointwise_get_api(&r,&api,&written),"pointwise API");
        if(written!=sizeof api || initial.size()!=n)throw std::runtime_error("sampler contract");
        check(xpu_memcpy(state.p,initial.data(),n*4,XPU_HOST_TO_DEVICE),"initial latent upload");
    }
    void normalize(float inv,float *model_input) {
        const std::array<k2rt_pw_slot_v1,4> slots{{f32(state.p,true),f32(tmp0.p),
            {reinterpret_cast<uintptr_t>(half.p),n*2,K2RT_PW_F16,0},f32(model_input)}};
        const std::array<k2rt_pw_op_v1,3> ops{{
            {K2RT_PW_SCALE,1,0,0,inv,0},{K2RT_PW_CAST,2,1,0,0,0},{K2RT_PW_CAST,3,2,0,0,0}}};
        run(slots,ops);
    }
    void update(const float *eps,float sigma,float delta) {
        const std::array<k2rt_pw_slot_v1,9> slots{{f32(state.p,true),f32(eps,true),
            f32(eps+n,true),f32(tmp0.p),f32(tmp1.p),f32(tmp2.p),f32(tmp3.p),
            f32(tmp4.p),f32(next_state.p)}};
        const std::array<k2rt_pw_op_v1,12> ops{{
            {K2RT_PW_SCALE,3,1,0,sigma,0},{K2RT_PW_SUB,4,0,3,0,0},
            {K2RT_PW_SCALE,3,2,0,sigma,0},{K2RT_PW_SUB,5,0,3,0,0},
            {K2RT_PW_SUB,3,5,4,0,0},{K2RT_PW_SCALE,6,3,0,7.5f,0},
            {K2RT_PW_ADD,3,4,6,0,0},{K2RT_PW_SUB,4,0,3,0,0},
            {K2RT_PW_FILL,7,0,0,sigma,0},{K2RT_PW_DIV,5,4,7,0,0},
            {K2RT_PW_SCALE,4,5,0,delta,0},{K2RT_PW_ADD,8,0,4,0,0}}};
        run(slots,ops);
        std::swap(state.p,next_state.p);
    }
    void read(std::vector<float>& output) {
        check(xpu_wait(),"pointwise completion");
        check(xpu_memcpy(output.data(),state.p,n*4,XPU_DEVICE_TO_HOST),"read completed latent");
        ++downloads;
    }
    void report()const {
        std::printf("k2rt_sampler elements=%u pointwise_submits=%llu initial_h2d_bytes=%u "
                    "epsilon_d2h_bytes=0 normalized_h2d_bytes=0 audit_latent_d2h_bytes=%llu\n",
                    n,(unsigned long long)accepted,n*4,(unsigned long long)downloads*n*4);
    }
};
