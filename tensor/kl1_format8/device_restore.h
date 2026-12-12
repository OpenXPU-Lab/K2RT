#pragma once

#include <xpu/xdnn.h>

#include <cstdint>
#include <vector>

namespace kl1_i16 {

enum class Restore { raw, separable, dense, global_max };

struct Input {
    const int16_t *activation, *weight;
    const float *activation_max, *weight_max;
    const float *row_scale, *column_scale, *dense_scale;
};

struct Output { float *raw, *scratch, *result, *maximum; };

// All addresses are device pointers owned by the caller. All operations use the
// context's stream. Storage must live through that stream's completion and
// result, raw and scratch spans must be disjoint where used by the route.
class ResidentRestore {
public:
    ResidentRestore(baidu::xpu::api::Context &context, int64_t m, int64_t n, int64_t k)
        : context_(context), m_(m), n_(n), k_(k), matrix_{m,n}, column_{1,n}, row_{m,1} {}

    int enqueue(Input in, Output out, Restore route) const {
        namespace api = baidu::xpu::api;
        constexpr float alpha=1.f, beta=0.f;
        const api::Activation_t linear(api::Activation_t::LINEAR);
        const auto target=route==Restore::global_max?out.result:out.raw;
        const int fc=api::fc_fusion<int16_t,int16_t,float,int16_t>(
            &context_,in.activation,in.weight,target,m_,n_,k_,false,true,in.activation_max,in.weight_max,out.maximum,
            k_,k_,n_,alpha,beta,nullptr,linear);
        if (fc || route==Restore::raw || route==Restore::global_max) return fc;
        if (route==Restore::dense)
            return api::broadcast_mul<float>(&context_,out.raw,in.dense_scale,out.result,matrix_,matrix_);
        const int columns=api::broadcast_mul<float>(&context_,out.raw,in.column_scale,out.scratch,matrix_,column_);
        if (columns) return columns;
        return api::broadcast_mul<float>(&context_,out.scratch,in.row_scale,out.result,matrix_,row_);
    }

private:
    baidu::xpu::api::Context &context_;
    int64_t m_, n_, k_;
    const std::vector<int64_t> matrix_, column_, row_;
};

}  // namespace kl1_i16
