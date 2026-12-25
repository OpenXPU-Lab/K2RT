// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "driver.hpp"
#include <ggml.h>
#include <ggml-cpu.h>
#include <memory>
namespace stack_model {
// Original MAIN61/62 unpartitioned GGML graph, raw Q6_K, four CPU workers.
// Consume the normalized rows once. Never normalize or requantize the head here.
class Head {
    const void *const data;
    U vocab;
    std::vector<uint64_t> memory;
    const U limit;
public:
    Head(const void *w,B bytes,U v,U max_rows):data(w),vocab(v),memory(((max_rows>64?80u:48u)<<20)/8),limit(max_rows){
        require(limit && limit<=129 && data && v && v<=131072 && bytes==B(v)*1680 &&
                ggml_row_size(GGML_TYPE_Q6_K,width)==1680,"Q6_K extent");
    }
    Head(const Head&)=delete;
    Floats operator()(const Floats &x,U n){
        require(n && n<=limit && x.size()==B(n)*width,"head shape");
        std::unique_ptr<ggml_context,decltype(&ggml_free)> c(
            ggml_init({memory.size()*8,memory.data(),true}),ggml_free);
        require(bool(c),"GGML context");
        auto wrap=[&](ggml_type type,const void *ptr,U m){
            auto *t=ggml_new_tensor_3d(c.get(),type,width,m,1);
            require(t && !t->data,"borrow tensor");
            t->data=const_cast<void*>(ptr);return t;
        };
        auto *a=wrap(GGML_TYPE_Q6_K,data,vocab);
        auto *b=wrap(GGML_TYPE_F32,x.data(),n);
        ggml_set_no_alloc(c.get(),false);
        auto *out=ggml_mul_mat(c.get(),a,b);
        require(out && out->type==GGML_TYPE_F32 && out->ne[0]==vocab && out->ne[1]==n &&
             ggml_is_contiguous(out) && ggml_nbytes(out)==4*B(n)*vocab,"head result");
        auto *g=ggml_new_graph_custom(c.get(),32,false);
        ggml_build_forward_expand(g,out);
        require(ggml_graph_compute_with_ctx(c.get(),g,4)==GGML_STATUS_SUCCESS,"head compute");
        auto *p=static_cast<const float*>(out->data);
        Floats result(p,p+B(n)*vocab);
        for(float f:result)require(std::isfinite(f),"nonfinite logit");
        return result;
    }
};
} // namespace stack_model
