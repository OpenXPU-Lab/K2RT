/* SPDX-License-Identifier: Apache-2.0 */
#include "hc-shared46.h"
#include "ggml-cpu.h"
#include <cassert>

static void run(unsigned role,unsigned rows) {
    const unsigned k=role==2?2048:8192;
    ggml_context *ctx=ggml_init({4u*1024*1024,nullptr,true});
    assert(ctx);
    auto *pad=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,k+16,rows);
    auto *x=ggml_view_2d(ctx,pad,k,rows,pad->nb[1],0);
    auto *y=k2rt46_hc_graph::node(ctx,x,39,role);
    auto *g=ggml_new_graph(ctx);
    ggml_tensor *last=nullptr;
    ggml_tensor *ids=nullptr;
    if(role<2) {
        auto *inj=ggml_view_2d(ctx,y,4,rows,rows==1?y->nb[1]:256,rows*8192);
        ids=ggml_new_tensor_1d(ctx,GGML_TYPE_I32,1);
        last=ggml_get_rows(ctx,inj,ids);
        ggml_build_forward_expand(g,last);
    } else ggml_build_forward_expand(g,y);
    auto backend=ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(backend,4);
    auto buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);
    assert(buffer);
    ggml_set_zero(pad);
    auto *body=static_cast<float *>(pad->data);
    for(unsigned r=0;r<rows;++r) body[r*(k+16)]=float(r);
    if(ids) static_cast<int32_t *>(ids->data)[0]=static_cast<int32_t>(rows-1);
    const unsigned n=k2rt_main41::calls;
    assert(ggml_backend_graph_compute(backend,g)==GGML_STATUS_SUCCESS);
    assert(k2rt_main41::calls==n+1 && k2rt_main41::seen_layer==39 &&
           k2rt_main41::seen_role==role && k2rt_main41::seen_rows==rows);
    const auto *v=static_cast<const float *>(y->data);
    for(unsigned r=0;r<rows;++r) assert(v[r*2048]==r+10);
    if(last) for(unsigned i=0;i<4;++i)
        assert(static_cast<const float *>(last->data)[i]==rows-1+100);
    ggml_backend_buffer_free(buffer);
    ggml_backend_free(backend);
    ggml_free(ctx);
}

int main(){
    for(unsigned n:{1,2,8,9,17})
        for(unsigned r=0;r<3;++r)run(r,n);
}
