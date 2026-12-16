// SPDX-License-Identifier: Apache-2.0
#include "ggml.h"
#include "ggml-cpu.h"
#include <cassert>
#include <cstdio>

struct Seen { int calls=0, nth=0; };
static void callback(ggml_tensor * out,int ith,int nth,void * p) {
    if (ith) return;
    auto &seen=*static_cast<Seen *>(p);
    assert(nth>0);
    ++seen.calls;
    seen.nth=nth;
    static_cast<float *>(out->data)[0]=1;
}

int main() {
    auto *ctx=ggml_init({2*1024*1024,nullptr,false});
    auto *a=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,128,128);
    auto *b=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,128,128);
    ggml_set_zero(a);
    ggml_set_zero(b);
    ggml_tensor * args[]={ggml_mul_mat(ctx,a,b)};
    Seen seen;
    auto *out=ggml_custom_4d(ctx,GGML_TYPE_F32,1,1,1,1,args,1,callback,1,&seen);
    auto *graph=ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,out);
    assert(ggml_graph_compute_with_ctx(ctx,graph,4)==GGML_STATUS_SUCCESS);
    assert(seen.calls==1 && seen.nth==4 && static_cast<float *>(out->data)[0]==1);
    std::printf("GGML custom n_tasks=1, graph threads=4, callback calls=%d nth=%d\n",seen.calls,seen.nth);
    ggml_free(ctx);
}
