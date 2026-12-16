// SPDX-License-Identifier: Apache-2.0
// CPU GGML replay of one admitted qwen4exp GDN row with caller-provided state.
#include "ggml.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
namespace fs=std::filesystem;
constexpr int width=2048, channels=8192, kv=16, heads=32, dim=128;
constexpr int rwords=channels*3, swords=dim*dim*heads;
constexpr float eps=1e-6f;

void need(bool yes,const char* why) { if (!yes) throw std::runtime_error(why); }
void read(const fs::path& path,void* data,std::size_t bytes) {
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    need(f && f.tellg()==static_cast<std::streamoff>(bytes),"binary extent");
    f.seekg(0);
    need(bool(f.read(static_cast<char*>(data),bytes)),"binary input");
}
void write(const fs::path& path,const void* data,std::size_t bytes) {
    std::ofstream f(path,std::ios::binary);
    need(bool(f.write(static_cast<const char*>(data),bytes)),"binary output");
}
ggml_type dtype(const std::string& s) {
    if (s=="Q4_K") return GGML_TYPE_Q4_K;
    if (s=="Q5_K") return GGML_TYPE_Q5_K;
    if (s=="Q6_K") return GGML_TYPE_Q6_K;
    if (s=="IQ4_XS") return GGML_TYPE_IQ4_XS;
    throw std::runtime_error("unsupported projection");
}
}

int main(int argc,char** argv) try {
    if (argc!=4) return 2;
    const fs::path root(argv[1]);
    const auto front_type=dtype(argv[2]);
    const auto back_type=dtype(argv[3]);
    auto* ctx=ggml_init({80ULL*1024*1024,nullptr,false});
    need(ctx,"GGML context");
    auto load=[&](const char* file,ggml_type type,int64_t n0,int64_t n1) {
        auto* t=ggml_new_tensor_2d(ctx,type,n0,n1);
        read(root/file,t->data,ggml_nbytes(t));
        return t;
    };
    auto* x=load("x.bin",GGML_TYPE_F32,width,1);
    auto* r=load("r.bin",GGML_TYPE_F32,3,channels);
    auto* s=ggml_reshape_4d(ctx,load("s.bin",GGML_TYPE_F32,swords,1),dim,dim,heads,1);
    auto* weight_front=load("qkvz.bin",front_type,width,12288);
    auto* weight_back=load("out.bin",back_type,4096,width);
    auto* weight_ba=load("baw.bin",GGML_TYPE_BF16,width,64);
    auto* taps=load("taps.bin",GGML_TYPE_F32,4,channels);
    auto* norm=load("norm.bin",GGML_TYPE_F32,dim,1);
    auto* dt=load("dt.bin",GGML_TYPE_F32,heads,1);
    auto* decay=load("a.bin",GGML_TYPE_F32,heads,1);

    auto* qkvz=ggml_mul_mat(ctx,weight_front,x);
    auto* qkv=ggml_reshape_2d(ctx,ggml_view_1d(ctx,qkvz,channels,0),1,channels);
    auto* conv_in=ggml_concat(ctx,r,qkv,0);
    auto* next_r=ggml_cont(ctx,ggml_view_2d(ctx,conv_in,3,channels,4*sizeof(float),sizeof(float)));
    auto* conv=ggml_silu(ctx,ggml_ssm_conv(ctx,conv_in,taps));
    auto part=[&](unsigned h,std::size_t offset) {
        return ggml_view_4d(ctx,conv,dim,h,1,1,dim*sizeof(float),
                            channels*sizeof(float),channels*sizeof(float),offset*sizeof(float));
    };
    auto qk_norm=[&](ggml_tensor* t) {
        return ggml_scale(ctx,ggml_rms_norm(ctx,t,eps/float(dim)),1.0f/std::sqrt(float(dim)));
    };
    auto* q=qk_norm(part(kv,0));
    auto* k=qk_norm(part(kv,dim*kv));
    auto* v=part(heads,2*dim*kv);
    auto* ba=ggml_mul_mat(ctx,weight_ba,x);
    auto* beta=ggml_reshape_4d(ctx,ggml_sigmoid(ctx,ggml_view_1d(ctx,ba,heads,0)),1,heads,1,1);
    auto* alpha=ggml_view_1d(ctx,ba,heads,heads*sizeof(float));
    auto* gate=ggml_reshape_4d(ctx,ggml_mul(ctx,ggml_softplus(ctx,ggml_add(ctx,alpha,dt)),decay),1,heads,1,1);
    auto* delta=ggml_gated_delta_net_ext(ctx,q,k,v,gate,beta,s,nullptr,nullptr,nullptr,nullptr,false);
    auto* core=ggml_view_2d(ctx,delta,dim,heads,dim*sizeof(float),0);
    auto* next_s=ggml_view_1d(ctx,delta,swords,4096*sizeof(float));
    auto* z=ggml_view_2d(ctx,qkvz,dim,heads,dim*sizeof(float),channels*sizeof(float));
    auto* mid=ggml_reshape_2d(ctx,ggml_mul(ctx,ggml_mul(ctx,ggml_rms_norm(ctx,core,eps),norm),
                                        ggml_sigmoid(ctx,z)),4096,1);
    auto* y=ggml_mul_mat(ctx,weight_back,mid);
    auto* graph=ggml_new_graph_custom(ctx,128,false);
    ggml_build_forward_expand(graph,y);
    ggml_build_forward_expand(graph,next_r);
    ggml_build_forward_expand(graph,next_s);

    ggml_cpu_init();
    auto options=ggml_threadpool_params_default(4);
    auto* pool=ggml_threadpool_new(&options);
    need(pool,"threadpool");
    auto plan=ggml_graph_plan(graph,4,pool);
    std::vector<uint8_t> work(plan.work_size+63);
    plan.work_data=reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(work.data())+63)&~uintptr_t(63));
    need(ggml_graph_compute(graph,&plan)==GGML_STATUS_SUCCESS,"GGML compute");
    write(root/"cpu-mid.bin",mid->data,4096*sizeof(float));
    write(root/"cpu-core.bin",core->data,4096*sizeof(float));
    write(root/"cpu-qkvz.bin",qkvz->data,12288*sizeof(float));
    write(root/"cpu-ba.bin",ba->data,64*sizeof(float));
    write(root/"cpu-y.bin",y->data,width*sizeof(float));
    write(root/"cpu-next-r.bin",next_r->data,rwords*sizeof(float));
    write(root/"cpu-next-s.bin",next_s->data,swords*sizeof(float));
    ggml_threadpool_free(pool);
    ggml_free(ctx);
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
