#include "ggml.h"
#include "gguf.h"
#include "ggml-backend.h"
#include "k2rt_tensor.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

static void require(bool value,const char *msg) { if(!value) throw std::runtime_error(msg); }
static float *values(ggml_tensor *x) {return static_cast<float*>(x->data);}

// Scope is deliberately an unquantized projection fixture. Both host and
// device receive the same expanded floats. Never enable this conversion in
// supports_op for GGML Q8_0 or claim a full quantized model run.
static void fixture(const char *path,ggml_tensor *x,ggml_tensor *w) {
    ggml_context *meta=nullptr;
    auto *u=gguf_init_from_file(path,{true,&meta});
    require(u && meta,"invalid GGUF");
    FILE *f=std::fopen(path,"rb");require(f,"model not readable");
    auto decode=[&](const char *key,float *out,int row,int n) {
        auto *t=ggml_get_tensor(meta,key);
        require(t && t->type==GGML_TYPE_Q8_0 && t->ne[0]==2048 && t->ne[1]>=row+n,
                "unexpected projection data");
        auto id=gguf_find_tensor(u,key);
        size_t stride=ggml_row_size(t->type,t->ne[0]);
        auto absolute=gguf_get_data_offset(u)+gguf_get_tensor_offset(u,id)+stride*row;
        require(std::fseek(f,long(absolute),SEEK_SET)==0,"seek");
        std::vector<uint8_t> block(stride);
        for(int j=0;j<n;++j) {
            require(std::fread(block.data(),1,stride,f)==stride,"short read");
            ggml_get_type_traits(t->type)->to_float(block.data(),out+j*2048,2048);
        }
    };
    int ids[8]={0,608,9467,357,4863,1066,2003,15008};
    for(int j=0;j<8;++j) decode("token_embd.weight",values(x)+j*2048,ids[j],1);
    decode("blk.0.attn_k.weight",values(w),0,256);
    size_t bytes=0,blocks=0;
    for(int64_t j=0;j<gguf_get_n_tensors(u);++j) if(gguf_get_tensor_type(u,j)==GGML_TYPE_Q8_0) {
        bytes+=gguf_get_tensor_size(u,j);++blocks;
    }
    std::printf("GGUF tensors=%lld q8_0=%zu compressed_bytes=%zu fixture_host_expanded=1\n",
                (long long)gguf_get_n_tensors(u),blocks,bytes);
    std::fclose(f);gguf_free(u);ggml_free(meta);
}

int main(int argc,char **argv) try {
    require(argc==2 || argc==3,"usage: check plugin [GGUF]");
    const bool real=argc==3;
    auto reg=ggml_backend_load(argv[1]);
    require(reg && ggml_backend_reg_dev_count(reg)==1,"GGML plugin unavailable");
    auto dev=ggml_backend_reg_dev_get(reg,0);
    require(!std::strcmp(ggml_backend_dev_name(dev),"K2RT0"),"device registration");
    auto b=ggml_backend_dev_init(dev,"sinks");
    require(b,"could not open logical device");
    using Stats=int(*)(ggml_backend_t,k2rt_tensor_stats_v1*);
    auto stats=reinterpret_cast<Stats>(ggml_backend_reg_get_proc_address(reg,"k2rt_ggml_stats_v1"));
    require(stats,"missing receipts");
    auto ctx=ggml_init({16<<20,nullptr,false});
    require(ctx,"host graph allocation");
    const int m=real?8:128,k=real?2048:128,n=256;
    auto x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,k,m);
    auto w=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,k,n);
    auto bias=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,n);
    auto y=ggml_mul_mat(ctx,w,x);
    auto plus=ggml_add(ctx,y,bias);
    auto z=ggml_relu(ctx,plus);
    auto out=ggml_sum_rows(ctx,z);
    auto g=ggml_new_graph(ctx);
    ggml_build_forward_expand(g,out);
    if(real) fixture(argv[2],x,w);
    else {
        for(int i=0;i<m*k;++i) values(x)[i]=float(i%5-2)*.25f;
        for(int i=0;i<n*k;++i) values(w)[i]=float(i%7-3)*.125f;
    }
    for(int i=0;i<n;++i) values(bias)[i]=float(i%3-1)*.0625f;
    auto unsupported=ggml_sqrt(ctx,z);
    auto neg=ggml_new_graph(ctx);
    ggml_build_forward_expand(neg,unsupported);
    auto qw=ggml_new_tensor_2d(ctx,GGML_TYPE_Q8_0,k,n);
    require(!ggml_backend_dev_supports_op(dev,ggml_mul_mat(ctx,qw,x)), "accepted Q8_0");
    require(!ggml_backend_dev_supports_op(dev,unsupported),"accepted sqrt");
    require(ggml_backend_graph_compute(b,neg)==GGML_STATUS_FAILED,"implicit fallback");
    k2rt_tensor_stats_v1 s{};
    require(!stats(b,&s) && !s.graphs && !s.nodes && !s.pd[0].h2d_bytes && !s.pd[1].h2d_bytes,
            "submission before full graph validation");
    double max_absolute=0;
    for(int j=0;j<2;++j) {
        if(j) for(int i=0;i<m*k;++i) values(x)[i]=-values(x)[i];
        require(ggml_backend_graph_compute(b,g)==GGML_STATUS_SUCCESS,"compute");
        for(int r=0;r<m;++r) {
            double expected=0;
            for(int i=0;i<n;++i) {
                double dot=0;
                for(int a=0;a<k;++a) dot+=double(values(x)[r*k+a])*values(w)[i*k+a];
                expected+=std::max(0.,dot+values(bias)[i]);
            }
            double error=std::abs(values(out)[r]-expected);
            max_absolute=std::max(max_absolute,error);
            require(error<=(real?1.e-4+1.e-4*std::abs(expected):0.),"result mismatch");
        }
    }
    require(!stats(b,&s) && s.graphs==2 && s.nodes==8 && s.storages==0 && s.handles==0 &&
            !s.failed && (s.pd[0].d2h_bytes+s.pd[1].d2h_bytes)==uint64_t(8*m),"receipts");
    std::printf("GGML_OK m=%d n=%d k=%d max_abs=%.9g graphs=2 nodes=8 h2d=%lu,%lu d2h=%lu,%lu "
                "waits=%lu,%lu\n",m,n,k,max_absolute,s.pd[0].h2d_bytes,s.pd[1].h2d_bytes,
                s.pd[0].d2h_bytes,s.pd[1].d2h_bytes,s.pd[0].waits,s.pd[1].waits);
    ggml_free(ctx);
    ggml_backend_free(b);
    ggml_backend_unload(reg);
    return 0;
} catch(const std::exception& e) {
    std::fprintf(stderr,"GGML_FAIL %s\n",e.what());
    return 1;
}
