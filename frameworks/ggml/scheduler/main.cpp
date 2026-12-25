#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "k2rt_tensor.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

static void require(bool value,const char *msg) { if(!value) throw std::runtime_error(msg); }

int main(int argc,char **argv) try {
    require(argc==2,"usage: ggml-schedule plugin");
    auto reg=ggml_backend_load(argv[1]);
    require(reg && ggml_backend_reg_dev_count(reg)==1,"registry");
    auto dev=ggml_backend_reg_dev_get(reg,0);
    auto card=ggml_backend_dev_init(dev,nullptr);
    auto cpu=ggml_backend_cpu_init();
    require(card && cpu,"init");
    using Stats=int(*)(ggml_backend_t,k2rt_tensor_stats_v1*);
    auto stats=reinterpret_cast<Stats>(ggml_backend_reg_get_proc_address(reg,"k2rt_ggml_stats_v1"));
    require(stats,"missing receipts");
    ggml_backend_t backends[]={card,cpu};
    auto sched=ggml_backend_sched_new(backends,nullptr,2,GGML_DEFAULT_GRAPH_SIZE,false,true);
    require(sched,"scheduler");
    auto ctx=ggml_init({4<<20,nullptr,true});
    require(ctx,"metadata");
    constexpr int m=8,k=128,n=256;
    auto x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,k,m);
    ggml_set_input(x);
    // Keep weights outside the scheduler's scratch graph. Input nodes
    // backed by scheduler memory may be overwritten after their last use.
    auto weights=ggml_init({1<<20,nullptr,true});
    require(weights,"weight metadata");
    auto w=ggml_new_tensor_2d(weights,GGML_TYPE_F32,k,n);
    auto bias=ggml_new_tensor_1d(weights,GGML_TYPE_F32,n);
    auto buf=ggml_backend_alloc_ctx_tensors(weights,cpu);
    require(buf,"weight storage");
    ggml_backend_buffer_set_usage(buf,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    auto y=ggml_mul_mat(ctx,w,x);
    auto plus=ggml_add(ctx,y,bias);
    auto z=ggml_relu(ctx,plus);
    auto root=ggml_sqrt(ctx,z);
    auto out=ggml_sum_rows(ctx,root);
    ggml_set_output(out);
    auto g=ggml_new_graph(ctx);
    ggml_build_forward_expand(g,out);
    require(!ggml_backend_dev_supports_op(dev,root),"unexpected sqrt support");
    require(ggml_backend_sched_alloc_graph(sched,g),"schedule");
    int offloaded=0,hosts=0;
    for(int j=0;j<ggml_graph_n_nodes(g);++j) {
        auto node=ggml_graph_node(g,j);
        auto got=ggml_backend_sched_get_tensor_backend(sched,node);
        require(got,"unassigned");
        std::printf("node=%d op=%s backend=%s\n",j,ggml_op_desc(node),ggml_backend_name(got));
        if(got==card) ++offloaded;
        if(got==cpu) ++hosts;
        require(got==(node==root ? cpu : card),"unexpected dispatch");
    }
    const auto splits=ggml_backend_sched_get_n_splits(sched);
    require(offloaded==4 && hosts==1 && splits==3,"partition");
    std::vector<float> a(m*k),b(n*k),c(n),d(m);
    for(int i=0;i<n*k;++i) b[i]=float(i%7-3)*.125f;
    for(int i=0;i<n;++i) c[i]=float(i%3-1)*.0625f;
    ggml_backend_tensor_set(w,b.data(),0,b.size()*sizeof(float));
    ggml_backend_tensor_set(bias,c.data(),0,c.size()*sizeof(float));
    double max_error=0;
    for(int pass=0;pass<2;++pass) {
        for(int i=0;i<m*k;++i) a[i]=float(i%5-2)*(pass ? -.25f : .25f);
        ggml_backend_tensor_set(x,a.data(),0,a.size()*sizeof(float));
        require(ggml_backend_sched_graph_compute(sched,g)==GGML_STATUS_SUCCESS,"compute");
        ggml_backend_tensor_get(out,d.data(),0,d.size()*sizeof(float));
        for(int r=0;r<m;++r) {
            double expected=0;
            for(int i=0;i<n;++i) {
                double dot=0;
                for(int j=0;j<k;++j) dot+=double(a[r*k+j])*b[i*k+j];
                expected+=std::sqrt(std::max(0.,dot+c[i]));
            }
            double err=std::abs(d[r]-expected);
            if(!(err<1.e-5+2.e-6*std::abs(expected))) {
                std::fprintf(stderr,"pass=%d row=%d expected=%.12g got=%.12g error=%.12g\n",
                             pass,r,expected,d[r],err);
            }
            require(err<1.e-5+2.e-6*std::abs(expected),"result mismatch");
            max_error=std::max(max_error,err);
        }
    }
    k2rt_tensor_stats_v1 s{};
    require(!stats(card,&s) && s.graphs==4 && s.nodes==8 && s.storages==0 && s.handles==0 &&
            !s.failed,"bad receipts");
    std::printf("GGML_PARTITION_OK passes=2 splits_each=%d card_nodes=%lu cpu_nodes=%d "
                "card_graphs=%lu max_abs=%.9g h2d=%lu,%lu d2h=%lu,%lu\n",
                splits,s.nodes,hosts*2,s.graphs,max_error,s.pd[0].h2d_bytes,s.pd[1].h2d_bytes,
                s.pd[0].d2h_bytes,s.pd[1].d2h_bytes);
    ggml_backend_sched_free(sched);
    ggml_free(ctx);
    ggml_backend_buffer_free(buf);
    ggml_free(weights);
    ggml_backend_free(cpu);
    ggml_backend_free(card);
    ggml_backend_unload(reg);
    return 0;
} catch(const std::exception& e) {
    std::fprintf(stderr,"GGML_PARTITION_FAIL %s\n",e.what());
    return 1;
}
