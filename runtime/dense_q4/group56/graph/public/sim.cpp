// SPDX-License-Identifier: Apache-2.0
// Graph-lifetime test. Device addresses are opaque numbers and never dereferenced.
#include "k2rt_dense_group56.h"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>
#include <climits>
#include <algorithm>
#include <stdexcept>
#define GGML_ASSERT(x) assert(x)
#define K200_DIAG_SCOPE(...)
struct Type { int id=0; bool split=false; };
struct Buffer { Type* type; void *base; size_t size; };
using ggml_backend_buffer_t=Buffer*;
enum ggml_type{GGML_TYPE_F32, GGML_TYPE_Q4_0};
enum Op {GGML_OP_NONE,GGML_OP_VIEW,GGML_OP_RESHAPE,GGML_OP_PERMUTE,GGML_OP_TRANSPOSE,
         GGML_OP_MUL_MAT,GGML_OP_ROPE};
struct ggml_tensor{
    ggml_type type=GGML_TYPE_F32;Op op=GGML_OP_NONE;
    int64_t ne[4]{2048,1,1,1};size_t nb[4]{4,8192};
    Buffer* buffer{};void* data{};void* extra{};ggml_tensor *view_src{},*src[2]{};
    const char* name="host";
};
Buffer* buffer_of(const ggml_tensor* t){return (t->view_src?t->view_src:t)->buffer;}
bool ggml_is_matrix(const ggml_tensor* t){return t->ne[2]==1 && t->ne[3]==1;}
bool ggml_is_contiguous(const ggml_tensor* t){return t->nb[1]==4*size_t(t->ne[0]);}
size_t ggml_nbytes(const ggml_tensor* t){return 4*t->ne[0]*t->ne[1];}
using ggml_cgraph=std::vector<ggml_tensor*>;
int ggml_graph_n_nodes(const ggml_cgraph* g){return int(g->size());}
ggml_tensor* ggml_graph_node(ggml_cgraph* g,int i){return g->at(i);}
bool common_enabled(){return true;}
static int invalidates=0;
static std::map<int,size_t> common_m[2];
namespace kunlun{
enum class InputType{f32};
struct CommonQ4ActivationLease {
    uint64_t stamp=0;
    void reset(){stamp=0;}
    bool matches(int,int,int,InputType,uint64_t s)const{return stamp && stamp==s;}
};
void select(int id){assert(id==0);}
void kv_max_invalidate(int id,void*,size_t){assert(!id);++invalidates;}
void diagnostic_tensor(const char*,int64_t*){}
int& runtime_mutex(){static int cookie;return cookie;}
struct Weight{
    struct Info{
        int abi_version=1,quant_type=2,layout=1,scale_order=1,kp=2048,np=0,k=2048,n=0,device=0;
        size_t scale_offset=0,payload_bytes=0;
    } shape;
    struct Stats{unsigned uploads=1;} stats;
    uint64_t gen=7;
    void *p=nullptr;
    Info info()const{return shape;}
    Stats statistics()const{return stats;}
    uint64_t generation()const{return gen;}
    bool v7_ready()const{return true;}
    bool v7_wave60()const{return false;}
    bool v7_wave102()const{return false;}
    bool v7_super96()const{return false;}
    bool pp_w8_ready()const{return false;}
    bool pp_w4_ready()const{return false;}
    void* data()const{return p;}
    void* w8_scales_data()const{return reinterpret_cast<void*>(uintptr_t(p)+shape.payload_bytes);}
};
}
struct tensor_parts {bool common=true;void* ptr[2]{};size_t physical[2]{};kunlun::Weight* common_weight[2]{};};
static bool fail=false;
static std::vector<k2rt_dense_group56> log56;
static k2rt_status run(k2rt_dense_q4*,const k2rt_dense_group56* v){
    log56.push_back(*v);
    auto l=static_cast<kunlun::CommonQ4ActivationLease*>(v->lease);
    if(v->op==1){assert(l && !l->stamp);l->stamp=v->generation;}
    if(v->op==2)assert(!l);
    if(v->op==3)assert(l && l->stamp==v->generation);
    return fail?K2RT_BACKEND:K2RT_OK;
}
struct K2Bridge {
    k2rt_dense_q4* handle=reinterpret_cast<k2rt_dense_q4*>(4);
    k2rt_dense_group56_api group_api{1,0,24,0,run};
    int group_mode=2;uint64_t snapshot=0;
    size_t captures[2]{},duo_gu=0,duo_kv=0,meta_skip=0,group_declines=0,allocated_x=0,allocated_y=0;
    static void require(k2rt_status rc,const char*){if(rc)throw std::runtime_error("failure");}
};
#include "activation-fragment.inc"
#include "k2rt-group.inc"
struct Fixture{
    backend_context c{};
    Type ty{};
    Buffer b{&ty,(void*)0x10000000,0x20000000};
    ggml_tensor x,t[3],w[3],view,rope;
    tensor_parts parts[3];
    kunlun::Weight weights[3];
    ggml_cgraph graph;
    Fixture(int n,int m,bool qkv=false){
        log56.clear();invalidates=0;c.activation.enabled=true;x.buffer=&b;x.data=b.base;x.ne[1]=m;
        view.op=GGML_OP_VIEW;rope.op=GGML_OP_ROPE;rope.buffer=&b;rope.data=(void*)0x10800000;
        for(int i=0;i<3;i++){
            int width=qkv?(i==0?2048:256):n;
            w[i].buffer=&b;w[i].data=reinterpret_cast<void*>(0x20000000ull+0x1000000ull*i);
            w[i].type=GGML_TYPE_Q4_0;w[i].ne[1]=width;w[i].extra=&parts[i];
            auto& weight=weights[i];auto& s=weight.shape;
            s.n=s.np=width;s.scale_offset=width*1024;s.payload_bytes=width*1152;
            parts[i].ptr[0]=weight.p=w[i].data;parts[i].physical[0]=s.payload_bytes;parts[i].common_weight[0]=&weight;
            auto& y=t[i];y.op=GGML_OP_MUL_MAT;y.src[0]=&w[i];y.src[1]=&x;y.buffer=&b;
            y.ne[0]=width;y.ne[1]=m;y.nb[1]=4*width;y.data=reinterpret_cast<void*>(0x12000000ull+0x2000000ull*i);
        }
        if(qkv)graph={t,&rope,t+1,&view,t+2};else graph={t,t+1};
    }
    bool step(int& i){return k2g_execute(&c,&graph,i,graph.at(i));}
    void consume(int i){
        auto* a=graph.at(i);activation_write(&c,a);activation_begin(&c,a);
        assert(activation_ready(&c,0,2048,int(x.ne[1])));
        activation_end(&c,a);
    }
    void retired(){
        assert(!c.activation.remaining.at(&x) && !c.activation.input && !c.activation.lease[0].stamp);
    }
};
int main(){
    int count=0;
    for(int mode:{0,1,2})for(int m:{1,2,127,128,129,511,512})for(int n:{256,5632,6144}){
        const bool kv=n==256,pair=mode==2 && m==1;
        Fixture f(n,m,kv);auto& c=f.c;c.common.group_mode=mode;
        ActivationGraphScope scope(&c,&f.graph);int i=0;
        ++count;
        if(!mode){assert(!f.step(i)&&!i&&log56.empty()&&!c.activation.generation);continue;}
        assert(f.step(i));
        assert(c.activation.generation==1);
        if(kv){
            assert(i==0 && log56[0].op==1 && log56[0].columns==2048);
            activation_write(&c,&f.rope);i=2;
            if(pair){
                assert(f.step(i)&&i==4&&log56[1].op==3&&c.common.meta_skip==1);
                for(int j:{0,1})assert(log56[1].w[j].common==&f.weights[1+j] &&
                    log56[1].y[j].base+log56[1].y[j].offset==uintptr_t(f.t[j+1].data));
            }else{assert(!f.step(i)&&i==2);f.consume(i);i=4;assert(!f.step(i));f.consume(i);}
        }else if(pair){assert(i==1&&log56[0].op==2&&c.common.duo_gu==1);}
        else{assert(i==0&&log56[0].op==1);i=1;assert(!f.step(i));f.consume(i);}
        assert(invalidates==(pair?(kv?3:2):1));f.retired();
    }
    for(int j=0;j<16;j++){
        Fixture f(6144,1);auto& c=f.c;
        switch(j){
        case 0:f.x.ne[0]=4096;break;
        case 1:f.x.ne[1]=513;break;
        case 2:f.ty.split=true;break;
        case 3:f.t[0].data=f.x.data;break;
        case 4:f.weights[0].gen=0;break;
        case 5:f.weights[0].shape.layout=2;break;
        case 6:f.weights[0].stats.uploads=0;break;
        case 7:f.w[0].data=nullptr;break;
        case 8:c.id=1;break;
        case 9:c.activation.enabled=false;break;
        case 10:f.b.size=8192;break;
        case 11:f.graph.resize(1);break;
        case 12:f.w[0].view_src=&f.x;break;
        case 13:f.t[0].nb[1]++;break;
        case 14:f.t[0].data=(void*)0x12000004;break;
        case 15:f.weights[0].shape.np++;break;
        }
        ActivationGraphScope scope(&c,&f.graph);int i=0;
        assert(!f.step(i)&&!i&&!invalidates&&log56.empty()&&!c.activation.generation);
    }
    for(int j=0;j<4;j++){
        Fixture f(256,1,true);auto& c=f.c;
        if(j==0)f.graph[3]=&f.rope;
        if(j==1)f.t[2].data=f.t[1].data;
        ActivationGraphScope scope(&c,&f.graph);int i=0;
        assert(f.step(i));
        if(j==2){f.rope.data=f.x.data;activation_write(&c,&f.rope);assert(c.activation.write_invalidations==1);}
        if(j==3)++c.common.snapshot;
        i=2;assert(!f.step(i)&&i==2&&log56.size()==1&&invalidates==1);
    }
    Fixture f(5632,1);
    for(int generation:{1,2}){
        ActivationGraphScope scope(&f.c,&f.graph);int i=0;
        assert(f.step(i)&&log56.back().generation==uint64_t(generation));f.retired();
    }
    fail=true;
    try{ActivationGraphScope scope(&f.c,&f.graph);int i=0;f.step(i);assert(false);}
    catch(const std::runtime_error&){assert(log56.size()==3&&!f.c.activation.input);}
    printf("group56 host graph cases=%d negative=20 generations=2 injected_failure=1 device=0\n",count);
}
