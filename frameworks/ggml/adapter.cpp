// ggml accelerator plugin. GGML owns the host boundary tensors. K2RT owns
// every intermediate during execution. No CPU graph_compute implementation.
#include "ggml-backend-impl.h"
#include "k2rt_tensor.h"
#include <algorithm>
#include <cstring>
#include <cstdio>
#include <map>
#include <memory>
#include <set>
#include <vector>

namespace {
using T=const ggml_tensor*;
using ID=k2rt_tensor;
using Node=k2rt_tensor_node_v1;
struct Owner {
    k2rt_tensor_api_v1 rt{};
    k2rt_tensor_context *ctx=nullptr;
    bool sinks=false;
    bool failed=false;
    ~Owner() {
        if(ctx && rt.close(&ctx)) std::fprintf(stderr,"K2RT GGML close failed\n");
    }
};
struct Plan {
    uint32_t op;
    T x,w,y;
};
bool dense(T t) {
    return t && t->type==GGML_TYPE_F32 && !t->view_src &&
           t->ne[2]==1 && t->ne[3]==1 && t->ne[0]>0 && t->ne[1]>0 &&
           t->ne[0]<=INT32_MAX/t->ne[1] && ggml_is_contiguous(t);
}
bool shape(T a,T b) {return ggml_are_same_shape(a,b);}
bool lower(T t,Plan &p) {
    if(!dense(t)) return false;
    T a=t->src[0], b=t->src[1];
    if(!dense(a) || (b && !dense(b))) return false;
    for(int i=2;i<GGML_MAX_SRC;++i) if(t->src[i]) return false;
    p={0,a,b,t};
    switch(t->op) {
    case GGML_OP_MUL_MAT:
        if(!b || a->ne[0]!=b->ne[0] || t->ne[0]!=a->ne[1] || t->ne[1]!=b->ne[1]) return false;
        // GGML stores W as [K,N] with ne[0] contiguous, X as [K,M].
        // K2RT accepts the same bytes as W[N,K], X[M,K].
        p={K2RT_TENSOR_LINEAR,b,a,t}; return true;
    case GGML_OP_ADD: case GGML_OP_MUL:
        if(!b || !shape(a,t)) return false;
        if(shape(a,b)) p.op=t->op==GGML_OP_ADD ? K2RT_TENSOR_ADD : K2RT_TENSOR_MUL;
        else if(t->op==GGML_OP_ADD && b->ne[1]==1 && b->ne[0]==a->ne[0]) p.op=K2RT_TENSOR_BIAS;
        return p.op!=0;
    case GGML_OP_SUM_ROWS:
        p.op=K2RT_TENSOR_SUM_LAST;
        return !b && t->ne[0]==1 && t->ne[1]==a->ne[1];
    case GGML_OP_UNARY:
        if(b || !shape(a,t)) return false;
        switch(ggml_get_unary_op(t)) {
        case GGML_UNARY_OP_RELU:p.op=K2RT_TENSOR_RELU;return true;
        case GGML_UNARY_OP_SILU:p.op=K2RT_TENSOR_SILU;return true;
        default:return false;
        }
    default:return false;
    }
}
void check(int rc) { if(rc) throw rc; }

ggml_status compute(ggml_backend_t backend,ggml_cgraph *g) noexcept {
    auto &o=*static_cast<Owner*>(backend->context);
    const int count=ggml_graph_n_nodes(g);
    if(o.failed || count<1 || count>K2RT_TENSOR_MAX_NODES) return GGML_STATUS_FAILED;
    std::map<T,ID> handles;
    std::vector<std::pair<T,std::vector<float>>> results;
    int status=0;
    try {
        std::set<T> writes,consumed,replicate;
        std::vector<Plan> plans(count);
        for(int i=0;i<count;++i) {
            T y=ggml_graph_node(g,i);
            if(!lower(y,plans[i]) || !writes.emplace(y).second) {
                std::fprintf(stderr,"K2RT GGML unsupported node=%d op=%s\n",i,ggml_op_name(y->op));
                return GGML_STATUS_FAILED;
            }
            auto &p=plans[i];
            for(T v:{p.x,p.w,p.y}) if(v) {
                if(!v->data || (v->buffer && !ggml_backend_buffer_is_host(v->buffer)))
                    return GGML_STATUS_FAILED;
                handles.emplace(v,0);
            }
            consumed.insert(p.x);
            if(p.w) consumed.insert(p.w);
            if(p.op==K2RT_TENSOR_LINEAR || p.op==K2RT_TENSOR_BIAS) replicate.insert(p.w);
        }
        std::set<T> produced;
        std::vector<Node> nodes;
        for(const auto &p:plans) {
            for(T v:{p.x,p.w}) if(v && writes.count(v) && !produced.count(v))
                return GGML_STATUS_FAILED;
            if(replicate.count(p.y)) return GGML_STATUS_FAILED;
            produced.insert(p.y);
            if(!o.sinks || !consumed.count(p.y) || (p.y->flags&GGML_TENSOR_FLAG_OUTPUT))
                results.emplace_back(p.y,std::vector<float>(ggml_nelements(p.y)));
        }
        // Adapt to the row placement the runtime chose for X. Replicate a
        // right operand only when both domains consume it.
        auto input=[&](T v,uint32_t placement) {
            ID &id=handles.at(v);
            if(!id) {
                check(o.rt.alloc(o.ctx,v->ne[1],v->ne[0],placement,&id));
                check(o.rt.upload(o.ctx,id,v->data,ggml_nbytes(v)));
            }
            return id;
        };
        for(const auto &p:plans) {
            const ID x=input(p.x,K2RT_TENSOR_AUTO);
            ID w=0;
            if(p.w) {
                k2rt_tensor_info_v1 info{};
                check(o.rt.info(o.ctx,x,&info));
                uint32_t mode=info.placement;
                if(mode==K2RT_TENSOR_ROWS && replicate.count(p.w)) mode=K2RT_TENSOR_REPLICATE;
                if(mode==K2RT_TENSOR_ROWS && !handles.at(p.w)) {
                    ID &rhs=handles.at(p.w);
                    check(o.rt.like(o.ctx,x,p.w->ne[0],&rhs));
                    check(o.rt.upload(o.ctx,rhs,p.w->data,ggml_nbytes(p.w)));
                }
                w=input(p.w,mode);
            }
            ID &id=handles.at(p.y);
            check(o.rt.like(o.ctx,x,p.y->ne[0],&id));
            nodes.push_back({p.op,0,x,w,id,0,0});
        }
        check(o.rt.graph(o.ctx,nodes.data(),count));
        for(auto &[v,data]:results) check(o.rt.download(o.ctx,handles.at(v),data.data(),ggml_nbytes(v)));
    } catch(int rc) { status=rc; }
      catch(...) { status=K2RT_NOMEM; }
    for(auto &pair:handles)
        if(pair.second && o.rt.release(o.ctx,&pair.second)) status=K2RT_RELEASE;
    if(status) {
        o.failed=true;
        std::fprintf(stderr,"K2RT GGML failed status=%d\n",status);
        return GGML_STATUS_FAILED;
    }
    for(const auto &r:results) std::memcpy(r.first->data,r.second.data(),ggml_nbytes(r.first));
    return GGML_STATUS_SUCCESS;
}
ggml_backend_t open(ggml_backend_dev_t device,const char *params) noexcept {
    if(params && params[0] && std::strcmp(params,"sinks")) return nullptr;
    try {
        auto o=std::make_unique<Owner>();
        auto b=std::make_unique<ggml_backend>();
        o->sinks=params && !std::strcmp(params,"sinks");
        k2rt_request req{1,0,0,0,sizeof(o->rt)};
        uint32_t written=0;
        check(k2rt_tensor_get_api(&req,&o->rt,&written));
        if(written!=sizeof(o->rt) || o->rt.major!=1) return nullptr;
        check(o->rt.open(0,nullptr,&o->ctx));
        static ggml_guid guid={0x6b,0x32,0x72,0x74,0x5b,0xe7,0x42,0x96,
                               0x8f,0x87,0x40,0x32,0x52,0x1e,0x11,0x03};
        b->guid=&guid;
        b->iface.get_name=[](ggml_backend_t){return "K2RT";};
        b->iface.graph_compute=compute;
        b->iface.free=[](ggml_backend_t v){delete static_cast<Owner*>(v->context);delete v;};
        b->device=device;
        b->context=o.release();
        return b.release();
    } catch(...) {return nullptr;}
}
int stats(ggml_backend_t b,k2rt_tensor_stats_v1 *out) {
    if(!b || b->iface.graph_compute!=compute || !out) return K2RT_INVALID;
    auto &o=*static_cast<Owner*>(b->context);
    return o.rt.stats(o.ctx,out);
}
struct Registry {
    ggml_backend_reg reg{};
    ggml_backend_device dev{};
    Registry() {
        reg.api_version=GGML_BACKEND_API_VERSION;
        reg.context=&dev;
        reg.iface.get_name=[](ggml_backend_reg_t){return "K2RT";};
        reg.iface.get_device_count=[](ggml_backend_reg_t){return size_t(1);};
        reg.iface.get_device=[](ggml_backend_reg_t r,size_t i){
            return i ? nullptr : static_cast<ggml_backend_dev_t>(r->context);};
        reg.iface.get_proc_address=[](ggml_backend_reg_t,const char *name)->void* {
            return name && !std::strcmp(name,"k2rt_ggml_stats_v1") ? reinterpret_cast<void*>(stats) : nullptr;};
        dev.reg=&reg;
        auto &f=dev.iface;
        f.get_name=[](ggml_backend_dev_t){return "K2RT0";};
        f.get_description=[](ggml_backend_dev_t){return "K2RT logical card, dense FP32 subgraphs";};
        f.get_type=[](ggml_backend_dev_t){return GGML_BACKEND_DEVICE_TYPE_ACCEL;};
        f.get_memory=[](ggml_backend_dev_t,size_t *free,size_t *total){*free=0;*total=0;};
        f.get_props=[](ggml_backend_dev_t d,ggml_backend_dev_props *p){
            *p={};p->name=d->iface.get_name(d);p->description=d->iface.get_description(d);
            p->type=d->iface.get_type(d);};
        f.get_buffer_type=[](ggml_backend_dev_t){return ggml_backend_cpu_buffer_type();};
        f.supports_buft=[](ggml_backend_dev_t,ggml_backend_buffer_type_t t){return ggml_backend_buft_is_host(t);};
        f.supports_op=[](ggml_backend_dev_t,T t){Plan p{};return lower(t,p);};
        f.init_backend=open;
    }
};
ggml_backend_reg_t registry() {
    static Registry r;
    return &r.reg;
}
}
GGML_BACKEND_DL_IMPL(registry)
