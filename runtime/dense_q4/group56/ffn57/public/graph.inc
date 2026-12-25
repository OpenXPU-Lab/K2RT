// SPDX-License-Identifier: Apache-2.0
// Graph-local consumers include views, metadata, and non-matmul users.
struct Users57 {
    std::map<const ggml_tensor*,size_t> edges;
    Users57(bool enabled,ggml_cgraph* graph) {
        if(enabled)for(int i=0;i<ggml_graph_n_nodes(graph);++i)
            for(auto x:ggml_graph_node(graph,i)->src)if(x)++edges[x];
    }
    bool exact(const ggml_tensor* x,size_t n)const{
        auto it=edges.find(x);return it!=edges.end() && it->second==n;
    }
};
static bool k2f_execute(backend_context* c,ggml_cgraph* graph,int& pos,ggml_tensor* t,
                        const Users57 &users){
    auto &g=c->common;
    auto &f=g.branch;
    auto &a=c->activation;
    if(!f.mode || g.group_mode!=2 || !g.handle || c->id || !a.enabled ||
       t->op!=GGML_OP_MUL_MAT || t->ne[1]!=1 || (t->ne[0]!=6144 && t->ne[0]!=5632))return false;
    auto x=t->src[1];
    if(!x || x->ne[0]!=2048)return false;
    ++f.attempts;
    auto pattern=[&](){++f.pattern;return false;};
    auto decline=[&](){++f.unsafe;return false;};
    if(ggml_graph_n_nodes(graph)-pos<4)return pattern();
    auto b=ggml_graph_node(graph,pos+1),h=ggml_graph_node(graph,pos+2),y=ggml_graph_node(graph,pos+3);
    auto gate=h->src[0],up=h->src[1];
    if(t==b || b->op!=GGML_OP_MUL_MAT || b->src[1]!=x || h->op!=GGML_OP_GLU ||
       !((gate==t && up==b)||(gate==b && up==t)) || y->op!=GGML_OP_MUL_MAT ||
       y->src[1]!=h || !y->src[0])return pattern();
    const int n=int(t->ne[0]);
    auto rx=a.remaining.find(x),rh=a.remaining.find(h);
    if(a.input || a.use || a.generation==UINT64_MAX || rx==a.remaining.end() || rx->second!=2 ||
       rh==a.remaining.end() || rh->second!=1 || !users.exact(x,2) || x->view_src ||
       !k2_matrix(x,2048,1) || !k2g_pd0(x,8192,64) || !k2_matrix(h,n,1) ||
       !k2g_pd0(h,4ULL*n,64) || !k2_matrix(y,2048,1) || !k2g_pd0(y,8192,64) ||
       !activation_candidate(c,y) || *glu_reason(h))return decline();
    for(auto z:{gate,up,h,y}){
        if(z->view_src || (z->flags&GGML_TENSOR_FLAG_NO_FUSION) ||
           !(z->flags&GGML_TENSOR_FLAG_COMPUTE))return decline();
        if(z!=y && (!users.exact(z,1) || (z->flags&GGML_TENSOR_FLAG_OUTPUT)))return decline();
        for(int j=2;j<GGML_MAX_SRC;j++)if(z->src[j])return decline();
    }
    k2rt_dense_group56 pair{};
    if(!k2g_bind(c,gate,x,n,1,pair,0) || !k2g_bind(c,up,x,n,1,pair,1))return decline();
    auto w=y->src[0];auto p=static_cast<tensor_parts*>(w->extra);
    if(!p || !p->common || !p->common_weight[0] || w->view_src || w->type!=GGML_TYPE_Q4_0 ||
       w->ne[0]!=n || w->ne[1]!=2048 || w->ne[2]!=1 || w->ne[3]!=1 ||
       !k2g_pd0(w,p->physical[0],256) || buffer_of(w)->type->scratch)return decline();
    group_weight56(p,w);
    auto& ref=*p->common_weight[0];
    if(w->data!=ref.data() || w->data!=p->ptr[0] || !ref.generation() || !ref.v7_wave102() ||
       !ref.w8_scales_data() || ref.info().payload_bytes>p->physical[0])return decline();
    k2rt_ffn57_view v{};
    v.width=n;v.segmented=f.mode%2;v.reuse_dead=f.mode>2;
    v.generation=a.generation+1;v.glu=&c->glu;
    v.weights[0]=pair.w[0];v.weights[1]=pair.w[1];
    v.weights[2]={nullptr,&ref,k2_span(w,p->physical[0]),ref.generation(),&kunlun::runtime_mutex()};
    ggml_tensor* io[]={x,gate,up,h,y};
    bool reuse=false;
    for(int i=0;i<5;i++){
        auto z=io[i];
        v.io[i]=k2_span(z,ggml_nbytes(z));v.roots[i]=group_token56(g,z);
        for(int j=0;j<i;j++){
            auto u=io[j];
            if(uintptr_t(z->data)>=uintptr_t(u->data)+ggml_nbytes(u) ||
               uintptr_t(u->data)>=uintptr_t(z->data)+ggml_nbytes(z))continue;
            if(!v.reuse_dead || buffer_of(u)!=buffer_of(z) ||
               (u->flags&(GGML_TENSOR_FLAG_INPUT|GGML_TENSOR_FLAG_OUTPUT)) ||
               !((i==3 && j==0)||(i==4 && j<3)))return decline();
            reuse=true;
        }
    }
    ++f.candidates;
    kunlun::select(0);
    k2rt_ffn57_result r{};
    K2Bridge::require(k2rt_dense_ffn57_run(g.handle,&v,&r),"ffn57");
    if(!r.hit){
        GGML_ASSERT(!r.generation && !r.submitted && !r.completed && !r.waits &&
                    !r.quant && !r.generic && !r.wave && !r.glu);
        ++f.misses;return false;
    }
    GGML_ASSERT(r.generation==v.generation && r.hit==1 && r.completed==5 && r.submitted==5 &&
       r.waits==(v.segmented?3U:1U) && r.quant==2 && r.glu==1 && r.wave==1 && r.generic==1);
    // The queue is drained. Retire the original logical consumers exactly once.
    activation_begin(c,t);
    GGML_ASSERT(a.use && a.generation==v.generation && activation_same(a,x));
    activation_end(c,t);activation_end(c,b);activation_end(c,y);
    GGML_ASSERT(!a.input && !a.use && !rx->second && !rh->second);
    for(auto z:{gate,up,h,y})kunlun::kv_max_invalidate(0,z->data,ggml_nbytes(z));
    for(auto &token:v.roots)f.roots+=bool(token.id);
    f.borrowed+=group_adopted56(t)+group_adopted56(b)+group_adopted56(y);
    g.allocated_x=std::max(g.allocated_x,size_t(std::max(v.io[0].bytes,v.io[3].bytes)));
    for(int i=1;i<=4;i++)g.allocated_y=std::max(g.allocated_y,size_t(v.io[i].bytes));
    ++c->glu_calls;c->glu_elements+=ggml_nelements(h);
    const char* phase=std::getenv("K200_PROFILE_PHASE");
    ++c->glu_phases[phase?phase:"other"];++c->glu_rows[1];
    common_m[0][1]+=3;
    ++f.hits;f.reuse+=reuse;f.completed+=r.completed;f.submitted+=r.submitted;
    f.waits+=r.waits;f.quant+=r.quant;f.generic+=r.generic;f.wave+=r.wave;f.glu+=r.glu;
    pos+=3;return true;
}
