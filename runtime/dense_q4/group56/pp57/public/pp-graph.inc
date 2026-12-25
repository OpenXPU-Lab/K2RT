// SPDX-License-Identifier: Apache-2.0
struct ScopePP57 {
    k2rt_dense_q4* ctx;
    explicit ScopePP57(K2Bridge& g):ctx(g.pp.enabled && g.group_mode==2?g.handle:nullptr){
        if(ctx)K2Bridge::require(k2rt_dense_pp57_scope(ctx,1),"pp57-open");
    }
    ~ScopePP57(){
        if(ctx)K2Bridge::require(k2rt_dense_pp57_scope(ctx,0),"pp57-close");
    }
};
static bool k2p_execute(backend_context* c,ggml_tensor* t){
    auto& g=c->common;
    auto& p=g.pp;
    auto& a=c->activation;
    if(!p.enabled || !g.handle || g.group_mode!=2 || c->id || !a.enabled || !a.input ||
       a.use || a.generation!=g.snapshot || t->op!=GGML_OP_MUL_MAT)return false;
    auto x=t->src[1];
    if(!x || !activation_same(a,x) || x->ne[0]!=2048 || x->ne[1]<2 || x->ne[1]>512 ||
       (t->ne[0]!=256 && t->ne[0]!=5632 && t->ne[0]!=6144))return false;
    ++p.attempts;
    const int m=int(x->ne[1]),n=int(t->ne[0]);
    auto rem=a.remaining.find(x);
    k2rt_dense_group56 v{};
    if(rem==a.remaining.end() || rem->second<1 || rem->second>(n==256?2:1) ||
       !k2_matrix(x,2048,m) || !k2g_pd0(x,8192ULL*m,64) ||
       !a.lease[0].matches(0,2048,m,kunlun::InputType::f32,a.generation) ||
       a.lease[0].chunks()!=1 || !k2g_bind(c,t,x,n,m,v,0)){++p.misses;return false;}
    v.rows=m;v.columns=n;v.op=K2RT_GROUP_PP57;v.lease=&a.lease[0];
    v.generation=a.generation;v.x=k2_span(x,8192ULL*m);
    activation_write(c,t);activation_begin(c,t);
    GGML_ASSERT(activation_ready(c,0,2048,m) && a.generation==v.generation && activation_same(a,x));
    kunlun::kv_max_invalidate(0,t->data,ggml_nbytes(t));
    kunlun::select(0);
    kunlun::diagnostic_tensor(t->name,t->ne);
    k2rt_group_roots56 proof{};
    if(g.scratch.capacity){
        proof.x=group_token56(g,x);proof.y[0]=group_token56(g,t);
        K2Bridge::require(g.group_checked.run_roots(g.handle,&v,&proof),"pp57-roots");
    }else K2Bridge::require(g.group_api.run(g.handle,&v),"pp57");
    check(kunlun::wait()); // Preserve the original matmul graph boundary.
    ++p.waits;
    p.root_x+=bool(proof.x.id);p.root_y+=bool(proof.y[0].id);
    p.borrowed+=group_adopted56(t);++p.hits;
    if(n==256)++p.kv;else ++p.ff;
    ++a.hits[0];++common_m[0][m];
    g.allocated_x=std::max(g.allocated_x,size_t(v.x.bytes));
    g.allocated_y=std::max(g.allocated_y,size_t(v.y[0].bytes));
    activation_end(c,t);
    return true;
}
