// SPDX-License-Identifier: Apache-2.0
// GGML shim. No speculative traversal of real computation. Ordered outputs
// keep their original addresses; skip only metadata that has no writer.
static bool k2g_pd0(const ggml_tensor* t,uint64_t bytes,size_t align){
    if(!t || !t->data || uintptr_t(t->data)%align)return false;
    auto b=buffer_of(t);
    if(!b || !b->type || b->type->split || b->type->id || !b->base || bytes>b->size)return false;
    auto p=uintptr_t(t->data),base=uintptr_t(b->base);
    return b->size<=UINTPTR_MAX-base && p>=base && p-base<=b->size-bytes;
}
static bool k2g_bind(backend_context* c,ggml_tensor* t,const ggml_tensor* x,int n,int m,
                     k2rt_dense_group56& v,int i){
    if(!t || t->op!=GGML_OP_MUL_MAT || t->view_src || t->src[1]!=x ||
       !k2_matrix(t,n,m) || !k2g_pd0(t,4ULL*n*m,64) || !activation_candidate(c,t))return false;
    auto w=t->src[0];
    if(!w || !w->extra || w->view_src || w->type!=GGML_TYPE_Q4_0 ||
       w->ne[0]!=2048 || w->ne[1]!=n || w->ne[2]!=1 || w->ne[3]!=1)return false;
    auto* p=static_cast<tensor_parts*>(w->extra);
    if(!p->common || !p->common_weight[0] || !k2g_pd0(w,p->physical[0],256))return false;
    auto& ref=*p->common_weight[0];
    const auto info=ref.info();
    if(ref.data()!=w->data || p->ptr[0]!=w->data || info.device!=0 || info.k!=2048 || info.n!=n ||
       info.abi_version!=1 || info.quant_type!=2 || info.layout!=1 || info.scale_order!=1 ||
       info.kp!=2048 || info.np!=n || info.scale_offset!=size_t(n)*1024 ||
       info.payload_bytes<size_t(n)*1152 || !ref.statistics().uploads ||
       !ref.generation() || info.payload_bytes>p->physical[0] || !ref.v7_ready() ||
       ref.v7_wave60() || ref.v7_super96() || ref.v7_wave102() || ref.pp_w4_ready() ||
       ref.pp_w8_ready() || !ref.w8_scales_data() || uintptr_t(ref.w8_scales_data())%64)return false;
    v.w[i]={nullptr,&ref,k2_span(w,p->physical[0]),ref.generation(),&kunlun::runtime_mutex()};
    v.y[i]=k2_span(t,4ULL*n*m);
    const uintptr_t y=uintptr_t(t->data),z=uintptr_t(x->data);
    if(y<z+8192ULL*m && z<y+4ULL*n*m)return false;
    if(i){
        uintptr_t other=v.y[0].base+v.y[0].offset;
        if((other<y+4ULL*n*m && y<other+4ULL*n*m) || v.w[0].common==&ref)return false;
    }
    return true;
}
static bool k2g_execute(backend_context* c,ggml_cgraph* graph,int& pos,ggml_tensor* t){
    auto& g=c->common;
    auto& a=c->activation;
    if(!g.group_mode || !g.handle || c->id || !a.enabled || t->op!=GGML_OP_MUL_MAT)return false;
    auto x=t->src[1];
    if(!x || x->ne[0]!=2048 || x->ne[1]<1 || x->ne[1]>512 ||
       (t->ne[0]!=2048 && t->ne[0]!=256 && t->ne[0]!=6144 && t->ne[0]!=5632))return false;
    const int m=int(x->ne[1]),n=int(t->ne[0]);
    auto rem=a.remaining.find(x);
    if(rem==a.remaining.end() || rem->second<2 || rem->second>3)return false;
    const bool same=activation_same(a,x);
    const bool kv=n==256;
    if(same && !kv)return false; // Already captured (e.g., second FFN input).
    if(kv && (!same || g.group_mode!=2 || m!=1 || a.generation!=g.snapshot ||
              !a.lease[0].matches(0,2048,m,kunlun::InputType::f32,a.generation)))return false;
    if(!k2_matrix(x,2048,m) || !k2g_pd0(x,8192ULL*m,64))return false;
    k2rt_dense_group56 v{};
    v.x=k2_span(x,8192ULL*m); v.rows=m; v.columns=n;
    if(!k2g_bind(c,t,x,n,m,v,0)){++g.group_declines;return false;}
    ggml_tensor* b=nullptr;
    int next=pos+1;
    if(g.group_mode==2 && m==1 && n!=2048 && rem->second==2){
        while(next<ggml_graph_n_nodes(graph)){
            auto node=ggml_graph_node(graph,next);
            if(node->op!=GGML_OP_VIEW && node->op!=GGML_OP_RESHAPE &&
               node->op!=GGML_OP_PERMUTE && node->op!=GGML_OP_TRANSPOSE){
                if(k2g_bind(c,node,x,n,m,v,1))b=node;
                break;
            }
            ++next;
        }
        if(!b){++g.group_declines;v.w[1]={};v.y[1]={};}
    }
    if(kv && !b)return false;
    v.op=b?(kv?K2RT_GROUP_KV56:K2RT_GROUP_GU56):K2RT_GROUP_CAPTURE56;
    // No fallback after beginning the group. Preserve graph-local lease
    // generations and retirement exactly at the final logical consumer.
    activation_write(c,t);
    if(b)activation_write(c,b);
    activation_begin(c,t);
    GGML_ASSERT(a.use && a.generation && activation_same(a,x));
    v.generation=a.generation;
    if(!b || kv)v.lease=&a.lease[0];
    kunlun::kv_max_invalidate(0,t->data,ggml_nbytes(t));
    if(b)kunlun::kv_max_invalidate(0,b->data,ggml_nbytes(b));
    kunlun::select(0);
    kunlun::diagnostic_tensor(t->name,t->ne);
    K2Bridge::require(g.group_api.run(g.handle,&v),"group56");
    const size_t count=b?2:1;
    common_m[0][m]+=count;
    g.allocated_x=std::max(g.allocated_x,size_t(v.x.bytes));
    g.allocated_y=std::max(g.allocated_y,size_t(std::max(v.y[0].bytes,v.y[1].bytes)));
    if(b){
        if(kv){++g.duo_kv;a.hits[0]+=2;}else ++g.duo_gu;
        g.meta_skip+=size_t(next-pos-1);
        pos=next;
    }else{
        ++g.captures[m>1];g.snapshot=a.generation;
    }
    activation_end(c,t);
    if(b)activation_end(c,b);
    return true;
}
