// SPDX-License-Identifier: Apache-2.0
// The only state belongs to the Dense owner, its Rust arena and its KV
// session. No extra device context, stream or scheduler is created here.
#include "ops61.hpp"
namespace k2rt61 {
using Layer=k2rt_block_layer_v1;
using Plan=k2rt_block_plan_v1;
using Request=k2rt_block_request_v1;
using Progress=k2rt_block_progress_v1;
using Span=k2rt_dense_span_v1;
using Weight=k2rt_dense_weight_ref_v1;
constexpr uint32_t width=2048;
constexpr uint64_t row=4*width;

static int block_plan(const Config60 *cfg,const Layer *layers,uint32_t count,Plan *out) {
    Plan p{};
    int rc=kv60_plan(cfg,&p.kv);
    if (rc) return rc;
    if (!out || !layers || count!=cfg->layers) return K2RT_INVALID;
    if (cfg->d*cfg->heads!=width || cfg->d*cfg->kv_heads!=256 ||
        cfg->write_dtype!=K2RT_FLASH_F32) return K2RT_UNSUPPORTED;
    uint32_t f=0;
    for (uint32_t i=0;i<count;++i) {
        const auto &l=layers[i];
        if (l.attention.reserved) return K2RT_INVALID;
        if (!k2rt60::supported(*cfg,l.attention.rope) || l.norm_width!=width ||
            (l.ffn_width!=5632 && l.ffn_width!=6144)) return K2RT_UNSUPPORTED;
        if (!std::isfinite(l.attn_eps) || l.attn_eps<=0 ||
            !std::isfinite(l.ffn_eps) || l.ffn_eps<=0 ||
            !std::isfinite(l.attn_residual) || !std::isfinite(l.ffn_residual)) return K2RT_INVALID;
        f=std::max(f,l.ffn_width);
    }
    p.h=row*cfg->max_rows;
    p.j=4ull*cfg->d*cfg->kv_heads*cfg->max_rows;
    p.w=4ull*f*cfg->max_rows;
    p.scratch_bytes=std::max(3*p.h+2*p.j,p.h+3*p.w);
    p.norm_bytes=2*row*count;
    p.private_bytes=p.kv.root_bytes+p.norm_bytes;
    if ((rc=root_plan(p.scratch_bytes,&p.scratch_reserved))) return rc;
    if ((rc=root_plan(p.private_bytes,&p.private_reserved))) return rc;
    *out=p;
    return K2RT_OK;
}

static int resolve(k2rt_dense_q4 *ctx,const Layer &l,Weight (&out)[4]) {
    const auto &a=l.attention.weight;
    const k2rt_gqa_weight_v1 *list[]={&a[0],&a[1],&a[2],&l.o,&l.gate,&l.up,&l.down};
    for (int i=3;i<7;++i) {
        for (int j=0;j<i;++j)
            if (list[i]->generation==list[j]->generation) return K2RT_INVALID;
        const int k=i==6?l.ffn_width:width;
        const int n=(i==4||i==5)?l.ffn_width:width;
        const int rc=k2rt60::resolve60(ctx,*list[i],k,n,out[i-3]);
        if (rc) return rc;
    }
    return K2RT_OK;
}

static int open_impl61(k2rt_dense_q4 *ctx,const Config60 *cfg,const Layer *layers,
                       uint32_t count,Cursor60 *out,const k2rt_stack_norm_v1 *final_norm) {
    return controlled([&]() -> int {
        Plan p{};
        int rc=block_plan(cfg,layers,count,&p);
        if (rc) return rc;
        if (!out || !kv60_same(*out,{}) || !cfg->model_epoch) return K2RT_INVALID;
        if ((rc=flash59_identity(ctx,cfg->common_runtime))) return rc;
        if (!cfg->generation || cfg->generation!=ctx->flash59_generation) return K2RT_OWNER;
        auto &s=ctx->kv60;
        if (s.cursor.session || s.internal) return K2RT_BUSY;
        if (ctx->info.failed) return K2RT_FAILED;
        if (!root_capable(ctx) || !ctx->workspace || !kv60_policy() ||
            !k2rt60::activation_policy() || !ops_policy()) return K2RT_UNSUPPORTED;
        const uint64_t extra=final_norm ? row+2*p.h : 0;
        if (p.private_reserved+p.scratch_reserved+extra>ctx->config.arena_bytes) return K2RT_NOMEM;
        std::vector<Layer> snapshot(layers,layers+count);
        std::vector<k2rt_gqa_layer_v1> roles(count);
        std::vector<uint32_t> norms(p.norm_bytes/4+(final_norm?width:0));
        size_t offset=0;
        for (uint32_t i=0;i<count;++i) {
            auto &l=snapshot[i];
            roles[i]=l.attention;
            Weight proj[3]{},tail[4]{};
            if ((rc=k2rt60::resolve_layer(ctx,*cfg,roles[i],proj))) return rc;
            if ((rc=resolve(ctx,l,tail))) return rc;
            for (const auto *v:{l.attn_norm,l.ffn_norm}) {
                if (!v || uintptr_t(v)%alignof(float)) return K2RT_INVALID;
                for (uint32_t j=0;j<width;++j) if (!std::isfinite(v[j])) return K2RT_INVALID;
                std::memcpy(norms.data()+offset,v,row);
                offset+=width;
            }
            l.attn_norm=l.ffn_norm=nullptr; // host input lifetime ends at open
        }
        const float eps=final_norm ? final_norm->eps : 0.f;
        if (final_norm) {
            const auto *v=final_norm->gamma;
            if (!v || uintptr_t(v)%alignof(float)) return K2RT_INVALID;
            for (uint32_t i=0;i<width;++i) if (!std::isfinite(v[i])) return K2RT_INVALID;
            std::memcpy(norms.data()+offset,v,row);
        }
        if ((rc=kv60_open_private(ctx,cfg,out,&norms))) return rc;
        s.output_eps=eps;
        s.blocks.swap(snapshot);
        s.roles.swap(roles);
        s.block_plan=p;
        return K2RT_OK;
    });
}

static int block_open(k2rt_dense_q4 *ctx,const Config60 *cfg,const Layer *layers,
                      uint32_t count,Cursor60 *out) {
    return open_impl61(ctx,cfg,layers,count,out,nullptr);
}

static k2rt_flash_view_v1 view(k2rt_block_region_v1 work,uint64_t offset,
                               uint32_t d,uint32_t h,uint32_t m,bool y=false) {
    const uint32_t pitch=4*d*h;
    return {{d,y?h:m,y?m:h,1},{4,y?4*d:pitch,y?pitch:4*d,pitch*m},
            work.offset+offset,pitch*m,K2RT_FLASH_F32,K2RT_FLASH_MANAGED,work.root,{}};
}

static k2rt_gqa_request_v1 make_gqa(const Config60 &c,const Plan &p,const Request &r) {
    const auto &w=r.scratch;
    const auto m=r.rows;
    k2rt_kv_step_v1 t{sizeof(t),r.layer,r.position,m,r.model_epoch,
        view(w,0,c.d,c.heads,m),
        view(w,2*p.h,c.d,c.kv_heads,m),
        view(w,2*p.h+p.j,c.d,c.kv_heads,m),
        view(w,2*p.h+2*p.j,c.d,c.heads,m,true)};
    return {t,w.root,w.offset+p.h};
}

static int region(k2rt_dense_q4 *ctx,const k2rt_block_region_v1 &v,
                  uint64_t bytes,Span &span,DeviceInterval &range) {
    int rc=root_view_impl(ctx,&v.root,v.offset,bytes,&span);
    if (rc) return rc;
    if ((rc=interval(span,bytes,32,range))) return rc;
    return (range.begin^(range.end-1))>>32 ? K2RT_INVALID : K2RT_OK;
}

static void *ptr(const Span &s,uint64_t offset=0) {
    return reinterpret_cast<void*>(s.base+s.offset+offset);
}

static int block_run_impl(k2rt_dense_q4 *ctx,Cursor60 *cursor,const Request *request,
                          Progress *progress,bool stack,[[maybe_unused]] uint32_t groups=0) {
    if (!progress) return K2RT_INVALID;
    *progress={};
    if (!request || !cursor) return K2RT_INVALID;
    return controlled([&]() -> int {
        int rc=kv60_access(ctx,cursor);
        if (rc) return rc;
        auto &s=ctx->kv60;
        const auto &c=s.config;
        const auto &p=s.block_plan;
        const auto r=*request;
        auto &done=*progress;
        if (stack!=(s.output_eps>0) || r.bytes!=sizeof(r) || r.reserved || r.layer>=s.blocks.size() ||
            r.layer!=cursor->next_layer || r.model_epoch!=c.model_epoch ||
            r.position!=cursor->committed || !r.rows || r.rows!=cursor->pending ||
            r.selection>K2RT_BLOCK_LAST_ROW || (r.selection && r.layer+1!=c.layers))
            return K2RT_INVALID;
        if (!ops_policy() || !k2rt60::activation_policy()) return K2RT_UNSUPPORTED;
        const auto &l=s.blocks[r.layer];
        const unsigned m=r.rows, n=r.selection?1:m;
        const uint64_t suffix=row*(m-n);
        const uint64_t a=p.h,b=p.h+p.w,z=p.h+2*p.w;
        const uint64_t attn=2*p.h+2*p.j;
        Weight tail[4]{};
        if ((rc=resolve(ctx,l,tail))) return rc;
        Span x{},temp{},y{},norms{};
        DeviceInterval ix{},it{},iy{};
        if ((rc=region(ctx,r.x,row*m,x,ix)) ||
            (rc=region(ctx,r.scratch,p.scratch_bytes,temp,it)) ||
            (rc=region(ctx,r.y,row*n,y,iy))) return rc;
        if (overlaps(ix,it) || overlaps(ix,iy) || overlaps(it,iy)) return K2RT_INVALID;
        {
            KVScope60 scope(s);
            rc=root_view_impl(ctx,&s.root,p.kv.root_bytes+2*row*r.layer,2*row,&norms);
            if (rc) return rc;
        }
        const auto gqa=make_gqa(c,p,r);
        if ((rc=k2rt60::execute_project(ctx,cursor,&gqa,&done.flash,&done.attention,true,true))) return rc;
        // A and C are narrow RMS data until Gate and Up read the final
        // normalization. C becomes the activation output after both reads.
        auto work=[&](uint64_t off) { return ptr(temp,off); };
        if (!can_norm(work(a),work(0),ptr(x),ptr(norms),width,m,l.attn_eps) ||
            !can_residual(work(0),work(2*p.h),work(a+suffix),ptr(x,suffix),width,n,l.attn_residual) ||
            !can_norm(work(z),work(a),work(0),ptr(norms,row),width,n,l.ffn_eps) ||
            !can_activate(work(z),work(a),work(b),l.ffn_width,n) ||
            !can_residual(ptr(y),work(b),work(a),work(0),width,n,l.ffn_residual)) return K2RT_INVALID;
        auto project=[&](unsigned index,uint64_t from,uint64_t to,unsigned count) {
            auto in=temp, out=temp;
            in.offset+=from; out.offset+=to;
            int status=run_device_impl(ctx,&tail[index],count,&in,&out);
            if (!status) ++done.projections;
            return status;
        };
        try {
            done.started=1;
            if (!ctx->flash59_kernel) ctx->flash59_kernel=std::make_unique<kunlun::Kernel>();
            auto &k=*ctx->flash59_kernel;
            if (!norm(k,work(a),work(0),ptr(x),ptr(norms),width,m,l.attn_eps))
                return kv60_fail(ctx,K2RT_BACKEND);
            ++done.norms;
            rc=k2rt60::execute_project(ctx,cursor,&gqa,&done.flash,&done.attention,true,false,groups);
            done.projections+=done.attention.dense;
            if (rc) return kv60_fail(ctx,rc);
            if ((rc=project(0,attn,a,m))) return kv60_fail(ctx,rc);
            // Selection changes the activation contract. Narrow both O and
            // the matching residual here, before the second norm and FFN.
            if (!residual(k,work(0),work(2*p.h),work(a+suffix),ptr(x,suffix),width,n,l.attn_residual))
                return kv60_fail(ctx,K2RT_BACKEND);
            ++done.residuals;
            if (!norm(k,work(z),work(a),work(0),ptr(norms,row),width,n,l.ffn_eps))
                return kv60_fail(ctx,K2RT_BACKEND);
            ++done.norms;
            bool ordinary=true;
#ifdef K2RT_STACK_GROUP66
            if (groups&(n==1?K2RT_STACK_GU_M1:K2RT_STACK_GU_PP)) {
                Span in=temp, out[2]{temp,temp};
                in.offset+=z;
                out[0].offset+=a;
                out[1].offset+=b;
                rc=k2rt66::group(ctx,k2rt66::Role::gu,tail+1,n,in,out,done.projections);
                if (rc && rc!=K2RT_UNSUPPORTED) return kv60_fail(ctx,rc);
                ordinary=rc!=K2RT_OK;
            }
#endif
            if (ordinary && ((rc=project(1,z,a,n)) || (rc=project(2,z,b,n))))
                return kv60_fail(ctx,rc);
            if (!activate(k,work(z),work(a),work(b),l.ffn_width,n)) return kv60_fail(ctx,K2RT_BACKEND);
            ++done.swiglu;
            if ((rc=project(3,z,a,n))) return kv60_fail(ctx,rc);
            if (!residual(k,ptr(y),work(b),work(a),work(0),width,n,l.ffn_residual))
                return kv60_fail(ctx,K2RT_BACKEND);
            ++done.residuals;
            done.output_rows=n;
            done.complete=1;
            return K2RT_OK;
        } catch (const std::bad_alloc &) { return kv60_fail(ctx,K2RT_NOMEM); }
          catch (...) { return kv60_fail(ctx,K2RT_BACKEND); }
    });
}

static int block_run(k2rt_dense_q4 *ctx,Cursor60 *cursor,const Request *request,Progress *progress) {
    return block_run_impl(ctx,cursor,request,progress,false);
}
} // namespace k2rt61

extern "C" __attribute__((visibility("default")))
k2rt_status k2rt_block_get_api(const k2rt_request *req,void *out,uint32_t *written) {
    if (written) *written=0;
    if (!req || !out || !written || req->reserved || req->minor_min>req->minor_max) return K2RT_INVALID;
    if (req->major!=1 || req->minor_min || req->table_capacity<sizeof(k2rt_block_api_v1)) return K2RT_VERSION;
    constexpr k2rt_block_api_v1 api{1,0,sizeof(api),0,k2rt61::block_plan,k2rt61::block_open,k2rt61::block_run};
    std::memcpy(out,&api,sizeof(api));
    *written=sizeof(api);
    return K2RT_OK;
}
