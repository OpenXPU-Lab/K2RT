// SPDX-License-Identifier: Apache-2.0
// Included after the KV implementation in the same Dense translation unit.
#include "rope60.hpp"
namespace k2rt60 {
using Binding=k2rt_gqa_weight_v1;
using Progress=k2rt_gqa_progress_v1;

// One activation scale per row. In particular, "none" and "down" would
// make a future token participate in findmax over a whole Q/K/V batch.
static bool activation_policy() {
    if (!model_policy()) return false;
    for (const char *key:{"KUNLUN_W8_PP","KUNLUN_W8_PT","KUNLUN_W8_QUANT_SDNN",
                          "KUNLUN_V7_GEMV","KUNLUN_FLASH_KV"})
        if (std::getenv(key) && !flash59_env(key,"1")) return false;
    // The requested scratch size controls FC split points and the combine
    // implementation. Actual allocation still needs a separate witness.
    if (std::getenv("KUNLUN_W8_SCRATCH_MB") && !flash59_env("KUNLUN_W8_SCRATCH_MB","8"))
        return false;
    if (std::getenv("KUNLUN_W8_SCRATCH_HBM") && !flash59_env("KUNLUN_W8_SCRATCH_HBM","0"))
        return false;
    const char *mode=std::getenv("KUNLUN_W8_PERROW");
    return !mode || !std::strcmp(mode,"all");
}

// Capture once immediately after a successful Dense.load on this owner.
// Do not refresh these snapshots to work around stale bindings.
static int bind_loaded(k2rt_dense_q4 *ctx,const k2rt_dense_weight *w,
                                        Binding *out) noexcept {
    return controlled([&]() -> int {
        if (!out) return K2RT_INVALID;
        if (!flash59_registered(ctx) || !owns(ctx) || !resident(ctx,w)) return K2RT_OWNER;
        const int rc=live(ctx);
        if (rc) return rc;
        const auto gen=w->native->generation();
        if (!gen || !w->native->statistics().uploads) return K2RT_FAILED;
        *out={{},w,gen};
        return K2RT_OK;
    });
}

// Internal only. Retain the Model lease through the entire session. The
// caller must certify exact layer roles and the plain no-bias graph.
static int resolve60(k2rt_dense_q4 *ctx,const Binding &b,int k,int n,
                     k2rt_dense_weight_ref_v1 &ref) {
    if (bool(b.owned)==bool(b.token.id) || !b.generation) return K2RT_INVALID;
    const kunlun::CommonQ4Weight *w=nullptr;
    uint64_t packed=0;
    if (b.owned) {
        if (!resident(ctx,b.owned)) return K2RT_OWNER;
        ref.owned=b.owned;
        w=b.owned->native.get();
        packed=b.owned->packed;
        if (w->data()!=address(b.owned->span)) return K2RT_OWNER;
    } else {
        void *obj=nullptr;
        int rc=model_borrow(&b.token,&kunlun::runtime_mutex(),&obj);
        if (rc) return rc;
        const auto &mw=*models().live.at(b.token.id);
        if (mw.state.flags || !(mw.state.route & K2RT_MODEL_Q4_V7)) return K2RT_UNSUPPORTED;
        w=static_cast<const kunlun::CommonQ4Weight*>(obj);
        packed=mw.state.packed_capacity;
        if (w->data()!=reinterpret_cast<void*>(mw.packed.begin)) return K2RT_OWNER;
        ref.common=w;
        ref.generation=b.generation;
        ref.common_runtime=&kunlun::runtime_mutex();
        ref.packed={mw.packed.begin,packed,0,0,0};
        DeviceInterval check{};
        if (interval(ref.packed,packed,guard_bytes,check)) return K2RT_INVALID;
        for (const auto &root:ctx->roots)
            if (overlaps(check,{root.range.address,root.range.address+root.range.bytes}))
                return K2RT_INVALID;
        for (const auto &own:ctx->weights)
            if (overlaps(check,{own->span.address,own->span.address+own->span.bytes}))
                return K2RT_INVALID;
    }
    if (b.generation!=w->generation() || !w->statistics().uploads) return K2RT_OWNER;
    const auto a=w->info();
    if (a.k!=k || a.n!=n || a.device!=0 || a.abi_version!=1 || a.quant_type!=2 ||
        a.layout!=1 || a.scale_order!=1 || !a.payload_bytes || a.payload_bytes>packed ||
        !w->v7_ready() || w->pp_w8_neox() || w->v7_wave60() ||
        // The Down layout is fixed at weight upload. The ordinary V7
        // route uses a different scale rule even for the same GGUF bytes.
        w->v7_wave102()!=(k==5632 || k==6144) ||
        !kunlun::common_q4_supported(k,n)) return K2RT_UNSUPPORTED;
    // The placement is fixed by the Common weight constructor. A later
    // environment change cannot convert a cached weight back to online.
    // Compare payload, not the outer storage capacity or lease size.
    if (a.payload_bytes!=kunlun::common_q4_size(k,n,nullptr))
        return K2RT_UNSUPPORTED;
    return K2RT_OK;
}

static int resolve_layer(k2rt_dense_q4 *ctx, const k2rt_kv_config_v1 &cfg,
                         const k2rt_gqa_layer_v1 &layer, k2rt_dense_weight_ref_v1 (&refs)[3]) {
    if (layer.reserved) return K2RT_INVALID;
    if (!supported(cfg,layer.rope)) return K2RT_UNSUPPORTED;
    for (int i=0;i<3;++i) {
        const int rc=resolve60(ctx,layer.weight[i],cfg.d*cfg.heads,
                               cfg.d*(i?cfg.kv_heads:cfg.heads),refs[i]);
        if (rc) return rc;
        for (int j=0;j<i;++j)
            if (layer.weight[j].generation==layer.weight[i].generation) return K2RT_INVALID;
    }
    return K2RT_OK;
}

static int open_projected(k2rt_dense_q4 *ctx, const k2rt_kv_config_v1 *cfg,
                          const k2rt_gqa_layer_v1 *layers, uint32_t count, Cursor60 *out) {
    return controlled([&]() -> int {
        Plan60 plan{};
        int rc=kv60_plan(cfg,&plan);
        if (rc) return rc;
        if (!out || !kv60_same(*out,{}) || !layers || count!=cfg->layers || !cfg->model_epoch)
            return K2RT_INVALID;
        if ((rc=flash59_identity(ctx,cfg->common_runtime))) return rc;
        if (!cfg->generation || cfg->generation!=ctx->flash59_generation) return K2RT_OWNER;
        if (ctx->kv60.cursor.session || ctx->kv60.internal) return K2RT_BUSY;
        if (ctx->info.failed) return K2RT_FAILED;
        if (!kv60_policy() || !activation_policy() || !root_capable(ctx)) return K2RT_UNSUPPORTED;
        if (plan.reserved_bytes>ctx->config.arena_bytes) return K2RT_NOMEM;
        std::vector<k2rt_gqa_layer_v1> snapshot(layers,layers+count);
        for (const auto &layer:snapshot) {
            k2rt_dense_weight_ref_v1 refs[3]{};
            if ((rc=resolve_layer(ctx,*cfg,layer,refs))) return rc;
        }
        rc=kv60_open(ctx,cfg,out);
        if (!rc) ctx->kv60.roles.swap(snapshot);
        return rc;
    });
}

static int execute_project(k2rt_dense_q4 *ctx, Cursor60 *cursor,
                         const k2rt_gqa_request_v1 *request, k2rt_flash_result_v1 *result,
                         Progress *progress,bool block,bool check_only,
                         [[maybe_unused]] uint32_t groups=0) {
    if (!progress) return K2RT_INVALID;
    *progress={};
    if (!cursor || !request || !result) return K2RT_INVALID;
    auto &cur=*cursor;
    const auto &p=*request;
    auto &out=*result;
    auto &log=*progress;
    return controlled([&]() -> int {
        int rc=kv60_access(ctx,&cur);
        if (rc) return rc;
        auto &s=ctx->kv60;
        const auto &cfg=s.config;
        const auto &t=p.step;
        if (block!=!s.blocks.empty() || s.roles.empty() ||
            t.layer!=s.cursor.next_layer || t.layer>=s.roles.size())
            return K2RT_INVALID;
        const auto &layer=s.roles[t.layer];
        if (!activation_policy() || !ctx->workspace || !ctx->device_only) return K2RT_UNSUPPORTED;
        RopePair rp{};
        if (!rope_plan(cfg,t,layer.rope,rp)) return K2RT_UNSUPPORTED;
        k2rt_flash_desc_v1 desc{};
        Flash59Range dst[5]{};
        if ((rc=kv60_inputs(ctx,t,desc,dst))) return rc;
        k2rt_dense_span_v1 x{};
        if ((rc=root_view_impl(ctx,&p.x,p.offset,t.q.span_bytes,&x))) return rc;
        DeviceInterval xi{};
        if ((rc=interval(x,t.q.span_bytes,32,xi))) return rc;
        if ((xi.begin^(xi.end-1))>>32) return K2RT_INVALID;
        for (unsigned i : {0u,1u,2u,4u})
            if (flash59_overlap(xi.begin,t.q.span_bytes,dst[i].ptr,dst[i].span)) return K2RT_INVALID;
        k2rt_dense_weight_ref_v1 refs[3]{};
        if ((rc=resolve_layer(ctx,cfg,layer,refs))) return rc;
        k2rt_dense_span_v1 idx{};
        {
            KVScope60 scope(s);
            Flash59Prepared check{};
            if ((rc=flash59_prepare(ctx,&desc,check))) return rc;
            if ((rc=root_view_impl(ctx,&s.root,s.plan.index_offset,4ull*cfg.capacity,&idx))) return rc;
        }
        if (check_only) return K2RT_OK;
        // Never hold the private resolution scope across Dense or kv60_layer.
        try {
            log.started=1;
            if (!ctx->flash59_kernel) ctx->flash59_kernel=std::make_unique<kunlun::Kernel>();
            k2rt_dense_span_v1 y[3]{};
            for (int i=0;i<3;++i) {
                const auto &a=dst[i];
                y[i]={a.base,a.bytes,a.ptr-a.base,0,0};
            }
            bool ordinary=true;
#ifdef K2RT_STACK_GROUP66
            if (groups&(t.rows==1?K2RT_STACK_QKV_M1:K2RT_STACK_QKV_PP)) {
                rc=k2rt66::group(ctx,k2rt66::Role::qkv,refs,t.rows,x,y,log.dense);
                if (rc && rc!=K2RT_UNSUPPORTED) return kv60_fail(ctx,rc);
                ordinary=rc!=K2RT_OK;
            }
#endif
            if (ordinary) for (int i=0;i<3;++i) {
                if ((rc=run_device_impl(ctx,&refs[i],t.rows,&x,&y[i]))) return kv60_fail(ctx,rc);
                ++log.dense;
            }
            if (!rotate_pair(*ctx->flash59_kernel,rp,idx.base+idx.offset,
                             dst[0].ptr,dst[1].ptr,log.rope)) return kv60_fail(ctx,K2RT_BACKEND);
            if ((rc=kv60_execute(ctx,&cur,&t,&out,true))) return kv60_fail(ctx,rc);
            log.layer=1;
            return K2RT_OK;
        } catch (const std::bad_alloc &) { return kv60_fail(ctx,K2RT_NOMEM); }
          catch (...) { return kv60_fail(ctx,K2RT_BACKEND); }
    });
}
static int project_layer(k2rt_dense_q4 *ctx, Cursor60 *cursor,
                         const k2rt_gqa_request_v1 *request, k2rt_flash_result_v1 *result,
                         Progress *progress) {
    return execute_project(ctx,cursor,request,result,progress,false,false);
}
} // namespace k2rt60

extern "C" __attribute__((visibility("default")))
k2rt_status k2rt_gqa_get_api(const k2rt_request *req, void *out, uint32_t *written) {
    if (written) *written=0;
    if (!req || !out || !written || req->reserved || req->minor_min>req->minor_max) return K2RT_INVALID;
    if (req->major!=1 || req->minor_min || req->table_capacity<sizeof(k2rt_gqa_api_v1)) return K2RT_VERSION;
    constexpr k2rt_gqa_api_v1 table{
        1,0,sizeof(table),0,k2rt60::bind_loaded,k2rt60::open_projected,k2rt60::project_layer
    };
    std::memcpy(out,&table,sizeof(table));
    *written=sizeof(table);
    return K2RT_OK;
}
