// SPDX-License-Identifier: Apache-2.0
// Part of the same translation unit as Dense 1.2, Flash 1.0 and the model
// table. No queue, external allocation, worker or second kernel registry.
namespace {
using Session60 = k2rt_dense_q4::KV;
using Cursor60 = k2rt_kv_cursor_v1;
using Config60 = k2rt_kv_config_v1;
using Plan60 = k2rt_kv_plan_v1;
using View60 = k2rt_flash_view_v1;

int kv60_plan(const Config60 *c, Plan60 *out) {
    if (!c || !out || c->bytes != sizeof(*c) || c->reserved || !c->layers ||
        !std::isfinite(c->scale) || c->scale <= 0.f) return K2RT_INVALID;
    if ((c->write_dtype != K2RT_FLASH_F32 && c->write_dtype != K2RT_FLASH_F16) ||
        !k2rt_flash_row58_shape_v1(c->d,c->heads,c->kv_heads,c->max_rows,c->capacity))
        return K2RT_UNSUPPORTED;
    Plan60 p{};
    p.row_bytes = 2ull*c->d*c->kv_heads;
    p.plane_bytes = p.row_bytes*c->capacity;
    p.layer_bytes = 2*p.plane_bytes;
    p.index_offset = p.layer_bytes*c->layers;
    p.mask_offset = p.index_offset + 4ull*c->capacity;
    p.root_bytes = p.mask_offset + 8ull*c->capacity*c->max_rows;
    const int result = root_plan(p.root_bytes,&p.reserved_bytes);
    if (!result) *out = p;
    return result;
}

bool kv60_policy() {
    return policy() && flash59_policy() && flash59_env("K2RT_KL1_TG58","0");
}

bool kv60_same(const Cursor60 &a, const Cursor60 &b) {
    return a.generation == b.generation && a.session == b.session && a.revision == b.revision &&
           a.committed == b.committed && a.pending == b.pending &&
           a.next_layer == b.next_layer && !a.reserved && !b.reserved;
}

int kv60_access(k2rt_dense_q4 *ctx, const Cursor60 *c, bool cleanup = false) {
    if (!c || !c->session) return K2RT_INVALID;
    if (!flash59_registered(ctx) || !owns(ctx)) return K2RT_OWNER;
    auto &s = ctx->kv60;
    if (s.internal) return K2RT_BUSY;
    if (c->generation != ctx->flash59_generation || !kv60_same(*c,s.cursor)) return K2RT_OWNER;
    const int status = flash59_identity(ctx,s.config.common_runtime);
    if (status || cleanup) return status;
    if (ctx->info.failed || s.stats.first_error || c->revision == UINT64_MAX) return K2RT_FAILED;
    return kv60_policy() ? K2RT_OK : K2RT_UNSUPPORTED;
}

// Only old functions reached from here may resolve the private root token.
// No user callback is admitted in this scope.
struct KVScope60 {
    Session60 &s;
    explicit KVScope60(Session60 &session) : s(session) { s.internal = true; }
    ~KVScope60() { s.internal = false; }
};

int kv60_fail(k2rt_dense_q4 *ctx, int status) {
    auto &first = ctx->kv60.stats.first_error;
    if (!first) first = status;
    return failure(ctx,status);
}

void kv60_advance(Session60 &s, Cursor60 *out) {
    ++s.cursor.revision;
    *out = s.cursor;
}

int kv60_initialize(k2rt_dense_q4 *ctx, const std::vector<uint32_t> &tail,
                    const std::vector<uint8_t> &zeros) {
    auto &s = ctx->kv60;
    KVScope60 scope(s);
    k2rt_dense_span_v1 span{};
    int status = root_view_impl(ctx,&s.root,0,s.plan.root_bytes,&span);
    if (status) return status;
    if (span.base % 32 || ((span.base ^ (span.base+s.plan.root_bytes-1)) >> 32)) return K2RT_INVALID;
    // Even completely masked slots can reach a physical DMA. Initialize the
    // entire storage once. A rewind never shifts any retained key or value.
    while (s.stats.cold_bytes < s.plan.index_offset) {
        const uint64_t count = std::min<uint64_t>(zeros.size(),s.plan.index_offset-s.stats.cold_bytes);
        status = transfer(ctx,reinterpret_cast<void*>(span.base+s.stats.cold_bytes),
                          zeros.data(),count,kunlun::host_to_device);
        if (status) return status;
        s.stats.cold_bytes += count;
    }
    status = transfer(ctx,reinterpret_cast<void*>(span.base+s.plan.index_offset),
                      tail.data(),tail.size()*sizeof(uint32_t),kunlun::host_to_device);
    if (!status) s.stats.cold_bytes += tail.size()*sizeof(uint32_t);
    return status;
}

int kv60_open_private(k2rt_dense_q4 *ctx, const Config60 *cfg, Cursor60 *out,
                      const std::vector<uint32_t> *extra) {
    return controlled([&]() -> int {
        Plan60 plan{};
        const int planned = kv60_plan(cfg,&plan);
        if (planned) return planned;
        if (!out || !kv60_same(*out,{}) || !cfg->model_epoch) return K2RT_INVALID;
        const int identity = flash59_identity(ctx,cfg->common_runtime);
        if (identity) return identity;
        if (!cfg->generation || cfg->generation != ctx->flash59_generation) return K2RT_OWNER;
        if (ctx->info.failed || ctx->kv60_serial == UINT64_MAX) return K2RT_FAILED;
        if (!root_capable(ctx) || !kv60_policy()) return K2RT_UNSUPPORTED;
        auto &s = ctx->kv60;
        if (s.cursor.session || s.root.id || s.internal) return K2RT_BUSY;
        const uint32_t cap = cfg->capacity;
        // Row r starts with cap+r zeros. Starting a view at cap-1-pos
        // admits exactly columns 0..pos+r. An F32 mask keeps every such
        // offset 4-byte aligned and is shared by all layers and all appends.
        std::vector<uint32_t> tail((plan.root_bytes-plan.index_offset)/4,0xff800000u);
        for (uint32_t i=0;i<cap;++i) tail[i] = i;
        for (uint32_t r=0;r<cfg->max_rows;++r)
            std::fill_n(tail.data()+cap+2*cap*r,cap+r,0u);
        if (extra) {
            const uint64_t base=4096ull*cfg->layers;
            if (extra->size()>(1ull<<28) ||
                (extra->size()!=base && extra->size()!=base+2048)) return K2RT_INVALID;
            plan.root_bytes+=4ull*extra->size();
            int rc=root_plan(plan.root_bytes,&plan.reserved_bytes);
            if (rc) return rc;
            tail.insert(tail.end(),extra->begin(),extra->end());
        }
        std::vector<uint8_t> zeros(std::min<uint64_t>(plan.index_offset,1u<<20),0);
        // Retiring is deferred in the existing arena. Let it fence only on
        // pressure, including reopen at exactly one session's capacity.
        const int acquired = root_acquire_impl(ctx,plan.root_bytes,K2RT_DENSE_ROOT_PRESSURE_FENCE,&s.root);
        if (acquired) return acquired;
        s.config = *cfg;
        s.plan = plan;
        s.cursor = {cfg->generation,++ctx->kv60_serial,1,0,0,0,0};
        *out = s.cursor;  // Keep the close token even on a partially failed upload.
        auto it = find_root(ctx,s.root);
        if (it == ctx->roots.end()) return kv60_fail(ctx,K2RT_FAILED);
        it->private_kv = true;
        try {
            // On a failed upload or wait the queue may still refer to these
            // buffers. Keep them owned until close proves completion.
            s.init_table.swap(tail);
            s.init_zeros.swap(zeros);
            const int init = kv60_initialize(ctx,s.init_table,s.init_zeros);
            if (!init) {
                s.init_table.swap(tail);
                s.init_zeros.swap(zeros);
            }
            return init ? kv60_fail(ctx,init) : K2RT_OK;
        } catch (const std::bad_alloc &) {
            return kv60_fail(ctx,K2RT_NOMEM);
        } catch (...) {
            return kv60_fail(ctx,K2RT_BACKEND);
        }
    });
}

int kv60_open(k2rt_dense_q4 *ctx,const Config60 *cfg,Cursor60 *out) {
    return kv60_open_private(ctx,cfg,out,nullptr);
}

enum class KVAction60 { Begin, Commit, Cancel, Truncate };

int kv60_transition(k2rt_dense_q4 *ctx, Cursor60 *cursor, KVAction60 action,
                    uint32_t pos=0, uint32_t rows=0, bool stack=false) {
    return controlled([&]() -> int {
        const int status = kv60_access(ctx,cursor);
        if (status) return status;
        auto &s = ctx->kv60;
        auto &c = s.cursor;
        auto &stats = s.stats;
        if (action!=KVAction60::Truncate && stack!=(s.output_eps>0)) return K2RT_INVALID;
        switch (action) {
        case KVAction60::Begin:
            if (c.pending) return K2RT_BUSY;
            if (!rows || rows>s.config.max_rows || pos!=c.committed || rows>s.config.capacity-pos)
                return K2RT_INVALID;
            c.pending=rows;
            break;
        case KVAction60::Commit:
            if (!c.pending || c.next_layer!=s.config.layers) return K2RT_INVALID;
            c.committed+=c.pending;
            stats.appended_rows+=c.pending;
            ++stats.committed_batches;
            c.pending=c.next_layer=0;
            break;
        case KVAction60::Cancel:
            if (!c.pending) return K2RT_INVALID;
            ++stats.discarded_batches;
            c.pending=c.next_layer=0;
            break;
        case KVAction60::Truncate:
            if (c.pending || pos>=c.committed) return K2RT_INVALID;
            stats.discarded_rows+=c.committed-pos;
            ++stats.truncations;
            c.committed=pos;
            break;
        }
        kv60_advance(s,cursor);
        return K2RT_OK;
    });
}

View60 kv60_view(const Session60 &s, uint64_t offset, uint32_t tokens, bool mask) {
    View60 v{};
    const auto &c=s.config;
    const uint32_t width=mask ? 4 : 2;
    v.ne[0]=mask ? tokens : c.d;
    v.ne[1]=mask ? s.cursor.pending : tokens;
    v.ne[2]=mask ? 1 : c.kv_heads;
    v.ne[3]=1;
    v.nb[0]=width;
    v.nb[1]=mask ? 8*c.capacity : uint32_t(s.plan.row_bytes);
    v.nb[2]=mask ? v.nb[1]*v.ne[1] : 2*c.d;
    v.offset=offset;
    v.span_bytes=width;
    for (unsigned i=0;i<3;++i) v.span_bytes+=uint64_t(v.ne[i]-1)*v.nb[i];
    v.nb[3]=uint32_t(v.span_bytes);
    v.dtype=mask ? K2RT_FLASH_F32 : K2RT_FLASH_F16;
    v.storage=K2RT_FLASH_MANAGED;
    v.root=s.root;
    return v;
}

// Caller views are resolved before enabling internal access. In particular,
// a guessed token for a private KV allocation is rejected just like a stale
// Dense token. Every extent is independently checked before the first write.
int kv60_inputs(k2rt_dense_q4 *ctx, const k2rt_kv_step_v1 &x, k2rt_flash_desc_v1 &d,
                Flash59Range (&source)[5]) {
    const auto &s = ctx->kv60;
    const auto &cfg = s.config;
    const auto &c = s.cursor;
    if (x.bytes!=sizeof(x) || !c.pending || x.position!=c.committed || x.rows!=c.pending ||
        x.layer!=c.next_layer || x.layer>=cfg.layers || x.model_epoch!=cfg.model_epoch)
        return K2RT_INVALID;
    d.bytes=sizeof(d);
    d.contract=K2RT_FLASH_ROW58;
    d.generation=c.generation;
    d.common_runtime=cfg.common_runtime;
    d.scale=cfg.scale;
    d.views[0]=x.q;
    d.views[1]=x.k_new;
    d.views[2]=x.v_new;
    d.views[4]=x.y;
    for (unsigned i : {0u,1u,2u,4u}) {
        const auto &v=d.views[i];
        if (v.storage!=K2RT_FLASH_MANAGED || v.ne[0]!=cfg.d || v.ne[3]!=1) return K2RT_INVALID;
        if (i==K2RT_FLASH_Y) {
            if (v.ne[1]!=cfg.heads || v.ne[2]!=c.pending || v.dtype!=K2RT_FLASH_F32) return K2RT_INVALID;
        } else if (i==K2RT_FLASH_Q) {
            if (v.ne[1]!=c.pending || v.ne[2]!=cfg.heads) return K2RT_INVALID;
        } else {
            const uint32_t width=cfg.write_dtype==K2RT_FLASH_F32 ? 4 : 2;
            if (v.ne[1]!=c.pending || v.ne[2]!=cfg.kv_heads || v.dtype!=cfg.write_dtype ||
                v.nb[0]!=width || v.nb[1]!=width*cfg.d*cfg.kv_heads || v.nb[2]!=width*cfg.d)
                return K2RT_INVALID;
        }
        kunlun::Tensor4Layout layout{};
        int status=flash59_layout(v,layout);
        if (!status) status=flash59_range(ctx,d,i,source[i]);
        if (status) return status;
        for (unsigned j=0;j<i;++j) {
            if (j!=K2RT_FLASH_MASK && flash59_overlap(source[j].ptr,source[j].span,source[i].ptr,source[i].span))
                return K2RT_INVALID;
        }
    }
    const uint32_t tokens=(c.committed+c.pending+255)/256*256;
    const uint64_t offset=c.next_layer*s.plan.layer_bytes;
    d.views[1]=kv60_view(s,offset,tokens,false);
    d.views[2]=kv60_view(s,offset+s.plan.plane_bytes,tokens,false);
    d.views[3]=kv60_view(s,s.plan.mask_offset+4ull*(cfg.capacity-1-c.committed),tokens,true);
    return K2RT_OK;
}

int kv60_execute(k2rt_dense_q4 *ctx, Cursor60 *cursor, const k2rt_kv_step_v1 *step,
                 k2rt_flash_result_v1 *out, bool projected) {
    return controlled([&]() -> int {
        if (!step || !out) return K2RT_INVALID;
        int status=kv60_access(ctx,cursor);
        if (status) return status;
        if (projected != !ctx->kv60.roles.empty()) return K2RT_INVALID;
        k2rt_flash_desc_v1 d{};
        Flash59Range source[5]{};
        status=kv60_inputs(ctx,*step,d,source);
        if (status) return status;
        auto &s=ctx->kv60;
        KVScope60 scope(s);
        Flash59Prepared p;
        status=flash59_prepare(ctx,&d,p);
        if (status) return status;
        k2rt_dense_span_v1 index{};
        status=root_view_impl(ctx,&s.root,s.plan.index_offset,4ull*s.config.capacity,&index);
        if (status) return status;
        try {
            if (!ctx->flash59_kernel) ctx->flash59_kernel=std::make_unique<kunlun::Kernel>();
            for (unsigned i : {1u,2u}) {
                if (!k2rt60::writer(*ctx->flash59_kernel,reinterpret_cast<void*>(p.ranges[i].ptr),
                                    reinterpret_cast<const void*>(source[i].ptr),
                                    reinterpret_cast<const void*>(index.base+index.offset),
                                    s.config.capacity,s.cursor.committed,s.cursor.pending,
                                    s.config.d*s.config.kv_heads,step->k_new.nb[0]))
                    return kv60_fail(ctx,K2RT_BACKEND);
                if (i==1) ++s.stats.k_writes; else ++s.stats.v_writes;
                s.stats.written_bytes+=s.plan.row_bytes*s.cursor.pending;
            }
            k2rt_flash_result_v1 result{};
            status=flash59_run(ctx,&d,&result);
            if (status) return kv60_fail(ctx,status);
            ++s.cursor.next_layer;
            ++s.stats.completed_layers;
            kv60_advance(s,cursor);
            *out=result;
            return K2RT_OK;
        } catch (const std::bad_alloc &) {
            return kv60_fail(ctx,K2RT_NOMEM);
        } catch (...) {
            return kv60_fail(ctx,K2RT_BACKEND);
        }
    });
}

int kv60_layer(k2rt_dense_q4 *ctx, Cursor60 *cursor, const k2rt_kv_step_v1 *step,
               k2rt_flash_result_v1 *out) {
    return kv60_execute(ctx,cursor,step,out,false);
}

int kv60_stats(k2rt_dense_q4 *ctx, const Cursor60 *cursor, k2rt_kv_stats_v1 *out) {
    return controlled([&]() -> int {
        if (!out) return K2RT_INVALID;
        const int status=kv60_access(ctx,cursor,true);
        if (!status) *out=ctx->kv60.stats;
        return status;
    });
}

int kv60_close(k2rt_dense_q4 *ctx, Cursor60 *cursor) {
    return controlled([&]() -> int {
        int status=kv60_access(ctx,cursor,true);
        if (status) return status;
        auto &s=ctx->kv60;
        {
            KVScope60 scope(s);
            status=root_fence_impl(ctx);
            if (status) return kv60_fail(ctx,status);
            status=root_retire_impl(ctx,&s.root);
            if (s.root.id) return kv60_fail(ctx,status ? status : K2RT_FAILED);
        }
        s=Session60{};
        *cursor={};
        return status;
    });
}
} // namespace

extern "C" __attribute__((visibility("default")))
k2rt_status k2rt_kv_get_api(const k2rt_request *req, void *out, uint32_t *written) {
    if (written) *written=0;
    if (!req || !out || !written || req->reserved || req->minor_min>req->minor_max) return K2RT_INVALID;
    if (req->major!=1 || req->minor_min!=0 || req->table_capacity<sizeof(k2rt_kv_api_v1)) return K2RT_VERSION;
    constexpr k2rt_kv_api_v1 table{
        1,0,sizeof(table),0,kv60_plan,kv60_open,
        [](k2rt_dense_q4 *ctx, Cursor60 *c, uint32_t pos, uint32_t m) {
            return kv60_transition(ctx,c,KVAction60::Begin,pos,m);
        },
        kv60_layer,
        [](k2rt_dense_q4 *ctx, Cursor60 *c) { return kv60_transition(ctx,c,KVAction60::Commit); },
        [](k2rt_dense_q4 *ctx, Cursor60 *c) { return kv60_transition(ctx,c,KVAction60::Cancel); },
        [](k2rt_dense_q4 *ctx, Cursor60 *c, uint32_t keep) {
            return kv60_transition(ctx,c,KVAction60::Truncate,keep);
        },
        kv60_stats,kv60_close
    };
    std::memcpy(out,&table,sizeof(table));
    *written=sizeof(table);
    return K2RT_OK;
}
