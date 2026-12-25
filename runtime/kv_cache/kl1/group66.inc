// SPDX-License-Identifier: Apache-2.0
// Internal to the generated Dense + KV unit. Called synchronously under
// controlled(), after root tokens / selection / cursor have been checked.
namespace k2rt66 {
using Ref=k2rt_dense_weight_ref_v1;
using Span=k2rt_dense_span_v1;

static bool bound(const k2rt_dense_q4 *ctx,const Span &s) {
    for (const auto &r:ctx->roots)
        if (r.published && !r.private_kv && r.range.id &&
            s.base==r.range.address+guard_bytes && s.bytes==r.logical) return true;
    return false;
}

static bool identical(const Ref &a,const Ref &b) {
    const auto &p=a.packed,&q=b.packed;
    return a.owned==b.owned && a.common==b.common && a.common_runtime==b.common_runtime &&
           a.generation==b.generation && p.base==q.base && p.bytes==q.bytes &&
           p.offset==q.offset && p.pd==q.pd && p.reserved==q.reserved;
}

namespace {
struct Areas {
    DeviceInterval spans[12]{};
    unsigned used=0;
    bool add(DeviceInterval v) {
        if (!v.begin || v.end<=v.begin || used==12) return false;
        for (unsigned i=0;i<used;++i) if (overlaps(v,spans[i])) return false;
        spans[used++]=v;
        return true;
    }
    bool add(const void *p,size_t bytes) {
        auto a=reinterpret_cast<uintptr_t>(p);
        return a%4==0 && bytes<=UINTPTR_MAX-a && add({a,a+bytes});
    }
};

static int screen(k2rt_dense_q4 *ctx,bool qkv,const Ref *refs,uint32_t rows,
                  const Span &x,const Span *ys,Resolved66 *out,Areas &areas) {
    const auto &s=ctx->kv60;
    const auto &c=s.cursor;
    int status=kv60_access(ctx,&c);
    if (status) return status;
    if (!refs || !ys || !rows || !c.pending || !ctx->workspace || !ctx->device_only ||
        !bound(ctx,x) || c.next_layer>s.config.layers) return K2RT_INVALID;
    if (!qkv && !c.next_layer) return K2RT_INVALID;
    const unsigned layer=c.next_layer-(qkv?0:1);
    if (layer>=s.roles.size() || (!qkv && layer>=s.blocks.size()) ||
        (rows!=c.pending && (qkv || rows!=1 || layer+1!=s.config.layers))) return K2RT_INVALID;
    if (ctx->group66.exposed) return K2RT_BUSY;
    if (!k2rt60::activation_policy() || rows>129 ||
        s.config.d*s.config.heads!=2048 || s.config.d*s.config.kv_heads!=256)
        return K2RT_UNSUPPORTED;
    const int f=qkv?0:int(s.blocks[layer].ffn_width);
    if (!qkv && f!=5632 && f!=6144) return K2RT_UNSUPPORTED;

    const unsigned count=qkv?3:2;
    uint64_t generations[3]{};
    for (unsigned i=0;i<count;++i) {
        if (!bound(ctx,ys[i])) return K2RT_INVALID;
        const auto &binding=qkv?s.roles[layer].weight[i]:
            (i?s.blocks[layer].up:s.blocks[layer].gate);
        // Never dereference a supplied Common pointer before matching it
        // to the exact resident binding for this layer and original role.
        Ref expected{};
        const int n=qkv?(i?256:2048):f;
        if ((status=k2rt60::resolve60(ctx,binding,2048,n,expected))) return status;
        if (!identical(expected,refs[i])) return K2RT_OWNER;
        if ((status=validate66(ctx,refs+i,rows,&x,ys+i,out[i]))) return status;
        const auto &p=out[i];
        const auto &w=*p.native;
        generations[i]=w.generation();
        if (!generations[i] || generations[i]!=binding.generation) return K2RT_OWNER;
        for (unsigned j=0;j<i;++j)
            if (generations[j]==generations[i]) return K2RT_INVALID;
        if ((!i && !areas.add(p.input)) || !areas.add(p.output) || !areas.add(p.weight))
            return K2RT_INVALID;
        if (w.v7_super96() || w.v7_wave102() || w.v7_wave60() || w.pp_w8_ready() ||
            w.pp_w4_ready() || !w.w8_scales_data() ||
            w.info().payload_bytes<size_t(2048/32)*18*n) return K2RT_UNSUPPORTED;
        if (!areas.add(w.w8_scales_data(),size_t(n)*4)) return K2RT_INVALID;
    }
    for (unsigned i=0;i<count;++i)
        if ((out[i].input.begin | out[i].output.begin)%64) return K2RT_UNSUPPORTED;
    return K2RT_OK;
}

} // namespace

static int group(k2rt_dense_q4 *ctx,Role role,const Ref *refs,uint32_t rows,
                 const Span &x,const Span *ys,uint32_t &progress) {
    if (!owns(ctx)) return K2RT_OWNER;
    const bool qkv=role==Role::qkv;
    if (!qkv && role!=Role::gu) return K2RT_INVALID;
    const unsigned count=qkv?3:2;
    auto &state=ctx->group66;
    if (state.busy) return K2RT_BUSY;
    if (state.first_error || ctx->info.failed) return K2RT_FAILED;
    auto &log=state.lane[qkv?0:1][rows==1?0:1];
    ++log.attempts;
    auto refuse=[&](int error) {
        if (error==K2RT_UNSUPPORTED) ++log.declined;
        else ++log.rejected;
        return error;
    };
    Resolved66 plan[3]{};
    Areas areas;
    if (state.serial==UINT64_MAX || progress>UINT32_MAX-count ||
        ctx->info.submissions>UINT64_MAX-count || log.submitted>UINT64_MAX-count)
        return refuse(K2RT_INVALID);
    try {
        const int rc=screen(ctx,qkv,refs,rows,x,ys,plan,areas);
        if (rc) return refuse(rc);
    } catch (const std::bad_alloc &) { return refuse(K2RT_NOMEM); }
      catch (...) { return refuse(K2RT_BACKEND); }

    // No decline after this point, including allocation failure at cold start.
    state.busy=true;
    struct Release { State &s; ~Release(){ s.busy=false; } } release{state};
    const uint64_t gen=++state.serial;
    ++log.started;
    uint32_t stage=1;
    auto failed=[&](int error) {
        ++log.failed;
        state.first_error=error;
        state.failed_stage=stage;
        return kv60_fail(ctx,error);
    };
    try {
        auto &ws=*ctx->workspace;
        const int m=int(rows);
        const bool one=m==1;
        const auto before=ws.activation_statistics();
        const auto base=kunlun::common_q4_counts56();
        const auto type=kunlun::InputType::f32;
        kunlun::CommonQ4ActivationLease lease;
        if (!kunlun::common_q4_prepare(ws,0,reinterpret_cast<const void *>(plan[0].input.begin),
                                       2048,m,type,gen,lease)) return failed(K2RT_BACKEND);
        ++log.prepared;
        auto valid=[&](unsigned completed) {
            const auto f=kunlun::common_q4_counts56();
            const auto a=ws.activation_statistics();
            return lease.matches(0,2048,m,type,gen) && lease.chunks()==1 &&
                f.m1-base.m1==unsigned(one) && f.pp-base.pp==unsigned(!one) &&
                f.ready-base.ready==1 && f.done-base.done==completed && f.handoffs==base.handoffs &&
                a.prepare_calls-before.prepare_calls==1 && a.rejected_calls==before.rejected_calls &&
                a.prepared_matmuls-before.prepared_matmuls==completed &&
                a.prepared_chunks-before.prepared_chunks==completed;
        };
        if (!valid(0)) return failed(K2RT_FAILED);
        const auto chunk=lease.chunk(0);
        if (chunk.first || chunk.rows!=m || chunk.padded_rows!=m || chunk.kp!=2048 ||
            chunk.components!=(one?1:2) || chunk.values_bytes<(one?2048u:4096u*rows) ||
            chunk.scales_bytes<(one?256u:8u*rows) ||
            !areas.add(chunk.values,chunk.values_bytes) || !areas.add(chunk.scales,chunk.scales_bytes))
            return failed(K2RT_FAILED);
        for (unsigned i=0;i<count;++i) {
            stage=2+i;
            if (!kunlun::common_q4_matmul_shared(ws,0,reinterpret_cast<void *>(plan[i].output.begin),
                                                 *plan[i].native,lease,gen))
                return failed(K2RT_BACKEND);
            ++log.submitted;
            ++progress;
            ++ctx->info.submissions;
            if (i+1==count) stage=5;
            if (!valid(i+1)) return failed(K2RT_FAILED);
        }
        ++log.committed;
        return K2RT_OK;
    } catch (const std::bad_alloc &) { return failed(K2RT_NOMEM); }
      catch (...) { return failed(K2RT_BACKEND); }
}
} // namespace k2rt66
