// SPDX-License-Identifier: Apache-2.0
// Included only in the capture arm, inside the existing busy guard and try.
// The ordinary first projection synchronizes before handing off. No second
// call to prepare, first matmul or retry is permitted after acceptance.
auto &captured=state.captured69[qkv?0:1][one?0:1];
const auto base_calls=ws.statistics().calls;
const auto before_submitted=ctx->info.submissions;
const auto before_progress=progress;
const auto mask=state.capture69;
const auto serial=state.serial;
const auto cursor=ctx->kv60.cursor;
uint64_t bound_gen[3]{};
for (unsigned j=0;j<count;++j) bound_gen[j]=plan[j].native->generation();
auto live69=[&]() {
    const auto &now=ctx->kv60.cursor;
    if (!owns(ctx) || !state.busy || state.first_error || ctx->info.failed ||
        state.exposed || state.serial!=serial || state.capture69!=mask ||
        ctx->workspace.get()!=&ws || cursor.generation!=now.generation ||
        cursor.session!=now.session || cursor.revision!=now.revision ||
        cursor.pending!=now.pending || cursor.next_layer!=now.next_layer ||
        cursor.committed!=now.committed || kv60_access(ctx,&cursor)!=K2RT_OK) return false;
    for (unsigned j=0;j<count;++j) {
        const auto layer=now.next_layer-(qkv?0u:1u);
        const auto &b=qkv ? ctx->kv60.roles[layer].weight[j] :
            (j ? ctx->kv60.blocks[layer].up : ctx->kv60.blocks[layer].gate);
        Ref current{};
        if (b.generation!=bound_gen[j] ||
            k2rt60::resolve60(ctx,b,2048,plan[j].native->info().n,current)!=K2RT_OK ||
            !identical(current,refs[j]) || plan[j].native->generation()!=bound_gen[j])
            return false;
    }
    return true;
};
auto account=[&]() {
    ++log.submitted;
    ++progress;
    ++ctx->info.submissions;
};
auto counts=[&](unsigned completed,bool retired) {
    const auto f=kunlun::common_q4_counts56();
    const auto a=ws.activation_statistics();
    return f.m1-base.m1==unsigned(one) && f.pp-base.pp==unsigned(!one) &&
        f.ready==base.ready && f.done-base.done==completed &&
        f.handoffs-base.handoffs==1 && ws.statistics().calls-base_calls==completed &&
        a.prepare_calls==before.prepare_calls && a.rejected_calls==before.rejected_calls &&
        a.invalidations-before.invalidations==unsigned(retired) &&
        a.prepared_matmuls-before.prepared_matmuls==completed-1u &&
        a.prepared_chunks-before.prepared_chunks==completed-1u &&
        progress-before_progress==completed && ctx->info.submissions-before_submitted==completed;
};
stage=2;
if (!live69()) return failed(K2RT_OWNER);
if (!kunlun::common_q4_first56(ws,0,reinterpret_cast<void *>(plan[0].output.begin),
        *plan[0].native,reinterpret_cast<const void *>(plan[0].input.begin),m,gen,lease))
    return failed(K2RT_BACKEND);
account(); // successful first API call, not a claim of group completion
const auto ch=lease.chunk(0);
const size_t qb=one?2304u:size_t(4096)*rows;
const size_t sb=one?512u:((size_t(8)*rows+64u+255u)&~size_t(255));
if (ch.values_bytes!=qb || ch.scales_bytes!=sb ||
    !areas.add(ch.values,qb) || !areas.add(ch.scales,sb)) return failed(K2RT_FAILED);
auto valid69=[&](unsigned completed) {
    if (!live69() || !counts(completed,false) ||
        !lease.matches(0,2048,m,type,gen) || lease.chunks()!=1) return false;
    const auto chunk=lease.chunk(0);
    const auto last=ws.quantization();
    return !chunk.first && chunk.rows==m && chunk.padded_rows==m &&
        chunk.kp==2048 && chunk.components==(one?1:2) &&
        chunk.values==ch.values && chunk.scales==ch.scales &&
        chunk.values_bytes==qb && chunk.scales_bytes==sb &&
        last.rows==m && last.kp==2048 && last.components==chunk.components &&
        last.values==ch.values && last.scales==ch.scales;
};
if (!valid69(1)) return failed(K2RT_FAILED);
++captured;
++log.prepared; // a validated lease, not an explicit preparation call
for (unsigned i=1;i<count;++i) {
    stage=2+i;
    if (!kunlun::common_q4_matmul_shared(ws,0,reinterpret_cast<void *>(plan[i].output.begin),
                                         *plan[i].native,lease,gen))
        return failed(K2RT_BACKEND);
    account();
    if (i+1==count) stage=5;
    if (!valid69(i+1)) return failed(K2RT_FAILED);
}
lease.reset();
if (lease.chunks() || lease.matches(0,2048,m,type,gen) || !counts(count,true) || !live69())
    return failed(K2RT_FAILED);
++log.committed;
return K2RT_OK;
