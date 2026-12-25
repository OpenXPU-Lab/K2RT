// SPDX-License-Identifier: Apache-2.0
    auto &ticket=ctx->ticket;
    const auto token=tokens?tokens->x:k2rt_dense_root_v1{};
    if(pp){
        if(!ticket.admits(*p,token) || !l->matches(0,2048,m,kunlun::InputType::f32,p->generation) ||
           l->chunks()!=1)return K2RT_OWNER;
        const auto chunk=l->chunk(0);
        if(chunk.first || chunk.rows!=int(m) || chunk.padded_rows!=int(m) || chunk.kp!=2048 ||
           chunk.components!=2 || chunk.values_bytes<4096ULL*m || chunk.scales_bytes<8ULL*m ||
           !ranges.add(chunk.values,chunk.values_bytes,chunk.values_bytes,64) ||
           !ranges.add(chunk.scales,chunk.scales_bytes,chunk.scales_bytes,64))return K2RT_INVALID;
        const auto before=ws.activation_statistics();
        // Commit. Same synchronous consumer as the original graph, never re-encode or retry.
        if(!kunlun::common_q4_matmul_shared(ws,0,y[0],*w[0],*l,p->generation))
            return failure(ctx,K2RT_BACKEND);
        const auto post=ws.activation_statistics();
        if(ws.statistics().calls!=calls+1 || post.prepare_calls!=before.prepare_calls ||
           post.prepared_matmuls!=before.prepared_matmuls+1 ||
           post.prepared_chunks!=before.prepared_chunks+1 || post.rejected_calls!=before.rejected_calls ||
           !l->matches(0,2048,m,kunlun::InputType::f32,p->generation))
            return failure(ctx,K2RT_BACKEND);
        --ticket.left;
        ++ctx->info.submissions;
        return K2RT_OK;
    }
