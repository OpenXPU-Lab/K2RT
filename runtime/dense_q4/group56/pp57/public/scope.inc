// SPDX-License-Identifier: Apache-2.0
extern "C" k2rt_status k2rt_dense_pp57_scope(k2rt_dense_q4* ctx,uint32_t start){
    if(!owns(ctx))return K2RT_OWNER;
    return controlled([&]()->int{
        if(start>1 || bool(start)==ctx->ticket.active)return K2RT_INVALID;
        if(start){const int status=live(ctx);if(status)return status;}
        ctx->ticket={};ctx->ticket.active=start;
        return K2RT_OK;
    },ctx);
}
