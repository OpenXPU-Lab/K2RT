/* Included after ggml_compute_forward but before the graph's node barrier.
 * All workers rendezvous before the reporting worker reads the product/sum.
 * Only worker zero reads or mutates iq2_observe. */
{
    const int iq2_route_node=!strcmp(node->name,"ffn_moe_weighted-0") && node->ne[2]==1;
    const int iq2_sum_node=!strcmp(node->name,"ffn_moe_out-0") && node->ne[0]==2048 && node->ne[1]==1;
    if (iq2_route_node || iq2_sum_node) {
        ggml_barrier(state->threadpool);
        if (state->ith==0 && iq2_observe) {
            GGML_ASSERT(!n_fused && iq2_observe==(iq2_route_node?1:2));
            GGML_ASSERT(node->type==GGML_TYPE_F32 && ggml_is_contiguous(node));
            const struct ggml_tensor *iq2_data=iq2_route_node ? node->src[1] : node;
            const size_t iq2_n=iq2_route_node ? 8 : 2048;
            GGML_ASSERT(iq2_data && iq2_data->type==GGML_TYPE_F32 && ggml_is_contiguous(iq2_data) &&
                        ggml_nelements(iq2_data)==(int64_t)iq2_n);
            FILE *iq2_f=fopen(iq2_route_node?"route.bin":"sum.bin","wbx");
            GGML_ASSERT(iq2_f && fwrite(iq2_data->data,4,iq2_n,iq2_f)==iq2_n && !fclose(iq2_f));
            if (iq2_route_node) {
                GGML_ASSERT(node->op==GGML_OP_MUL && ggml_nelements(node)==16384);
                iq2_f=fopen("weighted.bin","wbx");
                GGML_ASSERT(iq2_f && fwrite(node->data,4,16384,iq2_f)==16384 && !fclose(iq2_f));
            }
            iq2_observe=iq2_route_node ? 2 : 0;
        }
    }
}
