/* Included after native Q8_K conversion, expert grouping and the existing
 * publication barrier in ggml_compute_forward_mul_mat_id. Every worker
 * takes the same branch. The next graph barrier remains owned by GGML. */
if (getenv("K2RT_IQ_GRAPH") && !params->use_ref &&
        (type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M ||
         type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS)) {
    GGML_ASSERT(vec_dot_type == GGML_TYPE_Q8_K && src1->type == GGML_TYPE_F32 &&
                n_ids == 8 && n_as == 256 && ids->type == GGML_TYPE_I32 &&
                ids->ne[1] >= 1 && ids->ne[1] <= 256 && ids->ne[2] == 1 && ids->ne[3] == 1 &&
                (ne11 == 1 || ne11 == 8) && ne12 == ids->ne[1] && ne13 == 1 &&
                ne00 == ne10 && ne01 == ne0 && ne1 == 8 && ne2 == ne12 && ne3 == 1 &&
                ((ne00 == 2048 && ne01 == 512) || (ne00 == 512 && ne01 == 2048)) &&
                nb01 == ggml_row_size(type,ne00) && nb02 == nb01*ne01 && nth >= 1);
    const size_t packed = ggml_row_size(vec_dot_type,ne00);
    const bool single = ne12 == 1;
    const int64_t start = single ? 0 : (ne01*ith)/nth;
    const int64_t end = single ? ne01 : (ne01*(ith+1))/nth;
    const bool audit = getenv("K2RT_IQ_AUDIT") != NULL;
    int64_t routed = 0, grouped = 0;
    int active = 0;
    for (int a=0; a<(single ? n_ids : n_as); ++a) {
        int expert = a;
        if (single) {
            memcpy(&expert, (const char *)ids->data + a*ids->nb[0], sizeof(expert));
            GGML_ASSERT(expert >= 0 && expert < n_as && matrix_row_counts[expert] == 1);
        }
        const int64_t m = matrix_row_counts[expert];
        if (!m) continue;
        GGML_ASSERT(m > 0 && m <= ne12);
        ++active;
        routed += m;
        grouped += m - m%2;
        if (start==end || (single && a%nth!=ith)) continue;

        const void *inputs[256];
        float *outputs[256];
        for (int i=0; i<m; ++i) {
            const struct mmid_row_mapping ix = MMID_MATRIX_ROW(expert,i);
            GGML_ASSERT(ix.i1 >= 0 && ix.i1<n_ids && ix.i2>=0 && ix.i2<ne12);
            inputs[i] = (const char *)params->wdata + (ix.i2*ne11 + ix.i1%ne11)*packed;
            outputs[i] = (float *)((char *)dst->data + ix.i2*nb2 + ix.i1*nb1) + start;
        }
        const char *weights = (const char *)src0->data + expert*nb02 + start*nb01;
        GGML_ASSERT(k2rt_iq_group_v1(type,m,end-start,ne00,weights,(end-start)*nb01,
                                     inputs,packed,outputs,(end-start)*sizeof(float)) == 0);
        if (audit) {
            ggml_vec_dot_t original = type_traits_cpu[type].vec_dot;
            for (int i=0; i<m; ++i) {
                for (int64_t j=0; j<end-start; ++j) {
                    float ref;
                    original(ne00,&ref,0,weights+j*nb01,0,inputs[i],0,1);
                    GGML_ASSERT(memcmp(&ref,outputs[i]+j,sizeof(ref)) == 0);
                }
            }
        }
    }
    GGML_ASSERT(routed == n_ids*ne12);
    if (audit && ith == 0) {
        fprintf(stderr,"K2IQ name=%s type=%d tokens=%d words=%lld unique=%d shared=%d ids=",
                src0->name,(int)type,(int)ne12,(long long)(ne01*routed),active,(int)grouped);
        for (int64_t t=0; t<ne12; ++t) for (int s=0; s<n_ids; ++s) {
            int id;
            memcpy(&id,(const char *)ids->data + t*ids->nb[1] + s*ids->nb[0],sizeof(id));
            fprintf(stderr,"%s%d", t || s ? "," : "",id);
        }
        fputc('\n',stderr);
    }
    return;
}
