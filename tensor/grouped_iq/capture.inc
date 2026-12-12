/* Single-session graph test. Cold cap=4 has three M=1 calls to this layer.
 * The fourth is hot decode 0. Keep the original CPU code on all untargeted
 * calls and during capture-only preflight. No publication before validation. */
if (!params->use_ref && !strcmp(src0->name,"blk.0.ffn_down_exps.weight") && ids->ne[1]==1) {
    static int iq2_call;
    if (ith==0) ++iq2_call;
    ggml_barrier(params->threadpool);
    GGML_ASSERT(iq2_call>=1 && iq2_call<=6);
    if (iq2_call==4) {
        GGML_ASSERT(type==GGML_TYPE_IQ2_XXS && src1->type==GGML_TYPE_F32 &&
            vec_dot_type==GGML_TYPE_Q8_K && ggml_row_size(vec_dot_type,ne00)==584 &&
            n_as==256 && n_ids==8 && ids->type==GGML_TYPE_I32 && ids->nb[0]==4 &&
            ids->ne[2]==1 && ids->ne[3]==1 && ne00==512 && ne01==2048 && ne10==512 &&
            ne11==8 && ne12==1 && ne13==1 && ne0==2048 && ne1==8 && ne2==1 && ne3==1 &&
            nb01==132 && nb02==270336 && src1->nb[0]==4 && src1->nb[1]==2048 &&
            dst->type==GGML_TYPE_F32 && dst->nb[0]==4 && nb1==8192 &&
            params->wsize>=8*584 && nth>0);
        if (ith==0) {
            const int expected[8]={124,94,223,248,86,83,157,131};
            uint32_t req[1808]={64};
            float gold[16384];
            FILE *f=fopen("grid.bin","rb");
            GGML_ASSERT(f && fread(req+16,1,2048,f)==2048 && fgetc(f)==EOF && !ferror(f) && !fclose(f));
            f=fopen("arena.bin","wbx");
            GGML_ASSERT(f);
            ggml_vec_dot_t original=type_traits_cpu[type].vec_dot;
            GGML_ASSERT(original);
            for (int slot=0;slot<8;++slot) {
                int id;
                memcpy(&id,(char *)ids->data+4*slot,4);
                GGML_ASSERT(id==expected[slot] && matrix_row_counts[id]==1);
                const struct mmid_row_mapping ix=MMID_MATRIX_ROW(id,0);
                GGML_ASSERT(ix.i1==slot && ix.i2==0);
                int rank=0;
                for (int j=0;j<8;++j) rank+=expected[j]<id;
                req[1+slot]=rank;
                const char *w=(const char *)src0->data+id*nb02;
                const char *q=(const char *)params->wdata+slot*584;
                memcpy(req+528+slot*160,q,584);
                GGML_ASSERT(!fseek(f,rank*270336,SEEK_SET) && fwrite(w,1,270336,f)==270336);
                for (int i=0;i<2048;++i)
                    original(512,gold+2048*slot+i,0,w+i*132,0,q,0,1);
            }
            GGML_ASSERT(!fclose(f));
#define IQ2_SAVE(path,data,n) do { \
    f=fopen(path,"wbx"); \
    GGML_ASSERT(f && fwrite((data),1,(n),f)==(n) && !fclose(f)); \
} while(0)
            IQ2_SAVE("request.bin",req,sizeof(req));
            IQ2_SAVE("result.bin",gold,sizeof(gold));
            IQ2_SAVE("activation.f32",src1->data,16384);
#undef IQ2_SAVE
            f=fopen("hook.json","wx");
            GGML_ASSERT(f);
            const int made=fprintf(f,"{\"pid\":%ld,\"threads\":%d,\"call\":4,\"tokens\":1,"
                "\"ids\":[124,94,223,248,86,83,157,131],\"type\":16,\"k\":512,\"n\":2048,"
                "\"q_bytes\":[292,584,4672],\"weight_stride\":[%zu,%zu],"
                "\"dst_stride\":[%zu,%zu,%zu,%zu],\"src_stride\":[%zu,%zu,%zu,%zu]}\n",
                (long)getpid(),nth,nb01,nb02,dst->nb[0],dst->nb[1],dst->nb[2],dst->nb[3],
                src1->nb[0],src1->nb[1],src1->nb[2],src1->nb[3]);
            GGML_ASSERT(made>0 && !fclose(f));
#ifdef IQ2_ATTACH
            IQ2_ATTACH(gold,dst->data);
#endif
        }
        ggml_barrier(params->threadpool);
#ifdef IQ2_ATTACH
        return;
#endif
    }
}
