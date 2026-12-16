#pragma once
#include "sd-helpers.h"
// Preserved W13 weight and MAC layout from the anchored Q6/Q4 provider.
static inline __device__ void weight_dma(_global_ptr_ const int8_t *w,int buf,int count,int blocks) {
    for(int h=0;h<2;++h){
        _global_ptr_ const int8_t *p=gptr_i8(w,(long long)h*blocks*512);
        dma_cfg(DMA_L2_0|DMA_INT8,DMA_GM|DMA_INT8|highptr(p),0.f);
        dma_i((int8_t *)(buf*16384+h*8192),lowptr(p),count*512);
    }
}
static inline __device__ void weight_ds(int buf,int count) {
    ds_shuffle_cfg_datatype(DS_INT8);ds_shuffle_cfg_blkx(32);ds_cfg_output_bank(NBANKS);
    for(int h=0;h<2;++h){
        v32i8 *w=&((v32i8 *)0)[buf*2048+h*1024];int8_t *p=(int8_t *)(buf*16384+h*8192);
        ds_shuffle_coa(count*16,&w[0][0],p,DS_L1W);
        ds_shuffle_coa(count*16,&w[0][1],p+NBANKS,DS_L1W);
    }
}
static inline __device__ void mac_group(int buf,int count,int batch,float a0,float a1) {
    v16f32 *e=&((v16f32 *)0)[buf*128];
    mm_cfg_stride(1);mm_cfg_basic_int8(32,1,count);
    for(int b=0;b<count;++b){
        v32i8 *w=&((v32i8 *)0)[buf*2048+b*16];
        mm_cfg_dequant_scale(a0);
        mm_int4(&e[b],&((v32i8 *)0)[b*128],w,MAC_INT8_D8W4);
        mm_int4(&e[count*2+b],&((v32i8 *)0)[b*128],&w[1024],MAC_INT8_D8W4);
        mm_cfg_dequant_scale(a1);
        mm_acc_int4(&e[b],&((v32i8 *)0)[b*128+64],w,MAC_INT8_D8W4);
        mm_acc_int4(&e[count*2+b],&((v32i8 *)0)[b*128+64],&w[1024],MAC_INT8_D8W4);
    }
}
