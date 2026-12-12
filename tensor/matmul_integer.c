#include "matmul_integer.h"
#include "kl1.h"
#include <string.h>

static int scalar(uint32_t type,int32_t z) {
    return type==K2RT_I8 ? z>=-128 && z<=127 : type==K2RT_U8 && z>=0 && z<=255;
}
static int centered(const void *data,uint32_t type,uint64_t i,int32_t z) {
    int value=type==K2RT_I8 ? ((const int8_t*)data)[i] : ((const uint8_t*)data)[i];
    return value-z;
}
static int fits(const void *data,uint32_t type,uint64_t bytes,int32_t z) {
    if (!scalar(type,z)) return 0;
    for (uint64_t i=0;i<bytes;i++) {
        int v=centered(data,type,i,z);
        if (v < -128 || v > 127) return 0;
    }
    return 1;
}
int32_t k2rt_matmul_integer(int32_t hal,uint32_t m,uint32_t k,uint32_t n,
    uint32_t at,const void *a,uint64_t an,int32_t az,
    uint32_t bt,const void *b,uint64_t bn,int32_t bz,
    int32_t *y,uint64_t yn,uint32_t *completed) {
    if (!completed) return K2RT_INVALID;
    *completed=0;
    uint64_t words=(uint64_t)m*n;
    if ((hal!=0 && hal!=1) || !a || !b || !y || !m || !k || !n ||
        an!=(uint64_t)m*k || bn!=(uint64_t)k*n || words>SIZE_MAX/4 ||
        yn!=words*4 || (uint64_t)m*((n+31ULL)/32)>UINT32_MAX) return K2RT_INVALID;
    if (k>64 || !fits(a,at,an,az) || !fits(b,bt,bn,bz)) return K2RT_UNSUPPORTED;

    // Q1 computes round(16*X/16) exactly for the full signed byte domain.
    // Q2 evaluates X @ B in int32. No host product or partial-sum reduction.
    int8_t identity[4096]={0};
    uint8_t shifts[64];
    memset(shifts,4,sizeof(shifts));
    for (unsigned i=0;i<64;i++) identity[65*i]=16;
    for (uint64_t row=0;row<m;row++) {
        int8_t x[64]={0};
        for (uint64_t i=0;i<k;i++) x[i]=(int8_t)centered(a,at,row*k+i,az);
        for (uint64_t col=0;col<n;col+=32) {
            uint64_t count=n-col<32 ? n-col : 32;
            int8_t w[2048]={0};
            for (uint64_t j=0;j<count;j++)
                for (uint64_t i=0;i<k;i++)
                    w[64*j+i]=(int8_t)centered(b,bt,i*n+col+j,bz);
            int32_t result[32];
            int32_t rc=k2rt_kl1_run_one(hal,x,identity,shifts,w,result);
            if (rc) return rc;
            memcpy(y+row*n+col,result,count*sizeof(*result));
            ++*completed;
        }
    }
    return K2RT_OK;
}
