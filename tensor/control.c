/* Test-only CPU model of Q1/Q2. Never link this file into device runners. */
#include "matmul_integer.h"
#include "kl1.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
static unsigned calls,fail_at;
int32_t k2rt_kl1_run_one(int hal,const int8_t *x,const int8_t *w1,const uint8_t *shifts,
                          const int8_t *w2,int32_t *y) {
    assert(hal==0 || hal==1);
    if (++calls==fail_at) return -88;
    int tmp[64];
    for (unsigned i=0;i<64;i++) {
        int sum=0;
        assert(shifts[i]==4);
        for(unsigned j=0;j<64;j++) sum+=w1[i*64+j]*x[j];
        assert(sum%16==0 && sum/16==x[i]);
        tmp[i]=sum/16;
    }
    for (unsigned i=0;i<32;i++) {
        y[i]=0;
        for(unsigned j=0;j<64;j++) y[i]+=w2[i*64+j]*tmp[j];
    }
    return 0;
}
#ifndef K2RT_TEST_ONNX
int main(void) {
    enum {M=3,K=64,N=67};
    int8_t x[M*K],w[K*N];
    int32_t y[M*N];
    uint32_t completed;
    for(unsigned i=0;i<sizeof(x);i++) x[i]=(int)(i*31%256)-128;
    for(unsigned i=0;i<sizeof(w);i++) w[i]=(int)(i*47%256)-128;
    x[1]=127;
#define RUN(az,typ,k,wx) k2rt_matmul_integer(1,M,k,N,typ,x,sizeof(x),az,K2RT_I8,w,wx,0,y,sizeof(y),&completed)
    assert(RUN(1,K2RT_I8,K,sizeof(w))==K2RT_UNSUPPORTED);
    assert(RUN(0,10,K,sizeof(w))==K2RT_UNSUPPORTED);
    assert(RUN(0,K2RT_I8,K,sizeof(w)-1)==K2RT_INVALID);
    assert(RUN(0,K2RT_I8,K-1,sizeof(w))==K2RT_INVALID);
    assert(calls==0 && !completed);
    assert(!RUN(0,K2RT_I8,K,sizeof(w)) && calls==9 && completed==9);
    for(int i=0;i<M;i++) for(int j=0;j<N;j++) {
        int64_t sum=0;
        for(int k=K-1;k>=0;k--) sum+=(int64_t)x[i*K+k]*w[k*N+j];
        assert(y[i*N+j]==sum);
    }
    fail_at=calls+2;
    assert(RUN(0,K2RT_I8,K,sizeof(w))==-88 && completed==1 && calls==11);
    puts("host-only matrix contract: int8 extrema, 3x64 @ 64x67, invalid byte/type/range, fail-stop PASS");
}
#endif
