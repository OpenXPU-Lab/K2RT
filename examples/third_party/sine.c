/* Static import of the signed INT8 TFLite Micro sine example.
 * All three dot products use the K2RT integer matrix API. Host handles
 * shape packing, bias, Q31 two-step requantization, ReLU and saturation. */
#include "matmul_integer.h"
#include "requantize.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct layer {
    int k,n,m,shift,z;
    int8_t weights[256];
    int32_t bias[16];
};
#include "sine_data.h"

static int infer(int hal,int8_t input,int8_t values[33]) {
    const int8_t *x=&input;
    int offset=0;
    for (int s=0;s<3;s++) {
        const struct layer *l=&layers[s];
        int32_t products[16];
        uint32_t completed=0;
        int rc=k2rt_matmul_integer(hal,1,l->k,l->n,K2RT_I8,x,l->k,0,
                                   K2RT_I8,l->weights,l->k*l->n,0,products,
                                   l->n*sizeof(*products),&completed);
        if (rc || completed!=1) {
            fprintf(stderr,"failed input=%d layer=%d status=%d graphs=%u\n",input,s,rc,completed);
            return 3;
        }
        k2rt_q31_scale scale={l->m,(uint32_t)l->shift};
        if (k2rt_requantize_i8(1,l->n,products,l->n,l->bias,l->n,&scale,1,
                               l->z,s<2?l->z:-128,127,values+offset,l->n)) return 3;
        x=values+offset;
        offset+=l->n;
    }
    return 0;
}

int main(int argc,char **argv) {
    if (argc!=4 || (strcmp(argv[1],"hal") && strcmp(argv[1],"native"))) {
        fprintf(stderr,"usage: sine native|hal SIGNED_INPUT|all OUTPUT.bin\n");
        return 2;
    }
    long begin=-128,end=127;
    if (strcmp(argv[2],"all")) {
        char *p=NULL;
        begin=end=strtol(argv[2],&p,10);
        if (!*argv[2] || *p || begin< -128 || end>127) return 2;
    }
    int8_t output[256][33];
    for (long x=begin;x<=end;x++) {
        int rc=infer(!strcmp(argv[1],"hal"),(int8_t)x,output[x-begin]);
        if (rc) return rc;
    }
    FILE *f=fopen(argv[3],"wbx");
    if (!f) return 4;
    size_t n=(size_t)(end-begin+1);
    int failed=fwrite(output,33,n,f)!=n;
    if (fclose(f) || failed) return 4;
    printf("sine route=%s inputs=%zu matmul_integer=%zu cpu_requantize=%zu output_bytes=%zu\n",
           argv[1],n,n*3,n*3,n*33);
    return 0;
}
