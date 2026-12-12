/* Offline schedule harness. It intentionally does not emulate a CPU graph or
 * verify native vec_dot. A second test uses real IQ kernels and weights. */
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <stdbool.h>
#include "iq_grouped.h"

#define GGML_ASSERT(x) do { if (!(x)) abort(); } while(0)
enum { GGML_TYPE_F32=0, GGML_TYPE_I32=26, GGML_TYPE_Q8_K=15,
       GGML_TYPE_IQ1_S=19, GGML_TYPE_IQ2_XXS=16, GGML_TYPE_IQ1_M=29, GGML_TYPE_IQ2_XS=17 };
struct mmid_row_mapping {int i1,i2;};
struct tensor { int type; char *data; size_t nb[2]; int ne[4]; char *name; };
struct params {bool use_ref; char *wdata;};
typedef void (*ggml_vec_dot_t)(int,float *,int,const void *,int,const void *,int,int);
static struct {ggml_vec_dot_t vec_dot;} type_traits_cpu[31];
static unsigned size(unsigned t) {
    return t==15 ? 292 : t==19 ? 50 : t==29 ? 56 : t==16 ? 66 : 74;
}
static size_t ggml_row_size(int type,int k) {return k/256*size(type);}
static unsigned k_global,n_global,m_global,weight_stride;
static char *W,*X,*Y;
static int expected[13][8];

int k2rt_iq_group_v1(unsigned type, unsigned m, unsigned n, unsigned k, const void *w, uint64_t wb,
                     const void *const *x,uint64_t xb,float *const *out,uint64_t yb) {
    size_t row=((const char *)w-W)/weight_stride;
    unsigned e=row/n_global,start=row%n_global;
    GGML_ASSERT(k==k_global && wb==n*ggml_row_size(type,k) && xb==ggml_row_size(15,k) && yb==4*n);
    for (unsigned i=0;i<m;++i) {
        size_t slot=((char *)out[i]-Y)/(4*n_global);
        GGML_ASSERT(slot<m_global*8 && expected[slot/8][slot%8]==(int)e);
        GGML_ASSERT((const char *)x[i]==X+xb*(k==2048 ? slot/8 : slot));
        for (unsigned j=0;j<n;++j) {
            GGML_ASSERT(out[i]+j==(float *)Y+slot*n_global+start+j && out[i][j]==0);
            out[i][j]=1;
        }
    }
    return 0;
}

static void simulate(int type,int m,int k,int nth,int ith) {
    int n_as=256,n_ids=8,vec_dot_type=15;
    int ne00=k,ne01=1048576/k,ne10=k,ne11=k==2048?1:8,ne12=m,ne13=1;
    int ne0=ne01,ne1=8,ne2=m,ne3=1;
    size_t nb01=weight_stride,nb02=nb01*ne01,nb1=4*ne0,nb2=nb1*8;
    struct tensor weights={.data=W,.name="offline"},input={.type=0},output={.data=Y};
    struct tensor mappings={.type=26,.data=(char *)expected,.nb={4,32},.ne={8,m,1,1}};
    struct tensor *src0=&weights,*src1=&input,*ids=&mappings,*dst=&output;
    struct params state={.wdata=X},*params=&state;
    int matrix_row_counts[256]={0};
    struct mmid_row_mapping groups[256][13];
    #define MMID_MATRIX_ROW(e,i) groups[e][i]
    for (int t=0;t<m;++t) for (int i=0;i<8;++i) {
        int e=expected[t][i];
        groups[e][matrix_row_counts[e]++]=(struct mmid_row_mapping){i,t};
    }
    #include "route.inc"
    abort();
}

int main(void) {
    setenv("K2RT_IQ_GRAPH","1",1);
    unsetenv("K2RT_IQ_AUDIT");
    const int types[]={19,29,16,17};
    int tests=0;
    for (int ti=0;ti<4;++ti) for (int k=512;k<=2048;k*=4) {
        k_global=k;
        n_global=1048576/k;
        weight_stride=ggml_row_size(types[ti],k);
        W=malloc((size_t)256*n_global*weight_stride);
        X=malloc(13*8*ggml_row_size(15,k));
        Y=malloc(13*8*n_global*4);
        GGML_ASSERT(W && X && Y);
        for (unsigned m=1;m<=13;m+=3) for (int nth=1;nth<=5;++nth) {
            m_global=m;
            memset(Y,0,m*8*n_global*4);
            for (unsigned t=0;t<m;++t) for (int i=0;i<8;++i) expected[t][i]=(i+t*3)%13+64;
            for (int ith=0;ith<nth;++ith) simulate(types[ti],m,k,nth,ith);
            for (unsigned i=0;i<m*8*n_global;++i) GGML_ASSERT(((float *)Y)[i]==1);
            ++tests;
        }
        free(W);free(X);free(Y);
    }
    printf("PASS %d schedules (offline worker/slot coverage only)\n",tests);
    return 0;
}
