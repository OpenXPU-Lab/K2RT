/* Verify graph hook and thread handoff against real blocks, without a model or device. */
#define _GNU_SOURCE
#include <assert.h>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <pthread.h>
#include "iq_grouped.h"
#define GGML_ASSERT(x) assert(x)
enum {GGML_TYPE_I32=26,GGML_TYPE_F32=0,GGML_TYPE_Q8_K=15,GGML_TYPE_IQ2_XXS=16};
struct tensor {void *data; int type; const char *name; size_t nb[4]; int ne[4]; int op; struct tensor *src[2];};
struct params {void *wdata;size_t wsize;bool use_ref;pthread_barrier_t *threadpool;};
struct mmid_row_mapping {int i1,i2;};
typedef void (*ggml_vec_dot_t)(int,float*,size_t,const void*,size_t,const void*,size_t,int);
static void dot(int n,float*y,size_t sy,const void*w,size_t sw,const void*x,size_t sx,int m){
    assert(n==512 && !sy && !sw && !sx && m==1);
    assert(!k2rt_iq_group_v1(16,1,1,512,w,132,&x,584,&y,4));
}
static const struct { ggml_vec_dot_t vec_dot; } type_traits_cpu[17]={[16]={dot}};
static size_t ggml_row_size(int t,int n){assert(t==15 && n==512);return 584;}
static void read_exact(const char *path,void *dst,size_t n){
    FILE *f=fopen(path,"rb");
    assert(f && fread(dst,1,n,f)==n && fgetc(f)==EOF && !ferror(f) && !fclose(f));
}
static pthread_barrier_t sync_point;
#define ggml_barrier(b) (void)pthread_barrier_wait(b)
#define MMID_MATRIX_ROW(id,i) mapping[id][i]
static struct mmid_row_mapping mapping[256][1];
static int matrix_row_counts[256],order[8]={124,94,223,248,86,83,157,131};
static unsigned char weights[256*270336],q[4672];
static float target[16384],x[4096];
static void call(int ith){
    int nth=4,n_as=256,n_ids=8,ne00=512,ne01=2048,ne10=512,ne11=8,ne12=1,ne13=1,ne0=2048,ne1=8,ne2=1,ne3=1;
    int type=16,vec_dot_type=15;
    size_t nb01=132,nb02=270336,nb1=8192;
    struct tensor w={.data=weights,.name="blk.0.ffn_down_exps.weight"};
    struct tensor in={.data=x,.nb={4,2048,16384,16384}};
    struct tensor out={.data=target,.nb={4,8192,65536,65536}};
    struct tensor id={.data=order,.type=26,.nb={4,32,32,32},.ne={8,1,1,1}};
    struct tensor *src0=&w,*src1=&in,*dst=&out,*ids=&id;
    struct params p={q,sizeof(q),false,&sync_point},*params=&p;
    ggml_barrier(params->threadpool);
    #include "capture.inc"
}

/* Synthetic downstream topology and dyadic scores exercise the observer.
 * They are never represented as the router values of the real graph. */
#define GGML_OP_MUL 2
#define ggml_tensor tensor
static int ggml_nelements(const struct tensor *t){return t->ne[0]*t->ne[1]*t->ne[2]*t->ne[3];}
static bool ggml_is_contiguous(const struct tensor *t){return !!t;}
struct obs_state {int ith;pthread_barrier_t *threadpool;};
static void observe(struct tensor *node){
    struct obs_state worker={0,&sync_point},*state=&worker;
    const int n_fused=0;
    #undef ggml_barrier
    #define ggml_barrier(t) ((void)(t))
    #include "observe.inc"
}
static void downstream(void){
    float scores[8]={0.25f,0.125f,0.125f,0.125f,0.125f,0.125f,0.0625f,0.0625f};
    float products[16384],sums[2048];
    for(int i=0;i<8;++i)for(int j=0;j<2048;++j) {
        float f=products[2048*i+j]=scores[i]*target[2048*i+j];
        sums[j]=i?sums[j]+f:f;
    }
    struct tensor weights={.data=scores,.ne={1,8,1,1}};
    struct tensor mul={.name="ffn_moe_weighted-0",.data=products,.op=GGML_OP_MUL,.src={NULL,&weights},.ne={2048,8,1,1}};
    struct tensor sum={.name="ffn_moe_out-0",.data=sums,.ne={2048,1,1,1}};
    assert(iq2_observe==1);
    observe(&mul);observe(&sum);
    assert(!iq2_observe);
}
static void *thread(void *p){
    for(int i=0;i<6;++i)call((int)(uintptr_t)p);
    return NULL;
}
int main(void){
    unsigned req[1808];
    unsigned char arena[2162688];
    read_exact("/replay/full-request.bin",req,sizeof(req));
    read_exact("/replay/full-arena.bin",arena,sizeof(arena));
    if(getenv("TEST_IQ") && !strcmp(getenv("TEST_IQ"),"bad_weight")) arena[10]^=1;
    for(int i=0;i<8;++i){
        memcpy(q+584*i,req+528+i*160,584);
        memcpy(weights+270336*order[i],arena+270336*req[i+1],270336);
        matrix_row_counts[order[i]]=1; mapping[order[i]][0].i1=i;
    }
    if(getenv("TEST_IQ") && !strcmp(getenv("TEST_IQ"),"bad_scale")) q[0]^=1;
    pthread_t threads[4];
    assert(!pthread_barrier_init(&sync_point,NULL,4));
    for(int i=0;i<4;++i)assert(!pthread_create(&threads[i],NULL,thread,(void*)(uintptr_t)i));
    for(int i=0;i<4;++i)assert(!pthread_join(threads[i],NULL));
    float gold[16384];
    read_exact("/replay/full-result.bin",gold,sizeof(gold));
#ifdef IQ2_ATTACH
    assert(!memcmp(gold,target,sizeof(target)));
    downstream();
#else
    for(int i=0;i<16384;++i)assert(target[i]==0);
#endif
    puts("PASS hot M1 #4, 4 concurrent GGML workers");
}
