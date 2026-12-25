#include "onnxruntime_c_api.h"
#include <stdint.h>
#include <pthread.h>
#include "kl1.h"
#include <stdlib.h>
#include <stdio.h>


typedef struct { const OrtApi *api; int hal; } QKernel;
static const OrtApi *reg_api;
static OrtCustomOpDomain *reg_domain;
static const char *name(const OrtCustomOp *op) { (void)op; return "QuantProjection"; }
static const char *provider(const OrtCustomOp *op) { (void)op; return "CPUExecutionProvider"; }
static size_t four(const OrtCustomOp *op) {(void)op;return 4;}
static size_t one(const OrtCustomOp *op) {(void)op;return 1;}
static ONNXTensorElementDataType in_type(const OrtCustomOp *op,size_t i) {
    (void)op; return i==2?ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
}
static ONNXTensorElementDataType out_type(const OrtCustomOp *op,size_t i) {
    (void)op;(void)i;return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
}
static OrtCustomOpInputOutputCharacteristic required(const OrtCustomOp *op,size_t i) {
    (void)op;(void)i;return INPUT_OUTPUT_REQUIRED;
}
static OrtMemType memory(const OrtCustomOp *op,size_t i) {(void)op;(void)i;return OrtMemTypeDefault;}
static int first_version(const OrtCustomOp *op) {(void)op;return 1;}
static int one_variadic(const OrtCustomOp *op){(void)op;return 1;}
static OrtStatus *create(const OrtCustomOp *op,const OrtApi *a,const OrtKernelInfo *info,void **out) {
    (void)op;
    int64_t route;
    OrtStatus *s=a->KernelInfoGetAttribute_int64(info,"hal",&route);
    if(s)return s;
    if(route!=0 && route!=1)return a->CreateStatus(ORT_INVALID_ARGUMENT,"unknown route");
    QKernel *k=malloc(sizeof(*k));
    if(!k)return a->CreateStatus(ORT_FAIL,"allocation failed");
    k->api=a;k->hal=(int)route;*out=k;return NULL;
}
static OrtStatus *get_input(const OrtApi *a,OrtKernelContext *ctx,size_t i,const void **out) {
    const int64_t shapes[4][2]={{1,64},{64,64},{64,0},{32,64}};
    const size_t rank_expected=i==2?1:2;
    const OrtValue *v=NULL;
    OrtStatus *s=a->KernelContext_GetInput(ctx,i,&v);
    if(s)return s;
    OrtTensorTypeAndShapeInfo *info=NULL;
    s=a->GetTensorTypeAndShape(v,&info);
    if(s)return s;
    size_t rank=0;int64_t dims[2]={0,0};
    s=a->GetDimensionsCount(info,&rank);
    if(!s && rank!=rank_expected)s=a->CreateStatus(ORT_INVALID_ARGUMENT,"unexpected input rank");
    if(!s)s=a->GetDimensions(info,dims,rank);
    if(!s && (dims[0]!=shapes[i][0] || (rank==2 && dims[1]!=shapes[i][1])))
        s=a->CreateStatus(ORT_INVALID_ARGUMENT,"unexpected input dimensions");
    a->ReleaseTensorTypeAndShapeInfo(info);
    if(s)return s;
    return a->GetTensorData(v,out);
}
static OrtStatus *compute(void *opaque,OrtKernelContext *ctx) {
    QKernel *k=opaque;const OrtApi *a=k->api;
    const void *input[4]={0};
    for(size_t i=0;i<4;i++){OrtStatus *s=get_input(a,ctx,i,&input[i]);if(s)return s;}
    const uint8_t *shifts=input[2];
    for(size_t i=0;i<64;i++)if(shifts[i]<4 || shifts[i]>12)
        return a->CreateStatus(ORT_INVALID_ARGUMENT,"invalid shift");
    const int64_t shape[2]={1,32};OrtValue *v=NULL;void *y=NULL;
    OrtStatus *s=a->KernelContext_GetOutput(ctx,0,shape,2,&v);
    if(s)return s;
    s=a->GetTensorMutableData(v,&y);if(s)return s;
    int rc=k2rt_kl1_run_one(k->hal,input[0],input[1],shifts,input[3],y);
    if(rc){char msg[80];snprintf(msg,sizeof(msg),"k2rt_kl1_run_one returned %d",rc);return a->CreateStatus(ORT_FAIL,msg);}
    return NULL;
}
static OrtCustomOp op={
    .version=ORT_API_VERSION,.GetName=name,.GetExecutionProviderType=provider,
    .GetInputType=in_type,.GetInputTypeCount=four,.GetOutputType=out_type,.GetOutputTypeCount=one,
    .KernelDestroy=free,.GetInputCharacteristic=required,.GetOutputCharacteristic=required,
    .GetInputMemoryType=memory,.GetVariadicInputMinArity=one_variadic,.GetVariadicOutputMinArity=one_variadic,
    .GetVariadicInputHomogeneity=one_variadic,.GetVariadicOutputHomogeneity=one_variadic,
    .CreateKernelV2=create,.KernelComputeV2=compute,.GetStartVersion=first_version,.GetEndVersion=first_version
};
// ORT borrows a domain until the last session is released. Register the
// immutable domain once per loaded library; every session can then share it.
static pthread_mutex_t domain_lock = PTHREAD_MUTEX_INITIALIZER;
OrtStatus *ORT_API_CALL RegisterCustomOps(OrtSessionOptions *opts,const OrtApiBase *base) {
    const OrtApi *api=base->GetApi(ORT_API_VERSION);
    if (!api) return base->GetApi(1)->CreateStatus(ORT_FAIL,"incompatible ORT API");
    pthread_mutex_lock(&domain_lock);
    OrtStatus *error=NULL;
    if (!reg_domain) {
        error=api->CreateCustomOpDomain("org.openxpu.k2rt",&reg_domain);
        if (!error) error=api->CustomOpDomain_Add(reg_domain,&op);
        if (error && reg_domain) {api->ReleaseCustomOpDomain(reg_domain);reg_domain=NULL;}
        if (!error) reg_api=api;
    }
    if (!error && reg_api!=api) error=api->CreateStatus(ORT_FAIL,"ORT API instance changed");
    if (!error) error=api->AddCustomOpDomain(opts,reg_domain);
    pthread_mutex_unlock(&domain_lock);
    return error;
}
__attribute__((destructor)) static void release_registered_domain(void) {
    if (reg_domain) reg_api->ReleaseCustomOpDomain(reg_domain);
}
