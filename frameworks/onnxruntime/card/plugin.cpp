#include <onnxruntime_c_api.h>
#include "owner.hpp"
#include <memory>

namespace {
struct Kernel {
    const OrtApi *api;
    int64_t m,k,n;
    logical_ort::Service owner;
    Kernel(const OrtApi *api,int64_t ordinal,int64_t m,int64_t k,int64_t n):
        api(api),m(m),k(k),n(n),owner(ordinal,m,n,k) {}
};

OrtStatus *shape(const OrtApi *a,const OrtValue *v,int64_t *dims) {
    OrtTensorTypeAndShapeInfo *t=nullptr;
    OrtStatus *s=a->GetTensorTypeAndShape(v,&t);
    if(s) return s;
    ONNXTensorElementDataType dtype{};
    size_t rank=0;
    s=a->GetDimensionsCount(t,&rank);
    if(!s) s=a->GetTensorElementType(t,&dtype);
    if(!s && (rank!=2 || dtype!=ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8))
        s=a->CreateStatus(ORT_INVALID_ARGUMENT,"signed INT8 matrix required");
    if(!s) s=a->GetDimensions(t,dims,rank);
    a->ReleaseTensorTypeAndShapeInfo(t);
    return s;
}
OrtStatus *create(const OrtCustomOp *,const OrtApi *a,const OrtKernelInfo *info,void **out) {
    int64_t ordinal=0,m=0,dims[2]{};
    OrtStatus *s=a->KernelInfoGetAttribute_int64(info,"ordinal",&ordinal);
    if(!s) s=a->KernelInfoGetAttribute_int64(info,"m",&m);
    int fixed=0;
    const OrtValue *weight=nullptr;
    if(!s) s=a->KernelInfoGetConstantInput_tensor(info,1,&fixed,&weight);
    if(s) return s;
    if(!fixed || !weight) return a->CreateStatus(ORT_INVALID_ARGUMENT,"constant B required");
    if((s=shape(a,weight,dims))) return s;
    auto k=dims[0],n=dims[1];
    constexpr int64_t limit=2LL*INT32_MAX;
    if(ordinal!=0 || m<=0 || n<=0 || k<=0 || k>4096 || m%32 || n%128 || k%128 ||
       m>limit/k || n>limit/k || m>limit/n)
        return a->CreateStatus(ORT_INVALID_ARGUMENT,"unsupported card or FC shape");
    const void *data=nullptr;
    if((s=a->GetTensorData(weight,&data))) return s;
    try {
        auto kernel=std::make_unique<Kernel>(a,ordinal,m,k,n);
        kernel->owner.initialize(static_cast<const int8_t*>(data));
        *out=kernel.release();
        return nullptr;
    } catch(const std::exception& e) {return a->CreateStatus(ORT_FAIL,e.what());}
    catch(...) {return a->CreateStatus(ORT_FAIL,"could not initialize FC");}
}

OrtStatus *compute(void *opaque,OrtKernelContext *context) {
    auto& kernel=*static_cast<Kernel*>(opaque);
    const auto *a=kernel.api;
    const OrtValue *input=nullptr;
    OrtStatus *s=a->KernelContext_GetInput(context,0,&input);
    int64_t dims[2]{};
    if(!s) s=shape(a,input,dims);
    if(s) return s;
    if(dims[0]!=kernel.m || dims[1]!=kernel.k)
        return a->CreateStatus(ORT_INVALID_ARGUMENT,"activation dimensions changed");
    const void *x=nullptr;
    void *y=nullptr;
    OrtValue *output=nullptr;
    dims[1]=kernel.n;
    s=a->GetTensorData(input,&x);
    if(!s) s=a->KernelContext_GetOutput(context,0,dims,2,&output);
    if(!s) s=a->GetTensorMutableData(output,&y);
    if(s) return s;
    try {
        kernel.owner.run(static_cast<const int8_t*>(x),static_cast<int32_t*>(y));
        return nullptr;
    } catch(const std::exception& e) {return a->CreateStatus(ORT_FAIL,e.what());}
    catch(...) {return a->CreateStatus(ORT_FAIL,"card FC failed");}
}

OrtCustomOp op=[] {
    OrtCustomOp v{};
    v.version=ORT_API_VERSION;
    v.GetName=[](const OrtCustomOp*){return "CardMatMulInteger";};
    v.GetExecutionProviderType=[](const OrtCustomOp*){return "CPUExecutionProvider";};
    v.GetInputTypeCount=[](const OrtCustomOp*){return size_t(2);};
    v.GetOutputTypeCount=[](const OrtCustomOp*){return size_t(1);};
    v.GetInputType=[](const OrtCustomOp*,size_t){return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;};
    v.GetOutputType=[](const OrtCustomOp*,size_t){return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;};
    v.GetInputCharacteristic=v.GetOutputCharacteristic=[](const OrtCustomOp*,size_t){return INPUT_OUTPUT_REQUIRED;};
    v.GetInputMemoryType=[](const OrtCustomOp*,size_t){return OrtMemTypeDefault;};
    v.GetVariadicInputMinArity=v.GetVariadicOutputMinArity=v.GetVariadicInputHomogeneity=
        v.GetVariadicOutputHomogeneity=v.GetStartVersion=v.GetEndVersion=[](const OrtCustomOp*){return 1;};
    v.CreateKernelV2=create;
    v.KernelComputeV2=compute;
    v.KernelDestroy=[](void *p){delete static_cast<Kernel*>(p);};
    return v;
}();
struct Registration {
    std::mutex lock;
    const OrtApi *api=nullptr;
    OrtCustomOpDomain *domain=nullptr;
    ~Registration(){if(domain) api->ReleaseCustomOpDomain(domain);}
};
}
extern "C" OrtStatus *ORT_API_CALL RegisterCustomOps(OrtSessionOptions *opts,const OrtApiBase *base) {
    static Registration reg;
    const auto *a=base->GetApi(ORT_API_VERSION);
    if(!a) return base->GetApi(1)->CreateStatus(ORT_FAIL,"incompatible ORT API");
    std::lock_guard<std::mutex> lock(reg.lock);
    if(!reg.domain) {
        reg.api=a;
        OrtStatus *s=a->CreateCustomOpDomain("org.openxpu.k2rt.card",&reg.domain);
        if(s) return s;
        if((s=a->CustomOpDomain_Add(reg.domain,&op))) {
            a->ReleaseCustomOpDomain(reg.domain);
            reg.domain=nullptr;
            return s;
        }
    }
    if(a!=reg.api) return a->CreateStatus(ORT_FAIL,"ORT API instance changed");
    return a->AddCustomOpDomain(opts,reg.domain);
}
