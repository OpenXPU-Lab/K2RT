#pragma once
// Included after the common PrivateUse1 queue. Only this queue owns the ABI.
namespace fp32 {
using T=at::Tensor;
using R=Queue::Resident;
void check_result(R &r,int rc,const char *stage,uint32_t opcode=0){
  if(!rc)return;
  k2rt_tensor_stats_v1 s{};
  auto query=r.api.stats(r.ctx,&s);
  TORCH_CHECK(false,"K2RT FP32 ",stage," returned ",rc," opcode=",opcode,
              " stats=",query," nodes=",s.nodes," failed=",s.failed,
              " PD0 status=",s.pd[0].status," sdk=",s.pd[0].sdk,
              " PD1 status=",s.pd[1].status," sdk=",s.pd[1].sdk);
}

// A unique, inaccessible address range supports pointer identity, offsets and
// overlap checks in PyTorch. It holds no tensor data and is never dereferenced.
struct Root {
  k2rt_tensor id=0;
  size_t bytes=0;
  void *token=MAP_FAILED;
  ~Root(){if(token!=MAP_FAILED)munmap(token,bytes);}
};
void dispose_root(void *ptr) noexcept {
  std::unique_ptr<Root> root(static_cast<Root*>(ptr));
  try {
    Queue &q=queue();
    q.invoke([&]{q.fp.drop(root->id);--q.count_;});
  } catch(const std::exception &e){std::fprintf(stderr,"%s\n",e.what());}
}
T allocate(at::IntArrayRef sizes,std::optional<at::IntArrayRef> strides=std::nullopt){
  TORCH_CHECK(!sizes.empty() && (!strides || strides->size()==sizes.size()),
              "K2RT FP32 expects a nonempty shape and matching strides");
  int64_t num=1;
  for(size_t i=sizes.size();i-->0;){
    TORCH_CHECK(sizes[i]>0 && num<=INT32_MAX/sizes[i],"K2RT FP32 size out of range");
    TORCH_CHECK(!strides || ((*strides)[i]>=0 && (sizes[i]==1 || (*strides)[i]==num)),
                "K2RT FP32 root requires contiguous strides");
    num*=sizes[i];
  }
  auto a=std::make_unique<Root>();
  size_t bytes=a->bytes=4ull*num;
  auto token=a->token=mmap(nullptr,bytes,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
  TORCH_CHECK(token!=MAP_FAILED,"K2RT FP32 identity reservation failed");
  Queue &q=queue();
  q.invoke([&]{
    auto &r=q.fp;
    r.open();
    check_result(r,r.api.alloc(r.ctx,num/sizes.back(),sizes.back(),K2RT_TENSOR_AUTO,&a->id),
                 "allocating storage");
    ++q.count_;
  });
  c10::DataPtr dp(token,a.release(),dispose_root,logical_device);
  c10::Storage s(c10::Storage::use_byte_size_t{},bytes,std::move(dp));
  auto out=at::detail::make_tensor<at::TensorImpl>(std::move(s),dispatch,caffe2::TypeMeta::Make<float>());
  if(strides)out.unsafeGetTensorImpl()->set_sizes_and_strides(sizes,*strides);
  else out.unsafeGetTensorImpl()->set_sizes_contiguous(sizes);
  return out;
}
const Root &root(const T &t,bool strided=false){
  TORCH_CHECK(t.device()==logical_device && t.scalar_type()==at::kFloat && !t.is_neg() &&
              !t.is_conj() && t.dim() && t.numel()>0 && (strided || t.is_contiguous()),
              "K2RT expects nonempty contiguous FP32 tensors on kunlun:0");
  auto &dp=t.storage().data_ptr();
  TORCH_CHECK(dp.get_context() && dp.get_deleter()==dispose_root,"foreign K2RT FP32 storage");
  return *static_cast<const Root*>(dp.get_context());
}

// PyTorch views share Storage. Translate a view on the owner thread just
// before use and retire its temporary ABI handle on every exit path.
struct Input {
  R &r;
  k2rt_tensor id=0;
  Input(R &r,const T &t,bool pack=false):r(r) {
    auto &a=root(t,pack);
    int64_t cols=t.size(-1),rows=t.numel()/cols;
    TORCH_CHECK(t.is_contiguous() || t.dim()<=2,"K2RT PACK expects a vector or matrix");
    int64_t rs=t.is_contiguous() || rows==1 ? cols : t.stride(0);
    int64_t cs=t.is_contiguous() ? 1 : t.stride(-1);
    require_ok(r.api.view(r.ctx,a.id,t.storage_offset(),rows,cols,rs,cs,&id),"FP32 view");
  }
  Input(const Input&)=delete;
  ~Input(){r.drop(id);}
};
void transfer(const T &t,const void *src,void *dst){
  auto &a=root(t);
  TORCH_CHECK(!src || (!t.storage_offset() && t.nbytes()==a.bytes),"K2RT requires full FP32 upload");
  Queue &q=queue();
  q.invoke([&]{
    auto &r=q.fp;
    r.open();
    if(src) check_result(r,r.api.upload(r.ctx,a.id,src,a.bytes),"upload");
    else {
      Input x(r,t);
      check_result(r,r.api.download(r.ctx,x.id,dst,t.nbytes()),"download");
    }
    require_ok(r.error,"FP32 view retirement");
  });
}
T execute(uint32_t op,const T &x,const T &w={},int64_t cols=0){
  root(x,op==K2RT_TENSOR_PACK);
  if(w.defined())root(w);
  auto size=x.sizes().vec();
  if(cols)size.back()=cols;
  T y=allocate(size);
  Queue &q=queue();
  q.invoke([&]{
    auto &r=q.fp;
    {
      Input a(r,x,op==K2RT_TENSOR_PACK);
      std::optional<Input> b;
      if(w.defined())b.emplace(r,w);
      check_result(r,r.api.run(r.ctx,op,a.id,b?b->id:0,root(y).id,1,0),"dispatch",op);
      ++r.counts[op];
    }
    require_ok(r.error,"FP32 view retirement");
  });
  return y;
}
T relu(const T &x){return execute(K2RT_TENSOR_RELU,x);}
T silu(const T &x){return execute(K2RT_TENSOR_SILU,x);}
T gelu(const T &x,c10::string_view approximate){
  TORCH_CHECK(approximate=="none","K2RT only supports exact-form GELU");
  return execute(K2RT_TENSOR_GELU,x);
}
T softmax(const T &x,int64_t dim,bool promote){
  TORCH_CHECK(!promote && (dim==-1 || dim==x.dim()-1),"K2RT softmax requires FP32 and last axis");
  return execute(K2RT_TENSOR_SOFTMAX_LAST,x);
}
T clone(const T &x,std::optional<at::MemoryFormat> format){
  auto f=format.value_or(at::MemoryFormat::Preserve);
  TORCH_CHECK(f==at::MemoryFormat::Contiguous || (f==at::MemoryFormat::Preserve && x.is_contiguous()),
              "K2RT clone requires contiguous output");
  return execute(K2RT_TENSOR_PACK,x);
}
T mul(const T &x,const T &w){
  TORCH_CHECK(x.sizes()==w.sizes(),"K2RT multiply requires equal shapes");
  return execute(K2RT_TENSOR_MUL,x,w);
}
bool bias(const T &x,const T &b){
  return b.dim()>0 && b.dim()<=x.dim() && b.numel()==x.size(-1) && b.size(-1)==x.size(-1);
}
T add(const T &x,const T &w,const at::Scalar &alpha){
  TORCH_CHECK(!alpha.isBoolean() && !alpha.isComplex() && alpha.toDouble()==1,"K2RT add requires alpha=1");
  root(x);root(w);
  if(x.sizes()==w.sizes())return execute(K2RT_TENSOR_ADD,x,w);
  if(bias(x,w))return execute(K2RT_TENSOR_BIAS,x,w);
  TORCH_CHECK(bias(w,x),"K2RT add requires equal shapes or row bias");
  return execute(K2RT_TENSOR_BIAS,w,x);
}
T linear(const T &x,const T &w,const std::optional<T> &b){
  root(x);root(w);
  TORCH_CHECK(w.dim()==2 && x.size(-1)==w.size(1),"K2RT linear dimension mismatch");
  if(b && b->defined()){
    root(*b);
    TORCH_CHECK(b->dim()==1 && b->numel()==w.size(0),"K2RT linear expects vector bias");
  }
  auto y=execute(K2RT_TENSOR_LINEAR,x,w,w.size(0));
  return b && b->defined()?execute(K2RT_TENSOR_BIAS,y,*b):y;
}
T mm(const T &x,const T &w){
  TORCH_CHECK(x.dim()==2 && w.dim()==2 && x.size(1)==w.size(0),"K2RT mm dimension mismatch");
  if(!w.is_contiguous() && w.stride(0)==1 && w.stride(1)==w.size(0))
    return fp32::linear(x,at::native::as_strided_tensorimpl(w,{w.size(1),w.size(0)},{w.size(0),1}),{});
  return execute(K2RT_TENSOR_MM,x,w,w.size(1));
}
T addmm(const T &b,const T &x,const T &w,const at::Scalar &beta,const at::Scalar &alpha){
  TORCH_CHECK(!beta.isComplex() && !alpha.isComplex() && beta.toDouble()==1 && alpha.toDouble()==1,
              "K2RT addmm requires unit alpha and beta");
  root(b);
  TORCH_CHECK(w.dim()==2 && b.dim()==1 && b.size(0)==w.size(1),"K2RT addmm requires vector bias");
  return execute(K2RT_TENSOR_BIAS,fp32::mm(x,w),b);
}
c10::Dict<std::string,int64_t> stats(){
  Queue &q=queue();
  return q.invoke([&]{
    R &r=q.fp;
    TORCH_CHECK(r.ctx,"K2RT no resident FP32 context");
    k2rt_tensor_stats_v1 s{};
    require_ok(r.api.stats(r.ctx,&s),"FP32 statistics");
    c10::Dict<std::string,int64_t> d;
    d.insert("handles",s.handles); d.insert("storages",s.storages);
    d.insert("graphs",s.graphs); d.insert("nodes",s.nodes); d.insert("failed",s.failed);
    d.insert("release_error",r.error);
    const char *names[]={"","relu","add","mul","scale","sum","softmax","transpose","mm",
                         "linear","pack","silu","gelu","bias"};
    for(unsigned i=1;i<=K2RT_TENSOR_BIAS;i++)d.insert(std::string("op.")+names[i],r.counts[i]);
    for(unsigned i=0;i<2;i++){
      auto &p=s.pd[i];
      auto key=std::to_string(i)+".";
#define FIELD(n) d.insert(key+#n,p.n)
      FIELD(pid); FIELD(pd); FIELD(status); FIELD(sdk); FIELD(generation); FIELD(stream);
      FIELD(capacity); FIELD(free_bytes); FIELD(largest_free); FIELD(peak_bytes); FIELD(reused);
      FIELD(granted); FIELD(h2d_bytes); FIELD(d2h_bytes); FIELD(h2d_calls); FIELD(d2h_calls);
      FIELD(launches); FIELD(waits); FIELD(h2d_ns); FIELD(d2h_ns); FIELD(submit_ns);
      FIELD(wait_ns); FIELD(last_start_ns); FIELD(last_end_ns);
#undef FIELD
    }
    return d;
  });
}
void register_ops(torch::Library &m){
  m.impl("view",TORCH_FN(at::native::view));
  m.impl("as_strided",TORCH_FN(at::native::as_strided_tensorimpl));
  m.impl("_reshape_alias",TORCH_FN(at::native::_reshape_alias));
  m.impl("clone",TORCH_FN(clone));
  m.impl("relu",TORCH_FN(relu));
  m.impl("silu",TORCH_FN(silu));
  m.impl("gelu",TORCH_FN(gelu));
  m.impl("_softmax",TORCH_FN(softmax));
  m.impl("mul.Tensor",TORCH_FN(mul));
  m.impl("add.Tensor",TORCH_FN(add));
  m.impl("mm",TORCH_FN(mm));
  m.impl("linear",TORCH_FN(linear));
  m.impl("addmm",TORCH_FN(addmm));
}
} // namespace fp32
