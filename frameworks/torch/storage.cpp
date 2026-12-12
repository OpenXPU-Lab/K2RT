#include "k2rt_buffer.h"
#ifdef K2RT_ENABLE_INT_MM
#include "matmul_integer.h"
#include "kl1.h"
#endif
#include <ATen/ATen.h>
#include <ATen/EmptyTensor.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <torch/library.h>
#include <condition_variable>
#include <cstdlib>
#include <cstdio>
#include <future>
#include <mutex>
#include <queue>
#include <thread>
#include <unistd.h>
#ifdef K2RT_ENABLE_RESIDENT
#include "k2rt_tensor.h"
#include <sys/mman.h>
#include <ATen/ops/view_native.h>
#include <ATen/ops/as_strided_native.h>
#include <ATen/ops/_reshape_alias_native.h>
#endif
#ifdef K2RT_ENABLE_CARD
#include "logical_mm.h"
#endif

extern "C" int32_t k2rt_kl1_open_buffers(k2rt_context **out);
namespace {
constexpr auto type = c10::DeviceType::PrivateUse1;
const c10::Device logical_device(type,0);
const c10::DispatchKeySet dispatch(c10::DispatchKey::PrivateUse1);

void require_ok(int rc,const char *operation) {
  TORCH_CHECK(rc==0,"K2RT ",operation," returned ",rc);
}

// All Rust calls for this context run on the same thread, including DataPtr
// destruction from another PyTorch thread. A storage holds only a borrowed
// address and a Rust allocation id. It never calls the SDK allocator.
class Queue {
 public:
  Queue():pid_(getpid()),thread_([this]{run();}) {}
  ~Queue(){
    {
      std::lock_guard<std::mutex> lock(mu_);
      stopped_=true;
    }
    wake_.notify_one();
    thread_.join();
  }
  template<class F> auto invoke(F fn) -> decltype(fn()) {
    TORCH_CHECK(getpid()==pid_,"K2RT context cannot be inherited across fork");
    using R=decltype(fn());
    auto task=std::make_shared<std::packaged_task<R()>>(std::move(fn));
    auto result=task->get_future();
    {
      std::lock_guard<std::mutex> lock(mu_);
      TORCH_CHECK(!stopped_,"K2RT worker closed");
      calls_.push([task]{(*task)();});
    }
    wake_.notify_one();
    return result.get();
  }
  void open() {
    require_ok(release_error_,"previous tensor release");
    if(ctx_){
      k2rt_state_v1 state{};
      require_ok(api_.query(ctx_,&state),"querying buffer owner");
      TORCH_CHECK(!state.failed && state.channel==K2RT_IDLE,"K2RT context needs recovery");
      return;
    }
    k2rt_request request{1,0,0,0,sizeof(api_)};
    uint32_t written=0;
    require_ok(k2rt_buffer_get_api(&request,&api_,&written),"buffer ABI");
    TORCH_CHECK(written==sizeof(api_),"incomplete K2RT buffer ABI");
    require_ok(k2rt_kl1_open_buffers(&ctx_),"opening PD1");
  }
  void close(){
    TORCH_CHECK(count_==0,"K2RT storage still has live tensors");
#ifdef K2RT_ENABLE_RESIDENT
    fp.close();
#endif
    if(!ctx_)return;
    k2rt_state_v1 state{};
    require_ok(api_.drain(ctx_),"draining buffer context");
    auto rc=api_.close(&ctx_,&state);
    // The Rust owner can consume a handle while reporting a cleanup failure.
    // Permit reopening only after the caller has observed that final result.
    auto earlier=release_error_;
    if(!ctx_)release_error_=0;
    require_ok(rc,"closing buffer context");
    require_ok(earlier,"previous tensor release");
  }
  k2rt_context *ctx_=nullptr;
  k2rt_buffer_api_v1 api_{};
  size_t count_=0;
  int release_error_=0;
#ifdef K2RT_ENABLE_RESIDENT
  struct Resident {
    k2rt_tensor_context *ctx=nullptr;
    k2rt_tensor_api_v1 api{};
    uint64_t counts[K2RT_TENSOR_BIAS+1]{};
    int error=0;
    void open(){
      require_ok(error,"prior FP32 release");
      if(ctx)return;
      k2rt_request request{1,0,0,0,sizeof api};
      uint32_t n=0;
      require_ok(k2rt_tensor_get_api(&request,&api,&n),"FP32 ABI");
      TORCH_CHECK(n==sizeof api && api.bytes==n && api.major==1 && !api.minor &&
                  !api.reserved && api.open && api.alloc && api.run && api.release &&
                  api.view && api.upload && api.download && api.stats && api.close,
                  "K2RT incomplete FP32 ABI");
      require_ok(api.open(0,nullptr,&ctx),"opening FP32 owner");
    }
    void drop(k2rt_tensor &id) noexcept {
      int rc=api.release(ctx,&id);
      if(rc && !error)error=rc;
    }
    void close(){
      if(!ctx)return;
      int earlier=error,rc=api.close(&ctx);
      if(!ctx){
        error=0;
        std::fill(std::begin(counts),std::end(counts),0);
      }
      require_ok(rc,"closing FP32 owner");
      require_ok(earlier,"prior FP32 release");
    }
  } fp;
#endif
  bool is_local() const { return getpid()==pid_; }
 private:
  void run() {
    for(;;){
      std::function<void()> next;
      {
        std::unique_lock<std::mutex> lock(mu_);
        wake_.wait(lock,[this]{return stopped_||!calls_.empty();});
        if(calls_.empty())break;
        next=std::move(calls_.front());
        calls_.pop();
      }
      next();
    }
    if(!count_){try {close();}catch(const std::exception &e){std::fprintf(stderr,"%s\n",e.what());}}
  }
  pid_t pid_;
  std::mutex mu_;
  std::condition_variable wake_;
  std::queue<std::function<void()>> calls_;
  bool stopped_=false;
  std::thread thread_;
};
Queue *worker=nullptr;
void finish_worker(){
  // A fork child has no worker thread and may inherit its locked mutex.
  if(worker && worker->is_local()) {delete worker;worker=nullptr;}
}
Queue &queue(){
  static Queue *const initialized=[]{
    worker=new Queue();
    std::atexit(finish_worker);
    return worker;
  }();
  TORCH_CHECK(initialized==worker && worker && worker->is_local(),"K2RT worker unavailable, inherited, or shut down");
  return *worker;
}

struct Allocation {uint64_t id=0;};
void dispose(void *opaque) noexcept {
  std::unique_ptr<Allocation> a(static_cast<Allocation*>(opaque));
  try {
    Queue &q=queue();
    q.invoke([&]{
      auto rc=q.api_.release(q.ctx_,&a->id);
      // The wrapper is gone even when Rust still pins an uncertain transfer.
      // close() drains then consumes remaining allocations through that owner.
      --q.count_;
      if(rc && !q.release_error_)q.release_error_=rc;
      require_ok(rc,"releasing tensor");
    });
  }catch(const std::exception &e){std::fprintf(stderr,"%s\n",e.what());}
}

struct Allocator final: c10::Allocator {
  c10::DataPtr allocate(size_t bytes) override {
    Queue &q=queue();
    return q.invoke([&]{
      q.open();
      auto a=std::make_unique<Allocation>();
      uint64_t physical=std::max<size_t>(bytes,1),addr=0;
      require_ok(q.api_.alloc(q.ctx_,physical,&a->id),"allocating tensor");
      auto rc=q.api_.view(q.ctx_,a->id,0,physical,&addr);
      if(rc){require_ok(q.api_.release(q.ctx_,&a->id),"rolling back allocation");require_ok(rc,"address");}
      ++q.count_;
      return c10::DataPtr(reinterpret_cast<void*>(addr),a.release(),dispose,logical_device);
    });
  }
  void copy_data(void*,const void*,std::size_t) const override {
    TORCH_CHECK(false,"K2RT device-to-device storage copy is unsupported");
  }
};
Allocator allocator;

#ifdef K2RT_ENABLE_RESIDENT
#include "resident.h"
#endif

void options(std::optional<at::Device> device,std::optional<at::Layout> layout,std::optional<bool> pinned){
  TORCH_CHECK(device && device->type()==type && device->index()<=0,"K2RT supports logical device 0");
  TORCH_CHECK(layout.value_or(at::kStrided)==at::kStrided && !pinned.value_or(false),"K2RT requires strided, unpinned storage");
}
at::Tensor empty(at::IntArrayRef size,std::optional<at::ScalarType> dtype,
                 std::optional<at::Layout> layout,std::optional<at::Device> device,
                 std::optional<bool> pinned,std::optional<at::MemoryFormat> format) {
  options(device,layout,pinned);
#ifdef K2RT_ENABLE_RESIDENT
  if(at::dtype_or_default(dtype)==at::kFloat){
    TORCH_CHECK(format.value_or(at::MemoryFormat::Contiguous)==at::MemoryFormat::Contiguous,
                "K2RT FP32 requires contiguous layout");
    return fp32::allocate(size);
  }
#endif
  return at::detail::empty_generic(size,&allocator,dispatch,at::dtype_or_default(dtype),format);
}
at::Tensor strided(at::IntArrayRef size,at::IntArrayRef stride,std::optional<at::ScalarType> dtype,
                   std::optional<at::Layout> layout,std::optional<at::Device> device,std::optional<bool> pinned) {
  options(device,layout,pinned);
#ifdef K2RT_ENABLE_RESIDENT
  if(at::dtype_or_default(dtype)==at::kFloat)return fp32::allocate(size,stride);
#endif
  return at::detail::empty_strided_generic(size,stride,&allocator,dispatch,at::dtype_or_default(dtype));
}
at::Tensor& copy(at::Tensor &dst,const at::Tensor &src,bool async) {
  const bool upload=src.is_cpu() && dst.device().type()==type;
  const bool download=dst.is_cpu() && src.device().type()==type;
  TORCH_CHECK(!async && (upload||download),"K2RT supports blocking CPU/device copies only");
  TORCH_CHECK(src.sizes()==dst.sizes() && src.scalar_type()==dst.scalar_type() &&
              src.is_contiguous() && dst.is_contiguous() && !src.is_conj() && !dst.is_conj() &&
              !src.is_neg() && !dst.is_neg(),"K2RT copy requires equal contiguous, unmodified layouts");
  const auto &tensor=upload?dst:src;
#ifdef K2RT_ENABLE_RESIDENT
  if(tensor.scalar_type()==at::kFloat){
    fp32::transfer(tensor,upload?src.const_data_ptr():nullptr,download?dst.mutable_data_ptr():nullptr);
    return dst;
  }
#endif
  const auto &dp=tensor.storage().data_ptr();
  TORCH_CHECK(dp.get_deleter()==dispose && dp.get_context(),"foreign K2RT tensor");
  const auto id=static_cast<Allocation*>(dp.get_context())->id;
  const auto bytes=tensor.nbytes();
  if(!bytes)return dst;
  const uint64_t offset=tensor.storage_offset()*tensor.element_size();
  Queue &q=queue();
  q.invoke([&]{
    if(upload)require_ok(q.api_.upload(q.ctx_,id,offset,src.const_data_ptr(),bytes),"upload");
    else require_ok(q.api_.download(q.ctx_,id,offset,dst.mutable_data_ptr(),bytes),"download");
  });
  return dst;
}
at::Tensor copy_from(const at::Tensor &src,const at::Tensor &dst,bool nonblocking){
  at::Tensor out=dst;copy(out,src,nonblocking);return out;
}
bool available(){try {Queue &q=queue();q.invoke([&]{q.open();});return true;}catch(const std::exception&){return false;}}
void close_device(){Queue &q=queue();q.invoke([&]{q.close();});}
#ifdef K2RT_ENABLE_INT_MM
// KL1's current projection profile owns packed graph allocations. Explicit
// staging adapts PyTorch storage to that ABI; all dot products execute on KL1.
at::Tensor int_mm(const at::Tensor &left, const at::Tensor &right) {
#ifdef K2RT_ENABLE_CARD
  logical_mm::last={};
#endif
  TORCH_CHECK(left.device()==logical_device && right.device()==logical_device,
              "K2RT _int_mm requires both inputs on kunlun:0");
  TORCH_CHECK(left.dim()==2 && right.dim()==2 && left.size(1)==right.size(0) &&
              left.scalar_type()==at::kChar && right.scalar_type()==at::kChar &&
              left.is_contiguous() && right.is_contiguous(),
              "K2RT _int_mm requires two contiguous int8 matrices");
  const auto m=left.size(0), k=left.size(1), n=right.size(1);
#ifdef K2RT_ENABLE_CARD
  if(k>64) {
    logical_mm::check_shape(m,k,n);
    auto host=at::device(at::kCPU).dtype(at::kChar);
    auto a=at::empty({m,k},host);
    auto b=at::empty({k,n},host);
    copy(a,left,false);
    copy(b,right,false);
    auto w=b.t().contiguous();
    auto y=at::empty({m,n},host.dtype(at::kFloat));
    auto c=at::empty({m,n},host.dtype(at::kInt));
    logical_mm::Report report{};
    report.budget=logical_mm::budget;
    queue().invoke([&]{logical_mm::run(a,w,y,report);});
    logical_mm::convert(y,c);
    auto out=at::empty({m,n},left.options().dtype(at::kInt));
    copy(out,c,false);
    logical_mm::last=report;
    return out;
  }
#endif
  TORCH_CHECK(m>0 && m<=UINT32_MAX && k>0 && k<=64 && n>0 && n<=UINT32_MAX &&
              static_cast<uint64_t>(m)*((static_cast<uint64_t>(n)+31)/32)<=UINT32_MAX,
              "K2RT _int_mm unsupported dimensions");
  auto a=at::empty({m,k},at::device(at::kCPU).dtype(at::kChar));
  auto b=at::empty({k,n},at::device(at::kCPU).dtype(at::kChar));
  auto c=at::empty({m,n},at::device(at::kCPU).dtype(at::kInt));
  copy(a,left,false);
  copy(b,right,false);
  Queue &q=queue();
  q.invoke([&]{
    uint32_t completed=0;
    int rc=k2rt_matmul_integer(0,m,k,n,K2RT_I8,a.const_data_ptr(),a.nbytes(),0,
                                K2RT_I8,b.const_data_ptr(),b.nbytes(),0,
                                c.mutable_data_ptr<int32_t>(),c.nbytes(),&completed);
    if (rc) {
      k2rt_state_v1 state{};
      auto drain=k2rt_kl1_drain_last(&state);
      TORCH_CHECK(false,"K2RT _int_mm failed ",rc,", completed tiles ",completed,", drain ",drain);
    }
  });
  auto out=at::empty({m,n},left.options().dtype(at::kInt));
  copy(out,c,false);
  return out;
}
int64_t drain_graph() {
  return queue().invoke([]{
    k2rt_state_v1 state{};
    return static_cast<int64_t>(k2rt_kl1_drain_last(&state));
  });
}
#endif
using Guard=c10::impl::NoOpDeviceGuardImpl<type>;
C10_REGISTER_GUARD_IMPL(PrivateUse1,Guard);
TORCH_LIBRARY_IMPL(aten,PrivateUse1,m){
#ifdef K2RT_ENABLE_RESIDENT
  fp32::register_ops(m);
#endif
  m.impl("empty.memory_format",TORCH_FN(empty));
  m.impl("empty_strided",TORCH_FN(strided));
  m.impl("copy_",TORCH_FN(copy));
#ifdef K2RT_ENABLE_INT_MM
  m.impl("_int_mm",TORCH_FN(int_mm));
#endif
  m.impl("_copy_from",TORCH_FN(copy_from));
}
TORCH_LIBRARY(k2rt_storage,m){
#ifdef K2RT_ENABLE_RESIDENT
  m.def("resident_stats() -> Dict(str, int)",fp32::stats);
#endif
  m.def("available() -> bool",available);
#ifdef K2RT_ENABLE_CARD
  m.def("card_budget(int bytes) -> ()",logical_mm::set_budget);
  m.def("card_receipt() -> (str, Dict(str, int))",logical_mm::receipt);
#endif
#ifdef K2RT_ENABLE_INT_MM
  m.def("drain_graph() -> int",drain_graph);
#endif
  m.def("close() -> ()",close_device);
}
}

