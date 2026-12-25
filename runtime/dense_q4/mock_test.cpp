// SPDX-License-Identifier: Apache-2.0
// No XPURT or Kunlun DSO is linked into this host-only contract test.
#include "k2rt_dense_q4.h"
#include "k2rt_model_q4.h"
#include <kunlun/k200.h>
#include <xpu/runtime.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
constexpr uint64_t mock_pci = 0x324;
void * allocation = nullptr;
size_t allocation_bytes = 0;
int allocations = 0, frees = 0, controls = 0;
int launches = 0, waiting = 0;
bool bad_alloc_once = false, bad_copy_once = false, bad_wait = false, corrupt = false;
bool fail_graph = false;
bool fail_model_upload = false, last_neox = false;
unsigned copies = 0;
uint64_t weight_generation = 0;
void * external = nullptr;
size_t external_bytes = 0;
thread_local int selected = 0;
std::recursive_mutex runtime_lock;

bool inside(const void * ptr, size_t bytes, const void * root, size_t capacity) {
    const auto a = reinterpret_cast<uintptr_t>(ptr), base = reinterpret_cast<uintptr_t>(root);
    return root && a >= base && a - base <= capacity && bytes <= capacity - (a - base);
}
bool within(const void * ptr, size_t bytes) {
    return inside(ptr, bytes, allocation, allocation_bytes) || inside(ptr, bytes, external, external_bytes);
}
} // namespace

extern "C" {
int xpu_device_count(int * count) { *count = 3; return 0; }
int xpu_current_device(int * pd) { *pd = selected; return 0; }
int xpu_device_get_attr(uint64_t * value, XPUDeviceAttr attr, int pd) {
    assert(pd == 0 && (attr == XPUATTR_PCI_ADDRESS || attr == XPUATTR_MODEL));
    *value = attr == XPUATTR_PCI_ADDRESS ? mock_pci : 0;
    return 0;
}
int xpu_stream_create(XPUStream * out) { *out = std::malloc(1); ++controls; return *out ? 0 : 30; }
int xpu_stream_destroy(XPUStream out) { assert(out && controls == 1); std::free(out); --controls; return 0; }
int xpu_wait(XPUStream stream) {
    if (!stream && bad_wait) return 77;
    if (!stream) ++waiting;
    return 0;
}
int xpu_malloc(void ** ptr, uint64_t bytes, XPUMemoryKind kind) {
    assert(selected == 0 && !allocation && kind == XPU_MEM_MAIN && bytes % 64 == 0);
    if (bad_alloc_once) { bad_alloc_once = false; return 33; }
    if (posix_memalign(ptr, 256, bytes)) return 33;
    allocation = *ptr; allocation_bytes = bytes; ++allocations;
    return 0;
}
int xpu_free(void * ptr) {
    assert(!bad_wait && selected == 0 && ptr == allocation);
    std::free(ptr); allocation = nullptr; allocation_bytes = 0; ++frees;
    return 0;
}
}

namespace kunlun {
std::recursive_mutex & runtime_mutex() { return runtime_lock; }
int wait() { return xpu_wait(nullptr); }
int copy(void * d, const void * s, size_t bytes, CopyKind kind) {
    assert(kind == host_to_device ? within(d, bytes) : within(s, bytes));
    if (bad_copy_once) { bad_copy_once = false; return 71; }
    ++copies;
    std::memcpy(d, s, bytes);
    return 0;
}
bool common_q4_supported(int k, int n) { return k > 0 && n > 0; }
size_t common_q4_size(int k, int n, const char *) { return size_t(k / 32) * n * 18 + 256; }

struct CommonQ4Weight::Impl { int k,n; uint64_t bytes; void * ptr; uint64_t generation; size_t uploads = 0; };
CommonQ4Weight::CommonQ4Weight(int pd, int k, int n, void * storage, size_t bytes, const char *) :
    impl_(new Impl{k,n,bytes,storage,++weight_generation}) {
    assert(pd == 0 && within(storage, bytes) && reinterpret_cast<uintptr_t>(storage) % 256 == 0);
}
CommonQ4Weight::~CommonQ4Weight() { assert(within(impl_->ptr, impl_->bytes)); delete impl_; }
void CommonQ4Weight::upload(const void * raw, size_t bytes) {
    upload(raw,bytes,false);
}
void CommonQ4Weight::upload(const void * raw, size_t bytes, bool neox) {
    assert(bytes == size_t(impl_->k / 32) * impl_->n * 18);
    std::memcpy(impl_->ptr, raw, bytes); ++impl_->uploads; impl_->generation = ++weight_generation;
    last_neox = neox;
    if (fail_model_upload) throw std::runtime_error("mock uploaded before failure");
}
uint64_t CommonQ4Weight::generation() const { return impl_->generation; }
bool CommonQ4Weight::v7_ready() const { return impl_->uploads != 0; }
bool CommonQ4Weight::v7_wave102() const { return impl_->uploads && impl_->k >= 4096; }
bool CommonQ4Weight::v7_wave60() const { return false; }
void * CommonQ4Weight::data() const { return impl_->ptr; }
const void * CommonQ4Weight::pp_weight_data() const { return impl_->ptr; }
CommonQ4Info CommonQ4Weight::info() const { return {1,2,1,1,impl_->k,impl_->n,impl_->k,impl_->n,0,0,impl_->bytes}; }
CommonQ4WeightStatistics CommonQ4Weight::statistics() const {
    return {impl_->uploads,impl_->uploads*size_t(impl_->k/32)*impl_->n*18,0,0};
}
struct CommonQ4Workspace::Impl { CommonQ4Statistics stats{}; };
CommonQ4Workspace::CommonQ4Workspace() : impl_(new Impl{}) {}
CommonQ4Workspace::~CommonQ4Workspace() { delete impl_; }
CommonQ4Statistics CommonQ4Workspace::statistics() const { return impl_->stats; }
void common_q4_matmul(CommonQ4Workspace & ws, int pd, void * target, const CommonQ4Weight & w,
                      const void * input, int rows, InputType type) {
    const auto shape = w.info();
    const size_t y_bytes = size_t(shape.n) * rows * sizeof(float);
    assert(pd == 0 && type == InputType::f32 && within(target,y_bytes) && within(input,size_t(shape.k)*rows*4));
    const auto * weight = static_cast<const unsigned char *>(w.data());
    const auto * x = static_cast<const float *>(input);
    auto * out = static_cast<float *>(target);
    for (int row = 0; row < rows; ++row) for (int j = 0; j < shape.n; ++j)
        out[size_t(row)*shape.n+j] = x[size_t(row)*shape.k] * (int(weight[size_t(j)*(shape.k/32)*18+2] & 15) - 8);
    if (corrupt) static_cast<unsigned char *>(target)[y_bytes] ^= 1;
    ++launches; ++ws.impl_->stats.calls; ++ws.impl_->stats.paths[rows == 1 ? 0 : 4];
    if (fail_graph) throw std::runtime_error("after writing output");
}
} // namespace kunlun

namespace {
void test_device(k2rt_dense_q4_api_v11 & api, const k2rt_dense_shape_v1 & shape, const k2rt_dense_shape_v1 & other,
                 const std::vector<unsigned char> & raw, const std::vector<unsigned char> & smaller) {
    k2rt_dense_device_plan_v1 p{}, alt{};
    assert(api.plan_device(&shape,512,&p) == 0 && api.plan_device(&other,128,&alt) == 0);
    assert(p.weight_arena_bytes == (p.host_plan.packed_weight_bytes + 255) / 256 * 256 + 512);
    assert(p.weight_arena_bytes < p.host_plan.min_arena_bytes);
    const uint64_t root_weight = 256;
    const uint64_t x_at = p.weight_arena_bytes, y_at = x_at + p.host_plan.input_bytes;
    external_bytes = y_at + p.host_plan.output_bytes;
    assert(posix_memalign(&external, 256, external_bytes) == 0);
    auto * base = static_cast<unsigned char *>(external);
    auto * input = reinterpret_cast<float *>(base + x_at);
    auto * output = reinterpret_cast<float *>(base + y_at);
    const auto region = [&](uint64_t offset) {
        return k2rt_dense_span_v1{reinterpret_cast<uintptr_t>(base),external_bytes,offset,0,0};
    };
    const auto x = region(x_at), y = region(y_at);
    const void * domain = &kunlun::runtime_mutex();
    const auto borrowed_cfg = k2rt_dense_config_v1{0,0,mock_pci,0,0,0,0};
    k2rt_dense_q4 * ctx = nullptr;
    const int backing_before = allocations;
    assert(api.open_device(&borrowed_cfg,&ctx) == 0 && ctx && allocations == backing_before && controls == 0);
    void * workspace = nullptr;
    assert(api.borrow_workspace(ctx,reinterpret_cast<const void *>(1),&workspace) == K2RT_OWNER && !workspace);
    assert(api.borrow_workspace(ctx,domain,&workspace) == 0 && workspace);
    void * repeated = nullptr;
    std::thread foreign([&]{ assert(api.borrow_workspace(ctx,domain,&repeated) == K2RT_OWNER && !repeated); });
    foreign.join();
    assert(api.borrow_workspace(ctx,domain,&repeated) == 0 && workspace == repeated);
    {
        kunlun::CommonQ4Weight weight(0,shape.k,shape.n,base+root_weight,p.host_plan.packed_weight_bytes,shape.name);
        k2rt_dense_weight_ref_v1 ref{nullptr,&weight,region(root_weight),weight.generation(),domain};
        assert(api.run_device(ctx,&ref,1,&x,&y) == K2RT_OWNER);
        weight.upload(raw.data(),raw.size());
        assert(api.run_device(ctx,&ref,1,&x,&y) == K2RT_OWNER);
        ref.generation = weight.generation();
        auto bad = ref;
        bad.common = reinterpret_cast<const void *>(1); bad.common_runtime = nullptr;
        assert(api.run_device(ctx,&bad,1,&x,&y) == K2RT_OWNER);
        bad = ref; bad.packed.offset += 256;
        assert(api.run_device(ctx,&bad,1,&x,&y) == K2RT_OWNER);
        bad = ref; bad.packed.bytes = root_weight + p.host_plan.packed_weight_bytes - 1;
        assert(api.run_device(ctx,&bad,1,&x,&y) == K2RT_INVALID);
        auto wrong = y; wrong.pd = 1;
        assert(api.run_device(ctx,&ref,1,&x,&wrong) == K2RT_OWNER);
        wrong = y; --wrong.offset;
        assert(api.run_device(ctx,&ref,1,&x,&wrong) == K2RT_INVALID);
        wrong = y; wrong.base = UINT64_MAX - 5;
        assert(api.run_device(ctx,&ref,1,&x,&wrong) == K2RT_INVALID);
        wrong = y; wrong.offset = wrong.bytes + 1;
        assert(api.run_device(ctx,&ref,1,&x,&wrong) == K2RT_INVALID);
        wrong = y; --wrong.bytes;
        assert(api.run_device(ctx,&ref,512,&x,&wrong) == K2RT_INVALID);
        const auto w_root = region(root_weight);
        assert(api.run_device(ctx,&ref,1,&x,&w_root) == K2RT_INVALID);
        assert(api.run_device(ctx,&ref,1,&x,&x) == K2RT_INVALID);
        selected = 1;
        assert(api.run_device(ctx,&ref,1,&x,&y) == K2RT_OWNER);
        selected = 0;
        const auto copies_before = copies;
        const int waits_before = waiting, launches_before = launches;
        for (uint32_t rows : {1,128,512}) {
            for (uint32_t i=0;i<rows;++i) input[size_t(i)*shape.k] = float(i%4 + 1);
            assert(api.run_device(ctx,&ref,rows,&x,&y) == 0);
            for (uint32_t i=0;i<rows;++i) for (uint32_t j=0;j<shape.n;++j)
                assert(output[size_t(i)*shape.n+j] == float(i%4+1)*(int(j%15+1)-8));
        }
        assert(copies == copies_before && waiting == waits_before && launches == launches_before + 3);
        const auto shared = static_cast<kunlun::CommonQ4Workspace *>(workspace)->statistics();
        assert(shared.calls == 3);
        k2rt_dense_stats_v1 stats{};
        assert(api.base.stats(ctx,&stats) == 0 && stats.arena_backings == 0 && stats.arena_live == 0 &&
               stats.submissions == 3 && stats.inputs == 0 && stats.readbacks == 0 && stats.paths[0] == 1);
        k2rt_dense_weight * not_owned = nullptr;
        assert(api.base.load(ctx,&shape,raw.data(),raw.size(),&not_owned) == K2RT_UNSUPPORTED && !not_owned);
        fail_graph = true;
        assert(api.run_device(ctx,&ref,1,&x,&y) == K2RT_FAILED);
        fail_graph = false;
        assert(api.run_device(ctx,&ref,1,&x,&y) == K2RT_FAILED && launches == launches_before + 4);
        bad_wait = true;
        assert(api.base.close(&ctx) == K2RT_BACKEND && ctx);
        bad_wait = false;
        assert(api.base.close(&ctx) == K2RT_FAILED && !ctx);
        assert(weight.generation() == ref.generation);
    }
    auto cfg = borrowed_cfg;
    cfg.arena_bytes = p.weight_arena_bytes + alt.weight_arena_bytes;
    cfg.flags = K2RT_DENSE_Q4_GUARDS;
    assert(api.open_device(&cfg,&ctx) == 0 && allocations == backing_before + 1);
    k2rt_dense_weight * first = nullptr, * second = nullptr;
    assert(api.base.load(ctx,&shape,raw.data(),raw.size(),&first) == 0);
    assert(api.base.load(ctx,&other,smaller.data(),smaller.size(),&second) == 0);
    k2rt_dense_weight_ref_v1 one{first,nullptr,{},0,nullptr}, two{second,nullptr,{},0,nullptr};
    assert(api.run_device(ctx,&one,1,&x,&y) == 0);
    assert(api.run_device(ctx,&two,1,&x,&y) == 0);
    for (uint32_t j=0;j<other.n;++j) assert(output[j] == -8 * input[0]);
    assert(api.base.unload(ctx,&first) == 0 && !first);
    assert(api.run_device(ctx,&one,1,&x,&y) == K2RT_INVALID);
    assert(api.run_device(ctx,&two,1,&x,&y) == 0);
    assert(api.base.stage(ctx,second,1,input,other.k*4) == K2RT_UNSUPPORTED);
    assert(api.base.close(&ctx) == 0 && !ctx && allocations == frees && !controls);
    std::free(external); external = nullptr; external_bytes = 0;
}

void test_root_pressure(k2rt_dense_q4_api_v12 & api) {
    const auto & base = api.base.base;
    constexpr uint64_t a_bytes = 1025, b_bytes = 3073;
    uint64_t a_reserved = 0, b_reserved = 0;
    assert(api.root_plan(a_bytes,&a_reserved) == 0 && a_reserved == 1792);
    assert(api.root_plan(b_bytes,&b_reserved) == 0 && b_reserved == 3840);
    assert(api.root_plan((uint64_t{1} << 30) + 1,&a_reserved) == K2RT_INVALID && a_reserved == 1792);
    assert(api.root_plan(0,&a_reserved) == K2RT_INVALID && a_reserved == 1792);
    k2rt_dense_config_v1 cfg{0,0,mock_pci,0,0,0,0};
    k2rt_dense_q4 * ctx = nullptr;
    k2rt_dense_root_v1 a{}, b{}, next{};
    k2rt_dense_root_stats_v1 roots{};
    const int old_allocs = allocations;
    assert(api.base.open_device(&cfg,&ctx) == 0 && allocations == old_allocs);
    assert(api.root_acquire(ctx,a_bytes,0,&a) == K2RT_UNSUPPORTED && !a.id);
    assert(api.root_stats(ctx,&roots) == 0 && !roots.live_roots && !roots.first_error);
    assert(base.close(&ctx) == 0 && !ctx);

    cfg.arena_bytes = a_reserved + b_reserved;
    assert(api.base.open_device(&cfg,&ctx) == 0 && allocations == old_allocs + 1);
    assert(api.root_acquire(ctx,a_bytes,0,&a) == 0 && a.owner && a.id);
    assert(api.root_acquire(ctx,b_bytes,0,&b) == 0 && a.owner == b.owner && a.id != b.id);
    assert(api.root_acquire(ctx,1,0,&a) == K2RT_INVALID);
    k2rt_dense_span_v1 view{};
    assert(api.root_view(ctx,&a,1,a_bytes-1,&view) == 0 && view.offset == 1 && view.bytes == a_bytes && !(view.base % 256));
    const auto replacement_address = view.base;
    const auto unchanged = view;
    assert(api.root_view(ctx,&a,a_bytes,1,&view) == K2RT_INVALID && view.base == unchanged.base && view.offset == unchanged.offset);
    assert(api.root_view(ctx,&a,UINT64_MAX,1,&view) == K2RT_INVALID);
    assert(api.root_view(ctx,&a,0,0,&view) == K2RT_INVALID);
    auto forgery = a; ++forgery.owner;
    assert(api.root_retire(ctx,&forgery) == K2RT_INVALID && forgery.id == a.id);
    std::thread foreign([&]{ assert(api.root_view(ctx,&a,0,1,&view) == K2RT_OWNER); });
    foreign.join();
    assert(base.close(&ctx) == K2RT_BUSY && ctx && allocations == old_allocs + 1);
    const auto stale = a;
    assert(api.root_retire(ctx,&a) == 0 && !a.id && !a.owner);
    assert(api.root_stats(ctx,&roots) == 0 && roots.arena_retired_bytes == a_reserved && roots.live_roots == 1 &&
           roots.retirements == 1 && roots.peak_roots == 2 && roots.logical_peak_bytes == a_bytes + b_bytes);
    const int no_pressure_waits = waiting;
    const auto no_pressure_copies = copies;
    assert(api.root_acquire(ctx,a_bytes,0,&next) == K2RT_NOMEM && !next.id);
    assert(waiting == no_pressure_waits && copies == no_pressure_copies);
    assert(api.root_stats(ctx,&roots) == 0 && !roots.first_error && !roots.arena_pressure_fences);
    assert(api.root_acquire(ctx,a_bytes,K2RT_DENSE_ROOT_PRESSURE_FENCE,&next) == 0 && next.id != stale.id);
    assert(api.root_view(ctx,&stale,0,1,&view) == K2RT_INVALID);
    assert(api.root_view(ctx,&next,0,a_bytes,&view) == 0 && view.base == replacement_address);
    assert(api.root_check(ctx,&next) == 0);
    reinterpret_cast<unsigned char *>(view.base)[a_bytes] ^= 1;
    assert(api.root_check(ctx,&next) == K2RT_FAILED);
    assert(api.root_acquire(ctx,1,0,&a) == K2RT_FAILED && !a.id);
    assert(api.root_retire(ctx,&next) == K2RT_FAILED && !next.id);
    assert(api.root_retire(ctx,&b) == 0 && !b.id);
    assert(api.root_stats(ctx,&roots) == 0);
    std::printf("root retired=%llu live=%llu retired_bytes=%llu guard_failures=%llu pressure_fences=%llu first=%d\n",
                static_cast<unsigned long long>(roots.retirements),static_cast<unsigned long long>(roots.live_roots),
                static_cast<unsigned long long>(roots.arena_retired_bytes),static_cast<unsigned long long>(roots.guard_failures),
                static_cast<unsigned long long>(roots.arena_pressure_fences),roots.first_error);
    assert(!roots.live_roots && roots.retirements == 3 && roots.guard_failures == 2 &&
           roots.arena_retired_bytes == cfg.arena_bytes && roots.arena_pressure_fences == 1 && roots.first_error == K2RT_FAILED);
    assert(api.root_fence(ctx) == 0);
    assert(api.root_stats(ctx,&roots) == 0 && !roots.live_roots && !roots.arena_retired_bytes && roots.first_error == K2RT_FAILED);
    assert(base.close(&ctx) == K2RT_FAILED && !ctx && allocations == frees);

    assert(api.base.open_device(&cfg,&ctx) == 0 && api.root_acquire(ctx,a_bytes,0,&a) == 0);
    forgery = stale;
    assert(api.root_retire(ctx,&forgery) == K2RT_INVALID);
    bad_wait = true;
    assert(api.root_retire(ctx,&a) == K2RT_BACKEND && a.id);
    assert(base.close(&ctx) == K2RT_BUSY && ctx);
    assert(api.root_stats(ctx,&roots) == 0 && roots.live_roots == 1 && roots.first_error == K2RT_BACKEND && roots.last_sdk == 77);
    bad_wait = false;
    assert(api.root_retire(ctx,&a) == 0 && !a.id);
    assert(api.root_fence(ctx) == 0 && base.close(&ctx) == K2RT_BACKEND && !ctx && allocations == frees);

    assert(api.base.open_device(&cfg,&ctx) == 0);
    bad_copy_once = true;
    assert(api.root_acquire(ctx,a_bytes,0,&a) == K2RT_BACKEND && !a.id);
    assert(api.root_stats(ctx,&roots) == 0 && !roots.live_roots && !roots.acquisitions &&
           roots.retained_unpublished_bytes == a_reserved && roots.last_sdk == 71);
    k2rt_dense_stats_v1 pinned{};
    assert(base.stats(ctx,&pinned) == 0 && pinned.arena_live == a_reserved);
    bad_wait = true;
    assert(base.close(&ctx) == K2RT_BACKEND && ctx);
    bad_wait = false;
    assert(base.close(&ctx) == K2RT_BACKEND && !ctx && allocations == frees && !controls);

    assert(api.base.open_device(&cfg,&ctx) == 0 && api.root_acquire(ctx,a_bytes,0,&a) == 0);
    assert(api.root_retire(ctx,&a) == 0 && !a.id);
    bad_wait = true;
    assert(api.root_fence(ctx) == K2RT_BACKEND);
    assert(api.root_stats(ctx,&roots) == 0 && !roots.live_roots && roots.arena_retired_bytes == a_reserved && roots.last_sdk == 77);
    bad_wait = false;
    assert(api.root_fence(ctx) == 0 && base.close(&ctx) == K2RT_BACKEND && !ctx && allocations == frees && !controls);
}

void test_root_graph(k2rt_dense_q4_api_v12 & api, const k2rt_dense_shape_v1 & shape,
                     const std::vector<unsigned char> & raw) {
    constexpr uint32_t rows = 128;
    const uint64_t x_bytes = uint64_t(rows) * shape.k * 4, y_bytes = uint64_t(rows) * shape.n * 4;
    uint64_t x_reserved = 0, y_reserved = 0;
    assert(api.root_plan(x_bytes,&x_reserved) == 0 && api.root_plan(y_bytes,&y_reserved) == 0);
    k2rt_dense_config_v1 cfg{0,0,mock_pci,0,x_reserved+y_reserved,0,0};
    k2rt_dense_q4 * ctx = nullptr;
    k2rt_dense_root_v1 x_root{}, y_root{};
    assert(api.base.open_device(&cfg,&ctx) == 0);
    assert(api.root_acquire(ctx,x_bytes,0,&x_root) == 0 && api.root_acquire(ctx,y_bytes,0,&y_root) == 0);
    k2rt_dense_span_v1 x{}, y{};
    assert(api.root_view(ctx,&x_root,0,x_bytes,&x) == 0 && api.root_view(ctx,&y_root,0,y_bytes,&y) == 0);
    auto * input = reinterpret_cast<float *>(x.base);
    auto * output = reinterpret_cast<float *>(y.base);
    for (uint32_t row=0;row<rows;++row) input[size_t(row)*shape.k] = float(row%4+1);
    external_bytes = kunlun::common_q4_size(shape.k,shape.n,shape.name);
    assert(posix_memalign(&external,256,external_bytes) == 0);
    {
        kunlun::CommonQ4Weight weight(0,shape.k,shape.n,external,external_bytes,shape.name);
        weight.upload(raw.data(),raw.size());
        k2rt_dense_weight_ref_v1 ref{nullptr,&weight,{reinterpret_cast<uintptr_t>(external),external_bytes,0,0,0},
                                   weight.generation(),&kunlun::runtime_mutex()};
        const auto copies_before = copies;
        const auto waits_before = waiting;
        auto forged = y; forged.bytes += 256;
        assert(api.base.run_device(ctx,&ref,rows,&x,&forged) == K2RT_INVALID);
        assert(api.base.run_device(ctx,&ref,rows,&x,&y) == 0 && copies == copies_before && waiting == waits_before);
        for (uint32_t i=0;i<rows;++i) for (uint32_t j=0;j<shape.n;++j)
            assert(output[size_t(i)*shape.n+j] == float(i%4+1)*(int(j%15+1)-8));
    }
    std::free(external); external = nullptr; external_bytes = 0;
    assert(api.root_retire(ctx,&y_root) == 0 && api.root_retire(ctx,&x_root) == 0);
    k2rt_dense_root_stats_v1 receipt{};
    assert(api.root_stats(ctx,&receipt) == 0 && !receipt.live_roots && receipt.arena_retired_bytes == cfg.arena_bytes);
    assert(api.root_fence(ctx) == 0 && api.root_stats(ctx,&receipt) == 0 && !receipt.arena_retired_bytes && !receipt.first_error);
    assert(api.base.base.close(&ctx) == 0 && !ctx && allocations == frees && !controls);
}

void test_model(k2rt_dense_q4_api_v11 & d, const k2rt_dense_shape_v1 & shape, std::vector<unsigned char> raw) {
    k2rt_model_q4_api_v1 api{};
    k2rt_request request{1,0,0,0,sizeof api};
    uint32_t written = 0;
    assert(k2rt_dense_model_q4_get_api(&request,&api,&written) == 0 && written == sizeof api);
    --request.table_capacity;
    assert(k2rt_dense_model_q4_get_api(&request,&api,&written) == K2RT_VERSION && !written);
    k2rt_dense_plan_v1 p{};
    assert(d.base.plan(&shape,1,&p) == 0);
    const uint64_t weight_bytes = p.packed_weight_bytes;
    const uint64_t x_bytes = uint64_t(shape.k)*4, y_bytes = uint64_t(shape.n)*4;
    external_bytes = 3*weight_bytes+x_bytes+y_bytes;
    assert(posix_memalign(&external,256,external_bytes) == 0);
    auto * buffer = static_cast<unsigned char *>(external);
    const auto root = reinterpret_cast<uintptr_t>(buffer);
    const k2rt_dense_span_v1 packed{root,2*weight_bytes,0,0,0};
    const k2rt_dense_span_v1 similar{root+2*weight_bytes,weight_bytes,0,0,0};
    const k2rt_dense_span_v1 x{root,external_bytes,3*weight_bytes,0,0};
    const k2rt_dense_span_v1 y{root,external_bytes,3*weight_bytes+x_bytes,0,0};
    const k2rt_model_q4_config cfg{mock_pci,&kunlun::runtime_mutex(),K2RT_MODEL_Q4_NEOX,0};
    k2rt_model_q4_token first{}, second{}, none{};
    auto wrong = cfg; ++wrong.expected_pci;
    assert(api.attach(&shape,&wrong,&packed,weight_bytes,nullptr,&none) == K2RT_OWNER && !none.id);
    wrong = cfg; wrong.common_runtime = nullptr;
    assert(api.attach(&shape,&wrong,&packed,weight_bytes,nullptr,&none) == K2RT_OWNER);
    assert(api.attach(&shape,&cfg,&packed,weight_bytes-1,nullptr,&none) == K2RT_INVALID);
    const auto allocator_count = allocations;
    auto * native = new kunlun::CommonQ4Weight(0,shape.k,shape.n,buffer,weight_bytes,shape.name);
    assert(api.attach(&shape,&cfg,&packed,weight_bytes,native,&first) == 0 && first.id);
    void * pointer = nullptr;
    assert(api.borrow_common(&first,cfg.common_runtime,&pointer) == K2RT_INVALID);
    assert(api.attach(&shape,&cfg,&packed,weight_bytes,nullptr,&none) == K2RT_ALREADY_OWNED);
    auto alias = packed; alias.offset = 256;
    auto other_name = shape; other_name.name = "blk.0.ffn_gate.weight";
    assert(api.attach(&other_name,&cfg,&alias,weight_bytes,nullptr,&none) == K2RT_ALREADY_OWNED);
    auto duplicate_name = packed; duplicate_name.offset = weight_bytes;
    assert(api.attach(&shape,&cfg,&duplicate_name,weight_bytes,nullptr,&none) == K2RT_ALREADY_OWNED);
    assert(api.attach(&shape,&cfg,&similar,weight_bytes,nullptr,&second) == 0 && second.id != first.id);
    assert(api.upload(&first,raw.data(),raw.size()-1) == K2RT_INVALID);
    raw[1] = 0x7c;
    assert(api.upload(&first,raw.data(),raw.size()) == K2RT_INVALID);
    raw[1] = 0x3c;
    assert(api.upload(&first,raw.data(),raw.size()) == 0 && last_neox);
    assert(api.borrow_common(&first,cfg.common_runtime,&pointer) == 0 && pointer == native);
    k2rt_model_q4_state state{};
    assert(api.state(&first,&state) == 0 && state.uploads == 1 && state.written_primary_bytes == raw.size() &&
           state.route == K2RT_MODEL_Q4_V7 && state.generation == native->generation());
    std::vector<unsigned char> read(raw.size());
    assert(api.read_packed(&first,state.generation,0,read.data(),read.size()) == 0 && read == raw);
    assert(api.read_packed(&first,state.generation,raw.size(),read.data(),1) == K2RT_INVALID);
    assert(api.read_packed(&second,state.generation,0,read.data(),1) == K2RT_OWNER);
    const auto gen1 = state.generation;

    const k2rt_dense_config_v1 device{0,0,mock_pci,0,0,0,0};
    auto * input = reinterpret_cast<float *>(x.base+x.offset);
    auto * output = reinterpret_cast<float *>(y.base+y.offset);
    input[0] = 2;
    for (unsigned iter=0; iter<2; ++iter) {
        k2rt_dense_q4 * ctx = nullptr;
        assert(d.open_device(&device,&ctx) == 0);
        const k2rt_dense_weight_ref_v1 ref{nullptr,native,packed,gen1,cfg.common_runtime};
        assert(d.run_device(ctx,&ref,1,&x,&y) == 0);
        for (uint32_t j=0;j<shape.n;++j) assert(output[j] == float(2)*(int(j%15+1)-8));
        assert(d.base.close(&ctx) == 0 && !ctx && allocations == allocator_count);
        assert(api.state(&first,&state) == 0 && state.generation == gen1 && state.uploads == 1);
    }
    raw[2] ^= 1;
    assert(api.upload(&first,raw.data(),raw.size()) == 0);
    assert(api.state(&first,&state) == 0 && state.generation != gen1 && state.uploads == 2 && state.readbacks == 1);
    assert(api.read_packed(&first,gen1,0,read.data(),1) == K2RT_OWNER);
    assert(api.read_packed(&first,state.generation,0,read.data(),read.size()) == 0 && read == raw);
    const auto stale = first;
    bad_wait = true;
    assert(api.detach(&first) == K2RT_BACKEND && first.id == stale.id);
    assert(api.state(&first,&state) == 0 && state.failed == K2RT_BACKEND && state.last_sdk == 77);
    bad_wait = false;
    assert(api.detach(&first) == K2RT_BACKEND && !first.id);
    assert(api.state(&stale,&state) == K2RT_OWNER);
    assert(api.attach(&shape,&cfg,&packed,weight_bytes,nullptr,&first) == 0 && first.id != stale.id);
    fail_model_upload = true;
    assert(api.upload(&first,raw.data(),raw.size()) == K2RT_FAILED);
    fail_model_upload = false;
    assert(api.upload(&first,raw.data(),raw.size()) == K2RT_FAILED);
    assert(api.detach(&first) == K2RT_FAILED && !first.id);
    assert(api.detach(&second) == 0 && !second.id && allocations == allocator_count);
    std::free(external); external = nullptr; external_bytes = 0;
}
} // namespace

int main() {
    unsetenv("KUNLUN_HPC54_AUTO"); unsetenv("KUNLUN_PP_W4"); unsetenv("KUNLUN_PP_W8");
    k2rt_dense_q4_api_v1 api{};
    k2rt_request request{1,0,0,0,sizeof api};
    uint32_t n = 0;
    assert(k2rt_dense_q4_get_api(&request,&api,&n) == 0 && n == sizeof api);
    auto bad_version = request; bad_version.major = 2;
    assert(k2rt_dense_q4_get_api(&bad_version,&api,&n) == K2RT_VERSION && n == 0);
    const k2rt_dense_shape_v1 shape{2048,6144,"blk.0.ffn_up.weight"};
    const k2rt_dense_shape_v1 other{256,64,"blk.0.attn_k.weight"};
    k2rt_dense_plan_v1 plan{}, alternative{};
    assert(api.plan(&shape,512,&plan) == 0 && api.plan(&other,128,&alternative) == 0);
    setenv("KUNLUN_HPC54_AUTO","1",1);
    assert(api.plan(&shape,512,&plan) == K2RT_UNSUPPORTED);
    unsetenv("KUNLUN_HPC54_AUTO");
    const k2rt_dense_config_v1 cfg{0,K2RT_DENSE_Q4_GUARDS,mock_pci,0,plan.min_arena_bytes,plan.input_bytes,plan.output_bytes};
    k2rt_dense_q4 * ctx = nullptr, * duplicate = nullptr;
    auto wrong = cfg; ++wrong.expected_pci;
    assert(api.open(&wrong,&ctx) == K2RT_OWNER && !ctx && !allocation);
    selected = 1;
    assert(api.open(&cfg,&ctx) == K2RT_OWNER && !ctx && !allocation);
    selected = 0;
    assert(api.open(&cfg,&ctx) == 0 && ctx && allocations == 1 && controls == 1);
    assert(api.open(&cfg,&duplicate) == K2RT_BUSY && !duplicate);
    std::thread foreign([&]{ assert(api.run(ctx) == K2RT_OWNER); });
    foreign.join();
    k2rt_dense_weight * w = nullptr;
    std::vector<unsigned char> raw(plan.raw_q4_bytes);
    for (size_t i=0;i<raw.size();i+=18) raw[i+1]=0x3c;
    for (uint32_t j=0;j<shape.n;++j) raw[size_t(j)*(shape.k/32)*18+2]=(j%15)+1;
    raw[1] = 0x7c;
    assert(api.load(ctx,&shape,raw.data(),raw.size(),&w) == K2RT_INVALID && !w);
    raw[1] = 0x3c;
    assert(api.load(ctx,&shape,raw.data(),raw.size()-1,&w) == K2RT_INVALID && !w);
    assert(api.load(ctx,&shape,raw.data(),raw.size(),&w) == 0 && w);
    for (uint32_t rows : {1,128,512}) {
        std::vector<float> x(size_t(rows)*shape.k), y(size_t(rows)*shape.n);
        for (uint32_t i=0;i<rows;++i) x[size_t(i)*shape.k] = float(i%4 + 1);
        assert(api.stage(ctx,w,rows,x.data(),x.size()*4-4) == K2RT_INVALID);
        assert(api.stage(ctx,w,rows,x.data(),x.size()*4) == 0);
        assert(api.read(ctx,y.data(),y.size()*4) == K2RT_INVALID);
        assert(api.run(ctx) == 0 && api.read(ctx,y.data(),y.size()*4) == 0);
        for (uint32_t i=0;i<rows;++i) for (uint32_t j=0;j<shape.n;++j)
            assert(y[size_t(i)*shape.n+j] == float(i%4+1)*(int(j%15+1)-8));
    }
    k2rt_dense_stats_v1 stats{};
    assert(api.stats(ctx,&stats) == 0 && stats.arena_backings == 1 && stats.arena_live == plan.min_arena_bytes &&
           stats.weight_primary_bytes == plan.packed_weight_bytes && stats.submissions == 3);
    auto * stale = w;
    assert(api.unload(ctx,&w) == 0 && !w);
    std::vector<unsigned char> smaller(alternative.raw_q4_bytes);
    for (size_t i=0;i<smaller.size();i+=18) smaller[i+1]=0x3c;
    assert(api.load(ctx,&other,smaller.data(),smaller.size(),&w) == 0 && w != stale);
    std::vector<float> one(other.k,1), y(other.n);
    assert(api.stage(ctx,stale,1,one.data(),one.size()*4) == K2RT_INVALID);
    assert(api.stage(ctx,w,1,one.data(),one.size()*4) == 0);
    corrupt = true;
    assert(api.run(ctx) == 0 && api.read(ctx,y.data(),y.size()*4) == K2RT_FAILED);
    corrupt = false;
    assert(api.run(ctx) == K2RT_FAILED && api.close(&ctx) == 0 && !ctx && allocations == frees && !controls);

    w = nullptr;
    assert(api.open(&cfg,&ctx) == 0 && api.load(ctx,&other,smaller.data(),smaller.size(),&w) == 0);
    bad_copy_once = true;
    assert(api.stage(ctx,w,1,one.data(),one.size()*4) == K2RT_BACKEND && api.stats(ctx,&stats) == 0 && stats.last_sdk == 71);
    bad_wait = true;
    assert(api.close(&ctx) == K2RT_BACKEND && ctx && allocations == frees + 1 && controls == 1);
    bad_wait = false;
    assert(api.close(&ctx) == K2RT_BACKEND && !ctx && allocations == frees && !controls);
    bad_alloc_once = true;
    assert(api.open(&cfg,&ctx) == K2RT_BACKEND && ctx && allocations == frees && controls == 1);
    assert(api.close(&ctx) == K2RT_BACKEND && !ctx && allocations == frees && !controls);
    std::printf("PASS real Rust pool; mock XRE/Common; M=1/128/512 K=2048 N=6144; launches=%d backing_allocs=%d default_waits=%d\n",
                launches, allocations, waiting);
    k2rt_dense_q4_api_v11 next{};
    k2rt_request next_request{1,1,1,0,sizeof next};
    assert(k2rt_dense_q4_get_api(&next_request,&next,&n) == 0 && n == sizeof next && next.base.minor == 1);
    next_request.table_capacity = sizeof api;
    assert(k2rt_dense_q4_get_api(&next_request,&api,&n) == K2RT_VERSION && !n);
    next_request.minor_min = 0;
    assert(k2rt_dense_q4_get_api(&next_request,&api,&n) == 0 && n == sizeof api && api.minor == 0);
    test_device(next,shape,other,raw,smaller);
    std::puts("PASS device-borrow ABI 1.1; borrowed workspace identity, shared allocation subranges, borrowed and owned weights, rejected calls, sticky failure and close");
    k2rt_dense_q4_api_v12 root_api{};
    k2rt_request root_request{1,2,2,0,sizeof root_api};
    assert(k2rt_dense_q4_get_api(&root_request,&root_api,&n) == 0 && n == sizeof root_api && root_api.base.base.minor == 2);
    root_request.table_capacity = sizeof next;
    assert(k2rt_dense_q4_get_api(&root_request,&next,&n) == K2RT_VERSION && !n);
    root_request.minor_min = 1;
    assert(k2rt_dense_q4_get_api(&root_request,&next,&n) == 0 && n == sizeof next && next.base.minor == 1);
    test_root_pressure(root_api);
    test_root_graph(root_api,shape,raw);
    std::puts("PASS scratch-root ABI 1.2; no-fence pressure, retired bytes, stale tokens, mandatory guards, sticky errors and rooted M128 projection");
    test_model(next,shape,raw);
    std::puts("PASS model ownership; address/alias gates, same-name isolation, repack readback, two graph contexts, sticky no-retry and retained detach");
}
