#pragma once
#include <xpu/runtime.h>
#include <array>
#include <cassert>
#include <cstdint>
#include <type_traits>

namespace baidu::xpu::api {
enum { kXPU1 = 1 };
struct Context {
    XPUStream stream = nullptr;
    int clusters = 0, sdnn = 0;
    Context &dev() { return *this; }
    int type() { return kXPU1; }
    int max_ptr_size() { return 4; }
    void set_stream(XPUStream value, bool own) { assert(!own); stream = value; }
    XPUStream get_stream() { return stream; }
    int set_ncluster(int value) { clusters = value; return 0; }
    int set_nsdnn(int value) { sdnn = value; return 0; }
    int ncluster() { return clusters; }
    int nsdnn() { return sdnn; }
};
inline Context *create_context() { return new Context; }
inline void destroy_context(Context *ctx) { assert(!ctx->stream); delete ctx; }
struct Activation_t { enum { LINEAR }; explicit Activation_t(int value) { assert(value == LINEAR); } };
struct Call {
    std::array<int64_t, 3> shape;
    std::array<const void *, 6> pointers;
};
inline std::array<Call, 4> calls{};
inline unsigned count = 0, fail_at = 0;

template<class A, class W, class Y, class T>
int fc_fusion(Context *ctx, const A *x, const W *w, Y *y, int64_t m, int64_t n, int64_t k,
              bool tx, bool tw, const float *mx, const float *mw, float *my,
              int64_t ldx, int64_t ldw, int64_t ldy, float alpha, float beta,
              const float *bias, const Activation_t &) {
    static_assert(std::is_same_v<A, int8_t> && std::is_same_v<W, int8_t> &&
                  std::is_same_v<Y, float> && std::is_same_v<T, int8_t>);
    assert(ctx->stream && ctx->clusters == 1 && ctx->sdnn == 4);
    assert(!tx && tw && ldx == k && ldw == k && ldy == n && alpha == 1 && beta == 0 && !bias);
    calls.at(count++) = {{m, n, k}, {x, w, y, mx, mw, my}};
    return count == fail_at ? 77 : 0;
}
}
