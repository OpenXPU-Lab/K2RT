#pragma once

#include <cstdint>
#include <xpu/runtime.h>

namespace baidu::xpu::api {
constexpr int kXPU1 = 1;
struct Activation_t { enum Type { LINEAR }; explicit Activation_t(Type) {} };
struct Context {
    XPUStream stream = nullptr;
    int clusters = 0, sdnn = 0;
    void set_stream(XPUStream value, bool) { stream = value; }
    XPUStream get_stream() const { return stream; }
    const Context &dev() const { return *this; }
    int type() const { return kXPU1; }
    int max_ptr_size() const { return 4; }
    int set_ncluster(int value) { clusters = value; return 0; }
    int set_nsdnn(int value) { sdnn = value; return 0; }
    int ncluster() const { return clusters; }
    int nsdnn() const { return sdnn; }
};
Context *create_context();
void destroy_context(Context *ctx);
template<class A, class W, class Y, class>
int fc_fusion(Context *, const A *, const W *, Y *, int, int, int, bool, bool,
              const float *, const float *, float *, int, int, int, float, float,
              const float *, const Activation_t &);
}  // namespace baidu::xpu::api
