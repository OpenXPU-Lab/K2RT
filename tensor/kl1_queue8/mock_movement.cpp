#include <xpu/xdnn.h>

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>

namespace {
std::function<void()> pending;
int selected = -1, stream_token;
bool fault(const char *name) {
    const char *value = std::getenv("K2RT_QUEUE8_MOVEMENT_FAULT");
    return value && !std::strcmp(value, name);
}
}  // namespace

namespace baidu::xpu::api {
Context *create_context() { return new Context; }
void destroy_context(Context *ctx) { assert(!pending); delete ctx; }

template<>
int fc_fusion<int8_t, int8_t, float, int8_t>(Context *ctx, const int8_t *a, const int8_t *w, float *y,
                                            int m, int n, int k, bool at, bool wt, const float *amax,
                                            const float *wmax, float *ymax, int lda, int ldw, int ldy,
                                            float alpha, float beta, const float *bias, const Activation_t &) {
    assert(!pending && ctx->get_stream() == &stream_token && !at && wt && lda == k && ldw == k && ldy == n &&
           alpha == 1 && beta == 0 && !bias && *amax == 127 && *wmax == 127);
    pending = [=] {
        int dot[29][31]{};
        for (int i = 0; i < 29; ++i) for (int j = 0; j < 31; ++j) for (int t = 0; t < k; ++t)
            dot[i][j] += a[i*k+t] * w[j*k+t];
        for (int i = 0; i < m; ++i) for (int j = 0; j < n; ++j) y[i*n+j] = dot[i%29][j%31];
        std::fill_n(ymax, 4, 1.0f);
        if (fault("output")) ++y[0];
    };
    return fault("submit") ? -11 : 0;
}
}  // namespace baidu::xpu::api

int xpu_device_count(int *out) { *out = 2; return 0; }
int xpu_current_device(int *out) { *out = selected; return 0; }
int xpu_set_device(int pd) { selected = pd; return 0; }
int xpu_device_get_attr(uint64_t *out, XPUDeviceAttr which, int pd) {
    assert(pd == selected);
    *out = which == XPUATTR_PCI_ADDRESS ? 0x100 : 0;
    return 0;
}
int xpu_stream_create(XPUStream *out) { *out = &stream_token; return 0; }
int xpu_stream_destroy(XPUStream stream) { assert(stream == &stream_token && !pending); return 0; }
int xpu_malloc(void **out, uint64_t bytes, XPUMemoryKind kind) {
    assert(kind == XPU_MEM_MAIN);
    *out = std::aligned_alloc(64, (bytes + 63) & ~uint64_t{63});
    return *out ? 0 : -12;
}
int xpu_free(void *p) {
    assert(!pending);
    std::fputs("mock free\n", stderr);
    std::free(p);
    return 0;
}
int xpu_memcpy(void *dst, const void *src, uint64_t bytes, XPUMemcpyKind kind) {
    if (pending) std::fputs("mock move while FC pending\n", stderr);
    if (pending && fault("transfer")) return -13;
    std::memcpy(dst, src, bytes);
    if (kind == XPU_DEVICE_TO_HOST && bytes % 512 == 0 && pending && fault("copy-output"))
        *static_cast<unsigned char *>(dst) ^= 1;
    return 0;
}
int xpu_wait(XPUStream stream) {
    if (stream) {
        assert(stream == &stream_token && pending);
        if (fault("wait")) return -14;
        pending();
        pending = {};
    }
    return 0;
}
