// Process-local diagnostics for the frozen original XRE/XDNN path.
#include <xpu/runtime.h>
#include <dlfcn.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
constexpr size_t max_words = 29;

struct Capture {
    std::array<uint32_t, max_words> words{};
    uint32_t mask = 0;
    unsigned launches = 0;
    int clusters = -1;
    int cores = -1;
    bool other_args = false;
};

thread_local Capture capture;

template<class Fn> Fn original(const char *name) {
    const auto address = dlsym(RTLD_NEXT, name);
    if (!address) {
        std::fprintf(stderr, "float_trace missing original %s\n", name);
        std::_Exit(4);
    }
    return reinterpret_cast<Fn>(address);
}
}

extern "C" int xpu_launch_argument_set(const void *arg, size_t size, size_t offset) {
    static const auto function = original<decltype(&xpu_launch_argument_set)>("xpu_launch_argument_set");
    const int rc = function(arg, size, offset);
    if (rc) return rc;
    if (size % 4 || offset % 4 || offset > max_words * 4 || size > max_words * 4 - offset) {
        capture.other_args = true;
        return rc;
    }
    for (size_t i = 0; i < size; i += sizeof(uint32_t)) {
        const size_t index = (offset + i) / sizeof(uint32_t);
        std::memcpy(&capture.words[index], static_cast<const char *>(arg) + i, sizeof(uint32_t));
        capture.mask |= uint32_t{1} << index;
    }
    return rc;
}

extern "C" int xpu_launch_config(int clusters, int cores, XPUStream stream) {
    static const auto function = original<decltype(&xpu_launch_config)>("xpu_launch_config");
    const int rc = function(clusters, cores, stream);
    if (!rc) {
        capture.clusters = clusters;
        capture.cores = cores;
    }
    return rc;
}

extern "C" int xpu_launch_async(XPUFunc kernel) {
    static const auto function = original<decltype(&xpu_launch_async)>("xpu_launch_async");
    const int rc = function(kernel);
    Dl_info info{};
    const bool mapped = dladdr(kernel, &info) && info.dli_fname && info.dli_fbase;
    const bool original_xdnn = mapped && std::strstr(info.dli_fname, "/xdnn/so/libxpuapi.so");
    const uint64_t offset = mapped ? reinterpret_cast<uintptr_t>(kernel) - reinterpret_cast<uintptr_t>(info.dli_fbase) : 0;
    std::printf("{\"event\":\"float_trace_launch\",\"sequence\":%u,\"xdnn\":%s,\"descriptor_va\":%llu,"
                "\"clusters\":%d,\"cores\":%d,\"rc\":%d,\"other_args\":%s,\"args\":[",
                capture.launches++, original_xdnn ? "true" : "false", static_cast<unsigned long long>(offset),
                capture.clusters, capture.cores, rc, capture.other_args ? "true" : "false");
    bool separator = false;
    for (size_t i = 0; i < capture.words.size(); ++i) {
        if (!(capture.mask & (uint32_t{1} << i))) continue;
        std::printf("%s[%zu,%u]", separator ? "," : "", i, capture.words[i]);
        separator = true;
    }
    std::puts("]}");
    capture.mask = 0;
    capture.other_args = false;
    return rc;
}
