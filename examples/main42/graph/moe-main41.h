#pragma once

#include "abi41.h"
#include "ggml-backend.h"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>

namespace k2rt_main41 {

constexpr uint32_t width = 2048;
constexpr uint32_t slots = 8;
constexpr uint32_t experts = 256;
constexpr uint32_t layers = 40;
using Clock = std::chrono::steady_clock;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

inline long long elapsed_us(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count();
}

inline void require(bool condition, const char * message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

enum class AddedType { none, iq2_s, iq3_xxs };

struct Config {
    std::array<bool, layers> selected{};
    std::array<AddedType, layers> added_types{};
    bool rowwise = false;
    std::string library;
    std::string path;
};

inline const Config & config() {
    static const Config result = [] {
        Config value;
        const char * list = std::getenv("K2RT41_LAYERS");
        const char * library = std::getenv("K2RT41_LIB");
        const char * path = std::getenv("K2RT41_CONFIG");
        const char * rowwise = std::getenv("K2RT41_ROWWISE");
        require(!rowwise || std::strcmp(rowwise, "0") == 0 || std::strcmp(rowwise, "1") == 0,
                "K2RT41_ROWWISE must be 0 or 1");
        value.rowwise = rowwise && rowwise[0] == '1';
        const char * added = std::getenv("K2RT42_LAYER_TYPES");
        if (!list && !library && !path && !value.rowwise && !added) {
            return value;
        }
        require(list && *list && library && library[0] == '/' && library[1] &&
                path && path[0] == '/' && path[1],
                "set K2RT41_LAYERS, absolute K2RT41_LIB and absolute K2RT41_CONFIG together");
        value.library = library;
        value.path = path;
        for (;;) {
            uint32_t layer = 0;
            require(*list >= '0' && *list <= '9', "invalid layer list");
            do {
                layer = 10 * layer + static_cast<uint32_t>(*list++ - '0');
                require(layer < layers, "layer outside Qwen4Exp range");
            } while (*list >= '0' && *list <= '9');
            require(!value.selected[layer], "duplicate layer");
            value.selected[layer] = true;
            if (*list == '\0') {
                break;
            }
            require(*list++ == ',', "expected comma-separated layer indices");
        }
        // Each addition must be both selected by the legacy layer list and
        // identified by the exact tensor family of the provider's implementation.
        if (added) {
            for (;;) {
                uint32_t layer = 0;
                require(*added >= '0' && *added <= '9', "invalid MAIN42 layer list");
                do {
                    layer = 10 * layer + static_cast<uint32_t>(*added++ - '0');
                    require(layer < layers, "MAIN42 layer outside Qwen4Exp range");
                } while (*added >= '0' && *added <= '9');
                require(*added++ == ':' && value.selected[layer] && value.added_types[layer] == AddedType::none,
                        "MAIN42 layer must be selected once with its tensor family");
                if ((layer == 3 || layer == 28) && std::strncmp(added, "iq2_s", 5) == 0) {
                    value.added_types[layer] = AddedType::iq2_s;
                    added += 5;
                } else if (layer == 37 && std::strncmp(added, "iq3_xxs", 7) == 0) {
                    value.added_types[layer] = AddedType::iq3_xxs;
                    added += 7;
                } else {
                    require(false, "unqualified MAIN42 layer or tensor family");
                }
                if (*added == '\0') {
                    break;
                }
                require(*added++ == ',', "expected comma-separated layer:family entries");
            }
        }
        return value;
    }();
    return result;
}

class Runtime {
    void * library_ = nullptr;
    void * session_ = nullptr;
    decltype(&k2rt41_open_v1) open_ = nullptr;
    decltype(&k2rt41_top8_v1) top8_ = nullptr;
    decltype(&k2rt41_close_v1) close_ = nullptr;
    std::mutex mutex_;
    unsigned long long calls_ = 0;
    unsigned long long completed_ = 0;
    long long total_abi_us_ = 0;

    template<class Function>
    Function symbol(const char * name) {
        dlerror();
        auto * address = dlsym(library_, name);
        if (const char * error = dlerror()) {
            throw std::runtime_error(error);
        }
        require(address, "ABI symbol resolved to a null address");
        return reinterpret_cast<Function>(address);
    }

public:
    ~Runtime() { finish(); }

    void prepare() {
        const std::lock_guard<std::mutex> lock(mutex_);
        if (config().library.empty() || library_) {
            return;
        }
        library_ = dlopen(config().library.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!library_) {
            throw std::runtime_error(dlerror());
        }
        try {
            open_ = symbol<decltype(open_)>("k2rt41_open_v1");
            top8_ = symbol<decltype(top8_)>("k2rt41_top8_v1");
            close_ = symbol<decltype(close_)>("k2rt41_close_v1");
        } catch (...) {
            dlclose(library_);
            library_ = nullptr;
            throw;
        }
        std::fprintf(stderr, "K2RT41 event=abi_ready\n");
    }

    void compute(uint32_t layer, const int32_t * ids, const float * coefficients,
                 const float * x, float * y) {
        prepare();
        const std::lock_guard<std::mutex> lock(mutex_);
        require(library_ != nullptr, "provider is not enabled");
        if (!session_) {
            const auto start = Clock::now();
            const int status = open_(config().path.c_str(), &session_);
            std::fprintf(stderr, "K2RT41 event=open status=%d wall_us=%lld\n", status, elapsed_us(start));
            require(status == 0 && session_ != nullptr, "provider open failed");
        }
        const auto seq = calls_++;
        const auto start = Clock::now();
        const int status = top8_(session_, layer, ids, coefficients, x, y);
        const auto us = elapsed_us(start);
        total_abi_us_ += us;
        bool valid = status == 0;
        for (size_t i = 0; valid && i < width; ++i) {
            valid = std::isfinite(y[i]);
        }
        completed_ += valid;
        std::fprintf(stderr, "K2RT41 event=top8 seq=%llu layer=%u status=%d valid=%u abi_us=%lld\n",
                     seq, layer, status, unsigned(valid), us);
        require(status == 0, "provider rejected Top8");
        require(valid, "provider did not write 2048 finite output values");
    }

    int finish() {
        const std::lock_guard<std::mutex> lock(mutex_);
        if (!library_) {
            return 0;
        }
        int status = 0;
        if (session_) {
            const auto start = Clock::now();
            status = close_(session_);
            session_ = nullptr;
            std::fprintf(stderr, "K2RT41 event=close status=%d wall_us=%lld\n", status, elapsed_us(start));
        }
        std::fprintf(stderr, "K2RT41 event=summary attempted=%llu completed=%llu failed=%llu abi_us=%lld\n",
                     calls_, completed_, calls_ - completed_, total_abi_us_);
        // Do not unload a provider that has reported failed retirement.
        if (status == 0) {
            dlclose(library_);
        }
        library_ = nullptr;
        calls_ = completed_ = 0;
        total_abi_us_ = 0;
        return status;
    }
};

inline Runtime & runtime() {
    static Runtime instance;
    return instance;
}

inline void startup() {
    try {
        if (!config().library.empty()) {
            runtime().prepare();
        }
    } catch (const std::exception & error) {
        GGML_ABORT("K2RT41 startup: %s", error.what());
    }
}

inline bool selected(int layer) {
    try {
        return layer >= 0 && layer < static_cast<int>(layers) && config().selected[layer];
    } catch (const std::exception & error) {
        GGML_ABORT("K2RT41 startup: %s", error.what());
    }
}

inline bool enabled() {
    startup();
    return !config().library.empty();
}

inline void shutdown() {
    if (!config().library.empty() && runtime().finish() != 0) {
        GGML_ABORT("K2RT41 shutdown: provider retirement failed");
    }
}

inline void * layer_arg(int layer) {
    return reinterpret_cast<void *>(static_cast<uintptr_t>(layer + 1));
}

inline bool host_contiguous(const ggml_tensor * tensor, enum ggml_type type,
                            int64_t first, int64_t second) {
    return tensor && tensor->data && tensor->type == type && tensor->ne[0] == first &&
           tensor->ne[1] == second && tensor->ne[2] == 1 && tensor->ne[3] == 1 &&
           ggml_is_contiguous(tensor) && tensor->buffer && ggml_backend_buffer_is_host(tensor->buffer);
}

inline void validate_input(const std::array<int32_t, slots> & ids,
                           const std::array<float, slots> & coefficients,
                           const std::array<float, width> & x, uint32_t layer) {
    std::array<bool, experts> seen{};
    double coefficient_sum = 0;
    for (size_t i = 0; i < slots; ++i) {
        const auto id = ids[i];
        require(id >= 0 && id < static_cast<int32_t>(experts) && !seen[id], "invalid or duplicate expert id");
        seen[id] = true;
        const auto coefficient = coefficients[i];
        require(std::isfinite(coefficient) && coefficient >= 0.0f && coefficient <= 1.0f,
                "invalid expert coefficient");
        coefficient_sum += coefficient;
    }
    require(std::fabs(coefficient_sum - 1.0) <= 1e-4, "expert coefficients do not sum to one");
    const bool limited_domain = config().added_types[layer] != AddedType::none;
    for (const float entry : x) {
        require(std::isfinite(entry), "nonfinite activation");
        if (limited_domain && entry != 0.0f) {
            const float magnitude = std::fabs(entry);
            require(magnitude >= 0x1p-40f && magnitude <= 0x1p64f, "MAIN42 activation exceeds provider domain");
        }
    }
}

inline void run(ggml_tensor * dst, int ith, int nth, void * userdata) {
    if (ith != 0) {
        return;
    }
    const auto layer = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(userdata) - 1);
    try {
        require(nth > 0 && layer < layers && selected(layer), "invalid callback arguments");
        require(host_contiguous(dst, GGML_TYPE_F32, width, 1), "invalid output layout or residency");
        require(host_contiguous(dst->src[0], GGML_TYPE_F32, width, 1) &&
                host_contiguous(dst->src[1], GGML_TYPE_I32, slots, 1) &&
                host_contiguous(dst->src[2], GGML_TYPE_F32, 1, slots),
                "invalid activation or routing layout or residency");
        std::array<float, width> x;
        std::array<int32_t, slots> ids;
        std::array<float, slots> coefficients;
        ggml_backend_tensor_get(dst->src[0], x.data(), 0, sizeof(x));
        ggml_backend_tensor_get(dst->src[1], ids.data(), 0, sizeof(ids));
        ggml_backend_tensor_get(dst->src[2], coefficients.data(), 0, sizeof(coefficients));

        validate_input(ids, coefficients, x, layer);

        std::array<float, width> y;
        y.fill(std::numeric_limits<float>::quiet_NaN());
        runtime().compute(layer, ids.data(), coefficients.data(), x.data(), y.data());
        ggml_backend_tensor_set(dst, y.data(), 0, sizeof(y));
    } catch (const std::exception & error) {
        const int close_status = runtime().finish();
        GGML_ABORT("K2RT41 callback layer=%u close_status=%d: %s", layer, close_status, error.what());
    }
}

} // namespace k2rt_main41
