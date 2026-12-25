#include "host.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr std::size_t guard_bytes = 64;
constexpr unsigned char sentinel = 0xd3;

struct Guarded {
    void *allocation;
    unsigned char *base;
    std::size_t bytes;

    explicit Guarded(std::size_t size) : allocation(nullptr), base(nullptr), bytes(size) {
        assert(posix_memalign(&allocation, 64, bytes + 2 * guard_bytes) == 0);
        std::memset(allocation, sentinel, bytes + 2 * guard_bytes);
        base = static_cast<unsigned char *>(allocation) + guard_bytes;
    }

    ~Guarded() { std::free(allocation); }
    Guarded(const Guarded &) = delete;
    Guarded &operator=(const Guarded &) = delete;

    void check() const {
        for (std::size_t i = 0; i < guard_bytes; ++i) {
            assert(static_cast<const unsigned char *>(allocation)[i] == sentinel);
            assert(base[bytes + i] == sentinel);
        }
    }

    bool contains(const void *address, std::size_t size) const {
        const auto start = reinterpret_cast<std::uintptr_t>(address);
        const auto begin = reinterpret_cast<std::uintptr_t>(base);
        return start >= begin && start - begin <= bytes && size <= bytes - (start - begin);
    }
};

struct Ledger {
    const Guarded &w, &x, &y;
    std::size_t w_size, x_size, y_size;
    std::vector<unsigned> w_packets, x_packets, y_packets;
    std::size_t calls = 0;

    Ledger(const Guarded &wbuf, const Guarded &xbuf, const Guarded &ybuf,
           std::size_t w_step, std::size_t x_step, std::size_t y_step)
        : w(wbuf), x(xbuf), y(ybuf), w_size(w_step), x_size(x_step), y_size(y_step),
          w_packets(w.bytes / w_step), x_packets(x.bytes / x_step), y_packets(y.bytes / y_step) {}

    static void count(const Guarded &buffer, const void *gm, std::size_t size,
                      std::vector<unsigned> &packets, std::size_t step) {
        assert(buffer.contains(gm, size));
        assert(reinterpret_cast<std::uintptr_t>(gm) % 64 == 0);
        const auto offset = static_cast<const unsigned char *>(gm) - buffer.base;
        assert(size == step && offset % step == 0);
        ++packets[offset / step];
    }

    static void copy(void *context, bool to_gm, void *dst, const void *src, std::size_t size) {
        auto &ledger = *static_cast<Ledger *>(context);
        if (to_gm) {
            assert(reinterpret_cast<std::uintptr_t>(src) % 64 == 0);
            count(ledger.y, dst, size, ledger.y_packets, ledger.y_size);
        } else {
            assert(reinterpret_cast<std::uintptr_t>(dst) % 64 == 0);
            if (ledger.w.contains(src, size)) count(ledger.w, src, size, ledger.w_packets, ledger.w_size);
            else count(ledger.x, src, size, ledger.x_packets, ledger.x_size);
        }
        ++ledger.calls;
        std::memcpy(dst, src, size);
    }
};

void every(const std::vector<unsigned> &observed, unsigned expected) {
    for (unsigned count : observed) assert(count == expected);
}

void launch(K2rtQuantKernel mode, unsigned n, unsigned k, unsigned t, Ledger &ledger) {
    for (unsigned c = 0; c < 4; ++c) {
        for (unsigned p = 0; p < 16; ++p) {
            k2rt_quant_host_worker(mode, ledger.w.base, ledger.x.base,
                                   reinterpret_cast<float *>(ledger.y.base), n, k, t, {4, 16, c, p},
                                   Ledger::copy, &ledger);
        }
    }
}

void prepare_weights(Guarded &w, unsigned block) {
    // binary16 +0.5 followed by a signed Q8_0 byte or two Q4_0 values.
    for (std::size_t i = 0; i < w.bytes; i += block) {
        w.base[i] = 0;
        w.base[i + 1] = 0x38;
        std::memset(w.base + i + 2, block == 34 ? 2 : 0xaa, block - 2);
    }
}

void verify_projection(K2rtQuantKernel mode, unsigned n, unsigned k, unsigned t,
                       unsigned quant, unsigned workers) {
    const unsigned block = quant == 8 ? 34 : 18;
    const unsigned w_step = 32 * block;
    const unsigned x_step = t == 1 ? 4096 : 128;
    Guarded w(n * k / 32 * block), x(t * k * sizeof(float)), y(t * n * sizeof(float));
    prepare_weights(w, block);
    float *inputs = reinterpret_cast<float *>(x.base);
    for (unsigned i = 0; i < t * k; ++i) inputs[i] = 1.0f;
    Ledger ledger(w, x, y, w_step, x_step, 64);
    launch(mode, n, k, t, ledger);
    every(ledger.w_packets, 1);
    unsigned repeats = t == 1 ? n / 16 : n / 8;
    if (t == 1 && k <= 3072 && repeats > workers) repeats = workers;
    every(ledger.x_packets, repeats);
    every(ledger.y_packets, 1);
    for (unsigned i = 0; i < t * n; ++i) assert(reinterpret_cast<const float *>(y.base)[i] == k);
    w.check();
    x.check();
    y.check();
    std::printf("{\"kind\":\"projection\",\"quant\":%u,\"workers\":%u,\"N\":%u,\"K\":%u,\"T\":%u,"
                "\"packets\":%zu,\"exact_packets_and_guards\":true}\n", quant, workers, n, k, t, ledger.calls);
}

void verify_embedding(unsigned t) {
    constexpr unsigned n = 103, k = 2048;
    const unsigned ids_bytes = t <= 16 ? 64 : 128;
    Guarded w(n * k / 32 * 34), x(ids_bytes), y(t * k * sizeof(float));
    prepare_weights(w, 34);
    int *ids = reinterpret_cast<int *>(x.base);
    for (unsigned i = 0; i < t; ++i) ids[i] = i % 2 == 0 ? n - 1 : 0;
    for (unsigned i = t; i < ids_bytes / sizeof(int); ++i) ids[i] = -1;
    Ledger ledger(w, x, y, 1088, ids_bytes, 4096);
    launch(K2rtQuantKernel::Embed8, n, k, t, ledger);
    for (unsigned row = 0; row < n; ++row) {
        const unsigned expected = row == n - 1 ? (t + 1) / 2 : row == 0 ? t / 2 : 0;
        for (unsigned tile = 0; tile < 2; ++tile) assert(ledger.w_packets[2 * row + tile] == expected);
    }
    every(ledger.x_packets, t < 16 ? t : 16);
    every(ledger.y_packets, 1);
    for (unsigned i = 0; i < t * k; ++i) assert(reinterpret_cast<const float *>(y.base)[i] == 1.0f);
    w.check();
    x.check();
    y.check();
    std::printf("{\"kind\":\"embedding\",\"N\":%u,\"K\":%u,\"T\":%u,"
                "\"packets\":%zu,\"exact_packets_and_guards\":true}\n", n, k, t, ledger.calls);

    for (int bad : {-1, static_cast<int>(n)}) {
        Ledger reject(w, x, y, 1088, ids_bytes, 4096);
        ids[t - 1] = bad;
        launch(K2rtQuantKernel::Embed8, n, k, t, reject);
        every(reject.w_packets, 0);
        every(reject.y_packets, 0);
        every(reject.x_packets, t < 16 ? t : 16);
    }
}

void verify_invalid() {
    Guarded w(1088), x(4096), y(64);
    Ledger ledger(w, x, y, 1088, 4096, 64);
    for (auto mode : {K2rtQuantKernel::Gemv8, K2rtQuantKernel::Gemm8, K2rtQuantKernel::Gemv4,
                      K2rtQuantKernel::Gemm4, K2rtQuantKernel::Gemv8Full, K2rtQuantKernel::Gemm8Full}) {
        const unsigned good_t = mode == K2rtQuantKernel::Gemv8 || mode == K2rtQuantKernel::Gemv4 ||
                                mode == K2rtQuantKernel::Gemv8Full ? 1 : 2;
        for (unsigned bad : {0u, 15u, 131072u, 0xffffffffu}) launch(mode, bad, 1024, good_t, ledger);
        for (unsigned bad : {0u, 32u, 6145u, 7168u}) launch(mode, 16, bad, good_t, ledger);
        for (unsigned bad : {0u, 29u, 0xffffffffu}) launch(mode, 16, 1024, bad, ledger);
        launch(mode, 16, 1024, good_t == 1 ? 2 : 1, ledger);
        for (auto geometry : {K2rtQuantGeometry{3, 16, 0, 0}, {4, 4, 0, 0}, {4, 16, 4, 0}, {4, 16, 0, 16}}) {
            k2rt_quant_host_worker(mode, w.base, x.base, reinterpret_cast<float *>(y.base),
                                   16, 1024, good_t, geometry, Ledger::copy, &ledger);
        }
    }
    for (unsigned bad : {0u, 130561u, 0xffffffffu}) launch(K2rtQuantKernel::Embed8, bad, 1024, 1, ledger);
    for (unsigned bad : {0u, 32u, 6145u}) launch(K2rtQuantKernel::Embed8, 16, bad, 1, ledger);
    for (unsigned bad : {0u, 29u, 0xffffffffu}) launch(K2rtQuantKernel::Embed8, 16, 1024, bad, ledger);
    assert(ledger.calls == 0);
    std::puts("{\"kind\":\"invalid\",\"bad_shapes_and_geometry_zero_packets\":true,"
              "\"negative_and_out_of_range_ids_no_weight_or_output_packets\":true}");
}

}

int main() {
    verify_embedding(1);
    verify_embedding(16);
    verify_embedding(28);
    verify_projection(K2rtQuantKernel::Gemv8, 272, 2048, 1, 8, 16);
    verify_projection(K2rtQuantKernel::Gemv8, 272, 6144, 1, 8, 16);
    verify_projection(K2rtQuantKernel::Gemm8, 272, 2048, 28, 8, 16);
    verify_projection(K2rtQuantKernel::Gemv8Full, 1040, 2048, 1, 8, 64);
    verify_projection(K2rtQuantKernel::Gemm8Full, 1040, 1024, 2, 8, 64);
    verify_projection(K2rtQuantKernel::Gemv4, 272, 3072, 1, 4, 16);
    verify_projection(K2rtQuantKernel::Gemm4, 272, 2048, 3, 4, 16);
    verify_invalid();
}
