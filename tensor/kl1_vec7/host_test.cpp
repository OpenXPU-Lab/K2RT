#include "../kl1_encoder/contract.h"
#include "../kl1_encoder/host.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>

using namespace k2rt_matrix;
HostGeometry geometry;
HostTraffic traffic;
std::vector<HostRegion> readable, writable;

extern "C" {
void host_scan(const float *, unsigned *, unsigned);
void host_vec_scan(const float *, unsigned *, unsigned);
void host_control(const float *, const unsigned *, unsigned char *, unsigned char *, unsigned char *, void *,
                  unsigned, unsigned, unsigned);
void host_vec(const float *, const unsigned *, unsigned char *, unsigned char *, unsigned char *, void *,
              unsigned, unsigned, unsigned);
#ifdef K2RT_HOST_FIX
void host_fix(const float *, const unsigned *, unsigned char *, unsigned char *, unsigned char *, void *,
              unsigned, unsigned, unsigned);
#endif
void host_short(const float *, unsigned char *, unsigned char *, unsigned char *, void *, unsigned, unsigned);
}

template <typename T> struct Buffer {
    std::unique_ptr<T, decltype(&std::free)> base;
    const size_t count, bytes;
    explicit Buffer(size_t n)
        : base(static_cast<T *>(std::aligned_alloc(64, n * sizeof(T) + 128)), std::free), count(n), bytes(n * sizeof(T)) {
        assert(base && bytes % 64 == 0);
        std::memset(base.get(), 0xa9, bytes + 128);
    }
    T *data() const { return base.get() + 64 / sizeof(T); }
    HostRegion view() const { return {data(), bytes}; }
    void guards() const {
        const auto *b = reinterpret_cast<const unsigned char *>(base.get());
        for (size_t i = 0; i < 64; ++i) assert(b[i] == 0xa9 && b[64 + bytes + i] == 0xa9);
    }
};

template <typename F> HostTraffic execute(F function) {
    traffic = {};
    for (unsigned id = 0; id < workers; ++id) {
        geometry = {id / cores, id % cores, clusters, cores};
        function();
    }
    return traffic;
}

struct Shape { unsigned m, k, physical; };
enum class Fixture { random, ties, extremes, invalid, zero, low, tiny, subnormal };

void seed_input(Buffer<float> &x, Fixture kind) {
    uint32_t state = 0x19989ceeU;
    const float limit = kind == Fixture::extremes ? 0x1p126f : kind == Fixture::low ? 0x1p-102f :
                        kind == Fixture::tiny ? 0x1p-106f : kind == Fixture::subnormal ? 0x1p-127f : 127.f;
    for (size_t i = 0; i < x.count; ++i) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        const float value = (float(int(state & 0x000fffff) - 0x00080000) * (1.f / 524288.f)) * limit;
        float result = value;
        if (kind == Fixture::ties) {
            const float tie = float((i / 6) % 127) + 0.5f;
            const float near = i % 3 == 0 ? tie : std::nextafter(tie, i % 3 == 1 ? 0.f : 256.f);
            result = i % 6 < 3 ? near : -near;
        } else if (kind == Fixture::zero) {
            result = i % 2 ? 0.f : -0.f;
        }
        x.data()[i] = result;
    }
    if (kind != Fixture::zero) x.data()[x.count - 1] = limit;
    if (kind == Fixture::invalid) x.data()[x.count - 1] = std::numeric_limits<float>::quiet_NaN();
    if (kind == Fixture::low || kind == Fixture::tiny || kind == Fixture::subnormal)
        x.data()[x.count - 2] = std::numeric_limits<float>::denorm_min();
}

struct Output {
    Buffer<unsigned char> high, low, third, meta{256};
    explicit Output(size_t count) : high(count), low(count), third(count) {}
    void same_as(const Output &other) const {
        const Buffer<unsigned char> *a[]{&high, &low, &third, &meta};
        const Buffer<unsigned char> *b[]{&other.high, &other.low, &other.third, &other.meta};
        for (unsigned i = 0; i < 4; ++i) {
            a[i]->guards();
            b[i]->guards();
            for (size_t j = 0; j < a[i]->bytes; ++j) {
                if (a[i]->data()[j] == b[i]->data()[j]) continue;
                std::fprintf(stderr, "first plane=%u byte=%zu actual=%d expected=%d\n", i, j,
                             int(a[i]->data()[j]), int(b[i]->data()[j]));
                std::abort();
            }
        }
    }
    void use() const { writable = {high.view(), low.view(), third.view(), meta.view()}; }
};

int main() {
    const Shape shapes[]{{1, 64, 1}, {1, 2048, 1}, {1, 2048, 32}, {1, 6144, 1},
                         {3, 64, 32}, {28, 2048, 32}, {28, 8192, 32}, {32, 16384, 32}};
    const Fixture inputs[]{Fixture::random, Fixture::ties, Fixture::extremes,
                           Fixture::invalid, Fixture::zero, Fixture::low, Fixture::tiny, Fixture::subnormal};
    for (const auto s : shapes) for (const auto kind : inputs) {
        Buffer<float> x(s.m * s.k);
        Buffer<unsigned> partials(partial_bytes / sizeof(unsigned));
        Buffer<unsigned> vec_partials(partial_bytes / sizeof(unsigned));
        seed_input(x, kind);
        readable = {x.view()};
        writable = {partials.view()};
        const auto scan_dma = execute([&] { host_scan(x.data(), partials.data(), s.m * s.k); });
        writable = {vec_partials.view()};
        const auto vec_scan_dma = execute([&] { host_vec_scan(x.data(), vec_partials.data(), s.m * s.k); });
        assert(std::memcmp(partials.data(), vec_partials.data(), partials.bytes) == 0);
        readable = {x.view(), partials.view()};
        Output control(s.physical * s.k), vec(s.physical * s.k);
        control.use();
        const auto control_dma = execute([&] {
            host_control(x.data(), partials.data(), control.high.data(), control.low.data(), control.third.data(),
                         control.meta.data(), s.k, s.m, s.physical);
        });
        vec.use();
        readable = {x.view(), vec_partials.view()};
        const auto vector_dma = execute([&] {
            host_vec(x.data(), vec_partials.data(), vec.high.data(), vec.low.data(), vec.third.data(), vec.meta.data(),
                     s.k, s.m, s.physical);
        });
        vec.same_as(control);
#ifdef K2RT_HOST_FIX
        Output fixed(s.physical * s.k);
        fixed.use();
        execute([&] {
            host_fix(x.data(), vec_partials.data(), fixed.high.data(), fixed.low.data(), fixed.third.data(),
                     fixed.meta.data(), s.k, s.m, s.physical);
        });
        fixed.same_as(control);
#endif
        size_t short_read = 0;
        if (s.m == 1 && s.k <= short_k) {
            Output once(s.physical * s.k);
            readable = {x.view()};
            once.use();
            short_read = execute([&] {
                host_short(x.data(), once.high.data(), once.low.data(), once.third.data(), once.meta.data(),
                           s.k, s.physical);
            }).read_bytes;
            once.same_as(control);
        }
        x.guards();
        partials.guards();
        vec_partials.guards();
        std::printf("vec7_host_pass m=%u k=%u physical=%u fixture=%u bytes=%zu control_hbm_read=%zu vec_hbm_read=%zu short_hbm_read=%zu\n",
                    s.m, s.k, s.physical, unsigned(kind), 3 * vec.high.bytes + vec.meta.bytes,
                    scan_dma.read_bytes + control_dma.read_bytes, vec_scan_dma.read_bytes + vector_dma.read_bytes, short_read);
    }
}
