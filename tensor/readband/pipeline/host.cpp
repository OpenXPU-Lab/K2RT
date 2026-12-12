#include "shape.h"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {
template<class T> struct Guarded {
    std::vector<T> storage;
    T *const data;
    const size_t size;
    const T before, after;

    Guarded(size_t n, T pre, T post)
        : storage(n + 1056),
          data(reinterpret_cast<T*>((reinterpret_cast<uintptr_t>(storage.data() + 16) + 4095) & ~uintptr_t{4095})),
          size(n), before(pre), after(post) {
        std::fill_n(data - 16, 16, before);
        std::fill_n(data + size, 16, after);
    }

    void check() const {
        assert(std::all_of(data - 16, data, [this](T v) { return v == before; }));
        assert(std::all_of(data + size, data + size + 16, [this](T v) { return v == after; }));
    }
};

struct Protocol {
    const unsigned *weights, *vector;
    int *output;
    unsigned slots;
    bool split;
    const unsigned *first = nullptr, *second = nullptr, *x = nullptr;
    const unsigned *pending_source = nullptr;
    unsigned *pending_target = nullptr;
    int configured_high = 0;
    unsigned reads = 0, writes = 0, active = 0;
    uint64_t weight_reads = 0, vector_reads = 0, output_writes = 0, split_reads = 0, split_fences = 0;
};

Protocol *protocol = nullptr;
unsigned cluster, core, geometry;

unsigned cluster_id() { return cluster; }
unsigned core_id() { return core; }
unsigned core_num() { return geometry; }

void check_read(const unsigned *src, unsigned *dst, size_t bytes) {
    auto &p = *protocol;
    assert(cluster < 4 && core < 4 && geometry == 16);
    assert(reinterpret_cast<uintptr_t>(dst) % 64 == 0);
    assert((reinterpret_cast<uintptr_t>(src) & UINT32_MAX) <= (UINT64_C(1) << 32) - bytes);
    assert(!p.pending_source);
    if (src == p.vector) {
        assert(bytes == cols && p.x == nullptr && p.reads == 0 && p.writes == 0);
        p.x = dst;
        ++p.vector_reads;
    } else {
        const unsigned part = p.reads % 2;
        const unsigned row = p.active * rows_per_write + p.writes * active_workers * rows_per_write
            + (p.reads / 2) % rows_per_write;
        assert(p.x && p.reads / (2 * rows_per_write) == p.writes && row < rows);
        assert(bytes == bytes_per_tile && src == p.weights + row * words_per_row + part * words_per_tile);
        const unsigned *&slot = (part == 0 || p.slots == 1) ? p.first : p.second;
        if (slot == nullptr) slot = dst;
        assert(dst == slot && dst != p.x);
        assert(p.slots == 1 || p.first != p.second);
        ++p.reads;
        ++p.weight_reads;
    }
}

void gm_lm(const unsigned *src, unsigned *dst, size_t bytes) {
    check_read(src, dst, bytes);
    std::memcpy(dst, src, bytes);
}

int highptr(const unsigned *src) { return static_cast<int>(reinterpret_cast<uintptr_t>(src) >> 32); }

void cfg_haddr(int high) {
    assert(!protocol->pending_source);
    protocol->configured_high = high;
}

void gm_lm_async(const unsigned *src, unsigned *dst, size_t bytes) {
    auto &p = *protocol;
    assert(p.split && p.reads % 2 == 1 && p.configured_high == highptr(src));
    check_read(src, dst, bytes);
    assert(dst == p.second && dst != p.first && bytes == bytes_per_tile);
    p.pending_source = src;
    p.pending_target = dst;
    std::fill_n(dst, bytes / sizeof(unsigned), 0x9afd5a28u);
    ++p.split_reads;
}

void mfence() {
    auto &p = *protocol;
    assert(p.split && p.pending_source && p.pending_target);
    std::memcpy(p.pending_target, p.pending_source, bytes_per_tile);
    p.pending_source = nullptr;
    p.pending_target = nullptr;
    ++p.split_fences;
}

void lm_gm(const int *src, int *dst, size_t bytes) {
    auto &p = *protocol;
    assert(!p.pending_source);
    const unsigned row = p.active * rows_per_write + p.writes * active_workers * rows_per_write;
    assert(bytes == 64 && reinterpret_cast<uintptr_t>(src) % 64 == 0);
    assert((reinterpret_cast<uintptr_t>(dst) & UINT32_MAX) <= (UINT64_C(1) << 32) - bytes);
    assert(row < rows && dst == p.output + row);
    assert(p.reads == (p.writes + 1) * rows_per_write * 2);
    ++p.writes;
    ++p.output_writes;
    std::memcpy(dst, src, bytes);
}
} // namespace

#define K2RT_HOST_TRANSPORT
#define __device__
#define __global__
#define __local__
#define _global_ptr_
#define GM2LM gm_lm
#define LM2GM lm_gm
#define ENTRY host_gemv_s1
#define SLOTS 1
namespace single {
#include "gemv.xpu"
}
#undef ENTRY
#undef SLOTS
#define ENTRY host_gemv_s2
#define SLOTS 2
namespace dual {
#include "gemv.xpu"
}
#undef ENTRY
#undef SPLIT
#define ENTRY host_gemv_split
#define SPLIT 1
#define GM2LM_ASYNC gm_lm_async
namespace split {
#include "gemv.xpu"
}

namespace {
using Kernel = void (*)(const unsigned*, const unsigned*, int*);
constexpr size_t weight_words = size_t{rows} * words_per_row;

void fill(unsigned *dest, size_t size, uint32_t &seed) {
    for (size_t i = 0; i < size; ++i) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        dest[i] = seed;
    }
    dest[0] = 0x807fff00;
}

int sign_extend(unsigned char x) { return x < 128 ? x : static_cast<int>(x) - 256; }

std::vector<int> reference(const unsigned *weights, const unsigned *vector) {
    const auto *w = reinterpret_cast<const unsigned char*>(weights);
    const auto *x = reinterpret_cast<const unsigned char*>(vector);
    std::vector<int> result(rows);
    for (size_t j = 0; j < rows; ++j) {
        int sum = 0;
        for (size_t k = 0; k < cols; ++k)
            sum += sign_extend(w[j * cols + k]) * sign_extend(x[k]);
        result[j] = sum;
    }
    return result;
}

void save(const std::string &path, const int *data) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(reinterpret_cast<const char*>(data), rows * sizeof(int));
    assert(file.good());
}

void execute(Kernel kernel, Protocol &p) {
    constexpr int poison = 0x12345678;
    std::fill_n(p.output, rows, poison);
    protocol = &p;
    for (const auto &geometry_case : {std::vector<unsigned>{4, 0, 16}, {0, 4, 16},
                                    {0, 0, 15}, {0, 0, 0}}) {
        cluster = geometry_case[0];
        core = geometry_case[1];
        geometry = geometry_case[2];
        kernel(p.weights, p.vector, p.output);
    }
    assert(std::all_of(p.output, p.output + rows, [poison](int v) { return v == poison; }));
    assert(p.weight_reads == 0 && p.vector_reads == 0 && p.output_writes == 0);
    geometry = 16;
    for (unsigned worker = 0; worker < active_workers; ++worker) {
        cluster = worker / 4;
        core = worker % 4;
        p.active = worker;
        p.first = p.second = p.x = nullptr;
        p.reads = p.writes = 0;
        kernel(p.weights, p.vector, p.output);
        assert(p.first && (p.slots == 1 ? !p.second : p.second != nullptr));
        assert(p.reads == (rows / active_workers) * 2);
        assert(p.writes == rows / active_workers / rows_per_write);
    }
    assert(p.weight_reads == 2 * rows && p.vector_reads == active_workers &&
           p.output_writes == rows / rows_per_write);
    assert(p.split_reads == (p.split ? static_cast<unsigned>(rows) : 0u) && p.split_fences == p.split_reads &&
           !p.pending_source && !p.pending_target);
}
} // namespace

int main(int argc, char **argv) {
    assert(argc == 2);
    Guarded<unsigned> weights(weight_words, 0x11aadf00, 0xeabc012f);
    Guarded<unsigned> vector(words_per_row, 0xa1e21198, 0x99109310);
    Guarded<int> output(rows, 0x45fe7122, 0x5022eb11);
    for (uint32_t seed0 : {281941u, 918109u}) {
        uint32_t seed = seed0;
        fill(weights.data, weight_words, seed);
        fill(vector.data, words_per_row, seed);
        const std::vector<unsigned> saved_w(weights.data, weights.data + weight_words);
        const std::vector<unsigned> saved_x(vector.data, vector.data + words_per_row);
        const std::vector<int> expected = reference(weights.data, vector.data);
        const std::string prefix = std::string(argv[1]) + "/case-" + std::to_string(seed0);
        save(prefix + "-reference.bin", expected.data());
        const Kernel kernels[] = {single::host_gemv_s1, dual::host_gemv_s2, split::host_gemv_split};
        const char *names[] = {"s1", "s2", "split"};
        for (unsigned i = 0; i < 3; ++i) {
            Protocol p{weights.data, vector.data, output.data, i == 0 ? 1u : 2u, i == 2};
            execute(kernels[i], p);
            assert(std::equal(expected.begin(), expected.end(), output.data));
            assert(std::equal(saved_w.begin(), saved_w.end(), weights.data));
            assert(std::equal(saved_x.begin(), saved_x.end(), vector.data));
            weights.check();
            vector.check();
            output.check();
            save(prefix + "-" + names[i] + ".bin", output.data);
        }
    }
    std::printf("{\"backend\":\"CPU-MOCK\",\"seeds\":[281941,918109],"
                "\"rows\":%u,\"columns\":%u,\"invalid_geometries_per_case\":4,"
                "\"weight_requests\":%u,\"weight_read_bytes\":%zu,"
                "\"vector_requests\":%u,\"vector_read_bytes\":%u,"
                "\"output_requests\":%u,\"output_write_bytes\":%zu,"
                "\"guarded_ranges\":3,\"split_weight_requests\":%u,\"split_fences\":%u,"
                "\"device_timing_ns\":null}\n",
                rows, cols, rows * 2, weight_words * sizeof(unsigned),
                active_workers, active_workers * cols, rows / rows_per_write, rows * sizeof(int), rows, rows);
}
