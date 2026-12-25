#include "typed_host.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <thread>

thread_local Isa8Lane lane{};
extern "C" void isa8_host_reduce(const unsigned *, unsigned *, unsigned, unsigned);

struct Buffer {
    std::unique_ptr<unsigned, decltype(&std::free)> storage;
    const size_t size;
    explicit Buffer(size_t words)
        : storage(static_cast<unsigned *>(std::aligned_alloc(64, (words + 32) * 4)), std::free), size(words) {
        assert(storage && words % 16 == 0);
        std::fill_n(storage.get(), words + 32, 0xaea532d6U);
    }
    unsigned *data() const { return storage.get() + 16; }
    void verify_guards() const {
        for (size_t i = 0; i < 16; ++i)
            assert(storage.get()[i] == 0xaea532d6U && data()[size + i] == 0xaea532d6U);
    }
};

unsigned rng(unsigned value) {
    value ^= value >> 16;
    value *= 0x7feb352dU;
    value ^= value >> 15;
    value *= 0x846ca68bU;
    return value ^ (value >> 16);
}

void check(unsigned rows, unsigned cols, unsigned seed) {
    Buffer input(rows * cols), witness(4 * 16 * 16);
    unsigned sums[4]{}, peaks[4]{}, local_max[4][16]{}, local_xor[4][16]{};
    for (size_t i = 0; i < input.size; ++i) {
        const unsigned row = i / cols, core = ((i % cols) / 256) % 16;
        const bool targeted = i % cols == (17 * seed + 131 * row) % cols;
        const unsigned value = targeted ? (seed % 3 == 0 ? 0xffc10100U : seed % 3 == 1 ? 0x7e800000U : 0xff800000U)
                                        : (rng(i + seed) & 0xbf7fffffU);
        input.data()[i] = value;
        sums[row] ^= value;
        peaks[row] = std::max(peaks[row], value & 0x7fffffffU);
        local_max[row][core] = std::max(local_max[row][core], value & 0x7fffffffU);
        local_xor[row][core] ^= value;
    }
    size_t copied = 0, shared = 0;
    for (unsigned cl = 0; cl < 4; ++cl) {
        std::barrier barrier(16);
        std::array<std::thread, 16> threads;
        std::array<Isa8Lane, 16> result{};
        for (unsigned core = 0; core < 16; ++core) {
            threads[core] = std::thread([&, core] {
                lane = {cl, core, 4, 16, &barrier, input.data(), input.size, witness.data(), witness.size,
                        0, 0, 0, 0, 0, 0, 0, 0};
                isa8_host_reduce(input.data(), witness.data(), rows, cols);
                result[core] = lane;
            });
        }
        for (auto &thread : threads) thread.join();
        for (unsigned core = 0; core < 16; ++core) {
            const auto &record = result[core];
            const auto *value = witness.data() + (cl * 16 + core) * 16;
            if (cl >= rows) {
                assert(!record.syncs && !record.gm_loads && !record.gm_stores && !record.sm_loads && !record.sm_stores);
                for (unsigned i = 0; i < 16; ++i) assert(value[i] == 0xaea532d6U);
                continue;
            }
            assert(record.syncs == 2 && record.gm_stores == 1 && record.sm_loads == (core ? 1U : 2U) &&
                   record.sm_stores == (core ? 1U : 2U) && record.fences == (core ? 2U : 4U));
            const std::array<unsigned, 16> expected{peaks[cl], sums[cl], peaks[cl] > 0x7e800000U,
                                                     cl, core, local_max[cl][core], local_xor[cl][core]};
            assert(std::equal(expected.begin(), expected.end(), value));
            copied += record.gm_words;
            shared += record.sm_words;
        }
    }
    assert(copied == rows * cols && shared == rows * 512);
    for (size_t i = 0; i < input.size; ++i) {
        const unsigned row = i / cols;
        const bool targeted = i % cols == (17 * seed + 131 * row) % cols;
        const unsigned want = targeted ? (seed % 3 == 0 ? 0xffc10100U : seed % 3 == 1 ? 0x7e800000U : 0xff800000U)
                                       : (rng(i + seed) & 0xbf7fffffU);
        assert(input.data()[i] == want);
    }
    input.verify_guards();
    witness.verify_guards();
    std::printf("typed_reduce_host rows=%u cols=%u seed=%u equals=%u gm_bytes=%zu sm_read_bytes=%zu\n",
                rows, cols, seed, rows * 16 * 16, copied * 4, shared * 4);
}

int main() {
    for (const unsigned rows : {1U, 2U, 4U})
        for (const unsigned columns : {64U, 192U, 2048U, 6144U, 8192U})
            for (const unsigned seed : {0U, 1U, 2U}) check(rows, columns, seed);
}
