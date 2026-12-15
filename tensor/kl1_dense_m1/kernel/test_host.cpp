/* SPDX-License-Identifier: Apache-2.0 */
#include "host_mock.h"
#include <array>
#include <fstream>

extern "C" void k2rt_dense_q6k_q8k_m1(const unsigned *, const unsigned *, int *, float *);

MockWorker worker;
MockRegion read_regions[2], write_regions[2];

template<class T, std::size_t Words>
struct Buffer {
    static constexpr unsigned marker = 0x5a5a5a5aU;
    alignas(256) std::array<unsigned, 64> before;
    alignas(256) std::array<T, Words> data;
    std::array<unsigned, 64> after;

    Buffer() {
        before.fill(+marker);
        after.fill(+marker);
    }

    void check() {
        for (const auto value : before) assert(value == marker);
        for (const auto value : after) assert(value == marker);
    }

    void read(const char *filename) {
        std::ifstream stream(filename, std::ios::binary);
        assert(stream.read(reinterpret_cast<char *>(data.data()), sizeof(data)));
        assert(stream.peek() == std::ifstream::traits_type::eof());
    }

    void write(const char *filename) {
        std::ofstream stream(filename, std::ios::binary);
        assert(stream.write(reinterpret_cast<const char *>(data.data()), sizeof(data)));
        stream.close();
        assert(stream);
    }
};

int main(int argc, char **argv) {
    assert(argc == 5);
    Buffer<unsigned, 215040 / 4> w;
    Buffer<unsigned, 2336 / 4> x;
    Buffer<int, 128 * 8> sums;
    Buffer<float, 128> logits;
    w.read(argv[1]);
    x.read(argv[2]);
    const auto weights_before = w.data;
    const auto x_before = x.data;
    read_regions[0] = {w.data.data(), sizeof(w.data)};
    read_regions[1] = {x.data.data(), 2304};
    write_regions[0] = {sums.data.data(), sizeof(sums.data)};
    write_regions[1] = {logits.data.data(), sizeof(logits.data)};
    const auto launch = [&](const unsigned *a, const unsigned *b, int *s, float *y) {
        k2rt_dense_q6k_q8k_m1(a, b, s, y);
    };

    worker = {0, 0, 4, 16, 0, 0, 0, 0};
    launch(w.data.data() + 1, x.data.data(), sums.data.data(), logits.data.data());
    launch(nullptr, x.data.data(), sums.data.data(), logits.data.data());
    launch(w.data.data(), w.data.data() + 64, sums.data.data(), logits.data.data());
    launch(w.data.data(), x.data.data(), sums.data.data(), reinterpret_cast<float *>(sums.data.data() + 64));
    assert(worker.reads == 0 && worker.writes == 0);
    worker.clusters = 3;
    launch(w.data.data(), x.data.data(), sums.data.data(), logits.data.data());
    worker.clusters = 4;
    worker.cores = 8;
    launch(w.data.data(), x.data.data(), sums.data.data(), logits.data.data());
    assert(worker.reads == 0 && worker.writes == 0);

    // Reverse lane order to check that workers share only read-only data.
    for (unsigned cl = 4; cl != 0; --cl) {
        for (unsigned core = 16; core != 0; --core) {
            worker = {cl - 1, core - 1, 4, 16, 0, 0, 0, 0};
            launch(w.data.data(), x.data.data(), sums.data.data(), logits.data.data());
            if (core <= 2) {
                assert(worker.reads == 5 && worker.read_bytes == 2304 + 4 * 6720);
                assert(worker.writes == 2 && worker.write_bytes == 512 + 64);
            } else {
                assert(worker.reads == 0 && worker.writes == 0);
            }
        }
    }
    assert(w.data == weights_before && x.data == x_before);
    sums.write(argv[3]);
    logits.write(argv[4]);
    w.check();
    x.check();
    sums.check();
    logits.check();
}
