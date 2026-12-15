/* SPDX-License-Identifier: Apache-2.0 */
#define ENTRY test_kernel
#include "q4k_gdn.xpu"

#include <algorithm>
#include <cassert>
#include <fstream>
#include <iostream>
#include <string>

HostGeometry geometry;
HostTraffic traffic;
std::vector<HostRegion> readable, writable;

constexpr unsigned max_n = 12288, sentinel_word = 0x5a5a5a5aU;
alignas(256) static unsigned char weight[max_n * w_row], activation[x_bytes];
alignas(256) static float out[max_n + 64], expected[max_n];
static int expected_s[512 * blocks], expected_t[512 * blocks];

static void read_bytes(const std::string &path, void *ptr, unsigned bytes, unsigned long long offset, bool exact) {
    std::ifstream file(path, std::ios::binary);
    assert(file.seekg(offset));
    assert(file.read(reinterpret_cast<char *>(ptr), bytes));
    if (exact) assert(file.peek() == std::char_traits<char>::eof());
}

static void run(unsigned n, bool valid_x = true) {
    readable = {{weight, n * w_row}, {activation, x_bytes}};
    writable = {{out, n * 4}};
    std::fill(out, out + max_n + 64, rows12::value(sentinel_word));
    traffic = {};
    for (unsigned worker = 64; worker > 0; --worker) {
        const unsigned index = worker - 1;
        const unsigned tiles = n / tile_rows;
        const unsigned owned = index < tiles ? 1 + (tiles - 1 - index) / 64 : 0;
        const auto before = traffic;
        geometry = {index % 4, index / 4, 4, 16};
        test_kernel(weight, activation, out, 2048, n);
        const unsigned x_reads = static_cast<unsigned>(owned > 0);
        const unsigned w_reads = valid_x ? owned * 4 : 0;
        assert(traffic.reads - before.reads == x_reads + w_reads);
        assert(traffic.writes - before.writes == owned);
        assert(traffic.read_bytes - before.read_bytes == x_reads * x_bytes + w_reads * panel_bytes);
        assert(traffic.write_bytes - before.write_bytes == owned * 64);
    }
    for (unsigned i = n; i < max_n + 64; ++i) assert(rows12::word(out[i]) == sentinel_word);
}

static void malformed_requests() {
    constexpr unsigned n = 512;
    traffic = {};
    geometry = {0, 0, 4, 16};
    test_kernel(weight, activation, out, 2047, n);
    test_kernel(weight, activation, out, 2048, n + 16);
    test_kernel(nullptr, activation, out, 2048, n);
    test_kernel(weight, nullptr, out, 2048, n);
    test_kernel(weight, activation, nullptr, 2048, n);
    test_kernel(weight + 64, activation, out, 2048, n);
    test_kernel(weight, activation + 64, out, 2048, n);
    test_kernel(weight, activation, out + 16, 2048, n);
    test_kernel(weight, weight + 256, out, 2048, n);
    test_kernel(weight, activation, reinterpret_cast<float *>(weight + 256), 2048, n);
    test_kernel(weight, activation, reinterpret_cast<float *>(activation + 256), 2048, n);
    geometry = {0, 0, 3, 16};
    test_kernel(weight, activation, out, 2048, n);
    geometry = {0, 0, 4, 8};
    test_kernel(weight, activation, out, 2048, n);
    geometry = {4, 0, 4, 16};
    test_kernel(weight, activation, out, 2048, n);
    geometry = {0, 16, 4, 16};
    test_kernel(weight, activation, out, 2048, n);
    assert(!traffic.reads && !traffic.writes);
}

static void boundary() {
    constexpr unsigned n = 512;
    unsigned char old_x[x_bytes];
    std::memcpy(old_x, activation, x_bytes);
    for (unsigned which = 0; which < 5; ++which) {
        if (which == 0) {
            activation[4] = 128;
            const int sum = s16(u16(old_x + 260)) - 128 - s8(old_x[4]);
            activation[260] = static_cast<unsigned>(sum) & 255U;
            activation[261] = (static_cast<unsigned>(sum) >> 8) & 255U;
        }
        if (which == 1) activation[260] ^= 1U;
        if (which == 2) activation[292] ^= 1U;
        if (which == 3) {
            const unsigned inf = 0x7f800000U;
            std::memcpy(activation, &inf, 4);
        }
        if (which == 4) std::memset(activation, 0, 4);
        run(n, false);
        for (unsigned row = 0; row < n; ++row) assert(rows12::word(out[row]) == nan_word);
        std::memcpy(activation, old_x, x_bytes);
    }
    const unsigned old_d = u16(weight), old_min = u16(weight + w_row + 2);
    weight[0] = weight[w_row + 2] = 0;
    weight[1] = weight[w_row + 3] = 0x7c;
    run(n);
    assert(rows12::word(out[0]) == nan_word && rows12::word(out[1]) == nan_word);
    for (unsigned row = 2; row < n; ++row) assert(rows12::word(out[row]) == rows12::word(expected[row]));
    weight[0] = old_d & 255U;
    weight[1] = old_d >> 8;
    weight[w_row + 2] = old_min & 255U;
    weight[w_row + 3] = old_min >> 8;
    std::memset(activation, 0, x_bytes);
    run(n);
    for (unsigned row = 0; row < n; ++row) assert(rows12::word(out[row]) == 0);
    assert(rows12::word(half_finite(1)) == 0x33800000U);
    assert(rows12::word(half_finite(0x8001U)) == 0xb3800000U);
    assert(rows12::word(half_finite(0x7bffU)) == 0x477fe000U);
    std::memcpy(activation, old_x, x_bytes);
}

int main(int argc, char **argv) {
    assert(argc == 9 || argc == 10);
    const unsigned n = std::stoul(argv[3]);
    assert(n == 512 || n == max_n);
    read_bytes(argv[1], weight, n * w_row, std::stoull(argv[2]), n == 512);
    read_bytes(argv[4], activation, x_bytes, 0, true);
    read_bytes(argv[5], expected, n * 4, 0, true);
    if (n == 512) {
        read_bytes(argv[6], expected_s, sizeof(expected_s), 0, true);
        read_bytes(argv[7], expected_t, sizeof(expected_t), 0, true);
        for (unsigned row = 0; row < n; ++row) {
            for (unsigned block = 0; block < blocks; ++block) {
                const unsigned index = row * blocks + block;
                const Moments actual = moments(weight + index * w_block, activation + block * x_block);
                assert(actual.dot == expected_s[index] && actual.offset == expected_t[index]);
            }
        }
    }
    run(n);
    assert(std::memcmp(out, expected, n * sizeof(float)) == 0);
    std::ofstream stream(argv[8], std::ios::binary);
    assert(stream.write(reinterpret_cast<const char *>(out), n * sizeof(float)));
    stream.close();
    assert(stream);
    std::cout << "PASS n=" << n << " GM2LM=" << traffic.reads << '/' << traffic.read_bytes
              << " LM2GM=" << traffic.writes << '/' << traffic.write_bytes << '\n';
    if (argc == 10) {
        assert(n == 512);
        malformed_requests();
        boundary();
        std::cout << "PASS 15 zero-DMA rejects, 5 invalid Q8 inputs, nonfinite d/dmin and +0\n";
    }
}
