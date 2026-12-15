/* SPDX-License-Identifier: Apache-2.0 */
#define ENTRY test_kernel
#include "fold_q5k.xpu"

#include <algorithm>
#include <cassert>
#include <fstream>
#include <iostream>
#include <string>

HostGeometry geometry;
HostTraffic traffic;
std::vector<HostRegion> readable, writable;

constexpr unsigned n_max = 12288, sentinel = 0x5a5a5a5aU;
alignas(256) static unsigned partial[n_max * blocks * 16];
alignas(256) static unsigned char metadata[n_max * meta_row], activation[x_bytes];
alignas(256) static float result[n_max + 64], expected[n_max];
static int expected_s[n_max * blocks], expected_t[n_max * blocks];

static void read(const std::string &path, void *data, unsigned bytes) {
    std::ifstream stream(path, std::ios::binary);
    assert(stream.read(reinterpret_cast<char *>(data), bytes));
    assert(stream.peek() == std::ifstream::traits_type::eof());
}

static void run(unsigned n, bool valid = true) {
    readable = {{partial, n * blocks * 16 * 4}, {metadata, n * meta_row}, {activation, x_bytes}};
    writable = {{result, 4 * n}};
    std::fill(result, result + n_max + 64, rows12::value(sentinel));
    traffic = {};
    for (unsigned i = 64; i > 0; --i) {
        const unsigned worker = i - 1;
        geometry = {worker % 4, worker / 4, 4, 16};
        const unsigned tiles = n / tile_rows;
        const unsigned owned = worker < tiles ? 1 + (tiles - 1 - worker) / 64 : 0;
        const unsigned x_reads = static_cast<unsigned>(owned > 0);
        const auto prev = traffic;
        test_kernel(partial, metadata, activation, result, 2048, n);
        assert(traffic.reads - prev.reads == x_reads + (valid ? 5U * owned : 0));
        assert(traffic.writes - prev.writes == owned);
        assert(traffic.read_bytes - prev.read_bytes == x_reads * x_bytes + (valid ? 20480U * owned : 0));
        assert(traffic.write_bytes - prev.write_bytes == owned * 128);
    }
    for (unsigned row = n; row < n_max + 64; ++row) assert(rows12::word(result[row]) == sentinel);
}

static void integer_check(unsigned n) {
    float gains[blocks];
    int x_sums[blocks * group_count];
    assert(activation_valid(activation, gains, x_sums));
    for (unsigned j = 0; j < n; ++j) {
        for (unsigned block = 0; block < blocks; ++block) {
            const unsigned index = j * blocks + block;
            const unsigned *p = partial + (j / 32 * blocks + block) * p_block_words + j % 32;
            const unsigned char *m = metadata + index * meta_block;
            int s = 0, t = 0;
            for (unsigned g = 0; g < group_count; ++g) {
                const unsigned scale = g < 4 ? m[4 + g] % 64 : m[8 + g] % 16 + (m[g] / 64) * 16;
                const unsigned minimum = g < 4 ? m[8 + g] % 64 : m[8 + g] / 16 + (m[4 + g] / 64) * 16;
                int left, right;
                assert(read_k16(p[64 * g], left) && read_k16(p[64 * g + 32], right));
                s += (left + right) * static_cast<int>(scale);
                t += x_sums[8 * block + g] * static_cast<int>(minimum);
            }
            assert(s == expected_s[index] && t == expected_t[index]);
        }
    }
}

static void negative_launches() {
    constexpr unsigned n = 512;
    traffic = {};
    geometry = {0, 0, 4, 16};
    test_kernel(partial, metadata, activation, result, 2047, n);
    test_kernel(partial, metadata, activation, result, 2048, n + 32);
    test_kernel(nullptr, metadata, activation, result, 2048, n);
    test_kernel(partial, nullptr, activation, result, 2048, n);
    test_kernel(partial, metadata, nullptr, result, 2048, n);
    test_kernel(partial, metadata, activation, nullptr, 2048, n);
    test_kernel(partial + 16, metadata, activation, result, 2048, n);
    test_kernel(partial, metadata + 64, activation, result, 2048, n);
    test_kernel(partial, metadata, activation + 64, result, 2048, n);
    test_kernel(partial, metadata, activation, result + 16, 2048, n);
    test_kernel(partial, reinterpret_cast<unsigned char *>(partial + 64), activation, result, 2048, n);
    test_kernel(partial, metadata, metadata + 256, result, 2048, n);
    test_kernel(partial, metadata, activation, reinterpret_cast<float *>(activation + 256), 2048, n);
    geometry = {0, 0, 3, 16};
    test_kernel(partial, metadata, activation, result, 2048, n);
    geometry = {0, 0, 4, 8};
    test_kernel(partial, metadata, activation, result, 2048, n);
    geometry = {4, 0, 4, 16};
    test_kernel(partial, metadata, activation, result, 2048, n);
    geometry = {0, 16, 4, 16};
    test_kernel(partial, metadata, activation, result, 2048, n);
    assert(!traffic.reads && !traffic.writes);
}

static void boundary() {
    constexpr unsigned n = 512;
    activation[292] = 1;
    run(n, false);
    for (unsigned row = 0; row < n; ++row) assert(rows12::word(result[row]) == nan_word);
    activation[292] = 0;
    const unsigned old[4] = {partial[0], partial[1], partial[2], partial[3]};
    partial[0] = 0x7f800000U;
    partial[1] = 0x3fc00000U;
    partial[2] = rows12::word(62993.0f);
    partial[3] = 0x00000001U;
    const unsigned old_d = u16(metadata + 4 * meta_row);
    metadata[4 * meta_row] = 0;
    metadata[4 * meta_row + 1] = 0x7c;
    run(n);
    for (unsigned row = 0; row < 5; ++row) assert(rows12::word(result[row]) == nan_word);
    for (unsigned row = 5; row < n; ++row) assert(rows12::word(result[row]) == rows12::word(expected[row]));
    std::copy(old, old + 4, partial);
    metadata[4 * meta_row] = old_d & 255U;
    metadata[4 * meta_row + 1] = old_d >> 8;

    // A synthetic all-rail P keeps the first K256 S above 2^24, so final
    // i32-to-f32 conversion must round. Two adjacent columns cross a tie.
    std::fill(partial, partial + n * blocks * 16, rows12::word(static_cast<float>(k16_bound)));
    partial[0] = rows12::word(static_cast<float>(k16_bound - 1));
    partial[1] = rows12::word(static_cast<float>(k16_bound - 2));
    for (unsigned g = 0; g < 16; ++g) partial[g * 32 + 2] = rows12::word(-static_cast<float>(k16_bound));
    std::memset(metadata, 0, n * meta_row);
    std::memset(activation, 0, x_bytes);
    for (unsigned row = 0; row < n; ++row) {
        auto *head = metadata + row * meta_row;
        head[1] = 0x3c;
        std::fill(head + 4, head + 8, 0xff);
        std::fill(head + 12, head + 16, 0x0f);
    }
    for (unsigned b = 0; b < blocks; ++b) {
        auto *x = activation + b * x_block;
        x[2] = 0x80;
        x[3] = 0x3f;
        std::fill(x + 4, x + 260, 127);
        for (unsigned k = 0; k < 16; ++k) {
            x[260 + k * 2] = 0xf0;
            x[261 + k * 2] = 0x07;
        }
    }
    run(n);
    const int high = 16 * static_cast<int>(k16_bound) * 63;
    assert(rows12::word(result[0]) == rows12::word(static_cast<float>(high - 63)));
    assert(rows12::word(result[1]) == rows12::word(static_cast<float>(high - 126)));
    assert(rows12::word(result[2]) == rows12::word(static_cast<float>(-high)));
    for (unsigned row = 3; row < n; ++row) assert(rows12::word(result[row]) == rows12::word(static_cast<float>(high)));
    std::fill(partial, partial + n * blocks * 16, 0U);
    std::memset(activation, 0, x_bytes);
    run(n);
    for (unsigned row = 0; row < n; ++row) assert(rows12::word(result[row]) == 0);
}

int main(int argc, char **argv) {
    assert(argc == 9 || argc == 10);
    const unsigned n = std::stoul(argv[1]);
    assert(n == n_max || n == 512);
    read(argv[2], partial, n * blocks * 16 * 4);
    read(argv[3], metadata, n * meta_row);
    read(argv[4], activation, x_bytes);
    read(argv[5], expected, n * 4);
    read(argv[6], expected_s, n * blocks * 4);
    read(argv[7], expected_t, n * blocks * 4);
    integer_check(n);
    run(n);
    assert(std::memcmp(result, expected, n * sizeof(float)) == 0);
    std::ofstream stream(argv[8], std::ios::binary);
    assert(stream.write(reinterpret_cast<const char *>(result), n * sizeof(float)));
    stream.close();
    assert(stream);
    std::cout << "PASS n=" << n << " GM2LM=" << traffic.reads << '/' << traffic.read_bytes
              << " LM2GM=" << traffic.writes << '/' << traffic.write_bytes << '\n';
    if (argc == 10) {
        assert(n == 512);
        negative_launches();
        boundary();
        std::cout << "PASS 17 zero-DMA rejects, invalid X/P/meta, large i32 RN conversion and +0\n";
    }
}
