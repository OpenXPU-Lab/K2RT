#include "../matrix_c.h"
#include "../../../include/k2rt.h"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <new>
#include <random>
#include <string>
#include <vector>

extern "C" int kl1m_pack_reference(const void*, size_t, uint32_t, uint32_t, uint32_t, void*, size_t);

namespace {
int fail_after = -1;
bool persistent_failure = false;
}

void *operator new(size_t bytes) {
    if (fail_after == 0) {
        if (!persistent_failure) fail_after = -1;
        throw std::bad_alloc();
    }
    if (fail_after > 0) --fail_after;
    if (void *memory = std::malloc(bytes ? bytes : 1)) return memory;
    throw std::bad_alloc();
}

[[gnu::noinline]] void operator delete(void *memory) noexcept { std::free(memory); }
void operator delete(void *memory, size_t) noexcept { ::operator delete(memory); }

namespace {
constexpr size_t block_codes = 32, block_bytes = 34, slot_bytes = 64;
constexpr uint16_t finite_halves = 0x7c00;
constexpr uint8_t sentinel = 0xa5;

void half(uint8_t *block, uint16_t bits) {
    block[0] = static_cast<uint8_t>(bits);
    block[1] = static_cast<uint8_t>(bits >> 8);
}

std::vector<uint8_t> synth(uint32_t n, uint32_t k, unsigned mode) {
    std::vector<uint8_t> raw(size_t(n) * k / block_codes * block_bytes);
    std::mt19937 rng(51473327 + n + k + mode);
    for (size_t b = 0; b < raw.size() / block_bytes; ++b) {
        auto *block = raw.data() + b * block_bytes;
        const uint16_t bits = mode == 0 ? (rng() % finite_halves) : mode == 1 ? 0 : 0x3c00;
        half(block, bits | ((b & 1) ? 0x8000 : 0));
        for (unsigned i = 0; i < block_codes; ++i)
            block[2 + i] = mode == 2 ? 0 : static_cast<uint8_t>(rng());
    }
    return raw;
}

std::vector<uint8_t> enumerate(uint16_t first, uint16_t count) {
    std::vector<uint8_t> raw(size_t(count) * 16 * block_bytes);
    for (unsigned h = 0; h < count; ++h) {
        for (unsigned block = 0; block < 16; ++block) {
            auto *p = raw.data() + (16 * h + block) * block_bytes;
            half(p, (first + h) | (block >= 8 ? 0x8000 : 0));
            for (unsigned i = 0; i < block_codes; ++i)
                p[2 + i] = static_cast<uint8_t>(block_codes * (block & 7) + i);
        }
    }
    return raw;
}

template<class Run>
double timed(Run run) {
    const auto start = std::chrono::steady_clock::now();
    const int rc = run();
    assert(rc == K2RT_OK);
    const auto end = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(end - start).count();
}

void compare(const char *label, const std::vector<uint8_t> &raw, uint32_t n, uint32_t k,
             unsigned planes = 2, unsigned repetitions = 1) {
    const size_t packed = planes * (size_t(n) * k + slot_bytes);
    std::vector<uint8_t> reference(packed + 129, sentinel), fast(reference);
    std::vector<double> old_time, new_time;
    auto old = [&] { return kl1m_pack_reference(raw.data(), raw.size(), n, k, planes,
                                                reference.data() + 1, packed + 128); };
    auto candidate = [&] { return kl1m_pack(raw.data(), raw.size(), n, k, planes,
                                            fast.data() + 1, packed + 128); };
    for (unsigned i = 0; i < repetitions; ++i) {
        if (i & 1) {
            new_time.push_back(timed(candidate));
            old_time.push_back(timed(old));
        } else {
            old_time.push_back(timed(old));
            new_time.push_back(timed(candidate));
        }
        assert(reference == fast && fast.front() == sentinel);
        assert(std::all_of(fast.begin() + packed + 1, fast.end(), [](uint8_t x) { return x == sentinel; }));
    }
    std::sort(old_time.begin(), old_time.end());
    std::sort(new_time.begin(), new_time.end());
    const double a = old_time[repetitions / 2], b = new_time[repetitions / 2];
    std::printf("%s N=%u K=%u planes=%u repeats=%u old_ms=%.3f fast_ms=%.3f speedup=%.3f exact\n",
                label, n, k, planes, repetitions, a, b, a / b);
}

void invalid() {
    constexpr uint32_t n = 32, k = 32;
    constexpr size_t packed = 2 * (size_t(n) * k + slot_bytes);
    auto raw = synth(n, k, 0);
    std::vector<uint8_t> dst(packed + 128, sentinel), prior(dst);
    auto check = [&](const void *input, size_t size, uint32_t rows, uint32_t depth, uint32_t planes,
                     void *output, size_t capacity) {
        auto copy = raw;
        assert(kl1m_pack_reference(input, size, rows, depth, planes, output, capacity) == K2RT_INVALID);
        assert(kl1m_pack(input, size, rows, depth, planes, output, capacity) == K2RT_INVALID);
        assert(dst == prior && raw == copy);
    };
    check(raw.data(), raw.size(), n, k, 2, dst.data(), packed - 1);
    check(raw.data(), raw.size() - 1, n, k, 2, dst.data(), dst.size());
    check(raw.data(), raw.size(), n, k, 2, raw.data() + 1, packed);
    check(raw.data(), raw.size(), n, k, 3, dst.data(), dst.size());
    check(raw.data(), raw.size(), n - 1, k, 2, dst.data(), dst.size());
    check(raw.data(), raw.size(), n, 0, 2, dst.data(), dst.size());
    check(raw.data(), raw.size(), n, 0xffffffe0u, 2, dst.data(), dst.size());
    check(nullptr, raw.size(), n, k, 2, dst.data(), dst.size());
    check(raw.data(), raw.size(), n, k, 2, nullptr, dst.size());
    for (size_t offset : {size_t(0), raw.size() - block_bytes}) {
        auto *block = raw.data() + offset;
        const uint16_t original = uint16_t(block[0] | (unsigned(block[1]) << 8));
        for (uint16_t bits : {0x7c00, 0xfc00, 0x7c01, 0xfff7}) {
            half(block, bits);
            check(raw.data(), raw.size(), n, k, 2, dst.data(), dst.size());
        }
        half(block, original);
    }
    std::puts("KL1 fast dual invalid calls preserve buffers");
}

void allocation_failures() {
    constexpr uint32_t n = 32, k = 32;
    const auto data = synth(n, k, 0);
    std::vector<uint8_t> expected(2 * (n * k + slot_bytes) + slot_bytes, sentinel);
    std::vector<uint8_t> actual(expected), original(expected);
    auto call = [&](auto function, auto &output) {
        return function(data.data(), data.size(), n, k, 2, output.data(), output.size());
    };
    assert(call(kl1m_pack_reference, expected) == K2RT_OK);
    for (int allocation = 0; allocation < 4; ++allocation) {
        std::fill(actual.begin(), actual.end(), sentinel);
        fail_after = allocation;
        const int status = call(kl1m_pack, actual);
        assert(fail_after == -1 && status == K2RT_OK && actual == expected);
    }
    std::fill(actual.begin(), actual.end(), sentinel);
    persistent_failure = true;
    fail_after = 0;
    const int before = call(kl1m_pack_reference, actual);
    const int after = call(kl1m_pack, actual);
    fail_after = -1;
    persistent_failure = false;
    assert(after == before && after == K2RT_NOMEM && actual == original);
    std::puts("KL1 fast dual transient and sustained allocation failure checks passed");
}
}

int main(int argc, char **argv) {
    if (argc == 4) {
        const unsigned n = std::stoul(argv[1]), k = std::stoul(argv[2]);
        std::ifstream file(argv[3], std::ios::binary);
        assert(file);
        std::vector<uint8_t> raw(std::istreambuf_iterator<char>(file), {});
        assert(raw.size() == size_t(n) * k / block_codes * block_bytes);
        compare("real-q8", raw, n, k, 2, 7);
        return 0;
    }
    assert(argc == 1);
    compare("small", synth(32, 32, 0), 32, 32);
    compare("single-plane", synth(32, 32, 0), 32, 32, 1);
    compare("signed-zero-scales", synth(256, 32, 1), 256, 32);
    compare("zero-values", synth(256, 32, 2), 256, 32);
    auto ties = synth(32, 32, 2);
    half(ties.data(), 0x4000);
    ties[2] = 127;
    ties[block_bytes + 2] = 1;
    ties[block_bytes + 3] = 255;
    compare("signed-exact-ties", ties, 32, 32);
    constexpr uint16_t shard = finite_halves / 8;
    for (unsigned i = 0; i < 8; ++i) {
        const auto label = "finite-half-shard-" + std::to_string(i);
        compare(label.c_str(), enumerate(i * shard, shard), shard / 2, 1024);
    }
    compare("dense-fallback", enumerate(0, finite_halves), 15872, 1024);
    invalid();
    allocation_failures();
    std::puts("K2RT_FAST_DUAL_EXACT_PASS");
}
