#include "../triple_c.cpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <random>
#include <string_view>

extern "C" int kl1m_run(void *, void *, uint32_t, uint32_t, uint32_t, uint32_t, void *const[16]) {
    return K2RT_BACKEND;
}

namespace {
#include "../pack_fast.inc"

enum class Sample { narrow, broad, exhaustive, lower_halves, upper_halves, zero_values, zero_scales };

std::vector<uint8_t> fixture(size_t elements, Sample kind) {
    std::vector<uint8_t> raw(elements / block_codes * block_bytes);
    std::mt19937 random(4862083);
    const bool enumerate = kind == Sample::exhaustive || kind == Sample::lower_halves || kind == Sample::upper_halves;
    for (size_t i = 0; i < elements / block_codes; ++i) {
        auto *block = raw.data() + i * block_bytes;
        uint16_t bits = 0;
        if (enumerate) {
            assert(elements == 16 * block_codes * (kind == Sample::exhaustive ? half_count : half_count / 2));
            const size_t half = i / 16 + (kind == Sample::upper_halves ? half_count / 2 : 0);
            bits = static_cast<uint16_t>(half | ((i & 8) ? 0x8000 : 0));
        } else if (kind == Sample::narrow) {
            bits = static_cast<uint16_t>((0x1750 + random() % 0x0f00) | (random() & 0x8000));
        } else if (kind != Sample::zero_scales) {
            bits = static_cast<uint16_t>((random() % half_count) | (random() & 0x8000));
        } else {
            bits = static_cast<uint16_t>((i & 1) ? 0x8000 : 0);
        }
        block[0] = static_cast<uint8_t>(bits);
        block[1] = static_cast<uint8_t>(bits >> 8);
        for (unsigned j = 0; j < block_codes; ++j) {
            if (kind == Sample::zero_values) block[2 + j] = 0;
            else if (enumerate) block[2 + j] = static_cast<uint8_t>(block_codes * (i & 7) + j);
            else if (kind == Sample::narrow) {
                const int sample = static_cast<int>(random() % 96) - static_cast<int>(random() % 96);
                block[2 + j] = static_cast<uint8_t>(j == 0 && i % 17 == 0 ? 128 : sample);
            } else block[2 + j] = static_cast<uint8_t>(random());
        }
    }
    return raw;
}

template<class Function>
double timed(Function run) {
    const auto start = std::chrono::steady_clock::now();
    const int status = run();
    const auto stop = std::chrono::steady_clock::now();
    assert(status == K2RT_OK);
    return std::chrono::duration<double, std::milli>(stop - start).count();
}

void check(const char *label, uint32_t n, uint32_t k, Sample kind, unsigned repetitions = 1) {
    assert(weight_shape(n, k));
    const size_t elements = size_t(n) * k;
    const size_t packed = planes * (elements + slot_bytes);
    const auto raw = fixture(elements, kind);
    constexpr int8_t sentinel = -128;
    std::vector<int8_t> old(packed + 129, sentinel), fast(old);
    std::vector<double> before, after;
    for (unsigned i = 0; i < repetitions; ++i) {
        const auto baseline = [&] {
            before.push_back(timed([&] { return pack3(raw.data(), raw.size(), elements, old.data() + 1); }));
        };
        const auto optimized = [&] {
            after.push_back(timed([&] { return pack3_fast(raw.data(), raw.size(), elements, fast.data() + 1); }));
        };
        if (i & 1) { optimized(); baseline(); }
        else { baseline(); optimized(); }
        assert(old == fast && fast.front() == sentinel);
        assert(std::all_of(fast.begin() + packed + 1, fast.end(), [](int8_t value) { return value == sentinel; }));
    }
    std::sort(before.begin(), before.end());
    std::sort(after.begin(), after.end());
    const double old_ms = before[before.size()/2], fast_ms = after[after.size()/2];
    std::printf("%-15s N=%6u K=%5u expanded=%10zu repetitions=%u baseline_ms=%8.3f fast_ms=%8.3f speedup=%5.2f exact\n",
                label, n, k, packed, repetitions, old_ms, fast_ms, old_ms / fast_ms);
    std::fflush(stdout);
}

void check_invalid() {
    constexpr unsigned n = 32, k = 32;
    constexpr size_t elements = n * k;
    constexpr size_t packed = planes * (elements + slot_bytes);
    auto raw = fixture(elements, Sample::narrow);
    constexpr int8_t sentinel = -128;
    std::vector<int8_t> old(packed + 128, sentinel), fast(old);
    for (uint16_t value : {0x7c00, 0xfc00, 0x7c01, 0xffff}) {
        raw[raw.size() - block_bytes] = static_cast<uint8_t>(value);
        raw[raw.size() - block_bytes + 1] = static_cast<uint8_t>(value >> 8);
        assert(pack3(raw.data(), raw.size(), elements, old.data()) == K2RT_INVALID);
        assert(pack3_fast(raw.data(), raw.size(), elements, fast.data()) == K2RT_INVALID);
        assert(old == fast && std::all_of(fast.begin(), fast.end(), [](int8_t value) { return value == sentinel; }));
    }
}
}

int main(int argc, char **argv) {
    assert(argc <= 2);
    const std::string_view mode = argc == 2 ? argv[1] : "correctness";
    if (mode == "benchmark") {
        check("qkv", 2048, 2048, Sample::narrow, 5);
        check("up", 6144, 2048, Sample::narrow, 5);
        check("down", 2048, 6144, Sample::narrow, 5);
        check("wide-reduced-K", 130560, 256, Sample::narrow, 5);
        check("dense-scales", 2048, 2048, Sample::broad, 5);
    } else if (mode == "head") {
        check("full-head", 130560, 2048, Sample::narrow, 3);
    } else {
        assert(mode == "correctness");
        check("small", 32, 32, Sample::narrow);
        check("zero-values", 64, 128, Sample::zero_values);
        check("signed-zero", 256, 32, Sample::zero_scales);
        check("broad", 512, 2048, Sample::broad);
        check("lower-half-Q8", 7936, 1024, Sample::lower_halves);
        check("upper-half-Q8", 7936, 1024, Sample::upper_halves);
        check("dense-fallback", 15872, 1024, Sample::exhaustive);
        check_invalid();
    }
    std::puts("KL1 pack3 fast exact-check passed");
}
