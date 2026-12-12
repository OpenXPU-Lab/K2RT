// Keep the smoke executable's exact checked harness and source identity while
// reusing its owner, buffers and artifact routines in this separate probe.
#define main format8_smoke_main
#include "check.cpp"
#undef main

namespace {

constexpr unsigned witness_count = 8;

struct AccumInput {
    Shape s;
    std::vector<int16_t> a, w;
    std::array<std::vector<int64_t>, 2> partial;

    AccumInput(Shape shape, unsigned seed) : s(shape), a(size_t(s.m) * s.k), w(size_t(s.n) * s.k) {
        const unsigned h = s.k / 2;
        for (size_t i = 0; i < a.size(); ++i) a[i] = input_code<int16_t>(mix(seed + uint32_t(i) + 0xaab6479bu));
        for (size_t i = 0; i < w.size(); ++i) w[i] = input_code<int16_t>(mix(seed * 31u + uint32_t(i) + 0xbab88271u));
        std::fill_n(a.begin(), s.k, 0);
        for (auto [index, value] : {std::pair{0u, 4096}, {1u, 1}, {2u, 1}, {32u, 4096},
                                   {h, 32767}, {h + 1, 32767}, {h + 2, 1}, {h + 3, 32767},
                                   {h + 4, 32767}, {h + 64, 4096}}) a[index] = int16_t(value);
        std::fill_n(w.begin(), size_t(witness_count) * s.k, 0);
        auto coefficient = [&](unsigned col, unsigned i, int16_t v) { w[size_t(col) * s.k + i] = v; };
        for (unsigned col : {0u, 1u, 2u, 3u, 4u, 5u}) coefficient(col, 0, col == 5 ? -4096 : 4096);
        for (unsigned col : {1u, 2u, 3u, 4u, 5u}) coefficient(col, 1, 1);
        coefficient(2, 2, 1);
        coefficient(3, 32, -4096);
        coefficient(4, h + 64, -4096);
        coefficient(5, h + 64, 4096);
        for (unsigned col : {6u, 7u}) {
            coefficient(col, h, 32767);
            coefficient(col, h + 1, 32767);
            coefficient(col, h + 2, 1);
        }
        coefficient(7, h + 3, -32767);
        coefficient(7, h + 4, -32767);
        for (auto &block : partial) block.resize(size_t(s.m) * s.n);
        for (unsigned row = 0; row < s.m; ++row) {
            for (unsigned col = 0; col < s.n; ++col) {
                for (unsigned tile = 0; tile < 2; ++tile) {
                    int64_t positive = 0, negative = 0;
                    for (unsigned i = tile * h; i < (tile + 1) * h; ++i) {
                        const int32_t term = int32_t(a[size_t(row) * s.k + i]) * w[size_t(col) * s.k + i];
                        (term < 0 ? negative : positive) += term;
                    }
                    require(positive < (int64_t(1) << 31) && negative > -(int64_t(1) << 31), "tile exceeds I32 bounded fixture");
                    partial[tile][size_t(row) * s.n + col] = positive + negative;
                }
            }
        }
        const std::array<int64_t, witness_count> witness{16777216, 16777217, 16777218, 1, 1, 1, 2147352579, 1};
        for (unsigned col = 0; col < witness.size(); ++col)
            require(witness[col] == partial[0][col] + partial[1][col], "fixed precision witnesses changed");
    }

    std::vector<int16_t> append_tiles(const std::vector<int16_t> &whole, unsigned rows) const {
        const unsigned h = s.k / 2;
        auto data = whole;
        data.reserve(whole.size() * 2);
        for (unsigned part = 0; part < 2; ++part) {
            for (unsigned row = 0; row < rows; ++row) {
                const auto begin = whole.begin() + size_t(row) * s.k + part * h;
                data.insert(data.end(), begin, begin + h);
            }
        }
        return data;
    }
};

std::vector<float> restore_parts(const std::vector<float> &left, const std::vector<float> &right) {
    require(left.size() == right.size(), "K partition result size");
    std::vector<float> out(left.size());
    for (size_t i = 0; i < out.size(); ++i) out[i] = left[i] + right[i];
    return out;
}

Difference stable_rows(const std::vector<float> &actual, const std::vector<float> &ref) {
    const auto meaningful = [](const auto &v) { return std::vector<float>(v.begin() + witness_count, v.end()); };
    return compare(meaningful(actual), meaningful(ref));
}

void accum(Shape s, unsigned pd, unsigned seed, unsigned rounds) {
    phase = "independent I64 witness and K tile materialization";
    const AccumInput fixture(s, seed);
    const auto x = fixture.append_tiles(fixture.a, s.m), w = fixture.append_tiles(fixture.w, s.n);
    const size_t words = size_t(s.m) * s.n;
    std::vector<float> exact(words), same(words), distinct(words);
    for (size_t i = 0; i < words; ++i) {
        const auto lo = fixture.partial[0][i], hi = fixture.partial[1][i];
        exact[i] = float(lo + hi);
        same[i] = float(lo) + float(hi);
        distinct[i] = float(double(lo) * 0.5) + float(double(hi) * 0.25);
    }
    require(compare(distinct, same).l2 > 0.30, "wrong block scale negative control escaped");
    Device device(x.size() * sizeof(int16_t), w.size() * sizeof(int16_t), words * sizeof(float), words * sizeof(float));
    auto &b = device.regions;
    b[0].set(x.data(), b[0].bytes());
    b[1].set(w.data(), b[1].bytes());
    for (size_t i = 2; i <= 4; ++i) b[i].set_sentinel();
    std::array<float, scale_bytes / sizeof(float)> full_weight_scale;
    full_weight_scale.fill(32767);
    require(b[5].bytes() >= sizeof(full_weight_scale), "full Wmax allocation");
    std::memcpy(b[5].initial.data() + guard, full_weight_scale.data(), sizeof(full_weight_scale));
    b[6].set_scale(32767);
    b[7].set_scale(32767.0f * 0.5f);
    b[8].set_scale(32767.0f * 0.25f);
    b[9].set_scale(0);
    phase = "cold identified K-partition owner";
    const auto opened = now();
    device.open(pd);
    std::printf("{\"event\":\"accum_config\",\"pd\":%u,\"m\":%u,\"n\":%u,\"k\":%u,\"seed\":%u,\"open_ns\":%llu}\n",
                pd, s.m, s.n, s.k, seed, (unsigned long long)(now() - opened));
    const auto linear = xdnn::Activation_t(xdnn::Activation_t::LINEAR);
    unsigned calls = 0;
    auto execute = [&](unsigned partition, unsigned wmax, Buffer &output, const char *label) {
        output.reset();
        b[9].reset();
        const unsigned k = partition ? s.k / 2 : s.k;
        const size_t col = partition ? s.k + size_t(partition - 1) * k : 0;
        const auto *a = b[0].view<int16_t>() + s.m * col;
        const auto *weights = b[1].view<int16_t>() + s.n * col;
        phase = label;
        const auto begin = now();
        const int rc = xdnn::fc_fusion<int16_t,int16_t,float,int16_t>(device.context, a, weights, output.view<float>(), s.m, s.n, k,
            false, true, b[6].view<float>(), b[wmax].view<float>(), b[9].view<float>(), k, k, s.n, 1, 0, nullptr, linear);
        const auto enqueued = now();
        sdk(xpu_wait(device.stream));
        const auto end = now();
        if (rc) {
            std::printf("{\"event\":\"accum_rejected\",\"arm\":\"%s\",\"sdk_status\":%d,\"earlier_success\":%u}\n", label, rc, calls);
            sdk(rc);
        }
        ++calls;
        b[9].check(4 * sizeof(float));
        return Timing{enqueued - begin, end - begin};
    };
    for (unsigned round = 0; round < rounds; ++round) {
        const auto full_t = execute(0, 5, b[2], "full");
        const auto lo_t = execute(1, 5, b[3], "shared-low");
        const auto hi_t = execute(2, 5, b[4], "shared-high");
        const auto full = read_y<float>(b[2]);
        const auto shared = restore_parts(read_y<float>(b[3]), read_y<float>(b[4]));
        const auto scaled_lo = execute(1, 7, b[3], "independent-low");
        const auto scaled_hi = execute(2, 8, b[4], "independent-high");
        const auto independent = restore_parts(read_y<float>(b[3]), read_y<float>(b[4]));
        for (unsigned i : {0u, 1u, 5u, 6u, 7u, 8u}) b[i].check(0);
        const auto complete = stable_rows(full, exact), partition = stable_rows(shared, same), varied = stable_rows(independent, distinct);
        const auto wrong = stable_rows(independent, same);
        std::printf("{\"event\":\"accum_round\",\"round\":%u,\"full_ns\":%llu,\"shared_split_ns\":%llu,\"distinct_split_ns\":%llu,"
                    "\"full_l2\":%.9g,\"shared_split_l2\":%.9g,\"distinct_split_l2\":%.9g,\"wrong_scale_l2\":%.9g}\n", round,
                    (unsigned long long)full_t.wait, (unsigned long long)(lo_t.wait + hi_t.wait),
                    (unsigned long long)(scaled_lo.wait + scaled_hi.wait), complete.l2, partition.l2, varied.l2, wrong.l2);
        for (unsigned col = 0; col < witness_count; ++col) {
            std::printf("{\"event\":\"accum_witness\",\"round\":%u,\"col\":%u,\"i64_low\":%lld,\"i64_high\":%lld,"
                        "\"full_reference\":%.9g,\"device_full\":%.9g,\"split_reference\":%.9g,\"device_split\":%.9g,"
                        "\"distinct_reference\":%.9g,\"device_distinct\":%.9g}\n", round, col,
                        (long long)fixture.partial[0][col], (long long)fixture.partial[1][col], double(exact[col]), double(full[col]),
                        double(same[col]), double(shared[col]), double(distinct[col]), double(independent[col]));
        }
        save("full.f32", full);
        save("split.f32", shared);
        save("distinct-scale.f32", independent);
        save("reference.f32", exact);
        save("reference-split.f32", same);
        save("reference-distinct-scale.f32", distinct);
        require(std::max({complete.l2, partition.l2, varied.l2}) <= 0.000015 && wrong.l2 > 0.30, "full K or explicit scale gate");
        if (round + 1 == rounds) save("y.bin", full);
    }
    phase = "retire K-partition owner";
    sdk(device.close());
    std::printf("{\"event\":\"accum_pass\",\"calls\":%u,\"ordinary_words\":%zu,\"witness_words\":%u}\n",
                calls, 3 * (words - witness_count) * rounds, 3u * witness_count * rounds);
}

}  // namespace

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    try {
        require(argc == 9, "expected PD M N K ROUNDS SEED XRE XDNN");
        const auto pd = number(argv[1], 1), rounds = number(argv[5], 4), seed = number(argv[6], 65535);
        const Shape s{number(argv[2], 32), number(argv[3], 1024), number(argv[4], 4096)};
        require(s.m && s.n && s.n % 64 == 0 && s.k >= 1024 && s.k % 128 == 0 && rounds, "K partition shape");
        phase = "loaded K-partition SDK identity";
        check_library(dlsym(RTLD_DEFAULT, "xpu_wait"), argv[7]);
        check_library(reinterpret_cast<const void *>(&xdnn::create_context), argv[8]);
        accum(s, pd, seed, rounds);
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "accum8 phase=%s error=%s\n", phase, error.what());
        return 1;
    }
}
