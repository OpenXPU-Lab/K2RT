// Included by the standalone request-scale checker build, which shares the XDNN driver and guards.
#include "independent.hpp"

namespace {

struct IndependentOracle {
    std::vector<int32_t> dots;
    Floats integer, fp64;

    IndependentOracle(const std::vector<Request> &requests, const Workload &work, const IndependentPrepared &prepared) {
        const auto &tensor = prepared.tensors;
        const auto code = [](float x, double max) {
            return max == 0 ? 0 : int(std::copysign(std::floor(std::abs(double(x)) * 127.0 / max + 0.5), x));
        };
        double wmax = 0;
        for (const auto value : work.weight) wmax = std::max(wmax, std::abs(double(value)));
        std::vector<int> weight(work.weight.size());
        for (unsigned o = 0; o < tensor.pn; ++o) {
            for (unsigned i = 0; i < tensor.pk; ++i) {
                int q = 0;
                if (o < work.n && i < work.k) {
                    const size_t pos = size_t(o) * work.k + i;
                    q = weight[pos] = code(work.weight[pos], wmax);
                }
                require(tensor.w[size_t(o) * tensor.pk + i] == q, "wrong shared weight code or padding");
            }
        }
        size_t at = 0;
        for (const auto &request : requests) {
            double amax = 0;
            for (const auto value : request.input) amax = std::max(amax, std::abs(double(value)));
            const double scale = amax * wmax / (127.0 * 127.0);
            Floats row(work.k);
            std::vector<int> xq(work.k);
            for (unsigned r = 0; r < request.rows; ++r, ++at) {
                require(prepared.row_factors[at] == scale, "request multiplier differs");
                for (unsigned i = 0; i < tensor.pk; ++i) {
                    int q = 0;
                    if (i < work.k) {
                        row[i] = direct(request, r, i, false);
                        q = xq[i] = code(row[i], amax);
                    }
                    require(tensor.x[at * tensor.pk + i] == q, "wrong request code or padding");
                }
                for (unsigned o = 0; o < work.n; ++o) {
                    int32_t dot = 0;
                    double value = 0;
                    for (unsigned i = work.k; i-- > 0;) {
                        const size_t j = size_t(o) * work.k + i;
                        dot += xq[i] * weight[j];
                        value += double(row[i]) * work.weight[j];
                    }
                    dots.push_back(dot);
                    integer.push_back(float(double(dot) * scale + work.bias[o]));
                    fp64.push_back(float(value + work.bias[o]));
                }
            }
        }
    }
};

bool same_words(const Floats &a, const Floats &b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

Floats rows_from(const Floats &matrix, size_t row, size_t count, unsigned columns) {
    require(columns && matrix.size() % columns == 0 && row <= matrix.size() / columns &&
            count <= matrix.size() / columns - row, "logical output slice bounds");
    const auto begin = matrix.begin() + row * columns;
    return Floats(begin, begin + count * columns);
}

Floats shared_target(const std::vector<Request> &requests, const Workload &work, size_t first, unsigned rows) {
    const Prepared shared(requests, work.weight, work.bias, work.n, work.k);
    Floats out(size_t(rows) * work.n);
    for (unsigned row = 0; row < rows; ++row) {
        for (unsigned o = 0; o < work.n; ++o) {
            int32_t dot = 0;
            for (unsigned i = 0; i < work.k; ++i)
                dot += int(shared.x[(first + row) * shared.pk + i]) * shared.w[size_t(o) * shared.pk + i];
            out[size_t(row) * work.n + o] = float(double(dot) * shared.factor + work.bias[o]);
        }
    }
    return out;
}

size_t different_words(const Floats &actual, const Floats &expected) {
    require(actual.size() == expected.size(), "different output lengths");
    size_t count = 0;
    for (size_t i = 0; i < actual.size(); ++i)
        count += std::memcmp(&actual[i], &expected[i], sizeof(float)) != 0;
    return count;
}

struct Experiment {
    Workload work;
    std::vector<Request> solo, group, joined;
    std::vector<size_t> base_to_joined;
    size_t target_index = 0, base_first = 0, joined_first = 0;

    Experiment(const std::string &name, unsigned seed) : work(name, seed), group(work.requests) {
        require(name == "group" || name == "matrix" || name == "patch", "unknown independent workload");
        target_index = name == "group" ? 2 : name == "matrix" ? 0 : 1;
        solo.push_back(group.at(target_index));
        Request outlier = solo[0];
        if (outlier.op == Operation::matrix) {
            outlier.rows = name == "group" ? 12 : 9;
            outlier.input.resize(size_t(outlier.rows) * work.k);
        }
        outlier.input = fixture(outlier.input.size(), 0xf1ab8b37u + seed);
        for (float &f : outlier.input) f *= 4096.0f;
        Request zero = group.back();
        if (zero.op == Operation::matrix) {
            zero.rows = 2;
            zero.input.resize(size_t(zero.rows) * work.k);
        }
        std::fill(zero.input.begin(), zero.input.end(), 0);
        joined.push_back(std::move(outlier));
        size_t at = joined[0].rows;
        for (const auto &request : group) {
            base_to_joined.push_back(at);
            at += request.rows;
            joined.push_back(request);
        }
        joined.push_back(std::move(zero));
        for (size_t i = 0; i < target_index; ++i) base_first += group[i].rows;
        joined_first = base_to_joined[target_index];
    }
};

void print_timing(const char *route, unsigned round, unsigned slot, size_t blocks, size_t rows, size_t requests, const Timing &t) {
    const auto ns = t.gather + t.h2d + t.submit_wait + t.d2h + t.scatter;
    require(ns != 0, "zero timing interval");
    std::printf("{\"event\":\"independent_timing\",\"route\":\"%s\",\"round\":%u,\"slot\":%u,\"blocks\":%zu,"
                "\"host_pack_ns\":%llu,\"activation_h2d_ns\":%llu,\"enqueue_ns\":%llu,\"submit_wait_ns\":%llu,"
                "\"result_d2h_ns\":%llu,\"host_scatter_ns\":%llu,\"pipeline_ns\":%llu,\"requests_per_s\":%.9g,\"rows_per_s\":%.9g}\n",
                route, round, slot, blocks, (unsigned long long)t.gather, (unsigned long long)t.h2d,
                (unsigned long long)t.enqueue, (unsigned long long)t.submit_wait, (unsigned long long)t.d2h,
                (unsigned long long)t.scatter, (unsigned long long)ns, double(requests) * 1e9 / ns, double(rows) * 1e9 / ns);
}

}  // namespace

int main(int argc, char **argv) {
    try {
#ifdef KL1_MATH_HOST_ONLY
        require(argc == 4, "expected WORKLOAD SEED ROUNDS");
        const auto rounds = number(argv[3], 4);
#else
        require(argc == 7, "expected WORKLOAD SEED PD ROUNDS XRE XDNN");
        const auto pd = number(argv[3], 1), rounds = number(argv[4], 4);
#endif
        require(rounds && rounds % 2 == 0, "independent AB/BA rounds");
        const auto seed = number(argv[2], 65535);
        const Experiment test(argv[1], seed);
        const auto &work = test.work;
        phase = "independent host preparation";
        const IndependentPrepared solo(test.solo, work.weight, work.bias, work.n, work.k);
        const IndependentPrepared base(test.group, work.weight, work.bias, work.n, work.k);
        const auto prepare_start = now();
        const IndependentPrepared joined(test.joined, work.weight, work.bias, work.n, work.k);
        const auto prepared_ns = now() - prepare_start;
        require(solo.tensors.w == base.tensors.w && solo.tensors.w == joined.tensors.w, "weight code changed with requests");
        phase = "independent scalar references";
        const IndependentOracle solo_ref(test.solo, work, solo), base_ref(test.group, work, base), joined_ref(test.joined, work, joined);
        const unsigned target_rows = test.solo[0].rows;
        const auto negative = shared_target(test.joined, work, test.joined_first, target_rows);
        const size_t changed = different_words(negative, solo_ref.integer);
        require(changed > 0, "shared-scale negative control did not detect cross-request contamination");
        const size_t separate_count = schedule(test.joined, Route::separate).size();
        const size_t packed_count = schedule(test.joined, Route::packed).size();
        const size_t controls = schedule(test.solo, Route::separate).size() + schedule(test.group, Route::packed).size();
        std::printf("{\"event\":\"independent_config\",\"workload\":\"%s\",\"seed\":%u,\"n\":%u,\"k\":%u,\"m\":%zu,"
                    "\"requests\":%zu,\"target_rows\":%u,\"target_offset_base\":%zu,\"target_offset_joined\":%zu,"
                    "\"separate_blocks\":%zu,\"packed_blocks\":%zu,\"control_blocks\":%zu,\"shared_negative_changed\":%zu,"
                    "\"host_prepare_ns\":%llu}\n", argv[1], seed, work.n, work.k, joined.tensors.rows, test.joined.size(),
                    target_rows, test.base_first, test.joined_first, separate_count, packed_count, controls, changed,
                    (unsigned long long)prepared_ns);

#ifndef KL1_MATH_HOST_ONLY
        phase = "SDK library identity";
        check_library(dlsym(RTLD_DEFAULT, "xpu_wait"), argv[5]);
        check_library(reinterpret_cast<const void *>(&baidu::xpu::api::create_context), argv[6]);
        Device device(joined.tensors);
        const auto cold_start = now();
        device.open(pd, joined.tensors);
        std::printf("{\"event\":\"independent_device\",\"pd\":%u,\"open_upload_audit_ns\":%llu}\n", pd,
                    (unsigned long long)(now() - cold_start));
#endif
        const auto execute = [&](const IndependentPrepared &data, const IndependentOracle &reference,
                                 const std::vector<Request> &requests, Route route, Timing &timing) {
            const auto scatter = [&](Block b, const Floats &physical, Floats &result) {
                data.scatter(b, physical, work.bias, result);
            };
#ifdef KL1_MATH_HOST_ONLY
            const auto start = now();
            auto output = exercise_cpu(data.tensors, reference.dots, requests, route, scatter);
            timing.submit_wait = now() - start;
#else
            auto output = device.run(data.tensors, reference.dots, requests, route, timing, scatter);
#endif
            require(same_words(output, reference.integer), "independent result differs bitwise from integer reference");
            return output;
        };
        phase = "solo and inlier-only references";
        Timing solo_t, group_t;
        const auto only = execute(solo, solo_ref, test.solo, Route::separate, solo_t);
        const auto inliers = execute(base, base_ref, test.group, Route::packed, group_t);
        const auto target_group = rows_from(inliers, test.base_first, target_rows, work.n);
        require(same_words(only, target_group), "other normal requests changed the target");

        Floats results[2];
        for (unsigned round = 0; round < rounds; ++round) {
            for (unsigned slot = 0; slot < 2; ++slot) {
                const bool packing = ((round + (seed >> 1)) % 2) != slot;
                Timing timing;
                auto output = execute(joined, joined_ref, test.joined, packing ? Route::packed : Route::separate, timing);
                require(results[packing].empty() || same_words(results[packing], output), "repeat changed request outputs");
                results[packing] = std::move(output);
                print_timing(packing ? "packed" : "separate", round, slot, packing ? packed_count : separate_count,
                             joined.tensors.rows, test.joined.size(), timing);
            }
        }
#ifndef KL1_MATH_HOST_ONLY
        phase = "retire independent owner";
        sdk(device.close());
        const size_t hardware_calls = controls + rounds * (separate_count + packed_count);
        const char *engine = "xdnn";
#else
        const size_t hardware_calls = 0;
        const char *engine = "scalar_cpu";
#endif
        phase = "request invariance and full output artifacts";
        require(same_words(results[0], results[1]), "packing changed independent request output");
        const auto target_joined = rows_from(results[1], test.joined_first, target_rows, work.n);
        require(same_words(only, target_joined), "outlier changed the target request");
        size_t base_offset = 0;
        for (size_t i = 0; i < test.group.size(); ++i) {
            const unsigned count = test.group[i].rows;
            require(same_words(rows_from(inliers, base_offset, count, work.n),
                               rows_from(results[1], test.base_to_joined[i], count, work.n)), "outlier changed an inlier request");
            base_offset += count;
        }
        const Floats zero = rows_from(results[1], joined.tensors.rows - test.joined.back().rows, test.joined.back().rows, work.n);
        for (unsigned i = 0; i < test.joined.back().rows; ++i)
            require(std::memcmp(zero.data() + size_t(i) * work.n, work.bias.data(), work.n * sizeof(float)) == 0,
                    "zero request did not equal the bias bitwise");
        size_t row = 0;
        for (size_t i = 0; i < test.joined.size(); ++i) {
            const unsigned rows = test.joined[i].rows;
            const auto reference = rows_from(joined_ref.fp64, row, rows, work.n);
            const auto measured = rows_from(results[1], row, rows, work.n);
            const auto approximation = error(measured, reference);
            require(approximation.relative_l2 <= 0.025, "per-request INT8 accuracy threshold");
            std::printf("{\"event\":\"independent_request\",\"request\":%zu,\"rows\":%u,\"words\":%zu,"
                        "\"l2_vs_fp64\":%.9g,\"max_abs_vs_fp64\":%.9g}\n", i, rows, measured.size(),
                        approximation.relative_l2, approximation.max_abs);
            row += rows;
        }
        save("y.bin", results[1]);
        save("packed.f32", results[1]);
        save("separate.f32", results[0]);
        save("reference-int8.f32", joined_ref.integer);
        save("reference-fp64-rounded.f32", joined_ref.fp64);
        save("inliers.f32", inliers);
        save("target-alone.f32", only);
        save("target-inliers.f32", target_group);
        save("target-outlier.f32", target_joined);
        save("shared-scale-negative.f32", negative);
        std::printf("{\"event\":\"independent_pass\",\"calls\":%zu,\"engine\":\"%s\",\"checked_words\":%zu,"
                    "\"unchanged_inlier_requests\":%zu,\"target_words\":%zu,\"shared_negative_changed\":%zu}\n",
                    hardware_calls, engine, results[1].size(), test.group.size(), only.size(), changed);
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "math independent phase=%s error=%s\n", phase, error.what());
        return 1;
    }
}
