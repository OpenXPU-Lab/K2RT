#define main crt_host_check_entry
#include "crt_check.cpp"
#undef main
#include "device_plan.hpp"
#include <cstring>

namespace {
namespace dev = k2rt_crt_device;
constexpr size_t board_budget = size_t(192) << 20;

struct MergeImage {
    std::vector<uint8_t> content;
    Region code;
    XPUFunc handle = nullptr;

    MergeImage(const char *path, size_t length)
        : content(read_exact<uint8_t>(path, length)), code{(length + 63) & ~size_t(63)} {
        require(length && length <= 8192 && length % 4 == 0, "image size");
        content.resize(code.bytes, 0);
    }
    void register_image() {
        code.upload(content.data());
        sdk(xpu_wait(nullptr));
        verify();
        sdk(xpu_create_cl_func(&handle, reinterpret_cast<uintptr_t>(code.data()), code.bytes, 0, 15, 0,
                               "k2rt_crt_merge", true));
        require(handle, "admitted merge image");
    }
    void verify() const {
        std::vector<uint8_t> actual(content.size());
        code.read(actual.data());
        sdk(xpu_wait(nullptr));
        require(actual == content, "merge code modified");
    }
    void enqueue(XPUStream stream, const std::array<void *, dev::max_factors> &residues,
                 const Region &output, const Region &plan, uint32_t elements) const {
        sdk(xpu_launch_config(4, 16, stream));
        unsigned offset = 0;
        for (const void *ptr : residues) {
            const uint64_t raw = reinterpret_cast<uintptr_t>(ptr);
            sdk(xpu_launch_argument_set(&raw, sizeof(raw), offset));
            offset += sizeof(raw);
        }
        for (const auto *region : {&output, &plan}) {
            const uint64_t raw = reinterpret_cast<uintptr_t>(region->data());
            sdk(xpu_launch_argument_set(&raw, sizeof(raw), offset));
            offset += sizeof(raw);
        }
        sdk(xpu_launch_argument_set(&elements, sizeof(elements), offset));
        sdk(xpu_launch_async(handle));
    }
};

void allocate_guarded(const std::vector<Region *> &regions) {
    size_t reserved = 0;
    for (const auto *region : regions) reserved += region->bytes + 2 * guard_bytes;
    require(reserved <= board_budget - (size_t(64) << 20), "CRT device residency budget");
    for (size_t i = 0; i < regions.size(); ++i) {
        auto &region = *regions[i];
        region.allocate();
        for (size_t j = 0; j < i; ++j) {
            const auto &prior = *regions[j];
            require(region.end() <= reinterpret_cast<uintptr_t>(prior.base) ||
                    prior.end() <= reinterpret_cast<uintptr_t>(region.base), "overlapping CRT buffers");
        }
    }
    for (const auto *region : regions) region->guard();
    std::printf("{\"event\":\"crt_device_residency\",\"region_bytes\":%zu,\"context_allowance_bytes\":67108864}\n",
                reserved);
}

void verify_immutable_plan(const Region &region, const dev::Plan &expected) {
    dev::Plan readback{};
    region.read(&readback);
    sdk(xpu_wait(nullptr));
    require(std::memcmp(&readback, &expected, sizeof(readback)) == 0, "CRT plan changed");
}

void close_regions(const std::vector<Region *> &regions) {
    for (const auto *region : regions) region->verify();
    for (auto it = regions.rbegin(); it != regions.rend(); ++it) sdk(xpu_free((*it)->base));
}

void qualify(unsigned pd, Shape s, MergeImage &merge) {
    const crt::Plan plan(s.k);
    const auto wire = crt::device_plan(plan, s.k);
    const size_t count = size_t(s.m) * s.n;
    const size_t bytes = count * sizeof(int32_t);
    std::vector<Region> residues(wire.count, Region{bytes});
    Region device_plan{sizeof(wire)}, output{bytes};
    std::vector<Region *> regions{&merge.code, &device_plan, &output};
    for (auto &r : residues) regions.push_back(&r);
    stage = "qualify identity and allocations";
    select_device(pd);
    XPUStream stream = nullptr;
    sdk(xpu_stream_create(&stream));
    allocate_guarded(regions);
    merge.register_image();
    device_plan.upload(&wire);
    sdk(xpu_wait(nullptr));
    std::vector<int32_t> expected(count), actual(count, INT32_MIN + 1);
    output.upload(actual.data());
    sdk(xpu_wait(nullptr));
    const auto bound = static_cast<int32_t>(wire.dot_bound);
    for (size_t i = 0; i < count; ++i)
        expected[i] = i < 2 ? (i ? -bound : bound) : int32_t(mix(static_cast<uint32_t>(i)) % (2u * bound + 1)) - bound;
    std::array<void *, dev::max_factors> pointers{};
    std::vector<float> input(count);
    for (unsigned f = 0; f < wire.count; ++f) {
        const int p = static_cast<int>(wire.factors[f].modulus), limit = static_cast<int>(wire.factors[f].dot_bound);
        for (size_t i = 0; i < count; ++i) {
            const int mod = crt::positive_mod(expected[i], p);
            const int value = i % 2 ? -limit + crt::positive_mod(mod + limit, p) : limit - crt::positive_mod(limit - mod, p);
            input[i] = static_cast<float>(value);
        }
        if (f == 0) {
            input[2] = std::numeric_limits<float>::quiet_NaN();
            input[3] = std::numeric_limits<float>::infinity();
            input[4] = 0.5f;
            input[5] = static_cast<float>(limit + 1);
        }
        residues[f].upload(input.data());
        sdk(xpu_wait(nullptr));
        pointers[f] = residues[f].data();
    }
    for (size_t i = 2; i < 6; ++i) expected[i] = dev::invalid;
    for (size_t i = wire.count; i < pointers.size(); ++i) pointers[i] = pointers[0];
    stage = "qualify launch and read";
    const auto start = now();
    merge.enqueue(stream, pointers, output, device_plan, static_cast<uint32_t>(count));
    const auto submitted = now();
    sdk(xpu_wait(stream));
    const auto finished = now();
    output.read(actual.data());
    sdk(xpu_wait(nullptr));
    require(actual == expected, "CRT device qualification output differs");
    std::printf("{\"event\":\"crt_device_qualify\",\"k\":%u,\"terms\":%u,\"words\":%zu,\"invalid_words\":4,"
                "\"submit_ns\":%llu,\"wait_ns\":%llu}\n", s.k, wire.count, count,
                (unsigned long long)(submitted - start), (unsigned long long)(finished - submitted));
    verify_immutable_plan(device_plan, wire);
    merge.verify();
    close_regions(regions);
    sdk(xpu_stream_destroy(stream));
}

void map(const std::vector<int8_t> &source, int prime, std::vector<int8_t> &target) {
    const auto code = crt::code_table(prime);
    for (size_t i = 0; i < source.size(); ++i) target[i] = code[uint8_t(source[i])];
}

void device_chain(unsigned pd, Shape s, unsigned rounds, const Operands &original, MergeImage &merge) {
    const crt::Plan plan(s.k);
    const auto wire = crt::device_plan(plan, s.k);
    const size_t terms = wire.count, count = s.y_size();
    std::vector<Region> x(terms, Region{s.x_size()}), w(terms, Region{s.w_size()}),
        y(terms, Region{s.y_size() * sizeof(float)}), ym(terms, Region{64});
    Region device_plan{sizeof(wire)}, output{count * sizeof(int32_t)}, scale_a{64}, scale_w{64};
    std::vector<Region *> regions{&merge.code, &device_plan, &output, &scale_a, &scale_w};
    for (auto *group : {&x, &w, &y, &ym}) for (auto &r : *group) regions.push_back(&r);
    stage = "chain identity and allocations";
    select_device(pd);
    XPUStream stream = nullptr;
    void *context = nullptr;
    sdk(xpu_stream_create(&stream));
    sdk(kl1m_open(stream, &context));
    allocate_guarded(regions);
    merge.register_image();
    device_plan.upload(&wire);
    std::array<float, 16> unit{}, zeros{};
    unit.fill(127.0f);
    scale_a.upload(unit.data());
    scale_w.upload(unit.data());
    for (const auto &region : ym) region.upload(zeros.data());
    sdk(xpu_wait(nullptr));

    stage = "cold preshared weight residues";
    std::vector<int8_t> encoded_w(s.w_size()), encoded_x(s.x_size());
    std::array<void *, dev::max_factors> products{};
    const auto cold_start = now();
    for (size_t term = 0; term < terms; ++term) {
        map(original.w, plan.factors[term].modulus, encoded_w);
        w[term].upload(encoded_w.data());
        sdk(xpu_wait(nullptr));
        products[term] = y[term].data();
    }
    for (size_t term = terms; term < products.size(); ++term) products[term] = products[0];
    std::printf("{\"event\":\"crt_device_weight_residency\",\"k\":%u,\"n\":%u,\"terms\":%zu,"
                "\"cold_weight_ns\":%llu,\"weight_h2d_bytes\":%zu}\n",
                s.k, s.n, terms, (unsigned long long)(now() - cold_start), terms * s.w_size());

    stage = "independent original integer oracle";
    std::vector<int32_t> expected(count), reconstructed(count, INT32_MIN + 1);
    for (unsigned t = 0; t < s.m; ++t)
        for (unsigned row = 0; row < s.n; ++row)
            expected[size_t(t) * s.n + row] = dot(original.x.data() + size_t(t) * s.k,
                                                 original.w.data() + size_t(row) * s.k, s.k);
    ModResult part{std::vector<float>(count), std::vector<int32_t>(count)};
    Operands remapped{std::vector<int8_t>(s.x_size()), std::vector<int8_t>(s.w_size())};
    for (unsigned round = 0; round < rounds; ++round) {
        std::fill(reconstructed.begin(), reconstructed.end(), INT32_MIN + 1);
        output.upload(reconstructed.data());
        sdk(xpu_wait(nullptr));
        stage = "dynamic activation modulo and upload";
        uint64_t encode_ns = 0, upload_ns = 0;
        const auto start = now();
        for (size_t term = 0; term < terms; ++term) {
            const auto t0 = now();
            map(original.x, plan.factors[term].modulus, encoded_x);
            const auto t1 = now();
            x[term].upload(encoded_x.data());
            sdk(xpu_wait(nullptr));
            const auto t2 = now();
            encode_ns += t1 - t0;
            upload_ns += t2 - t1;
        }
        const auto ready = now();
        stage = "same-stream XDNN modulo products";
        for (size_t term = 0; term < terms; ++term) {
            std::array<void *, 16> args{};
            args[0] = x[term].data(); args[4] = w[term].data(); args[8] = y[term].data();
            args[2] = scale_a.data(); args[6] = scale_w.data(); args[12] = ym[term].data();
            sdk(kl1m_run(context, stream, physical_m, s.n, s.k, 1, args.data()));
        }
        const auto fc_submitted = now();
        stage = "same-stream CRT reconstruction";
        merge.enqueue(stream, products, output, device_plan, static_cast<uint32_t>(count));
        const auto submitted = now();
        sdk(xpu_wait(stream));
        const auto finished = now();
        stage = "read integer result and verify SDK products";
        output.read(reconstructed.data());
        sdk(xpu_wait(nullptr));
        const auto host_result = now();
        require(reconstructed == expected, "device CRT output differs from raw integer oracle");
        for (size_t term = 0; term < terms; ++term) {
            y[term].read(part.raw.data());
            sdk(xpu_wait(nullptr));
            for (size_t i = 0; i < count; ++i) part.integer[i] = integer_from_float(part.raw[i]);
            encode(original, plan.factors[term].modulus, remapped);
            verify_mod(s, remapped, part, plan.factors[term].modulus);
        }
        std::printf("{\"event\":\"crt_device_chain\",\"round\":%u,\"physical_m\":%u,\"logical_m\":%u,"
                    "\"words\":%zu,\"activation_encode_ns\":%llu,\"activation_upload_ns\":%llu,\"fc_submit_ns\":%llu,"
                    "\"merge_submit_ns\":%llu,\"stream_wait_ns\":%llu,\"result_read_ns\":%llu,\"host_result_ns\":%llu,"
                    "\"verified_ns\":%llu,\"activation_h2d_bytes\":%zu,\"result_d2h_bytes\":%zu}\n",
                    round, physical_m, s.m, count, (unsigned long long)encode_ns, (unsigned long long)upload_ns,
                    (unsigned long long)(fc_submitted - ready), (unsigned long long)(submitted - fc_submitted),
                    (unsigned long long)(finished - submitted), (unsigned long long)(host_result - finished),
                    (unsigned long long)(host_result - start), (unsigned long long)(now() - host_result),
                    terms * s.x_size(), count * sizeof(int32_t));
    }
    stage = "verify immutable slots and close";
    std::array<float, 16> read_a{}, read_w{}, read_y{};
    scale_a.read(read_a.data());
    scale_w.read(read_w.data());
    sdk(xpu_wait(nullptr));
    require(read_a == unit && read_w == unit, "unit scaling slot changed");
    for (const auto &region : ym) {
        region.read(read_y.data());
        sdk(xpu_wait(nullptr));
        for (size_t i = 0; i < read_y.size(); ++i)
            require(i < 4 ? std::isfinite(read_y[i]) : read_y[i] == 0.0f, "CRT product scale guard");
    }
    verify_immutable_plan(device_plan, wire);
    merge.verify();
    sdk(kl1m_destroy(context));
    close_regions(regions);
    sdk(xpu_stream_destroy(stream));
}
}

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    try {
        require(argc == 11 || argc == 13, "expected MODE PD N K M ROUNDS XRE XDNN IMAGE LENGTH [W X]");
        const std::string mode(argv[1]);
        const bool real = mode == "real", qualification = mode == "qualify";
        require((real && argc == 13) || ((mode == "device" || qualification) && argc == 11), "operation mode");
        const unsigned pd = number(argv[2], 1), rounds = number(argv[6], 3);
        const Shape shape{number(argv[3], 4096), number(argv[4], 8192), number(argv[5], physical_m)};
        require(shape.n >= 128 && shape.k >= 128 && shape.n % 32 == 0 && shape.k % 128 == 0 &&
                shape.m && rounds, "CRT device geometry");
        if (real) require(shape.n == 2048 && shape.k == 2048 && (shape.m == 1 || shape.m == 28), "real fixture");
        if (qualification) require(rounds == 1, "single qualification launch");
        stage = "SDK and image identity";
        check_library(dlsym(RTLD_DEFAULT, "xpu_wait"), argv[7]);
        check_library(reinterpret_cast<const void *>(&xdnn::create_context), argv[8]);
        MergeImage image(argv[9], number(argv[10], 8192));
        if (qualification) qualify(pd, shape, image);
        else device_chain(pd, shape, rounds, real ? real_projection(shape, argv[11], argv[12]) : synthetic(shape, false), image);
        std::printf("{\"event\":\"crt_device_pass\",\"mode\":\"%s\"}\n", mode.c_str());
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "CRT device stage=%s error=%s\n", stage, error.what());
        return 1;
    }
}
