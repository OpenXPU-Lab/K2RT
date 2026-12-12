// Reuse the frozen real fixture, integer reference, and guarded allocation types.
#define main residual_reference_entry
#include "residual.cpp"
#undef main

namespace {
namespace api = baidu::xpu::api;

struct SumImage {
    const size_t extent;
    Region code;
    XPUFunc entry = nullptr;

    SumImage(const char *file, size_t size) : extent((size + 63) & ~size_t(63)), code(extent) {
        require(size > 0 && size <= 8192 && size % 4 == 0, "fused sum image length");
        const auto bytes = read_raw<uint8_t>(file, size);
        std::fill_n(code.initial.data() + guard, extent, 0);
        std::memcpy(code.initial.data() + guard, bytes.data(), size);
        code.allocate();
        code.upload();
        sdk(xpu_wait(nullptr));
        verify();
        sdk(xpu_create_cl_func(&entry, reinterpret_cast<uintptr_t>(code.data<uint8_t>()),
                               extent, 0, 12, 0, "k2rt_perf_residual_sum", true));
        require(entry, "fused sum entry");
    }

    void verify() const {
        std::vector<uint8_t> bytes;
        code.download(bytes);
        sdk(xpu_wait(nullptr));
        code.check(bytes, true);
    }

    void submit(XPUStream stream, const std::array<Region, 4> &input, Region &out,
                uint32_t elements, uint32_t count) const {
        require(elements && elements % 16 == 0 && (count == 3 || count == 4), "sum geometry");
        const uint64_t ptrs[]{reinterpret_cast<uintptr_t>(input[0].data<float>()),
                              reinterpret_cast<uintptr_t>(input[1].data<float>()),
                              reinterpret_cast<uintptr_t>(input[2].data<float>()),
                              reinterpret_cast<uintptr_t>(input[count == 4 ? 3 : 2].data<float>()),
                              reinterpret_cast<uintptr_t>(out.data<float>())};
        sdk(xpu_launch_config(4, 16, stream));
        for (unsigned i = 0; i < 5; ++i) sdk(xpu_launch_argument_set(&ptrs[i], 8, 8*i));
        sdk(xpu_launch_argument_set(&elements, 4, 40));
        sdk(xpu_launch_argument_set(&count, 4, 44));
        sdk(xpu_launch_async(entry));
    }
};

void run_fused(unsigned pd, Shape s, unsigned rounds, const char *weights, const char *activation,
               const char *image, size_t payload) {
    stage_name = "fused reference";
    const Work work(s, weights, activation);
    stage_name = "fused identity";
    int devices = 0, current = -1;
    uint64_t pci = 0, model = 0;
    sdk(xpu_device_count(&devices));
    sdk(xpu_set_device(pd));
    sdk(xpu_current_device(&current));
    sdk(xpu_device_get_attr(&pci, XPUATTR_PCI_ADDRESS, pd));
    sdk(xpu_device_get_attr(&model, XPUATTR_MODEL, pd));
    require(devices == 2 && current == int(pd) && pci == 0x100 && model == 0, "K200 identity");
    XPUStream stream = nullptr;
    sdk(xpu_stream_create(&stream));
    require(stream, "explicit stream");
    auto *ctx = api::create_context();
    require(ctx, "XDNN context");
    ctx->set_stream(stream, false);
    sdk(ctx->set_ncluster(1));
    sdk(ctx->set_nsdnn(4));
    require(ctx->get_stream() == stream && ctx->dev().type() == api::kXPU1 && ctx->max_ptr_size() == 4 &&
            ctx->ncluster() == 1 && ctx->nsdnn() == 4, "XDNN placement");
    const SumImage sum(image, payload);
    stage_name = "fused allocations";
    const auto logical_bytes = work.input.y.size() * sizeof(float);
    const auto physical_bytes = work.expected[0].size() * sizeof(float);
    std::array<Region, 2> w{Region(work.w.q[0].data(), work.w.q[0].size()), Region(work.w.q[1].data(), work.w.q[1].size())},
        x{Region(work.x.q[0].data(), work.x.q[0].size()), Region(work.x.q[1].data(), work.x.q[1].size())},
        wm{Region(work.w.max[0]), Region(work.w.max[1])}, xm{Region(work.x.max[0]), Region(work.x.max[1])};
    std::array<Region, 4> y{Region(physical_bytes), Region(physical_bytes), Region(physical_bytes), Region(physical_bytes)},
        ym{Region(0.0f), Region(0.0f), Region(0.0f), Region(0.0f)};
    Region final(logical_bytes);
    std::vector<Region *> inputs, regions;
    for (auto *set : {&w, &x, &wm, &xm}) for (auto &r : *set) inputs.push_back(&r);
    regions = inputs;
    for (auto *set : {&y, &ym}) for (auto &r : *set) regions.push_back(&r);
    regions.push_back(&final);
    for (auto *r : regions) r->allocate();
    std::vector<const Region *> checked(regions.begin(), regions.end());
    checked.push_back(&sum.code);
    for (size_t i = 0; i < checked.size(); ++i) {
        for (size_t j = i+1; j < checked.size(); ++j) {
            const auto a = uintptr_t(checked[i]->base), b = uintptr_t(checked[j]->base);
            require(a + checked[i]->initial.size() <= b || b + checked[j]->initial.size() <= a, "device view overlap");
        }
    }
    for (auto *r : regions) r->upload();
    sdk(xpu_wait(nullptr));
    std::vector<uint8_t> raw;
    for (auto *r : regions) { r->download(raw); sdk(xpu_wait(nullptr)); r->check(raw, true); }
    stage_name = "fused submit and check";
    std::vector<float> logical(work.input.y.size());
    std::array<unsigned, 3> order{1,3,4};
    unsigned fc_launches = 0, add_launches = 0;
    for (unsigned round = 0; round < rounds; ++round) {
        for (unsigned count : order) {
            const auto start = now();
            for (unsigned j = 0; j < count; ++j) {
                const auto a = terms[j][0], b = terms[j][1];
                sdk(k2rt_xdnn_fc_i8(ctx, physical_m,s.n,s.k,x[a].data<int8_t>(),w[b].data<int8_t>(),
                                   y[j].data<float>(),xm[a].data<float>(),wm[b].data<float>(),ym[j].data<float>()));
                ++fc_launches;
            }
            if (count > 1) {
                sum.submit(stream, y, final, logical.size(), count);
                ++add_launches;
            }
            const auto submitted = now();
            sdk(xpu_wait(stream));
            const auto complete = now();
            const Region &output = count == 1 ? y[0] : final;
            sdk(xpu_memcpy(logical.data(), output.data<float>(), logical_bytes, XPU_DEVICE_TO_HOST));
            sdk(xpu_wait(nullptr));
            const auto readback = now();
            output.download(raw);
            sdk(xpu_wait(nullptr));
            output.check(raw, false);
            Error reconstructed;
            size_t outside = 0;
            for (size_t i = 0; i < logical.size(); ++i) {
                float want = work.expected[0][i];
                double magnitude = std::abs(want);
                for (unsigned j = 1; j < count; ++j) {
                    want += work.expected[j][i];
                    magnitude += std::abs(work.expected[j][i]);
                }
                outside += std::abs(double(logical[i]) - want) > 1e-4 + magnitude * 5e-6;
                reconstructed.add(logical[i], want);
            }
            const auto q8 = compare(logical, work.input.y);
            std::printf("{\"event\":\"device_accumulate_sample\",\"mode\":\"fused\",\"round\":%u,\"terms\":%u,"
                        "\"pd\":%u,\"n\":%u,\"k\":%u,\"logical_t\":%u,\"sdk_status\":0,"
                        "\"start_ns\":%llu,\"submitted_ns\":%llu,\"complete_ns\":%llu,\"readback_ns\":%llu,"
                        "\"output_read_bytes\":%zu,\"outside_integer_bound\":%zu,\"l2_vs_ordered_terms\":%.10g,"
                        "\"l2_vs_q8_f32\":%.10g,\"max_abs_vs_q8_f32\":%.10g}\n",
                        round,count,pd,s.n,s.k,s.t,(unsigned long long)start,(unsigned long long)submitted,
                        (unsigned long long)complete,(unsigned long long)readback,logical_bytes,outside,
                        reconstructed.l2(),q8.l2(),q8.max_abs);
            require(outside == 0 && reconstructed.l2() <= 5e-6, "fused sum ordered numeric gate");
        }
        std::reverse(order.begin(), order.end());
    }
    for (const auto &part : y) {
        part.download(raw);
        sdk(xpu_wait(nullptr));
        part.check(raw, false);
        for (size_t i = logical.size(); i < work.expected[0].size(); ++i) {
            float padded;
            std::memcpy(&padded,raw.data()+guard+i*sizeof(float),sizeof(float));
            require(padded == 0.0f, "nonzero physical padding");
        }
    }
    for (auto *r : inputs) { r->download(raw); sdk(xpu_wait(nullptr)); r->check(raw, true); }
    sum.verify();
    for (auto it = regions.rbegin(); it != regions.rend(); ++it) (*it)->close();
    api::destroy_context(ctx);
    sdk(xpu_stream_destroy(stream));
    std::printf("{\"event\":\"device_accumulate_pass\",\"fc_launches\":%u,\"add_launches\":%u}\n",
                fc_launches, add_launches);
}
}

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    try {
        require(argc == 10, "expected PD T ROUNDS XRE XDNN W_Q8 X_F32 IMAGE PAYLOAD_BYTES");
        const unsigned pd = std::stoul(argv[1]), t = std::stoul(argv[2]), rounds = std::stoul(argv[3]);
        require(pd <= 1 && (t == 1 || t == 28) && (rounds == 1 || rounds == 5), "explicit fused case");
        const void *symbols[]{dlsym(RTLD_DEFAULT, "xpu_wait"), reinterpret_cast<const void *>(&api::create_context)};
        for (unsigned i = 0; i < 2; ++i) {
            Dl_info info{};
            require(symbols[i] && dladdr(symbols[i], &info) && info.dli_fname &&
                    std::filesystem::canonical(info.dli_fname) == std::filesystem::canonical(argv[4+i]), "loaded SDK identity");
        }
        run_fused(pd, Shape{2048,2048,t}, rounds, argv[6], argv[7], argv[8], std::stoul(argv[9]));
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "residual fused stage=%s error=%s\n", stage_name, e.what());
        return 1;
    }
}
