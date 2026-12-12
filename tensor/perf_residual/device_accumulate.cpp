// Keep the already staged CPU oracle and allocation checks byte-for-byte.
#define main residual_reference_entry
#include "residual.cpp"
#undef main

namespace {
namespace api = baidu::xpu::api;

struct PinnedAdd {
    static constexpr size_t payload_bytes = 784, extent = 832;
    Region code{extent};
    XPUFunc entry = nullptr;

    explicit PinnedAdd(const char *path) {
        if (!path) return;
        const auto payload = read_raw<uint8_t>(path, payload_bytes);
        std::fill_n(code.initial.data() + guard, extent, 0);
        std::memcpy(code.initial.data() + guard, payload.data(), payload.size());
        code.allocate();
        code.upload();
        sdk(xpu_wait(nullptr));
        verify();
        const auto address = reinterpret_cast<uintptr_t>(code.data<uint8_t>());
        sdk(xpu_create_cl_func(&entry, address, extent, 0, 7, 0, "k2rt_v03_add", true));
        require(entry, "pinned KL1 add registration");
    }

    void verify() const {
        if (!code.base) return;
        std::vector<uint8_t> actual;
        code.download(actual);
        sdk(xpu_wait(nullptr));
        code.check(actual, true);
    }

    void launch(XPUStream stream, const Region &left, const Region &right, const Region &out, uint32_t tokens) const {
        require(entry && tokens > 0 && tokens <= 28 && &left != &out && &right != &out, "KL1 add launch views");
        const uint64_t args[]{reinterpret_cast<uintptr_t>(left.data<float>()),
                              reinterpret_cast<uintptr_t>(right.data<float>()),
                              reinterpret_cast<uintptr_t>(out.data<float>())};
        sdk(xpu_launch_config(4, 16, stream));
        for (unsigned i = 0; i < 3; ++i) sdk(xpu_launch_argument_set(&args[i], 8, i * 8));
        sdk(xpu_launch_argument_set(&tokens, 4, 24));
        sdk(xpu_launch_async(entry));
    }
};

float reference_at(const Work &work, unsigned count, size_t i) {
    float sum = work.expected[0][i];
    for (unsigned j = 1; j < count; ++j) sum += work.expected[j][i];
    return sum;
}

bool trial(unsigned pd, Shape s, unsigned rounds, const std::string &mode,
           const char *weights, const char *activation, const char *addfile) {
    const bool probe = mode == "beta-probe", use_add = mode == "add";
    stage_name = "device-accumulate reference";
    const Work work(s, weights, activation);
    stage_name = "device-accumulate identity";
    int count_devices = 0, current = -1;
    uint64_t pci = 0, model = 0;
    sdk(xpu_device_count(&count_devices));
    sdk(xpu_set_device(pd));
    sdk(xpu_current_device(&current));
    sdk(xpu_device_get_attr(&pci, XPUATTR_PCI_ADDRESS, pd));
    sdk(xpu_device_get_attr(&model, XPUATTR_MODEL, pd));
    require(count_devices == 2 && current == int(pd) && pci == 0x100 && model == 0, "K200 identity");
    XPUStream stream = nullptr;
    sdk(xpu_stream_create(&stream));
    require(stream != nullptr, "explicit stream missing");
    auto *ctx = api::create_context();
    require(ctx, "XDNN context missing");
    ctx->set_stream(stream, false);
    sdk(ctx->set_ncluster(1));
    sdk(ctx->set_nsdnn(4));
    require(ctx->get_stream() == stream && ctx->dev().type() == api::kXPU1 && ctx->max_ptr_size() == 4 &&
            ctx->ncluster() == 1 && ctx->nsdnn() == 4, "XDNN placement");
    stage_name = "device-accumulate allocations";
    const PinnedAdd add(addfile);
    const auto physical_bytes = work.expected[0].size() * sizeof(float);
    const auto logical_bytes = work.input.y.size() * sizeof(float);
    std::array<Region, 2> w{Region(work.w.q[0].data(), work.w.q[0].size()), Region(work.w.q[1].data(), work.w.q[1].size())},
        x{Region(work.x.q[0].data(), work.x.q[0].size()), Region(work.x.q[1].data(), work.x.q[1].size())},
        wm{Region(work.w.max[0]), Region(work.w.max[1])}, xm{Region(work.x.max[0]), Region(work.x.max[1])},
        sum{Region(logical_bytes), Region(logical_bytes)};
    std::array<Region, 4> y{Region(physical_bytes), Region(physical_bytes), Region(physical_bytes), Region(physical_bytes)},
        ym{Region(0.0f), Region(0.0f), Region(0.0f), Region(0.0f)};
    std::vector<Region *> inputs, regions;
    for (auto *set : {&w, &x, &wm, &xm}) for (auto &r : *set) inputs.push_back(&r);
    regions = inputs;
    if (use_add) for (auto &r : sum) regions.push_back(&r);
    for (auto *set : {&y, &ym}) for (auto &r : *set) regions.push_back(&r);
    for (auto *r : regions) r->allocate();
    for (size_t i = 0; i < regions.size(); ++i) {
        for (size_t j = i+1; j < regions.size(); ++j) {
            const auto a = uintptr_t(regions[i]->base), b = uintptr_t(regions[j]->base);
            require(a + regions[i]->initial.size() <= b || b + regions[j]->initial.size() <= a, "device view overlap");
        }
    }
    for (auto *r : regions) r->upload();
    sdk(xpu_wait(nullptr));
    std::vector<uint8_t> raw;
    for (auto *r : regions) { r->download(raw); sdk(xpu_wait(nullptr)); r->check(raw, true); }
    const api::Activation_t linear(api::Activation_t::LINEAR);
    auto fc = [&](unsigned index, Region &dest, float beta) {
        const auto a = terms[index][0], b = terms[index][1];
        return api::fc_fusion<int8_t,int8_t,float,int8_t>(ctx, x[a].data<int8_t>(), w[b].data<int8_t>(),
            dest.data<float>(), physical_m,s.n,s.k,false,true,xm[a].data<float>(),wm[b].data<float>(),
            ym[index].data<float>(),s.k,s.k,s.n,1.0f,beta,nullptr,linear);
    };
    stage_name = "device-accumulate submit";
    std::vector<float> logical(work.input.y.size());
    std::vector<unsigned> order = probe ? std::vector<unsigned>{2} : std::vector<unsigned>{1, 3, 4};
    unsigned launches = 0, add_launches = 0;
    bool pass = true;
    for (unsigned round = 0; round < rounds && pass; ++round) {
        for (unsigned count : order) {
            const auto start = now();
            int status = 0;
            for (unsigned j = 0; j < count; ++j) {
                status = fc(j, use_add ? y[j] : y[0], j && !use_add ? 1.0f : 0.0f);
                if (status) break;
                ++launches;
            }
            const Region *result = &y[0];
            if (!status && use_add) {
                for (unsigned j = 1; j < count; ++j) {
                    Region &next = sum[(j-1) % 2];
                    add.launch(stream, *result, y[j], next, s.t);
                    result = &next;
                    ++add_launches;
                }
            }
            const auto submitted = now();
            sdk(xpu_wait(stream));
            const auto complete = now();
            sdk(xpu_memcpy(logical.data(), result->data<float>(), logical_bytes, XPU_DEVICE_TO_HOST));
            sdk(xpu_wait(nullptr));
            const auto readback = now();
            for (auto *r : {result, static_cast<const Region *>(&y[0])}) {
                r->download(raw);
                sdk(xpu_wait(nullptr));
                r->check(raw, false);
                if (r == &y[0]) {
                    for (size_t i = logical.size(); i < work.expected[0].size(); ++i) {
                        float padded;
                        std::memcpy(&padded, raw.data() + guard + i*sizeof(float), sizeof(float));
                        require(padded == 0.0f, "nonzero physical padding");
                    }
                }
            }
            Error reconstructed, last_only, first_only;
            size_t outside_bound = 0;
            for (size_t i = 0; i < logical.size(); ++i) {
                const auto expected = reference_at(work, count, i);
                double magnitude = 0.0;
                for (unsigned p = 0; p < count; ++p) magnitude += std::abs(work.expected[p][i]);
                outside_bound += std::abs(double(logical[i]) - expected) > 1e-4 + magnitude * 5e-6;
                reconstructed.add(logical[i], expected);
                last_only.add(logical[i], work.expected[count-1][i]);
                first_only.add(logical[i], work.expected[0][i]);
            }
            const auto q8 = compare(logical, work.input.y);
            pass = status == 0 && outside_bound == 0 && reconstructed.l2() <= 5.0e-6;
            std::printf("{\"event\":\"device_accumulate_sample\",\"mode\":\"%s\",\"round\":%u,\"terms\":%u,"
                        "\"pd\":%u,\"n\":%u,\"k\":%u,\"logical_t\":%u,\"sdk_status\":%d,"
                        "\"start_ns\":%llu,\"submitted_ns\":%llu,\"complete_ns\":%llu,\"readback_ns\":%llu,"
                        "\"output_read_bytes\":%zu,\"outside_integer_bound\":%zu,\"l2_vs_ordered_terms\":%.10g,"
                        "\"l2_vs_first_only\":%.10g,\"l2_vs_last_only\":%.10g,\"l2_vs_q8_f32\":%.10g,"
                        "\"max_abs_vs_q8_f32\":%.10g}\n",
                        mode.c_str(), round, count, pd, s.n, s.k, s.t, status,
                        (unsigned long long)start, (unsigned long long)submitted,
                        (unsigned long long)complete, (unsigned long long)readback, logical_bytes,
                        outside_bound, reconstructed.l2(), first_only.l2(), last_only.l2(), q8.l2(), q8.max_abs);
            if (!pass) break;
        }
        std::reverse(order.begin(), order.end());
    }
    stage_name = "device-accumulate retire";
    for (auto *r : inputs) { r->download(raw); sdk(xpu_wait(nullptr)); r->check(raw, true); }
    if (use_add) add.verify();
    for (auto it = regions.rbegin(); it != regions.rend(); ++it) (*it)->close();
    api::destroy_context(ctx);
    sdk(xpu_stream_destroy(stream));
    // A created code handle retains its process lifetime, as in perf_controls.
    if (pass) std::printf("{\"event\":\"device_accumulate_pass\",\"fc_launches\":%u,\"add_launches\":%u}\n",
                          launches, add_launches);
    return pass;
}
}

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    try {
        require(argc == 7 || argc == 9 || argc == 10, "expected MODE PD T ROUNDS XRE XDNN [W_Q8 X_F32 [ADD]]");
        const std::string mode = argv[1];
        const bool probe = mode == "beta-probe";
        const unsigned pd = std::stoul(argv[2]), t = std::stoul(argv[3]), rounds = std::stoul(argv[4]);
        const bool valid_probe = probe && argc == 7 && t == 28 && rounds == 1;
        const bool valid_real = ((mode == "beta" && argc == 9) || (mode == "add" && argc == 10)) &&
                                (t == 1 || t == 28) && (rounds == 1 || rounds == 5);
        require(pd <= 1 && (valid_probe || valid_real), "device accumulation case contract");
        const void *symbols[]{dlsym(RTLD_DEFAULT, "xpu_wait"), reinterpret_cast<const void *>(&api::create_context)};
        for (unsigned i = 0; i < 2; ++i) {
            Dl_info info{};
            require(symbols[i] && dladdr(symbols[i], &info) && info.dli_fname &&
                    std::filesystem::canonical(info.dli_fname) == std::filesystem::canonical(argv[5 + i]), "loaded SDK identity");
        }
        const unsigned width = probe ? 128 : 2048;
        return trial(pd, Shape{width, width, t}, rounds, mode, argc >= 9 ? argv[7] : nullptr,
                     argc >= 9 ? argv[8] : nullptr, argc == 10 ? argv[9] : nullptr) ? 0 : 4;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "residual device accumulate stage=%s error=%s\n", stage_name, e.what());
        return 1;
    }
}
