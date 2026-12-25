// SPDX-License-Identifier: Apache-2.0
// Include in ggml-kunlun.cpp after the buffer and activation declarations.
// No process-global workspace. Each backend retains its normal disabled mode.
struct K2Bridge {
    kunlun::CommonQ4Workspace original[2];
    kunlun::CommonQ4Workspace * shared = nullptr;
    k2rt_dense_q4_api_v11 api{};
    k2rt_dense_q4 * handle = nullptr;
    std::thread::id thread;
    // Diagnostics only. Record completed logical calls without tensor data,
    // device addresses, layer numbers, or inserted stream synchronization.
    struct Shape {
        int k, n, m;
        size_t ordinary, prepared;
    };
    bool census = false;
    std::vector<Shape> shapes;
    void observe(int k, int n, int m, bool prepared) {
        if (!census || !handle) return;
        for (auto & s : shapes) {
            if (s.k == k && s.n == n && s.m == m) {
                ++(prepared ? s.prepared : s.ordinary);
                return;
            }
        }
        shapes.push_back({k,n,m,size_t(!prepared),size_t(prepared)});
    }
    size_t graphs = 0, ordinary[2] = {}, lease[2] = {}, bypass = 0;
    size_t allocated_x = 0, allocated_y = 0;
    uint64_t pci = 0;
    bool requested = false;

    kunlun::CommonQ4Workspace & operator[](int pd) {
        return pd == 0 && shared ? *shared : original[pd];
    }
    const kunlun::CommonQ4Workspace & operator[](int pd) const {
        return pd == 0 && shared ? *shared : original[pd];
    }

    static void require(k2rt_status rc, const char * op) {
        if (rc != K2RT_OK) {
            std::fprintf(stderr, "K2RT graph error stage=%s status=%d\n", op, int(rc));
            GGML_ABORT("K2RT graph failed");
        }
    }
    void configure(int pd) {
        const char * enabled = std::getenv("K2RT_KL1_GRAPH");
        if (pd || !enabled || !std::strcmp(enabled, "0")) return;
        GGML_ASSERT(!std::strcmp(enabled, "1"));
        const char * value = std::getenv("K2RT_KL1_PCI");
        GGML_ASSERT(value && *value && std::strlen(value) <= 10);
        for (; *value; ++value) {
            GGML_ASSERT(*value >= '0' && *value <= '9');
            pci = 10 * pci + uint64_t(*value - '0');
            GGML_ASSERT(pci <= UINT32_MAX);
        }
        k2rt_request req{1,1,1,0,sizeof(api)};
        uint32_t written = 0;
        require(k2rt_dense_q4_get_api(&req,&api,&written), "api");
        GGML_ASSERT(written == sizeof(api) && api.base.major == 1 && api.base.minor == 1 &&
                    api.base.bytes == sizeof(api) && api.open_device && api.run_device &&
                    api.borrow_workspace && api.base.close && api.base.stats);
        const char * trace = std::getenv("K2RT_KL1_CENSUS");
        GGML_ASSERT(!trace || !std::strcmp(trace,"1") || !std::strcmp(trace,"0"));
        census = trace && !std::strcmp(trace,"1");
        requested = true;
    }
    void begin() {
        if (!requested) return;
        if (!handle) {
            kunlun::select(0);
            k2rt_dense_config_v1 config{};
            config.expected_pci = pci;
            auto rc = api.open_device(&config,&handle);
            if (rc && handle) require(api.base.close(&handle),"open-cleanup");
            require(rc,"open-device");
            void * address = nullptr;
            require(api.borrow_workspace(handle,&kunlun::runtime_mutex(),&address),"workspace");
            GGML_ASSERT(address);
            shared = static_cast<kunlun::CommonQ4Workspace *>(address);
            thread = std::this_thread::get_id();
        }
        GGML_ASSERT(thread == std::this_thread::get_id());
        ++graphs;
    }
    void finish(const ActivationShare & activation) {
        if (!handle) return;
        GGML_ASSERT(thread == std::this_thread::get_id());
        kunlun::select(0);
        k2rt_dense_stats_v1 stats{};
        require(api.base.stats(handle,&stats),"stats");
        GGML_ASSERT(stats.submissions == ordinary[0] + ordinary[1] && !stats.failed &&
                    !stats.inputs && !stats.readbacks && !stats.weight_uploads && !stats.arena_backings);
        if (census) {
            size_t local[2]{}, borrowed[2]{};
            for (const auto & s : shapes) {
                local[s.m > 1] += s.ordinary;
                borrowed[s.m > 1] += s.prepared;
                std::fprintf(stderr, "K2RT_SHAPE56 pd=0 k=%d n=%d m=%d ordinary=%zu prepared=%zu\n",
                             s.k,s.n,s.m,s.ordinary,s.prepared);
            }
            for (int i = 0; i < 2; ++i)
                GGML_ASSERT(local[i] == ordinary[i] && borrowed[i] == lease[i]);
        }
        const auto calls = shared->statistics().calls;
        shared = nullptr;
        require(api.base.close(&handle),"retire");
        GGML_ASSERT(!handle);
        std::fprintf(stderr, "K2RT_GRAPH56 graphs=%zu ordinary_pp=%zu ordinary_m1=%zu "
                "prepared_pp=%zu prepared_m1=%zu bypass=%zu workspace_calls=%zu "
                "prepare=%zu hits=%zu declines=%zu x_root=%zu y_root=%zu "
                "l3=%zu hbm=%zu staged=%zu readback=%zu weight_uploads=%zu close=0\n",
                graphs,ordinary[1],ordinary[0],lease[1],lease[0],bypass,size_t(calls),
                activation.prepares[0],activation.hits[0],activation.fallback[0],
                allocated_x,allocated_y,size_t(stats.workspace_l3),size_t(stats.workspace_hbm),
                size_t(stats.inputs),size_t(stats.readbacks),size_t(stats.weight_uploads));
    }
};
