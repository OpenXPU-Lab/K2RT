// SPDX-License-Identifier: Apache-2.0
namespace {
void test_kv_address_window() {
    // The public query and open still use the real planner and Rust pool.
    for (unsigned shift : {0u, 256u}) {
        Harness t;
        k2rt_kv_api_v1 kv{};
        uint32_t written = 0;
        const k2rt_request ver{1,0,0,0,sizeof(kv)};
        assert(!k2rt_kv_get_api(&ver,&kv,&written) && written == sizeof(kv));
        k2rt_kv_config_v1 cfg{sizeof(cfg),1,256,1,128,16,2,K2RT_FLASH_F16,0.125f,0,0,
                              &kunlun::runtime_mutex(),17};
        k2rt_kv_plan_v1 plan{};
        assert(!kv.plan(&cfg,&plan) && plan.reserved_bytes == plan.root_bytes + 512);
        k2rt_dense_config_v1 dev{0,0,mock_pci,0,plan.reserved_bytes,0,0};
        test_window::before_wrap = 256 + plan.root_bytes - shift;
        assert(!t.dense.base.open_device(&dev,&t.ctx));
        assert(!test_window::before_wrap && test_window::reservation);
        assert(!t.flash.context(t.ctx,cfg.common_runtime,&cfg.generation));
        const auto start = reinterpret_cast<uintptr_t>(allocation) + 256;
        assert(uint32_t(start + plan.root_bytes) == shift);
        k2rt_kv_cursor_v1 cur{};
        const auto before = copies;
        const int rc = kv.open(t.ctx,&cfg,&cur);
        assert(cur.session && cur.revision);
        k2rt_kv_stats_v1 stats{};
        assert(!kv.stats(t.ctx,&cur,&stats));
        if (!shift) {
            assert(rc == K2RT_OK && !stats.first_error && stats.cold_bytes == plan.root_bytes);
        } else {
            // Just the two guards. Rejection precedes plane/table copies.
            assert(rc == K2RT_INVALID && stats.first_error == rc && !stats.cold_bytes);
            assert(copies == before + 2 && kv.begin(t.ctx,&cur,0,1) == K2RT_FAILED);
        }
        assert(!kv.close(t.ctx,&cur) && !cur.session);
        t.close(rc);
        assert(!test_window::reservation);
    }
    std::puts("PASS KV root ends at 4 GiB, crosses by 256 B, sticky close");
}
}
