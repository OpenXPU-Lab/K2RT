// SPDX-License-Identifier: Apache-2.0
static void q4_model_require(int status, const char * stage) {
    if (!status) return;
    std::fprintf(stderr,"K2RT_MODEL56 error stage=%s status=%d\n",stage,status);
    GGML_ABORT("K2RT model ownership failed");
}

static const k2rt_model_q4_api_v1 & q4_model_api() {
    static const auto api = [] {
        k2rt_model_q4_api_v1 result{};
        const k2rt_request request{1,0,0,0,sizeof result};
        uint32_t written = 0;
        q4_model_require(k2rt_dense_model_q4_get_api(&request,&result,&written),"api");
        GGML_ASSERT(written == sizeof result);
        return result;
    }();
    return api;
}

struct Q4ModelSlot {
    std::unique_ptr<kunlun::CommonQ4Weight> original;
    k2rt_model_q4_token model{};
    kunlun::CommonQ4Weight * alias = nullptr;

    kunlun::CommonQ4Weight * get() const { return model.id ? alias : original.get(); }
    kunlun::CommonQ4Weight * operator->() const { return get(); }
    kunlun::CommonQ4Weight & operator*() const { return *get(); }
    explicit operator bool() const { return get() != nullptr; }

    void reset(kunlun::CommonQ4Weight * replacement = nullptr) {
        if (model.id) {
            kunlun::select(0);
            q4_model_require(q4_model_api().detach(&model),"detach");
            GGML_ASSERT(!model.id);
        }
        alias = nullptr;
        original.reset(replacement);
    }
    ~Q4ModelSlot() { reset(); }
};

static bool q4_model_projection(const char * name) {
    if (std::strncmp(name,"blk.",4)) return false;
    const char * p = name+4;
    if (*p < '0' || *p > '9') return false;
    do { ++p; } while (*p >= '0' && *p <= '9');
    for (const char * tail : {".attn_q.weight",".attn_k.weight",".attn_v.weight",".attn_output.weight",
                             ".ffn_gate.weight",".ffn_up.weight",".ffn_down.weight"})
        if (!std::strcmp(p,tail)) return true;
    return false;
}

static k2rt_model_q4_config q4_model_config(bool neox) {
    const char * value = std::getenv("K2RT_KL1_PCI");
    GGML_ASSERT(value && *value && std::strlen(value) <= 10);
    uint64_t pci = 0;
    for (; *value; ++value) {
        GGML_ASSERT(*value >= '0' && *value <= '9');
        pci = 10*pci+uint64_t(*value-'0');
        GGML_ASSERT(pci <= UINT32_MAX);
    }
    return {pci,&kunlun::runtime_mutex(),neox ? uint32_t(K2RT_MODEL_Q4_NEOX) : 0,0};
}
