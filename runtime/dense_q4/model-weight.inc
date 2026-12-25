// SPDX-License-Identifier: Apache-2.0
#include "k2rt_model_q4.h"
#include <map>
#include <string>

namespace {
struct ModelWeight {
    pid_t pid = getpid();
    uint64_t root = 0, raw_bytes = 0;
    DeviceInterval packed{};
    std::string name;
    std::unique_ptr<kunlun::CommonQ4Weight> native;
    k2rt_model_q4_state state{};
};

struct Models {
    uint64_t next = 0;
    std::map<uint64_t,std::unique_ptr<ModelWeight>> live;
};

Models & models() {
    // Explicit detach owns device teardown. Process exit must not start SDK work.
    static auto * registry = new Models;
    return *registry;
}

int model_error(ModelWeight & weight, int status, int sdk = 0) {
    if (!weight.state.failed) {
        weight.state.failed = status;
        weight.state.last_sdk = sdk;
    }
    return status;
}

int model_pd(ModelWeight & weight) {
    int current = -1;
    const int status = xpu_current_device(&current);
    if (status) return model_error(weight,K2RT_BACKEND,status);
    return current == 0 ? K2RT_OK : K2RT_OWNER;
}

bool model_policy() {
    const char * v7 = std::getenv("KUNLUN_V7_GEMV");
    return policy() && (!v7 || std::strcmp(v7,"0"));
}

int model_attach_impl(const k2rt_dense_shape_v1 * shape, const k2rt_model_q4_config * config,
                      const k2rt_dense_span_v1 * span, uint64_t capacity, void * existing, k2rt_model_q4_token * out) {
    if (!shape || !config || !span || !out || out->id || config->expected_pci > UINT32_MAX || config->reserved ||
            (config->flags & ~K2RT_MODEL_Q4_NEOX)) return K2RT_INVALID;
    if (config->common_runtime != &kunlun::runtime_mutex()) return K2RT_OWNER;
    k2rt_dense_plan_v1 plan{};
    const int planned = plan_impl(shape,1,&plan);
    if (planned) return planned;
    if (!model_policy() || shape->n < 64 || shape->n > 16384 || shape->n % 64) return K2RT_UNSUPPORTED;
    if (capacity != plan.packed_weight_bytes) return K2RT_INVALID;

    DeviceInterval packed{};
    int status = interval(*span,capacity,guard_bytes,packed);
    if (status) return status;
    status = pd_status();
    if (status) return status;
    int count = 0;
    uint64_t pci = UINT64_MAX, model = UINT64_MAX;
    if (xpu_device_count(&count) || count < 1 || xpu_device_get_attr(&pci,XPUATTR_PCI_ADDRESS,0) ||
            xpu_device_get_attr(&model,XPUATTR_MODEL,0)) return K2RT_BACKEND;
    if (pci != config->expected_pci || model != 0) return K2RT_OWNER;

    auto & registry = models();
    const auto * name = shape->name ? shape->name : "";
    for (const auto & item : registry.live) {
        const auto & w = *item.second;
        if (w.pid != getpid()) return K2RT_OWNER;
        if (overlaps(w.packed,packed) || (*name && span->base == w.root && w.name == name)) return K2RT_ALREADY_OWNED;
    }
    if (registry.next == UINT64_MAX) return K2RT_NOMEM;

    auto weight = std::make_unique<ModelWeight>();
    weight->root = span->base;
    weight->raw_bytes = plan.raw_q4_bytes;
    weight->packed = packed;
    weight->name = name;
    weight->state.packed_capacity = capacity;
    weight->state.flags = config->flags;
    if (!existing) weight->native = std::make_unique<kunlun::CommonQ4Weight>(
            0,shape->k,shape->n,reinterpret_cast<void *>(packed.begin),capacity,shape->name);
    auto * source = existing ? static_cast<kunlun::CommonQ4Weight *>(existing) : weight->native.get();
    const auto info = source->info();
    if (source->statistics().uploads || info.device || info.k != int(shape->k) || info.n != int(shape->n) ||
            info.abi_version != 1 || info.quant_type != 2 || info.layout != 1 || info.scale_order != 1 ||
            info.payload_bytes != capacity || reinterpret_cast<uintptr_t>(source->data()) != packed.begin)
        return K2RT_OWNER;
    weight->state.generation = source->generation();
    const uint64_t id = ++registry.next;
    const auto pos = registry.live.emplace(id,std::move(weight)).first;
    if (existing) pos->second->native.reset(source);
    out->id = id;
    return K2RT_OK;
}

template<class F> int model_access(const k2rt_model_q4_token * token, F action) noexcept {
    if (!token || !token->id) return K2RT_INVALID;
    return controlled([&]() -> int {
        auto & registry = models();
        const auto it = registry.live.find(token->id);
        if (it == registry.live.end() || it->second->pid != getpid()) return K2RT_OWNER;
        auto & weight = *it->second;
        try { return action(weight); }
        catch (const std::bad_alloc &) { return model_error(weight,K2RT_NOMEM); }
        catch (...) { return model_error(weight,K2RT_FAILED); }
    });
}

int model_attach(const k2rt_dense_shape_v1 * shape, const k2rt_model_q4_config * config,
                 const k2rt_dense_span_v1 * span, uint64_t capacity, void * existing, k2rt_model_q4_token * out) {
    return controlled([&]{ return model_attach_impl(shape,config,span,capacity,existing,out); });
}

int model_upload(const k2rt_model_q4_token * token, const void * raw, uint64_t bytes) {
    return model_access(token,[&](ModelWeight & w) -> int {
        if (w.state.failed) return K2RT_FAILED;
        if (!model_policy()) return K2RT_UNSUPPORTED;
        if (!raw || bytes != w.raw_bytes) return K2RT_INVALID;
        const auto * data = static_cast<const unsigned char *>(raw);
        for (uint64_t i=0; i<bytes; i+=18) if ((data[i+1] & 0x7c) == 0x7c) return K2RT_INVALID;
        const int ready = model_pd(w);
        if (ready) return ready;
        if (w.state.generation != w.native->generation()) return model_error(w,K2RT_OWNER);
        const auto prior = w.native->statistics();
        w.native->upload(raw,bytes,w.state.flags & K2RT_MODEL_Q4_NEOX);
        const auto updated = w.native->statistics();
        const uint64_t actual_generation = w.native->generation();
        if (!w.native->v7_ready() || !actual_generation || actual_generation == w.state.generation ||
                updated.uploads != prior.uploads+1 || updated.upload_bytes <= prior.upload_bytes ||
                updated.upload_bytes-prior.upload_bytes > w.state.packed_capacity)
            return model_error(w,K2RT_FAILED);
        w.state.generation = actual_generation;
        w.state.uploads = updated.uploads;
        w.state.written_primary_bytes = updated.upload_bytes-prior.upload_bytes;
        w.state.route = K2RT_MODEL_Q4_V7 | (w.native->v7_wave102() ? K2RT_MODEL_Q4_WAVE102 : 0) |
                (w.native->v7_wave60() ? K2RT_MODEL_Q4_WAVE60 : 0);
        return K2RT_OK;
    });
}

int model_borrow(const k2rt_model_q4_token * token, const void * runtime, void ** out) {
    return model_access(token,[&](ModelWeight & w) -> int {
        if (w.state.failed) return K2RT_FAILED;
        if (runtime != &kunlun::runtime_mutex()) return K2RT_OWNER;
        if (!out || *out || !w.state.uploads) return K2RT_INVALID;
        if (w.state.generation != w.native->generation()) return model_error(w,K2RT_OWNER);
        *out = w.native.get();
        return K2RT_OK;
    });
}

int model_state(const k2rt_model_q4_token * token, k2rt_model_q4_state * out) {
    return model_access(token,[&](ModelWeight & w) -> int {
        if (!out) return K2RT_INVALID;
        *out = w.state;
        return K2RT_OK;
    });
}

int model_read(const k2rt_model_q4_token * token, uint64_t generation, uint64_t offset, void * out, uint64_t bytes) {
    return model_access(token,[&](ModelWeight & w) -> int {
        if (w.state.failed) return K2RT_FAILED;
        if (w.state.generation != w.native->generation()) return model_error(w,K2RT_OWNER);
        if (generation != w.state.generation) return K2RT_OWNER;
        if (!out || !bytes || offset > w.state.written_primary_bytes || bytes > w.state.written_primary_bytes-offset)
            return K2RT_INVALID;
        const int ready = model_pd(w);
        if (ready) return ready;
        int status = kunlun::copy(out,reinterpret_cast<const void *>(w.packed.begin+offset),bytes,kunlun::device_to_host);
        if (!status) status = kunlun::wait();
        if (status) return model_error(w,K2RT_BACKEND,status);
        ++w.state.readbacks;
        return K2RT_OK;
    });
}

int model_detach(k2rt_model_q4_token * token) {
    return model_access(token,[&](ModelWeight & w) -> int {
        const int ready = model_pd(w);
        if (ready) return ready;
        const int status = xpu_wait(nullptr);
        if (status) return model_error(w,K2RT_BACKEND,status);
        const int saved = w.state.failed;
        models().live.erase(token->id);
        *token = {};
        return saved;
    });
}
} // namespace

extern "C" k2rt_status k2rt_dense_model_q4_get_api(const k2rt_request * request, void * out, uint32_t * written) {
    if (!written) return K2RT_INVALID;
    *written = 0;
    if (!request || !out || request->reserved || request->minor_min > request->minor_max) return K2RT_INVALID;
    const k2rt_model_q4_api_v1 api{1,0,sizeof api,0,model_attach,model_upload,model_borrow,model_state,model_read,model_detach};
    if (request->major != 1 || request->minor_min || request->table_capacity < sizeof api) return K2RT_VERSION;
    std::memcpy(out,&api,sizeof api);
    *written = sizeof api;
    return K2RT_OK;
}
