// SPDX-License-Identifier: Apache-2.0
#include "k2rt_dense_q4.h"
#include "k2rt_native_arena.h"
#include "gate.h"
#include <kunlun/k200.h>
#include <xpu/runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {
constexpr uint64_t guard_bytes = 256;
constexpr uint32_t guard_word = 0x7fc0a55a;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

bool on(const char * name) {
    const char * value = std::getenv(name);
    return value && *value && std::strcmp(value, "0") != 0;
}

bool policy() {
    const char * w8 = std::getenv("KUNLUN_W8_PP");
    const char * v7 = std::getenv("KUNLUN_V7_GEMV");
    return !on("KUNLUN_HPC54_AUTO") && !on("KUNLUN_HPC54") && !on("KUNLUN_HPC54_WIDE") &&
           !on("KUNLUN_PP_W4") && !on("KUNLUN_PP_W8") &&
           (!(w8 && std::strcmp(w8, "0") == 0) || (v7 && std::strcmp(v7, "0") == 0));
}

bool valid_name(const char * name) {
    if (!name) return true;
    if (!*name) return false;
    for (size_t i = 0; i < 128; ++i) {
        const unsigned char ch = name[i];
        if (ch == 0) return true;
        if (!(ch >= '0' && ch <= '9') && !(ch >= 'A' && ch <= 'Z') && !(ch >= 'a' && ch <= 'z') &&
                ch != '_' && ch != '.') return false;
    }
    return false;
}

uint64_t guarded(uint64_t bytes) { return (bytes + 255) / 256 * 256 + 2 * guard_bytes; }

bool valid_extent(uint32_t k, uint32_t n, uint32_t m) {
    return k >= 32 && k <= 16384 && !(k & 31) && n > 0 && n <= 32000 && m > 0 && m <= 4096;
}

int plan_impl(const k2rt_dense_shape_v1 * s, uint32_t m, k2rt_dense_plan_v1 * out) {
    if (!s || !out || !valid_extent(s->k, s->n, m) || !valid_name(s->name)) return K2RT_INVALID;
    if (!policy() || !kunlun::common_q4_supported(s->k, s->n)) return K2RT_UNSUPPORTED;
    const uint64_t packed = kunlun::common_q4_size(s->k, s->n, s->name);
    const uint64_t x = uint64_t(s->k) * m * sizeof(float), y = uint64_t(s->n) * m * sizeof(float);
    if (!packed || packed > INT_MAX || x > INT_MAX || y > INT_MAX) return K2RT_UNSUPPORTED;
    *out = {uint64_t(s->k / 32) * s->n * 18, packed, x, y, guarded(x) + guarded(y) + guarded(packed)};
    return K2RT_OK;
}

int plan_device_impl(const k2rt_dense_shape_v1 * s, uint32_t m, k2rt_dense_device_plan_v1 * out) {
    if (!out) return K2RT_INVALID;
    k2rt_dense_plan_v1 p{};
    const int status = plan_impl(s, m, &p);
    if (!status) *out = {p, guarded(p.packed_weight_bytes)};
    return status;
}

struct Owner {
    uint64_t generation;
    XPUStream control;
    pid_t pid = getpid();
    std::thread::id thread = std::this_thread::get_id();
};

int provider_identity(void * state, uint32_t pd, uint64_t generation, uint64_t stream) noexcept {
    const auto & o = *static_cast<const Owner *>(state);
    if (pd != 0 || generation != o.generation || stream != reinterpret_cast<uintptr_t>(o.control) ||
            getpid() != o.pid || std::this_thread::get_id() != o.thread) return K2RT_OWNER;
    int actual = -1;
    const int status = xpu_current_device(&actual);
    if (status) return status;
    return actual == 0 ? K2RT_OK : K2RT_OWNER;
}

int provider_alloc(void *, uint32_t, uint64_t bytes, uint64_t * address) noexcept {
    void * ptr = nullptr;
    const int status = xpu_malloc(&ptr, bytes, XPU_MEM_MAIN);
    if (!status) *address = reinterpret_cast<uintptr_t>(ptr);
    return status;
}
int provider_release(void *, uint32_t, uint64_t address) noexcept { return xpu_free(reinterpret_cast<void *>(address)); }
int no_upload(void *, uint64_t, const void *, uint64_t) noexcept { return K2RT_UNSUPPORTED; }
int no_download(void *, uint64_t, void *, uint64_t) noexcept { return K2RT_UNSUPPORTED; }
int control_wait(void * state, uint32_t) noexcept { return xpu_wait(static_cast<Owner *>(state)->control); }
int external_wait(void *) noexcept { return xpu_wait(nullptr); }
int provider_destroy(void * state) noexcept {
    std::unique_ptr<Owner> o(static_cast<Owner *>(state));
    return xpu_stream_destroy(o->control);
}

int create_arena(const k2rt_native_arena_api_v1 & api, uint64_t bytes, k2rt_native_arena ** out) {
    static std::atomic<uint64_t> sequence{1};
    const uint64_t generation = sequence.fetch_add(1);
    if (!generation) return K2RT_FAILED;
    auto holder = std::make_unique<Owner>();
    holder->generation = generation;
    const int create = xpu_stream_create(&holder->control);
    if (create || !holder->control) return K2RT_BACKEND;
    auto * owner = holder.release();
    const k2rt_native_provider_v1 p{{1, sizeof(k2rt_backend_v1), 0, 0, generation,
        reinterpret_cast<uintptr_t>(owner->control), owner, provider_identity, provider_alloc, provider_release,
        no_upload, nullptr, nullptr, control_wait, no_download, provider_destroy}, external_wait};
    const int status = api.open(&p, bytes, out);
    // The arena can publish a closable partial handle after pool creation fails.
    if (status && !*out && status != K2RT_ALREADY_OWNED && provider_destroy(owner)) return K2RT_RELEASE;
    return status;
}

constexpr auto canary() {
    std::array<uint32_t, guard_bytes / sizeof(uint32_t)> result{};
    for (auto & word : result) word = guard_word;
    return result;
}
constexpr auto guard = canary();

void * address(const k2rt_native_range_v1 & span, uint64_t offset = guard_bytes) {
    return reinterpret_cast<void *>(static_cast<uintptr_t>(span.address + offset));
}
} // namespace

struct k2rt_dense_weight {
    uint32_t k = 0, n = 0;
    uint64_t packed = 0;
    k2rt_native_range_v1 span{};
    std::unique_ptr<kunlun::CommonQ4Weight> native;
};

struct ScratchRoot {
    k2rt_native_range_v1 range{};
    uint64_t logical = 0;
    bool published = false;
};

struct __attribute__((visibility("hidden"))) k2rt_dense_q4 {
    pid_t pid = getpid();
    std::thread::id thread = std::this_thread::get_id();
    k2rt_admission::Gate gate;
    k2rt_dense_config_v1 config{};
    k2rt_native_arena_api_v1 api{};
    k2rt_native_arena * arena = nullptr;
    k2rt_native_range_v1 x{}, y{};
    std::unique_ptr<kunlun::CommonQ4Workspace> workspace;
    std::vector<std::unique_ptr<k2rt_dense_weight>> weights;
    std::vector<ScratchRoot> roots;
    k2rt_dense_weight * current = nullptr;
    k2rt_dense_stats_v1 info{};
    k2rt_dense_root_stats_v1 root_info{};
    bool device_only = false;
    bool root_session = false;
    bool produced = false;
};

namespace {
bool owns(const k2rt_dense_q4 * ctx) {
    return ctx && ctx->pid == getpid() && ctx->thread == std::this_thread::get_id();
}

int pd_status() {
    int current = -1;
    const int status = xpu_current_device(&current);
    if (status) return K2RT_BACKEND;
    return current == 0 ? K2RT_OK : K2RT_OWNER;
}

int live(const k2rt_dense_q4 * ctx) {
    if (!owns(ctx)) return K2RT_OWNER;
    if (ctx->info.failed) return K2RT_FAILED;
    if (!policy()) return K2RT_UNSUPPORTED;
    return pd_status();
}

int failure(k2rt_dense_q4 * ctx, int status, int sdk = 0) {
    if (!ctx->info.failed) {
        ctx->info.failed = status;
        ctx->info.last_sdk = sdk;
    }
    ctx->produced = false;
    return status;
}

int take(k2rt_dense_q4 * ctx, uint64_t n, k2rt_native_range_v1 & span) {
    const int status = ctx->api.take(ctx->arena, guarded(n), guard_bytes, &span);
    if (status) return status;
    if (!span.address || (span.address & 255) || span.bytes != guarded(n) || span.address > UINTPTR_MAX - span.bytes)
        return failure(ctx, K2RT_FAILED);
    return K2RT_OK;
}

int open_impl(const k2rt_dense_config_v1 * cfg, k2rt_dense_q4 ** out, bool device_only) {
    if (!cfg || !out || *out || cfg->pd != 0 || cfg->expected_model != 0 ||
            cfg->expected_pci > UINT32_MAX || (cfg->flags & ~K2RT_DENSE_Q4_GUARDS) ||
            (cfg->arena_bytes & 255)) return K2RT_INVALID;
    if (device_only ? (cfg->input_capacity || cfg->output_capacity) :
            (!cfg->input_capacity || !cfg->output_capacity || cfg->input_capacity > INT_MAX ||
             cfg->output_capacity > INT_MAX || (cfg->input_capacity % 4) || (cfg->output_capacity % 4) ||
             cfg->arena_bytes < guarded(cfg->input_capacity) + guarded(cfg->output_capacity)))
        return K2RT_INVALID;
    if (!policy()) return K2RT_UNSUPPORTED;
    auto ctx = std::make_unique<k2rt_dense_q4>();
    ctx->config = *cfg;
    ctx->device_only = device_only;
    char bdf[13]{};
    const unsigned p = static_cast<unsigned>(cfg->expected_pci);
    if (std::snprintf(bdf, sizeof bdf, "%04x:%02x:%02x.%x", p >> 16, (p >> 8) & 255, (p >> 3) & 31, p & 7) != 12)
        return K2RT_INVALID;
    int status = ctx->gate.acquire(bdf);
    if (status) return status;
    int device_count = 0;
    uint64_t model = UINT64_MAX, pci = UINT64_MAX;
    if (xpu_device_count(&device_count) || device_count < 1 ||
            xpu_device_get_attr(&pci, XPUATTR_PCI_ADDRESS, 0) || xpu_device_get_attr(&model, XPUATTR_MODEL, 0))
        return K2RT_BACKEND;
    if (model != cfg->expected_model || pci != cfg->expected_pci) return K2RT_OWNER;
    status = pd_status();
    if (status) return status;
    ctx->workspace = std::make_unique<kunlun::CommonQ4Workspace>();
    if (!cfg->arena_bytes) {
        *out = ctx.release();
        return K2RT_OK;
    }
    k2rt_request request{1, 0, 0, 0, sizeof ctx->api};
    uint32_t written = 0;
    status = k2rt_native_arena_get_api(&request, &ctx->api, &written);
    if (status || written != sizeof ctx->api) return K2RT_VERSION;
    status = create_arena(ctx->api, cfg->arena_bytes, &ctx->arena);
    if (!ctx->arena) return status ? status : K2RT_BACKEND;
    if (!device_only) {
        if (!status) status = take(ctx.get(), cfg->input_capacity, ctx->x);
        if (!status) status = take(ctx.get(), cfg->output_capacity, ctx->y);
    }
    if (status) failure(ctx.get(), status);
    *out = ctx.release();
    return status;
}

int transfer(k2rt_dense_q4 * ctx, void * dst, const void * src, uint64_t bytes, kunlun::CopyKind kind) {
    int status = kunlun::copy(dst, src, bytes, kind);
    if (!status) status = kunlun::wait();
    return status ? failure(ctx, K2RT_BACKEND, status) : K2RT_OK;
}

int guard_write_enabled(k2rt_dense_q4 * ctx, const k2rt_native_range_v1 & s, uint64_t used) {
    const int first = transfer(ctx, address(s, 0), guard.data(), guard_bytes, kunlun::host_to_device);
    return first ? first : transfer(ctx, address(s, guard_bytes + used), guard.data(), guard_bytes, kunlun::host_to_device);
}

int guard_write(k2rt_dense_q4 * ctx, const k2rt_native_range_v1 & s, uint64_t used) {
    return (ctx->config.flags & K2RT_DENSE_Q4_GUARDS) ? guard_write_enabled(ctx,s,used) : K2RT_OK;
}

int guard_check(k2rt_dense_q4 * ctx, const k2rt_native_range_v1 & s, uint64_t used) {
    std::array<uint32_t, guard.size()> before{}, after{};
    int status = transfer(ctx, before.data(), address(s, 0), guard_bytes, kunlun::device_to_host);
    if (!status) status = transfer(ctx, after.data(), address(s, guard_bytes + used), guard_bytes, kunlun::device_to_host);
    if (status) return status;
    return before == guard && after == guard ? K2RT_OK : failure(ctx, K2RT_FAILED);
}

bool resident(const k2rt_dense_q4 * ctx, const k2rt_dense_weight * w) {
    return w && std::any_of(ctx->weights.begin(), ctx->weights.end(), [&](const auto & own) {
        return own.get() == w && own->native;
    });
}

int load_impl(k2rt_dense_q4 * ctx, const k2rt_dense_shape_v1 * s, const void * raw, uint64_t bytes,
              k2rt_dense_weight ** out) {
    const int ready = live(ctx);
    if (ready) return ready;
    if (!ctx->arena) return K2RT_UNSUPPORTED;
    if (!out || *out || !raw) return K2RT_INVALID;
    k2rt_dense_plan_v1 plan{};
    int status = plan_impl(s, 1, &plan);
    if (status) return status;
    if (bytes != plan.raw_q4_bytes) return K2RT_INVALID;
    const auto * source = static_cast<const unsigned char *>(raw);
    for (uint64_t i = 0; i < bytes; i += 18) if ((source[i + 1] & 0x7c) == 0x7c) return K2RT_INVALID;
    // Reserve host metadata before lending device memory to the community library.
    if (ctx->weights.size() == ctx->weights.capacity()) ctx->weights.reserve(ctx->weights.size()*2 + 8);
    auto owned = std::make_unique<k2rt_dense_weight>();
    auto * weight = owned.get();
    weight->k = s->k; weight->n = s->n; weight->packed = plan.packed_weight_bytes;
    status = take(ctx, weight->packed, weight->span);
    if (status && !weight->span.id) return status == K2RT_NOMEM ? status : failure(ctx, status);
    ctx->weights.push_back(std::move(owned));
    if (!status) status = guard_write(ctx, weight->span, weight->packed);
    if (status) return status;
    weight->native = std::make_unique<kunlun::CommonQ4Weight>(0, weight->k, weight->n,
                          address(weight->span), weight->packed, s->name);
    weight->native->upload(raw, bytes);
    const auto info = weight->native->info();
    const auto stats = weight->native->statistics();
    if (weight->native->data() != address(weight->span) || info.payload_bytes > weight->packed ||
            info.k != int(weight->k) || info.n != int(weight->n) || info.device != 0 || stats.uploads != 1)
        return failure(ctx, K2RT_FAILED);
    if (ctx->device_only && (ctx->config.flags & K2RT_DENSE_Q4_GUARDS)) {
        status = guard_check(ctx, weight->span, weight->packed);
        if (status) return status;
    }
    ++ctx->info.weight_uploads;
    ctx->info.weight_primary_bytes += weight->packed;
    ++ctx->info.weights;
    if (weight->native->pp_weight_data() != weight->native->data()) ++ctx->info.weight_internal_representation_count;
    *out = weight;
    return K2RT_OK;
}

int stage_impl(k2rt_dense_q4 * ctx, k2rt_dense_weight * w, uint32_t m, const float * input, uint64_t bytes) {
    const int ready = live(ctx);
    if (ready) return ready;
    if (ctx->device_only) return K2RT_UNSUPPORTED;
    if (!resident(ctx, w) || !input || m == 0 || m > 4096 ||
            reinterpret_cast<uintptr_t>(input) % alignof(float)) return K2RT_INVALID;
    const uint64_t x = uint64_t(w->k) * m * sizeof(float);
    const uint64_t y = uint64_t(w->n) * m * sizeof(float);
    if (x != bytes || bytes > ctx->config.input_capacity || y > ctx->config.output_capacity) return K2RT_INVALID;
    for (uint64_t i = 0; i < bytes / sizeof(float); ++i) if (!std::isfinite(input[i])) return K2RT_INVALID;
    ctx->current = nullptr;
    ctx->info.staged_rows = 0;
    ctx->produced = false;
    int status = guard_write(ctx, ctx->x, x);
    if (!status && (ctx->config.flags & K2RT_DENSE_Q4_GUARDS)) {
        const std::vector<uint32_t> poison((y + 2 * guard_bytes) / sizeof(uint32_t), guard_word);
        status = transfer(ctx, address(ctx->y, 0), poison.data(), y + 2 * guard_bytes, kunlun::host_to_device);
    }
    if (!status) status = transfer(ctx, address(ctx->x), input, x, kunlun::host_to_device);
    if (status) return status;
    ctx->current = w;
    ctx->info.staged_rows = m;
    ++ctx->info.inputs;
    return K2RT_OK;
}

int run_impl(k2rt_dense_q4 * ctx) {
    const int ready = live(ctx);
    if (ready) return ready;
    if (ctx->device_only) return K2RT_UNSUPPORTED;
    if (!ctx->current) return K2RT_INVALID;
    kunlun::common_q4_matmul(*ctx->workspace, 0, address(ctx->y), *ctx->current->native,
                            address(ctx->x), ctx->info.staged_rows, kunlun::InputType::f32);
    ctx->produced = true;
    ++ctx->info.submissions;
    return K2RT_OK;
}

struct DeviceInterval { uint64_t begin, end; };

int interval(const k2rt_dense_span_v1 & s, uint64_t length, uint64_t alignment, DeviceInterval & out) {
    if (s.pd != 0) return K2RT_OWNER;
    if (s.reserved || !s.base || !length || s.bytes > UINTPTR_MAX - s.base ||
            s.offset > s.bytes || length > s.bytes - s.offset || (s.base + s.offset) % alignment)
        return K2RT_INVALID;
    out = {s.base + s.offset, s.base + s.offset + length};
    return K2RT_OK;
}

bool overlaps(const DeviceInterval & a, const DeviceInterval & b) { return a.begin < b.end && b.begin < a.end; }

bool root_contains_or_disjoint(const ScratchRoot & root, const k2rt_dense_span_v1 & s,
                               const DeviceInterval & view) {
    const auto & r = root.range;
    if (!overlaps(view, {r.address, r.address + r.bytes})) return true;
    return root.published && s.base == r.address + guard_bytes && s.bytes == root.logical;
}

bool empty_span(const k2rt_dense_span_v1 & s) { return !(s.base || s.bytes || s.offset || s.pd || s.reserved); }

int run_device_impl(k2rt_dense_q4 * ctx, const k2rt_dense_weight_ref_v1 * ref, uint32_t rows,
                    const k2rt_dense_span_v1 * x, const k2rt_dense_span_v1 * y) {
    const int ready = live(ctx);
    if (ready) return ready;
    if (!ctx->device_only) return K2RT_UNSUPPORTED;
    if (!ref || !x || !y || bool(ref->owned) == bool(ref->common) || rows == 0) return K2RT_INVALID;

    const kunlun::CommonQ4Weight * native = nullptr;
    DeviceInterval w{};
    if (ref->owned) {
        if (ref->generation || ref->common_runtime || !empty_span(ref->packed) || !resident(ctx, ref->owned))
            return K2RT_INVALID;
        const auto & weight = *ref->owned;
        w = {weight.span.address, weight.span.address + weight.span.bytes};
        native = weight.native.get();
    } else {
        if (ref->common_runtime != &kunlun::runtime_mutex()) return K2RT_OWNER;
        if (!ref->generation || ref->packed.reserved || !ref->packed.base) return K2RT_INVALID;
        if (ref->packed.pd != 0) return K2RT_OWNER;
        native = static_cast<const kunlun::CommonQ4Weight *>(ref->common);
        if (native->generation() != ref->generation || !native->statistics().uploads) return K2RT_OWNER;
    }

    const auto info = native->info();
    if (info.device != 0) return K2RT_OWNER;
    if (info.abi_version != 1 || info.quant_type != 2 || info.layout != 1 || info.scale_order != 1 ||
            !valid_extent(info.k, info.n, rows) || !info.payload_bytes) return K2RT_UNSUPPORTED;
    if (ref->common) {
        const int status = interval(ref->packed, info.payload_bytes, guard_bytes, w);
        if (status) return status;
        if (w.begin != reinterpret_cast<uintptr_t>(native->data())) return K2RT_OWNER;
    }

    DeviceInterval input{}, output{};
    int status = interval(*x, uint64_t(info.k) * rows * sizeof(float), alignof(float), input);
    if (!status) status = interval(*y, uint64_t(info.n) * rows * sizeof(float), alignof(float), output);
    if (status) return status;
    if (overlaps(input, output) || overlaps(input, w) || overlaps(output, w)) return K2RT_INVALID;
    for (const auto & weight : ctx->weights) {
        const auto & span = weight->span;
        const DeviceInterval other{span.address, span.address + span.bytes};
        if (span.id && (overlaps(input, other) || overlaps(output, other))) return K2RT_INVALID;
    }
    for (const auto & root : ctx->roots) {
        if (!root_contains_or_disjoint(root,*x,input) || !root_contains_or_disjoint(root,*y,output))
            return K2RT_INVALID;
    }
    kunlun::common_q4_matmul(*ctx->workspace, 0, reinterpret_cast<void *>(output.begin), *native,
                            reinterpret_cast<const void *>(input.begin), rows, kunlun::InputType::f32);
    ++ctx->info.submissions;
    return K2RT_OK;
}

int read_impl(k2rt_dense_q4 * ctx, float * out, uint64_t bytes) {
    const int ready = live(ctx);
    if (ready) return ready;
    if (ctx->device_only) return K2RT_UNSUPPORTED;
    if (!ctx->current || !ctx->produced || !out || reinterpret_cast<uintptr_t>(out) % alignof(float)) return K2RT_INVALID;
    const uint64_t x = uint64_t(ctx->current->k) * ctx->info.staged_rows * sizeof(float);
    const uint64_t y = uint64_t(ctx->current->n) * ctx->info.staged_rows * sizeof(float);
    if (bytes != y) return K2RT_INVALID;
    int status = K2RT_OK;
    if (ctx->config.flags & K2RT_DENSE_Q4_GUARDS) {
        status = guard_check(ctx, ctx->x, x);
        if (!status) status = guard_check(ctx, ctx->y, y);
        if (!status) status = guard_check(ctx, ctx->current->span, ctx->current->packed);
    }
    if (!status) status = transfer(ctx, out, address(ctx->y), bytes, kunlun::device_to_host);
    if (status) return status;
    for (uint64_t i = 0; i < y / sizeof(float); ++i) if (!std::isfinite(out[i])) return failure(ctx, K2RT_FAILED);
    ++ctx->info.readbacks;
    return K2RT_OK;
}

int stats_impl(k2rt_dense_q4 * ctx, k2rt_dense_stats_v1 * out) {
    if (!owns(ctx)) return K2RT_OWNER;
    if (!out) return K2RT_INVALID;
    *out = ctx->info;
    if (ctx->arena) {
        k2rt_native_stats_v1 arena{};
        const int status = ctx->api.stats(ctx->arena, &arena);
        if (status) return status;
        out->arena_bytes = arena.capacity; out->arena_live = arena.live; out->arena_peak = arena.peak_live;
        out->arena_backings = arena.physical_allocs; out->arena_fences = arena.fences;
    }
    if (ctx->workspace) {
        const auto stats = ctx->workspace->statistics();
        out->workspace_hbm = stats.hbm_workspace_bytes; out->workspace_l3 = stats.l3_workspace_bytes;
        std::copy(std::begin(stats.paths), std::end(stats.paths), out->paths);
    }
    return K2RT_OK;
}

int retire(k2rt_dense_q4 * ctx, k2rt_native_range_v1 & span) {
    return span.id ? ctx->api.retire(ctx->arena, &span) : K2RT_OK;
}

int root_plan(uint64_t bytes, uint64_t * reserved) {
    constexpr uint64_t root_max = uint64_t{1} << 30;
    if (!reserved || !bytes || bytes > root_max) return K2RT_INVALID;
    *reserved = guarded(bytes);
    return K2RT_OK;
}

bool root_capable(const k2rt_dense_q4 * ctx) { return ctx->device_only && ctx->arena; }

int root_ready(k2rt_dense_q4 * ctx, bool cleanup = false) {
    if (!root_capable(ctx)) return K2RT_UNSUPPORTED;
    if (!cleanup && ctx->info.failed) return K2RT_FAILED;
    if (!cleanup && !policy()) return K2RT_UNSUPPORTED;
    int current = -1;
    const int status = xpu_current_device(&current);
    if (status) {
        ctx->root_session = true;
        return failure(ctx,K2RT_BACKEND,status);
    }
    return current == 0 ? K2RT_OK : K2RT_OWNER;
}

auto find_root(k2rt_dense_q4 * ctx, const k2rt_dense_root_v1 & token) {
    return std::find_if(ctx->roots.begin(),ctx->roots.end(),[&](const ScratchRoot & root) {
        return root.published && root.range.owner == token.owner && root.range.id == token.id;
    });
}

int arena_failure(k2rt_dense_q4 * ctx, int result) {
    k2rt_native_stats_v1 arena{};
    const int read_status = ctx->api.stats(ctx->arena,&arena);
    return failure(ctx,result,read_status ? 0 : arena.last_sdk);
}

int root_acquire_impl(k2rt_dense_q4 * ctx, uint64_t bytes, uint32_t flags, k2rt_dense_root_v1 * out) {
    const int ready = root_ready(ctx);
    if (ready) return ready;
    if (!out || out->id || out->owner || (flags & ~K2RT_DENSE_ROOT_PRESSURE_FENCE)) return K2RT_INVALID;
    uint64_t reserved = 0;
    const int planned = root_plan(bytes,&reserved);
    if (planned) return planned;

    k2rt_native_stats_v1 arena{};
    int status = ctx->api.stats(ctx->arena,&arena);
    if (status) return failure(ctx,status);
    if (arena.failed) return failure(ctx,arena.failed,arena.last_sdk);
    if (reserved > arena.capacity || (reserved > arena.largest_free && !(flags & K2RT_DENSE_ROOT_PRESSURE_FENCE)))
        return K2RT_NOMEM;

    ctx->root_session = true;
    auto & root = ctx->roots.emplace_back();
    root.logical = bytes;
    status = take(ctx,bytes,root.range);
    if (status) {
        if (!root.range.id) ctx->roots.pop_back();
        return status == K2RT_NOMEM ? status : arena_failure(ctx,status);
    }
    status = guard_write_enabled(ctx,root.range,bytes);
    if (status) return status;

    root.published = true;
    auto & s = ctx->root_info;
    ++s.live_roots;
    ++s.acquisitions;
    s.logical_live_bytes += bytes;
    s.reserved_live_bytes += reserved;
    s.peak_roots = std::max(s.peak_roots,s.live_roots);
    s.logical_peak_bytes = std::max(s.logical_peak_bytes,s.logical_live_bytes);
    *out = {root.range.owner,root.range.id};
    return K2RT_OK;
}

int root_view_impl(k2rt_dense_q4 * ctx, const k2rt_dense_root_v1 * token, uint64_t offset, uint64_t length,
                   k2rt_dense_span_v1 * out) {
    const int ready = root_ready(ctx);
    if (ready) return ready;
    if (!token || !out || !length) return K2RT_INVALID;
    const auto it = find_root(ctx,*token);
    if (it == ctx->roots.end() || offset > it->logical || length > it->logical - offset) return K2RT_INVALID;
    *out = {it->range.address + guard_bytes,it->logical,offset,0,0};
    return K2RT_OK;
}

int check_root(k2rt_dense_q4 * ctx, const ScratchRoot & root) {
    const int status = guard_check(ctx,root.range,root.logical);
    if (status == K2RT_OK || status == K2RT_FAILED) ++ctx->root_info.guard_checks;
    if (status == K2RT_FAILED) ++ctx->root_info.guard_failures;
    return status;
}

int root_check_impl(k2rt_dense_q4 * ctx, const k2rt_dense_root_v1 * token) {
    const int ready = root_ready(ctx);
    if (ready) return ready;
    if (!token) return K2RT_INVALID;
    const auto it = find_root(ctx,*token);
    return it == ctx->roots.end() ? K2RT_INVALID : check_root(ctx,*it);
}

int root_retire_impl(k2rt_dense_q4 * ctx, k2rt_dense_root_v1 * token) {
    if (!root_capable(ctx)) return K2RT_UNSUPPORTED;
    if (!token) return K2RT_INVALID;
    const auto it = find_root(ctx,*token);
    if (it == ctx->roots.end()) return K2RT_INVALID;
    const int ready = root_ready(ctx,true);
    if (ready) return ready;
    const int guard_result = check_root(ctx,*it);
    if (guard_result && guard_result != K2RT_FAILED) return guard_result;
    const uint64_t reserved = it->range.bytes;
    const int status = retire(ctx,it->range);
    if (status) return arena_failure(ctx,status);

    auto & s = ctx->root_info;
    --s.live_roots;
    ++s.retirements;
    s.logical_live_bytes -= it->logical;
    s.reserved_live_bytes -= reserved;
    ctx->roots.erase(it);
    *token = {};
    return guard_result;
}

int root_fence_impl(k2rt_dense_q4 * ctx) {
    const int ready = root_ready(ctx,true);
    if (ready) return ready;
    const int status = ctx->api.fence(ctx->arena);
    return status ? arena_failure(ctx,status) : K2RT_OK;
}

int root_stats_impl(k2rt_dense_q4 * ctx, k2rt_dense_root_stats_v1 * out) {
    if (!out) return K2RT_INVALID;
    auto stats = ctx->root_info;
    if (ctx->arena) {
        k2rt_native_stats_v1 arena{};
        const int status = ctx->api.stats(ctx->arena,&arena);
        if (status) return status;
        stats.arena_retired_bytes = arena.retired;
        stats.arena_pressure_fences = arena.pressure_fences;
    }
    for (const auto & root : ctx->roots) {
        if (!root.published) stats.retained_unpublished_bytes += root.range.bytes;
    }
    stats.first_error = ctx->info.failed;
    stats.last_sdk = ctx->info.last_sdk;
    *out = stats;
    return K2RT_OK;
}

int unload_impl(k2rt_dense_q4 * ctx, k2rt_dense_weight ** slot) {
    const int ready = live(ctx);
    if (ready) return ready;
    if (!slot || !resident(ctx, *slot)) return K2RT_INVALID;
    const auto it = std::find_if(ctx->weights.begin(), ctx->weights.end(), [&](const auto & p) { return p.get() == *slot; });
    auto & w = **it;
    if (ctx->current == &w) { ctx->current = nullptr; ctx->info.staged_rows = 0; ctx->produced = false; }
    ctx->info.weight_internal_representation_count -= w.native->pp_weight_data() != w.native->data();
    w.native.reset();
    const int status = retire(ctx, w.span);
    if (status) return failure(ctx, status);
    ctx->info.weight_primary_bytes -= w.packed;
    --ctx->info.weights;
    // Retain the empty handle record so another weight cannot reuse its address.
    *slot = nullptr;
    return K2RT_OK;
}

int close_impl(k2rt_dense_q4 ** slot) {
    if (!slot || !*slot) return K2RT_INVALID;
    auto * ctx = *slot;
    if (!owns(ctx)) return K2RT_OWNER;
    if (ctx->root_info.live_roots) return K2RT_BUSY;
    int status = pd_status();
    if (status) return status;
    if (!ctx->arena) {
        status = xpu_wait(nullptr);
        if (status) return failure(ctx, K2RT_BACKEND, status);
        const int saved = ctx->info.failed;
        ctx->workspace.reset();
        delete ctx;
        *slot = nullptr;
        return saved;
    }
    status = ctx->api.fence(ctx->arena);
    if (status) return ctx->root_session ? arena_failure(ctx,status) : failure(ctx,status);
    // Prove completion before releasing library scratch or retiring any lease.
    for (auto & root : ctx->roots) {
        status = retire(ctx,root.range);
        if (status) return arena_failure(ctx,status);
    }
    ctx->workspace.reset();
    for (auto & w : ctx->weights) {
        w->native.reset();
        status = retire(ctx, w->span);
        if (status) return failure(ctx, status);
    }
    status = retire(ctx, ctx->x);
    if (!status) status = retire(ctx, ctx->y);
    if (status) return failure(ctx, status);
    status = ctx->api.close(&ctx->arena);
    if (!ctx->arena) {
        if (!status && ctx->root_session) status = ctx->info.failed;
        delete ctx;
        *slot = nullptr;
    }
    return status;
}

template<class F> int controlled(F f, k2rt_dense_q4 * ctx = nullptr) noexcept {
    try {
        std::lock_guard<std::recursive_mutex> lock(kunlun::runtime_mutex());
        return f();
    } catch (const std::bad_alloc &) {
        return owns(ctx) ? failure(ctx, K2RT_NOMEM) : K2RT_NOMEM;
    } catch (...) {
        return owns(ctx) ? failure(ctx, K2RT_FAILED) : K2RT_FAILED;
    }
}

int plan(const k2rt_dense_shape_v1 * s, uint32_t m, k2rt_dense_plan_v1 * p) {
    return controlled([&]{ return plan_impl(s, m, p); });
}
int open(const k2rt_dense_config_v1 * cfg, k2rt_dense_q4 ** out) { return controlled([&]{ return open_impl(cfg, out, false); }); }
int open_device(const k2rt_dense_config_v1 * cfg, k2rt_dense_q4 ** out) {
    return controlled([&]{ return open_impl(cfg, out, true); });
}
int plan_device(const k2rt_dense_shape_v1 * s, uint32_t m, k2rt_dense_device_plan_v1 * p) {
    return controlled([&]{ return plan_device_impl(s, m, p); });
}
int run_device(k2rt_dense_q4 * ctx, const k2rt_dense_weight_ref_v1 * w, uint32_t rows,
               const k2rt_dense_span_v1 * x, const k2rt_dense_span_v1 * y) {
    if (!owns(ctx)) return K2RT_OWNER;
    return controlled([&]{ return run_device_impl(ctx, w, rows, x, y); }, ctx);
}
int borrow_workspace(k2rt_dense_q4 * ctx, const void * common_runtime, void ** out) {
    if (!owns(ctx)) return K2RT_OWNER;
    return controlled([&]() -> int {
        const int ready = live(ctx);
        if (ready) return ready;
        if (!ctx->device_only) return K2RT_UNSUPPORTED;
        if (!out || *out) return K2RT_INVALID;
        if (common_runtime != &kunlun::runtime_mutex()) return K2RT_OWNER;
        *out = ctx->workspace.get();
        return K2RT_OK;
    }, ctx);
}
int root_acquire(k2rt_dense_q4 * ctx, uint64_t bytes, uint32_t flags, k2rt_dense_root_v1 * out) {
    if (!owns(ctx)) return K2RT_OWNER;
    return controlled([&]{ return root_acquire_impl(ctx,bytes,flags,out); },ctx);
}
int root_view(k2rt_dense_q4 * ctx, const k2rt_dense_root_v1 * root, uint64_t offset, uint64_t length,
              k2rt_dense_span_v1 * out) {
    if (!owns(ctx)) return K2RT_OWNER;
    return controlled([&]{ return root_view_impl(ctx,root,offset,length,out); },ctx);
}
int root_check(k2rt_dense_q4 * ctx, const k2rt_dense_root_v1 * root) {
    if (!owns(ctx)) return K2RT_OWNER;
    return controlled([&]{ return root_check_impl(ctx,root); },ctx);
}
int root_retire(k2rt_dense_q4 * ctx, k2rt_dense_root_v1 * root) {
    if (!owns(ctx)) return K2RT_OWNER;
    return controlled([&]{ return root_retire_impl(ctx,root); },ctx);
}
int root_fence(k2rt_dense_q4 * ctx) {
    if (!owns(ctx)) return K2RT_OWNER;
    return controlled([&]{ return root_fence_impl(ctx); },ctx);
}
int root_stats(k2rt_dense_q4 * ctx, k2rt_dense_root_stats_v1 * out) {
    if (!owns(ctx)) return K2RT_OWNER;
    return controlled([&]{ return root_stats_impl(ctx,out); },ctx);
}
int load(k2rt_dense_q4 * ctx, const k2rt_dense_shape_v1 * s, const void * raw, uint64_t n, k2rt_dense_weight ** out) {
    if (!owns(ctx)) return K2RT_OWNER;
    return controlled([&]{ return load_impl(ctx, s, raw, n, out); }, ctx);
}
int stage(k2rt_dense_q4 * ctx, k2rt_dense_weight * w, uint32_t m, const float * x, uint64_t n) {
    if (!owns(ctx)) return K2RT_OWNER;
    return controlled([&]{ return stage_impl(ctx, w, m, x, n); }, ctx);
}
int run(k2rt_dense_q4 * ctx) {
    if (!owns(ctx)) return K2RT_OWNER;
    return controlled([&]{ return run_impl(ctx); }, ctx);
}
int read(k2rt_dense_q4 * ctx, float * y, uint64_t n) {
    if (!owns(ctx)) return K2RT_OWNER;
    return controlled([&]{ return read_impl(ctx, y, n); }, ctx);
}
int stats(k2rt_dense_q4 * ctx, k2rt_dense_stats_v1 * out) {
    if (!owns(ctx)) return K2RT_OWNER;
    return controlled([&]{ return stats_impl(ctx, out); }, ctx);
}
int unload(k2rt_dense_q4 * ctx, k2rt_dense_weight ** w) {
    if (!owns(ctx)) return K2RT_OWNER;
    return controlled([&]{ return unload_impl(ctx, w); }, ctx);
}
int close(k2rt_dense_q4 ** ctx) {
    if (ctx && *ctx && !owns(*ctx)) return K2RT_OWNER;
    return controlled([&]{ return close_impl(ctx); });
}
} // namespace

extern "C" k2rt_status k2rt_dense_q4_get_api(const k2rt_request * request, void * out, uint32_t * written) {
    if (!written) return K2RT_INVALID;
    *written = 0;
    if (!request || !out || request->reserved || request->minor_min > request->minor_max) return K2RT_INVALID;
    const k2rt_dense_q4_api_v1 api{1, 0, sizeof api, 0, plan, open, load, stage, run, read, stats, unload, close};
    if (request->major != 1) return K2RT_VERSION;
    const k2rt_dense_q4_api_v11 device_api{api, plan_device, open_device, run_device, borrow_workspace};
    if (request->minor_min <= 2 && request->minor_max >= 2 && request->table_capacity >= sizeof(k2rt_dense_q4_api_v12)) {
        k2rt_dense_q4_api_v12 next{device_api,root_plan,root_acquire,root_view,root_check,root_retire,root_fence,root_stats};
        next.base.base.minor = 2;
        next.base.base.bytes = sizeof next;
        std::memcpy(out, &next, sizeof next);
        *written = sizeof next;
        return K2RT_OK;
    }
    if (request->minor_min <= 1 && request->minor_max >= 1 && request->table_capacity >= sizeof(k2rt_dense_q4_api_v11)) {
        auto next = device_api;
        next.base.minor = 1;
        next.base.bytes = sizeof next;
        std::memcpy(out, &next, sizeof next);
        *written = sizeof next;
        return K2RT_OK;
    }
    if (request->minor_min != 0 || request->table_capacity < sizeof api) return K2RT_VERSION;
    std::memcpy(out, &api, sizeof api);
    *written = sizeof api;
    return K2RT_OK;
}

#include "model-weight.inc"
