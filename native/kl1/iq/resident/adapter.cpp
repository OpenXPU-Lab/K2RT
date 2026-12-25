// SPDX-License-Identifier: Apache-2.0
#include "adapter.h"

#include <cstring>
#include <limits>

namespace k2rt41::submit19 {
namespace {
constexpr uint32_t status_bytes = K2RT41_IQ2S_GU_STATUS_BYTES + K2RT41_IQ2S_DOWN_STATUS_BYTES;
constexpr uint32_t down_mask = (1u << K2RT41_IQ2S_TOP) - 1;
constexpr uint32_t argc[] = {6, 5, 5, 6, 4};
constexpr uint32_t pointers[] = {4, 3, 3, 4, 3};

bool equal(const char *lhs, const char *rhs) noexcept {
    return lhs && rhs && std::strcmp(lhs, rhs) == 0;
}

bool idle(const k2rt_v04_report &report, uint32_t pd) noexcept {
    return (report.pd_mask & (1u << pd)) && !(report.pending_mask | report.ambiguous_mask);
}

bool good_report(const k2rt_v04_report &report, uint32_t pd) noexcept {
    return idle(report, pd) && (report.pinned_mask & (1u << pd)) && !report.failed && !report.closing;
}

bool addable(uint64_t base, uint64_t extent) noexcept {
    return extent <= std::numeric_limits<uint64_t>::max() - base;
}

bool same_counters(const k2rt_v04_report &a, const k2rt_v04_report &b, uint64_t d2h) noexcept {
    return addable(a.d2h_bytes, d2h) && b.d2h_bytes == a.d2h_bytes + d2h &&
           b.h2d_bytes == a.h2d_bytes && b.copy_bytes == a.copy_bytes &&
           b.code_h2d_bytes == a.code_h2d_bytes && b.code_d2h_bytes == a.code_d2h_bytes &&
           b.allocations == a.allocations && b.releases == a.releases && b.bindings == a.bindings &&
           addable(a.launch_attempts, K2RT41_IQ2S_COMMANDS) &&
           b.launch_attempts == a.launch_attempts + K2RT41_IQ2S_COMMANDS &&
           addable(a.launches, K2RT41_IQ2S_COMMANDS) && b.launches == a.launches + K2RT41_IQ2S_COMMANDS &&
           addable(a.waits, 1) && b.waits == a.waits + 1 && b.launch_ns >= a.launch_ns && b.wait_ns >= a.wait_ns;
}

uint64_t difference(uint64_t before, uint64_t after) noexcept {
    return after >= before ? after - before : 0;
}

uint32_t difference_count(uint64_t before, uint64_t after) noexcept {
    const auto delta = difference(before, after);
    return delta <= UINT32_MAX ? static_cast<uint32_t>(delta) : UINT32_MAX;
}

uint32_t status_mask(const uint8_t *records, uint32_t rows) noexcept {
    uint32_t mask = 0;
    constexpr uint8_t valid[64] = {1};
    for (uint32_t row = 0; row < rows; ++row) {
        if (std::memcmp(records + 64 * row, valid, sizeof(valid)) == 0) mask |= 1u << row;
    }
    return mask;
}

int32_t owner_check(int32_t status) noexcept {
    if (status == K2RT41_OK || status == K2RT41_INVALID || status == K2RT41_UNSUPPORTED) return status;
    return K2RT41_FAILED;
}
}  // namespace

k2rt41_iq2s_borrow_v1 Adapter::borrow() noexcept {
    return {sizeof(k2rt41_iq2s_borrow_v1), config_.pd,
            K2RT41_IQ2S_CAP_ALL | K2RT41_IQ2S_CAP_STATUS_READBACK, K2RT41_IQ2S_KERNELS,
            config_.owner, config_.generation, config_.stream, config_.manifest_sha256, config_.kernels,
            this, preflight_callback, submit_callback, complete_callback};
}

bool Adapter::expired() noexcept {
    const auto now = config_.hooks.now_ns(config_.hooks.context);
    const bool invalid = !now || now < last_time_;
    last_time_ = now;
    evidence_.expired |= invalid || now >= config_.deadline_ns;
    return evidence_.expired;
}

bool Adapter::report(k2rt_v04_report &out, bool &valid) const noexcept {
    valid = k2rt_v04_report_state(config_.session, &out) == K2RT_OK;
    return valid;
}

int32_t Adapter::prepare(const k2rt41_iq2s_plan_v1 *plan) {
    if (active_ || quarantined_) return K2RT41_FAILED;
    const auto &hooks = config_.hooks;
    if (!config_.session || !config_.deadline_ns || !config_.kernels || !hooks.context ||
        !hooks.verify || !hooks.resolve || !hooks.reserve || !hooks.finish || !hooks.now_ns) return K2RT41_UNSUPPORTED;
    if (!plan || plan->size != sizeof(*plan) || plan->count != K2RT41_IQ2S_COMMANDS || !plan->views ||
        plan->kernels != config_.kernels || plan->pd != config_.pd || plan->pd >= K2RT_V04_PDS ||
        plan->owner != config_.owner || plan->generation != config_.generation || plan->stream != config_.stream ||
        plan->status_d2h_bytes != status_bytes || !equal(plan->manifest_sha256, config_.manifest_sha256)) return K2RT41_INVALID;

    if (expired()) return K2RT41_FAILED;
    if (!report(evidence_.before, evidence_.before_valid) || !good_report(evidence_.before, plan->pd)) return K2RT41_FAILED;
    const int32_t verified = owner_check(hooks.verify(hooks.context, plan));
    if (verified) return verified;
    const auto *specs = equal(plan->kernels[K2RT41_IQ2S_DECODE].raw_sha256,
                              k2rt41_iq3xxs_kernel_specs_v1()[K2RT41_IQ2S_DECODE].raw_sha256)
                      ? k2rt41_iq3xxs_view_specs_v1() : k2rt41_iq2s_view_specs_v1();
    const auto &banks = config_.gu_banks;
    const auto present = [](const main41::View &v) { return v.id || v.offset || v.bytes; };
    const bool split = present(banks[0]) || present(banks[1]);
    constexpr auto gu = K2RT41_IQ2S_GU_BANK;
    std::array<main41::View, K2RT41_IQ2S_VIEWS + 1> ranges{};
    size_t count = 0;
    const auto insert = [&](main41::View v) {
        if (!v.id || !v.bytes || !addable(v.offset, v.bytes) || count == ranges.size()) return false;
        for (size_t i = 0; i < count; ++i) {
            const auto &r = ranges[i];
            if (v.id == r.id && v.offset < r.offset + r.bytes && r.offset < v.offset + v.bytes) return false;
        }
        ranges[count++] = v;
        return true;
    };
    for (uint32_t role = 0; role < spans_.size(); ++role) {
        const auto &view = plan->views[role];
        if (view.size != sizeof(view) || view.pd != config_.pd || view.owner != config_.owner ||
            view.generation != config_.generation || view.pool != K2RT41_HBM || view.access != specs[role].access ||
            !view.allocation || !view.write_id || view.bytes != specs[role].bytes ||
            !addable(view.offset, view.bytes)) return K2RT41_INVALID;
        auto &span = spans_[role];
        if (split && role == gu) {
            for (const auto &bank : banks) {
                if (bank.bytes != view.bytes / 2 || bank.offset % 256 || !insert(bank)) return K2RT41_INVALID;
            }
            span = {banks[0].id, banks[0].offset};
            continue;
        }
        span = {};
        const int32_t resolved = owner_check(hooks.resolve(hooks.context, &view, &span));
        if (resolved) return resolved;
        if (!insert({span.id, span.offset, view.bytes})) return K2RT41_INVALID;
    }

    for (uint32_t index = 0; index < plan->count; ++index) {
        const auto &command = plan->commands[index];
        if (expired()) return K2RT41_FAILED;
        if (command.kernel >= K2RT41_IQ2S_KERNELS || command.argc != argc[command.kernel] ||
            command.dependency != (index ? index - 1 : K2RT41_IQ2S_NO_DEPENDENCY)) return K2RT41_INVALID;
        auto &packed = commands_[index];
        packed = {};
        packed.id = config_.kernels[command.kernel].binding;
        packed.count = command.argc;
        if (!packed.id) return K2RT41_INVALID;
        for (uint32_t j = 0; j < command.argc; ++j) {
            const auto &arg = command.args[j];
            if (j >= pointers[command.kernel]) {
                if (arg.kind != K2RT41_IQ2S_U32_ARG || arg.role || arg.access || arg.offset || arg.bytes) return K2RT41_INVALID;
                packed.args[j] = {arg.u32, 0, 0, K2RT_V04_U32, 0};
                continue;
            }
            if (arg.kind != K2RT41_IQ2S_VIEW_ARG || arg.role >= spans_.size() || arg.u32 ||
                (arg.access != K2RT41_READ && arg.access != K2RT41_WRITE)) return K2RT41_INVALID;
            const auto &view = plan->views[arg.role];
            const auto span = spans_[arg.role];
            if ((arg.access & view.access) != arg.access || !arg.bytes || arg.offset > view.bytes ||
                arg.bytes > view.bytes - arg.offset) return K2RT41_INVALID;
            if (split && arg.role == gu) {
                const auto slot = view.bytes / K2RT41_IQ2S_EXPERT_COUNT;
                if (index < 1 || index > 24 || j != 0 || arg.access != K2RT41_READ ||
                    (command.kernel != K2RT41_IQ2S_DECODE && command.kernel != K2RT41_IQ2S_FOLD) ||
                    command.expert >= K2RT41_IQ2S_EXPERT_COUNT || command.expert != plan->experts[(index - 1) / 3] ||
                    arg.bytes != slot || arg.offset != slot * command.expert) return K2RT41_INVALID;
                const auto &bank = banks[command.expert / 128];
                const auto relative = arg.offset % bank.bytes;
                if (arg.bytes > bank.bytes - relative) return K2RT41_INVALID;
                packed.args[j] = {bank.id, bank.offset + relative, arg.bytes, K2RT_V04_PTR, 0};
            } else {
                packed.args[j] = {span.id, span.offset + arg.offset, arg.bytes, K2RT_V04_PTR, 0};
            }
        }
        const auto status = k2rt_v04_validate_launch(config_.session, plan->pd, packed.id, packed.args.data(), packed.count);
        if (status != K2RT_OK) {
            evidence_.failed_command = index;
            return status == K2RT_INVALID ? K2RT41_INVALID :
                   status == K2RT_UNSUPPORTED ? K2RT41_UNSUPPORTED : K2RT41_FAILED;
        }
    }
    y_write_id_ = plan->views[K2RT41_IQ2S_Y].write_id;
    return expired() ? K2RT41_FAILED : K2RT41_OK;
}

int32_t Adapter::submit(const k2rt41_iq2s_plan_v1 *plan, uint64_t *ticket) {
    if (!ticket || *ticket || active_) return K2RT41_FAILED;
    const int32_t verified = prepare(plan);
    if (verified) return verified;
    const auto &hooks = config_.hooks;
    reservation_ = {};
    const int32_t reserve_status = hooks.reserve(hooks.context, plan, spans_.data(), &reservation_);
    active_ = reservation_.ticket || reservation_.write_id;
    *ticket = reservation_.ticket;
    if (reserve_status || !reservation_.ticket || reservation_.write_id != y_write_id_) return K2RT41_FAILED;

    for (uint32_t index = 0; index < commands_.size(); ++index) {
        if (expired()) {
            evidence_.failed_command = index;
            return K2RT41_FAILED;
        }
        const auto &op = commands_[index];
        evidence_.launch_status = k2rt_v04_launch(config_.session, config_.pd, op.id, op.args.data(), op.count);
        if (evidence_.launch_status != K2RT_OK) {
            evidence_.failed_command = index;
            return K2RT41_FAILED;
        }
    }
    submitted_ = true;
    return K2RT41_OK;
}

bool Adapter::retire() {
    evidence_.wait_status = k2rt_v04_wait(config_.session, config_.pd);
    if (!report(evidence_.after_wait, evidence_.after_wait_valid) || evidence_.wait_status != K2RT_OK ||
        !idle(evidence_.after_wait, config_.pd)) {
        drain();
        return false;
    }
    evidence_.retired = true;
    return true;
}

void Adapter::drain() {
    evidence_.drain_attempted = true;
    evidence_.drain_status = k2rt_v04_wait(config_.session, config_.pd);
    evidence_.retired = report(evidence_.after_drain, evidence_.after_drain_valid) &&
                        evidence_.drain_status == K2RT_OK && idle(evidence_.after_drain, config_.pd);
}

bool Adapter::read_status() {
    std::array<uint8_t, K2RT41_IQ2S_GU_STATUS_BYTES> gu{};
    std::array<uint8_t, K2RT41_IQ2S_DOWN_STATUS_BYTES> down{};
    auto read = [&](Span span, auto &out, uint32_t &bytes) {
        if (expired()) return false;
        evidence_.download_status = k2rt_v04_download(config_.session, config_.pd, span.id, span.offset,
                                                     out.data(), out.size());
        if (evidence_.download_status == K2RT_OK) bytes = static_cast<uint32_t>(out.size());
        return evidence_.download_status == K2RT_OK;
    };
    const bool complete = read(spans_[K2RT41_IQ2S_GU_STATUS], gu, evidence_.gu_status_bytes) &&
                          read(spans_[K2RT41_IQ2S_DOWN_STATUS], down, evidence_.down_status_bytes);
    if (evidence_.gu_status_bytes) evidence_.gu_status_mask = status_mask(gu.data(), 1);
    if (evidence_.down_status_bytes) evidence_.down_status_mask = status_mask(down.data(), K2RT41_IQ2S_TOP);
    return complete;
}

int32_t Adapter::complete(uint64_t ticket, int32_t submit_status, k2rt41_iq2s_completion_v1 *out) {
    if (!active_) return K2RT41_FAILED;
    const bool output_valid = out && out->size == sizeof(*out) && out->stats.size == sizeof(out->stats);
    const bool fully_submitted = submitted_ && submit_status == K2RT41_OK && ticket == reservation_.ticket;
    const bool retired_normally = retire();  // Best-effort drain even after submit failure or deadline.
    const bool launch_counters = retired_normally && good_report(evidence_.after_wait, config_.pd) &&
                                 same_counters(evidence_.before, evidence_.after_wait, 0);
    const bool within_deadline = !expired();
    bool status_read = false;
    if (output_valid && fully_submitted && launch_counters && within_deadline) status_read = read_status();
    const bool status_attempted = evidence_.gu_status_bytes || evidence_.down_status_bytes || evidence_.download_status != K2RT_OK;
    if (status_attempted) {
        if (!report(evidence_.after_status, evidence_.after_status_valid) || !idle(evidence_.after_status, config_.pd)) drain();
    }
    evidence_.after = evidence_.drain_attempted ? evidence_.after_drain :
                      status_attempted ? evidence_.after_status : evidence_.after_wait;
    evidence_.after_valid = evidence_.drain_attempted ? evidence_.after_drain_valid :
                            status_attempted ? evidence_.after_status_valid : evidence_.after_wait_valid;
    const bool late = expired();
    const bool transport_ok = status_read && !evidence_.drain_attempted && evidence_.after_valid &&
                              good_report(evidence_.after, config_.pd) &&
                              same_counters(evidence_.before, evidence_.after, status_bytes);
    bool success = output_valid && fully_submitted && launch_counters && transport_ok && !late &&
                   evidence_.gu_status_mask == 1 && evidence_.down_status_mask == down_mask;
    quarantined_ = late || !fully_submitted || !retired_normally || !output_valid || !launch_counters || !transport_ok;
    const auto disposition = success ? Disposition::publishable : quarantined_ ? Disposition::quarantine : Disposition::invalidate;
    evidence_.finish_status = config_.hooks.finish(config_.hooks.context, &reservation_, disposition, &evidence_);
    if (evidence_.finish_status != K2RT41_OK) {
        quarantined_ = true;
        success = false;
    }

    if (output_valid) {
        *out = {};
        out->size = sizeof(*out);
        out->stats.size = sizeof(out->stats);
        out->flags = success ? K2RT41_IQ2S_COMPLETE_ALL : 0;
        out->write_id = success ? reservation_.write_id : 0;
        out->gu_status_mask = evidence_.gu_status_mask;
        out->down_status_mask = evidence_.down_status_mask;
        out->gu_status_d2h_bytes = evidence_.gu_status_bytes;
        out->down_status_d2h_bytes = evidence_.down_status_bytes;
        if (evidence_.before_valid && evidence_.after_valid) {
            const auto &a = evidence_.before;
            const auto &b = evidence_.after;
            out->stats.launches = difference_count(a.launches, b.launches);
            out->stats.waits = difference_count(a.waits, b.waits);
            out->stats.h2d_bytes = difference(a.h2d_bytes, b.h2d_bytes);
            out->stats.d2h_bytes = difference(a.d2h_bytes, b.d2h_bytes);
            out->stats.d2d_bytes = difference(a.copy_bytes, b.copy_bytes);
            out->stats.submit_ns = difference(a.launch_ns, b.launch_ns);
            out->stats.wait_ns = difference(a.wait_ns, b.wait_ns);
        }
    }
    active_ = submitted_ = false;
    reservation_ = {};
    return success ? K2RT41_OK : K2RT41_FAILED;
}

int32_t Adapter::preflight_callback(void *context, const k2rt41_iq2s_plan_v1 *plan) {
    if (!context) return K2RT41_INVALID;
    auto &adapter = *static_cast<Adapter *>(context);
    if (adapter.active_ || adapter.quarantined_) return K2RT41_FAILED;
    adapter.evidence_ = {};
    return adapter.prepare(plan);
}

int32_t Adapter::submit_callback(void *context, const k2rt41_iq2s_plan_v1 *plan, uint64_t *ticket) {
    return context ? static_cast<Adapter *>(context)->submit(plan, ticket) : K2RT41_INVALID;
}

int32_t Adapter::complete_callback(void *context, uint64_t ticket, int32_t status, k2rt41_iq2s_completion_v1 *out) {
    return context ? static_cast<Adapter *>(context)->complete(ticket, status, out) : K2RT41_INVALID;
}

}  // namespace k2rt41::submit19
