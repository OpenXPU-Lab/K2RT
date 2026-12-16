// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "gdn46_plan.h"
#include "provider.h"

namespace gdn46 {
struct Sequence {
    uint64_t cookie{};
    uint64_t next_step{};
    unsigned layer{};
    unsigned parity{};
};
struct StepReport {
    std::size_t failed_command = SIZE_MAX;
    unsigned launches{}, waits{}, status_reads{};
    uint64_t status_upload_bytes{}, status_download_bytes{};
    k2rt_status status{}, drain_status{};
    bool retire_owner{};
};

// Borrowed opening-thread session, with one Native instance per domain.
// Caller owns storage/image admission and holds an exclusive lease for scratch
// until Y has been copied or consumed. Sequence values cannot be cloned.
class Native {
public:
    Native() noexcept = default;
    Native(const Native&)=delete;
    Native& operator=(const Native&)=delete;

    bool configure(k2rt_v04_session*, unsigned pd, const View (&arenas)[arena_count],
                   const uint64_t (&handles)[image_count]) noexcept;
    View view(unsigned layer, const char* role) const noexcept;
    k2rt_status begin(unsigned layer, const void* history, const void* state, Sequence&) noexcept;
    k2rt_status upload_x(unsigned layer, const void* x) noexcept;
    k2rt_status download_y(const Sequence&, void* y) noexcept;
    k2rt_status end(const Sequence&, void* history, void* state) noexcept;
    k2rt_status step(Sequence&, StepReport&) noexcept;
    bool quarantined() const noexcept { return retire_; }

private:
    struct Epoch { uint64_t cookie{}, next_step{}; };
    bool active(const Sequence&) const noexcept;
    k2rt_status transfer(unsigned, const char*, const void*, void*) noexcept;
    k2rt_v04_session* session_{};
    unsigned pd_{};
    View arenas_[arena_count]{};
    uint64_t handles_[image_count]{};
    uint64_t graphs_[layer_slots][2]{};
    Epoch epochs_[layer_slots]{};
    uint64_t cookie_{}, y_cookie_{};
    unsigned input_layer_=layer_slots;
    bool retire_{};
};
} // namespace gdn46
