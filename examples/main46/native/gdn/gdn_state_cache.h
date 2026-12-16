// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "gdn46_native.h"

#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace gdn46 {
// Stores private snapshots, never ggml tensor addresses. Owner holds the same
// opening-thread lease as the GDN executor; this cache is not thread safe.
class StateCache {
public:
    struct Candidate {
        Sequence sequence{};
        std::vector<float> history, state;
        bool reuse{};
    };

    Candidate take(unsigned layer, uint64_t generation, bool allow_hit,
                   const float* history, const float* state) {
        if (layer>=layer_slots) return {};
        auto& slot=slots_[layer];
        // Check history first: GGML branch switches normally differ within a
        // few contiguous cache lines, and then the large state can be skipped.
        const bool reuse=allow_hit && generation && generation==slot.generation &&
            history && state && slot.sequence.layer==layer && slot.sequence.cookie &&
            slot.sequence.next_step &&
            slot.history.size()==history_bytes/sizeof(float) &&
            slot.state.size()==state_bytes/sizeof(float) &&
            std::memcmp(slot.history.data(),history,history_bytes)==0 &&
            std::memcmp(slot.state.data(),state,state_bytes)==0;
        Candidate out{reuse ? slot.sequence : Sequence{},std::move(slot.history),std::move(slot.state),reuse};
        // Retire the snapshot before any owner operation; a failed layer,
        // abandoned trial or failed readback cannot be reused.
        slot={};
        out.history.resize(history_bytes/sizeof(float));
        out.state.resize(state_bytes/sizeof(float));
        return out;
    }

    void publish(unsigned layer, uint64_t generation, Candidate&& item) noexcept {
        if (layer>=layer_slots || !generation || item.sequence.layer!=layer ||
            !item.sequence.cookie || !item.sequence.next_step ||
            item.history.size()!=history_bytes/sizeof(float) || item.state.size()!=state_bytes/sizeof(float))
            return;
        slots_[layer]={generation,item.sequence,std::move(item.history),std::move(item.state)};
    }
    void clear() noexcept {
        for(auto& slot:slots_) slot={};
    }

private:
    struct Entry {
        uint64_t generation{};
        Sequence sequence{};
        std::vector<float> history, state;
    };
    Entry slots_[layer_slots]{};
};
} // namespace gdn46
