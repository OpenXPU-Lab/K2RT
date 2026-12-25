#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <unistd.h>

namespace kl1_queue8 {

enum class StreamStatus { okay, rejected, requires_join, failed };
enum class CrossStream { require_completion, host_join };

struct Result {
    StreamStatus status = StreamStatus::okay;
    int sdk_status = 0;
    explicit operator bool() const { return status == StreamStatus::okay; }
};

class Ticket {
    template<size_t> friend class OrderedStreams;
    uint64_t epoch_ = 0, sequence_ = 0;
    size_t lane_ = 0;
};

// Tracks completion of work accepted on already owned, distinct XRE streams.
// The caller controls stream creation, allocation and task hazard discovery.
// A ticket does not pin memory or document aliasing, so all captured resources
// must be kept valid until the appropriate XRE completion boundary.
// Callbacks return XRE status codes and cannot re-enter or throw.
namespace detail {
inline uint64_t new_epoch() {
    static std::atomic<uint64_t> next{1};
    auto value = next.load(std::memory_order_relaxed);
    do {
        if (!value || value == UINT64_MAX) return 0;
    } while (!next.compare_exchange_weak(value, value + 1, std::memory_order_relaxed));
    return value;
}

inline uint64_t thread_epoch() {
    thread_local const auto owner = new_epoch();
    return owner;
}
}  // namespace detail

template<size_t count>
class OrderedStreams {
    static_assert(count > 0);
    struct Lane { uint64_t issued = 0, retired = 0; };
    std::array<Lane, count> lanes_{};
    const pid_t process_ = getpid();
    const uint64_t owner_ = detail::thread_epoch();
    const uint64_t epoch_ = detail::new_epoch();
    Result failure_{};

    bool owns() const { return epoch_ && owner_ && process_ == getpid() && owner_ == detail::thread_epoch(); }

    bool valid(Ticket ticket) const {
        return ticket.epoch_ == epoch_ && ticket.sequence_ && ticket.lane_ < count &&
               ticket.sequence_ <= lanes_[ticket.lane_].issued;
    }

    template<typename Wait>
    Result retire(size_t lane, Wait &wait) {
        auto &state = lanes_[lane];
        if (state.retired == state.issued) return {};
        const int rc = wait(lane);
        if (rc) return failure_ = {StreamStatus::failed, rc};
        state.retired = state.issued;
        return {};
    }

public:
    OrderedStreams() = default;
    OrderedStreams(const OrderedStreams &) = delete;
    OrderedStreams &operator=(const OrderedStreams &) = delete;

    template<typename Dependencies, typename Submit, typename Wait>
    Result submit(size_t lane, const Dependencies &dependencies, CrossStream cross,
                  Submit &&launch, Wait &&wait, Ticket &out) {
        if (!owns() || lane >= count || (cross != CrossStream::require_completion && cross != CrossStream::host_join))
            return {StreamStatus::rejected};
        if (!failure_) return failure_;
        if (lanes_[lane].issued == UINT64_MAX) return {StreamStatus::rejected};
        std::array<bool, count> join{};
        for (const auto &dependency : dependencies) {
            if (!valid(dependency)) return {StreamStatus::rejected};
            if (dependency.lane_ != lane && dependency.sequence_ > lanes_[dependency.lane_].retired)
                join[dependency.lane_] = true;
        }
        for (size_t other = 0; other < count; ++other) {
            if (!join[other]) continue;
            if (cross == CrossStream::require_completion) return {StreamStatus::requires_join};
            const auto result = retire(other, wait);
            if (!result) return result;
        }
        // A nonzero status may mean the device already accepted this command.
        // Keep the failure sticky and leave retirement and lifetime to the
        // external owner. There is no speculative second wait or release.
        const int rc = launch(lane);
        if (rc) return failure_ = {StreamStatus::failed, rc};
        out.epoch_ = epoch_;
        out.sequence_ = ++lanes_[lane].issued;
        out.lane_ = lane;
        return {};
    }

    template<typename Submit, typename Wait>
    Result submit(size_t lane, std::initializer_list<Ticket> dependencies, CrossStream cross,
                  Submit &&launch, Wait &&wait, Ticket &out) {
        return submit<std::initializer_list<Ticket>>(lane, dependencies, cross, launch, wait, out);
    }

    template<typename Wait>
    Result complete(Ticket ticket, Wait &&wait) {
        if (!owns()) return {StreamStatus::rejected};
        if (!failure_) return failure_;
        if (!valid(ticket)) return {StreamStatus::rejected};
        if (ticket.sequence_ <= lanes_[ticket.lane_].retired) return {};
        return retire(ticket.lane_, wait);
    }

    template<typename Wait>
    Result drain(Wait &&wait) {
        if (!owns()) return {StreamStatus::rejected};
        if (!failure_) return failure_;
        for (size_t lane = 0; lane < count; ++lane) {
            const auto result = retire(lane, wait);
            if (!result) return result;
        }
        return {};
    }
};
}  // namespace kl1_queue8
