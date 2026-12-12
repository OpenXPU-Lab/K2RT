#pragma once

#include "k2rt_native_arena.h"
#include "stream_shape.h"

namespace k2rt::readband_stream {
constexpr uint64_t guard = K2RT_READBAND_STREAM_GUARD_BYTES;
constexpr uint64_t whole = K2RT_READBAND_STREAM_BYTES + 2 * guard;

inline bool valid(const k2rt_native_range_v1 &range) noexcept {
    return range.address && range.id && range.owner && range.bytes == whole &&
           range.address % guard == 0 && range.address <= UINT64_MAX - whole;
}

// Use the native range only while leased from a live owner on its own PD.
// The caller fences that owner's queue before checking any guard or output.
inline k2rt_status write(const k2rt_native_range_v1 &destination, uint64_t &payload) noexcept {
    if (!valid(destination)) return K2RT_INVALID;
    payload = destination.address + guard;
    return K2RT_OK;
}

inline k2rt_status copy(const k2rt_native_range_v1 &source, const k2rt_native_range_v1 &destination,
                        uint64_t (&args)[2]) noexcept {
    if (!valid(source) || !valid(destination)) return K2RT_INVALID;
    if (source.owner != destination.owner) return K2RT_OWNER;
    if (source.id == destination.id || (source.address < destination.address + whole &&
                                         destination.address < source.address + whole)) return K2RT_INVALID;
    args[0] = source.address + guard;
    args[1] = destination.address + guard;
    return K2RT_OK;
}
} // namespace k2rt::readband_stream
