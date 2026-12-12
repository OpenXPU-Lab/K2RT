#pragma once
#include "../logical/wire.h"
namespace logical {
inline uint64_t extra_bytes(const k2rt_card_shard_v1& s,unsigned count,unsigned guard) {
    return (count-1)*(s.x_bytes+s.y_bytes+64+6*guard);
}
// Extend both matrices in the sealed host mapping, never W. Keep physical
// shape and all on-device lease lengths in units of one complete FC shard.
inline k2rt_card_shard_v1 mapping(k2rt_card_shard_v1 s,unsigned count) {
    s.x_bytes*=count;
    s.y_bytes*=count;
    return s;
}
}
