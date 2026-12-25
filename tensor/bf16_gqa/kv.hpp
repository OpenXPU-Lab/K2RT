#pragma once
#include "k2rt_buffer.h"
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace k2rt::bf16_gqa {

inline constexpr uint32_t head_dim=128;

struct Shape {
    uint32_t query_heads, kv_heads, page_tokens;
    uint64_t capacity_tokens;
};

struct Sequence {
    uint64_t buffer;
    size_t index;
};

struct Words {
    const uint16_t *data;
    size_t count;
};

struct ByteView {
    uint64_t address, offset, bytes;
};

struct PageView {
    uint64_t buffer, generation, stream, first_token, rows, row_bytes;
    uint32_t pd;
    ByteView key, value;
};

class Error : public std::runtime_error {
public:
    const k2rt_status status;
    Error(k2rt_status status,const char *operation);
};

// The buffer context is borrowed on its opening thread. Allocate one arena
// from the existing owner. Each sequence receives a disjoint, fixed extent.
// Close explicitly before destroying the context. The caller keeps it and
// its SDK alive until the Runtime has proved outstanding work complete.
class Arena {
    struct State {
        Shape shape;
        uint64_t offset, row_bytes, plane_bytes, committed=0;
        std::vector<uint32_t> pages;
    };

    const k2rt_buffer_api_v1 api;
    k2rt_context *const owner;
    const uint64_t bytes;
    k2rt_state_v1 identity{};
    uint64_t alloc_id=0, next_offset=0;
    bool failed=false;
    std::vector<State> sequences;

    const State& state(Sequence sequence) const;
    void ready() const;
    PageView span(const State&,uint64_t first,uint64_t count) const;

public:
    Arena(const k2rt_buffer_api_v1&,k2rt_context*,uint64_t bytes);
    Arena(const Arena&)=delete;
    Arena& operator=(const Arena&)=delete;

    // Each local physical page index appears exactly once. Supply all pages
    // for ceil(capacity_tokens / page_tokens), including the final short page.
    Sequence add(Shape,std::vector<uint32_t> physical_pages);

    // Host sources are [new token][kv_head][128] independent K and V planes.
    // Validate all views before copying. A partial upload invalidates the
    // arena and publishes zero new positions. Never retry that append.
    void append(Sequence,uint64_t start,uint64_t tokens,Words key,Words value);

    // Read-only logical prefix metadata, valid only while the owner is live.
    // A device consumer must retain/pin the buffer through device completion.
    PageView page(Sequence,uint64_t logical_page) const;
    uint64_t committed(Sequence sequence) const;
    bool poisoned() const noexcept { return failed; }
    k2rt_status close() noexcept;
};

} // namespace k2rt::bf16_gqa
