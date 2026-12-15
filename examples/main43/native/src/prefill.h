// SPDX-License-Identifier: Apache-2.0
#ifndef MAIN43_PREFILL_H
#define MAIN43_PREFILL_H

#include <cstdint>

namespace main43::prefill {

inline constexpr std::uint32_t max_rows = 32;
inline constexpr std::uint32_t slots = 8;
inline constexpr std::uint32_t x_width = 2048;
inline constexpr std::uint32_t gu_width = 1024;
inline constexpr std::uint32_t y_width = 2048;

enum class Phase : std::uint32_t { gu = 0, down = 1 };
enum class Status : std::int32_t { ok = 0, invalid, unsupported, backend, incomplete, no_memory };

struct Position { std::uint32_t row, slot; };
struct Job {
    std::uint32_t expert, width;
    Position scatter[4];
};
struct Coverage { std::uint32_t m4, m1; };

// All callbacks are synchronous and scoped to one owner, PD, layer and graph
// generation. Return false after draining or retiring a failed device owner.
// prepare_x checks X and admits each GU encoding independently.
// prepare_down consumes the fully scattered GU tensor [row,slot,1024],
// executes SwiGLU, checks/repairs H per the owner contract and encodes Down.
// A projection emits [job.width, output_width] in scatter order and writes
// every active float before returning. No callback may publish graph output.
struct Backend {
    void* context;
    bool (*prepare_x)(void*, const float*, std::uint32_t);
    bool (*prepare_down)(void*, const float*, std::uint32_t);
    bool (*m1)(void*, Phase, const Job*, float*);
    bool (*m4)(void*, Phase, const Job*, float*);
};

// routes and coeff are row-major [rows,8]. x and y are [rows,2048].
// At least one job must be width 4. Without an admitted M4 callback, the
// caller keeps its established dispatch path. y is published only on success.
Status execute(const Backend&, const std::int32_t* routes, const float* coeff,
               const float* x, float* y, std::uint32_t rows, Coverage&) noexcept;
}
#endif
