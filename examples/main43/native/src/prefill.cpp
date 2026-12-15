// SPDX-License-Identifier: Apache-2.0
#include "prefill.h"

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <limits>
#include <new>
#include <vector>

namespace main43::prefill {
namespace {

struct ExpertRows {
    std::array<Position, max_rows> positions;
    std::uint32_t count = 0;
};

bool collect(const std::int32_t* routes, const float* coeff, std::uint32_t rows,
             std::array<ExpertRows, 256>& experts) {
    for (std::uint32_t row = 0; row < rows; ++row) {
        std::array<bool, 256> seen{};
        double total = 0;
        for (std::uint32_t slot = 0; slot < slots; ++slot) {
            const auto i = row * slots + slot;
            const auto id = static_cast<std::uint32_t>(routes[i]);
            const auto weight = coeff[i];
            if (id >= experts.size() || seen[id] || !std::isfinite(weight) || weight < 0 || weight > 1) {
                return false;
            }
            total += weight;
            seen[id] = true;
            auto& group = experts[id];
            group.positions[group.count++] = {row, slot};
        }
        if (std::abs(total - 1) > 0x1p-19) return false;
    }
    return true;
}

Status project(const Backend& backend, Phase phase, const std::vector<Job>& jobs,
               std::uint32_t width, float* ordered) {
    std::array<float, 4 * y_width> staging;
    for (const auto& job : jobs) {
        const auto active = job.width == 4 ? 4u : 1u;
        const auto words = active * width;
        std::fill_n(staging.begin(), words, std::numeric_limits<float>::quiet_NaN());
        const auto run = active == 4 ? backend.m4 : backend.m1;
        if (!run(backend.context, phase, &job, staging.data())) return Status::backend;
        if (!std::all_of(staging.begin(), staging.begin() + words,
                         [](float v) { return std::isfinite(v); })) return Status::incomplete;
        for (std::uint32_t lane = 0; lane < active; ++lane) {
            const auto pos = job.scatter[lane];
            std::copy_n(staging.data() + lane * width, width, ordered + (pos.row * slots + pos.slot) * width);
        }
    }
    return Status::ok;
}

void combine(const float* down, const float* coeff, float* y, std::uint32_t rows) {
    for (std::uint32_t row = 0; row < rows; ++row) {
        auto* output = y + row * y_width;
        std::fill_n(output, y_width, 0.0f);
        for (std::uint32_t slot = 0; slot < slots; ++slot) {
            const auto i = row * slots + slot;
            const auto* source = down + i * y_width;
            for (std::uint32_t col = 0; col < y_width; ++col) {
                // Separate rounded FP32 multiply and add in original slot order.
                const volatile float term = source[col] * coeff[i];
                output[col] += term;
            }
        }
        for (std::uint32_t col = 0; col < y_width; ++col) {
            if (output[col] == 0) output[col] = 0.0f;
        }
    }
}
}

Status execute(const Backend& backend, const std::int32_t* routes, const float* coeff,
               const float* x, float* y, std::uint32_t rows, Coverage& coverage) noexcept {
    coverage = {};
    if (!routes || !coeff || !x || !y || rows == 0 || rows > max_rows ||
        std::fegetround() != FE_TONEAREST) return Status::invalid;

    try {
        std::array<ExpertRows, 256> experts;
        if (!collect(routes, coeff, rows, experts)) return Status::invalid;
        for (const auto& expert : experts) {
            coverage.m4 += expert.count / 4;
            coverage.m1 += expert.count % 4;
        }
        if (!coverage.m4 || !backend.prepare_x || !backend.prepare_down || !backend.m4 ||
            (coverage.m1 && !backend.m1)) return Status::unsupported;

        std::vector<Job> jobs;
        jobs.reserve(coverage.m4 + coverage.m1);
        for (std::uint32_t id = 0; id < experts.size(); ++id) {
            const auto& group = experts[id];
            for (std::uint32_t i = 0; i < group.count;) {
                Job job{id, group.count - i >= 4 ? 4u : 1u, {}};
                std::copy_n(group.positions.data() + i, job.width, job.scatter);
                jobs.push_back(job);
                i += job.width;
            }
        }

        std::vector<float> gu(rows * slots * gu_width);
        std::vector<float> down(rows * slots * y_width);
        std::vector<float> result(rows * y_width);
        if (!backend.prepare_x(backend.context, x, rows)) return Status::backend;
        auto status = project(backend, Phase::gu, jobs, gu_width, gu.data());
        if (status != Status::ok) return status;
        if (!backend.prepare_down(backend.context, gu.data(), rows)) return Status::backend;
        status = project(backend, Phase::down, jobs, y_width, down.data());
        if (status != Status::ok) return status;
        combine(down.data(), coeff, result.data(), rows);
        if (!std::all_of(result.begin(), result.end(),
                         [](float v) { return std::isfinite(v); })) return Status::incomplete;
        std::copy(result.begin(), result.end(), y);
        return Status::ok;
    } catch (const std::bad_alloc&) {
        return Status::no_memory;
    } catch (...) {
        return Status::backend;
    }
}
}
