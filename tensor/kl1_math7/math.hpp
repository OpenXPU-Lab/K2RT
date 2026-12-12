#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace kl1math {

using Floats = std::vector<float>;
using Codes = std::vector<int8_t>;
inline constexpr unsigned tile_m = 32;
inline constexpr float code_max = 127.0f;

inline void require(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

enum class Route { separate, packed };
enum class Operation { matrix, image };

struct Request {
    Operation op = Operation::matrix;
    unsigned rows = 0;
    unsigned channels = 0, height = 0, width = 0, kernel = 0, stride = 0, pad = 0;
    Floats input;

    unsigned output_side(unsigned side) const { return (side + 2 * pad - kernel) / stride + 1; }

    void check(unsigned k) const {
        require(rows && rows <= 256, "request row bound");
        if (op == Operation::matrix) {
            require(input.size() == size_t(rows) * k, "matrix input shape");
            return;
        }
        require(channels && channels <= 64 && height && height <= 64 && width && width <= 64 &&
                kernel && kernel <= 16 && stride && stride <= 16 && pad <= 8 &&
                height + 2 * pad >= kernel && width + 2 * pad >= kernel, "image geometry");
        require(channels * kernel * kernel == k && rows == output_side(height) * output_side(width) &&
                input.size() == size_t(channels) * height * width, "image input shape");
    }
};

struct Block {
    size_t first;
    unsigned rows;
};

inline std::vector<Block> schedule(const std::vector<Request> &requests, Route route) {
    std::vector<Block> blocks;
    size_t pending_first = 0;
    unsigned pending_rows = 0;
    for (const Request &request : requests) {
        pending_rows += request.rows;
        while (pending_rows >= tile_m) {
            blocks.push_back({pending_first, tile_m});
            pending_first += tile_m;
            pending_rows -= tile_m;
        }
        if (route == Route::separate && pending_rows) {
            blocks.push_back({pending_first, pending_rows});
            pending_first += pending_rows;
            pending_rows = 0;
        }
    }
    if (pending_rows) blocks.push_back({pending_first, pending_rows});
    return blocks;
}

// Select using verified end-to-end measurements when both measurements are supplied.
// With no measurements, use fewer FC submissions as a deterministic cost estimate.
inline Route choose(const std::vector<Request> &requests, uint64_t separate_ns = 0, uint64_t packed_ns = 0) {
    require((separate_ns == 0) == (packed_ns == 0), "missing measurement for one route");
    if (separate_ns) return packed_ns < separate_ns ? Route::packed : Route::separate;
    return schedule(requests, Route::packed).size() < schedule(requests, Route::separate).size()
        ? Route::packed : Route::separate;
}

inline float maximum(const Floats &values) {
    float result = 0;
    for (const float value : values) {
        require(std::isfinite(value) && std::abs(value) <= 1.0e7f, "nonfinite or excessive input");
        result = std::max(result, std::abs(value));
    }
    return result;
}

inline int8_t quantize(float value, float peak) {
    return peak == 0 ? int8_t{0} : static_cast<int8_t>(std::lround(double(value) * 127.0 / peak));
}

inline float get_pixel(const Request &source, unsigned channel, int y, int x) {
    if (y < 0 || x < 0 || y >= int(source.height) || x >= int(source.width)) return 0;
    return source.input[(size_t(channel) * source.height + unsigned(y)) * source.width + unsigned(x)];
}

inline unsigned padded(unsigned value) { return (value + 31u) / 32u * 32u; }

struct Prepared {
    unsigned n, k, pn, pk;
    size_t rows = 0;
    Codes x, w;
    double factor = 0;

    Prepared(const std::vector<Request> &requests, const Floats &weight, const Floats &bias,
             unsigned out, unsigned inner) : n(out), k(inner), pn(padded(n)), pk(padded(k)) {
        require(n && n <= 2048 && k && k <= 2048 && !requests.empty() && requests.size() <= 16 &&
                weight.size() == size_t(n) * k && bias.size() == n, "matrix admission");
        maximum(bias);
        float peak_x = 0;
        for (const auto &r : requests) {
            r.check(k);
            rows += r.rows;
            peak_x = std::max(peak_x, maximum(r.input));
        }
        require(rows <= 256, "group row bound");
        const float peak_w = maximum(weight);
        factor = double(peak_x) * peak_w / (127.0 * 127.0);
        x.resize(rows * pk);
        w.resize(size_t(pn) * pk);
        for (unsigned o = 0; o < n; ++o)
            for (unsigned i = 0; i < k; ++i) w[size_t(o) * pk + i] = quantize(weight[size_t(o) * k + i], peak_w);
        size_t offset = 0;
        for (const auto &r : requests) {
            if (r.op == Operation::matrix) {
                for (unsigned row = 0; row < r.rows; ++row)
                    for (unsigned i = 0; i < k; ++i)
                        x[(offset + row) * pk + i] = quantize(r.input[size_t(row) * k + i], peak_x);
            } else {
                const unsigned ow = r.output_side(r.width);
                for (unsigned row = 0; row < r.rows; ++row) {
                    const int y = int(row / ow * r.stride) - int(r.pad);
                    const int col = int(row % ow * r.stride) - int(r.pad);
                    size_t j = (offset + row) * pk;
                    for (unsigned c = 0; c < r.channels; ++c)
                        for (unsigned i = 0; i < r.kernel; ++i)
                            for (unsigned l = 0; l < r.kernel; ++l)
                                x[j++] = quantize(get_pixel(r, c, y + int(i), col + int(l)), peak_x);
                }
            }
            offset += r.rows;
        }
    }

    void gather(Block block, Codes &destination) const {
        require(block.rows && block.rows <= tile_m && block.first <= rows && block.rows <= rows - block.first &&
                destination.size() == size_t(tile_m) * pk, "activation view bounds");
        const size_t count = size_t(block.rows) * pk;
        std::copy_n(x.data() + block.first * pk, count, destination.data());
        std::fill(destination.begin() + count, destination.end(), 0);
    }

    void scatter(Block block, const Floats &physical, const Floats &bias, Floats &out) const {
        require(block.rows && block.rows <= tile_m && block.first <= rows && block.rows <= rows - block.first &&
                physical.size() == size_t(tile_m) * pn && out.size() == size_t(rows) * n && bias.size() == n,
                "result view bounds");
        for (unsigned r = 0; r < block.rows; ++r)
            for (unsigned o = 0; o < n; ++o)
                out[(block.first + r) * n + o] = float(double(physical[size_t(r) * pn + o]) * factor + bias[o]);
    }
};

}  // namespace kl1math
