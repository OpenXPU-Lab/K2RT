#pragma once

#include "math.hpp"

namespace kl1math {

// Weight quantization is shared by the whole call. Independent request maxima
// survive row packing because the device returns unit-scale integer dots.
struct IndependentPrepared {
    Prepared tensors;
    std::vector<double> row_factors;

    IndependentPrepared(const std::vector<Request> &requests, const Floats &weight, const Floats &bias,
                        unsigned n, unsigned k)
        : tensors(weight_layout(weight, bias, n, k)) {
        require(!requests.empty() && requests.size() <= 16, "independent group admission");
        tensors.rows = 0;
        std::vector<float> maxima;
        maxima.reserve(requests.size());
        for (const auto &request : requests) {
            request.check(k);
            tensors.rows += request.rows;
            maxima.push_back(maximum(request.input));
        }
        require(tensors.rows <= 256, "independent group row bound");
        tensors.x.assign(tensors.rows * tensors.pk, 0);
        row_factors.reserve(tensors.rows);
        const float peak_w = maximum(weight);
        size_t first = 0;
        for (size_t item = 0; item < requests.size(); ++item) {
            const auto &request = requests[item];
            const float peak_x = maxima[item];
            const double factor = double(peak_x) * peak_w / (127.0 * 127.0);
            row_factors.insert(row_factors.end(), request.rows, factor);
            if (request.op == Operation::matrix) {
                for (unsigned row = 0; row < request.rows; ++row)
                    for (unsigned i = 0; i < k; ++i)
                        tensors.x[(first + row) * tensors.pk + i] = quantize(request.input[size_t(row) * k + i], peak_x);
            } else {
                const unsigned columns = request.output_side(request.width);
                for (unsigned row = 0; row < request.rows; ++row) {
                    const int y = int(row / columns * request.stride) - int(request.pad);
                    const int x = int(row % columns * request.stride) - int(request.pad);
                    size_t at = (first + row) * tensors.pk;
                    for (unsigned c = 0; c < request.channels; ++c)
                        for (unsigned i = 0; i < request.kernel; ++i)
                            for (unsigned j = 0; j < request.kernel; ++j)
                                tensors.x[at++] = quantize(get_pixel(request, c, y + int(i), x + int(j)), peak_x);
                }
            }
            first += request.rows;
        }
    }

    void scatter(Block block, const Floats &physical, const Floats &bias, Floats &out) const {
        const auto &p = tensors;
        require(block.rows && block.rows <= tile_m && block.first <= p.rows && block.rows <= p.rows - block.first &&
                physical.size() == size_t(tile_m) * p.pn && out.size() == p.rows * p.n && bias.size() == p.n,
                "independent result view bounds");
        for (unsigned row = 0; row < block.rows; ++row) {
            const size_t logical = block.first + row;
            for (unsigned o = 0; o < p.n; ++o)
                out[logical * p.n + o] = float(double(physical[size_t(row) * p.pn + o]) * row_factors[logical] + bias[o]);
        }
    }

private:
    static Prepared weight_layout(const Floats &weight, const Floats &bias, unsigned n, unsigned k) {
        require(k && k <= 2048, "independent inner dimension bound");
        Request zero;
        zero.rows = 1;
        zero.input.resize(k);
        return Prepared({std::move(zero)}, weight, bias, n, k);
    }
};

}  // namespace kl1math
