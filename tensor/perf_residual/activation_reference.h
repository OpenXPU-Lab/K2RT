#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

struct ActivationFP32 {
    std::array<std::vector<int8_t>, 2> codes;
    std::vector<float> residual;
    std::array<float, 2> maxima{};
};

inline ActivationFP32 activation_fp32(const std::vector<float> &input, size_t padded) {
    if (input.empty() || input.size() > padded) throw std::runtime_error("FP32 activation extent");
    ActivationFP32 result;
    result.residual.resize(input.size());
    const std::vector<float> *source = &input;
    for (unsigned level = 0; level < result.codes.size(); ++level) {
        auto &codes = result.codes[level];
        codes.resize(padded);
        float absmax = 0.0f;
        for (float value : *source) {
            if (!std::isfinite(value)) throw std::runtime_error("FP32 encoding requires finite inputs");
            absmax = std::max(absmax, std::fabs(value));
        }
        result.maxima[level] = absmax == 0.0f ? 1.0f : absmax;
        const float step = result.maxima[level] / 127.0f;
        if (!std::isnormal(step)) throw std::runtime_error("FP32 encoding requires normal steps");
        for (size_t i = 0; i < source->size(); ++i) {
            const long value = std::lround((*source)[i] / step);
            if (value < -127 || value > 127) throw std::runtime_error("FP32 activation code out of range");
            codes[i] = int8_t(value);
            if (level == 0) result.residual[i] = input[i] - float(value) * step;
        }
        source = &result.residual;
    }
    return result;
}
