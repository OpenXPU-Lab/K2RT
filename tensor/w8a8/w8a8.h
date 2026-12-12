#pragma once
#include <cstdint>
#include <vector>

namespace k2rt::w8a8 {

struct Activations {
    uint32_t rows, inner;
    std::vector<int8_t> values; // [rows, inner]
    std::vector<float> scales;  // one per row
};

struct Weights {
    uint32_t columns, inner;
    std::vector<int8_t> values; // [columns, inner], already quantized
    std::vector<float> scales;  // one per column
};

/* Host quantization of finite FP32 or BF16. Signed symmetric RNE with the
 * CUDA order of FP32 operations. All-zero rows have scale 0. */
Activations quantize(const std::vector<float>& input,uint32_t rows,uint32_t inner);
Activations quantize_bf16(const std::vector<uint16_t>& input,uint32_t rows,uint32_t inner);

/* Integer products use K2RT public FC operators. Nothing is published until
 * all K slices complete. Returns a row-major host [rows, columns] matrix. */
std::vector<int32_t> dot(const Activations& input,const Weights& weight);

/* Dequantize a supplied I32 result with the row and column scales, plus an
 * optional FP32 bias per column. Empty bias means zero. */
std::vector<float> dequantize(const Activations& input,const Weights& weight,
                              const std::vector<int32_t>& accum,const std::vector<float>& bias={});
/* The BF16 output variant accepts bias words in BF16, matching its output. */
std::vector<uint16_t> dequantize_bf16(const Activations& input,const Weights& weight,
                                      const std::vector<int32_t>& accum,const std::vector<uint16_t>& bias={});

} // namespace k2rt::w8a8
