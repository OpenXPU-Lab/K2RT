#pragma once

namespace k2rt_matrix {
constexpr unsigned clusters = 4;
constexpr unsigned cores = 16;
constexpr unsigned workers = clusters * cores;
constexpr unsigned tile = 256;
constexpr unsigned line_words = 16;
constexpr unsigned partial_bytes = workers * line_words * 4;
constexpr unsigned metadata_bytes = 3 * line_words * 4;
constexpr unsigned max_k = 16384;
constexpr unsigned max_m = 32;
constexpr unsigned short_k = 2048;
constexpr unsigned max_n = 131072;
constexpr unsigned max_stride = 262144;

constexpr unsigned scan_words = 5;
constexpr unsigned encode_words = 14;
constexpr unsigned short_words = 11;
constexpr unsigned sum_words = 15;

constexpr unsigned code_alignment = 64;
constexpr unsigned f32_alignment = 16;
constexpr unsigned max_magnitude_bits = 0x7e800000U;
constexpr unsigned min_magnitude_bits = 0x08000000U;
constexpr float residual_bound_factor = 0.00396875f;  // 127 / 32000

enum ActivationStatus : unsigned {
    activation_ok = 0,
    activation_out_of_range = 1,
};

struct alignas(64) ActivationMetadata {
    float maximum_high[line_words];
    float maximum_low[line_words];
    unsigned status;
    unsigned reserved[line_words - 1];
};
static_assert(sizeof(ActivationMetadata) == metadata_bytes, "activation metadata ABI");
}
