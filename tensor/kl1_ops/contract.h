#pragma once

namespace k2rt_ops {
constexpr unsigned hidden = 2048;
constexpr unsigned intermediate = 6144;
constexpr unsigned query_heads = 16;
constexpr unsigned kv_heads = 2;
constexpr unsigned head_dim = 128;
constexpr unsigned coefficients = 128;
constexpr unsigned max_tokens = 28;
constexpr unsigned max_context = 131072;
constexpr unsigned worker_count = 16;
constexpr unsigned line_floats = 16;
constexpr float rms_epsilon = 1.0e-6f;
constexpr float attention_scale = 0.08838834764831843f;
}
