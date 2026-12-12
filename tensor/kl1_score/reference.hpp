#pragma once

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace score_reference {
enum class Op { qk, pv };

struct Geometry {
    unsigned tokens, past, heads, kv_heads, dim;
    unsigned columns() const { return tokens + past; }
    unsigned stride() const { return (columns() + 15) / 16 * 16; }
    size_t q_size() const { return size_t(tokens) * heads * dim; }
    size_t k_size() const { return size_t(columns()) * kv_heads * dim; }
    size_t p_size() const { return size_t(heads) * tokens * stride(); }
    bool production_layout() const { return tokens <= 28 && heads == 16 && kv_heads == 2 && dim == 128; }
    float scale() const { return static_cast<float>(1. / std::sqrt(double(dim))); }
    unsigned scale_bits() const {
        const float value = scale();
        unsigned bits;
        std::memcpy(&bits, &value, sizeof(bits));
        return bits;
    }
};

inline uint32_t mix(uint32_t value) {
    value ^= value >> 16;
    value *= 0x7feb352du;
    value ^= value >> 15;
    value *= 0x846ca68bu;
    return value ^ (value >> 16);
}

struct Floats {
    std::unique_ptr<float, decltype(&std::free)> data;
    const size_t count;

    explicit Floats(size_t elements)
        : data(static_cast<float *>(std::aligned_alloc(64, elements * sizeof(float))), std::free), count(elements) {
        if (!data || !elements || elements % 16) throw std::bad_alloc();
    }
    float *get() const { return data.get(); }
    size_t bytes() const { return count * sizeof(float); }
    float &operator[](size_t i) const { return get()[i]; }
};

inline void generate(const Floats &view, uint32_t salt) {
    for (size_t i = 0; i < view.count; ++i) {
        const uint32_t h = mix(uint32_t(i) + salt);
        const auto q = static_cast<int>(h % 4037) - 2018;
        const auto d = static_cast<int>((h >> 11) % 4153) + 151;
        view[i] = float(q) / float(d);
    }
}

struct Fixture {
    const Geometry g;
    Floats lhs, rhs, expected;

    Fixture(Op op, Geometry shape)
        : g(shape), lhs(op == Op::qk ? g.q_size() : g.p_size()), rhs(g.k_size()),
          expected(op == Op::qk ? g.p_size() : g.q_size()) {
        generate(lhs, 0xb93dfd81u);
        generate(rhs, 0xcd7446edu);
        if (op == Op::qk) make_qk();
        else make_pv();
    }

    void make_qk() {
        for (unsigned head = 0; head < g.heads; ++head) {
            const unsigned kv_head = head / (g.heads / g.kv_heads);
            for (unsigned row = 0; row < g.tokens; ++row) {
                const float *q = lhs.get() + (row * g.heads + head) * g.dim;
                for (unsigned col = 0; col < g.stride(); ++col) {
                    float a = 0, b = 0, c = 0, d = 0;
                    if (col < g.columns()) {
                        const float *k = rhs.get() + (col * g.kv_heads + kv_head) * g.dim;
                        for (unsigned i = 0; i < g.dim; i += 4) {
                            a += q[i] * k[i];
                            b += q[i + 1] * k[i + 1];
                            c += q[i + 2] * k[i + 2];
                            d += q[i + 3] * k[i + 3];
                        }
                    }
                    expected[(head * g.tokens + row) * g.stride() + col] = ((a + b) + (c + d)) * g.scale();
                }
            }
        }
    }

    void make_pv() {
        for (unsigned head = 0; head < g.heads; ++head) {
            const unsigned kv_head = head / (g.heads / g.kv_heads);
            for (unsigned row = 0; row < g.tokens; ++row) {
                const unsigned live = g.past + row + 1;
                const float *p = lhs.get() + (head * g.tokens + row) * g.stride();
                for (unsigned channel = 0; channel < g.dim; ++channel) {
                    float total = 0.f;
                    for (unsigned start = 0; start < live; start += 16) {
                        float part = 0.f;
                        for (unsigned col = start; col < live && col < start + 16; ++col)
                            part += p[col] * rhs[(col * g.kv_heads + kv_head) * g.dim + channel];
                        total += part;
                    }
                    expected[(row * g.heads + head) * g.dim + channel] = total;
                }
            }
        }
    }
};
}
