#pragma once

namespace k2rt_crt_device {
constexpr unsigned max_factors = 5;
constexpr int invalid = (-2147483647 - 1);

struct Factor {
    unsigned modulus, prefix, inverse, reciprocal, dot_bound;
};

struct Plan {
    unsigned count, product, dot_bound, k;
    Factor factors[max_factors];
    unsigned reserved[3];
};

static_assert(sizeof(unsigned) == 4 && sizeof(float) == 4, "32-bit CRT values");
static_assert(sizeof(Plan) == 128, "CRT device plan span");
}
