#pragma once
// One application-visible matrix per request. All data partitioning is in the
// runtime. Raw caller intervals include any copies performed by the card API.
#include "k2rt_card.h"
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <time.h>
#include <vector>

namespace logical_fixture {
using I8 = std::vector<int8_t>;
using F32 = std::vector<float>;
void require(bool ok, const std::string &why) {
    if (!ok) throw std::runtime_error(why);
}
void check(int rc, const char *op) {
    if (rc) throw std::runtime_error(std::string(op) + " returned " + std::to_string(rc));
}
uint64_t now() {
    timespec t{};
    require(clock_gettime(CLOCK_MONOTONIC, &t) == 0, "clock");
    return uint64_t(t.tv_sec) * 1000000000 + t.tv_nsec;
}
unsigned number(const char *s) {
    unsigned v = 0;
    auto end = s + std::strlen(s);
    auto r = std::from_chars(s, end, v);
    require(r.ec == std::errc{} && r.ptr == end, "unsigned argument required");
    return v;
}
int element(bool weight, unsigned i, unsigned t, unsigned k, unsigned seed) {
    if (t < k-4) {
        if (weight) return int(((i%31+7)*(11+t%64)+t%17)%23)-11;
        return int(((i%29+3)*(5+t%64)+t%13+seed*7)%25)-12;
    }
    const int tail[2][4] = {
        {int(i%61)-30, int((i/61)%61)-30, 1, -2},
        {1, -3, int(i%67)-33, int((i/67)%67)-33}
    };
    return tail[weight][t-(k-4)];
}
I8 operand(bool weight, unsigned rows, unsigned k, unsigned seed) {
    I8 result(size_t(rows)*k);
    for (unsigned i=0; i<rows; ++i)
        for (unsigned t=0; t<k; ++t)
            result[size_t(i)*k+t] = int8_t(element(weight,i,t,k,seed));
    return result;
}
void verify(const float *y, unsigned m, unsigned n, unsigned k, unsigned seed) {
    int basis[29][31]{};
    for (unsigned i=0; i<29; ++i)
        for (unsigned j=0; j<31; ++j)
            for (unsigned t=0; t<k-4; ++t)
                basis[i][j] += element(false,i,t,k,seed)*element(true,j,t,k,0);
    for (unsigned i=0; i<m; ++i)
        for (unsigned j=0; j<n; ++j) {
            int ref = basis[i%29][j%31] + int(i%61)-30 - 3*(int((i/61)%61)-30)
                      + int(j%67)-33 - 2*(int((j/67)%67)-33);
            if(y[size_t(i)*n+j]!=float(ref)) throw std::runtime_error("full matrix differs");
        }
}
}
