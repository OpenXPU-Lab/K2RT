// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "k2rt_dense_q4.h"
#include <algorithm>
#include <chrono>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <link.h>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
void require(bool ok, const char * message) { if (!ok) throw std::runtime_error(message); }
void check(int status, const char * action) {
    if (status) throw std::runtime_error(std::string(action) + " returned " + std::to_string(status));
}

uint32_t number(const char * s, uint32_t lo, uint32_t hi) {
    uint32_t value = 0;
    const auto end = s + std::strlen(s);
    const auto result = std::from_chars(s, end, value);
    require(result.ec == std::errc{} && result.ptr == end && value >= lo && value <= hi, "invalid integer");
    return value;
}

uint64_t pci(const std::string & bdf) {
    require(bdf.size() == 12 && bdf[4] == ':' && bdf[7] == ':' && bdf[10] == '.', "canonical PCI BDF required");
    const auto field = [&](size_t start, size_t n, unsigned max) {
        unsigned value = 0;
        const char * first = bdf.data() + start, * last = first + n;
        for (const char * p = first; p != last; ++p)
            require((*p >= '0' && *p <= '9') || (*p >= 'a' && *p <= 'f'), "lowercase hexadecimal BDF required");
        const auto parsed = std::from_chars(first, last, value, 16);
        require(parsed.ptr == last && parsed.ec == std::errc{} && value <= max, "PCI BDF field range");
        return uint64_t(value);
    };
    return (field(0,4,0xffff) << 16) | (field(5,2,255) << 8) | (field(8,2,31) << 3) | field(11,1,7);
}
int find_dso(dl_phdr_info * info, size_t, void * data) {
    if (!info->dlpi_name || !*info->dlpi_name) return 0;
    char * found = realpath(info->dlpi_name, nullptr);
    const bool same = found && std::strcmp(found, static_cast<const char *>(data)) == 0;
    std::free(found);
    return same;
}

void expect_dso(const char * env) {
    const char * path = std::getenv(env);
    require(path && *path == '/' && dl_iterate_phdr(find_dso, const_cast<char *>(path)) == 1, env);
}

void expect_runtime_dsos() {
    for (const char * env : {"DENSE54_LIBRARY_REALPATH", "DENSE54_XRE_REALPATH", "DENSE54_XDNN_REALPATH",
                             "DENSE55_K2RT_REALPATH", "DENSE55_NATIVE_REALPATH"}) expect_dso(env);
}
} // namespace
