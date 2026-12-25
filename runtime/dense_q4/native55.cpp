// SPDX-License-Identifier: Apache-2.0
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

template<class T> std::vector<T> read_exact(const char * path, uint64_t bytes) {
    require(bytes % sizeof(T) == 0, "file element shape");
    std::ifstream file(path, std::ios::ate | std::ios::binary);
    require(bool(file) && file.tellg() == std::streamoff(bytes), "wrong input file size");
    std::vector<T> result(bytes / sizeof(T));
    file.seekg(0);
    require(bool(file.read(reinterpret_cast<char *>(result.data()), bytes)), "input file read");
    return result;
}

template<class F> uint64_t ns(F f) {
    const auto start = Clock::now();
    f();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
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

void print_plan(const k2rt_dense_plan_v1 & p) {
    std::cout << "{\"raw_q4_bytes\":" << p.raw_q4_bytes << ",\"packed_weight_bytes\":" << p.packed_weight_bytes
        << ",\"input_bytes\":" << p.input_bytes << ",\"output_bytes\":" << p.output_bytes
        << ",\"min_arena_bytes\":" << p.min_arena_bytes << '}';
}

void phase(const char * value) { require(setenv("K200_PROFILE_PHASE", value, 1) == 0, "setting phase"); }

struct Session {
    k2rt_dense_q4_api_v1 api{};
    k2rt_dense_q4 * ctx = nullptr;
    k2rt_dense_weight * w = nullptr;
    bool attempted_close = false;
    Session() {
        const k2rt_request rq{1,0,0,0,sizeof api};
        uint32_t n = 0;
        check(k2rt_dense_q4_get_api(&rq, &api, &n), "get dense API");
        require(n == sizeof api, "dense API size");
    }
    ~Session() {
        if (ctx && !attempted_close) {
            const int result = api.close(&ctx);
            if (result) std::fprintf(stderr, "native55 cleanup status=%d retained=%d\n", result, ctx != nullptr);
        }
    }
    void close() {
        attempted_close = true;
        check(api.close(&ctx), "close");
        require(!ctx, "close retained context");
    }
};

void save(const char * path, const std::vector<float> & y) {
    const int fd = ::open(path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    require(fd >= 0, "output already exists or cannot be created");
    const unsigned char * p = reinterpret_cast<const unsigned char *>(y.data());
    size_t remaining = y.size()*sizeof(float);
    while (remaining) {
        const auto n = write(fd, p, std::min(remaining, size_t(1) << 20));
        if (n <= 0) { ::close(fd); throw std::runtime_error("output write failed"); }
        remaining -= size_t(n); p += n;
    }
    require(::close(fd) == 0, "output close failed");
}
} // namespace

int main(int argc, char ** argv) try {
    Session s;
    const bool abi12 = argc == 2 && !std::strcmp(argv[1], "--abi12");
    const bool root_plan = argc == 3 && !std::strcmp(argv[1], "--root-plan");
    if (abi12 || root_plan) {
        k2rt_dense_q4_api_v12 next{};
        const k2rt_request request{1,2,2,0,sizeof next};
        uint32_t written = 0;
        check(k2rt_dense_q4_get_api(&request,&next,&written), "get dense API 1.2");
        require(written == sizeof next && next.base.base.major == 1 && next.base.base.minor == 2 &&
                next.base.base.bytes == written && next.root_stats, "dense API 1.2 size");
        if (abi12) {
            std::cout << "{\"major\":1,\"minor\":2,\"bytes\":" << written << "}\n";
        } else {
            const uint64_t logical = number(argv[2],1,1U << 30);
            uint64_t reserved = 0;
            check(next.root_plan(logical,&reserved), "root plan");
            std::cout << "{\"logical_bytes\":" << logical << ",\"reserved_bytes\":" << reserved << "}\n";
        }
        return 0;
    }
    const bool abi11 = argc == 2 && !std::strcmp(argv[1], "--abi11");
    const bool device_plan = argc == 6 && !std::strcmp(argv[1], "--device-plan");
    if (abi11 || device_plan) {
        k2rt_dense_q4_api_v11 next{};
        const k2rt_request request{1,1,1,0,sizeof next};
        uint32_t written = 0;
        check(k2rt_dense_q4_get_api(&request,&next,&written), "get dense API 1.1");
        require(written == sizeof next && next.base.major == 1 && next.base.minor == 1 &&
                next.base.bytes == written && next.borrow_workspace, "dense API 1.1 size");
        if (abi11) {
            std::cout << "{\"major\":1,\"minor\":1,\"bytes\":" << written << "}\n";
            return 0;
        }
        expect_runtime_dsos();
        const k2rt_dense_shape_v1 shape{number(argv[2],32,16384), number(argv[3],1,32000), argv[5]};
        k2rt_dense_device_plan_v1 p{};
        check(next.plan_device(&shape, number(argv[4],1,4096), &p), "device plan");
        std::cout << "{\"host_plan\":"; print_plan(p.host_plan);
        std::cout << ",\"weight_arena_bytes\":" << p.weight_arena_bytes << "}\n";
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--abi")) {
        std::cout << "{\"major\":" << s.api.major << ",\"minor\":" << s.api.minor << ",\"bytes\":" << s.api.bytes << "}\n";
        return 0;
    }
    if (argc == 6 && !std::strcmp(argv[1], "--plan")) {
        expect_runtime_dsos();
        const k2rt_dense_shape_v1 shape{number(argv[2],32,16384), number(argv[3],1,32000), argv[5]};
        k2rt_dense_plan_v1 p{};
        check(s.api.plan(&shape, number(argv[4],1,4096), &p), "plan");
        print_plan(p); std::cout << '\n';
        return 0;
    }
    require(argc == 13, "usage: native55 PD BDF MODEL K N M TRIALS TENSOR WEIGHT.q4 INPUT.f32 NEW_Y.f32 timing|diagnostic");
    const uint32_t pd = number(argv[1], 0, 0), model = number(argv[3], 0, 0);
    const uint64_t bdf = pci(argv[2]);
    const k2rt_dense_shape_v1 shape{number(argv[4],32,16384), number(argv[5],1,32000), argv[8]};
    const uint32_t m = number(argv[6],1,4096), trials = number(argv[7],1,31);
    const std::string mode = argv[12];
    require(mode == "timing" || mode == "diagnostic", "invalid timing mode");
    expect_runtime_dsos();
    const auto emit = reinterpret_cast<void (*)()>(dlsym(RTLD_DEFAULT,"k200_profile_emit"));
    const auto memory = reinterpret_cast<void (*)()>(dlsym(RTLD_DEFAULT,"k200_profile_memory"));
    if (mode == "diagnostic") {
        const char * evo_trace = std::getenv("KUNLUN_HPC55_TRACE");
        if (emit || memory) {
            expect_dso("DENSE54_AUDIT_REALPATH");
            require(emit && memory, "incomplete observer");
        } else {
            require(evo_trace && !std::strcmp(evo_trace,"1"), "diagnostic requires EVO tracing or the dense54 observer");
            const char * preload = std::getenv("LD_PRELOAD");
            require(!preload || !*preload, "EVO trace requires an unpreloaded process");
        }
    } else {
        require(!emit && !memory, "observer present in timing arm");
        for (const char * env : {"LD_PRELOAD", "COMMON_Q4", "GGML_KUNLUN_DIAGNOSTICS", "KUNLUN_PP_STEP_PROFILE", "KUNLUN_HPC55_TRACE"}) {
            const char * v = std::getenv(env);
            require(!v || !*v || !std::strcmp(v,"0"), "profile setting present in timing arm");
        }
    }
    k2rt_dense_plan_v1 p{};
    check(s.api.plan(&shape, m, &p), "plan");
    const auto weights = read_exact<unsigned char>(argv[9], p.raw_q4_bytes);
    for (size_t i = 0; i < weights.size(); i += 18) require((weights[i + 1] & 0x7c) != 0x7c, "nonfinite Q4 scale");
    const auto input = read_exact<float>(argv[10], p.input_bytes);
    for (float value : input) require(std::isfinite(value), "nonfinite input");
    require(access(argv[11], F_OK) != 0, "output already exists");
    std::vector<float> expected(p.output_bytes/4), result(p.output_bytes/4);
    const k2rt_dense_config_v1 cfg{pd,K2RT_DENSE_Q4_GUARDS,bdf,model,p.min_arena_bytes,p.input_bytes,p.output_bytes};
    phase("setup");
    const auto setup = ns([&]{ check(s.api.open(&cfg,&s.ctx),"open"); });
    phase("weight");
    const auto load = ns([&]{ check(s.api.load(s.ctx,&shape,weights.data(),weights.size(),&s.w),"load"); });
    if (memory) memory();
    const auto stage = [&]{ check(s.api.stage(s.ctx,s.w,m,input.data(),p.input_bytes),"stage"); };
    const auto graph = [&]{ check(s.api.run(s.ctx),"run"); };
    const auto read = [&](auto & y){ check(s.api.read(s.ctx,y.data(),p.output_bytes),"read"); };
    phase("input"); const auto stage_ns = ns(stage);
    phase("cold"); const auto cold = ns(graph);
    phase("readback"); const auto rd = ns([&]{ read(expected); });
    phase("first_hot"); const auto first = ns(graph);
    std::vector<uint64_t> hot;
    phase("hot"); for (uint32_t i=0;i<trials;++i) hot.push_back(ns(graph));
    phase("readback"); read(result);
    require(std::memcmp(expected.data(),result.data(),p.output_bytes)==0,"hot output changed");
    phase("transfer_graph"); const auto transfer = ns([&]{ stage(); graph(); read(result); });
    require(std::memcmp(expected.data(),result.data(),p.output_bytes)==0,"transfer output changed");
    k2rt_dense_stats_v1 stats{};
    check(s.api.stats(s.ctx,&stats),"stats");
    require(stats.arena_backings == 1 && stats.weights == 1 && stats.weight_uploads == 1 &&
        stats.submissions == trials+3 && stats.readbacks == 3 && stats.inputs == 2 && !stats.failed,
        "inconsistent native ledger");
    phase("cleanup"); const auto close = ns([&]{ s.close(); });
    if (emit) emit();
    save(argv[11],result);

    std::cout << "{\"pd\":" << pd << ",\"k\":" << shape.k << ",\"n\":" << shape.n << ",\"m\":" << m
      << ",\"guard_checked\":true,\"plan\":{\"raw_q4_bytes\":" << p.raw_q4_bytes << ",\"packed_weight_bytes\":" << p.packed_weight_bytes
      << ",\"input_bytes\":" << p.input_bytes << ",\"output_bytes\":" << p.output_bytes << ",\"min_arena_bytes\":" << p.min_arena_bytes
      << "},\"stats\":{\"submissions\":" << stats.submissions << ",\"inputs\":" << stats.inputs << ",\"readbacks\":" << stats.readbacks
      << ",\"weight_uploads\":" << stats.weight_uploads << ",\"arena_bytes\":" << stats.arena_bytes << ",\"arena_live\":" << stats.arena_live
      << ",\"arena_peak\":" << stats.arena_peak << ",\"arena_backings\":" << stats.arena_backings << ",\"arena_fences\":" << stats.arena_fences
      << ",\"workspace_hbm\":" << stats.workspace_hbm << ",\"workspace_l3\":" << stats.workspace_l3
      << ",\"weight_primary_bytes\":" << stats.weight_primary_bytes << ",\"weight_internal_representation_count\":"
      << stats.weight_internal_representation_count << ",\"weights\":" << stats.weights << ",\"staged_rows\":" << stats.staged_rows
      << ",\"failed\":" << stats.failed << ",\"last_sdk\":" << stats.last_sdk << ",\"paths\":[";
    for (size_t i=0;i<8;++i) std::cout << (i ? "," : "") << stats.paths[i];
    std::cout << "]},\"setup_ns\":" << setup << ",\"load_ns\":" << load << ",\"stage_ns\":" << stage_ns
      << ",\"cold_ns\":" << cold << ",\"first_hot_ns\":" << first << ",\"hot_ns\":[";
    for (size_t i=0;i<hot.size();++i) std::cout << (i ? "," : "") << hot[i];
    std::cout << "],\"read_ns\":" << rd << ",\"transfer_graph_ns\":" << transfer << ",\"close_ns\":" << close << "}\n";
    require(bool(std::cout),"write JSON");
    return 0;
} catch (const std::exception & e) {
    std::cerr << "native55 rejected: " << e.what() << '\n';
    return 1;
}
