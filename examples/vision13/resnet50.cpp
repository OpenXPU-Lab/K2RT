// SPDX-License-Identifier: Apache-2.0
#include <xpu/xdnn.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "k2rt_native_arena.h"

namespace {
namespace xdnn = baidu::xpu::api;
using Clock = std::chrono::steady_clock;
constexpr uint64_t kArenaBytes = 128ull << 20;
constexpr size_t kInput = 3 * 224 * 224, kOutput = 1000, kWork = 256 * 56 * 56;
constexpr std::array<int, 4> kBlocks{3, 4, 6, 3};
thread_local std::string last_error;

void check(int rc, const char *what) {
    if (rc) throw std::runtime_error(std::string(what) + " status=" + std::to_string(rc));
}

uint64_t duration(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
}

struct Shape {
    int channels, side;
    size_t size() const { return size_t(channels) * side * side; }
};

struct Conv {
    float *weight, *bias;
    int channels, kernel, stride;
};

struct Block {
    Conv first, spatial, last, shortcut;
};

class Session {
public:
    Session(int requested, bool fuse) : pd(requested), fuse_residual(fuse) { allocations.reserve(120); }

    void open(const char *path) {
        if (pd < 0 || pd > 1) throw std::runtime_error("invalid physical domain");
        int count = 0;
        uint64_t pci = 0, model = 0;
        check(xpu_device_count(&count), "device count");
        if (count != 2) throw std::runtime_error("expected two physical domains");
        check(xpu_device_get_attr(&pci, XPUATTR_PCI_ADDRESS, pd), "PCI");
        check(xpu_device_get_attr(&model, XPUATTR_MODEL, pd), "model");
        if (pci != 0x100 || model != 0) throw std::runtime_error("unexpected device identity");
        check(xpu_set_device(pd), "set device");
        attest();

        std::ifstream stream(path, std::ios::binary);
        std::array<char, 8> magic{};
        if (!stream.read(magic.data(), magic.size()) || std::string(magic.data(), magic.size()) != "K2RRES50") {
            throw std::runtime_error("invalid ResNet-50 weight header");
        }
        k2rt_request request{1, 0, 0, 0, sizeof api};
        uint32_t written = 0;
        check(k2rt_native_arena_get_api(&request, &api, &written), "arena ABI");
        if (written != sizeof api) throw std::runtime_error("wrong native arena ABI");
        check(k2rt_native_arena_open_kl1(kArenaBytes, &arena), "arena open");
        context.reset(xdnn::create_context());
        if (!context) throw std::runtime_error("XDNN context creation failed");
        check(context->set_ncluster(1), "cluster count");
        check(context->set_nsdnn(4), "SDNN count");
        context->set_stream(nullptr);

        for (auto &buffer : work) buffer = take(kWork);
        input = take(kInput);
        output = take(kOutput);
        stem = conv_weights(stream, 3, 64, 7, 2);
        int inc = 64, width = 64;
        for (int count : kBlocks) {
            for (int index = 0; index < count; ++index) {
                const int stride = index == 0 && width > 64 ? 2 : 1;
                Block block{};
                block.first = conv_weights(stream, inc, width, 1, 1);
                block.spatial = conv_weights(stream, width, width, 3, stride);
                block.last = conv_weights(stream, width, width * 4, 1, 1);
                if (index == 0) block.shortcut = conv_weights(stream, inc, width * 4, 1, stride);
                blocks.push_back(block);
                inc = width * 4;
            }
            width *= 2;
        }
        fc_weight = read_weight(stream, 2048 * kOutput);
        fc_bias = read_weight(stream, kOutput);
        if (stream.peek() != std::char_traits<char>::eof()) throw std::runtime_error("trailing weights");
        check(xpu_wait(), "weight completion");
    }

    void run(const float *in, float *out, uint64_t *stages) {
        if (poisoned) throw std::runtime_error("invalid session after failed request");
        poisoned = true;
        attest();
        const auto start = Clock::now();
        check(xpu_memcpy(input, in, kInput * sizeof(float), XPU_HOST_TO_DEVICE), "image upload");
        check(xpu_wait(), "image upload completion");
        const auto uploaded = Clock::now();
        auto shape = conv(input, work[2], {3, 224}, stem, relu);
        check((xdnn::max_pool2d<float, int>(context.get(), work[2], work[0], nullptr, 1, 64, 112, 112,
              {3, 3}, {2, 2}, {1, 1, 1, 1}, true)), "max pool");
        shape.side = 56;
        size_t slot = 0;
        for (const auto &block : blocks) {
            auto *x = work[slot];
            auto *y = work[1 - slot];
            const auto hidden = conv(x, work[2], shape, block.first, relu);
            const auto spatial = conv(work[2], work[3], hidden, block.spatial, relu);
            Shape projected{};
            if (!fuse_residual) projected = conv(work[3], y, spatial, block.last, linear);
            if (block.shortcut.weight) {
                conv(x, work[4], shape, block.shortcut, linear);
                x = work[4];
            }
            if (fuse_residual) {
                projected = conv(work[3], y, spatial, block.last, relu, x);
            } else {
                check(xdnn::add<float>(context.get(), y, x, work[2], projected.size()), "residual add");
                check(xdnn::relu<float>(context.get(), work[2], y, projected.size()), "residual relu");
            }
            shape = projected;
            slot = 1 - slot;
        }
        check(xdnn::adaptive_avg_pool2d<float>(context.get(), work[slot], work[2], 1, shape.channels,
                                               shape.side, shape.side, 1, 1, true), "average pool");
        check((xdnn::fc_fusion<float, float, float, int16_t>(context.get(), work[2], fc_weight, output,
              1, kOutput, 2048, false, true, nullptr, nullptr, nullptr, 2048, 2048, kOutput,
              1.f, 0.f, fc_bias, linear)), "classifier");
        check(xpu_wait(), "graph completion");
        const auto computed = Clock::now();
        check(xpu_memcpy(out, output, kOutput * sizeof(float), XPU_DEVICE_TO_HOST), "logit readback");
        check(xpu_wait(), "readback completion");
        const auto completed = Clock::now();
        stages[0] = duration(start, uploaded);
        stages[1] = duration(uploaded, computed);
        stages[2] = duration(computed, completed);
        poisoned = false;
    }

    void close() {
        if (!arena) return;
        attest();
        check(xpu_wait(), "retirement completion");
        context.reset();
        for (auto &region : allocations) check(api.retire(arena, &region), "arena retire");
        allocations.clear();
        check(api.fence(arena), "arena fence");
        k2rt_native_stats_v1 stats{};
        check(api.stats(arena, &stats), "arena stats");
        if (stats.live || stats.retired || stats.failed || stats.physical_allocs != 1) {
            throw std::runtime_error("arena final state");
        }
        check(api.close(&arena), "arena close");
    }

private:
    void attest() const {
        int current = -1;
        check(xpu_current_device(&current), "current device");
        if (current != pd) throw std::runtime_error("physical domain changed");
    }

    float *take(size_t count) {
        k2rt_native_range_v1 range{};
        check(api.take(arena, count * sizeof(float), 256, &range), "arena take");
        allocations.push_back(range);
        return reinterpret_cast<float *>(range.address);
    }

    float *read_weight(std::istream &stream, size_t count) {
        std::vector<float> buffer(count);
        const size_t bytes = count * sizeof(float);
        if (!stream.read(reinterpret_cast<char *>(buffer.data()), bytes)) {
            throw std::runtime_error("truncated ResNet-50 weights");
        }
        auto *ptr = take(count);
        check(xpu_memcpy(ptr, buffer.data(), bytes, XPU_HOST_TO_DEVICE), "weight upload");
        return ptr;
    }

    Conv conv_weights(std::istream &stream, int inc, int out, int kernel, int stride) {
        return {read_weight(stream, size_t(inc) * out * kernel * kernel), read_weight(stream, out),
                out, kernel, stride};
    }

    Shape conv(const float *x, float *y, Shape shape, const Conv &w, const xdnn::Activation_t &act,
               const float *skip = nullptr) {
        const int pad = w.kernel / 2;
        const Shape next{w.channels, (shape.side + 2 * pad - w.kernel) / w.stride + 1};
        if (next.size() > kWork) throw std::runtime_error("convolution workspace exceeded");
        check((xdnn::conv2d_fusion<float, float, float, int16_t>(context.get(), x, w.weight, y, 1,
              shape.channels, shape.side, shape.side, w.channels, {w.kernel, w.kernel},
              {w.stride, w.stride}, {pad, pad, pad, pad}, {1, 1}, 1, nullptr, nullptr,
              nullptr, true, w.bias, skip, act)), skip ? "residual convolution" : "convolution");
        return next;
    }

    const int pd;
    const bool fuse_residual;
    bool poisoned = false;
    k2rt_native_arena *arena = nullptr;
    k2rt_native_arena_api_v1 api{};
    std::vector<k2rt_native_range_v1> allocations;
    std::unique_ptr<xdnn::Context, decltype(&xdnn::destroy_context)> context{nullptr, xdnn::destroy_context};
    const xdnn::Activation_t linear{xdnn::Activation_t::LINEAR}, relu{xdnn::Activation_t::RELU};
    std::array<float *, 5> work{};
    float *input = nullptr, *output = nullptr, *fc_weight = nullptr, *fc_bias = nullptr;
    Conv stem{};
    std::vector<Block> blocks;
};
}  // namespace

extern "C" const char *vision_error() { return last_error.c_str(); }

extern "C" void *vision_open(int pd, const char *weights, int fuse_residual) {
    try {
        auto session = std::make_unique<Session>(pd, fuse_residual != 0);
        try {
            session->open(weights);
        } catch (...) {
            try {
                session->close();
            } catch (...) {
                // Keep the SDK context and unfinished leases alive if completion is uncertain.
                session.release();
                throw;
            }
            throw;
        }
        return session.release();
    } catch (const std::exception &error) {
        last_error = error.what();
        return nullptr;
    }
}

extern "C" int vision_run(void *handle, const float *input, float *output, uint64_t *stages) {
    try {
        static_cast<Session *>(handle)->run(input, output, stages);
        return 0;
    } catch (const std::exception &error) {
        last_error = error.what();
        return -1;
    }
}

extern "C" int vision_close(void *handle) {
    try {
        auto *session = static_cast<Session *>(handle);
        session->close();
        delete session;
        return 0;
    } catch (const std::exception &error) {
        last_error = error.what();
        return -1;
    }
}
