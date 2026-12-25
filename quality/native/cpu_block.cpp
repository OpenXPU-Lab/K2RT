// SPDX-License-Identifier: Apache-2.0
// Adapted from examples/main62/host/ref62.cpp for single-block Wiki controls.
#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <unistd.h>

namespace {
constexpr int context_size = 512, threads = 4;
constexpr size_t log_limit = 4U << 20;
std::atomic<size_t> logged{0};

void require(bool yes, const char *message) {
    if (!yes) throw std::runtime_error(message);
}

void capped_log(ggml_log_level, const char *message, void *) {
    const size_t bytes = std::strlen(message);
    const size_t start = logged.fetch_add(bytes, std::memory_order_relaxed);
    if (start >= log_limit) return;
    const size_t count = std::min(bytes, log_limit - start);
    std::fwrite(message, 1, count, stderr);
    if (count < bytes) std::fputs("\nblock75: diagnostic log capped\n", stderr);
}

bool is_sha(std::string_view value) {
    return value.size() == 64 && std::all_of(value.begin(), value.end(), [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    });
}

struct Backend {
    Backend() { llama_backend_init(); }
    ~Backend() { llama_backend_free(); }
};

struct Output {
    const std::filesystem::path final, pending;
    std::unique_ptr<FILE, decltype(&std::fclose)> file{nullptr, std::fclose};
    Output(const char *arg) : final(arg), pending(final.string() + ".part") {
        require(!std::filesystem::exists(final), "output must be new");
        file.reset(std::fopen(pending.c_str(), "wbx"));
        require(bool(file), "cannot create exclusive output scratch");
    }
    ~Output() {
        file.reset();
        std::error_code status;
        std::filesystem::remove(pending, status);
    }
    void close_ready() {
        require(std::fflush(file.get()) == 0 && ::fsync(::fileno(file.get())) == 0, "output sync failed");
        require(std::fclose(file.release()) == 0, "output close failed");
    }
    void publish() const {
        require(::link(pending.c_str(), final.c_str()) == 0, "output publication failed");
    }
};
} // namespace

int main(int argc, char **argv) {
    try {
        require(argc == 9, "block75 MODEL IDS.i32 OUT.f32 OUT.jsonl MASK|ALL|SPLIT|CAP64 repack|raw MODEL_SHA IDS_SHA");
        const std::string mode(argv[5]), layout(argv[6]);
        require(mode=="MASK" || mode=="ALL" || mode=="SPLIT" || mode=="CAP64", "unknown mode");
        require(layout=="raw" || layout=="repack", "unknown layout");
        const bool raw = layout=="raw";
        const uint32_t batch_size = mode=="CAP64" ? 64 : 512;
        const int width = mode=="CAP64" || mode=="SPLIT" ? 64 : 512;
        const int first = mode=="MASK" ? 256 : 0;
        require(is_sha(argv[7]) && is_sha(argv[8]), "digest syntax");
        const uint32_t endian = 1;
        require(*reinterpret_cast<const uint8_t *>(&endian) == 1 &&
                sizeof(float)==4 && std::numeric_limits<float>::is_iec559 && sizeof(llama_token)==4,
                "requires little-endian binary32 and int32 tokens");
        std::vector<llama_token> ids(context_size);
        std::ifstream input(argv[2], std::ios::binary);
        require(input.read(reinterpret_cast<char *>(ids.data()), 2048) &&
                input.get() == EOF && !input.bad(), "expected exactly 512 IDs");
        llama_log_set(capped_log, nullptr);
        Backend backend;
        require(ggml_backend_dev_count() == 1 &&
                ggml_backend_dev_type(ggml_backend_dev_get(0)) == GGML_BACKEND_DEVICE_TYPE_CPU,
                "requires the CPU-only registry");
        ggml_backend_dev_t devices[]{nullptr, nullptr};
        auto mp = llama_model_default_params();
        require(mp.use_extra_bufts, "default extra buffer setting changed");
        if (raw) mp.use_extra_bufts = false;
        mp.devices = devices;
        mp.n_gpu_layers = 0;
        mp.split_mode = LLAMA_SPLIT_MODE_NONE;
        mp.main_gpu = 0;
        std::unique_ptr<llama_model, decltype(&llama_model_free)>
            model(llama_model_load_from_file(argv[1], mp), llama_model_free);
        require(bool(model) && llama_model_n_ctx_train(model.get()) >= context_size, "model/context mismatch");
        const auto *voc = llama_model_get_vocab(model.get());
        require(voc && !llama_model_has_encoder(model.get()), "expected decoder");
        const int vocab = llama_vocab_n_tokens(voc);
        require((vocab==130560 || vocab==32000) &&
                (!llama_vocab_get_add_bos(voc) || ids.front()==llama_vocab_bos(voc)) &&
                std::all_of(ids.begin(), ids.end(), [vocab](int id) { return 0<=id && id<vocab; }),
                "vocab, BOS or token");
        auto cp = llama_context_default_params();
        cp.n_ctx = context_size;
        cp.n_batch = cp.n_ubatch = batch_size;
        cp.n_threads = cp.n_threads_batch = threads;
        cp.n_seq_max = 1;
        cp.kv_unified = false;
        cp.offload_kqv = false;
        cp.type_k = cp.type_v = GGML_TYPE_F16;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        require(!cp.embeddings && cp.samplers == nullptr && cp.n_samplers == 0 && cp.cb_eval == nullptr,
                "decoder default embeddings, sampler or graph callback changed");
        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free);
        require(bool(ctx) && llama_n_ctx(ctx.get()) == context_size && llama_n_ctx_seq(ctx.get()) == context_size &&
                llama_n_batch(ctx.get()) == batch_size && llama_n_ubatch(ctx.get()) == batch_size &&
                llama_n_seq_max(ctx.get()) == 1, "context changed requested geometry");
        auto memory = llama_get_memory(ctx.get());
        std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)>
            batch(llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
        require(memory && bool(batch), "missing KV or batch");
        require(std::filesystem::weakly_canonical(argv[3]) != std::filesystem::weakly_canonical(argv[4]),
                "logit and ledger outputs must differ");
        Output out(argv[3]);
        Output ledger(argv[4]);
        require(std::fprintf(ledger.file.get(),
                "{\"op\":\"manifest\",\"schema\":\"block75.v1\",\"model\":\"%s\",\"input\":\"%s\","
                "\"mode\":\"%s\",\"layout\":\"%s\",\"vocab\":%d,\"ctx\":512,\"batch\":%u,"
                "\"ubatch\":%u,\"threads\":4,\"kv\":\"f16\",\"fa\":true}\n",
                argv[7], argv[8], argv[5], argv[6], vocab, batch_size, batch_size)>0,"manifest");
        int rows = 0;
        const auto state = [&](int next) {
            require(llama_memory_seq_pos_min(memory, 0) == (next ? 0 : -1) &&
                    llama_memory_seq_pos_max(memory, 0) == next - 1, "unexpected actual KV span");
        };
        for (int from=0; from<context_size; from+=width) {
            state(from);
            llama_batch_ext_clear(batch.get());
            const int skip = std::max(0,first-from);
            for (int i=0; i<width; ++i) {
                const llama_pos pos=from+i;
                const auto index=llama_batch_ext_add_token(batch.get(),0,ids.at(pos));
                require(index==i && llama_batch_ext_set_pos(batch.get(),index,&pos) &&
                        llama_batch_ext_set_output_logits(batch.get(),index,i>=skip),"batch");
            }
            require(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())==0,"decode");
            llama_synchronize(ctx.get());
            state(from+width);
            for (int i=skip; i<width; ++i) {
                const float *z=llama_get_logits_ith(ctx.get(),i);
                require(z && std::all_of(z,z+vocab,[](float x){return std::isfinite(x);}),"logit");
                require(std::fwrite(z,sizeof(float),vocab,out.file.get())==static_cast<size_t>(vocab),"write");
                ++rows;
            }
            require(std::fprintf(ledger.file.get(),
                "{\"op\":\"append\",\"at\":%d,\"m\":%d,\"skip\":%d,\"cursor\":%d,\"emitted\":%d}\n",
                from,width,skip,from+width,rows)>0,"append");
        }
        require(rows==context_size-first,"count");
        const auto bytes=static_cast<unsigned long long>(rows)*vocab*4;
        require(std::fprintf(ledger.file.get(),"{\"op\":\"complete\",\"rows\":%d,\"bytes\":%llu}\n",
                rows,bytes)>0,"complete");
        const char *schema="block75.v1";
        batch.reset();
        ctx.reset();
        model.reset();
        out.close_ready();
        ledger.close_ready();
        out.publish();
        ledger.publish();
        std::cout << "{\"schema\":\"" << schema << "\",\"rows\":" << rows << ",\"bytes\":" << bytes << "}\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "block75: " << error.what() << '\n';
        return 1;
    }
}
