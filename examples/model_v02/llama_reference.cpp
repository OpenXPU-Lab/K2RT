// Independent CPU reference through llama.cpp's public C API.
#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;

struct Observation {
    fs::path directory;
    std::ofstream manifest;
    std::unordered_set<std::string> written;
    bool failed = false;
};

bool observe(ggml_tensor * tensor, bool ask, void * data) {
    auto & state = *static_cast<Observation *>(data);
    std::string name(tensor->name);
    if (name == "Kcur-0" && tensor->op != GGML_OP_ROPE) {
        if (tensor->op != GGML_OP_MUL_MAT) {
            return false;
        }
        name = "K_projection-0";
    }
    const bool wanted = name.rfind("l_out-", 0) == 0 || name == "Kcur-0" || name == "Vcur-0"
        || name == "K_projection-0" || name == "attn_norm-0" || name == "result_norm" || name == "embd";
    if (ask) {
        return wanted && !state.written.count(name);
    }
    if (tensor->type != GGML_TYPE_F32 || !ggml_is_contiguous(tensor)) {
        state.failed = true;
        return false;
    }
    std::vector<char> buffer(ggml_nbytes(tensor));
    ggml_backend_tensor_get(tensor, buffer.data(), 0, buffer.size());
    std::ofstream output(state.directory / (name + ".f32"), std::ios::binary);
    output.write(buffer.data(), buffer.size());
    state.manifest << name;
    for (std::int64_t axis : tensor->ne) {
        state.manifest << '\t' << axis;
    }
    state.manifest << '\n';
    state.written.insert(name);
    state.failed = !output || !state.manifest;
    return !state.failed;
}

void write_piece(const llama_vocab * vocab, llama_token token, std::ostream & output) {
    std::vector<char> buffer(64);
    auto size = llama_token_to_piece(vocab, token, buffer.data(), buffer.size(), 0, false);
    if (size < 0) {
        buffer.resize(-size);
        size = llama_token_to_piece(vocab, token, buffer.data(), buffer.size(), 0, false);
    }
    if (size < 0) {
        throw std::runtime_error("token conversion failed");
    }
    output.write(buffer.data(), size);
}

int main(int argc, char ** argv) try {
    if (argc < 6) {
        throw std::runtime_error("usage: llama-reference WEIGHTS FRESH_DUMP_DIR MAX_NEW THREADS TOKEN...");
    }
    const fs::path directory(argv[2]);
    if (!fs::create_directory(directory)) {
        throw std::runtime_error("reference output directory must be fresh");
    }
    const int max_new = std::stoi(argv[3]);
    const int threads = std::stoi(argv[4]);
    const int prompt_size = argc - 5;
    if (max_new < 1 || threads < 1 || max_new > INT32_MAX - prompt_size) {
        throw std::runtime_error("invalid reference decode arguments");
    }
    const int context = std::max(prompt_size + max_new, 32);
    llama_backend_init();
    if (llama_supports_gpu_offload() || llama_supports_rpc()) {
        throw std::runtime_error("reference must be built with CPU backend only");
    }

    auto load = llama_model_default_params();
    load.n_gpu_layers = 0;
    load.use_extra_bufts = false;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], load), llama_model_free);
    if (!model) {
        throw std::runtime_error("could not load reference model");
    }
    const llama_vocab * vocab = llama_model_get_vocab(model.get());
    const int vocab_size = llama_vocab_n_tokens(vocab);
    const int layers = llama_model_n_layer(model.get());
    auto params = llama_context_default_params();
    params.n_ctx = context;
    params.n_batch = prompt_size;
    params.n_ubatch = prompt_size;
    params.n_threads = threads;
    params.n_threads_batch = threads;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    params.type_k = GGML_TYPE_F32;
    params.type_v = GGML_TYPE_F32;
    params.offload_kqv = false;
    params.op_offload = false;
    Observation state;
    params.cb_eval = observe;
    params.cb_eval_user_data = &state;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), params), llama_free);
    if (!ctx) {
        throw std::runtime_error("could not create reference context");
    }

    std::vector<llama_token> inputs;
    for (int i = 5; i < argc; ++i) {
        const int value = std::stoi(argv[i]);
        if (value < 0 || value >= vocab_size) {
            throw std::runtime_error("prompt ID outside reference vocabulary");
        }
        inputs.push_back(value);
    }
    std::ofstream generated_ids(directory / "generated.txt");
    std::ofstream text(directory / "generated-text.utf8", std::ios::binary);
    std::ofstream scopes(directory / "steps.tsv");
    std::ofstream input_tokens(directory / "prompt.txt");
    for (const auto id : inputs) {
        input_tokens << id << '\n';
    }
    llama_batch batch = llama_batch_init(prompt_size, 0, 1);
    int past = 0;
    for (int step = 0; step < max_new; ++step) {
        state.directory = directory / ("step-" + std::to_string(step));
        fs::create_directory(state.directory);
        state.manifest = std::ofstream(state.directory / "tensors.tsv");
        state.written.clear();
        state.failed = false;
        batch.n_tokens = static_cast<int>(inputs.size());
        for (int i = 0; i < batch.n_tokens; ++i) {
            batch.token[i] = inputs[i];
            batch.pos[i] = past + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = 1;
        }
        if (llama_decode(ctx.get(), batch)) {
            throw std::runtime_error("reference decode failed");
        }
        llama_synchronize(ctx.get());
        if (state.failed) {
            throw std::runtime_error("reference observation failed");
        }
        for (int i = 0; i < layers; ++i) {
            if (!state.written.count("l_out-" + std::to_string(i))) {
                throw std::runtime_error("missing reference layer " + std::to_string(i));
            }
        }
        if (!state.written.count("Kcur-0") || !state.written.count("Vcur-0")) {
            throw std::runtime_error("missing post-RoPE K or V observation");
        }
        std::ofstream logits(state.directory / "logits.f32", std::ios::binary);
        for (int i = 0; i < batch.n_tokens; ++i) {
            const auto * row = llama_get_logits_ith(ctx.get(), i);
            if (!row) {
                throw std::runtime_error("missing reference logits");
            }
            logits.write(reinterpret_cast<const char *>(row), vocab_size * sizeof(float));
        }
        const auto * last = llama_get_logits_ith(ctx.get(), -1);
        const auto selected = static_cast<llama_token>(std::max_element(last, last + vocab_size) - last);
        scopes << step << '\t' << past << '\t' << batch.n_tokens << '\t' << vocab_size;
        for (const auto id : inputs) {
            scopes << '\t' << id;
        }
        scopes << '\n';
        generated_ids << selected << '\n';
        if (!logits || !generated_ids || !scopes) {
            throw std::runtime_error("could not persist reference evidence");
        }
        if (llama_vocab_is_eog(vocab, selected)) {
            break;
        }
        write_piece(vocab, selected, text);
        past += batch.n_tokens;
        inputs.assign(1, selected);
    }
    llama_batch_free(batch);
    ctx.reset();
    model.reset();
    llama_backend_free();
    return 0;
} catch (const std::exception & error) {
    std::cerr << error.what() << '\n';
    return 1;
}
