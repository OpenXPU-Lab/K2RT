"""Add a Qwen4Exp single-logit-row callback to the verified MAIN42 graph."""

import sys
from pathlib import Path


def replace_once(text, key, value):
    if text.count(key) != 1:
        raise ValueError(f"unexpected source match count for {key!r}")
    return text.replace(key, value)


root = Path(sys.argv[1])
header = root / "src/moe-main41.h"
text = header.read_text(encoding="utf8")
text = replace_once(text, "constexpr uint32_t width = 2048;",
                    "constexpr uint32_t width = 2048;\nconstexpr uint32_t head_rows = 248320;")
text = replace_once(text, "    std::mutex mutex_;", """
    using Head = int (*)(void *, const float *, float *);
    Head head_ = nullptr;
    std::mutex mutex_;""".lstrip("\n"))
text = replace_once(text, "    int finish() {", """
    void compute_head(const float * x, float * y) {
        const std::lock_guard<std::mutex> lock(mutex_);
        require(library_ && session_, "Q6 head requires the active K2RT41 session");
        if (!head_) {
            head_ = symbol<Head>("k2rt44_head_v1");
        }
        const auto start = Clock::now();
        const int status = head_(session_, x, y);
        const auto us = elapsed_us(start);
        std::fprintf(stderr, "K2RT44 event=head status=%d abi_us=%lld\\n", status, us);
        require(status == 0, "provider rejected Q6 head");
    }

    int finish() {""".lstrip("\n"))
text = replace_once(text, "        calls_ = completed_ = 0;", "        head_ = nullptr;\n        calls_ = completed_ = 0;")
text = replace_once(text, "} // namespace k2rt_main41", """
inline void run_head(ggml_tensor * dst, int ith, int nth, void * userdata) {
    if (ith != 0) return;
    try {
        require(nth > 0 && !userdata, "invalid head callback arguments");
        require(host_contiguous(dst, GGML_TYPE_F32, head_rows, 1) &&
                host_contiguous(dst->src[0], GGML_TYPE_F32, width, 1),
                "invalid Q6 head tensor layout or residency");
        const auto * x = static_cast<const float *>(dst->src[0]->data);
        auto * y = static_cast<float *>(dst->data);
        require(reinterpret_cast<uintptr_t>(x) % alignof(float) == 0 &&
                reinterpret_cast<uintptr_t>(y) % alignof(float) == 0,
                "unaligned Q6 head activation");
        for (size_t i = 0; i < width; ++i) {
            require(std::isfinite(x[i]), "nonfinite Q6 head activation");
        }
        std::fill_n(y, head_rows, std::numeric_limits<float>::quiet_NaN());
        runtime().compute_head(x, y);
        for (size_t i = 0; i < head_rows; ++i) {
            require(std::isfinite(y[i]), "Q6 head did not produce all finite logits");
        }
    } catch (const std::exception & error) {
        const int close_status = runtime().finish();
        GGML_ABORT("K2RT44 Q6 head callback close_status=%d: %s", close_status, error.what());
    }
}

} // namespace k2rt_main41""")
text = replace_once(text, "#include <array>", "#include <algorithm>\n#include <array>")
header.write_text(text, encoding="utf8", newline="\n")

graph = root / "src/models/qwen4exp.cpp"
text = graph.read_text(encoding="utf8")
text = '#include "../moe-main41.h"\n#include "../llama-adapter.h"\n' + text
key = """    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

llama_model_qwen4exp::graph_mtp::graph_mtp"""
replacement = """    if (k2rt_main41::enabled() && !cparams.training &&
            (!loras || loras->empty()) && n_outputs == 1 && cur->ne[1] == 1) {
        const auto * w = model.output;
        if (!w || w->type != GGML_TYPE_Q6_K || !ggml_is_contiguous(w) ||
                w->ne[0] != k2rt_main41::width || w->ne[1] != k2rt_main41::head_rows ||
                w->ne[2] != 1 || w->ne[3] != 1 ||
                cur->type != GGML_TYPE_F32 || cur->ne[0] != k2rt_main41::width ||
                cur->ne[2] != 1 || cur->ne[3] != 1) {
            const int close_status = k2rt_main41::runtime().finish();
            GGML_ABORT("K2RT44 Q6 head graph contract close_status=%d", close_status);
        }
        ggml_tensor * args[] = {cur};
        cur = ggml_custom_4d(ctx0, GGML_TYPE_F32, k2rt_main41::head_rows, 1, 1, 1,
                             args, 1, k2rt_main41::run_head, 1, nullptr);
    } else {
        if (k2rt_main41::enabled()) {
            std::fprintf(stderr, "K2RT44 event=head_ggml outputs=%lld rows=%lld\\n",
                         (long long)n_outputs, (long long)cur->ne[1]);
        }
        cur = build_lora_mm(model.output, cur);
    }
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

llama_model_qwen4exp::graph_mtp::graph_mtp"""
graph.write_text(replace_once(text, key, replacement), encoding="utf8", newline="\n")
