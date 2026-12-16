"""Apply after graph/apply46.py to an isolated llama.cpp source tree."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("unexpected graph source: " + old[:65])
    return text.replace(old, new)


def apply(root):
    model = root / "src/models/qwen4exp.cpp"
    bridge = root / "src/moe-main41.h"
    native = bridge.read_text(encoding="utf8")
    if "k2rt46_top8_rows_v1" not in native:
        raise ValueError("MAIN46 row patch must precede HC")
    native = once(native, "    int finish() {", """    void hc_shared(uint32_t layer, uint32_t role, const float * x, float * y) {
        prepare();
        const std::lock_guard<std::mutex> lock(mutex_);
        require(library_ != nullptr, "provider is not enabled");
        using Call = int (*)(void *, uint32_t, uint32_t, const float *, float *);
        const auto call = symbol<Call>("k2rt46_hc_shared_host_v1");
        if (!session_) {
            const int status = open_(config().path.c_str(), &session_);
            require(status == 0 && session_ != nullptr, "provider open failed");
        }
        require(call(session_, layer, role, x, y) == 0, "provider rejected HC/shared");
    }

    int finish() {""")
    text = model.read_text(encoding="utf8")
    text = once(text, '#include "models.h"', '#include "models.h"\n#include "../hc-shared46.h"')
    text = once(text, '    ggml_tensor * lo = nullptr;\n    ggml_tensor * inject = nullptr;', """
    if (!cparams.training && k2rt46_hc_graph::eligible(loras, il, nt) && hc == 4 && n_embd == 2048 &&
            w_down_inject && w_up && w_down_inject->type == GGML_TYPE_Q8_0 &&
            w_up->type == GGML_TYPE_Q8_0 && w_down_inject->ne[0] == 8192 &&
            w_down_inject->ne[1] == 260 && w_up->ne[0] == 256 && w_up->ne[1] == 8192) {
        const auto & layer = model.layers[il];
        const int role = w_down_inject == layer.hc_attn_down_inject && w_up == layer.hc_attn_up ? 0 :
                         w_down_inject == layer.hc_ffn_down_inject && w_up == layer.hc_ffn_up ? 1 : -1;
        if (role >= 0) {
            auto * out = k2rt46_hc_graph::node(ctx0, xn, static_cast<unsigned>(role));
            auto * mix = ggml_view_2d(ctx0, out, 2048, 1, out->nb[1], 0);
            auto * injection = ggml_view_2d(ctx0, out, 4, 1, out->nb[1], 8192);
            cb(mix, "hc_mixed", il);
            cb(injection, "hc_inject", il);
            return { mix, injection };
        }
    }
    ggml_tensor * lo = nullptr;
    ggml_tensor * inject = nullptr;""".lstrip("\n"))
    text = once(text, "    // shared experts, as in the Qwen3Next reference\n    if", """
    const auto & shared_layer = model.layers[il];
    if (!cparams.training && k2rt46_hc_graph::eligible(loras, il, cur->ne[1]) && cur->ne[0] == 2048 &&
            cur->ne[2] == 1 && cur->ne[3] == 1 &&
            k2rt46_hc_graph::weight(shared_layer.ffn_gate_shexp, GGML_TYPE_Q8_0, 2048, 512) &&
            k2rt46_hc_graph::weight(shared_layer.ffn_up_shexp, GGML_TYPE_Q8_0, 2048, 512) &&
            k2rt46_hc_graph::weight(shared_layer.ffn_down_shexp, GGML_TYPE_Q8_0, 512, 2048) &&
            k2rt46_hc_graph::weight(shared_layer.ffn_gate_inp_shexp, GGML_TYPE_F32, 2048, 1)) {
        auto * shared = k2rt46_hc_graph::node(ctx0, cur, 2);
        cb(shared, "ffn_shexp_gated", il);
        cur = ggml_add(ctx0, moe_out, shared);
        cb(cur, "ffn_out", il);
        return cur;
    }
    // shared experts, as in the Qwen3Next reference
    if""".lstrip("\n"))
    target = root / "src/hc-shared46.h"
    if target.exists():
        raise ValueError("already applied")
    target.write_bytes((HERE / target.name).read_bytes())
    model.write_bytes(text.encode())
    bridge.write_bytes(native.encode())


if __name__ == "__main__":
    apply(Path(sys.argv[1]))
