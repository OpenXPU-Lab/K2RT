# SPDX-License-Identifier: Apache-2.0
"""Apply the opt-in HC/shared overlap to an isolated unified graph source."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"unexpected graph source near {old[:64]!r}")
    return text.replace(old, new)


def apply(root):
    src = root / "src"
    model = src / "models/qwen4exp.cpp"
    bridge = src / "moe-main41.h"
    context = src / "llama-context.cpp"
    header = src / "shared-async46.h"
    native = bridge.read_text(encoding="utf8")
    text = model.read_text(encoding="utf8")
    ctx = context.read_text(encoding="utf8")
    if header.exists() or not (src / "qsa_direct.inc").is_file():
        raise ValueError("expected a fresh unified HC40/QSA graph stage")
    for symbol in ("k2rt46_hc_shared_host_v1", "k2rt46_gdn_v1", "k2rt46_qsa_direct_v1",
                   "k2rt46_top8_rows_v1"):
        if symbol not in native and symbol not in (src / "qsa_direct.inc").read_text(encoding="utf8"):
            raise ValueError(f"missing unified ABI {symbol}")
    native = replace(native, "    void hc_shared(uint32_t", """    bool hc_shared_try(uint32_t layer, const float * x, float * y) {
        const std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
        if (!lock || !library_ || !session_) return false;
        using Call = int (*)(void *, uint32_t, uint32_t, const float *, float *);
        const auto call = symbol<Call>("k2rt46_hc_shared_host_v1");
        require(call(session_, layer, 2, x, y) == 0, "provider rejected async shared");
        return true;
    }

    void hc_shared(uint32_t""")
    start = text.index("    const auto & shared_layer = model.layers[il];")
    end = text.index("        auto * shared = k2rt46_hc_graph::node(ctx0, cur,", start)
    original = text[start:end]
    predicate = original.replace("    if (", "    const bool use_hc_shared = ", 1)
    assert predicate.endswith(")) {\n")
    predicate = predicate[:-5] + ");\n"
    text = replace(text, original, "    if (use_hc_shared) {\n")
    text = replace(text, '        build_moe_ffn(cur,', '        build_moe_ffn(moe_input,')
    text = replace(text, "    ggml_tensor * moe_out =\n", predicate + """
    ggml_tensor * ticket = nullptr;
    ggml_tensor * moe_input = cur;
    if (use_hc_shared && k2rt46_shared_async::enabled() && ubatch.n_tokens == 1 &&
            !cparams.rs_replay && cparams.nextn_layer_offset == 0 && !cparams.moe_random_routing &&
            !k2rt_main41::selected(il) && cur->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(cur)) {
        ticket = k2rt46_shared_async::launch_node(ctx0, cur, static_cast<unsigned>(il));
        moe_input = ggml_view_2d(ctx0, ticket, 2048, 1, ticket->nb[1], 0);
    }

    ggml_tensor * moe_out =
""")
    text = replace(text, "auto * shared = k2rt46_hc_graph::node(ctx0, cur, static_cast<unsigned>(il), 2);",
                   """auto * shared = ticket ?
            k2rt46_shared_async::join_node(ctx0, ticket, moe_out, static_cast<unsigned>(il)) :
            k2rt46_hc_graph::node(ctx0, cur, static_cast<unsigned>(il), 2);""")
    text = replace(text, '#include "../hc-shared46.h"', '#include "../shared-async46.h"')
    ctx = replace(ctx, '#include "llama-context.h"', '#include "llama-context.h"\n#include "shared-async46.h"')
    ctx = replace(ctx, '    auto status = ggml_backend_sched_graph_compute_async(sched.get(), gf);',
                  '''    k2rt46_shared_async::GraphScope async_shared_scope(sched.get());
    auto status = ggml_backend_sched_graph_compute_async(sched.get(), gf);
    if (async_shared_scope.lock.owns_lock()) ggml_backend_sched_synchronize(sched.get());''')
    header.write_bytes((HERE / header.name).read_bytes())
    for file, value in ((model, text), (bridge, native), (context, ctx)):
        file.write_bytes(value.encode())


if __name__ == "__main__":
    apply(Path(sys.argv[1]))

