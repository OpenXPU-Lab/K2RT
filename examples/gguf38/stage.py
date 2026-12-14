#!/usr/bin/env python3
"""Prepare isolated instrumented exports of the two pinned Unagi trees."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import copytree, ignore_patterns


HERE = Path(__file__).resolve().parent
COMMITS = {
    "lib": "6c71021078922324176dfb38540399474d442a65",
    "llama": "cbd37dcec33bcaf7c16b3ad35c51fa83baa903a2",
}
INPUTS = {
    "lib/src/k200.cpp": "61d8f86097d94918286442f5f6e7e57f90c8586283f8522d2fe8f2327b9534f3",
    "lib/src/q4-common.inc": "b961dea4119d22ada1f7b3586c524d75a302be7ad13cd0a172e89bb73b98f813",
    "lib/src/q4-pair.inc": "dd41c32d3a49bea3a527b7b5dba0ff68c6ec20a3c77ac9060c0d2d48a5b9f21a",
    "lib/include/kunlun/k200.h": "7e6705ce5519b9c7c06b8732aa6cb86a63ed3448c27f402e8fe8ab307e313764",
    "llama/ggml/src/ggml-backend.cpp": "31d270f733d9a56e10cc0cc6491a341ef3baca9415c63e623ec20d057102fdb8",
    "llama/ggml/src/ggml-kunlun/ggml-kunlun.cpp": "c83d290fe269c92f7451d1cd020d7964d5e31beb46120c502991553c122565b4",
}


ROUTE_VALIDATE = '''    using namespace k2rt_bridge38;
    if (mode() == Mode::route && w->type == GGML_TYPE_Q4_0) {
        const auto * xb = buffer_of(x);
        const auto * yb = buffer_of(dst);
        if (!wb || !xb || !yb || wb->type->split || xb->type->split || yb->type->split ||
            wb->type->id != main || xb->type->id != main || yb->type->id != main ||
            !parts || !parts->common || !parts->common_weight[main] ||
            parts->common_weight[main]->data() != w->data || !x->data || !dst->data ||
            select(batch, k, n) == Projection::reject) {
            reject("q4_owner_layout_or_shape", w->name, main, batch, k, n);
        }
    }
'''

PAIRED_VALIDATE = '''            if (k2rt_bridge38::mode() == k2rt_bridge38::Mode::route && t->op == GGML_OP_MUL_MAT &&
                t->src[0] && t->src[0]->type == GGML_TYPE_Q4_0) {
                const auto * wb = buffer_of(t->src[0]);
                if (!wb || wb->type->split || wb->type->id != c->id) {
                    k2rt_bridge38::reject("q4_split_or_foreign_owner", t->src[0]->name, c->id);
                }
            }
'''

GEMV_ROUTE = '''    bool selected_stream = false;
    if (k2rt_bridge38::mode() == k2rt_bridge38::Mode::route) {
        const auto selected = k2rt_bridge38::select(1, a.k, a.n);
        const char * mac = std::getenv("KUNLUN_Q4_MAC_DMA");
        if (selected != k2rt_bridge38::Projection::stream_m1 || a.k != a.kp || a.n != a.np ||
            dtype != 0 || s.submit_only || s.post_only || s.tp_mode || (mac && std::strcmp(mac, "1") != 0)) {
            k2rt_bridge38::reject("q4_sd_m1_contract", diagnostic_name ? diagnostic_name : "-", s.id, 1, a.k, a.n);
        }
        selected_stream = true;
    }
'''

GEMM_ROUTE = '''    if (k2rt_bridge38::mode() == k2rt_bridge38::Mode::route && m != 1 &&
        (k2rt_bridge38::select(m, a.k, a.n) != k2rt_bridge38::Projection::community_gemm ||
         type != InputType::f32 || a.k != a.kp || a.n != a.np || s.submit_only || s.post_only || s.tp_mode)) {
        k2rt_bridge38::reject("q4_sd_gemm_contract", diagnostic_name ? diagnostic_name : "-", id, m, a.k, a.n);
    }
'''


def replace(text, old, new, file):
    if text.count(old) != 1:
        raise ValueError(f"{file}: expected one anchor {old!r}")
    return text.replace(old, new, 1)


def assemble(sources):
    def edit(file, pairs):
        original = sources[file]
        for before, after in pairs:
            original = replace(original, before, after, file)
        return original

    return {
        "lib/src/k200.cpp": edit("lib/src/k200.cpp", [
            ("namespace kunlun {\n", '#include "bridge38-provider.inc"\n\nnamespace kunlun {\n\nint bridge38_route_abi() { return 38; }\n'),
        ]),
        "lib/include/kunlun/k200.h": edit("lib/include/kunlun/k200.h", [
            ("namespace kunlun {\n\n// The runtime", "namespace kunlun {\n\nint bridge38_route_abi();\n\n// The runtime"),
        ]),
        "lib/src/q4-common.inc": edit("lib/src/q4-common.inc", [
            ("    int k=a.kp,n=a.np,batch=1,first=0,components=2,bits=8,pipelined=1,fold=0,mode=1;\n",
             GEMV_ROUTE + "    int k=a.kp,n=a.np,batch=1,first=0,components=2,bits=8,pipelined=1,fold=0,mode=1;\n"),
            ("        if (prepared) return false;\n        auto & p=common_program(s,16,",
             "        if (selected_stream) k2rt_bridge38::reject(\"q4_l3_unavailable_no_cl\", diagnostic_name ? diagnostic_name : \"-\", s.id, 1, a.k, a.n);\n"
             "        if (prepared) return false;\n        auto & p=common_program(s,16,"),
            ("        check(xpu_wait()); ++s.stats.paths[7]; return true;",
             "        check(xpu_wait()); ++s.stats.paths[7];\n"
             "        bridge38_finished(\"q4_cl_exact\", s.id, 1, a.k, a.n);\n        return true;"),
            ("    const bool stream=wo_gemv || common_stream_enabled(s,a);",
             "    const bool stream=selected_stream || wo_gemv || common_stream_enabled(s,a);"),
            ("    else ++s.mac_stats.baseline_sd_calls;\n    return true;",
             "    else ++s.mac_stats.baseline_sd_calls;\n"
             "    if(!s.submit_only && !s.post_only) bridge38_finished(stream ? (selected_stream ? \"k2rt_sd_stream\" : \"community_sd_stream\") : \"community_sd_stable\", s.id, 1, a.k, a.n);\n"
             "    return true;"),
            ("    int bytes=type==InputType::f16?2:4,dtype=bytes==2;\n", GEMM_ROUTE + "    int bytes=type==InputType::f16?2:4,dtype=bytes==2;\n"),
            ("    ++s.stats.calls;++matmuls[id];return true;",
             "    ++s.stats.calls;++matmuls[id];\n"
             "    if(m != 1 && !s.submit_only && !s.post_only) bridge38_finished(\"community_sd_gemm\", id, m, a.k, a.n);\n"
             "    return true;"),
        ]),
        "lib/src/q4-pair.inc": edit("lib/src/q4-pair.inc", [
            ("    const bool row=s.submit_only && (s.tp_mode || (!row_mode || !std::strcmp(row_mode,\"1\")));\n",
             "    const bool row=s.submit_only && (s.tp_mode || (!row_mode || !std::strcmp(row_mode,\"1\")));\n"
             "    const bool routed = k2rt_bridge38::mode() == k2rt_bridge38::Mode::route;\n"
             "    if(routed && (s.submit_only || s.post_only || s.tp_mode || !k2rt_bridge38::pair_shape(a.k, a.n)))\n"
             "        k2rt_bridge38::reject(\"q4_pair_contract\", diagnostic_name ? diagnostic_name : \"-\", id, 1, a.k, a.n);\n"),
            ("    ++s.pair_stats.calls;s.pair_stats.l3_partial_bytes=std::max(s.pair_stats.l3_partial_bytes,partial_bytes*2);",
             "    ++s.pair_stats.calls;s.pair_stats.l3_partial_bytes=std::max(s.pair_stats.l3_partial_bytes,partial_bytes*2);\n"
             "    if(!s.submit_only && !s.post_only && !glu) bridge38_finished(routed ? \"k2rt_sd_pair\" : \"community_sd_pair\", id, 1, a.k, a.n, 2);"),
        ]),
        "llama/ggml/src/ggml-backend.cpp": edit("llama/ggml/src/ggml-backend.cpp", [
            ("static enum ggml_status ggml_backend_sched_compute_splits(ggml_backend_sched_t sched) {",
             '#include "bridge38-ggml.inc"\n\nstatic enum ggml_status ggml_backend_sched_compute_splits(ggml_backend_sched_t sched) {'),
            ("        // A callback can inspect intermediate values from this split.\n",
             "        bridge38_graph(split_backend, &split->graph, false);\n\n"
             "        // A callback can inspect intermediate values from this split.\n"),
            ("        } else {\n            // similar to ggml_backend_compare_graph_backend\n",
             "            bridge38_graph(split_backend, &split->graph, true);\n"
             "        } else {\n            // similar to ggml_backend_compare_graph_backend\n"),
            ("                // TODO: pass backend to the callback,", "                bridge38_graph(split_backend, &gv, true);\n\n                // TODO: pass backend to the callback,"),
        ]),
        "llama/ggml/src/ggml-kunlun/ggml-kunlun.cpp": edit("llama/ggml/src/ggml-kunlun/ggml-kunlun.cpp", [
            ('#include "../k200-diag.h"\n', '#include "../k200-diag.h"\n#include "../bridge38-policy.h"\n'),
            ("    const int main=ctx->id, other=1-main;\n    if (!wb || !wb->type->split)",
             "    const int main=ctx->id, other=1-main;\n" + ROUTE_VALIDATE.replace("            select(batch", "            k2rt_bridge38::select(batch") + "    if (!wb || !wb->type->split)"),
            ("            if(pair_scope.execute(t)){i+=pair_scope.extra_skip;continue;}\n",
             PAIRED_VALIDATE + "            if(pair_scope.execute(t)){i+=pair_scope.extra_skip;continue;}\n"),
            ("    ctx->activation.enabled=activation_share_enabled();",
             "    ctx->activation.enabled=activation_share_enabled();\n"
             "    if (k2rt_bridge38::mode() != k2rt_bridge38::Mode::off && kunlun::bridge38_route_abi() != 38)\n"
             "        k2rt_bridge38::reject(\"owner_bridge_abi\", \"-\", ctx->id);"),
        ]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Parent of the unmodified lib and llama exports")
    parser.add_argument("--out", type=Path, help="Fresh isolated destination, omit with --check")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    src = args.source.resolve(strict=True)
    if args.check == (args.out is not None):
        parser.error("choose exactly one of --check and --out")
    sources = {}
    for file, expected in INPUTS.items():
        raw = (src / file).read_bytes().replace(b"\r\n", b"\n")
        if sha256(raw).hexdigest() != expected:
            raise ValueError(f"pinned source differs: {file}")
        sources[file] = raw.decode("utf-8")
    staged = {name: text.encode("utf-8") for name, text in assemble(sources).items()}
    for directory, package in (("lib/src", "bridge38-provider.inc"), ("llama/ggml/src", "bridge38-ggml.inc")):
        for name in ("bridge38-policy.h", package):
            staged[f"{directory}/{name}"] = (HERE / name).read_bytes()
    manifest = {
        "schema": "k2rt.main38.community-bridge.v1",
        "upstream": COMMITS,
        "source_files_lf": INPUTS,
        "files": {file: sha256(data).hexdigest() for file, data in staged.items()},
    }
    result = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    if args.out is not None:
        out = args.out.resolve()
        if out.exists() or src in out.parents or out in src.parents:
            raise ValueError("destination must be fresh and outside the source export")
        out.mkdir(parents=True)
        for name in COMMITS:
            copytree(src / name, out / name, ignore=ignore_patterns(".git"))
        for file, data in staged.items():
            (out / file).write_bytes(data)
        (out / "stage.json").write_bytes(result)
    print(result.decode("utf-8"), end="")


if __name__ == "__main__":
    main()
