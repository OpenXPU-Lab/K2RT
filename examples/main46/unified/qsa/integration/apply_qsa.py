#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stage an opt-in QSA comparison in a disposable graph or owner checkout."""
import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent


def insert(text, anchor, extra):
    if text.count(anchor) != 1:
        raise ValueError(f"expected exactly one anchor: {anchor}")
    return text.replace(anchor, extra + anchor)


def graph(root):
    src = root / "src"
    header = src / "moe-main41.h"
    model = src / "models/qwen4exp.cpp"
    h, q = header.read_text(), model.read_text()
    if "k2rt46_top8_rows_v1" not in h or "build_attn_qsa(" not in q:
        raise ValueError("expected MAIN46 graph")
    h = '#include "qsa46.hpp"\n' + h
    h = insert(h, "    std::mutex mutex_;", """
    using Qsa=int (*)(void *,qsa46::Panel *);
    Qsa qsa_=nullptr;
""")
    h = insert(h, "        rows_ = nullptr;", "        qsa_=nullptr;\n")
    start = h.index("        prepare();", h.index("    void compute("))
    end = h.index("        require(count", start)
    h = insert(h, "    void compute_head(", """
    void compute_qsa(qsa46::Panel &panel) {
""" + h[start:end] + """        if (!qsa_) qsa_=symbol<Qsa>("k2rt46_qsa_verify_v1");
        require(qsa_(session_,&panel)==0,"QSA provider failed");
    }

""")
    h = insert(h, "inline void run_head(", '#include "qsa_graph.inc"\n\n')
    start = q.index("ggml_tensor * llama_model_qwen4exp::graph::build_attn_qsa(")
    end = q.index("ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn(", start)
    block = q[start:end]
    block = insert(block, "    ggml_tensor * cur = nullptr;", "    auto * q_verify=q;\n    auto * mask_verify=sel;\n")
    block = insert(block, '    cb(cur, "kqv_out", il);', """
    if (k2rt_main41::qsa_verify() && !cparams.training && (!loras || loras->empty()) &&
            !cparams.rs_replay && !cparams.n_rs_seq && kq_scale==0.0625f &&
            cur->type==GGML_TYPE_F32 && cur->ne[0]==4096 && cur->ne[1]>=1 && cur->ne[1]<=8 &&
            cur->ne[2]==1 && cur->ne[3]==1 && (!sel_rows || sel_rows->ne[1]==1)) {
        auto * ref=ggml_cont(ctx0,cur);
        ggml_tensor * args[]={ref,q_verify,k,v,mask_verify,sel_rows};
        cur=ggml_custom_4d(ctx0,GGML_TYPE_F32,4096,cur->ne[1],1,1,args,sel_rows?6:5,
                           k2rt_main41::run_qsa_verify,1,reinterpret_cast<void *>(uintptr_t(il+1)));
        cb(cur,"k2rt_qsa_verify",il);
    }
""")
    for name in ("qsa46.hpp", "qsa_graph.inc"):
        (src / name).write_bytes((HERE / name).read_bytes())
    header.write_text(h, newline="\n")
    model.write_text(q[:start] + block + q[end:], newline="\n")


def owner(root, gdn_bindings):
    path = root / "resident.cpp"
    text = path.read_text()
    has_gdn = "gdn_bind()" in text or "gdn_owner.inc" in text
    if has_gdn and not (gdn_bindings is not None and 1 <= gdn_bindings <= 30):
        raise ValueError("supply the verified GDN PD0 bindings baseline (max 30)")
    if not has_gdn and gdn_bindings is not None:
        raise ValueError("GDN baseline provided for a non-GDN owner")
    if "k2rt46_qsa_verify_v1" in text:
        raise ValueError("QSA owner already staged")
    text = '#include "qsa46.hpp"\n' + text
    text = insert(text, '#include "owner.inc"', '#include "qsa_owner.inc"\n')
    text = insert(text, "        head_load(model);", "        qsa_alloc();\n")
    text = text.replace("data_report.allocations==std::size(pools)", "data_report.allocations==std::size(pools)+(qsa_slot_!=0)")
    text = text.replace("ready_report.allocations==std::size(pools)+bound_count",
                        "ready_report.allocations==std::size(pools)+bound_count+(qsa_slot_!=0)")
    text = insert(text, "        rc(k2rt_v04_report_state(s,&ready_report)", "        qsa_bind();\n")
    text += """
extern "C" int k2rt46_qsa_verify_v1(void *ptr,qsa46::Panel *panel) try {
    auto *p=static_cast<Session*>(ptr);
    return p?p->invoke([&]{return p->owner.qsa_run(panel);}):-1;
} catch(...){return -1;}
"""
    for name in ("qsa46.hpp", "qsa_owner.inc"):
        (root / name).write_bytes((HERE / name).read_bytes())
    path.write_text(text, newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("graph", "owner"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--gdn-bindings", type=int)
    args = parser.parse_args()
    if args.kind == "graph":
        if args.gdn_bindings is not None:
            parser.error("--gdn-bindings applies only to owner staging")
        graph(args.root)
    else:
        owner(args.root,args.gdn_bindings)
