#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stage direct QSA only in a disposable MAIN46 source tree."""
import argparse
import inspect
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"integration"))
from apply_qsa import graph as stage_graph, owner as stage_owner, insert


def once(text,old,new):
    if text.count(old)!=1:
        raise ValueError(f"direct QSA anchor: {old}")
    return text.replace(old,new)


def repair(root):
    stage_graph(root)
    path=root/"src/qsa_graph.inc"
    text=once(path.read_text(encoding="utf-8"),"id<=40 && nth==1","id<=40 && nth>0")
    path.write_text(text,encoding="utf-8",newline="\n")


def graph(root):
    repair(root)
    src=root/"src"
    files=[src/n for n in ("moe-main41.h","models/qwen4exp.cpp","llama-kv-cache.h","llama-kv-cache.cpp")]
    h,q,kh,kc=(p.read_text(encoding="utf-8") for p in files)
    h='#include "qsa_selector.hpp"\n'+h
    for anchor in ("    uint32_t get_n_kv_rows(const llama_ubatch & ubatch) const;","    uint32_t get_n_kv_rows() const;"):
        kh=insert(kh,anchor,"    uint32_t qsa_direct_seq_cells(llama_seq_id seq) const;\n")
    kc=insert(kc,"uint32_t llama_kv_cache::get_n_kv_rows(const llama_ubatch & ubatch) const {", """
uint32_t llama_kv_cache::qsa_direct_seq_cells(llama_seq_id seq) const {
    if (n_stream!=1 || seq<0 || static_cast<size_t>(seq)>=seq_to_stream.size()) return UINT32_MAX;
    return v_cells[seq_to_stream[seq]].seq_n_cells(seq);
}

""")
    kc=insert(kc,"uint32_t llama_kv_cache_context::get_n_kv_rows() const {", """
uint32_t llama_kv_cache_context::qsa_direct_seq_cells(llama_seq_id seq) const {
    return kv ? kv->qsa_direct_seq_cells(seq) : UINT32_MAX;
}

""")
    h=insert(h,"    Qsa qsa_=nullptr;","    Qsa qsa_direct_=nullptr;\n")
    h=insert(h,"        qsa_=nullptr;","        qsa_direct_=nullptr;\n")
    begin=h.index("        prepare();",h.index("    void compute_qsa("))
    end=h.index("        if (!qsa_)",begin)
    h=insert(h,"    void compute_qsa(qsa46::Panel &panel) {","""
    void compute_qsa_direct(qsa46::Panel &panel) {
""" + h[begin:end] + """        if (!qsa_direct_) qsa_direct_=symbol<Qsa>("k2rt46_qsa_direct_v1");
        require(qsa_direct_(session_,&panel)==0,"QSA direct provider failed");
    }

""")
    h=insert(h,'#include "qsa_graph.inc"','#include "qsa_direct.inc"\n')
    q=insert(q,"// QSA k-pool inputs, shared by the QSA layers:",r"""
static uint32_t qsa_direct_cell_bound(const llama_kv_cache_context *ctx,const llama_ubatch &b) {
    if (!ctx || b.n_seqs_unq!=1 || !b.seq_id_unq || !b.n_tokens ||
            !b.seq_id || !b.n_seq_id) return UINT32_MAX;
    for (uint32_t r=0;r<b.n_tokens;++r)
        if (b.n_seq_id[r]!=1 || !b.seq_id[r] || b.seq_id[r][0]!=b.seq_id_unq[0]) return UINT32_MAX;
    return ctx->qsa_direct_seq_cells(b.seq_id_unq[0]);
}

static bool qsa_direct_cache_ok(const llama_kv_cache_context *ctx,const llama_ubatch &b) {
    if (!k2rt_main41::qsa_direct_requested() || b.n_tokens>k2rt_main41::qsa_direct_rows_limit()) return false;
    const auto cells=qsa_direct_cell_bound(ctx,b);
    return cells!=0 && cells<=k2rt_main41::qsa_direct_cells_limit();
}

""")
    q=insert(q,"        res &= n_group           == sel_group(params.cparams, params.ubatch);",
             "        res &= direct_cache      == qsa_direct_cache_ok(mctx->get_attn(),params.ubatch);\n")
    q=insert(q,"    uint32_t n_group = 0; // see sel_group","    bool direct_cache=false;\n")
    q=insert(q,"    inp->n_group = llm_graph_input_kpool::sel_group(cparams, ubatch);",
             "    inp->direct_cache = qsa_direct_cache_ok(mctx_hyb->get_attn(),ubatch);\n")
    start=q.index("ggml_tensor * llama_model_qwen4exp::graph::build_attn_qsa(")
    end=q.index("ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn(",start)
    part=q[start:end]
    part=once(part,"    if (sel_rows) {",r"""
    const bool direct_requested=k2rt_main41::qsa_direct_requested();
    const bool direct_bound=qsa_direct_cache_ok(mctx_cur,ubatch);
    const bool direct=direct_requested && direct_bound && k2rt_main41::enabled() && !cparams.training &&
            (!loras || loras->empty()) && !cparams.rs_replay && !cparams.n_rs_seq &&
            kq_scale==0.0625f && k2rt_main41::qsa_direct_shape(q,k,v,sel,sel_rows);
    if (direct) {
        ggml_tensor *args[]={q,k,v,sel,nullptr,nullptr,nullptr};
        if (sel_rows) for (int i=0;i<4;++i) args[3+i]=sel_rows->src[i];
        cur=ggml_custom_4d(ctx0,GGML_TYPE_F32,4096,q->ne[2],1,1,args,sel_rows?7:4,
                          k2rt_main41::run_qsa_direct,1,reinterpret_cast<void *>(uintptr_t(il+1)));
        cb(cur,"k2rt_qsa_direct",il);
    } else if (sel_rows) {""")
    part=insert(part,'    cb(cur, "kqv_out", il);',r"""
    if (direct_requested && !direct) {
        const auto cells=qsa_direct_cell_bound(mctx_cur,ubatch);
        const bool cache_limit=cells!=UINT32_MAX && cells>k2rt_main41::qsa_direct_cells_limit();
        std::fprintf(stderr,"K46 qsa_direct_fallback layer=%d rows=%lld physical_keys=%lld bound_cells=%u reason=%s\n",
                     il,static_cast<long long>(q_verify->ne[2]),static_cast<long long>(k->ne[2]),
                     cells,cache_limit?"visible-cache-bound":"shape-or-policy");
    }
""")
    part=once(part,"if (k2rt_main41::qsa_verify()","if (!direct_requested && k2rt_main41::qsa_verify()")
    q=q[:start]+part+q[end:]
    (src/"qsa_direct.inc").write_bytes((HERE/"qsa_direct.inc").read_bytes())
    (src/"qsa_selector.hpp").write_bytes((HERE/"qsa_selector.hpp").read_bytes())
    for p,s in zip(files,(h,q,kh,kc),strict=True):
        p.write_text(s,encoding="utf-8",newline="\n")


def owner(root,gdn_bindings=None,image_capacity=32):
    if image_capacity==32:
        stage_owner(root,gdn_bindings)
    elif image_capacity==64 and gdn_bindings is not None and 1<=gdn_bindings<=62:
        stage=once(inspect.getsource(stage_owner),"<= 30","<= 62")
        ns=dict(stage_owner.__globals__)
        exec(compile(stage,"qsa-owner-verified-capacity64","exec"),ns)
        ns["owner"](root,gdn_bindings)
    else:
        raise ValueError("QSA owner capacity requires a verified baseline with two free slots")
    path=root/"qsa_owner.inc"
    s=path.read_text(encoding="utf-8")
    s=once(s,'    if (!value || std::strcmp(value,"1")) return;',
           '    const char *direct=std::getenv("K2RT46_QSA_DIRECT");\n'
           '    if ((!value || std::strcmp(value,"1")) && (!direct || std::strcmp(direct,"1"))) return;')
    s=once(s,"int qsa_run(qsa46::Panel *p)","int qsa_run(qsa46::Panel *p,bool diagnostic=true)")
    s=once(s,"    constexpr auto received=sizeof(P::y)+sizeof(P::scores), sent=prefix+received;",
           "    const auto received=sizeof(P::y)+sizeof(P::scores)+(diagnostic?0:sizeof(P::prob)), sent=prefix+received;")
    s=insert(s,"    size_t failed=SIZE_MAX;\n    rc(k2rt_v04_graph_execute", """
    if (!diagnostic) {
        p->prob.fill(std::numeric_limits<float>::quiet_NaN());
        rc(k2rt_v04_upload(s,0,qsa_slot_,offsetof(P,prob),p->prob.data(),sizeof(P::prob)),"QSA probability poison");
    }
""")
    s=insert(s,'    rc(k2rt_v04_report_state(s,&after),"QSA final state");', """
    if (!diagnostic) {
        rc(k2rt_v04_download(s,0,qsa_slot_,offsetof(P,prob),p->prob.data(),sizeof(P::prob)),"QSA probabilities");
        for (unsigned h=0;h<qsa46::heads;++h) for (unsigned r=0;r<qsa46::rows;++r) {
            double mass=0;
            for (unsigned c=0;c<qsa46::slots;++c) {
                const auto value=p->prob[(h*qsa46::rows+r)*qsa46::slots+c];
                check(std::isfinite(value) && value>=0 && (p->mask[r*qsa46::slots+c]==0 || value==0),
                      "QSA probability range or mask");
                mass+=value;
            }
            check(std::abs(mass-1)<=2e-5,"QSA probability mass");
        }
    }
""")
    path.write_text(s,encoding="utf-8",newline="\n")
    with (root/"resident.cpp").open("a",encoding="utf-8",newline="\n") as f:
        f.write("""
extern "C" int k2rt46_qsa_direct_v1(void *ptr,qsa46::Panel *panel) try {
    auto *p=static_cast<Session*>(ptr);
    return p?p->invoke([&]{return p->owner.qsa_run(panel,false);}):-1;
} catch(...){return -1;}
""")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind",choices=("graph","owner","repair"))
    p.add_argument("root",type=Path)
    p.add_argument("--gdn-bindings",type=int)
    p.add_argument("--image-capacity",type=int,choices=(32,64),default=32)
    args=p.parse_args()
    if args.kind=="owner":
        owner(args.root,args.gdn_bindings,args.image_capacity)
    else:
        if args.gdn_bindings is not None or args.image_capacity!=32:
            p.error("image capacity applies only to owner")
        {"graph":graph,"repair":repair}[args.kind](args.root)
