#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Isolated entry point for K2RT quality verification."""
import argparse
from pathlib import Path
import runpy
import sys

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent)]
from k2rt_quality import collection,positions,wikitext
from k2rt_quality.integrity import canon


def main():
    readers={"block":"block","matrix":"matrix","fast":"accelerated","witness":"witness",
             "variation":"variation","greedy":"generation","cpu-shapes":"cpu_shapes",
             **{k:k for k in ("tasks","choice","natural","feedback","adapter","kv",
                              "position","trace","query","order","invariance","rollback")}}
    if len(sys.argv)>1 and sys.argv[1] in readers:
        mode=sys.argv.pop(1)
        runpy.run_module("k2rt_quality."+readers[mode],run_name="__main__")
        return 0
    cli=argparse.ArgumentParser(description=__doc__,epilog="Other readers: "+", ".join(readers))
    subs=cli.add_subparsers(dest="command",required=True)
    layer=subs.add_parser("layer",help="P17 final-layer ALL versus LAST diagnostic")
    layer.add_argument("index",type=Path)
    layer.add_argument("sha")
    layer.add_argument("parent",type=Path)
    layer.add_argument("inventory",type=Path)
    layer.add_argument("inventory_sha")
    layer.add_argument("plans",type=Path)
    layer.add_argument("--private",type=Path,help="write per-stage commitments to a new private file")
    trajectory=subs.add_parser("trajectory",help="two closed GGML generation folders")
    for arm in ("reference","candidate"):
        trajectory.add_argument(arm,type=Path)
        trajectory.add_argument(arm+"_sha")
    trajectory.add_argument("private",type=Path)
    trajectory.add_argument("--replay",metavar="SHA")
    feedback=subs.add_parser("feedback-rows",help="sealed natural, teacher and replay outputs")
    feedback.add_argument("manifest",type=Path)
    feedback.add_argument("manifest_sha")
    feedback.add_argument("tag",choices=("m","t"))
    for key in ("root","inputs","private"):
        feedback.add_argument(key,type=Path)
    feedback.add_argument("--replay",metavar="SHA")
    save=subs.add_parser("compact",help="private S256/S512 graph or standard GGML row evidence")
    save.add_argument("pins",type=Path)
    save.add_argument("pins_sha")
    for key in ("receipt","ids","scores","output"):
        save.add_argument(key,type=Path)
    save.add_argument("--hidden",type=Path)
    save.add_argument("--wide",action="store_true",help="read original wide76 positions.json pins")
    save.add_argument("--corpus",nargs=2,metavar=("FIRST","SEQUENCE"))
    save.add_argument("--helper",nargs=2,metavar=("LIB","SHA"))
    stack=subs.add_parser("mini-stack",help="recheck compact Mini Stack groups against historical Q4")
    for key in ("sequence","witness","output"):
        stack.add_argument(key,type=Path)
    stack.add_argument("--group",nargs=4,action="append",required=True,metavar=("PRIVATE","SHA","OUT","IDS"))
    stack.add_argument("--table",nargs=2,action="append",required=True,metavar=("FIRST","TSV"))
    stack.add_argument("--previous",nargs=2,metavar=("PREVIOUS","SHA"))
    stack.add_argument("--public-out",type=Path,help="export only after all 48 standard groups are verified")
    read=subs.add_parser("rows",help="replay one or compare two sealed private inventories")
    for key in ("file","sha","receipt","ids"):
        read.add_argument(key)
    other=read.add_mutually_exclusive_group()
    other.add_argument("--against",nargs=4,metavar=("FILE","SHA","RECEIPT","IDS"))
    other.add_argument("--mini-block",nargs=4,metavar=("CHUNK","SEQUENCE","WITNESS","POSITIONS"))
    other.add_argument("--cpu",nargs=2,metavar=("CONTROL","SHA"))
    read.add_argument("--focus",type=int)
    read.add_argument("--scores",nargs=2,type=Path)
    read.add_argument("--hidden",nargs=2,type=Path)
    read.add_argument("--wide-scores",nargs=2,type=Path,metavar=("REFERENCE","WIDE"))
    read.add_argument("--wide-save",type=Path)
    read.add_argument("--wide-replay",nargs=2,metavar=("FILE","SHA"))
    triad=subs.add_parser("triad",help="sealed CPU, repaired community and native WikiText cohorts")
    triad.add_argument("--llama-outer",nargs=2,metavar=("SUMMARY","SHA"))
    publication=triad.add_mutually_exclusive_group()
    publication.add_argument("--public-out",type=Path)
    publication.add_argument("--published",nargs=2,metavar=("FILE","SHA"))
    triad.add_argument("--pair",nargs=5,action="append",
                       metavar=("TAG","SUMMARY","SHA","CHART","CHART_SHA"))
    cpu=subs.add_parser("cpu",help="independent CPU-only controls")
    cpu.add_argument("tag",choices=("m","t","l"))
    cpu.add_argument("shards",type=Path,nargs="+")
    cpu.add_argument("--tiny-witness",action="store_true")
    selection=subs.add_parser("selection",help="standard CPU shared rows and optional private metrics")
    for key in ("left","right"):
        selection.add_argument(key,type=Path)
        selection.add_argument(key+"_sha")
    selection.add_argument("--rows",type=Path,nargs=3,metavar=("IDS","LEFT_F32","RIGHT_F32"))
    selection.add_argument("--text-ids-sha",help="verify corpus.ids and use its request-sized prefix")
    selection.add_argument("--decimal",action="store_true",help="cross-check one selected row at 48 digits")
    precision=subs.add_parser("precision",help="Mini F16 to Q4 compact witness")
    precision.add_argument("witness",type=Path)
    precision.add_argument("sha")
    precision.add_argument("--history",type=Path,help="pinned Mini CPU v2 history projection")
    precision.add_argument("--previous",nargs=2,metavar=("WITNESS","SHA"))
    mini=subs.add_parser("mini",help="aggregate original CPU run.json, pair.json and positions.tsv")
    summary=subs.add_parser("mini-summary",help="verify the complete Mini F16 to Q4 CPU result")
    summary.add_argument("--private",type=Path,nargs=2,metavar=("WITNESS","HISTORY"))
    summary.add_argument("--stack",nargs=2,metavar=("FILE","SHA"))
    wide_summary=subs.add_parser("wide-summary",help="fixed-prefix 128/129 CPU and Stack results")
    wide_summary.add_argument("--private",type=Path,nargs=2,metavar=("MANIFEST","CONTROL"))
    mini.add_argument("history",type=Path)
    mini.add_argument("output",type=Path)
    mini.add_argument("shards",nargs="+",type=Path)
    mini.add_argument("--expect",help="require an externally approved output SHA256")
    modes={name:subs.add_parser(name) for name in ("geometry","corpus","summary","collect")}
    for p in modes.values():
        p.add_argument("tag",choices=("m","t","l"))
    modes["corpus"].add_argument("corpus",type=Path)
    modes["corpus"].add_argument("sequence",type=Path)
    modes["summary"].add_argument("summary",type=Path)
    modes["summary"].add_argument("sha")
    for p in ("summary","collect"):
        modes[p].add_argument("contract_sha")
    p=modes["collect"]
    p.add_argument("pins",type=Path)
    p.add_argument("pins_sha")
    p.add_argument("output",type=Path)
    p.add_argument("roots",type=Path,nargs="+")
    a=cli.parse_args()
    if a.command=="layer":
        from k2rt_quality.layer import review
        from k2rt_quality.compact import publish
        report=review(a.index,a.sha,a.parent,a.inventory,a.inventory_sha,a.plans)
        result=dict(manifest=a.sha,pairs={},deploy=False,price=None)
        if a.private:
            result["private_sha"]=publish(a.private,report)
        changed=False
        for tag,pair in report["pairs"].items():
            result["pairs"][tag]={k:v for k,v in pair.items() if k!="checks"}
            result["pairs"][tag]["scales"]=[c["scales"] for c in pair["checks"]]
            changed |= bool(pair["changed"] or any(pair["endpoint_changes"].values())
                            or not pair["residuals_exact"])
        print(canon(result))
        return 2 if changed else 0
    elif a.command=="feedback-rows":
        from k2rt_quality.feedback import unified
        from k2rt_quality.compact import publish
        from k2rt_quality.integrity import document
        saved=None if a.replay is None else document(a.private,a.replay)
        packet=unified(a.manifest,a.manifest_sha,a.tag,a.root,a.inputs,saved=saved)
        print(canon(dict(packet["summary"],sha256=a.replay or publish(a.private,packet))))
        return 0 if packet["summary"]["exact"] else 2
    elif a.command=="trajectory":
        from k2rt_quality.trajectory import ARMS, review
        from k2rt_quality.compact import publish
        from k2rt_quality.integrity import document
        saved=None if a.replay is None else document(a.private,a.replay)
        packet=review({k:getattr(a,k) for k in ARMS},{k:getattr(a,k+"_sha") for k in ARMS},
                      evidence=saved)
        result=packet["summary"]
        print(canon(dict(result,sha256=a.replay or publish(a.private,packet))))
        return 0 if result["exact"] and result["first_scores"] is result["first_hidden"] is None else 2
    elif a.command=="compact":
        from k2rt_quality.compact import capture, publish
        from k2rt_quality.integrity import document
        pins=document(a.pins,a.pins_sha)
        if a.wide:
            if "kind" in pins:
                cli.error("--wide expects the original positions.json")
            pins["kind"]="wide"
        if a.corpus:
            from k2rt_quality import mini_stack
            if a.wide or not a.hidden:
                cli.error("--corpus needs --hidden and its own plan")
            first,seq=a.corpus
            data=mini_stack.capture(pins,a.receipt,a.ids,a.scores,a.hidden,int(first),Path(seq),a.helper)
        else:
            if a.helper:
                cli.error("--helper requires --corpus")
            data=capture(pins,a.receipt,a.ids,a.scores,a.hidden)
        result=dict(data["summary"],sha256=publish(a.output,data))
    elif a.command=="mini-stack":
        from k2rt_quality.compact import publish
        from k2rt_quality.mini_stack import collect
        tables={int(first):Path(tsv) for first,tsv in a.table}
        if len(tables)!=len(a.table):
            cli.error("repeated CPU table")
        groups=[(Path(path),pin,Path(out),Path(ids)) for path,pin,out,ids in a.group]
        previous=(Path(a.previous[0]),a.previous[1]) if a.previous else None
        data=collect(a.sequence,a.witness,groups,tables,previous)
        if a.public_out:
            from k2rt_quality.mini_stack import project
            public=project(data)
        result={k:v for k,v in data.items() if k not in ("groups","blocks")}
        result["sha256"]=publish(a.output,data)
        if a.public_out:
            result["public_sha256"]=publish(a.public_out,public)
    elif a.command=="rows":
        from k2rt_quality.compact import compare, focus, replay
        def read_one(item):
            path,pin,receipt,ids=item
            return replay(Path(path),pin,Path(receipt),Path(ids))
        left=read_one((a.file,a.sha,a.receipt,a.ids))
        result=left[1]
        if a.wide_save and not a.wide_scores:
            cli.error("--wide-save requires --wide-scores")
        if a.wide_replay and (a.wide_scores or a.focus is not None or not a.against or a.scores or a.hidden):
            cli.error("--wide-replay requires only --against")
        if a.wide_scores and (not a.against or a.focus is not None or a.scores or a.hidden):
            cli.error("--wide-scores requires --against without a focus")
        if a.mini_block:
            from k2rt_quality.mini import compare_block
            if a.focus is not None or a.scores or a.hidden:
                cli.error("--mini-block uses compact evidence only")
            chunk,*paths=a.mini_block
            result=compare_block(left,int(chunk),*map(Path,paths))
        if a.cpu:
            from k2rt_quality.compact import cpu_focus
            from k2rt_quality.integrity import document
            if a.focus is None or not a.scores or a.hidden:
                cli.error("--cpu requires --focus and --scores CPU_ROW GRAPH_SCORES only")
            result=cpu_focus(document(Path(a.cpu[0]),a.cpu[1]),left,a.focus,a.scores)
            print(canon(result))
            return 2 if result["scores"]["words"] else 0
        if (a.focus is not None or a.scores or a.hidden) and not (
                a.against and a.focus is not None and a.scores):
            cli.error("selected rows require --against, --focus and --scores")
        if a.against:
            right=read_one(a.against)
            result=compare(left,right)
            if a.focus is not None:
                result["focus"]=focus(left,right,a.focus,a.scores,a.hidden)
            if a.wide_scores:
                from k2rt_quality.wide import paired
                result["wide"]=paired(left,right,a.wide_scores,save=a.wide_save)
                if a.wide_save:
                    from k2rt_quality.wide import reaggregate
                    from k2rt_quality.integrity import require
                    pin=positions.hash_file(a.wide_save)
                    require(canon(reaggregate(left,right,a.wide_save,pin))==canon(result["wide"]),
                            "saved pair failed replay")
                    result["wide_evidence_sha256"]=pin
            if a.wide_replay:
                from k2rt_quality.wide import reaggregate
                result["wide"]=reaggregate(left,right,Path(a.wide_replay[0]),a.wide_replay[1])
                result["wide_evidence_sha256"]=a.wide_replay[1]
                result["raw_scores_rechecked"]=False
            print(canon(result))
            return 2 if result["score_changes"] or result["hidden_changes"] else 0
    elif a.command=="selection":
        from k2rt_quality.partition import standard
        from k2rt_quality.integrity import document
        result=standard(document(a.left,a.left_sha),document(a.right,a.right_sha),a.rows,
                        text_ids_sha=a.text_ids_sha,decimal=a.decimal)
        print(canon(result))
        return 2 if result["different_rows"] else 0
    elif a.command=="triad":
        from k2rt_quality.triad import review, project, check_public
        from k2rt_quality.integrity import document, require
        if not a.pair and (a.llama_outer or not a.published):
            cli.error("triad requires --pair or a standalone --published")
        report=review(a.pair,outer=a.llama_outer) if a.pair else None
        if a.public_out:
            from k2rt_quality.compact import publish
            data=project(report)
            result=dict(models=sorted(data["models"]),sha256=publish(a.public_out,data))
        elif a.published:
            path,pin=a.published
            data=check_public(document(Path(path),pin))
            if report is not None:
                require(canon(data)==canon(project(report)),"published projection differs")
            result=dict(data,source_documents_rechecked=report is not None)
        else:
            result=report
    elif a.command=="cpu":
        from k2rt_quality.cpu import audit
        result=audit(a.tag,a.shards,tiny=a.tiny_witness)
    elif a.command=="wide-summary":
        from k2rt_quality.wide_summary import summary
        result=summary(a.private)
    elif a.command=="mini-summary":
        from k2rt_quality.mini import summary
        result=summary(a.private)
        if a.stack:
            from k2rt_quality.integrity import document
            from k2rt_quality.mini_stack import check_projection
            result["stack"]=check_projection(document(Path(a.stack[0]),a.stack[1]))
    elif a.command=="mini":
        from k2rt_quality.mini import collect
        from k2rt_quality.integrity import require,sha
        payload,result=collect(a.shards,a.history)
        result["witness_sha256"]=sha(payload)
        if a.expect is not None:
            require(a.expect==result["witness_sha256"],"unexpected witness")
        with a.output.open("xb") as output:
            require(output.write(payload)==len(payload),"short write")
    elif a.command=="precision":
        from k2rt_quality.precision import verify, resume
        from k2rt_quality.integrity import document
        current=document(a.witness,a.sha)
        if a.history:
            previous=document(Path(a.previous[0]),a.previous[1]) if a.previous else None
            result=resume(current,a.history,previous)
        elif a.previous:
            cli.error("--previous requires --history")
        else:
            result=verify(current)
    elif a.command=="geometry":
        result=wikitext.geometry(a.tag)
    elif a.command=="corpus":
        result=wikitext.verify_corpus(a.tag,a.corpus,a.sequence)
    else:
        if a.command=="collect":
            data=wikitext.collect(a.tag,a.roots,a.contract_sha,a.pins,a.pins_sha)
            with a.output.open("xb") as f:
                f.write(collection.encoded(data))
        else:
            data=positions.read_json(a.summary,a.sha)
        result=wikitext.check_summary(a.tag,data,a.contract_sha)
    print(canon(result))
    return 2 if result.get("complete") is False else 0


if __name__=="__main__":
    try:
        sys.exit(main())
    except (ValueError,OSError,KeyError,IndexError,TypeError,OverflowError,AttributeError,RecursionError) as exc:
        print("HOLD",exc,file=sys.stderr)
        sys.exit(1)
