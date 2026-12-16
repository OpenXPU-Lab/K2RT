#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Read-only historical and paired intervention reduction."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from gate import assess, verify_source

from strict_suite import diagnose,slots


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def parse_sse(payload):
    contents, finish, usages, timings = [], [], [], []
    done = False
    for line in payload.splitlines():
        if not line.startswith(b"data:"):
            continue
        event = line[5:].strip()
        if done:
            raise ValueError("additional data after DONE")
        if event == b"[DONE]":
            done = True
            continue
        packet = json.loads(event)
        if "error" in packet:
            raise ValueError(f"API error: {packet['error']}")
        if packet.get("usage") is not None:
            usages.append(packet["usage"])
        if packet.get("timings") is not None:
            timings.append(packet["timings"])
        for choice in packet["choices"]:
            if choice.get("index") != 0:
                raise ValueError("unexpected choice index")
            delta = choice.get("delta", {})
            contents.append(delta.get("content") or "")
            if choice.get("finish_reason") is not None:
                finish.append(choice["finish_reason"])
    if not done or len(finish) != 1 or len(usages) != 1 or len(timings) != 1:
        raise ValueError("incomplete or ambiguous SSE evidence")
    usage, timing = usages[0], timings[0]
    prompt = usage["prompt_tokens"]
    completion = usage["completion_tokens"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    if any(type(x) is not int for x in (prompt, completion, cached)) or not (
            prompt > 0 and completion > 0 and 0 <= cached <= prompt
            and usage["total_tokens"] == prompt + completion
            and timing["cache_n"] == cached and timing["predicted_n"] == completion):
        raise ValueError("inconsistent token counts")
    return dict(answer="".join(contents), finish=finish[0], prompt_tokens=prompt,
                completion_tokens=completion, cached_tokens=cached, timings=timing)


def load_rows(root, judge, names):
    folder=root/"run/suites/ladder"
    planned=load(folder/"suite-plan.json")["cases"]
    measured=load(folder/"measurements.json")["cases"]
    if set(names)!=set(planned) or set(names)!=set(measured):
        raise ValueError(f"{root}: incomplete or different ladder")
    out={}
    for name in names:
        base=folder/"cases"/name
        row=measured[name]
        goal=planned[name]["goal"]
        req=load(base/"request.json")
        request_hash=sha256(json.dumps(req,ensure_ascii=False,separators=(",",":"),sort_keys=True).encode()).hexdigest()
        if request_hash!=planned[name]["request_sha256"]:
            raise ValueError(f"{name}: archived request differs")
        if row.get("goal")!=goal or load(base/"goal.json")!=goal:
            raise ValueError(f"{name}: archived goal differs")
        if row.get("acceptance")!=judge(row,goal) or len(planned[name]["rendered_ids"])!=goal["prompt_target"]:
            raise ValueError(f"{name}: historical acceptance or token plan differs")
        if not (base/"raw.sse").is_file() or not row["sampled_ids"]:
            raise ValueError(f"{name}: unavailable original response")
        wire=parse_sse((base/"raw.sse").read_bytes())
        for original,derived in (("text","answer"),("finish","finish"),("prompt_tokens","prompt_tokens"),
                                 ("reused_prompt_tokens","cached_tokens"),("sampled_tokens","completion_tokens")):
            if row[original]!=wire[derived]:
                raise ValueError(f"{name}: raw SSE {derived} differs from summary")
        restored=row["reused_prompt_tokens"]
        if not goal["prefix_reuse_enabled"]:
            cache_contract=restored==0
        elif goal["role"]=="reuse":
            cache_contract=0<restored<=goal["shared_prefix_tokens"]
        else:
            cache_contract=0<=restored<=goal["previous_prefix_tokens"]
        out[name]=dict(goal=goal, request_sha256=request_hash,cache_contract=cache_contract, acceptance=row["acceptance"], reused=row["reused_prompt_tokens"],
                       first_id=row["sampled_ids"][0], sampled_ids=row["sampled_ids"],
                       prompt_ids=planned[name]["rendered_ids"], raw_sse_sha256=digest(base/"raw.sse"),
                       **diagnose(row["text"],goal["answer_words"],goal.get("other_answer_words",())))
    return out


def retirement(root):
    start,end=(load(root/f"{phase}.json") for phase in ("start","exit"))
    observed=[]
    for pd in ("0","1"):
        origin,final=start["devices"][pd],end["devices"][pd]
        diff=[b-a for a,b in zip(origin["issued_by_queue"],final["issued_by_queue"])]
        if (len(origin["issued_by_queue"])!=8 or len(final["issued_by_queue"])!=8 or min(diff)<0 or
            final["state"]!="RUNNING" or final["error"]!="no error" or
            any(final[k] for k in ("sessions","hbm_pages","resets")) or
            digest(root/"exit"/f"pd{pd}.tqinfo")!=final["tqinfo_sha256"]):
            raise ValueError(f"invalid archived exit PD{pd}")
        observed.append(diff)
    retired=load(root/"run/closed.json")["retired"]
    if (end["status"]!="ready" or end["compute_holders"] or load(root/"delta.json")!=observed or
        len(retired)!=2 or any(x["exit_code"] or x["signal_kill"] for x in retired)):
        raise ValueError("archived retirement or counters differ")
    return {"exit_sha256":digest(root/"exit.json"),"queue_delta":observed,"retired_processes":len(retired)}


def historical(a, judge, original):
    names=[f"ctx{n}-{role}" for n in (128,512) for role in ("cold","reuse")]
    off,on=(load_rows(p,judge,names) for p in (a.off,a.on))
    equal={}
    for name in names:
        if off[name]["prompt_ids"]!=on[name]["prompt_ids"]:
            raise ValueError("historical prompts differ")
        equal[name]={"sampled_ids_equal":off[name]["sampled_ids"]==on[name]["sampled_ids"],
                     "restored_off":off[name]["reused"],"restored_on":on[name]["reused"]}
    long={}
    if a.long_raw and len(a.long)!=len(a.long_raw):
        raise ValueError("long summaries and raw SSE must pair one-to-one")
    for i,path in enumerate(a.long):
        item=load(path)
        raw_verified=False
        if a.long_raw:
            if digest(a.long_raw[i])!=item["sse_sha256"]:
                raise ValueError(f"{item['case']}: long SSE pin")
            parsed=parse_sse(a.long_raw[i].read_bytes())
            if any(parsed[k]!=item[k] for k in ("answer","finish","prompt_tokens","cached_tokens","completion_tokens")):
                raise ValueError(f"{item['case']}: long SSE summary mismatch")
            raw_verified=True
        long[item["case"]]={"record_sha256":digest(path),"prompt_tokens":item["prompt_tokens"],
                            "restored":item["cached_tokens"],"finish":item["finish"],"historical_exact":item["exact"],
                            "raw_sse_verified":raw_verified, "completion_tokens":item["completion_tokens"],
                            "elapsed_seconds":item["elapsed_seconds"],
                            **diagnose(item["answer"],item["expected"])}
    return {"protocol_sha256":digest(original),"short_cache_off":off,"short_cache_on":on,"paired":equal,"long":long,
            "short_retirement":{"off":retirement(a.off),"on":retirement(a.on)}}


def intervention(a, judge, original):
    names=[n for n,_,_ in slots((128,512))]
    arms={}
    for mode in ("off","on"):
        for style in ("control","explicit"):
            tag=f"{style}_{mode}"
            arm=load_rows(getattr(a,tag),judge,names)
            for row in arm.values():
                goal=row["goal"]
                if goal.get("intervention_style")!=style or goal["prefix_reuse_enabled"]!=(mode=="on"):
                    raise ValueError("arm identity mismatch")
            arms[tag]=arm
    contrasts={}
    for name in names:
        rows={tag:arm[name] for tag,arm in arms.items()}
        for style in ("control","explicit"):
            if rows[f"{style}_off"]["prompt_ids"]!=rows[f"{style}_on"]["prompt_ids"]:
                raise ValueError("reuse pair changed rendered prompt")
        goals=[x["goal"] for x in rows.values()]
        if len({(g["record_sha256"],tuple(g["answer_words"]),g["prompt_target"],g["shared_prefix_tokens"]) for g in goals})!=1:
            raise ValueError("intervention changed records or token length")
        contrasts[name]={style+"_sampled_ids_equal":rows[f"{style}_off"]["sampled_ids"]==
                         rows[f"{style}_on"]["sampled_ids"] for style in ("control","explicit")}
        for tag,row in rows.items():
            contrasts[name][tag]={k:row[k] for k in ("acceptance","strict_words","codes_ordered",
                                                   "other_entry_ordered","other_entry_mentioned","reused","cache_contract")}
    return {"protocol_sha256":digest(original),"arms":arms,"paired":contrasts}


def long_pair(a, judge, original):
    names=["ctx2048-cold","ctx2048-reuse"]
    contract=load(a.contract)
    arms={}
    for mode,root in (("reuse_off",a.off),("reuse_on",a.on)):
        rows=load_rows(root,judge,names)
        for role,name in zip(("cold","reuse"),names):
            row=rows[name]
            expected=contract["arms"][mode][role]
            prompt_sha=sha256(json.dumps(row["prompt_ids"],separators=(",",":")).encode()).hexdigest()
            if (expected["request_sha256"]!=row["request_sha256"] or
                expected["rendered_ids_sha256"]!=prompt_sha or
                row["goal"]["prefix_reuse_enabled"]!=(mode=="reuse_on")):
                raise ValueError(f"2048 arm contract differs for {mode} {role}")
        arms[mode]=rows
    same={n:arms["reuse_off"][n]["sampled_ids"]==arms["reuse_on"][n]["sampled_ids"] for n in names}
    return {"protocol_sha256":digest(original),"contract_sha256":digest(a.contract),
            "arms":arms,"sampled_ids_equal":same,
            "cache_mode_physically_observed":arms["reuse_off"][names[1]]["reused"]==0 and
               0<arms["reuse_on"][names[1]]["reused"]<=2033}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--measure",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    sub=cli.add_subparsers(dest="method",required=True)
    history=sub.add_parser("history")
    history.add_argument("--off",type=Path,required=True)
    history.add_argument("--on",type=Path,required=True)
    history.add_argument("--long",type=Path,nargs="*",default=[])
    history.add_argument("--long-raw",type=Path,nargs="*",default=[])
    long=sub.add_parser("long-pair")
    long.add_argument("--off",type=Path,required=True)
    long.add_argument("--on",type=Path,required=True)
    long.add_argument("--contract",type=Path,required=True)
    experiment=sub.add_parser("intervention")
    for name in ("control-off","control-on","explicit-off","explicit-on"):
        experiment.add_argument("--"+name,type=Path,required=True)
    a=cli.parse_args()
    verify_source(a.measure)
    judge=assess
    result={"history":historical,"intervention":intervention,"long-pair":long_pair}[a.method](a,judge,a.measure)
    with a.output.open("x",encoding="utf-8") as out:
        json.dump(result,out,indent=2,ensure_ascii=False)


if __name__=="__main__":
    main()
