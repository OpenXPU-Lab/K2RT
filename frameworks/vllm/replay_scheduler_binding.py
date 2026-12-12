#!/usr/bin/env python3
"""Replay observed KL1 requests using pinned upstream vLLM scheduler records."""

import argparse
import ast
from dataclasses import asdict, dataclass, replace
from functools import cached_property
from hashlib import sha256
import itertools
import json
from pathlib import Path
import sys
import tarfile
from types import ModuleType, SimpleNamespace

from scheduler_binding import Limits, SchedulerBinding, VLLM_VERSION, WorkerRow, require


WORK = Path(__file__).resolve().parents[3]
PIN = {
    "sdist": "5f8f4e890c042ffa1c3e103f81c35e2d96f60a0a175ac43a4adbae7006bef62b",
    "prompt_archive": "d258bf43a7023991456811cd7071beb8abebc48e8cc3e55e95b010307585a61b",
    "device_receipt": "928a03f7313decfddf9726818c882f1d90d8f362114d927258d41e5a6835b537",
    "schedule_manifest": "b76c71829f04a51b6e9737d276574031cdaf307852238107c19d713bd2d3fcaf",
}


def load_pinned(path, role):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == PIN[role], f"{role} digest differs")
    return json.loads(raw)


def upstream(path):
    with path.open("rb") as source:
        h = sha256()
        for chunk in iter(lambda:source.read(1<<20),b""):
            h.update(chunk)
    require(h.hexdigest() == PIN["sdist"], "vLLM source archive digest differs")
    with tarfile.open(path) as tar:
        prefix = f"vllm-{VLLM_VERSION}/vllm/v1/core/sched/"
        raws = {name:tar.extractfile(prefix+name+".py").read() for name in ("output","scheduler")}
    module = ModuleType("pinned_vllm_scheduler_metadata")
    sys.modules[module.__name__] = module

    def no_mm(features, computed, *, uses_mrope):
        require(not features and not uses_mrope, "isolated metadata replay is text only")
        return features

    module.__dict__.update(dict(dataclass=dataclass, cached_property=cached_property, itertools=itertools,
                                strip_covered_mm_data=no_mm))
    names = {"NewRequestData","CachedRequestData","ScheduledEncoderInputStats","KVConnectorBlockState","SchedulerOutput"}
    out = [n for n in ast.parse(raws["output"]).body if isinstance(n,ast.ClassDef) and n.name in names]
    require({n.name for n in out} == names, "pinned scheduler record classes differ")
    owner, = [n for n in ast.parse(raws["scheduler"]).body if isinstance(n,ast.ClassDef) and n.name == "Scheduler"]
    method, = [n for n in owner.body if isinstance(n,ast.FunctionDef) and n.name == "_make_cached_request_data"]
    syntax = ast.Module(body=[*ast.parse("from __future__ import annotations").body,*out,method],type_ignores=[])
    exec(compile(ast.fix_missing_locations(syntax),prefix+"output.py + scheduler.py", "exec"),module.__dict__)
    identity = {prefix+k+".py":sha256(v).hexdigest() for k,v in raws.items()}
    return module,identity


def replay(archive,schedule,legacy,actual):
    module, sources = upstream(archive)
    measured = load_pinned(actual,"device_receipt")
    contract = load_pinned(schedule,"schedule_manifest")
    known = load_pinned(legacy,"prompt_archive")
    require(measured["passed"] and len(measured["cases"]) == 1 and
            contract["mixed_archive_sha256"] == PIN["prompt_archive"], "unaligned device receipt and fixture")
    case = measured["cases"][0]
    events = [json.loads(line) for line in case["logs"]["output/events.jsonl"].splitlines()]
    prepared, = [e for e in events if e["event"] == "prepared"]
    require(case["passed"] and all(prepared[key] == contract[key] for key in
            ("mixed_archive_sha256","mixed_schedule","weights_sha256","submitted_command_sha256")), "measured execution identity")
    turns = [e for e in events if e["event"] == "mixed_call"]
    steps = contract["mixed_schedule"]
    require(len(turns) == len(steps), "incomplete recorded requests")
    limits = Limits(block_positions=16,max_block_id=128,max_positions=256,max_lanes=2,max_scheduled_tokens=28,
                    vocabulary_size=turns[0]["comparisons"][0]["logits"]["values"])
    bound = SchedulerBinding(limits,module.SchedulerOutput,module.NewRequestData,module.CachedRequestData)
    assembler = SimpleNamespace(use_pp=False,scheduler_config=SimpleNamespace(async_scheduling=False),
                                use_v2_model_runner=False,prev_step_scheduled_req_ids=set())
    sampling = SimpleNamespace(n=1,temperature=0,presence_penalty=0,frequency_penalty=0,repetition_penalty=1,
                               logprobs=None,prompt_logprobs=None)
    state, results, negative = {},[],[]

    def rejects(reason, fn):
        try:
            fn()
        except ValueError as exc:
            negative.append({"test":reason,"rejected_as":str(exc)})
        else:
            raise ValueError(f"replay negative control accepted: {reason}")

    for idx,(job,exact) in enumerate(zip(steps,turns,strict=True)):
        require(exact["step"] == idx and exact["passed"] and exact["batch_width"] == len(job["lanes"]), "device turn mismatch")
        # The device receipt exposes dense per-request slots, not upstream physical block IDs.
        # Use a bounded synthetic allocator for mapping-only replay and release just before reuse.
        fresh_ids = {r for r,index in job["lanes"] if index == 0}
        new_slots = {slot for ((r,index),slot) in zip(job["lanes"],job["slots"],strict=True) if index == 0}
        retired = {r for r,s in state.items() if r in fresh_ids or s["slot"] in new_slots}
        for r in retired:
            del state[r]
        occupied = {block for entry in state.values() for block in entry["blocks"]}
        retained = set(occupied)
        rows, widths, new, cached, deltas, zeroes, chosen = {},{},[],[],{},[],{}
        for lane,((req,turn),past,slot,observed) in enumerate(zip(job["lanes"],job["histories"],job["slots"],exact["comparisons"],strict=True)):
            require((observed["request"],observed["serial"],observed["past"],observed["slot"]) == (req,turn,past,slot)
                    and observed["passed"] and observed["top1"], "measured lane identity or numeric gate")
            if turn == 0:
                prompt = tuple(known["prompts"][req])
                live = state[req] = {"slot":slot,"history":(),"prompt":prompt,"output":[],"blocks":[]}
                measured_input = prompt
            else:
                live = state[req]
                require(live["slot"]==slot and len(live["history"])==past and len(live["output"])==turn,"measured KV generation continuity")
                measured_input = tuple(live["output"][-1:])
            history = live["history"] + measured_input
            needed = (len(history)+limits.block_positions-1)//limits.block_positions-len(live["blocks"])
            add = [page for page in range(1,limits.max_block_id+1) if page not in occupied][:needed]
            require(len(add)==needed,"replay page budget")
            occupied.update(add)
            live["blocks"].extend(add)
            row = WorkerRow(lane,past,history,tuple(live["blocks"]))
            rows[req],widths[req] = row,len(measured_input)
            zeroes.extend(add)
            req_view = SimpleNamespace(request_id=req,prompt_token_ids=list(live["prompt"]),all_token_ids=list(history),
                num_computed_tokens=past,num_output_tokens=turn,num_output_placeholders=0,mm_features=[],
                sampling_params=sampling,pooling_params=None,lora_request=None,prompt_embeds=None,prompt_is_token_ids=None)
            if turn == 0:
                new.append(module.NewRequestData.from_request(req_view,(add,)))
            else:
                cached.append(req_view)
                deltas[req] = SimpleNamespace(get_block_ids=lambda *,allow_none,pages=add:(pages,) if pages else None)
            live["history"] = history
            chosen[req] = observed["token"]
        require(sum(widths.values())==exact["input_rows"] and list(chosen.values())==exact["actual_greedy_tokens"],"actual device inputs/outputs differ")
        envelope = replace(module.SchedulerOutput.make_empty(), scheduled_new_reqs=new,
            scheduled_cached_reqs=module._make_cached_request_data(assembler,cached,[],widths,{},deltas),
            num_scheduled_tokens=widths,total_num_scheduled_tokens=sum(widths.values()),num_common_prefix_blocks=[0],
            finished_req_ids=retired,new_block_ids_to_zero=zeroes or None)
        if idx == 0:
            rejects("unsupported speculative tokens",lambda:bound.prepare(replace(envelope,scheduled_spec_decode_tokens={"bad":[1]}),rows))
            rejects("unowned zero",lambda:bound.prepare(replace(envelope,new_block_ids_to_zero=[limits.max_block_id]),rows))
            req, = rows
            rejects("non-greedy sampling",lambda:bound.prepare(replace(envelope,scheduled_new_reqs=[replace(new[0],sampling_params=
                    SimpleNamespace(n=1,temperature=0.7))]),rows))
            rejects("minimum-token logits mask",lambda:bound.prepare(replace(envelope,scheduled_new_reqs=[replace(new[0],sampling_params=
                    SimpleNamespace(**vars(sampling),min_tokens=2))]),rows))
            rejects("worker prompt changed",lambda:bound.prepare(envelope,{req:replace(rows[req],tokens=())}))
        if idx == 1:
            req, = rows
            row = rows[req]
            bad = (row.tokens[-1]+1) % limits.vocabulary_size
            rejects("decode differs from actual previously sampled token",lambda:bound.prepare(envelope,{req:replace(row,tokens=row.tokens[:-1]+(bad,))}))
        if idx == 2:
            req, = rows
            foreign = min(retained)
            altered = (foreign,*rows[req].blocks[1:])
            rejects("new request aliases a dormant owner's page",lambda:bound.prepare(replace(envelope,scheduled_new_reqs=
                [replace(new[0],block_ids=(list(altered),))]),{req:replace(rows[req],blocks=altered)}))
        if idx == 3:
            req, other = rows
            rejects("duplicate worker lane",lambda:bound.prepare(envelope,{req:rows[req],other:replace(rows[other],lane=rows[req].lane)}))
        batch = bound.prepare(envelope,rows)
        if idx == 0:
            rejects("missing actual sampled token",lambda:bound.commit(batch,{}))
        bound.commit(batch,chosen)
        assembler.prev_step_scheduled_req_ids=set(widths)
        for request,token in chosen.items():
            state[request]["output"].append(token)
        results.append(dict(step=idx,binding=asdict(batch),observed_samples=chosen,device_slot_order=job["slots"]))
    require(results[0]["binding"]["lanes"][0]["generation"] != results[-1]["binding"]["lanes"][0]["generation"],"retired request did not get a new owner generation")
    return {"source_sha256":PIN,"upstream_code_sha256":sources,"type":"pinned upstream metadata methods, replay inputs from measured KL1 requests",
            "live_upstream_engine_output_observed":False,"scheduler_page_ids_and_retirement":"constructed by the verifier; not captured upstream",
            "new_device_submissions":0,"negative_controls":negative,"batches":results}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--sdist",type=Path,default=WORK.with_name("k2rt-residency-20261212")/"machine/vllm-0.30.0.tar.gz")
    p.add_argument("--schedule",type=Path,default=WORK/"evidence/application04/mixed-8-full-tile4096.json")
    p.add_argument("--prompts",type=Path,default=WORK.with_name("k2rt-v03-20261212")/"evidence/mixed_final/receipt.json")
    p.add_argument("--actual",type=Path,default=WORK/"evidence/mixed01/receipt.json")
    args=p.parse_args()
    result=replay(args.sdist,args.schedule,args.prompts,args.actual)
    with args.output.open("x",encoding="utf-8") as out:
        json.dump(result,out,indent=2,allow_nan=False)
        out.write("\n")
    print(f"Bound {len(result['batches'])} measured turns. Rejected {len(result['negative_controls'])} negative controls.")


if __name__=="__main__":
    main()
