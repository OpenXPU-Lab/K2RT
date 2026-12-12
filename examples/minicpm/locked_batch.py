"""Diagnostic vLLM offline batches. Execution and validation are separate from HTTP timing."""
import argparse
import hashlib
import os
from pathlib import Path
import time
from audit_capture import require, routes
from fixed_batch import EN, ZH, dump


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    events=Path(os.environ["K2RT_CAPTURE_DIR"])
    require(not events.exists() and events.is_absolute(),"fresh trace directory required")
    for var,val in {"K200_OFFLOAD_DTYPE":"w8a16","K200_DEVICE":"1","K200_MLP_FUSION":"1",
                    "K200_W8A16_CORR_THREADS":"1","K200_OFFLOAD_STATS":"1",
                    "HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1"}.items():
        require(os.environ.get(var)==val,var)
    require(Path(os.environ["K200_W8A16_LIB"]).name in
            ("libk2rt-events-control.so","libk2rt-events-k2rt.so"),"events only")
    from vllm import LLM, SamplingParams
    llm=LLM(model=str(a.model),max_model_len=512,max_num_batched_tokens=512,
            max_num_seqs=8,enforce_eager=True,dtype="float16",trust_remote_code=False,
            enable_prefix_caching=False,disable_log_stats=True)
    require((events/"events.tsv").is_file(),"missing W8A16 bridge")
    spec=SamplingParams(max_tokens=4, temperature=0.0,ignore_eos=True)
    batches=[("single",[EN]),("eight-rows",[EN+EN]),("same",[EN]*8),("mixed",[EN,ZH]*4),
             ("reverse",[ZH,EN]*4),("single-zh",[ZH])]
    for group,(label,batch) in enumerate(batches,1):
        temp=events/f"next-{group}"
        temp.write_text(str(group),encoding="ascii")
        temp.replace(events/"phase")
        start=time.monotonic_ns()
        responses=llm.generate([dict(prompt_token_ids=list(p)) for p in batch],spec,use_tqdm=False)
        end=time.monotonic_ns()
        require(len(responses)==len(batch),"missing choices")
        choices=[]
        for i,(answer,tokens) in enumerate(zip(responses,batch)):
            require(list(answer.prompt_token_ids)==tokens and len(answer.outputs)==1,"request changed")
            item=answer.outputs[0]
            require(len(item.token_ids)==4 and item.finish_reason=="length","short completion")
            choices.append(dict(index=i,prompt=tokens,ids=list(item.token_ids),finish=item.finish_reason))
        dump(a.out/f"{label}.json",dict(phase=group,choices=choices,start=start,end=end))
    doc=routes(events/"events.tsv")
    require(doc["kept"]==0,"unexpected binary capture")
    for i,(_,batch) in enumerate(batches,1):
        m=len(batch)
        got=[(v["rows"],v["head_rows"]) for v in doc["groups"][i]["steps"]]
        require(got==[(sum(map(len,batch)),m)]+[(m,m)]*3,f"unexpected batch plan {i} {got}")
    dump(a.out/"routes.json",doc)
    print("K2RT_LOCKED_BATCH_OK",doc["events_sha"],flush=True)


if __name__=="__main__":
    main()
