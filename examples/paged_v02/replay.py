"""Execute independent sequences on the shared CPU Transformer graph with the paged scheduler."""
import argparse
import json
from pathlib import Path
import numpy as np

from compiler.v02.compiler import Compiler
from compiler.v02.execution import execute_cpu
from examples.model_v02.gguf import sha256_file
from examples.model_v02.model import Checkpoint,build_graph
from runtime.kv_cache.continuous import ContinuousQueue
from runtime.kv_cache.sequence import PagePool


def compare(checkpoint,weight_id,prompt,out):
    cfg=checkpoint.config
    desc=build_graph(checkpoint)
    compiler=Compiler()
    row_bytes=cfg.layers*2*cfg.kv_heads*cfg.head_dim*4
    alternate=tuple(prompt[:8])+(prompt[14],)
    prompts={"long":tuple(prompt),"short":alternate}
    results={}
    for arm in ("isolated-long","isolated-short","mixed"):
        pool=PagePool(f"{weight_id}/f32/causal/default-rope".encode(),row_bytes,4,24,8)
        queue=ContinuousQueue(pool,8,context_limit=cfg.context,stop_tokens=cfg.end_tokens)
        history=[]; responses={}; last_logits={}; host_read=0; host_write=0
        def evaluate(items):
            nonlocal host_read,host_write
            outputs=[]
            for item in items:
                blob=pool.read(item.name)
                host_read+=len(blob)
                cache=np.frombuffer(blob,dtype="<f4").reshape(item.position,cfg.layers,2,cfg.kv_heads,cfg.head_dim)
                tokens=np.array(item.tokens,dtype=np.int32)
                bindings=dict(token_ids=tokens,position_ids=np.arange(item.position,item.position+len(tokens),dtype=np.int32))
                for layer in range(cfg.layers):
                    for slot,k in enumerate(("k","v")):
                        bindings[k+str(layer)]=np.ascontiguousarray(cache[:,layer,slot])
                plan=compiler.compile(desc.graph,bindings,fuse=True)
                execution=execute_cpu(plan,bindings)
                obs=execution.outputs
                rows=np.empty((len(tokens),cfg.layers,2,cfg.kv_heads,cfg.head_dim),dtype="<f4")
                for layer,pair in enumerate(desc.cache_outputs):
                    for slot,k in enumerate(pair):
                        rows[:,layer,slot]=obs[k][-len(tokens):]
                logits=obs[desc.output][-1].copy()
                last_logits[item.name]=logits
                outputs.append((item.name,rows.tobytes(),int(np.argmax(logits))))
                host_write+=rows.nbytes
            return outputs

        first="short" if arm=="isolated-short" else "long"
        queue.admit(first,prompts[first],3)
        while queue.active:
            batch=queue.step(9,evaluate)
            history.append(batch)
            for row in batch:
                if row["state"] not in ("active","complete"):
                    raise ValueError(f"request failed to advance: {row}")
                if row["state"]=="complete":
                    responses[row["name"]]=row["generated"]
            if arm=="mixed" and len(history)==1:
                hits=queue.admit("short",alternate,3)
                if hits!=8:
                    raise AssertionError("prefix not reused")
        for name,vals in last_logits.items():
            np.asarray(vals,dtype="<f4").tofile(out/f"{arm}-{name}.f32")
        results[arm]=dict(responses=responses,steps=history,kv=pool.snapshot(),host_kv_read_bytes=host_read,
                          host_kv_append_bytes=host_write,provider="CPU, serial numerical evaluation within a scheduler batch")
    errors={}
    for name in prompts:
        solo=results["isolated-"+name]
        if results["mixed"]["responses"][name]!=solo["responses"][name]:
            raise ValueError("mixed sequence differs from independent generation")
        a=np.fromfile(out/f"isolated-{name}-{name}.f32","<f4")
        b=np.fromfile(out/f"mixed-{name}.f32","<f4")
        if not (len(a)==len(b)==cfg.vocab and np.isfinite(a).all() and np.isfinite(b).all()):
            raise AssertionError("invalid full-vocabulary result")
        errors[name]=float(np.max(np.abs(a-b)))
        if errors[name]>0.005:
            raise ValueError(f"isolated/mixed logits outside absolute tolerance: {name} {errors[name]}")
    return dict(model_sha256=weight_id,contexts={k:list(v) for k,v in prompts.items()},arms=results,
                comparison_max_abs=errors,absolute_tolerance=0.005,kv_row_bytes=row_bytes,
                numerical_batch_kernel=False,physical_submissions=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights",type=Path);p.add_argument("weights_sha256");p.add_argument("out",type=Path)
    args=p.parse_args()
    identity=sha256_file(args.weights)
    if identity!=args.weights_sha256:
        raise ValueError("weights do not match fixture")
    prompt=json.loads((Path(__file__).resolve().parents[1]/"model_v02/minicpm_fixture.json").read_bytes())["prompt"]
    args.out.mkdir(parents=True,exist_ok=False)
    receipt=compare(Checkpoint(args.weights),identity,prompt,args.out)
    (args.out/"summary.json").write_text(json.dumps(receipt,indent=2)+"\n")
